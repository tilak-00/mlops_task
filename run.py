import os
import sys
import time
import json
import logging
import argparse
import random
import yaml
import numpy as np
import pandas as pd

# Custom argument parser to handle CLI errors gracefully without immediate sys.exit
class GracefulArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"CLI Argument Error: {message}")

def get_fallback_output_path():
    """Attempts to extract the --output argument from sys.argv for fallback error writing."""
    try:
        for i, arg in enumerate(sys.argv):
            if arg == "--output" and i + 1 < len(sys.argv):
                return sys.argv[i + 1]
    except Exception:
        pass
    return "metrics.json"

def write_metrics_file(output_path, data):
    """Writes JSON data to the output path and prints it to stdout."""
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    # Print exactly the JSON to stdout as required by the spec
    print(json.dumps(data, indent=2))

def load_and_validate_config(config_path):
    """Loads and validates fields in the YAML config."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        raise ValueError(f"Failed to parse YAML config: {e}")
        
    if not isinstance(config, dict):
        raise ValueError("Config root must be a YAML dictionary")
        
    required_keys = ["seed", "window", "version"]
    for key in required_keys:
        if key not in config:
            raise KeyError(f"Missing required config field: '{key}'")
            
    seed = config["seed"]
    if not isinstance(seed, int):
        raise TypeError(f"Config 'seed' must be an integer, got {type(seed).__name__}")
        
    window = config["window"]
    if not isinstance(window, int) or window <= 0:
        raise ValueError(f"Config 'window' must be a positive integer, got {window}")
        
    version = str(config["version"])
    return seed, window, version

def load_and_validate_dataset(input_path):
    """Loads and validates the input CSV dataset."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at: {input_path}")
        
    if os.path.getsize(input_path) == 0:
        raise ValueError("Input file is empty (0 bytes)")
        
    try:
        # Resolve the double-quoted line issue if present
        with open(input_path, 'r', encoding='utf-8') as f:
            lines = []
            for line in f:
                line_str = line.strip()
                if line_str.startswith('"') and line_str.endswith('"'):
                    line_str = line_str[1:-1]
                lines.append(line_str)
        
        import io
        df = pd.read_csv(io.StringIO('\n'.join(lines)))
    except Exception as e:
        raise ValueError(f"Failed to parse CSV format: {e}")
        
    if df.empty:
        raise ValueError("Dataset is empty (contains no data rows)")
        
    if "close" not in df.columns:
        raise KeyError("Dataset missing required column: 'close'")
        
    if not pd.api.types.is_numeric_dtype(df["close"]):
        raise TypeError("Column 'close' must contain numeric values")
        
    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only missing/null values")
        
    return df

def main():
    start_time = time.perf_counter()
    fallback_output = get_fallback_output_path()
    version = "v1"  # Default fallback version
    logger = None
    
    try:
        # 1) Parse CLI Arguments
        parser = GracefulArgumentParser(description="MLOps Batch Job trading signal calculator")
        parser.add_argument("--input", required=True, help="Path to input data CSV")
        parser.add_argument("--config", required=True, help="Path to YAML config file")
        parser.add_argument("--output", required=True, help="Path to output metrics JSON")
        parser.add_argument("--log-file", required=True, help="Path to log file")
        
        args = parser.parse_args()
        output_path = args.output
        
        # 2) Setup logging (Must write to the log file specified in CLI)
        logging.basicConfig(
            filename=args.log_file,
            filemode='w',
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        logger = logging.getLogger("mlops_batch_job")
        
        logger.info("=========================================")
        logger.info("Job execution started")
        logger.info(f"CLI arguments parsed: input={args.input}, config={args.config}, output={args.output}, log={args.log_file}")
        
        # 3) Load and Validate Config
        logger.info("Loading and validating configuration file")
        seed, window, version = load_and_validate_config(args.config)
        logger.info(f"Configuration loaded: seed={seed}, window={window}, version={version}")
        
        # Set seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        logger.info(f"Random seed initialized to: {seed}")
        
        # 4) Load and Validate Dataset
        logger.info(f"Loading and validating dataset: {args.input}")
        df = load_and_validate_dataset(args.input)
        rows_processed = len(df)
        logger.info(f"Dataset successfully loaded. Total rows: {rows_processed}")
        
        # 5) Compute Rolling Mean
        logger.info(f"Computing rolling mean of 'close' with window size: {window}")
        df['rolling_mean'] = df['close'].rolling(window=window).mean()
        
        # 6) Generate Signal
        logger.info("Generating binary trading signals")
        # Define handling of the first window-1 rows: 
        # We allow NaNs and exclude them from signal computation (signal is NaN).
        # Comparison with NaN evaluates to False in numpy/pandas, but to be explicit and consistent:
        df['signal'] = np.where(
            df['rolling_mean'].isna(),
            np.nan,
            (df['close'] > df['rolling_mean']).astype(float)
        )
        
        # Calculate signal rate (ignoring NaNs)
        valid_signals = df['signal'].dropna()
        signal_rate = float(valid_signals.mean())
        logger.info(f"Signals generated. Valid signal count: {len(valid_signals)}")
        
        # 7) Metrics and Timing
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        
        logger.info("Processing complete. Summarizing metrics:")
        logger.info(f" - Rows processed: {rows_processed}")
        logger.info(f" - Signal rate: {signal_rate:.4f}")
        logger.info(f" - Latency: {latency_ms:.2f} ms")
        
        success_data = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": int(round(latency_ms)),
            "seed": seed,
            "status": "success"
        }
        
        # Write to metrics.json
        write_metrics_file(output_path, success_data)
        
        logger.info("Metrics written to output JSON file successfully")
        logger.info("Job finished with status: success")
        logger.info("=========================================")
        sys.exit(0)
        
    except Exception as e:
        # Compute final latency in case of failure
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        error_msg = str(e)
        
        # Log to file if logger was initialized
        if logger:
            logger.error(f"Job failed: {error_msg}", exc_info=True)
            logger.info("Job finished with status: error")
            logger.info("=========================================")
        else:
            sys.stderr.write(f"Early Job Failure: {error_msg}\n")
            
        error_data = {
            "version": version,
            "status": "error",
            "error_message": error_msg
        }
        
        # Write error output to metrics.json
        try:
            write_metrics_file(fallback_output, error_data)
        except Exception as write_err:
            sys.stderr.write(f"Failed to write error metrics file: {write_err}\n")
            
        sys.exit(1)

if __name__ == "__main__":
    main()
