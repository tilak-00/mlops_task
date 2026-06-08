# MLOps-Style Batch Job (Trading Signal Pipeline)

This project implements a minimal MLOps batch job in Python that computes a rolling mean on historical price data (`close`), generates binary trading signals, and outputs performance metrics and execution logs.

## Design Decisions
- **First Window Handling**: For the first `window - 1` rows, the rolling mean is undefined (`NaN`). We assign a `NaN` signal to these rows and exclude them from the `signal_rate` calculation. This keeps the output deterministic and consistent with standard financial data libraries.
- **Robust CSV Parsing**: The source dataset provided has each line fully wrapped in double quotes (e.g. `\"timestamp,open,...\"`). The parser automatically detects and removes these surrounding quotes on loading, enabling correct column parsing.
- **Observability**: Execution logs are written to a user-specified log file, and execution metrics are saved to a JSON file. Early exceptions (such as invalid configs or missing files) are caught, written as an error JSON to the output path, and logged.

---

## Local Run Instructions

### 1. Prerequisites
Make sure you have Python 3.8+ installed.

### 2. Install Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 3. Run the Program
Run the program by specifying the CLI arguments:
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Instructions

### 1. Build the Docker Image
To build the Docker image, run:
```bash
docker build -t mlops-task .
```

### 2. Run the Docker Container
To run the container, print the metrics JSON to stdout, and delete the container on exit, run:
```bash
docker run --rm mlops-task
```

---

## Output Examples

### Successful Run (`metrics.json`)
```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 71,
  "seed": 42,
  "status": "success"
}
```

### Error Run (`metrics.json`)
```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Input file not found at: missing.csv"
}
```
