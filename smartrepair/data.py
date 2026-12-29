"""Dataset download and loading utilities for the Microsoft PdM sample."""
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

DATA_DIR = Path("data")
BASE_URL = "https://raw.githubusercontent.com/microsoft/sqlworkshops/master/SQLServerAndAzureMachineLearning/ML%20Services%20for%20SQL%20Server/data"
FILES = ("PdM_telemetry.csv", "PdM_machines.csv", "PdM_errors.csv", "PdM_maint.csv", "PdM_failures.csv")

def download_data(data_dir: Path = DATA_DIR) -> None:
    """Download the five source CSV files; existing non-empty files are preserved."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        target = data_dir / filename
        if target.exists() and target.stat().st_size:
            continue
        urlretrieve(f"{BASE_URL}/{filename}", target)
        if target.stat().st_size == 0:
            target.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded an empty file: {filename}")

def load_data(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load and validate all five source files."""
    frames = {}
    for filename in FILES:
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python main.py --download")
        frame = pd.read_csv(path)
        if "datetime" in frame.columns:
            frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
        frames[filename] = frame
    required = {
        "PdM_telemetry.csv": {"machineID", "datetime", "volt", "rotate", "pressure", "vibration"},
        "PdM_machines.csv": {"machineID", "model", "age"},
        "PdM_errors.csv": {"machineID", "datetime", "errorID"},
        "PdM_maint.csv": {"machineID", "datetime", "comp"},
        "PdM_failures.csv": {"machineID", "datetime", "failure"},
    }
    for filename, columns in required.items():
        missing = columns - set(frames[filename].columns)
        if missing:
            raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
    return frames
