"""FastAPI web backend for SmartRepair."""
from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from smartrepair.model import load_model
from smartrepair.recommend import recommend, CostAssumptions

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="SmartRepair", version="1.0.0",
              description="Predictive maintenance and repair-or-replace decision support")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

class PredictionInput(BaseModel):
    model: str = "model3"
    age: float = Field(5, ge=0)
    volt_mean: float = 170
    volt_std: float = 8
    volt_7d: float = 170
    rotate_mean: float = 450
    rotate_std: float = 20
    rotate_7d: float = 450
    pressure_mean: float = 100
    pressure_std: float = 4
    pressure_7d: float = 100
    vibration_mean: float = 40
    vibration_std: float = 3
    vibration_7d: float = 40
    errors_1d: float = Field(0, ge=0)
    errors_7d: float = Field(0, ge=0)
    days_since_comp1: float = Field(90, ge=0)
    days_since_comp2: float = Field(90, ge=0)
    days_since_comp3: float = Field(90, ge=0)
    days_since_comp4: float = Field(90, ge=0)

@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/health")
def health():
    model_path = ROOT / "artifacts" / "smartrepair_model.joblib"
    return {"status": "ok", "model_trained": model_path.exists()}

@app.get("/api/metrics")
def metrics():
    path = ROOT / "artifacts" / "metrics.json"
    if not path.exists():
        raise HTTPException(404, "Model metrics not found. Train the model first.")
    return json.loads(path.read_text())

@app.post("/api/train")
def train():
    try:
        result = subprocess.run([sys.executable, "main.py", "--download", "--train"],
                                cwd=ROOT, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Training timed out. Try running python main.py --train in terminal.")
    if result.returncode:
        raise HTTPException(500, result.stderr[-3000:] or result.stdout[-3000:])
    return {"message": "Training completed", "output": result.stdout[-5000:]}

@app.post("/api/predict")
def predict(data: PredictionInput):
    try:
        saved = load_model(ROOT / "artifacts" / "smartrepair_model.joblib")
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc))
    row = pd.DataFrame([data.model_dump()]).reindex(columns=saved["features"])
    probability = float(saved["model"].predict_proba(row)[0, 1])
    threshold = float(saved["threshold"])
    decision = recommend(probability, data.age, CostAssumptions(risk_threshold=threshold))
    return {"failure_probability": probability, "risk_percent": round(probability * 100, 2),
            "threshold": threshold, **decision,
            "model_name": saved["model_name"],
            "notice": "Decision-support estimate only. Have a qualified technician inspect the equipment."}
