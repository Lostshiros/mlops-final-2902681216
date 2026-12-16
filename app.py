import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")

FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

# Holds the model so it is loaded once, at startup, not on every request
ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["model"] = joblib.load(MODEL_PATH)
    yield
    ml.clear()


app = FastAPI(title="Machine Failure API", lifespan=lifespan)


class MachineFeatures(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: MachineFeatures):
    X = pd.DataFrame([features.model_dump()])[FEATURES]
    model = ml["model"]
    prediction = int(model.predict(X)[0])
    failure_probability = float(model.predict_proba(X)[0][1])
    return {
        "prediction": prediction,
        "failure_probability": failure_probability,
    }
