import random
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from API_connect import predict_one
from Data_Cleaning import df

app = FastAPI(title="Breast Cancer Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURE_DF = df.drop(columns=["diagnosis"])


class PatientInput(BaseModel):
    features: list[float] = Field(..., min_length=30, max_length=30)


@app.get("/")
def health_check():
    return {"status": "online", "endpoint": "/predict"}


@app.get("/random-sample")
def get_random_sample():
    idx = random.randint(0, len(FEATURE_DF) - 1)
    row = FEATURE_DF.iloc[idx].tolist()
    actual = int(df.iloc[idx]["diagnosis"])
    return {
        "features": row,
        "actual_label": "Malignant" if actual == 1 else "Benign"
    }


@app.post("/predict")
def predict_endpoint(payload: PatientInput):
    try:
        return predict_one(payload.features)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
