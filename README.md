# Breast Cancer Classification

End-to-end machine learning project that classifies breast tumors as benign or malignant using the Wisconsin Breast Cancer dataset,paired with a FastAPI backend and an interactive web interface.

---

## Overview
* **Objective:** Predict tumor malignancy based on 30 cell nucleus features
* **Model:** Multi-layer neural network built with PyTorch (`nn.Module`,Sigmoid,BCELoss,Adam)
* **Deployment:** REST API powered by FastAPI and a lightweight HTML/CSS/JavaScript frontend

---

## Tech Stack
* **Language:** Python 3.x
* **Machine Learning & Data:** PyTorch,NumPy,Pandas,Scikit-Learn
* **Backend:** FastAPI,Uvicorn,Pydantic
* **Frontend:** HTML5,CSS3,JavaScript

---

## Project Architecture
* `data/` - Raw and preprocessed Wisconsin Breast Cancer dataset files
* `model.py` - PyTorch neural network architecture definition
* `train.py` - Data loading,feature normalization,model training,and weight serialization
* `predict.py` - Inference pipeline for loading trained weights and computing probabilities
* `app.py` - FastAPI application serving the frontend and handling `/predict` requests
* `static/` - Frontend assets (`index.html`,`style.css`,`script.js`)
* `requirements.txt` - Project dependencies

---

## Getting Started

1.Clone the repository:
```bash
git clone <repo-url>
cd <repo-folder>
```

2.Create and activate a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

3.Install dependencies:
```bash
pip install -r requirements.txt
```

4.Train the model and save weights:
```bash
python train.py
```

5.Start the FastAPI server:
```bash
uvicorn app:app --reload
```

6.Open `http://127.0.0.1:8000` in your browser to test predictions.

---

## API Reference

* **Endpoint:** `POST /predict`
* **Request Body:** JSON object containing clinical measurements (radius,texture,perimeter,area,smoothness,etc.)
* **Response:** JSON containing predicted class (`0` for Malignant,`1` for Benign) and confidence probability
