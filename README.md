# fastapi-ml-deployment
FastAPI-based machine learning API that deploys a trained Scikit-Learn model to predict California house prices and supports batch processing via CSV file uploads.

# California House Price Prediction API

A high-performance backend API built with FastAPI to serve machine learning predictions. It exposes endpoints to predict real estate pricing using a Scikit-Learn Random Forest Regressor trained on the historical California Housing dataset.

## 🚀 Features
* **FastAPI Backend**: Lightweight, asynchronous, and high-performance routing.
* **Pydantic Validation**: Strict type checking and range validation for input house attributes.
* **Robust Error Handling**: Standardized HTTP exceptions preventing server crashes on bad data.
* **Interactive Documentation**: Auto-generated Swagger UI (`/docs`) for easy testing.
* **Batch Predictions**: Upload a bulk CSV file and instantly download a predicted pricing report.

## 🛠️ Tech Stack
* Python
* FastAPI & Uvicorn
* Scikit-Learn & Joblib
* Pandas & Pydantic

