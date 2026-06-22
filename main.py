from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field 
import joblib
import pandas as pd
import io


app=FastAPI()

model=joblib.load("house_model.joblib")
features=joblib.load("house_features.joblib")
class HouseFeatures(BaseModel):
    MedInc:float =Field(gt=0, description="Media Income of Neighbourhood")
    HouseAge:float=Field(gt=0, description="Average age of House")
    AveRooms:float=Field(gt=0, description="Average of rooms")
    AveBedrms:float=Field(gt=0, description="Average of bedrooms")
    Population:float=Field(gt=0, description="Total Population")
    AveOccup:float=Field(gt=0, description="Average of Accupacy")
    Latitude:float=Field(gt=32,le=42, description="Latitude")
    Longitude:float=Field(gt=-125, le=  -114, description="Longitude")

@app.get("/")
def home():
    return {
        "message":"California House Prediction API",
        "status":"running",
        "endpoint":"send post request to /predict"
    }

@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "RandomForestRegressor",
        "features":features,
        "avg_error": "$39,000"
    }

@app.get("/predict")
def predict(house: HouseFeatures):
    try:
        input_data=pd.DataFrame([{
            "MedInc":house.MedInc,
            "HouseAge":house.HouseAge,
            "AveRooms":house.AveRooms,
            "AveBedrms":house.AveBedrms,
            "Population":house.Population,
            "AveOccup":house.AveOccup,
            "Latitude":house.Latitude,
            "Longitude":house.Longitude
        }])

        predicted = model.predic(input)[0]
        price_usd = predicted*100000

        return {
            "predicted_price":f"${price_usd:,.0f}",
            "predicted_price_short":f"${predicted:.2f} hundred thousands",
            "fidence_range":f"${price_usd-39000:,.0f} to ${price_usd+39000:,.0f}"
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction Failed : {str(e)}"
        )

@app.post("/predict-file")
async def predict_file(file:UploadFile=File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            deatil="Please upload only CSV file"
        )
    contents = await file.read()
    df=pd.DataFrame(io.BytesIO(contents))

    required_columns=[
            "MedInc",
            "HouseAge"
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]
    missing_columns=[col for col in required_columns
                     if col not in df.columns]
    
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"These columns are missing in your file {missing_columns}"
        )
    
    if len(df)==0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file has no data rows"
        )
    
    try:
        predictions = model.predict(df[required_columns])
        df["predicted_columns_usd"]=df["predicted_columns_usd"].apply(lambda x: f"${x:,.0f}")

        output=df.to_csv(index=False)

        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={
                "Content-Disposition":"attachment; filename=predictions.csv"
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
             detail=f"Prediction failed: {str(e)}"
        )
