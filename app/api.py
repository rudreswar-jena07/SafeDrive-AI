# ==========================================
# SafeDrive-AI FastAPI Backend
# ==========================================

from fastapi import FastAPI
from pydantic import BaseModel

from app.predict import predict_accident_severity


# ==========================================
# Create FastAPI Application
# ==========================================

app = FastAPI(
    title="SafeDrive-AI",
    description="Road Accident Severity Prediction API",
    version="1.0"
)


# ==========================================
# Input Data Model
# ==========================================

class AccidentData(BaseModel):

    Day_of_week: str
    Age_band_of_driver: str
    Sex_of_driver: str
    Educational_level: str
    Vehicle_driver_relation: str
    Driving_experience: str
    Type_of_vehicle: str
    Owner_of_vehicle: str
    Service_year_of_vehicle: str
    Defect_of_vehicle: str
    Area_accident_occured: str
    Lanes_or_Medians: str
    Road_allignment: str
    Types_of_Junction: str
    Road_surface_type: str
    Road_surface_conditions: str
    Light_conditions: str
    Weather_conditions: str
    Type_of_collision: str
    Vehicle_movement: str
    Casualty_class: str
    Sex_of_casualty: str
    Age_band_of_casualty: str
    Casualty_severity: str
    Work_of_casuality: str
    Fitness_of_casuality: str
    Pedestrian_movement: str
    Cause_of_accident: str
    Time_period: str

    Number_of_vehicles_involved: int
    Number_of_casualties: int


# ==========================================
# Home Endpoint
# ==========================================

@app.get("/")
def home():

    return {
        "message": "SafeDrive-AI API is running!",
        "status": "success"
    }


# ==========================================
# Prediction Endpoint
# ==========================================

@app.post("/predict")
def predict(data: AccidentData):

    # Convert Pydantic object to dictionary
    accident_data = data.model_dump()

    # Make prediction
    prediction = predict_accident_severity(
        accident_data
    )

    return {
        "prediction": prediction
    }