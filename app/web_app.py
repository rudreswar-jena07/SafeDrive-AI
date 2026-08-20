# ==========================================
# SafeDrive-AI - Web Application
# ==========================================

import os
import sys
import pandas as pd
import streamlit as st


# ==========================================
# 1. Import Prediction Function
# ==========================================

APP_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

BASE_DIR = os.path.dirname(APP_DIR)

sys.path.insert(0, APP_DIR)

from predict import predict_accident_severity


# ==========================================
# 2. Load Dataset
# ==========================================

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "cleaned_accident_data.csv"
)

df = pd.read_csv(DATA_PATH)


# ==========================================
# 3. Page Configuration
# ==========================================

st.set_page_config(
    page_title="SafeDrive-AI",
    page_icon="🚗",
    layout="wide"
)


# ==========================================
# 4. Title
# ==========================================

st.title("🚗 SafeDrive-AI")

st.subheader(
    "Road Accident Severity Prediction System"
)

st.write(
    "Enter the accident details below to predict "
    "the expected accident severity using the "
    "trained XGBoost machine learning model."
)


# ==========================================
# 5. Helper Function
# ==========================================

def get_options(column):

    values = (
        df[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    values.sort()

    return values


# ==========================================
# 6. Accident Information
# ==========================================

st.header("📋 Accident Information")

col1, col2 = st.columns(2)


with col1:

    day_of_week = st.selectbox(
        "Day of week",
        get_options("Day_of_week")
    )

    time_value = st.time_input(
        "Accident time"
    )

    weather_conditions = st.selectbox(
        "Weather conditions",
        get_options("Weather_conditions")
    )

    light_conditions = st.selectbox(
        "Light conditions",
        get_options("Light_conditions")
    )

    road_surface_type = st.selectbox(
        "Road surface type",
        get_options("Road_surface_type")
    )

    road_surface_conditions = st.selectbox(
        "Road surface conditions",
        get_options("Road_surface_conditions")
    )

    number_of_vehicles = st.number_input(
        "Number of vehicles involved",
        min_value=1,
        max_value=20,
        value=2,
        step=1
    )

    number_of_casualties = st.number_input(
        "Number of casualties",
        min_value=1,
        max_value=20,
        value=1,
        step=1
    )


with col2:

    age_band_driver = st.selectbox(
        "Driver age band",
        get_options("Age_band_of_driver")
    )

    sex_driver = st.selectbox(
        "Sex of driver",
        get_options("Sex_of_driver")
    )

    educational_level = st.selectbox(
        "Educational level",
        get_options("Educational_level")
    )

    driving_experience = st.selectbox(
        "Driving experience",
        get_options("Driving_experience")
    )

    type_of_vehicle = st.selectbox(
        "Type of vehicle",
        get_options("Type_of_vehicle")
    )

    vehicle_movement = st.selectbox(
        "Vehicle movement",
        get_options("Vehicle_movement")
    )

    type_of_collision = st.selectbox(
        "Type of collision",
        get_options("Type_of_collision")
    )

    cause_of_accident = st.selectbox(
        "Cause of accident",
        get_options("Cause_of_accident")
    )


# ==========================================
# 7. Additional Information
# ==========================================

st.header("🔎 Additional Details")

col3, col4 = st.columns(2)


with col3:

    vehicle_driver_relation = st.selectbox(
        "Vehicle driver relation",
        get_options("Vehicle_driver_relation")
    )

    owner_of_vehicle = st.selectbox(
        "Owner of vehicle",
        get_options("Owner_of_vehicle")
    )

    service_year_vehicle = st.selectbox(
        "Service year of vehicle",
        get_options("Service_year_of_vehicle")
    )

    defect_vehicle = st.selectbox(
        "Defect of vehicle",
        get_options("Defect_of_vehicle")
    )

    area_accident = st.selectbox(
        "Area accident occurred",
        get_options("Area_accident_occured")
    )

    lanes_medians = st.selectbox(
        "Lanes or medians",
        get_options("Lanes_or_Medians")
    )

    road_alignment = st.selectbox(
        "Road alignment",
        get_options("Road_allignment")
    )

    type_junction = st.selectbox(
        "Type of junction",
        get_options("Types_of_Junction")
    )


with col4:

    casualty_class = st.selectbox(
        "Casualty class",
        get_options("Casualty_class")
    )

    sex_casualty = st.selectbox(
        "Sex of casualty",
        get_options("Sex_of_casualty")
    )

    age_band_casualty = st.selectbox(
        "Age band of casualty",
        get_options("Age_band_of_casualty")
    )

    casualty_severity = st.selectbox(
        "Casualty severity",
        get_options("Casualty_severity")
    )

    work_casuality = st.selectbox(
        "Work of casualty",
        get_options("Work_of_casuality")
    )

    fitness_casuality = st.selectbox(
        "Fitness of casualty",
        get_options("Fitness_of_casuality")
    )

    pedestrian_movement = st.selectbox(
        "Pedestrian movement",
        get_options("Pedestrian_movement")
    )


# ==========================================
# 8. Prediction Button
# ==========================================

st.divider()

st.subheader("🔮 Accident Severity Prediction")

if st.button(
    "🚨 Predict Accident Severity",
    use_container_width=True
):

    # Convert Streamlit time object
    # into HH:MM format
    time_string = time_value.strftime(
        "%H:%M"
    )

    # --------------------------------------
    # Prepare input data
    # --------------------------------------

    accident_data = {

        "Day_of_week": day_of_week,

        "Age_band_of_driver":
            age_band_driver,

        "Sex_of_driver":
            sex_driver,

        "Educational_level":
            educational_level,

        "Vehicle_driver_relation":
            vehicle_driver_relation,

        "Driving_experience":
            driving_experience,

        "Type_of_vehicle":
            type_of_vehicle,

        "Owner_of_vehicle":
            owner_of_vehicle,

        "Service_year_of_vehicle":
            service_year_vehicle,

        "Defect_of_vehicle":
            defect_vehicle,

        "Area_accident_occured":
            area_accident,

        "Lanes_or_Medians":
            lanes_medians,

        "Road_allignment":
            road_alignment,

        "Types_of_Junction":
            type_junction,

        "Road_surface_type":
            road_surface_type,

        "Road_surface_conditions":
            road_surface_conditions,

        "Light_conditions":
            light_conditions,

        "Weather_conditions":
            weather_conditions,

        "Type_of_collision":
            type_of_collision,

        "Vehicle_movement":
            vehicle_movement,

        "Casualty_class":
            casualty_class,

        "Sex_of_casualty":
            sex_casualty,

        "Age_band_of_casualty":
            age_band_casualty,

        "Casualty_severity":
            casualty_severity,

        "Work_of_casuality":
            work_casuality,

        "Fitness_of_casuality":
            fitness_casuality,

        "Pedestrian_movement":
            pedestrian_movement,

        "Cause_of_accident":
            cause_of_accident,

        # IMPORTANT:
        # predict.py converts this into
        # Hour, Minute and Time_period
        "Time":
            time_string,

        "Number_of_vehicles_involved":
            int(number_of_vehicles),

        "Number_of_casualties":
            int(number_of_casualties)
    }


    # ======================================
    # Make Prediction
    # ======================================

    try:

        result = predict_accident_severity(
            accident_data
        )

        st.success(
            f"### 🚨 Predicted Accident Severity: {result}"
        )

        if result == "Fatal injury":

            st.error(
                "⚠️ High severity accident prediction."
            )

        elif result == "Serious Injury":

            st.warning(
                "⚠️ Serious accident prediction."
            )

        else:

            st.info(
                "ℹ️ Slight injury accident prediction."
            )


    except Exception as e:

        st.error(
            "Prediction failed."
        )

        st.exception(e)