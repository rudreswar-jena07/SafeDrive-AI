# ==========================================
# SafeDrive-AI - User Input Prediction
# ==========================================

import os
import joblib
import pandas as pd


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "final_xgboost.pkl"
)

ENCODER_PATH = os.path.join(
    BASE_DIR, "models", "label_encoder.pkl"
)

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR, "models", "preprocessor.pkl"
)


# ==========================================
# 2. Load Saved Files
# ==========================================

model = joblib.load(MODEL_PATH)

label_encoder = joblib.load(
    ENCODER_PATH
)

preprocessor = joblib.load(
    PREPROCESSOR_PATH
)

print("All model files loaded successfully!")


# ==========================================
# 3. Convert Time to Time Period
# ==========================================

def get_time_period(hour):

    if 0 <= hour <= 5:
        return "Night"

    elif 6 <= hour <= 11:
        return "Morning"

    elif 12 <= hour <= 17:
        return "Afternoon"

    elif 18 <= hour <= 23:
        return "Evening"

    else:
        raise ValueError(
            "Hour must be between 0 and 23."
        )


# ==========================================
# 4. Prediction Function
# ==========================================

def predict_accident_severity(input_data):

    # Convert input dictionary to DataFrame
    input_df = pd.DataFrame([input_data])

    # --------------------------------------
    # Convert Time → Hour, Minute,
    # and Time_period
    # --------------------------------------

    if "Time" in input_df.columns:

        time_value = str(
            input_df.loc[0, "Time"]
        ).strip()

        try:

            time_parts = time_value.split(":")

            hour = int(time_parts[0])
            minute = int(time_parts[1])

            # Validate time
            if hour < 0 or hour > 23:
                raise ValueError

            if minute < 0 or minute > 59:
                raise ValueError

        except (ValueError, IndexError):

            raise ValueError(
                "Time must be in HH:MM or HH:MM:SS format."
            )

        # Create Hour
        input_df["Hour"] = hour

        # Create Minute
        input_df["Minute"] = minute

        # Create Time_period
        input_df["Time_period"] = (
            get_time_period(hour)
        )

        # Remove original Time
        input_df = input_df.drop(
            columns=["Time"]
        )

    # --------------------------------------
    # Match preprocessor columns exactly
    # --------------------------------------

    expected_columns = list(
        preprocessor.feature_names_in_
    )

    input_df = input_df[
        expected_columns
    ]

    # --------------------------------------
    # Preprocess
    # --------------------------------------

    processed_data = (
        preprocessor.transform(input_df)
    )

    # --------------------------------------
    # Make prediction
    # --------------------------------------

    prediction = model.predict(
        processed_data
    )

    # Convert encoded prediction back
    # to original class name
    predicted_class = (
        label_encoder.inverse_transform(
            prediction.astype(int)
        )[0]
    )

    return predicted_class


# ==========================================
# 5. Get User Input
# ==========================================

def get_user_input():

    print("\n==========================================")
    print("       SAFEDRIVE-AI ACCIDENT INPUT")
    print("==========================================")

    data = {}

    data["Day_of_week"] = input(
        "Day of week: "
    )

    data["Age_band_of_driver"] = input(
        "Driver age band: "
    )

    data["Sex_of_driver"] = input(
        "Sex of driver: "
    )

    data["Educational_level"] = input(
        "Educational level: "
    )

    data["Vehicle_driver_relation"] = input(
        "Vehicle driver relation: "
    )

    data["Driving_experience"] = input(
        "Driving experience: "
    )

    data["Type_of_vehicle"] = input(
        "Type of vehicle: "
    )

    data["Owner_of_vehicle"] = input(
        "Owner of vehicle: "
    )

    data["Service_year_of_vehicle"] = input(
        "Service year of vehicle: "
    )

    data["Defect_of_vehicle"] = input(
        "Defect of vehicle: "
    )

    data["Area_accident_occured"] = input(
        "Area accident occurred: "
    )

    data["Lanes_or_Medians"] = input(
        "Lanes or medians: "
    )

    data["Road_allignment"] = input(
        "Road alignment: "
    )

    data["Types_of_Junction"] = input(
        "Type of junction: "
    )

    data["Road_surface_type"] = input(
        "Road surface type: "
    )

    data["Road_surface_conditions"] = input(
        "Road surface conditions: "
    )

    data["Light_conditions"] = input(
        "Light conditions: "
    )

    data["Weather_conditions"] = input(
        "Weather conditions: "
    )

    data["Type_of_collision"] = input(
        "Type of collision: "
    )

    data["Vehicle_movement"] = input(
        "Vehicle movement: "
    )

    data["Casualty_class"] = input(
        "Casualty class: "
    )

    data["Sex_of_casualty"] = input(
        "Sex of casualty: "
    )

    data["Age_band_of_casualty"] = input(
        "Age band of casualty: "
    )

    data["Casualty_severity"] = input(
        "Casualty severity: "
    )

    data["Work_of_casuality"] = input(
        "Work of casualty: "
    )

    data["Fitness_of_casuality"] = input(
        "Fitness of casualty: "
    )

    data["Pedestrian_movement"] = input(
        "Pedestrian movement: "
    )

    data["Cause_of_accident"] = input(
        "Cause of accident: "
    )

    # --------------------------------------
    # Time input
    # --------------------------------------

    data["Time"] = input(
        "Time (HH:MM, example 14:30): "
    )

    # --------------------------------------
    # Numerical inputs
    # --------------------------------------

    data["Number_of_vehicles_involved"] = int(
        input(
            "Number of vehicles involved: "
        )
    )

    data["Number_of_casualties"] = int(
        input(
            "Number of casualties: "
        )
    )

    return data


# ==========================================
# 6. Main Program
# ==========================================

if __name__ == "__main__":

    print("\nSafeDrive-AI is ready!")

    accident_data = get_user_input()

    result = predict_accident_severity(
        accident_data
    )

    print("\n==========================================")
    print("       PREDICTION RESULT")
    print("==========================================")

    print(
        "Predicted Accident Severity:",
        result
    )

    print("==========================================")