🚗 SafeDrive-AI
Road Accident Severity Prediction System

SafeDrive-AI is a machine learning-based system that predicts the severity of a road accident using accident-related factors such as driver information, road conditions, weather, vehicle information, casualty information, time, and other accident characteristics.

The system uses an XGBoost classifier and provides both a command-line prediction interface and a web application.

🎯 Project Objective

The objective of SafeDrive-AI is to predict accident severity into three categories:

Slight Injury
Serious Injury
Fatal Injury

The prediction can help demonstrate how machine learning can be applied to accident-risk analysis and severity classification.

🧠 Machine Learning Model

The final model used in this project is:

XGBoost Classifier

The model was selected after comparing model performance and experimenting with class weighting.

Current Model Performance
Accuracy: 83.4%
Macro Precision: 0.546
Macro Recall: 0.408
Macro F1-score: 0.434

Because the dataset is imbalanced, the model performs better on the Slight Injury class than on the minority Serious Injury and Fatal Injury classes. These limitations are considered when interpreting the results.

📊 Dataset

The project uses the Road Traffic Accident dataset containing accident information such as:

Day of week
Time
Driver age and sex
Educational level
Driving experience
Vehicle information
Road conditions
Weather conditions
Light conditions
Type of collision
Number of vehicles
Number of casualties
Casualty information
Cause of accident

The cleaned dataset contains 12,316 accident records.

⚙️ Preprocessing

The preprocessing pipeline handles:

Missing numerical values using median imputation
Missing categorical values using most-frequent imputation
Categorical variables using One-Hot Encoding
Unknown categorical values using handle_unknown="ignore"

Time information is converted into:

Hour
Minute
Time period

The trained preprocessing pipeline is saved and reused during prediction.

📁 Project Structure
SafeDrive-AI/
│
├── app/
│   ├── api.py
│   ├── predict.py
│   └── web_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── final_xgboost.pkl
│   ├── label_encoder.pkl
│   └── preprocessor.pkl
│
├── notebooks/
│   ├── EDA.ipynb
│   ├── preprocessing.ipynb
│   └── model_comparision.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│
├── .gitignore
├── README.md
└── requirements.txt
🌐 Web Application

The project includes a Streamlit web application where users can enter accident details and receive a predicted accident severity.

To start the web application:

streamlit run app/web_app.py

The application will open in the browser at the local Streamlit address shown in the terminal.

🔌 API

SafeDrive-AI also includes a FastAPI backend.

Start the API using:

uvicorn app.api:app --reload

The API can then be accessed through the local address shown in the terminal.

💻 Command-Line Prediction

The prediction script can also be run directly:

python app/predict.py

It accepts accident information from the terminal and returns the predicted accident severity.

📦 Installation

Clone the repository:

git clone <YOUR_GITHUB_REPOSITORY_URL>
cd SafeDrive-AI

Create a virtual environment:

python -m venv venv

Activate it on Windows:

.\venv\Scripts\Activate

Install the required packages:

pip install -r requirements.txt
🚀 Running the Project
Streamlit Web App
streamlit run app/web_app.py
FastAPI
uvicorn app.api:app --reload
Command Line
python app/predict.py
⚠️ Limitations

The dataset is imbalanced, with substantially fewer Serious Injury and Fatal Injury records than Slight Injury records. Therefore, accuracy alone does not fully describe model performance.

The system is intended as a machine learning project and decision-support demonstration, not as a replacement for professional accident investigation or emergency-response decisions.

🔮 Future Improvements

Possible future improvements include:

Improving minority-class prediction
Testing additional machine learning techniques
Hyperparameter optimization
More advanced class-imbalance handling
Adding prediction probability/confidence
Deploying the web application online
Adding accident-risk visualization
Integrating real-time external data through APIs
🛠️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
XGBoost
Joblib
FastAPI
Uvicorn
Streamlit
Jupyter Notebook
👨‍💻 Project Status

Status: Finalization and GitHub preparation

The trained XGBoost model, prediction system, API, and Streamlit web application are implemented and being prepared for final testing and GitHub publication.