⚕️  Heart Disease Risk Predictor
This is a full-stack machine learning application that predicts the probability of heart disease based on patient clinical data. The project features a FastAPI backend for model inference and a Streamlit frontend for an interactive user experience.

📁 Project Structure
backend/: Contains the FastAPI application (main.py), prediction logic (predcitor.py), and the model training script (training.py).

frontend/: The Streamlit web application (app.py).

dataset/: Contains the heart.csv file used for training and evaluation.

model_dir/: Stores the serialized Random Forest pipeline (.joblib).

notebook_files/: Contains the Jupyter notebook used for initial data exploration and prototyping.

.env: Stores environment variables (like your API URL).

🚀 Getting Started
1. Prerequisites
Ensure you have Python 3.9+ installed. It is highly recommended to use a virtual environment.

2. Installation
Clone the repository and install the required dependencies:

Bash
pip install -r requirements.txt
3. Environment Setup
Create a .env file in the root directory (refer to env_template.txt) and add your backend API URL:

Plaintext
API_URL=http://127.0.0.1:8000/predict
4. Training the Model
If you haven't generated the model file yet, run the training script:

Bash
python backend/training.py
This will save the trained pipeline to model_dir/heart_disease_rf_pipeline_v1.joblib.

🛠️ Usage
To run the application, you need to start both the backend and the frontend.

Step 1: Start the Backend (FastAPI)
Navigate to the root and run:

Bash
uvicorn backend.main:app --reload
The API will be available at http://127.0.0.1:8000.

Step 2: Start the Frontend (Streamlit)
Open a new terminal and run:

Bash
streamlit run frontend/app.py
The dashboard will open automatically in your browser.

📊 Machine Learning Model
The project utilizes a Random Forest Classifier pipeline.

Input Features: Age, Sex, Chest Pain Type (cp), Resting Blood Pressure, Cholesterol, Fasting Blood Sugar, Resting ECG, Max Heart Rate, etc.

Output: Heart Disease Probability (0.0 to 1.0) and Diagnosis (Presence/Absence).

