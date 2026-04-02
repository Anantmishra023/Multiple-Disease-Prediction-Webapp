🩺 Multiple Disease Prediction System

A Machine Learning-based web application that predicts multiple diseases using user health inputs. Built with Python, Streamlit, and ML models, this system provides quick and interactive health insights.

🚀 Features
🔍 Predicts multiple diseases:
Diabetes
Heart Disease
Lung Cancer
General Disease (based on symptoms)


📊 Real-time prediction using trained ML models
🧠 Uses multiple algorithms (XGBoost, Scikit-learn models)
💻 Interactive UI built with Streamlit
📁 Clean project structure with modular code
📈 Displays results with insights and precautions


🛠️ Tech Stack
Frontend: Streamlit
Backend: Python
Machine Learning: Scikit-learn, XGBoost
Libraries: Pandas, NumPy, Joblib
Models: Pre-trained .sav and .json ML models


📂 Project Structure
Multiple-Disease-Prediction-Webapp/
│
├── Frontend/
│   ├── app.py / app2.py        # Main Streamlit app
│   ├── code/                  # Helper functions & ML logic
│   ├── data/                  # Datasets & disease info
│   ├── models/                # Trained ML models
│   └── requirements.txt       # Dependencies
│
├── code/PIMA/                 # ML training pipeline
└── README.md


⚙️ How It Works
User inputs health data (symptoms or medical parameters)
Input is processed into model-compatible format
Pre-trained ML models predict disease
System displays:
Prediction result
Confidence level
Description & precautions

🧪 ML Models Used
XGBoost (General disease prediction)
Random Forest / Logistic Regression (Diabetes, Heart, etc.)
Pre-trained models loaded using Joblib
▶️ How to Run the Project
1️⃣ Clone the Repository
git clone https://github.com/your-username/Multiple-Disease-Prediction-Webapp.git
cd Multiple-Disease-Prediction-Webapp
2️⃣ Install Dependencies
pip install -r Frontend/requirements.txt
3️⃣ Run the Application
cd Frontend
streamlit run app2.py
4️⃣ Open in Browser
http://localhost:8501

📊 Example Use Cases
Early disease risk prediction
Educational ML project
Healthcare data analysis practice
Portfolio project for data science roles

⚠️ Disclaimer

This application is for educational purposes only and should not be used as a substitute for professional medical advice.

🚀 Future Improvements
Add more diseases
Improve model accuracy
Deploy on cloud (AWS / Heroku)
Add user authentication
Store prediction history

👨‍💻 Author

Anant Mishra
MCA Student | Aspiring Data Scientist & Full Stack Developer
