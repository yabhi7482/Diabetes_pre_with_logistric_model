# 🩺 Diabetes Prediction using Logistic Regression

A machine learning project that predicts whether a person has diabetes based on health data such as age, BMI, HbA1c level and blood glucose level. The trained model is served through an interactive **Streamlit** web app.

## 🔗 Live Demo

[Open the app](YOUR_STREAMLIT_APP_LINK)

## 📌 Features

- Exploratory Data Analysis (missing values, summary statistics, target distribution, correlation heatmap)
- Data preprocessing: one-hot encoding, train-test split, feature scaling
- Logistic Regression model with class weights to handle class imbalance
- Evaluation using Accuracy, Precision, Recall and F1-Score
- Train vs test comparison to check overfitting
- Streamlit UI for real-time prediction with probability score

## 📊 Dataset

[Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) from Kaggle.

| Feature | Description |
|---|---|
| `gender` | Male / Female / Other |
| `age` | Age of the patient |
| `hypertension` | 0 = No, 1 = Yes |
| `heart_disease` | 0 = No, 1 = Yes |
| `smoking_history` | never, former, current, not current, ever, No Info |
| `bmi` | Body Mass Index |
| `HbA1c_level` | Average blood sugar level over the past 2-3 months |
| `blood_glucose_level` | Current blood glucose level |
| `diabetes` | Target: 0 = Not diabetic, 1 = Diabetic |

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Model

- **Algorithm:** Logistic Regression (`class_weight={0: 1, 1: 3}`)
- **Preprocessing:** `get_dummies` for `gender` and `smoking_history`, `StandardScaler` for features
- **Split:** 67% train / 33% test (`random_state=42`)

## 📈 Results

| Metric | Score |
|---|---|
| Accuracy | 0.94 |
| Precision | 0.65 |
| Recall |0.71 |
| F1-Score |0.68|

> In medical problems, **Recall** matters most, because missing a diabetic patient is risky.

## 📁 Project Structure

```
diabetes-prediction-app/
├── app.py                                              # Streamlit app
├── Diabetes_Prediction_using_Logistic_Regression.ipynb # Training notebook
├── logistric.pkl                                       # Trained model
├── scaler.pkl                                          # Fitted StandardScaler
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/diabetes-prediction-app.git
cd diabetes-prediction-app
pip install -r requirements.txt
streamlit run app.py
```

## 🖥️ How to Use

1. Enter the patient's details (gender, age, BMI, smoking history, hypertension, heart disease, HbA1c, blood glucose).
2. Click **Predict**.
3. The app shows the prediction (Diabetic / Not Diabetic) and the probability of diabetes.

## ⚠️ Disclaimer

This project is for learning and demonstration only. It is **not** a medical diagnosis tool. Please consult a doctor for any health concerns.

## 👤 Author

**Abhishek Yadav**
