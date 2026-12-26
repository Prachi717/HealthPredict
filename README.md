# HealthPredict – A Machine Learning Based Symptom-to-Disease Prediction Web Application

## About the Project 
HealthPredict is a machine learning-based web application that predicts possible disease categories based on symptoms selected by the user.
The project demonstrates how machine learning can be used to analyse complex symptom patterns across **230 detailed medical symptoms** and classify them into possible disease categories through a simple, fast, and user-friendly web interface.
Alongside probability-ranked predictions, the application also provides actionable clinical guidance—including condition overviews, specialist recommendations, precautions, and basic home remedies. 
This project is developed as part of the Master of Computer Applications (MCA) academic curriculum.

## Features - 
- **Real-Time Symptom Search & Selection:** Search, filter, and select multiple symptoms across **230 binary symptom features** with live selection counting and quick bulk Real-Time Symptom Search & Selection:** Search, filter, and select multiple symptoms across **230 binary symptom features** with live selection counting and quick bulk controls (*Select Visible / Clear All*). 
- **Client-Side Form Validation:** Prevents empty submissions before sending requests to the backend. 
- **Top-3 Probability Ranking:** Displays the top three model-generated disease predictions along with visual confidence percentages using `predict_proba()`. 
- **Actionable Medical Guidance:** Uses a structured JSON knowledge base (`disease_info.json`) to display a condition overview, recommended specialist doctor, precautions, and basic home remedies for the predicted disease.  
- **Selected Symptom Summary:** View all user-selected symptoms alongside the prediction results. 
- **4-Model Performance Comparison:** Benchmark and compare **Logistic Regression**, **Linear SVM**, **Decision Tree**, and **Random Forest** classifiers using standard evaluation metrics (Accuracy, Precision, Recall, and F1-Score**). 
- **Model Evaluation Dashboard:** View model comparison and evaluation results directly on the `/analysis` page.

## Model Performance Summary 
Four classification algorithms were trained and evaluated on the preprocessed symptom-disease dataset: 
| Model | Accuracy | Precision | Recall | F1-Score | Role | 
| :--- | :---: | :---: | :---: | :---: | :--- | 
| **Logistic Regression** | **89.69%** | **90.15%** | **89.69%** | **89.75%** | **Selected Primary Model** | 
| Linear SVM | 89.44% | 90.12% | 89.44% | 89.56% | Benchmarked | 
| Decision Tree | 87.86% | 88.02% | 87.86% | 87.86% | Benchmarked | 
| Random Forest | 82.74% | 87.20% | 82.74% | 83.70% | Benchmarked |

*(Logistic Regression achieved the highest overall performance and was serialized for real-time web inference.)* 

## Technologies Used 
- **Programming Language:** Python 
- **Web Framework:** Flask (with Jinja2 templating) 
- **Machine Learning:** Scikit-learn, NumPy, Pandas, SciPy 
- **Model Serialization:** Joblib / Pickle (`.pkl`) 
- **Frontend:** HTML5, CSS3, Vanilla JavaScript 
- **Knowledge Base:** Structured JSON (`disease_info.json`) 

## Project Workflow 
1. **User Input:** The user searches and selects symptoms on `index.html`; Vanilla JavaScript handles live filtering, counting, and validation.
2. **Backend Processing:** Flask (`web/app.py`) converts the selected symptoms into a 230-element binary feature vector.
3. **ML Inference:** The pre-trained Logistic Regression model (`.pkl`), loaded via `joblib`/`pickle`, predicts class probabilities and extracts the Top-3 conditions.
4. **Guidance Lookup:** Flask queries `disease_info.json` to fetch the condition overview, specialist recommendation, precautions, and home remedies.
5. **Result Rendering:** Jinja2 renders the ranked predictions and guidance cards on the results page.

## Future Scope
1. ​Adding symptom severity (Mild/Moderate/Severe) and duration weighting instead of binary inputs.​
2. Incorporating patient demographics (age, gender, medical history) for personalized predictions.​
3. Integrating multilingual and voice-based symptom input (Hindi/regional languages).
4. ​Adding user authentication, database storage, downloadable PDF health reports, and nearby specialist booking.

## Disclaimer​
This application is developed solely for educational and academic demonstration purposes as part of an MCA Minor Project. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider regarding any medical concerns.
