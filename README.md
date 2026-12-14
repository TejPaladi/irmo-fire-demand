# Irmo Fire Station Demand Prediction  
**Project B – CSCE580 (Fall 2025)**  
**Live App:** https://irmo-fire-demand.streamlit.app  

This project builds a Streamlit web application that analyzes Irmo Fire Station's incident demand and the impact of weather conditions.  
The app provides hourly seasonality patterns, weather relationships, response-time analysis, and simple next-week forecasts.

The main goal is to give users an interactive tool where they can upload incident and weather datasets and instantly view insights without running Python manually.

---

## Project Contents

```
irmo-fire-demand/
│
├── Code/
│   ├── app.py
│   ├── get_weatherdata.ipynb
│   └── .streamlit/
│
├── Data/
│   ├── incidents.csv
│   └── weather.csv
│
├── README.md
└── requirements.txt
```

---

## What the Application Does

### **1. Default Heatmap on Home Page**  
When the app loads, it automatically displays a **Naive Seasonal (hour × day) heatmap** so users immediately see demand patterns.

---

### **2. Automatic Default Dataset Loading**  
Without uploading anything, the app loads:

- `Data/incidents.csv`  
- `Data/weather.csv`

Users may still upload new datasets from the left sidebar if they want to analyze different files.

---

### **3. Incident Demand Analysis**
The app provides:

- Hour × day demand heatmaps  
- Weather impact (Rain × Temperature)  
- Scenario-based forecasts using Random Forest  
- Adjustable thresholds for temperature and rain  
- Downloadable heatmaps  

---

### **4. Response-Time Analysis**
The app computes response times using incident timestamps and provides:

- Weather impact on response time  
- Hour × day heatmaps  
- Model evaluation (e.g., Tweedie, Random Forest)

---

### **5. Model Evaluation (Counts)**
Models tested on a hold-out month include:

- Naive Seasonal baseline  
- Poisson Regressor  
- Tweedie Regressor  
- Random Forest  
- Gradient-Boosting Models  

MAE and RMSE metrics are shown in a comparison table.

---

## How to Use the App

### **1. (Optional) Upload New Datasets**  
Use the sidebar to upload a new incident CSV or weather CSV.

### **2. Adjust Settings**
You can configure:

- Timestamp column  
- Rain/temperature bin thresholds  
- Train months & test month  
- Weather scenario for next week  
- Enable/disable numeric annotations on heatmaps  

### **3. View Results**
- Default heatmap appears immediately  
- Click **Run** to generate all results:  
  - Demand heatmaps  
  - Scenario forecasts  
  - Response-time analysis  
  - Model evaluation  

---

## Models & Methods

### **Forecasting Models**
- Random Forest  
- Tweedie Regressor  
- Poisson Regressor  
- Gradient Boosting Models  

### **Response-Time Models**
Predict response minutes using hour, day, and weather data.

---

## Deployment

This project is deployed on **Streamlit Cloud**.

### **Run the app locally**
```bash
cd Code
pip install -r ../requirements.txt
streamlit run app.py
```

---

## Results Summary

- Clear daily and hourly seasonality  
- Weather (especially rain) affects incident counts  
- Scenario forecasts give insight into next week demand  
- Response-time variation explained partially by weather  
- Random Forest performs best overall for counts prediction  

---

## Author  
**Sai Teja Paladi**  
University of South Carolina  
CSCE580 – Fall 2025
