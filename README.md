# MediTrack Healthcare Analytics Dashboard
## Project Report

https://meditrack-dashboard-xapppbrse7srhpsigdfxoeh.streamlit.app/

---

# 1. Introduction

Healthcare organizations generate large volumes of appointment and patient data every day. However, much of this data remains underutilized without proper analytical tools. The MediTrack Healthcare Analytics Dashboard is designed to transform raw appointment data into meaningful insights for hospital management.

The system provides an interactive analytics platform that enables decision-makers to monitor operational performance, identify patterns in appointment attendance, detect departments with high no-show rates, and analyze revenue generation across cities.

In addition to descriptive analytics, the dashboard also integrates a machine learning model to predict the likelihood of patient no-shows, enabling proactive patient reminder strategies and improved resource utilization.

The application is built using Python and Streamlit, providing a user-friendly interface with interactive visualizations powered by Plotly and data analysis performed using Pandas and NumPy.

---

# 2. Objectives of the Project

The main objectives of this project are:

- Create an interactive healthcare analytics dashboard
- Monitor appointment performance across multiple clinics and cities
- Analyze revenue distribution across departments and locations
- Identify doctors and departments with high no-show rates
- Study temporal patterns in appointment bookings
- Predict patient no-show probability using machine learning
- Assist healthcare management in making data-driven decisions

---

# 3. Technology Stack

Technology | Purpose
-----------|--------
Python | Core programming language
Streamlit | Web dashboard framework
Pandas | Data processing and analysis
NumPy | Numerical operations
Plotly | Interactive data visualization
Scikit-learn | Machine learning library
RandomForestClassifier | No-show prediction model

---

# 4. Dataset Description

Because real healthcare data is sensitive, a synthetic dataset was generated using a Python script.

The dataset simulates appointment records across several cities and clinics.

Key dataset fields include:

- city
- clinic_name
- department
- doctor_name
- seniority
- consultation_fee
- patient_id
- appointment_date
- appointment_hour
- weekday
- status
- revenue
- is_returning
- is_no_show

The dataset contains approximately 12,000 simulated appointments across the year 2024.

---

# 5. Dashboard Features

The dashboard is divided into four main analytical modules.

---

# 5.1 Executive KPI Overview

This section provides a high-level summary of operational performance.

Displayed KPIs include:

- Total appointments
- Completed appointments
- Cancelled appointments
- No-show appointments
- Total revenue

These metrics give hospital management a quick overview of clinic activity and patient engagement.

Revenue by city is displayed using a bar chart that allows management to identify the most profitable locations.

Department performance metrics include:

- number of appointments
- department revenue
- department no-show rate

An alert system highlights underperforming departments when the no-show rate exceeds a defined threshold.

---

# 5.2 Department and Doctor Performance

This module provides deeper operational analysis.

Department no-show rates are displayed using a bar chart that compares missed appointments across departments.

Doctor performance is evaluated using a table that ranks doctors based on:

- number of appointments
- no-show rate
- generated revenue

A risk alert is triggered if a doctor has an unusually high no-show rate.

A revenue leaderboard highlights the top-performing doctors.

This helps management recognize high-performing staff and detect operational issues.

---

# 5.3 Appointment Trend Analysis

Trend analysis helps clinics understand appointment demand patterns.

Monthly appointment trends are displayed using a line chart that shows appointment volumes throughout the year.

This helps identify seasonal demand patterns.

Weekday appointment distribution is shown using a bar chart that highlights which days receive the most appointments.

An appointment heatmap visualizes the density of appointments based on day of week and hour of day.

This helps clinics identify peak hours and optimize scheduling.

A pie chart shows the distribution of appointment statuses:

- completed
- cancelled
- no-show

This provides a clear view of patient attendance behavior.

---

# 5.4 No-Show Prediction Model

The dashboard includes a machine learning model that predicts the likelihood of patient no-shows.

Model used:

Random Forest Classifier

The model analyzes the following features:

- appointment hour
- department
- weekday
- patient type (new or returning)
- city

Workflow of the prediction system:

1. Historical appointment data is loaded.
2. The dataset is split into training and testing sets.
3. Categorical variables are encoded using OneHotEncoder.
4. The Random Forest model is trained on the data.
5. The model predicts the probability of a no-show.

Prediction results are categorized into three levels:

Low Risk  
Moderate Risk  
High Risk  

Based on the predicted risk, the system recommends reminder strategies:

Low Risk → Standard reminder  
Moderate Risk → Strong reminder 24 hours before appointment  
High Risk → SMS + WhatsApp + phone call reminder

The dashboard also displays feature importance, showing which variables most influence no-show predictions.

---

# 6. System Workflow

The system follows the workflow below:

1. Synthetic dataset generation using generate_data.py
2. Data loading into the Streamlit application
3. User filtering using sidebar controls
4. Data aggregation using Pandas
5. Visualization generation using Plotly
6. Machine learning prediction using Random Forest
7. Decision support through risk alerts and recommendations

This pipeline converts raw data into actionable insights for management.

---

# 7. User Interaction Flow

User workflow within the dashboard:

1. Open the dashboard
2. Apply filters for city, department, seniority, or appointment status
3. View high-level KPIs in the Executive Overview
4. Analyze department and doctor performance
5. Explore appointment trends
6. Use the prediction module to estimate no-show risk

This design allows users to move from general insights to detailed analysis.

---

# 8. Advantages of the System

The MediTrack dashboard offers several benefits:

- improved operational visibility
- data-driven decision-making
- identification of high-risk appointment patterns
- better patient engagement strategies
- optimized staff scheduling
- improved revenue analysis
- predictive healthcare analytics

---

# 9. Limitations

Current limitations include:

- synthetic dataset instead of real hospital data
- limited predictive features
- machine learning accuracy may vary with real-world data
- no direct integration with hospital databases

---

# 10. Future Improvements

The system can be enhanced with several improvements.

Real-Time Data Integration  
Connect the dashboard directly to hospital information systems.

Advanced Machine Learning Models  
Implement models such as XGBoost or deep learning networks.

Patient Behavior Analytics  
Include demographic data, travel distance, and waiting time.

Automated Reminder System  
Send automated reminders through SMS, email, or WhatsApp.

Advanced Evaluation Metrics  
Include precision, recall, F1-score, and ROC-AUC.

Multi-Hospital Network Support  
Allow monitoring of multiple hospitals within a network.

Mobile Dashboard  
Develop a mobile-friendly version for administrators.

Role-Based Access Control  
Different dashboards for administrators, doctors, and managers.

AI Scheduling Optimization  
Recommend optimal appointment slots automatically.

Patient Retention Analysis  
Track long-term patient engagement patterns.

---

# 11. Conclusion

The MediTrack Healthcare Analytics Dashboard demonstrates how data analytics and machine learning can improve healthcare management.

By transforming raw appointment data into actionable insights, the system enables hospital administrators to monitor performance, identify inefficiencies, and proactively manage patient attendance.

The addition of predictive analytics enhances decision-making by identifying patients likely to miss appointments and recommending appropriate reminder strategies.

With future improvements and integration with real hospital systems, this dashboard could evolve into a powerful healthcare intelligence platform supporting large hospital networks.
