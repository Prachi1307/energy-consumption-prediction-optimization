⚡ Smart Appliance Energy Tracker

Machine Learning–Based Energy Consumption Prediction & Optimization System
The Smart Appliance Energy Tracker is an interactive web-based machine learning project that predicts household appliance energy consumption, calculates electricity cost, and provides optimization tips to help users reduce their energy usage. The system supports multiple appliances, seasonal variations, and user-defined usage hours, making it a realistic and practical energy-awareness tool.

🚀 Features

  1. Energy Prediction (ML Model):
  Predicts kWh usage using a Random Forest Regressor based on appliance type, hours used, and season.

  2. Cost Estimation:
  Automatically calculates the electricity bill based on predicted energy consumption.

  3. Multi-Appliance Support:
  Users can select multiple appliances at once and view the total energy and cost.

  Visual Insights:
  1. Heatmap showing appliance usage vs energy consumption
  Predicted vs Actual graph for model performance

  2. Optimization Tips:
  Detects high, moderate, or normal consumption and provides suggestions to reduce usage.

  3. Interactive Web App:
  Built using Streamlit for real-time predictions and visualizations.

📘 Project Overview

This project addresses the issue of users being unaware of the energy consumption of their appliances or the impact of their usage behavior on electricity bills.
The system predicts energy consumption using machine learning and provides a combined view of cost, seasonal impact, and optimization recommendations.
Multiple appliances can be analyzed simultaneously, making the tool suitable for households, small businesses, and students learning ML.

👥 End Users

This project benefits a wide range of people, including:
1. Households to reduce monthly electricity bills
2. Students to understand machine learning with a practical example
3. Small Businesses to monitor appliance-wise usage
4. Energy Auditors for quick visual analysis
5. Smart Home Developers who can integrate prediction models

🧠 Machine Learning Concepts Used

The system includes several easy-to-explain ML techniques:
1. RandomForestRegressor for predicting energy consumption
2. Train-Test Split to evaluate model performance
3. Model Accuracy Score for reliability
4. Predicted vs Actual visualization
5. Correlation heatmap for identifying relationships between appliance usage and energy consumption

🛠️ Technologies Used

1. Python, Pandas, NumPy
2. Machine Learning: RandomForestRegressor
3. Model Evaluation: Accuracy score + Predicted vs Actual graph
4. Visualization: Matplotlib and Seaborn
5. Web App: Streamlit

📂 Project Structure

├── energy_app.py        # Main Streamlit application
├── data/
│   └── energy_data.csv  # Dataset
├── models/
│   └── rf_model.pkl     # Trained Random Forest model
├── visuals/
│   ├── heatmap.png
│   └── pred_vs_actual.png
└── README.md

▶️ How to Run the Project

1. Clone the repository**
git clone https://github.com/your-username/Smart-Energy-Tracker.git
cd Smart-Energy-Tracker

2. Install dependencies**
pip install -r requirements.txt

3. Run Streamlit app**
streamlit run energy_app.py

4. Open the app**
Visit the URL shown in the terminal (usually):
http://localhost:8501

📊 Visual Outputs

The app generates the following:
* Heatmap of appliance usage
* Predicted vs Actual graph
* Total energy and cost calculations
* Seasonal impact insights
* Optimization suggestions

💡 Future Improvements

* Add IoT-based real-time energy tracking
* Enable users to upload their own datasets
* Add a dashboard for saving user history
* Enhance model accuracy with advanced ML techniques
