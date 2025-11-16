import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="⚡ Smart Appliance Energy Tracker", layout="wide")
st.markdown("<h1 style='text-align: center; color: #ff4b4b;'>⚡ Smart Appliance Energy Tracker</h1>", unsafe_allow_html=True)

# Appliances & Power (kW)
appliances = ['Air Conditioning', 'Refrigerator', 'Washing Machine', 'Heater', 'TV', 'Computer']
power_dict = {'Air Conditioning':1.5, 'Refrigerator':0.2, 'Washing Machine':0.5,
              'Heater':2.0, 'TV':0.1, 'Computer':0.2}

# Recommended max daily energy for each appliance (for optimization tips)
energy_threshold = {'Air Conditioning':15, 'Refrigerator':4, 'Washing Machine':8, 
                    'Heater':20, 'TV':2, 'Computer':2}
seasons = ['Winter','Spring','Summer','Fall']
season_factor = {'Winter':1.0, 'Spring':1.0, 'Summer':1.05, 'Fall':1.0}

# User Input
st.subheader("🔧 Select Appliance(s) & Season")
col1, col2 = st.columns([1,2])

with col1:
    selected_appliances = st.multiselect("Choose Appliance(s):", appliances, default=appliances[:1])
    selected_season = st.selectbox("Select Season:", seasons)
    hours_dict = {}
    for appl in selected_appliances:
        hours_dict[appl] = st.slider(f"{appl} Hours Used:", 0.0, 24.0, 5.0)

# Temperature for season
temp = {'Winter': np.random.uniform(15,20), 'Spring': np.random.uniform(18,25),
        'Summer': np.random.uniform(25,35), 'Fall': np.random.uniform(18,28)}[selected_season]

# Deterministic Energy Calculation (for optimization tips)
deterministic_energy = {}
total_energy = 0
for appl in selected_appliances:
    energy = power_dict[appl] * hours_dict[appl] * season_factor[selected_season]
    deterministic_energy[appl] = round(energy,2)
    total_energy += energy
cost = total_energy * 10  

# Display Cards
with col2:
    st.markdown(f"""
    <div style="display:flex; gap:15px; flex-wrap: wrap;">
        <div style="background-color:#ffd699; padding:15px; border-radius:10px; flex:1;">
            <h3>⚡ Total Energy Used</h3>
            <h2>{total_energy:.2f} kWh</h2>
        </div>
        <div style="background-color:#99d6ff; padding:15px; border-radius:10px; flex:1;">
            <h3>💰 Total Cost</h3>
            <h2>₹{cost:.2f}</h2>
        </div>
        <div style="background-color:#ff9999; padding:15px; border-radius:10px; flex:1;">
            <h3>🌡 Temperature</h3>
            <h2>{temp:.1f}°C</h2>
        </div>
        <div style="background-color:#ccffcc; padding:15px; border-radius:10px; flex:1;">
            <h3>🍂 Season</h3>
            <h2>{selected_season}</h2>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Optimization Tips (appliance-specific thresholds)
st.subheader("💡 Optimization Tip")
for appl in selected_appliances:
    energy_val = deterministic_energy[appl]
    threshold = energy_threshold[appl]
    if hours_dict[appl] == 0:
        st.info(f"{appl}: ⚠ Appliance not used, energy consumption is zero ✅")
    elif energy_val > threshold:
        st.warning(f"{appl}: ⚠ High consumption ⏱️ Tips: Reduce hours, use energy-saving mode, unplug when not in use")
    elif energy_val < threshold*0.2:
        st.success(f"{appl}: ⚠ Low consumption ✅")
    else:
        st.info(f"{appl}: ⚠ Normal consumption 👍")

# Random Forest Model (trained on deterministic energy)
st.subheader("📈 ML Prediction: Random Forest Energy Estimation")

# Training data
train_samples = []
for appl in appliances:
    for h in range(0,25):
        for s in seasons:
            t = np.random.uniform(15,35)
            energy = power_dict[appl] * h * season_factor[s]
            train_samples.append([appl,h,t,s,energy])

df_train = pd.DataFrame(train_samples, columns=['Appliance','Hours','Temperature','Season','Energy'])
X_train_data = df_train[['Appliance','Hours','Temperature','Season']]
y_train_data = df_train['Energy']

ct = ColumnTransformer([('onehot', OneHotEncoder(sparse_output=False), ['Appliance','Season'])], remainder='passthrough')
X_trans = ct.fit_transform(X_train_data)

X_train_split, X_test_split, y_train_split, y_test_split = train_test_split(X_trans, y_train_data, test_size=0.2, random_state=42)

rf_model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)
rf_model.fit(X_train_split, y_train_split)

# Batch prediction for multiple appliances
input_list = [[appl, hours_dict[appl], temp, selected_season] for appl in selected_appliances]
input_df = pd.DataFrame(input_list, columns=['Appliance','Hours','Temperature','Season'])
rf_pred_values = rf_model.predict(ct.transform(input_df))
rf_pred = {appl: round(val,2) for appl, val in zip(selected_appliances, rf_pred_values)}

st.write("### Predicted Energy by Random Forest (kWh)")
st.write(rf_pred)

# Model Accuracy
y_pred_test = rf_model.predict(X_test_split)
r2 = r2_score(y_test_split, y_pred_test)
st.write(f"Random Forest R² Score on Test Set: {r2:.2f}")

# Predicted vs Actual Scatter Plot
st.subheader("📊 Predicted vs Actual Energy (Random Forest)")
fig_scatter, ax_scatter = plt.subplots(figsize=(7,5))
ax_scatter.scatter(y_test_split, y_pred_test, color='darkblue', alpha=0.6)
ax_scatter.plot([0, max(y_test_split)], [0, max(y_test_split)], 'r--')
ax_scatter.set_xlabel("Actual Energy (kWh)")
ax_scatter.set_ylabel("Predicted Energy (kWh)")
ax_scatter.set_title("Predicted vs Actual Energy")
st.pyplot(fig_scatter)

# Monthly Heatmap
st.subheader("📊 Monthly Energy Heatmap (kWh)")
heatmap_data = []
for appl in selected_appliances:
    monthly_hours = np.random.uniform(1,24,12)
    monthly_energy = [power_dict[appl]*h for h in monthly_hours]
    heatmap_data.append(monthly_energy)
heatmap_df = pd.DataFrame(heatmap_data, columns=[f'Month {i}' for i in range(1,13)], index=selected_appliances)
fig, ax = plt.subplots(figsize=(12, len(selected_appliances)*0.6 + 2))
sns.heatmap(heatmap_df, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, ax=ax)
ax.set_ylabel("Appliance")
ax.set_xlabel("Month")
st.pyplot(fig)

# Bar Chart for Appliances
st.subheader("📊 Energy Consumption Comparison (Deterministic)")
fig2, ax2 = plt.subplots(figsize=(10,5))
ax2.bar(deterministic_energy.keys(), deterministic_energy.values(), color='skyblue')
ax2.set_ylabel("Energy (kWh)")
ax2.set_title("Deterministic Energy Usage per Appliance")
for i, v in enumerate(deterministic_energy.values()):
    ax2.text(i, v + 0.5, f"{v:.1f}", ha='center', va='bottom')
st.pyplot(fig2)
