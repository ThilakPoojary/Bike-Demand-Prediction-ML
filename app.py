import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt


model = joblib.load("model.pkl")


st.set_page_config(page_title="Bike Demand Predictor", layout="wide")


st.title("🚴 Bike Demand Prediction System")
st.markdown("### Predict bike rental demand based on weather & time")


st.sidebar.header("🔧 Input Features")

hour = st.sidebar.slider("Hour", 0, 23, 10)
temp = st.sidebar.slider("Temperature (°C)", -10, 40, 25)
humidity = st.sidebar.slider("Humidity (%)", 0, 100, 60)
wind = st.sidebar.slider("Wind speed (m/s)", 0.0, 10.0, 2.0)
visibility = st.sidebar.slider("Visibility (10m)", 0, 3000, 2000)
dew = st.sidebar.slider("Dew Point Temp (°C)", -10, 30, 18)
solar = st.sidebar.slider("Solar Radiation", 0.0, 5.0, 1.5)
rain = st.sidebar.slider("Rainfall (mm)", 0.0, 50.0, 0.0)
snow = st.sidebar.slider("Snowfall (cm)", 0.0, 10.0, 0.0)

season = st.sidebar.selectbox("Season", ["Winter", "Spring", "Summer", "Autumn"])
holiday = st.sidebar.selectbox("Holiday", ["No Holiday", "Holiday"])
functioning = st.sidebar.selectbox("Functioning Day", ["Yes", "No"])


input_data = pd.DataFrame([{
    "Hour": hour,
    "Temperature(°C)": temp,
    "Humidity(%)": humidity,
    "Wind speed (m/s)": wind,
    "Visibility (10m)": visibility,
    "Dew point temperature(°C)": dew,
    "Solar Radiation (MJ/m2)": solar,
    "Rainfall(mm)": rain,
    "Snowfall (cm)": snow,
    "Seasons": season,
    "Holiday": holiday,
    "Functioning Day": functioning
}])


col1, col2 = st.columns(2)

with col1:
    st.subheader("📥 Input Summary")
    st.write(input_data)

with col2:
    if st.button("🚀 Predict Demand"):
        prediction = model.predict(input_data)[0]

        st.subheader("📊 Prediction Result")

        
        st.metric("Predicted Bike Count", int(prediction))

        
        if prediction > 800:
            st.success("🔥 High demand expected!")
        elif prediction > 400:
            st.warning("⚡ Moderate demand")
        else:
            st.info("❄️ Low demand")


st.subheader("📈 Feature Importance")

rf = model.named_steps["model"]
importances = rf.feature_importances_


try:
    feature_names = model.named_steps["preprocessing"].get_feature_names_out()
except:
    feature_names = [f"Feature {i}" for i in range(len(importances))]

# Plot
fig, ax = plt.subplots()
ax.barh(feature_names[:15], importances[:15])  
ax.set_title("Top Features")
st.pyplot(fig)