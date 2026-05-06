import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

def create_data(n=1000):
    np.random.seed(42)
    
    data = pd.DataFrame({
        "amount": np.random.randint(100, 20000, n),
        "transaction_time": np.random.randint(0, 24, n),
        "location_match": np.random.choice([0, 1], n),  # 0=no, 1=yes
        "device_match": np.random.choice([0, 1], n),
        "payment_method": np.random.choice(["card", "upi", "wallet"], n)
    })

    # Label encoding
    le = LabelEncoder()
    data["payment_method"] = le.fit_transform(data["payment_method"])

    # Fraud logic 
    data["fraud"] = (
        (data["amount"] > 15000) |
        (data["location_match"] == 0) |
        (data["device_match"] == 0)
    ).astype(int)

    return data

# Train model
data = create_data()

X = data.drop("fraud", axis=1)
y = data["fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# Streamlit UI
st.title("🛒 AI-Based Fraud Detection in E-Commerce")

st.write("Enter transaction details to check if it is **Fraud or Genuine**")

amount = st.number_input("Transaction Amount", 100, 50000, step=100)
time = st.slider("Transaction Hour (0-23)", 0, 23, 12)
location = st.selectbox("Location Match", ["Yes", "No"])
device = st.selectbox("Device Match", ["Yes", "No"])
payment = st.selectbox("Payment Method", ["card", "upi", "wallet"])

# Encode inputs
location_val = 1 if location == "Yes" else 0
device_val = 1 if device == "Yes" else 0

payment_map = {"card": 0, "upi": 1, "wallet": 2}
payment_val = payment_map[payment]

# Prediction button
if st.button("Predict Fraud"):
    input_data = np.array([[amount, time, location_val, device_val, payment_val]])
    
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ FRAUD DETECTED!")
    else:
        st.success("✅ GENUINE TRANSACTION")