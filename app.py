import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# -------------------------------
# Add online full background image
# -------------------------------
image_url = "https://www.nobroker.in/blog/wp-content/uploads/2024/04/vibrant-distinction-berger-paint-colour.jpg"

st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("{image_url}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        font-family: 'Segoe UI', sans-serif;
        color: #212529;
    }}

    /* Floating white card for inputs */
    .white-card {{
        background-color: rgba(255,255,255,0.95);
        padding: 30px;
        border-radius: 12px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.35);
        max-width: 650px;
        margin: 50px auto;
    }}

    h1 {{
        color: #0d6efd;
        text-align: center;
        font-weight: bold;
        margin-bottom: 20px;
    }}

    .stButton>button {{
        background-color: #0d6efd;
        color: white;
        font-weight: bold;
        border-radius: 6px;
        padding: 10px 24px;
        font-size: 15px;
        border: none;
    }}
    .stButton>button:hover {{
        background-color: #0b5ed7;
    }}

    .stSuccess {{
        border: 1px solid #0d6efd;
        background: #e7f1ff;
        border-radius: 8px;
        padding: 12px;
        font-size: 18px;
        font-weight: 600;
        color: #0d6efd;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_csv(r"C:\house_predict\kc_house_data.csv")
if 'waterfront' in data.columns:
    data['swimming_pool'] = data['waterfront']
else:
    data['swimming_pool'] = 0
data = data[["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "swimming_pool", "yr_built", "price"]]

# -------------------------------
# Train Model
# -------------------------------
X = data.drop("price", axis=1)
y = data["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# Streamlit UI inside floating card
# -------------------------------
st.markdown('<div class="white-card">', unsafe_allow_html=True)

st.title("🏡 House Price Prediction App")
st.write("Professional app to predict Seattle house prices.")

col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input("🛏 Bedrooms", min_value=1, max_value=100, value=3)
    bathrooms = st.number_input("🛁 Bathrooms", min_value=1, max_value=100, value=2)
    sqft_living = st.number_input("📐 Living Area (sqft)", min_value=500, max_value=10000, value=1500)

with col2:
    sqft_lot = st.number_input("🌳 Lot Area (sqft)", min_value=1000, max_value=50000, value=5000)
    floors = st.number_input("🏠 Floors", min_value=1, max_value=100, value=1)
    swimming_pool = st.selectbox("🏊 Swimming Pool", ["No", "Yes"])
    year_built = st.number_input("📅 Year Built", min_value=1800, max_value=2025, value=2000)

swimming_pool_value = 1 if swimming_pool == "Yes" else 0

if st.button("💰 Predict Price"):
    new_data = pd.DataFrame({
        'bedrooms': [bedrooms],
        'bathrooms': [bathrooms],
        'sqft_living': [sqft_living],
        'sqft_lot': [sqft_lot],
        'floors': [floors],
        'swimming_pool': [swimming_pool_value],
        'yr_built': [year_built]
    })

    base_features = new_data.copy()
    base_features["bedrooms"] = 0
    base_features["bathrooms"] = 0
    base_features["floors"] = 0
    base_features["swimming_pool"] = 0
    base_features["yr_built"] = data["yr_built"].mean()
    base_prediction = model.predict(base_features)[0]

    avg_price = data["price"].mean()
    bedroom_bonus = bedrooms * (avg_price * 0.50)
    bathroom_bonus = bathrooms * (avg_price * 0.05)
    floor_bonus = floors * (avg_price * 0.03)
    swimming_pool_bonus = swimming_pool_value * (avg_price * 0.07)
    age_penalty = (2025 - year_built) * (avg_price * 0.001)

    prediction = max(0, (base_prediction * 83) + bedroom_bonus + bathroom_bonus +
                        floor_bonus + swimming_pool_bonus - age_penalty)

    st.success(f"🏠 Estimated Price: **₹{prediction:,.2f}**")

st.markdown('</div>', unsafe_allow_html=True)
