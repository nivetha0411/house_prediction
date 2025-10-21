import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# -------------------------------
# Add online full background image
# -------------------------------
image_url = "https://www.shutterstock.com/image-illustration/pink-house-icon-isolated-on-260nw-1782113336.jpg"

st.markdown(f"""
<style>
.stApp {{
    background-image: url("{image_url}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    font-family: 'Segoe UI', sans-serif;
}}

/* Remove floating white box */
.white-card {{
    background: transparent !important;
    box-shadow: none !important;
    padding: 20px;
    max-width: 700px;
    margin: 30px auto;
}}

/* Heading with hover */
h1 {{
    color: #C71585; /* Dark Pink */
    text-align: center;
    font-weight: bold;
    font-size: 46px !important;
    margin-bottom: 20px;
    transition: color 0.3s ease, transform 0.3s ease, text-shadow 0.3s ease;
    text-shadow: 0 0 8px rgba(255, 20, 147, 0.5);
}}
h1:hover {{
    color: #FF1493; /* Bright Pink */
    transform: scale(1.05);
    text-shadow: 0 0 15px rgba(255, 20, 147, 0.8);
}}

/* Labels */
label {{
    font-size: 22px !important;
    font-weight: bold !important;
    color: #C71585 !important; 
    transition: color 0.3s ease, transform 0.3s ease;
}}
label:hover {{
    color: #FF1493 !important; 
    transform: scale(1.05);
}}

/* Input boxes (glass effect for ALL) */
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextInput input,
.stDateInput input,
.stMultiSelect div[data-baseweb="select"] {{
    background: rgba(255, 192, 203, 0.25) !important; /* Transparent light pink */
    backdrop-filter: blur(8px) !important;
    -webkit-backdrop-filter: blur(8px) !important;
    border: 2px solid rgba(199, 21, 133, 0.6) !important; /* Dark pink border */
    border-radius: 12px !important;
    color: #C71585 !important; /* Dark pink text */
    font-weight: bold !important;
    font-size: 18px !important;
    padding: 10px !important;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}}

.stNumberInput input:focus,
.stSelectbox div[data-baseweb="select"]:focus,
.stTextInput input:focus,
.stDateInput input:focus,
.stMultiSelect div[data-baseweb="select"]:focus {{
    border-color: #FF1493 !important;
    box-shadow: 0 0 15px rgba(255, 20, 147, 0.6) !important;
}}

.stNumberInput input:hover,
.stSelectbox div[data-baseweb="select"]:hover,
.stTextInput input:hover,
.stDateInput input:hover,
.stMultiSelect div[data-baseweb="select"]:hover {{
    transform: scale(1.05);
}}

/* Predict button */
.stButton>button {{
    background: linear-gradient(90deg, #C71585, #FF1493);
    color: white;
    font-weight: bold;
    border-radius: 10px;
    padding: 12px 26px;
    font-size: 18px;
    border: none;
    transition: transform 0.2s ease, box-shadow 0.3s ease;
}}
.stButton>button:hover {{
    transform: scale(1.05);
    box-shadow: 0 4px 15px rgba(255, 20, 147, 0.6);
}}

/* Prediction Result - Glass Effect */
.stSuccess {{
    background: rgba(255, 192, 203, 0.25) !important;
    backdrop-filter: blur(8px) !important;
    -webkit-backdrop-filter: blur(8px) !important;
    border: 2px solid rgba(199, 21, 133, 0.6) !important;
    border-radius: 12px !important;
    padding: 16px;
    font-size: 22px;
    font-weight: bold;
    color: #C71585 !important;
    text-align: center;
    box-shadow: 0 4px 20px rgba(255, 20, 147, 0.3);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}}
.stSuccess:hover {{
    transform: scale(1.03);
    box-shadow: 0 6px 25px rgba(255, 20, 147, 0.5);
}}
</style>
""", unsafe_allow_html=True)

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
st.write("")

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
