import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# -------------------- Page Config --------------------
st.set_page_config(page_title="Asian Crop Yield Predictor", page_icon="🌾", layout="wide")

# -------------------- THEME / CSS + NAV BAR --------------------
st.markdown(
    """
    <style>
      :root{
        --bg0:#071018;
        --bg1:#0a1a24;
        --card: rgba(255,255,255,0.06);
        --border: rgba(255,255,255,0.14);
        --text: rgba(255,255,255,0.92);
        --muted: rgba(255,255,255,0.70);

        --accent:#22c55e;   /* green */
        --accent2:#06b6d4;  /* cyan */
        --accent3:#a78bfa;  /* violet */
      }

      .stApp{
        background: radial-gradient(1200px 800px at 15% 10%, rgba(34,197,94,0.18), transparent 55%),
                    radial-gradient(1000px 700px at 85% 20%, rgba(6,182,212,0.16), transparent 55%),
                    radial-gradient(900px 650px at 65% 95%, rgba(167,139,250,0.10), transparent 60%),
                    linear-gradient(180deg, var(--bg0), var(--bg1));
        color: var(--text);
      }

      .block-container{
        padding-top: 1.1rem;
        padding-bottom: 2.2rem;
      }

      /* --------- Top nav bar --------- */
      .topnav-wrap{
        position: sticky;
        top: 0;
        z-index: 999;
        margin-bottom: 14px;
      }
      .topnav{
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap: 12px;
        padding: 12px 14px;
        border-radius: 18px;
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.14);
        box-shadow: 0 12px 28px rgba(0,0,0,0.35);
        backdrop-filter: blur(8px);
      }
      .brand{
        font-weight: 900;
        letter-spacing: 0.3px;
        color: rgba(255,255,255,0.92);
        white-space: nowrap;
      }
      .brand span{
        background: linear-gradient(135deg, var(--accent), var(--accent2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
      }

      /* Make the radio look like nav pills */
      div[data-testid="stHorizontalBlock"] .stRadio > div{
        background: transparent !important;
        border: 0 !important;
        padding: 0 !important;
      }
      div[role="radiogroup"]{
        display:flex;
        gap: 8px;
        align-items:center;
      }
      div[role="radiogroup"] label{
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 999px;
        padding: 6px 12px;
        cursor: pointer;
        font-weight: 750;
        color: rgba(255,255,255,0.80) !important;
      }
      /* hide radio circle */
      div[role="radiogroup"] label > div:first-child{
        display:none !important;
      }
      /* selected */
      div[role="radiogroup"] label:has(input:checked){
        background: linear-gradient(135deg, rgba(34,197,94,0.95), rgba(6,182,212,0.85));
        border: 0;
        color: #061018 !important;
        box-shadow: 0 10px 20px rgba(0,0,0,0.25);
      }

      /* --------- Special colored heading --------- */
      .hero-title{
        font-size: 2.1rem;
        font-weight: 950;
        line-height: 1.1;
        margin: 0.2rem 0 0.3rem 0;
        letter-spacing: 0.3px;
      }
      .hero-title .grad{
        background: linear-gradient(90deg, var(--accent), var(--accent2), var(--accent3));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
      }
      .hero-sub{
        color: rgba(255,255,255,0.70);
        margin-top: 0.1rem;
      }

      /* Cards */
      .month-card{
        background: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.04));
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 18px;
        padding: 18px 18px;
        margin: 10px 0 18px 0;
        box-shadow: 0 10px 28px rgba(0,0,0,0.35);
      }
      .selector-card{
        background: linear-gradient(135deg, rgba(34,197,94,0.20), rgba(6,182,212,0.12));
        border: 1px solid rgba(255,255,255,0.16);
        border-radius: 18px;
        padding: 14px 16px;
        margin: 10px 0 18px 0;
        box-shadow: 0 12px 30px rgba(0,0,0,0.35);
      }
      .selector-title{
        font-size: 0.95rem;
        font-weight: 850;
        margin-bottom: 10px;
        color: rgba(255,255,255,0.94);
      }

      /* Buttons */
      .stButton > button{
        background: linear-gradient(135deg, rgba(34,197,94,0.95), rgba(6,182,212,0.85));
        color: #061018 !important;
        border: 0 !important;
        border-radius: 14px !important;
        padding: 0.62rem 1.0rem !important;
        font-weight: 900 !important;
        letter-spacing: 0.2px;
        box-shadow: 0 10px 22px rgba(0,0,0,0.30);
      }

      /* Clean look */
      #MainMenu {visibility: hidden;}
      footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- NAV STATE --------------------
if "nav" not in st.session_state:
    st.session_state.nav = "Dashboard"

# -------------------- TOP NAV BAR (brand + pills) --------------------
st.markdown('<div class="topnav-wrap"><div class="topnav">', unsafe_allow_html=True)

nav_left, nav_right = st.columns([1.3, 2.7], vertical_alignment="center")

with nav_left:
    st.markdown('<div class="brand">🌾 <span> Crop</span> Yield </div>', unsafe_allow_html=True)

with nav_right:
    st.session_state.nav = st.radio(
        "Navigation",
        ["Home", "Dashboard", "About"],
        horizontal=True,
        label_visibility="collapsed",
        index=["Home", "Dashboard", "About"].index(st.session_state.nav),
    )

st.markdown("</div></div>", unsafe_allow_html=True)

# -------------------- HERO TITLE --------------------
st.markdown(
    """
    <div class="hero-title"><span class="grad">Crop Yield Prediction</span></div>
    <div class="hero-sub">Month-wise sections (Jan–Dec) • Uses your CSV datasets • Modern navigation</div>
    """,
    unsafe_allow_html=True,
)

# -------------------- PAGE ROUTING --------------------
if st.session_state.nav == "Home":
    st.markdown(
        """
        <div class="month-card">
          <h3 style="margin-top:0;color:rgba(255,255,255,0.92);">Welcome</h3>
          <p style="color:rgba(255,255,255,0.72);">
            Use the <b>Dashboard</b> to enter rainfall, temperature, pesticide and fertilizer values and predict yield.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

if st.session_state.nav == "About":
    st.markdown(
        """
        <div class="month-card">
          <h3 style="margin-top:0;color:rgba(255,255,255,0.92);">About</h3>
          <p style="color:rgba(255,255,255,0.72);">
            This app trains ML models on your country-wise datasets and predicts crop yield.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ===================== DASHBOARD =====================

# -------------------- Months --------------------
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_INDEX = {m: i + 1 for i, m in enumerate(MONTHS)}  # Jan=1 ... Dec=12

# -------------------- Country -> Crop map (UI options) --------------------
COUNTRY_CROPS = {
    "India": [
        "Rice", "Maize", "Cotton", "Soybean", "Sugarcane", "Groundnut",
        "Millets", "Sorghum", "Jowar", "Pigeon Pea",
        "Wheat", "Barley", "Gram", "Mustard", "Lentils", "Peas",
        "Watermelon", "Cucumber", "Muskmelon", "Vegetables", "Tomato",
    ],
    "China": [
        "Rice", "Maize", "Cotton", "Soybean", "Sorghum", "Peanut",
        "Rapeseed", "Sugarcane", "Sweet Potato", "Tobacco",
        "Wheat", "Barley", "Potato", "Onion", "Garlic", "Vegetables",
        "Tomato", "Cucumber", "Melon", "Pumpkin",
    ],
    "Malaysia": [
        "Oil Palm", "Rubber", "Rice", "Maize", "Cassava", "Palm Kernel",
        "Banana", "Sugarcane", "Yam", "Soybean",
        "Vegetables", "Coconut", "Ginger", "Turmeric", "Beans",
        "Watermelon", "Tomato", "Papaya", "Chili",
    ],
    "Cambodia": [
        "Rice", "Maize", "Cassava", "Sweet Potato", "Sugarcane", "Rubber",
        "Sesame", "Sorghum", "Groundnut", "Banana",
        "Rice (dry season)", "Vegetables", "Cowpea", "Beans", "Onion", "Garlic",
        "Tomato", "Cucumber", "Chili", "Pumpkin",
    ],
    "Thailand": [
        "Rice", "Maize", "Cassava", "Sugarcane", "Rubber", "Soybean",
        "Sorghum", "Tapioca", "Banana", "Sweet Corn",
        "Rice (dry season)", "Vegetables", "Mung Bean", "Onion", "Garlic",
        "Chili", "Tomato", "Potato", "Peanut",
        "Watermelon", "Papaya", "Herbs",
    ],
}

# -------------------- India: States/UTs + state-wise crops (UI helper) --------------------
INDIA_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi",
    "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"
]

INDIA_STATE_CROPS = {s: COUNTRY_CROPS["India"][:] for s in INDIA_STATES}
INDIA_STATE_CROPS.update({
    "Punjab": ["Wheat", "Rice", "Maize", "Mustard", "Cotton", "Sugarcane"],
    "Haryana": ["Wheat", "Rice", "Maize", "Mustard", "Cotton", "Sugarcane"],
    "West Bengal": ["Rice", "Potato", "Vegetables", "Tomato"],
    "Maharashtra": ["Cotton", "Soybean", "Sugarcane", "Sorghum", "Groundnut"],
    "Tamil Nadu": ["Rice", "Sugarcane", "Cotton", "Millets", "Groundnut"],
    "Uttar Pradesh": ["Wheat", "Rice", "Sugarcane", "Maize", "Mustard", "Vegetables"],
})

# ===================== LOAD YOUR DATASETS (REPLACES SYNTHETIC DATA) =====================

REQUIRED_COLS = [
    "Rainfall (mm)", "Temperature (°C)", "Pesticide (kg/l)", "Fertilizer (kg)",
    "Month", "State", "Crop", "Yield (tons/ha)"
]

@st.cache_data
def load_and_clean_csv(path: str, country_name: str) -> pd.DataFrame:
    """
    Loads a CSV dataset, ensures required columns exist, coerces numeric columns,
    drops incomplete/corrupted rows, and adds a Country column.
    """
    df_ = pd.read_csv(path)

    # Normalize column names (strip spaces)
    df_.columns = [c.strip() for c in df_.columns]

    missing = [c for c in REQUIRED_COLS if c not in df_.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    # Coerce numerics
    num_cols = ["Rainfall (mm)", "Temperature (°C)", "Pesticide (kg/l)", "Fertilizer (kg)", "Month", "Yield (tons/ha)"]
    for c in num_cols:
        df_[c] = pd.to_numeric(df_[c], errors="coerce")

    # Strip string cols
    df_["State"] = df_["State"].astype(str).str.strip()
    df_["Crop"] = df_["Crop"].astype(str).str.strip()

    # Drop rows with missing required values (handles your trailing broken rows)
    df_ = df_.dropna(subset=REQUIRED_COLS).copy()

    # Month sanity
    df_ = df_[(df_["Month"] >= 1) & (df_["Month"] <= 12)]

    df_["Country"] = country_name
    return df_

@st.cache_data
def load_all_data() -> pd.DataFrame:
    """
    IMPORTANT: Filenames must match exactly what you have in your project folder.
    You shared: ChinaData.csv, combodiaData.csv, IndiaData.csv, MalaysiaData.csv, ThaiData.csv
    """
    parts = [
        load_and_clean_csv("IndiaData.csv", "India"),
        load_and_clean_csv("ChinaData.csv", "China"),
        load_and_clean_csv("MalaysiaData.csv", "Malaysia"),
        load_and_clean_csv("ThaiData.csv", "Thailand"),
        # Your file is spelled combodiaData.csv
        load_and_clean_csv("combodiaData.csv", "Cambodia"),
    ]
    df_all = pd.concat(parts, ignore_index=True)

    # Optional: keep negative yields if any? Usually unrealistic, so clip at 0
    df_all["Yield (tons/ha)"] = df_all["Yield (tons/ha)"].clip(lower=0)

    return df_all

try:
    df_all = load_all_data()
except Exception as e:
    st.error(
        "Could not load one or more CSV files. Make sure these files are in the same folder as New.py:\n"
        "- IndiaData.csv\n- ChinaData.csv\n- MalaysiaData.csv\n- ThaiData.csv\n- combodiaData.csv\n\n"
        f"Error: {e}"
    )
    st.stop()

# ===================== TOP CONTROLS =====================
top1, top2, top3 = st.columns([1, 1, 1])

with top1:
    country = st.selectbox("Select Country", list(COUNTRY_CROPS.keys()), index=0)

with top2:
    model_choice = st.selectbox(
        "Choose ML Model",
        ["Linear Regression", "Decision Tree", "Random Forest"],
        index=2,
    )

with top3:
    show_comparison = st.checkbox("Show predictions from all models", value=True)

# Filter data per selected country (train on that country only)
df = df_all[df_all["Country"] == country].copy()

# If a country has only National state but UI expects India states, that's fine (we handle below)
available_states = sorted(df["State"].unique().tolist())
available_crops = sorted(df["Crop"].unique().tolist())

st.caption(f"Training data for {country}: {len(df):,} rows • States: {len(available_states)} • Crops: {len(available_crops)}")

# ===================== MODELS (trained per-country) =====================
@st.cache_resource
def train_models(df_train: pd.DataFrame):
    num_cols = ["Rainfall (mm)", "Temperature (°C)", "Pesticide (kg/l)", "Fertilizer (kg)", "Month"]
    cat_cols = ["State", "Crop"]

    X_raw = df_train[num_cols + cat_cols]
    y = df_train["Yield (tons/ha)"]

    X = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)

    lr = LinearRegression().fit(X, y)
    dt = DecisionTreeRegressor(random_state=42).fit(X, y)
    rf = RandomForestRegressor(n_estimators=250, random_state=42).fit(X, y)

    train_cols = X.columns.tolist()
    return lr, dt, rf, train_cols

lr_model, dt_model, rf_model, TRAIN_COLS = train_models(df)

def predict_yield(
    model_name: str,
    rainfall: float,
    temp: float,
    pesticide: float,
    fertilizer: float,
    month_num: int,
    state: str,
    crop: str,
) -> float:
    row = pd.DataFrame([{
        "Rainfall (mm)": rainfall,
        "Temperature (°C)": temp,
        "Pesticide (kg/l)": pesticide,
        "Fertilizer (kg)": fertilizer,
        "Month": month_num,
        "State": state,
        "Crop": crop,
    }])

    X_in = pd.get_dummies(row, columns=["State", "Crop"], drop_first=False)
    X_in = X_in.reindex(columns=TRAIN_COLS, fill_value=0)

    if model_name == "Linear Regression":
        pred = lr_model.predict(X_in)[0]
    elif model_name == "Decision Tree":
        pred = dt_model.predict(X_in)[0]
    else:
        pred = rf_model.predict(X_in)[0]
    return float(pred)

st.divider()

# -------------------- India State + Crop selector --------------------
if country == "India":
    st.markdown('<div class="selector-card">', unsafe_allow_html=True)
    st.markdown('<div class="selector-title">India — Select State and Crop</div>', unsafe_allow_html=True)

    s1, s2, s3 = st.columns([1.2, 1.2, 2.2])
    with s1:
        # Prefer states that exist in India dataset
        india_states_in_data = sorted(df["State"].unique().tolist())
        default_state = india_states_in_data[0] if india_states_in_data else "Uttar Pradesh"
        selected_state = st.selectbox("State / UT", india_states_in_data or INDIA_STATES, index=0, key="india_state")
    with s2:
        state_crops = sorted(df[df["State"] == selected_state]["Crop"].unique().tolist())
        if not state_crops:
            state_crops = INDIA_STATE_CROPS.get(selected_state, COUNTRY_CROPS["India"])
        selected_state_crop = st.selectbox("Crop (State-wise)", state_crops, index=0, key="india_state_crop")
    with s3:
        st.info(f"Selected: **{selected_state}** • Crop: **{selected_state_crop}**")

    st.markdown("</div>", unsafe_allow_html=True)
else:
    selected_state = None
    selected_state_crop = None

st.subheader("Month Sections (Jan–Dec)")

# For crop dropdown, use actual crops in the selected country dataset
crops = available_crops if available_crops else COUNTRY_CROPS.get(country, ["Generic Crop"])

# For non-India, states in data often just "National"
states_for_country = available_states if available_states else ["National"]

# -------------------- Month Sections --------------------
for i, month in enumerate(MONTHS):
    expanded_default = (i == 0)
    month_num = MONTH_INDEX[month]

    if country == "India" and selected_state:
        expander_title = f"{month} — {country} — {selected_state}"
    else:
        expander_title = f"{month} — {country}"

    with st.expander(expander_title, expanded=expanded_default):
        st.markdown('<div class="month-card">', unsafe_allow_html=True)

        key_prefix = f"{country}|{month}"
        left, right = st.columns([1, 1.2])

        with left:
            st.markdown("### Inputs")
            rainfall = st.number_input("Rainfall (mm)", 0.0, 2000.0, 500.0, 10.0, key=f"{key_prefix}|rain")
            temperature = st.number_input("Average Temperature (°C)", 0.0, 50.0, 25.0, 0.5, key=f"{key_prefix}|temp")
            pesticide = st.number_input("Pesticide (kg/l)", 0.0, 100.0, 5.0, 0.5, key=f"{key_prefix}|pest")
            fertilizer = st.number_input("Fertilizer (kg)", 0.0, 500.0, 50.0, 1.0, key=f"{key_prefix}|fert")

            if country == "India" and selected_state_crop:
                seed_crop = selected_state_crop
                crop_index = crops.index(seed_crop) if seed_crop in crops else 0
                crop = st.selectbox("Crop", crops, index=crop_index, key=f"{key_prefix}|crop")
            else:
                crop = st.selectbox("Crop", crops, key=f"{key_prefix}|crop")

            predict_clicked = st.button("Predict", key=f"{key_prefix}|predict")

        with right:
            # Use selected state for India; otherwise pick first available state (typically National)
            if country == "India":
                state_for_pred = selected_state or (states_for_country[0] if states_for_country else "Uttar Pradesh")
            else:
                state_for_pred = states_for_country[0] if states_for_country else "National"

            crop_for_pred = crop

            y_pred = predict_yield(
                model_choice, rainfall, temperature, pesticide, fertilizer,
                month_num, state_for_pred, crop_for_pred
            )

            st.markdown("### Result")
            st.metric("Predicted Yield (tons/ha)", f"{y_pred:.2f}")

            if predict_clicked:
                if country == "India":
                    st.success(
                        f"Estimated Yield for {crop_for_pred} in {state_for_pred} ({month}) using {model_choice}: "
                        f"{y_pred:.2f} tons/ha"
                    )
                else:
                    st.success(f"Estimated Yield for {crop_for_pred} ({month}) using {model_choice}: {y_pred:.2f} tons/ha")

            if show_comparison:
                preds = {
                    "Linear Regression": predict_yield("Linear Regression", rainfall, temperature, pesticide, fertilizer, month_num, state_for_pred, crop_for_pred),
                    "Decision Tree": predict_yield("Decision Tree", rainfall, temperature, pesticide, fertilizer, month_num, state_for_pred, crop_for_pred),
                    "Random Forest": predict_yield("Random Forest", rainfall, temperature, pesticide, fertilizer, month_num, state_for_pred, crop_for_pred),
                }
                comp_df = pd.DataFrame({
                    "Model": list(preds.keys()),
                    "Predicted Yield (tons/ha)": [round(v, 2) for v in preds.values()]
                })
                st.markdown("### Model Comparison")
                st.dataframe(comp_df, use_container_width=True)

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=y_pred,
                    number={"suffix": " tons/ha"},
                    gauge={"axis": {"range": [0, 20]}, "bar": {"color": "#22c55e"}},
                    title={"text": f"Yield Gauge — {model_choice}"},
                )
            )
            fig_gauge.update_layout(template="plotly_dark", margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True, key=f"{key_prefix}|chart_gauge")

        st.markdown("</div>", unsafe_allow_html=True)

st.divider()
st.caption("Made By-- Ayush Kr. Maurya, Adarsh Pandey, Sidh Jain")