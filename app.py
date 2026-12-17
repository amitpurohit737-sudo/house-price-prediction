import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

with st.sidebar:
    st.title("🏠 House Price Prediction")
    st.write("Machine Learning Project")

    st.divider()

    st.subheader("About Project")
    st.write("Predict house prices based on property features using Linear Regression.")

    st.subheader("Dataset Information")
    st.metric("Total Records", 545)
    st.metric("Input Features", 13)

    st.subheader("Technologies Used")
    st.write("• Python")
    st.write("• Pandas")
    st.write("• Scikit-learn")
    st.write("• Streamlit")

    st.divider()
    st.caption("Machine Learning Portfolio Project")

model = joblib.load(
    Path(__file__).parent / "house_price_model.pkl"
)

st.title("🏠 House Price Prediction")
st.write("Machine Learning Based Property Price Estimator")
st.divider()

st.subheader("Enter Property Details")

col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input("House Area", 1000, 20000, 5000)
    bedrooms = st.slider("Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Bathrooms", 1, 4, 2)
    stories = st.slider("Stories", 1, 4, 2)
    parking = st.slider("Parking", 0, 3, 1)

with col2:
    mainroad = st.selectbox("Main Road", ["Yes", "No"])
    guestroom = st.selectbox("Guest Room", ["No", "Yes"])
    basement = st.selectbox("Basement", ["No", "Yes"])
    hotwater = st.selectbox("Hot Water Heating", ["No", "Yes"])

with col3:
    ac = st.selectbox("Air Conditioning", ["Yes", "No"])
    prefarea = st.selectbox("Preferred Area", ["Yes", "No"])
    furnishing = st.selectbox(
        "Furnishing Status",
        ["Semi-furnished", "Furnished", "Unfurnished"]
    )

st.divider()

if st.button("Predict House Price", type="primary"):

    data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
        "mainroad_yes": int(mainroad == "Yes"),
        "guestroom_yes": int(guestroom == "Yes"),
        "basement_yes": int(basement == "Yes"),
        "hotwaterheating_yes": int(hotwater == "Yes"),
        "airconditioning_yes": int(ac == "Yes"),
        "prefarea_yes": int(prefarea == "Yes"),
        "furnishingstatus_semi-furnished": int(furnishing == "Semi-furnished"),
        "furnishingstatus_unfurnished": int(furnishing == "Unfurnished")
    }])

    data = data[model.feature_names_in_]
    prediction = model.predict(data)[0]

    st.success("Prediction Successful!")
    st.metric("Estimated House Price", f"{prediction:,.2f}")

st.divider()
st.caption("Powered by Python | Machine Learning | Linear Regression")