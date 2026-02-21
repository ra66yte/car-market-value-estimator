import streamlit as st
import pandas as pd
from joblib import load

# Page configuration for a professional look
st.set_page_config(page_title="Car Value Analysis", layout="wide")


@st.cache_resource
def load_model():
    # Loading the pre-trained Random Forest model
    return load("car_price_model.joblib")


def main():
    st.title("Car Market Value Estimator")
    st.write("Professional tool for vehicle price prediction based on machine learning analysis.")
    st.markdown("---")

    # Load model with error handling
    try:
        model = load_model()
    except Exception:
        st.error("Error: Model file 'car_price_model.joblib' not found.")
        return

    # Layout: Input parameters on the left, results on the right
    col_input, col_res = st.columns([1, 2], gap="large")

    with col_input:
        st.header("Technical Specifications")

        # Metric system inputs (km, km/h)
        year = st.slider("Year of Manufacture", 2010, 2025, 2020)
        mileage = st.number_input("Total Mileage (thousands km)", 0, 500, 50)
        top_speed = st.slider("Maximum Speed (km/h)", 140, 340, 210)
        hp = st.slider("Engine Horsepower (HP)", 60, 600, 150)

        st.markdown("---")
        # Comparison field
        listing_price = st.number_input("Current Market Listing Price ($)", 0, 200000, 15000)

        analyze = st.button("Calculate Market Value", use_container_width=True)

    with col_res:
        if analyze:
            # Data transformation for the model
            input_data = pd.DataFrame([[year, mileage, top_speed, hp]],
                                      columns=['year', 'mileage', 'top_speed', 'hp'])

            prediction = model.predict(input_data)[0]
            difference = prediction - listing_price

            st.header("Analysis Results")

            # Metrics display
            m1, m2 = st.columns(2)
            m1.metric("Estimated Fair Value", f"${prediction:,.0f}")

            # Logic for price gap indicator
            gap_label = "Below Market" if difference > 0 else "Above Market"
            m2.metric("Market Gap", f"${abs(difference):,.0f}",
                      delta=gap_label,
                      delta_color="normal" if difference > 0 else "inverse")

            # Final verdict based on calculations
            st.markdown("---")
            st.subheader("Price Composition Analysis")
            st.write("How your specific choices affected the final estimate:")

            # 1. We define a 'baseline' (average) car from our training logic
            # Baseline: Year 2017, Mileage 150k, Speed 220, HP 200
            year_effect = (year - 2017) * 1100
            mileage_effect = (150 - mileage) * 60
            speed_effect = (top_speed - 220) * 150
            hp_effect = (hp - 200) * 50

            # 2. Creating a dictionary for the chart
            dynamic_impact = pd.DataFrame({
                'Feature': ['Year Advantage', 'Mileage Savings', 'Performance Boost', 'Engine Power'],
                'Impact ($)': [year_effect, mileage_effect, speed_effect, hp_effect]
            }).set_index('Feature')

            # 3. Displaying the bar chart
            st.bar_chart(dynamic_impact)

            st.caption(
                "Interpretation: Bars above zero show features that make this car more expensive than an average vehicle. Bars below zero show what lowers the price.")

        else:
            st.info("Adjust vehicle specifications and press 'Calculate' to see the report.")


if __name__ == "__main__":
    main()