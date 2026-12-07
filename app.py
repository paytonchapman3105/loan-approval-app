
import streamlit as st
import pandas as pd
import pickle
import altair as alt
from pathlib import Path

# Page settings
st.set_page_config(
    page_title="Loan Approval & Lender Recommendation",
    page_icon="💰",
    layout="wide"
)

# Load saved model files
@st.cache_resource
def load_file(filename):
    with open(Path(__file__).parent / filename, "rb") as file:
        return pickle.load(file)

model = load_file("my_model.pkl")
routing_model = load_file("routing_model.pkl")
features = load_file("model_features.pkl")
medians = load_file("imputation_values.pkl")
options = load_file("input_options.pkl")

# Application heading
st.title("Loan Approval & Lender Recommendation")

st.write(
    "Enter an applicant's information to predict loan approval "
    "and identify the lender with the highest expected payout."
)

st.caption("BUS 458 Final Project | Loan Data Analysis")

st.divider()

# Collect applicant information
st.subheader("Applicant Information")

left, right = st.columns(2)

with left:
    fico = st.number_input(
        "FICO Score",
        min_value=300,
        max_value=850,
        value=650
    )

    income = st.number_input(
        "Monthly Gross Income ($)",
        min_value=0.0,
        value=5000.0
    )

    housing = st.number_input(
        "Monthly Housing Payment ($)",
        min_value=0.0,
        value=1200.0
    )

    loan = st.number_input(
        "Requested Loan Amount ($)",
        min_value=1.0,
        value=10000.0
    )

with right:
    categorical_inputs = {}

    for col, choices in options.items():
        if col not in ["Lender", "Ever_Bankrupt_or_Foreclose"]:
            categorical_inputs[col] = st.selectbox(
                col.replace("_", " "),
                choices,
                key=f"input_{col}"
            )

    bankruptcy = st.selectbox(
        "Ever Bankrupt or Foreclosed?",
        ["No", "Yes"],
        key="bankruptcy_input"
    )

    categorical_inputs["Ever_Bankrupt_or_Foreclose"] = (
        1 if bankruptcy == "Yes" else 0
    )

    lender = st.selectbox(
        "Current Lender",
        ["A", "B", "C"],
        key="lender_input"
    )

# Make predictions
if st.button("Analyze Application", type="primary"):

    applicant = {
        "FICO_score": fico,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Requested_Loan_Amount": loan,
        "Lender": lender
    }

    applicant.update(categorical_inputs)

    # Match the encoding used during training
    encoded = pd.DataFrame(
        0.0, index=[0], columns=features
    )

    for col, value in applicant.items():
        if col in features:
            encoded.loc[0, col] = value
        elif f"{col}_{value}" in features:
            encoded.loc[0, f"{col}_{value}"] = 1

    # Predict approval using the final model
    prediction = model.predict(encoded)[0]

    # Estimate approval probability using routing model
    probability = routing_model.predict_proba(encoded)[0, 1]

    st.divider()

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Outcome",
        "Approved" if prediction == 1 else "Denied"
    )

    col2.metric(
        "Estimated Approval Probability",
        f"{probability:.1%}"
    )

    st.caption(
        "The predicted outcome uses a class-balanced decision "
        "tree, while the estimated approval probability uses "
        "an unweighted decision tree for revenue estimation. "
        "Because these are separate models, their results "
        "may differ."
    )

    # Compare expected payouts across lenders
    payouts = {"A": 250, "B": 350, "C": 150}
    results = []

    for name, payout in payouts.items():
        simulated = encoded.copy()

        simulated["Lender_B"] = int(name == "B")
        simulated["Lender_C"] = int(name == "C")

        prob = routing_model.predict_proba(simulated)[0, 1]

        results.append({
            "Lender": name,
            "Approval Probability": prob,
            "Payout per Approval": payout,
            "Expected Payout": prob * payout
        })

    results = pd.DataFrame(results)

    best = results.loc[results["Expected Payout"].idxmax()]

    st.subheader("Lender Recommendation")

    st.success(
        f"Recommended Lender: {best['Lender']}"
    )

    st.metric(
        "Expected Payout",
        f"${best['Expected Payout']:,.2f}"
    )

    st.dataframe(
        results.style.format({
            "Approval Probability": "{:.1%}",
            "Payout per Approval": "${:,.2f}",
            "Expected Payout": "${:,.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    # Visualize expected payouts
    st.subheader("Expected Payout by Lender")

    chart = alt.Chart(results).mark_bar(
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5
    ).encode(
        x=alt.X(
            "Lender:N",
            title="Lender",
            axis=alt.Axis(labelAngle=0)
        ),
        y=alt.Y(
            "Expected Payout:Q",
            title="Expected Payout ($)",
            scale=alt.Scale(zero=True),
            axis=alt.Axis(format="$,.0f")
        ),
        color=alt.condition(
            alt.datum.Lender == best["Lender"],
            alt.value("#2E8B57"),
            alt.value("#A0B4C8")
        ),
        tooltip=[
            "Lender",
            alt.Tooltip(
                "Approval Probability:Q",
                format=".1%"
            ),
            alt.Tooltip(
                "Expected Payout:Q",
                format="$.2f"
            )
        ]
    ).properties(height=350)

    st.altair_chart(chart, use_container_width=True)

    st.caption(
        "Predictions and payouts are estimates, "
        "not guaranteed loan decisions."
    )
