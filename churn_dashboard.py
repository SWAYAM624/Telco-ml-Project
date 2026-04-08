import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Page config
st.set_page_config(page_title="Churn Prediction Dashboard", layout="wide")

st.title("📊 Customer Churn Performance Dashboard")
st.markdown("Interactive dashboard for analyzing Telco churn model performance.")

# Load model and data
@st.cache_resource
def load_assets():
    model = joblib.load("churn_model.pkl")
    results = pd.read_csv("churn_results_with_accuracy.csv")

    feature_cols = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges','gender_Male',
    'Partner_Yes','Dependents_Yes','PhoneService_Yes','MultipleLines_No phone service',
    'MultipleLines_Yes','InternetService_Fiber optic','InternetService_No',
    'OnlineSecurity_No internet service','OnlineSecurity_Yes',
    'OnlineBackup_No internet service','OnlineBackup_Yes',
    'DeviceProtection_No internet service','DeviceProtection_Yes',
    'TechSupport_No internet service','TechSupport_Yes',
    'StreamingTV_No internet service','StreamingTV_Yes',
    'StreamingMovies_No internet service','StreamingMovies_Yes',
    'Contract_One year','Contract_Two year','PaperlessBilling_Yes',
    'PaymentMethod_Credit card (automatic)','PaymentMethod_Electronic check',
    'PaymentMethod_Mailed check']

    return model, results, feature_cols

try:
    model, results, feature_cols = load_assets()

    y_test = results["Actual_Churn"]
    y_pred = results["Predicted_Churn"]
    acc = results["Model_Accuracy"].iloc[0]

    report = classification_report(y_test, y_pred, output_dict=True)

# ---------------- SIDEBAR ----------------

    st.sidebar.header("🔍 Predict Customer Churn")

    tenure = st.sidebar.slider("Tenure (months)",0,72,12)
    monthly_charges = st.sidebar.number_input("Monthly Charges",0.0,150.0,70.0)
    total_charges = st.sidebar.number_input("Total Charges",0.0,10000.0,800.0)
    senior = st.sidebar.selectbox("Senior Citizen",[0,1])
    gender = st.sidebar.selectbox("Gender",["Male","Female"])
    contract = st.sidebar.selectbox("Contract",["Month-to-month","One year","Two year"])

    if st.sidebar.button("Predict Churn"):

        input_data = {col:0 for col in feature_cols}

        input_data["tenure"] = tenure
        input_data["MonthlyCharges"] = monthly_charges
        input_data["TotalCharges"] = total_charges
        input_data["SeniorCitizen"] = senior

        if gender == "Male":
            input_data["gender_Male"] = 1

        if contract == "One year":
            input_data["Contract_One year"] = 1
        elif contract == "Two year":
            input_data["Contract_Two year"] = 1

        input_df = pd.DataFrame([input_data])

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        st.sidebar.markdown("---")

        if pred == 1:
            st.sidebar.error(f"Prediction: Churn\nProbability: {prob:.2%}")
        else:
            st.sidebar.success(f"Prediction: No Churn\nProbability: {prob:.2%}")

# ---------------- KPI ----------------

    st.subheader("📌 Key Performance Indicators")

    c1,c2,c3 = st.columns(3)

    c1.metric("Model Accuracy",f"{acc:.2%}")
    c2.metric("Churn Recall",f"{report['1']['recall']:.2%}")
    c3.metric("Churn Precision",f"{report['1']['precision']:.2%}")

# ---------------- GRAPHS ----------------

    st.subheader("📊 Model & Data Evaluation")

    col1,col2 = st.columns(2)

    with col1:

        st.markdown("### Confusion Matrix")

        cm = confusion_matrix(y_test,y_pred)

        fig_cm, ax_cm = plt.subplots(figsize=(6,4))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Churn","Churn"],
            yticklabels=["No Churn","Churn"],
            ax=ax_cm
        )

        st.pyplot(fig_cm,use_container_width=True)

        plt.close(fig_cm)

    with col2:

        st.markdown("### Class Performance")

        m_df = pd.DataFrame({
            "Metric":["Precision","Recall","F1 Score"],
            "Churn":[report['1']['precision'],report['1']['recall'],report['1']['f1-score']]
        }).set_index("Metric")

        st.bar_chart(m_df)

# -------- Optional graphs only if columns exist --------

    if "tenure" in results.columns:

        st.markdown("### Tenure Distribution")

        fig_t, ax_t = plt.subplots(figsize=(6,4))

        sns.histplot(results["tenure"],bins=30,kde=True,ax=ax_t)

        st.pyplot(fig_t,use_container_width=True)

        plt.close(fig_t)


    if "MonthlyCharges" in results.columns:

        st.markdown("### Monthly Charges Distribution")

        fig_m, ax_m = plt.subplots(figsize=(6,4))

        sns.histplot(results["MonthlyCharges"],bins=30,kde=True,color="green",ax=ax_m)

        st.pyplot(fig_m,use_container_width=True)

        plt.close(fig_m)


except Exception as e:

    st.error(f"Error: {e}")
