# app.py
import streamlit as st
import pandas as pd
import joblib

# Load trained model (already trained on encoded data)
model = joblib.load("random_forest_model.pkl")

st.set_page_config(page_title="Attrition Prediction", page_icon="👩‍💼", layout="centered")
st.title("👩‍💼 Employee Attrition Prediction")
st.write("Fill in the employee details to check if they are likely to leave (Attrition).")

# --- Form for user input ---
with st.form("attrition_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 65, 30)
        daily_rate = st.number_input("Daily Rate", 0, 2000, 1000)
        distance = st.number_input("Distance From Home", 0, 50, 5)
        education = st.selectbox("Education Level", [1, 2, 3, 4, 5])
        business_travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
        department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])

    with col2:
        education_field = st.selectbox("Education Field", 
                                       ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"])
        job_role = st.selectbox("Job Role", 
                                ["Sales Executive", "Research Scientist", "Manager", "Laboratory Technician", 
                                 "Human Resources", "Healthcare Representative", "Manufacturing Director", 
                                 "Sales Representative", "Technician"])
        total_working_years = st.number_input("Total Working Years", 0, 40, 5)
        years_at_company = st.number_input("Years At Company", 0, 40, 3)
        years_in_current_role = st.number_input("Years In Current Role", 0, 20, 2)
        years_with_curr_manager = st.number_input("Years With Current Manager", 0, 20, 2)

    submitted = st.form_submit_button("🔮 Predict Attrition")

# --- Prediction ---
if submitted:
    # Collect input into DataFrame
    input_data = pd.DataFrame([{
        "Age": age,
        "DailyRate": daily_rate,
        "DistanceFromHome": distance,
        "Education": education,
        "BusinessTravel": business_travel,
        "Department": department,
        "EducationField": education_field,
        "JobRole": job_role,
        "TotalWorkingYears": total_working_years,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsWithCurrManager": years_with_curr_manager
    }])

    # 🔹 FIX: Reapply the same encoding used during training
    # Load training dataset to get consistent dummy-encoded columns
    df_train = pd.read_csv(r"B:\project\Employee-Attrition\HR-Employee-Attrition.csv")

    # Drop target + irrelevant columns if they exist
    df_train = df_train.drop(columns=["Attrition", "EmployeeCount", "StandardHours", "EmployeeNumber"], errors="ignore")

    # Combine training data + new input, then apply get_dummies
    combined = pd.concat([df_train, input_data], axis=0)
    combined = pd.get_dummies(combined)

    # Keep only the last row (our new input)
    input_encoded = combined.tail(1)

    # Align with model's training columns
    input_encoded = input_encoded.reindex(columns=model.feature_names_in_, fill_value=0)

    # Predict
    prediction = model.predict(input_encoded)[0]
    proba = model.predict_proba(input_encoded)[0][1]

    st.subheader("🔍 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ Attrition: YES (Employee may leave) – Probability: {proba:.2f}")
    else:
        st.success(f"✅ Attrition: NO (Employee likely stays) – Probability: {proba:.2f}")
