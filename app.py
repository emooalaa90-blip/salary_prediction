import pandas as pd
import streamlit as st

from model.predict import MAE, OPTIONS, inference
from model.preprocess import FEATURES

st.title("Salary Prediction")
single, batch = st.tabs(["One employee", "Upload CSV"])

with single:
    experience = st.number_input("Years of experience", 0, 20, 2)
    education = st.selectbox("Education level", OPTIONS["education"])
    job_title = st.selectbox("Job title", OPTIONS["job_title"])
    location = st.selectbox("Location", OPTIONS["location"])

    if st.button("Predict"):
        row = pd.DataFrame([{"experience": experience, "education": education,
                             "job_title": job_title, "location": location}])
        salary = inference(row)[0]
        st.success(f"Predicted salary: {salary:,.0f}")
        st.info(f"Average model error on test data: about ±{MAE:,.0f}")
        next_year = inference(row.assign(experience=experience + 1))[0]
        st.write(f"Effect of one more year of experience: {next_year - salary:+,.0f}")

with batch:
    st.write("Columns needed: " + ", ".join(FEATURES))
    file = st.file_uploader("Upload a CSV file", type="csv")
    if file:
        data = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            data["predicted_salary"] = inference(data).round()
            st.dataframe(data)
