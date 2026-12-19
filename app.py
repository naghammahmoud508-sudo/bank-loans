import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

with open("style.css", "r", encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.set_page_config(page_title="Bank Loan Approval App", page_icon="🏦", layout="centered")

# 1. اسم المشروع واسم الطالبة
st.title("🏦 Bank Loan Approval Prediction")
st.caption("Mini-Project | Prepared by: **Nagham Mahmoud AbouAssi**")
st.write("Enter the client's financial details below to predict loan approval.")

# 2. تحميل الموديل وملف المقارنة
model = joblib.load("loan_model.pkl")
comparison_df = pd.read_csv("model_comparison.csv")

# 3. خانات الإدخال
col1, col2 = st.columns(2)
with col1:
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=100000, value=8000, step=500)
    loan_term = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60], index=2)

with col2:
    loan_amount = st.number_input("Loan Amount", min_value=5000, max_value=500000, value=40000, step=1000)
    credit_history = st.selectbox("Credit History (1 = Good, 0 = Bad)", [1, 0])

# 4. زر التوقع وعرض النتيجة ونسبة الثقة
if st.button("Predict"):
    input_data = pd.DataFrame({
        "monthly_income": [monthly_income],
        "loan_amount": [loan_amount],
        "loan_term_months": [loan_term],
        "credit_history": [credit_history]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    confidence = max(probability) * 100

    if prediction == 1:
        st.success(f"Result: Loan Approved (Outcome = 1) - Confidence: {confidence:.1f}%")
    else:
        st.error(f"Result: Loan Rejected (Outcome = 0) - Confidence: {confidence:.1f}%")

st.divider()

# 5. جدول مقارنة بين الموديلين
st.subheader("Model Comparison")
st.dataframe(comparison_df, hide_index=True, use_container_width=True)

# 6. رسم بياني لأهم 3 عوامل أثرت في القرار (Decision Tree)
st.subheader("Top 3 Important Features (Decision Tree)")
features = ["monthly_income", "loan_amount", "loan_term_months", "credit_history"]
importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False).head(3)

fig, ax = plt.subplots(figsize=(6, 3))
importances.sort_values().plot(kind="barh", color="#1f77b4", ax=ax)
ax.set_xlabel("Importance")
ax.set_title("Top 3 Features Affecting Loan Decision")
st.pyplot(fig)