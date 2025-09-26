import streamlit as st
import pandas as pd
import pickle
import tensorflow as tf

# Load model and encoders
model = tf.keras.models.load_model('ann_model.h5')

with open('sc.pkl','rb') as f:
    sc = pickle.load(f)
with open('le.pkl','rb') as f:
    le = pickle.load(f)
with open('ohe.pkl','rb') as f:
    ohe = pickle.load(f)

# UI
st.title('Customer Churn Prediction')
st.write('Enter customer details to predict the churn probability.')

geography = st.selectbox('Geography', ['France','Spain','Germany'])
gender = st.selectbox('Gender', ['Male','Female'])
age = st.slider('Age', min_value=18, max_value=100)
balance = st.number_input('Balance', min_value=0.0)
credit_score = st.number_input('Credit Score', min_value=300, max_value=850)
estimated_salary = st.number_input('Estimated Salary', min_value=0.0)
tenure = st.number_input('Tenure', min_value=0, max_value=10)
num_of_products = st.slider('Number of Products', min_value=1, max_value=4)
has_cr_card = st.selectbox('Has Credit Card', options=['Yes','No'])
is_active_member = st.selectbox('Is Active Member', options=['Yes','No'])

# Convert categorical inputs
gender_enc = le.transform([gender])[0]
geo_enc = ohe.transform([[geography]]).toarray()
geo_df = pd.DataFrame(geo_enc, columns=ohe.get_feature_names_out(['Geography']))

# Create input DataFrame
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [gender_enc],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [1 if has_cr_card == 'Yes' else 0],
    'IsActiveMember': [1 if is_active_member == 'Yes' else 0],
    'EstimatedSalary': [estimated_salary]
})

# Combine with Geography encoding
input_data = pd.concat([input_data.reset_index(drop=True), geo_df], axis=1)

# Ensure feature order (must match training)
feature_order = [
    'CreditScore','Gender','Age','Tenure','Balance',
    'NumOfProducts','HasCrCard','IsActiveMember','EstimatedSalary',
    'Geography_France','Geography_Germany','Geography_Spain'
]
input_data = input_data[feature_order]

# Scale
inp_data_sc = sc.transform(input_data)

# Predict
if st.button('Predict Churn'):
    y_pred = model.predict(inp_data_sc)
    prob = y_pred[0][0]
    st.write(f"### Churn Probability: {prob:.2f}")
    if prob > 0.5:
        st.error("⚠️ This customer is likely to churn.")
    else:
        st.success("✅ This customer is likely to stay.")
