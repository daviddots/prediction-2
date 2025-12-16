
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor # To ensure the model type is known for joblib

# Load model artifacts
final_model = joblib.load('final_random_forest_model.joblib')
preprocessor = joblib.load('preprocessor.joblib')
y_scaler = joblib.load('y_scaler.joblib')
rfe_selector_support = joblib.load('rfe_selector_support.joblib')

# Extract unique categories from the preprocessor
def get_categories(preprocessor_obj, transformer_name, feature_index):
    try:
        # Access the OneHotEncoder from the ColumnTransformer
        ohe = preprocessor_obj.named_transformers_[transformer_name]
        # The categories_ attribute is a list of arrays, one array per feature
        return ohe.categories_[feature_index].tolist()
    except Exception as e:
        st.error(f"Error extracting categories for feature index {feature_index} from {transformer_name}: {e}")
        return []

# Assuming the order of categorical_features is ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
# from the original ColumnTransformer setup.
# We need to map these to the correct index in preprocessor.named_transformers_['cat'].categories_

# Find the 'cat' transformer
cat_transformer = None
for name, transformer, features in preprocessor.transformers_:
    if name == 'cat':
        cat_transformer = transformer
        break

if cat_transformer:
    # Get the feature names used for the categorical transformer in the ColumnTransformer
    # The order here must match the order during preprocessing
    categorical_features_order = ['fuel', 'seller_type', 'transmission', 'owner', 'brand'] # Explicitly define the order
    
    # Create a dictionary to map feature name to its categories
    cat_mapping = {feat: cat_transformer.categories_[i].tolist() 
                   for i, feat in enumerate(categorical_features_order)}

    unique_fuels = cat_mapping.get('fuel', [])
    unique_seller_types = cat_mapping.get('seller_type', [])
    unique_transmissions = cat_mapping.get('transmission', [])
    unique_owners = cat_mapping.get('owner', [])
    unique_brands = cat_mapping.get('brand', [])
else:
    st.error("Categorical transformer 'cat' not found in preprocessor.")
    unique_fuels = []
    unique_seller_types = []
    unique_transmissions = []
    unique_owners = []
    unique_brands = []

# Streamlit App
st.title('Car Price Prediction App')

st.markdown("### Enter Car Details for Prediction")

# Input widgets
km_driven = st.number_input('Kilometers Driven', min_value=0, max_value=1000000, value=50000, step=1000)
car_age = st.number_input('Car Age (Years)', min_value=0, max_value=50, value=5, step=1)

fuel = st.selectbox('Fuel Type', unique_fuels)
seller_type = st.selectbox('Seller Type', unique_seller_types)
transmission = st.selectbox('Transmission Type', unique_transmissions)
owner = st.selectbox('Owner Type', unique_owners)
brand = st.selectbox('Brand', unique_brands)

if st.button('Predict Selling Price'):
    # Create a DataFrame from user inputs
    input_data = pd.DataFrame([{
        'km_driven': km_driven,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'brand': brand,
        'car_age': car_age
    }])

    # Ensure columns are in the same order as X used for training
    # The original X had columns: 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'brand', 'car_age'
    # The preprocessor expects these columns
    expected_X_columns = ['km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'brand', 'car_age']
    input_data = input_data[expected_X_columns]

    try:
        # Apply preprocessing
        processed_input = preprocessor.transform(input_data)

        # Select features using the RFE support mask
        selected_input = processed_input[:, rfe_selector_support]

        # Make prediction
        scaled_prediction = final_model.predict(selected_input)

        # Inverse transform the prediction
        original_prediction = y_scaler.inverse_transform(scaled_prediction.reshape(-1, 1))[0][0]

        st.success(f'Predicted Selling Price: ₹ {original_prediction:,.2f}')
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

