import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# ===============================
# Daftar kolom (HARUS SAMA PERSIS
# dengan saat training model)
# ===============================
ALL_COLUMNS = [
    'MSSubClass', 'MSZoning', 'LotFrontage', 'LotArea', 'Street',
    'LotShape', 'LandContour', 'Utilities', 'LotConfig', 'LandSlope',
    'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle',
    'OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', 'RoofStyle',
    'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrArea', 'ExterQual',
    'ExterCond', 'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure',
    'BsmtFinType1', 'BsmtFinSF1', 'BsmtFinType2', 'BsmtFinSF2', 'BsmtUnfSF',
    'TotalBsmtSF', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical',
    '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'BsmtFullBath',
    'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr',
    'KitchenQual', 'TotRmsAbvGrd', 'Functional', 'Fireplaces', 'GarageType',
    'GarageYrBlt', 'GarageFinish', 'GarageCars', 'GarageArea', 'GarageQual',
    'GarageCond', 'PavedDrive', 'WoodDeckSF', 'OpenPorchSF',
    'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'MiscVal',
    'MoSold', 'YrSold', 'SaleType', 'SaleCondition'
]

# ===============================
# Load model
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "random_forest_model.pkl"))

# ===============================
# UI Streamlit
# ===============================
st.title("🏠 Prediksi Harga Rumah")
st.write("Masukkan **data numerik** sesuai dataset training")

input_data = {}

st.header("Input Data Rumah")

for col in ALL_COLUMNS:
    input_data[col] = st.number_input(
        label=col,
        value=0.0
    )

# ===============================
# Prediksi
# ===============================
if st.button("Prediksi Harga"):
    df_input = pd.DataFrame([input_data])
    hasil = model.predict(df_input)

    harga = float(hasil[0][0])
    st.success(f"💰 Prediksi Harga Rumah: ${harga:,.0f}")
