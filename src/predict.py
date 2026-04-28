# --- Library imports ---
from typing import Any

import numpy as np
import pandas as pd

import joblib
import os

# --- Class definitions ---
class ChurnPredictor:
    """Predicts customer churn probability from raw input data.
    
    This class encapsulates the entire inference pipeline: cleaning, feature engineering, and model prediction.
    It is designed to be used in production environments, such as a 'Streamlit' dashboard or an API endpoint.
    
    Attributes:
        model (Any): the loaded 'scikit-learn' pipeline containing preprocessing and the trained model
        monthly_charges_median (float): median charges used for risk calculation"""
    
    def __init__(self,model_filename: str = 'selected_model.pkl'):
        """Initializes the predictor by loading the model from the 'models' directory."""
        current_directory = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_directory)
        model_path = os.path.join(project_root,'models',model_filename)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f'Model file not found at {model_path}')
        
        self.model = joblib.load(model_path)
        self.monthly_charges_median = 70.35
    
    def preprocess_raw_data(self,dataframe: pd.DataFrame) -> pd.DataFrame:
        """Cleans raw data and applies custom feature engineering."""
        dataframe = dataframe.copy() # Make a copy to avoid side effects (immutability)

        # 1. Cleaning and type casting
        dataframe['TotalCharges'] = pd.to_numeric(dataframe['TotalCharges'],errors='coerce').fillna(0)
        dataframe['InternetService'] = dataframe['InternetService'].replace('dsl','DSL')

        # 2. Standardizing service labels
        service_columns = ['MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
        for column in service_columns:
            dataframe[column] = dataframe[column].replace(['No phone service','No internet service'],'No')
        
        # 3. Binary encoding
        binary_map = {'Male': 0,'Female': 1,'Yes': 1,'No': 0}
        binary_columns = ['gender','SeniorCitizen','Partner','Dependents','PhoneService','MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','PaperlessBilling']
        for column in binary_columns:
            if column in dataframe.columns:
                dataframe[column] = dataframe[column].map(binary_map).fillna(dataframe[column]).astype(int)
        
        # 4. Feature engineering
        dataframe['tenureGroup'] = pd.cut(dataframe['tenure'],bins=[0,12,24,48,np.inf],labels=['0-12 months','1-2 years','2-4 years','+4 years'],include_lowest=True)

        services = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
        dataframe['TotalServices'] = dataframe[services].sum(axis=1)
        dataframe['SecurityPackage'] = ((dataframe['OnlineSecurity'] == 1) & (dataframe['OnlineBackup'] == 1)).astype(int)
        dataframe['MonthlyperService'] = dataframe['MonthlyCharges']/(dataframe['TotalServices']+1)
        dataframe['ContractSpendRisk'] = ((dataframe['Contract'] == 'Month-to-month') & (dataframe['MonthlyCharges'] > self.monthly_charges_median)).astype(int)

        # •Drop columns not used by the model
        columns_to_drop = ['customerID','Churn','AverageMonthlySpent']
        dataframe = dataframe.drop(columns=[column for column in columns_to_drop if column in dataframe.columns])
        return dataframe
    
    def predict_probabilities(self,dataframe: pd.DataFrame) -> np.ndarray:
        """Runs the full pipeline to return churn probabilities."""
        cleaned_dataframe = self.preprocess_raw_data(dataframe)
        return self.model.predict_proba(cleaned_dataframe)[:,1]