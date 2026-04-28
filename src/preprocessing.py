# --- Library imports ---
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import numpy as np
import pandas as pd

# --- Function definitions ---
def clean_raw_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Performs initial cleaning and type casting on the raw dataset.
    
    This function standardizes column types, handles missing values in financial columns, and encodes the target variable into a format suitable for machine learning.
    
    Args:
        dataframe (pd.DataFrame): the raw input dataset
    
    Returns:
        pd.DataFrame: a cleaned copy of the original DataFrame
    
    Raises:
        TypeError: if the input is not a pandas DataFrame
        ValueError: if the 'Churn' target contains unexpected labels"""
    if not isinstance(dataframe,pd.DataFrame):
        raise TypeError('Input must be a pandas DataFrame')
    
    # •Work on a copy to ensure the original dataframe remains untouched (immutability)
    dataframe = dataframe.copy()

    # •Convert 'TotalCharges' to numeric, handling potential empty strings or errors
    if 'TotalCharges' in dataframe.columns:
        dataframe['TotalCharges'] = pd.to_numeric(dataframe['TotalCharges'],errors='coerce')

        # •Filling 'NaNs' with 0 as missing 'TotalCharges' imply new customers ('tenure' = 0)
        dataframe['TotalCharges'] = dataframe['TotalCharges'].fillna(0.0)

    # •Standardizing categorical labels for consistency
    if 'InternetService' in dataframe.columns:
        dataframe['InternetService'] = dataframe['InternetService'].replace({'dsl': 'DSL'})

    # •Encoding the target 'Churn' variable into binary integers
    if 'Churn' in dataframe.columns:
        churn_mapping = {'Churned': 1,'Stayed': 0}
        dataframe['Churn'] = dataframe['Churn'].map(churn_mapping)

        if dataframe['Churn'].isna().any():
            raise ValueError('Unexpected values found in \'Churn\' column (expected \'Churned\' or \'Stayed\')')
    return dataframe

def cross_feature_crosstabs(dataframe: pd.DataFrame,base_column: str,feature_columns: list[str]) -> dict[str,pd.DataFrame]:
    """Generates contingency tables for a base column against multiple features.
    
    This utility function automates bivariate analysis by creating contingency tables (frequency tables).
    It is primarily used to identify relationships between categorical features and the target variable, helping to uncover business insights during the exploratory data analysis (EDA) phase.
    
    Args:
        dataframe (pd.DataFrame): the dataset to analyze
        base_column (str): the primary variable for comparison (typically the target)
        feature_columns (list[str]): a list of categorical columns to cross-reference
    
    Returns:
        dict[str,pd.DataFrame]: a dictionary where keys are feature names and values are pandas DataFrames representing the contingency tables
    
    Raises:
        TypeError: if the input DataFrame is not a pandas DataFrame"""
    if not isinstance(dataframe,pd.DataFrame):
        raise TypeError('Input must be a pandas DataFrame')
    
    results = {}
    for column in feature_columns:
        # •Verify that both columns exist in the DataFrame to avoid 'KeyErrors'
        if column in dataframe.columns and base_column in dataframe.columns:
            # •'normalize=index' can be added here if percentages are needed instead of counts
            results[column] = pd.crosstab(dataframe[base_column],dataframe[column])
    return results

def encoding_binary_variables(dataframe: pd.DataFrame,binary_features: list[str] | None = None) -> pd.DataFrame:
    """Encodes categorical binary variables into numerical integers.
    
    This function maps 'Yes'/'No' and 'Female'/'Male' labels to 1 and 0.
    Standardizing these binary features is a crucial step before modeling to ensure compatibility with distance-based and linear algorithms.
    
    Args:
        dataframe (pd.DataFrame): the dataset to process
        binary_features (list[str] | None, optional): a list of columns to encode (defaults to 'None') [if 'None', a default list of telecommunications-specific features is used]
    
    Returns:
        pd.DataFrame: a copy of the DataFrame with binary variables encoded
    
    Raises:
        TypeError: if the input DataFrame is not a pandas DataFrame"""
    if not isinstance(dataframe,pd.DataFrame):
        raise TypeError('Input must be a pandas DataFrame')
    
    # •Work on a copy to maintain data immutability
    dataframe = dataframe.copy()

    # •Default feature list based on telecommunications dataset structure
    if binary_features is None:
        binary_features = ['gender','SeniorCitizen','Partner','Dependents','PhoneService','MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','PaperlessBilling']
    
    # •Standard mapping for binary classification
    binary_mapping = {'No': 0,'Yes': 1,'Male': 0,'Female': 1}

    for column in binary_features:
        if column in dataframe.columns:
            # •'replace' is used to ensure values not in the map remain unchanged (like 0/1 already there)
            dataframe[column] = dataframe[column].replace(binary_mapping)
    return dataframe

def get_preprocessor(dataframe: pd.DataFrame,use_standard_scaler: bool = True,use_tenure_mapper: bool = True) -> ColumnTransformer:
    """Configures the 'scikit-learn' 'ColumnTransformer' for the data pipeline.
    
    This function defines the transformation steps for numerical, categorical, and custom feature groups.
    Using a 'ColumnTransformer' ensures that preprocessing logic is consistent across training and inference.
    
    Args:
        dataframe (pd.DataFrame): the input dataset used to validate column existence
        use_standard_scaler (bool, optional): whether to scale numerical features (defaults to 'True')
        use_tenure_mapper (bool, optional): whether to apply custom tenure mapping (defaults to 'True')
    
    Returns:
        ColumnTransformer: a configured 'scikit-learn' transformer object
    
    Raises:
        TypeError: if the input is not a pandas DataFrame
        KeyError: if required columns are missing from the DataFrame"""
    if not isinstance(dataframe,pd.DataFrame):
        raise TypeError('Input must be a pandas DataFrame')
    
    # •Define feature groups based on project requirements
    numerical_columns = ['tenure','MonthlyCharges','TotalCharges','TotalServices','MonthlyperService']
    categorical_columns = ['InternetService','Contract','PaymentMethod']
    tenure_column = ['tenureGroup']

    # •Validate that columns exist in the provided dataset
    required_columns = numerical_columns+categorical_columns+tenure_column
    missing_columns = [column for column in required_columns if column not in dataframe.columns]
    if missing_columns:
        raise KeyError(f'Missing required columns: {missing_columns}')
    
    # •Define transformers
    transformers = [('tenure_mapper',tenureMapper(),tenure_column),
                    ('numerical','passthrough',numerical_columns),
                    ('categorical',OneHotEncoder(drop='first',handle_unknown='ignore'),categorical_columns)]
    return ColumnTransformer(transformers=transformers)

def split_feature_types(dataframe: pd.DataFrame,target_column: str | None = 'Churn') -> tuple[list[str],list[str]]:
    """Separates feature column names by their data type.
    
    This function automatically categorizes columns into numerical and categorical lists, making it easy to define separate transformation pipelines.
    It also optionally excludes the target variable from these lists.
    
    Args:
        dataframe (pd.DataFrame): the input dataset
        target_column (str | None, optional): the name of the target variable to exclude from the returned lists (defaults to 'None') [if 'None', 'Churn' variable is chosen]
    
    Returns:
        tuple[list[str],list[str]]: a tuple containing
            - categorical_features (list[str]): list of categorical column names
            - numerical_features (list[str]): list of numerical column names
    
    Raises:
        TypeError: if the input is not a pandas DataFrame"""
    if not isinstance(dataframe,pd.DataFrame):
        raise TypeError('Input must be a pandas DataFrame')
    
    # •Identify features by data type
    numerical_features = dataframe.select_dtypes(include='number').columns.tolist()
    categorical_features = dataframe.select_dtypes(include=['object','category']).columns.tolist()

    # •Remove the target column from the list if it exists to avoid leakage
    if target_column and target_column in numerical_features:
        numerical_features.remove(target_column)
    return categorical_features, numerical_features

def standardize_service_columns(dataframe: pd.DataFrame,service_columns: list[str] | None = None) -> pd.DataFrame:
    """Consolidates redundant categorical labels in service-related features.
    
    This function maps secondary negative responses (e.g., 'No internet service') to a standard 'No' label.
    This reduces feature dimensionality and improves the robustness of categorical encoding.
    
    Args:
        dataframe (pd.DataFrame): the dataset to process
        service_columns (list[str] | None, optional): list of columns to standardize (defaults to 'None') [if 'None', a default list of service features is used]
    
    Returns:
        pd.DataFrame: a copy of the DataFrame with standardized labels
    
    Raises:
        TypeError: if the input is not a pandas DataFrame"""
    if not isinstance(dataframe,pd.DataFrame):
        raise TypeError('Input must be a pandas DataFrame')
    
    # •Work on a copy to ensure immutability
    dataframe = dataframe.copy()

    # •Default list of features requiring standardization in the telecommunications dataset
    if service_columns is None:
        service_columns = ['MultipleLines','OnlineSecurity','OnlineBackup', 'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    
    # •Mapping redundant 'No' categories to a single value
    standardization_map = {'No phone service': 'No','No internet service': 'No'}

    for column in service_columns:
        if column in dataframe.columns:
            dataframe[column] = dataframe[column].replace(standardization_map)
    return dataframe

# --- Class definitions ---
class FeatureEngineering(BaseEstimator,TransformerMixin):
    """Custom 'scikit-learn' transformer for telecommunications feature engineering.
    
    This class automates the creation of domain-specific features such as service bundles, monthly efficiency metrics, and risk indicators.
    Inheriting from 'BaseEstimator' and 'TransformerMixin' allows it to be integrated directly into 'scikit-learn' pipelines.
    
    Attributes:
        threshold (float): the median of 'MonthlyCharges' learned during fit"""
    
    def __init__(self):
        self.threshold = None
    
    def fit(self,X: pd.DataFrame,y=None):
        """Learns dataset statistics required for feature engineering.
        
        Args:
            X (pd.DataFrame): training data containing 'MonthlyCharges'
            y ('None'): ignored, present for 'scikit-learn' API compatibility
        
        Returns:
            self: the fitted transformer instance
        
        Raises:
            KeyError: if 'MonthlyCharges' is missing from the input DataFrame"""
        if 'MonthlyCharges' not in X.columns:
            raise KeyError('\'MonthlyCharges\' column is required for fitting')
        
        self.threshold = X['MonthlyCharges'].median()
        return self
    
    def transform(self,X: pd.DataFrame) -> pd.DataFrame:
        """Applies feature engineering transformations to the dataset.
        
        Creates new features including 'TotalServices', 'SecurityPackage', 'MonthlyperService', 'AverageMonthlySpent', and 'ContractSpendRisk'.
        
        Args:
            X (pd.DataFrame): input data to transform
        
        Returns:
            pd.DataFrame: transformed DataFrame with enriched features
        
        Raises:
            KeyError: if required columns for transformations are missing"""
        # •Defensive copy to prevent side effects on the original dataset
        X = X.copy()

        required_columns = ['MonthlyCharges','Contract','tenure']
        for column in required_columns:
            if column not in X.columns:
                raise KeyError(f'Missing required column for transformation: {column}')
        
        # •Define service-related features
        services = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']

        # 1. Total services: quantitative count of active subscriptions
        available_services = [column for column in services if column in X.columns]
        X['TotalServices'] = X[available_services].apply(lambda x: x.isin(['Yes',1])).sum(axis=1)

        # 2. Security package: binary indicator for bundled security services
        online_security, online_backup = X['OnlineSecurity'].isin(['Yes',1]), X['OnlineBackup'].isin(['Yes',1])
        X['SecurityPackage'] = (online_security & online_backup).astype(int)

        # 3. Monthly per service: unit cost of services to detect 'over-billing'
        X['MonthlyperService'] = X['MonthlyCharges']/(X['TotalServices']+1)

        # 4. Average monthly spent: historical billing consistency
        X['AverageMonthlySpent'] = X['TotalCharges']/(X['tenure']+1)

        # 5. Tenure grouping: categorical segments for customer seniority
        X['tenureGroup'] = pd.cut(X['tenure'],bins=[0,12,24,48,np.inf],labels=['0-12 months','1-2 years','2-4 years','+4 years'],include_lowest=True)

        # 6. Contract spend risk: high-value customers on flexible, high-churn contracts
        X['ContractSpendRisk'] = ((X['Contract'] == 'Month-to-month') & (X['MonthlyCharges'] > self.threshold)).astype(int)
        return X

class tenureMapper(BaseEstimator,TransformerMixin):
    """Custom 'scikit-learn' transformer for ordinal encoding of tenure groups.
    
    This transformer converts categorical tenure ranges into a meaningful numerical hierarchy.
    It is designed to be used in a 'scikit-learn' pipeline following a grouping transformation."""

    def __init__(self):
        """Initializes the ordinal mapping for tenure segments."""
        self.tenure_map = {'0-12 months': 0,'1-2 years': 1,'2-4 years': 2,'+4 years': 3}
    
    def fit(self,X: pd.DataFrame,y=None):
        """Validates input data. No statistical learning is required.
        
        Args:
            X (pd.DataFrame): input features
            y ('None'): ignored
        
        Returns:
            self: the fitted instance
        
        Raises:
            TypeError: if the input is not a pandas DataFrame"""
        if not isinstance(X,pd.DataFrame):
            raise TypeError('Input X must be a pandas DataFrame')
        return self
    
    def transform(self,X: pd.DataFrame) -> pd.DataFrame:
        """Applies ordinal encoding to the 'tenureGroup' column.
        
        Args:
            X (pd.DataFrame): DataFrame containing the 'tenureGroup' column
        
        Returns:
            pd.DataFrame: DataFrame with encoded tenure values
        
        Raises:
            KeyError: if 'tenureGroup' is missing from the input columns"""
        
        # •Defensive copy to protect source data integrity
        X = X.copy()

        if 'tenureGroup' not in X.columns:
            raise KeyError('\'tenureGroup\' column is required for transformation')
        
        # •Map categories to integers while preserving order
        X['tenureGroup'] = X['tenureGroup'].map(self.tenure_map)
        return X
    
    def get_feature_names_out(self,input_features: list = None):
        """Ensures compatibility with 'scikit-learn''s feature tracking in pipelines.
        
        Args:
            input_features (list, optional): names of input features (defaults to 'None')
        
        Returns:
            np.ndarray: names of the output features"""
        if input_features is None:
            return np.array(['tenureGroup'],dtype=object)
        return np.array(input_features,dtype=object)