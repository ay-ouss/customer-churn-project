# --- Library imports ---
from typing import Any
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

import numpy as np
import pandas as pd

import os
import sys

sys.path.append(os.path.abspath(os.path.join('..','src')))
from evaluation import evaluate_model
from preprocessing import get_preprocessor

# --- Function definitions
def store_model_performance(name: str,search: Any,X_train: pd.DataFrame,y_train: np.ndarray,X_validation: pd.DataFrame,y_validation: np.ndarray,metrics_list: list,roc_auc_list: list,models_dictionary: dict) -> None:
    """Evaluates a trained model and logs its performance metrics.
    
    This function performs cross-validation, calculates ROC-AUC scores for both training and validation sets, and updates global tracking objects for subsequent model selection.
    
    Args:
        name (str): display name for the model
        search (Any): a fitted 'scikit-learn' 'GridSearchCV'/'RandomizedSearchCV' object
        X_train (pd.DataFrame): training feature set
        y_train (np.ndarray): training target labels
        X_validation (pd.DataFrame): validation feature set
        y_validation (np.ndarray): validation target labels
        metrics_list (list): global list to store detailed evaluation metrics
        roc_auc_list (list): global list to store cross-validation summaries
        models_dictionary (dict): global dictionary to store the best estimator objects"""
    best_model = search.best_estimator_
    
    # •Generate probabilities for scoring
    y_probabilities_train = best_model.predict_proba(X_train)[:,1]
    y_probabilities_validation = best_model.predict_proba(X_validation)[:,1]

    # •Calculate performance metrics
    cross_validation_scores = cross_val_score(best_model,X_train,y_train,cv=5,scoring='roc_auc')
    train_roc_auc_score = roc_auc_score(y_train,y_probabilities_train)
    validation_roc_auc_score = roc_auc_score(y_validation,y_probabilities_validation)

    # •Executive summary of model performance
    print(f'--- {name} ---')
    print(f'•Best parameters: {search.best_params_}')
    print(f'•ROC-AUC on training set: {train_roc_auc_score:.3f}')
    print(f'•ROC-AUC on validation set: {validation_roc_auc_score:.3f}')
    print(f'•ROC-AUC mean (cross-validation): {cross_validation_scores.mean():.3f} (+/- {cross_validation_scores.std():.3f})')

    # •Log results into global tracking objects
    metrics_list.append(evaluate_model(name,best_model,search,X_validation,y_validation))

    roc_auc_list.append({'model': name,
                         'mean_roc_auc': cross_validation_scores.mean(),
                         'std_roc_auc': cross_validation_scores.std(),
                         'train_roc_auc': train_roc_auc_score,
                         'validation_roc_auc': validation_roc_auc_score})
    
    # •Store the model instance for future deployment
    model_key = name.lower().replace(' ','_')
    models_dictionary[model_key] = best_model

def train_and_optimize(model: BaseEstimator,parameters: dict,X_train: pd.DataFrame,y_train: np.ndarray,cv: int | StratifiedKFold,use_standard_scaler: bool = True,use_tenure_mapper: bool = True,search_type: str = 'grid_search',number_iterations: int = 100) -> GridSearchCV | RandomizedSearchCV:
    """Orchestrates the training and hyperparameter optimization pipeline.
    
    This function constructs a complete 'scikit-learn' pipeline combining preprocessing and modeling.
    It then performs either a Grid Search or a Randomized Search to identify the optimal hyperparameters while strictly preventing data leakage.
    
    Args:
        model (BaseEstimator): the machine learning algorithm to train
        parameters (dict): hyperparameter space to explore
        X_train (pd.DataFrame): training features
        y_train (np.ndarray): training target labels
        cv (int | StratifiedKFold): cross-validation strategy
        use_standard_scaler (bool, optional): if 'True', applies scaling (defaults to 'True')
        use_tenure_mapper (bool, optional): if 'True', applies ordinal tenure mapping (defaults to 'True')
        search_type (str, optional): optimization method ['grid_search' or 'randomized_search'] (defaults to 'grid_search')
        number_iterations (int, optional): number of parameter settings sampled for Randomized Search (defaults to 100)
    
    Returns:
        GridSearchCV | RandomizedSearchCV: the fitted search object containing the best estimator and results"""
    # •Build the end-to-end pipeline (the preprocessor is dynamically generated based on function arguments)
    pipeline = Pipeline(steps=[('preprocessor',get_preprocessor(X_train,use_standard_scaler=use_standard_scaler,use_tenure_mapper=use_tenure_mapper)),('model',model)])

    # •Initialize the search strategy
    if search_type == 'randomized_search':
        search = RandomizedSearchCV(estimator=pipeline,param_distributions=parameters,n_iter=number_iterations,cv=cv,scoring='roc_auc',n_jobs=-1,verbose=1,random_state=42)
    else:
        search = GridSearchCV(estimator=pipeline,param_grid=parameters,cv=cv,scoring='roc_auc',n_jobs=-1)
    
    # •Execute the optimization on the training data
    search.fit(X_train,y_train)
    return search