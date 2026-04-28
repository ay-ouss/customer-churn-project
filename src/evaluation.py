# --- Library imports ---
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import os

# --- Function definitions ---
def calculate_campaign_roi(tp: int,fp: int,fn: int,average_clv: float,average_retention_cost: float,efficacy: float = 0.20) -> tuple[float,float]:
    """Calculates the financial impact and Return on Investment (ROI) of a retention campaign.
    
    This function evaluates the business value of the model by accounting for the costs of marketing actions, the gains from saved customers, and the opportunity cost of undetected churners.
    
    Args:
        tp (int): True Positives [TP] (correctly identified churners)
        fp (int): False Positives [FP] (non-churners targeted by mistake)
        fn (int): False Negatives [FN] (churners missed by the model)
        average_clv (float): Customer Lifetime Value [CLV] (revenue lost if they churn)
        average_retention_cost (float): cost of the retention offer (e.g., discount)
        efficacy (float, optional): probability that the offer successfully retains a churner (defaults to 0.20)
    
    Returns:
        tuple[float,float]: a tuple containing
            - net_profit (float): total financial gain/loss in currency
            - roi (float): Return on Investment (ROI) as a percentage"""
    # •Total cost of sending offers to everyone predicted as 'Churn' (TP + FP)
    total_investment = (tp+fp)*average_retention_cost

    # •Expected revenue saved (only a fraction of TPs are actually saved by the offer)   
    gross_gain = tp*efficacy*average_clv

    # •Opportunity cost: revenue lost from customers the model failed to catch
    lost_revenue = fn*average_clv

    # •Final business impact
    net_profit = gross_gain-total_investment-lost_revenue

    # •ROI calculation relative to the marketing spend
    roi = (net_profit/total_investment)*100 if total_investment > 0 else 0
    return net_profit, roi

def calculate_confusion_matrix(y_true: np.ndarray,y_probabilities: np.ndarray,threshold: float) -> tuple[int,int,int,int,float]:
    """Computes the confusion matrix components and recall for a specific threshold.
    
    This utility function transforms continuous probabilities into binary classifications based on a decision threshold, allowing for the evaluation of model performance at different risk levels.
    
    Args:
        y_true (np.ndarray): ground truth binary labels (0 or 1)
        y_probabilities (np.ndarray): predicted probabilities for the positive class
        threshold (float): the probability cutoff for classifying an instance as 1
    
    Returns:
        tuple[int,int,int,int,float]: a tuple containing
            - tp (int): True Positives [TP] (correctly identified churners)
            - fp (int): False Positives [FP] (non-churners targeted by mistake)
            - fn (int): False Negatives [FN] (churners missed by the model)
            - tn (int): True Negatives [TN] (correctly identified non-churners)
            - recall (float): the recall (sensitivity) at this threshold"""
    # •Convert probabilities to binary predictions based on the given threshold
    y_predicted = (y_probabilities >= threshold).astype(int)

    # •Calculate confusion matrix elements
    tp = int(np.sum((y_true == 1) & (y_predicted == 1)))
    fp = int(np.sum((y_true == 0) & (y_predicted == 1)))
    fn = int(np.sum((y_true == 1) & (y_predicted == 0)))
    tn = int(np.sum((y_true == 0) & (y_predicted == 0)))

    # •Calculate recall (capture rate of churners)
    recall = float(tp/(tp+fn)) if (tp+fn) > 0 else 0.0
    return tp, fp, fn, tn, recall

def calculate_sensitivity(dataframe: pd.DataFrame,threshold: float,efficacy_range: np.ndarray) -> np.ndarray:
    """Performs a sensitivity analysis on campaign efficacy.
    
    This function calculates the expected net profit across a range of retention success rates (efficacy).
    It helps stakeholders understand the 'break-even' point —the minimum efficacy required for the retention campaign to remain profitable at a given decision threshold—.
    
    Args:
        dataframe (pd.DataFrame): data containing 'churn_probability', 'actual_churn', 'clv', and 'retention_cost'
        threshold (float): the probability cutoff for targeting customers
        efficacy_range (np.ndarray): an array of floats representing different campaign success rates
    
    Returns:
        np.ndarray: an array of net profit values corresponding to each efficacy level
    
    Raises:
        ValueError: if the input DataFrame is missing required business columns"""
    # •Validation of required business and model columns
    required_columns = {'churn_probability','actual_churn','clv','retention_cost'}
    if not required_columns.issubset(dataframe.columns):
        missing_columns = required_columns-set(dataframe.columns)
        raise ValueError(f'DataFrame is missing required columns: {missing_columns}')
    
    # •Segment the population targeted by the model at the specific threshold
    targeted_customers = dataframe[dataframe['churn_probability'] >= threshold]
    tp_potential = targeted_customers[targeted_customers['actual_churn'] == 1]

    # •Calculate average financial metrics for the targeted group
    clv_mean = tp_potential['clv'].mean() if not tp_potential.empty else 0.0
    average_retention_cost = targeted_customers['retention_cost'].mean() if not targeted_customers.empty else 0.0

    profits = []
    for efficacy in efficacy_range:
        # •Calculate expected gains (saved Customer Lifetime Value [CLV]) vs. total marketing investment
        total_gain = len(tp_potential)*efficacy*clv_mean
        total_cost = len(targeted_customers)*average_retention_cost

        net_profit = total_gain-total_cost
        profits.append(net_profit)
    return np.array(profits)

def compute_clv(monthly_charges: float,remaining_months: int = 24) -> float:
    """Computes the projected Customer Lifetime Value (CLV).
    
    In the context of this churn model, the Customer Lifetime Value (CLV) represents the total revenue a customer is expected to generate over a defined horizon if they do not terminate their contract.
    This value serves as the 'amount at risk' for the business.
    
    Args:
        monthly_charges (float): the amount billed to the customer per month
        remaining_months (int, optional): the projected duration of the contractual relationship (defaults to 24)
    
    Returns:
        float: the total projected revenue (Customer Lifetime Value [CLV]) for the customer"""
    return monthly_charges*remaining_months

def compute_retention_cost(monthly_charges: float,discount_rate: float = 0.2,discount_duration: int = 6,administrative_cost: float = 5.0) -> float:
    """Calculates the total cost of a retention offer for a single customer.
    
    The cost is composed of the direct revenue loss (the discount granted to the customer) and the indirect operational expenses (administrative costs) required to execute the retention campaign.
    
    Args:
        monthly_charges (float): the current monthly bill of the customer
        discount_rate (float, optional): the percentage discount offered (defaults to 0.2)
        discount_duration (int, optional): the number of months the discount is applied (defaults to 6)
        administrative_cost (float, optional): fixed operational cost per targeted customer (defaults to 5.0)
    
    Returns:
        float: total cost of the retention intervention"""
    # •Calculation of total discount over the period and fixed costs
    variable_cost = monthly_charges*discount_rate*discount_duration
    total_cost = variable_cost+administrative_cost
    return total_cost

def evaluate_model(name: str,model: Any,search: Any,X_validation: pd.DataFrame,y_validation: pd.Series) -> dict:
    """Evaluates a trained model using a comprehensive suite of classification metrics.
    
    This function computes standard performance metris (accuracy, precision, recall) as well as advanced metrics like F2-score (weighting recall higher) and PR-AUC, which are more relevant for business-critical churn prediction.
    
    Args:
        name (str): the name of the model (e.g., 'Gradient Boosting', 'Logistic Regression')
        model (Any): the trained model object with a 'predict_proba' method
        search (Any): the fitted 'GridSearchCV' or 'RandomizedSearchCV' object used to retrieve best hyperparameters
        X_validation (pd.DataFrame): features for the validation or test set
        y_validation (pd.Series): ground truth labels for the validation or test set
    
    Returns:
        dict: a dictionary containing the model name, best hyperparameters, and all calculated performance metrics"""
    # •Generate predictions and probabilities
    y_prediction, y_probabilities = model.predict(X_validation), model.predict_proba(X_validation)[:,1]
    
    # •Compile performance results
    results = {'model': name,
               'best_parameters': search.best_params_,
               'accuracy': accuracy_score(y_validation,y_prediction),
               'precision': precision_score(y_validation,y_prediction),
               'recall': recall_score(y_validation,y_prediction),
               'f1_score': f1_score(y_validation,y_prediction),
               'f2_score': fbeta_score(y_validation,y_prediction,beta=2),
               'roc_auc': roc_auc_score(y_validation,y_probabilities),
               'pr_auc': average_precision_score(y_validation,y_probabilities)}
    return results

def find_optimal_threshold(y_true: np.ndarray,y_probabilities: np.ndarray,monthly_charges: np.ndarray,remaining_months: int,discount_rate: float,discount_duration: int,administrative_cost: float) -> tuple[float,float]:
    """Determines the decision threshold that minimizes total business cost.
    
    Instead of using a static threshold (like 0.5), this function iterates through a range of thresholds to find the point where the sum of False Negative [FN] costs (lost Customer Lifetime Value [CLV]) and Positive [TP + FP] costs (retention investment) is minimized.
    
    Args:
        y_true (np.ndarray): actual churn labels
        y_probabilities (np.ndarray): predicted churn probabilities
        monthly_charges (np.ndarray): array of monthly charges per customer
        remaining_months (int): horizon for Customer Lifetime Value (CLV) calculation
        discount_rate (float): discount rate for retention offer
        discount_duration (int): duration of the retention offer
        administrative_cost (float): fixed cost of the intervention
    
    Returns:
        tuple[float,float]: a tuple containing
            - optimal_threshold (float): the threshold that minimizes costs
            - minimal_cost (float): the corresponding minimum business cost
    
    Raises:
        ValueError: if input array lengths are inconsistent"""
    if not (len(y_true) == len(y_probabilities) == len(monthly_charges)):
        raise ValueError('Input arrays must have the same length')
    
    # •Pre-calculate financial arrays to improve performance within the loop
    clv_values = compute_clv(monthly_charges,remaining_months)
    retention_cost_values = compute_retention_cost(monthly_charges,discount_rate,discount_duration,administrative_cost)

    thresholds, costs = np.linspace(0.01,0.99,100), []
    for threshold in thresholds:
        y_predicted = (y_probabilities >= threshold).astype(int)

        # •Cost of False Negatives [FN]: missed revenue from churned customers
        fn_mask = (y_true == 1) & (y_predicted == 0)
        cost_fn = np.sum(clv_values[fn_mask])

        # •Cost of Positives [TP + FP]: total investment for all customers targeted
        p_mask = (y_predicted == 1)
        cost_p = np.sum(retention_cost_values[p_mask])
        costs.append(cost_fn+cost_p)
    
    # •Identify the threshold with the lowest associated cost
    optimal_threshold, minimal_cost = thresholds[np.argmin(costs)], float(min(costs))
    return optimal_threshold, minimal_cost

def monte_carlo_simulation(dataframe: pd.DataFrame,threshold: float,number_simulations: int = 10000,average_efficacy: float = 0.25,standard_deviation_efficacy: float = 0.05) -> np.ndarray:
    """Performs a Monte Carlo simulation to estimate the distribution of net profit.
    
    This simulation accounts for the uncertainty in campaign efficacy by modeling it as a normal distribution.
    It generates thousands of potential outcomes to provide a probabilistic view of the expected Return on Investment (ROI) and financial risk.
    
    Args:
        dataframe (pd.DataFrame): data containing 'churn_probability', 'actual_churn', 'clv', and 'retention_cost'
        threshold (float): the probability cutoff for targeting customers
        number_simulations (int, optional): number of iterations for the simulation (defaults to 10,000)
        average_efficacy (float, optional): mean success rate of the retention offer (defaults to 0.25)
        standard_deviation_efficacy (float, optional): uncertainty (volatility) of the campaign efficacy (defaults to 0.05)
    
    Returns:
        np.ndarray: an array of simulated net profit results
    
    Raises:
        ValueError: if the input DataFrame is missing required business columns"""
    # •Check for required financial and model columns
    required_columns = {'churn_probability','actual_churn','clv','retention_cost'}
    if not required_columns.issubset(dataframe.columns):
        missing_columns = required_columns-set(dataframe.columns)
        raise ValueError(f'DataFrame is missing required columns: {missing_columns}')
    
    # •Segment the population targeted by the model
    targeted_customers = dataframe[dataframe['churn_probability'] >= threshold]
    tp_potential = targeted_customers[targeted_customers['actual_churn'] == 1]

    # •Pre-calculate constants to optimize simulation speed
    sum_clv_tp = tp_potential['clv'].sum()
    total_campaign_cost = targeted_customers['retention_cost'].sum()

    # •Run the simulation
    results = []
    for _ in range(number_simulations):
        # •Draw a random efficacy rate from the normal distribution
        efficacy = np.random.normal(average_efficacy,standard_deviation_efficacy)

        # •Calculate net profit for this specific scenario
        total_gain = sum_clv_tp*efficacy
        net_profit = total_gain-total_campaign_cost
        results.append(net_profit)
    return np.array(results)

def plot_lift_curve(y_true: np.ndarray,y_probabilities: np.ndarray,color: str = None) -> float:
    """Plots the lift curve and calculates the top 10% lift.
    
    The lift curve represents the ratio of the model's performance to random guessing.
    A lift of 3.0 at the 10% decile means the model identifies 3 times more churners than a random selection of 10% of the customer base.
    
    Args:
        y_true (np.ndarray): ground truth binary labels
        y_probabilities (np.ndarray): predicted churn probabilities
        color (str, optional): line color for the plot
    
    Returns:
        float: the lift value for the first decile (top 10%)
    
    Raises:
        ValueError: if input array lengths are incosistent"""
    if len(y_true) != len(y_probabilities):
        raise ValueError('Input arrays must have the same length')
    
    # •Create a DataFrame and sort by probability (highest risk first)
    data = pd.DataFrame({'actual': y_true,'probabilities': y_probabilities})
    data = data.sort_values(by='probabilities',ascending=False).reset_index(drop=True)

    baseline_rate = data['actual'].mean()
    deciles = np.arange(0.1,1.1,0.1)
    lifts = []

    for decile in deciles:
        number_observations = int(decile*len(data))
        sub_sample = data.iloc[:number_observations]
        sample_churn_rate = sub_sample['actual'].mean()
        lift = sample_churn_rate/baseline_rate
        lifts.append(lift)
    
    # •Visualization
    plt.figure(figsize=(9,6))
    plt.plot(deciles*100,lifts,marker='o',linestyle='-',color=color,label='Model')
    plt.axhline(1,color='black',linestyle='--',label='Baseline (random selection)')

    plt.title('Lift curve: model efficiency by population segment',fontweight='bold')
    plt.xlabel('Percentage of population targeted (%)')
    plt.ylabel('Lift (gain multiplier)')

    plt.legend()
    plt.grid(True,alpha=.3)
    plt.tight_layout()
    plt.show()
    figures_directory = '../outputs/figures'
    os.makedirs(figures_directory,exist_ok=True)
    plt.savefig(os.path.join(figures_directory,'lift_curve'),dpi=300,bbox_inches='tight')
    plt.close()

    # •Return the lift at the first decile (standard benchmark)
    return float(lifts[0])

def plot_profit_analysis(models: dict,X_validation: pd.DataFrame,y_validation: np.ndarray,remaining_months: int,discount_rate: float,discount_duration: int,administrative_cost: float,colors_dictionary: dict = None) -> None:
    """Plots and compares the net profit curves for multiple models.
    
    This function identifies the optimal decision threshold for each model by calculating the expected profit across the threshold spectrum.
    It directly compares models based on their maximum financial upside rather than purely mathematical metrics.
    
    Args:
        models (dict): dictionary of model names (keys) and trained model objects (values)
        X_validation (pd.DataFrame): validation features containing 'MonthlyCharges'
        y_validation (np.ndarray): actual binary churn labels
        remaining_months (int): horizon for Customer Lifetime Value (CLV) calculation
        discount_rate (float): the percentage discount for the retention offer
        discount_duration (int): how many months the discount lasts
        administrative_cost (float): fixed cost per targeted customer
        colors_dictionary (dict, optional): mapping of model names to 'hex' colors (defaults to 'None')"""
    plt.figure(figsize=(9,6))

    # •Calculate average financial constants for the validation set
    monthly_charges = X_validation['MonthlyCharges'].values
    average_clv_validation = np.mean(compute_clv(monthly_charges,remaining_months))
    average_retention_cost_validation = np.mean(compute_retention_cost(monthly_charges,discount_rate,discount_duration,administrative_cost))

    thresholds = np.linspace(0.01,0.99,100)

    for model_name, model_object in models.items():
        probabilities = model_object.predict_proba(X_validation)[:,1]
        profits = []

        for threshold in thresholds:
            # •Reuse the internal logic for confusion matrix components
            tp, fp, fn, _, _ = calculate_confusion_matrix(y_validation,probabilities,threshold)

            # •Calculate financial outcome for this specific threshold
            profit, _ = calculate_campaign_roi(tp,fp,fn,average_clv_validation,average_retention_cost_validation)
            profits.append(profit)
        
        # •Identify the peak of the curve
        maximal_profit = max(profits)
        optimal_threshold = thresholds[np.argmax(profits)]

        # •Formatting for the plot
        color = colors_dictionary.get(model_name.lower(),'#D3D3D3') if colors_dictionary else None
        clean_name = model_name.replace('_',' ').title()

        plt.plot(thresholds,profits,label=f'{clean_name} (maximum: ${maximal_profit:,.0f})',color=color)
        plt.scatter(optimal_threshold,maximal_profit,color=color,s=100,zorder=5,edgecolors='black')
    
    # •Baseline and layout
    plt.axhline(0,color='black',linestyle='--',alpha=.5)
    plt.title('Business value comparison: net profit vs. decision threshold',fontweight='bold')
    plt.xlabel('Probability threshold (risk score)')
    plt.ylabel('Estimated net profit ($)')

    plt.legend(frameon=True,shadow=True)
    plt.grid(True,alpha=.3)
    plt.tight_layout()
    plt.show()
    figures_directory = '../outputs/figures'
    os.makedirs(figures_directory,exist_ok=True)
    plt.savefig(os.path.join(figures_directory,'net_profit_by_threshold'),dpi=300,bbox_inches='tight')
    plt.close()