# --- Library imports ---
import numpy as np

# --- Function definitions ---
def calculate_psi(expected: np.ndarray,actual: np.ndarray,buckets: int = 10) -> float:
    """Calculates the Population Stability Index (PSI) between two distributions.
    
    The Population Stability Index (PSI) measures the drift between a reference distribution (expected) and a new distribution (actual).
    It is used to validate the stability of features or risk scores over time.
    
    Standard interpretation:
        - PSI < 0.1: no significant change
        - 0.1 <= PSI < 0.25: moderate change, requires monitoring
        - PSI >= 0.25: major drift, model retaining or investigation recommended
    
    Args:
        expected (np.ndarray): reference distribution (e.g., training data)
        actual (np.ndarray): distribution to test (e.g., new production data)
        buckets (int, optional): number of quantiles for discretization (defaults to 10)
    
    Returns:
        float: total Population Stability Index (PSI) value"""
    # •Define bin edges based on the quantiles of the 'expected' distribution
    breakpoints = np.percentile(expected,np.linspace(0,100,buckets+1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf

    # •Calculate relative frequencies (probabilities per bin)
    expected_percents = np.histogram(expected,bins=breakpoints)[0]/len(expected)
    actual_percents = np.histogram(actual,bins=breakpoints)[0]/len(actual)

    # •Numerical stability: replace zeros to avoid division by zero or log(0)
    expected_percents = np.where(expected_percents == 0,1e-4,expected_percents)
    actual_percents = np.where(actual_percents == 0,1e-4,actual_percents)

    # •Population stability index (PSI) formula
    psi_values = (expected_percents-actual_percents)*np.log(expected_percents/actual_percents)
    return np.sum(psi_values)