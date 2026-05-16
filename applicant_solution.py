import json
import gdown

import numpy as np
from scipy.io import loadmat

from task_and_baseline import baseline, build_task_helpers

# Download the dataset
url = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
downloaded_file = "challenge.mat"
gdown.download(url, downloaded_file, quiet=False)

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)


def your_canceller(tx_n, rx):
    """Release placeholder: applicants should replace this with their own method."""
        # 1. Remove TX-driven non-linear interference (Stage 1)
    # This uses the baseline's polynomial model of the TX signals
    tx_interference = helpers["fit_tx_prediction"](rx)
    residual_after_tx = rx - tx_interference
    
    # 2. Remove Spatially Coherent Interference (Stage 2)
    # We apply the score filter to isolate the band where E is concentrated
    band_limited_residual = np.column_stack([
        helpers["score_filter"](residual_after_tx[:, ch]) 
        for ch in range(residual_after_tx.shape[1])
    ])
    
    # Compute the covariance matrix of the 4 RX channels
    # The external interference E is "spatially coherent" (Rank-1)
    cov = band_limited_residual.conj().T @ band_limited_residual
    
    # Find the dominant eigenvector (the spatial signature of E)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    primary_vector = eigenvectors[:, -1] # Last column is the largest eigenvalue
    
    # Project the residual onto this primary spatial component
    # shared_signal represents the time-series of the external interference E
    shared_signal = band_limited_residual @ primary_vector
    
    # Calculate the scale/phase (weights) for each channel
    denom = np.vdot(shared_signal, shared_signal) + 1e-30
    spatial_cancellation = np.zeros_like(rx)
    
    for ch in range(rx.shape[1]):
        # Calculate projection coefficient for this channel
        weight = np.vdot(shared_signal, band_limited_residual[:, ch]) / denom
        spatial_cancellation[:, ch] = weight * shared_signal
        
    # Final corrected signal: Original RX - (TX Interference + External Interference)
    return residual_after_tx - spatial_cancellation
   

print("\n=== Baseline ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)

print("=== Your Solution ===")
yours_reds, yours_avg = helpers["score"](rx, your_canceller(tx_n, rx), label="yours")

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
