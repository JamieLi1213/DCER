
PyTorch implementation of TD3_DCER.

## Results
Each .npy file in results/ holds the evaluation returns of one run (one random seed): 201 values, one every 5,000 time steps. The first value is the evaluation before training and is excluded; Max and AUC are computed from the remaining 200 values.
compare/, ablation/ and parameter/ contain the runs of Tables 2, 4 and 5, and the *_metrics.csv files give the means, 95% confidence intervals and p-values.
