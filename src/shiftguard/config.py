"""Fixed settings. Everything here was chosen before looking at the OOT Drift Test split."""

SEED = 20260101

# Row count of the real train_transaction.csv; guards results/ against synthetic data.
REAL_ROW_COUNT = 590_540

DAY = 86_400
WEEK = 7 * DAY

# Cost matrix in USD (docs/SPEC.md section e). These are modelling assumptions, not measurements.
FP_FIXED_COST = 15.0
FP_AMOUNT_RATE = 0.02
REVIEW_COST = 8.0

HEADLINE_BUDGETS = (0.02, 0.05, 0.10)
PRIMARY_BUDGET = 0.05
FRONTIER_BUDGETS = tuple(round(i / 100, 2) for i in range(21))

# Policy parameters searched on OOT Validation only.
BLOCK_MULTIPLIERS = (1.0, 0.6, 0.8, 1.25, 1.5, 2.0)  # 1.0 first: ties go to theory
PRIORITY_ALPHAS = (0.05, 0.10, 0.20)

CONFORMAL_ALPHAS = (0.05, 0.10)
PRIMARY_ALPHA = 0.10

ECE_BINS = 15
LOG_LOSS_CLIP = 1e-6

# Delayed-label recalibration: days until a fraud label is assumed to be known.
LABEL_DELAYS_DAYS = (7, 14, 30)
PRIMARY_DELAY_DAYS = 14

BOOTSTRAP_REPS = 2_000
BOOTSTRAP_BLOCK_DAYS = 3
SIGN_FLIP_REPS = 100_000

# Fixed hyperparameters: no search was run on any later split.
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.4,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "max_bin": 255,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 8,
    "verbosity": -1,
}
# Small settings for the synthetic fixture (tests and the demo bundle only).
DEMO_LGBM_PARAMS = {"num_leaves": 7, "min_data_in_leaf": 20, "num_threads": 2}
MAX_ROUNDS = 2_000
EARLY_STOPPING_ROUNDS = 100
TRAIN_HOLDOUT_FRACTION = 0.10
