# config.py
SAMPLE_SIZE     = 10_000
CONTAMINATION   = 0.1
RANDOM_STATE    = 42
N_ESTIMATORS    = 100   # Isolation Forest trees
SVM_NU          = 0.20
AE_EPOCHS       = 20
AE_BATCH_SIZE   = 256
AE_THRESHOLD_PCT = 95   # reconstruction error percentile

DATA_RAW_DIR       = "data/raw"
DATA_PROCESSED_DIR = "data/processed"
MODELS_DIR         = "models"
REPORTS_DIR        = "reports/figures"
