"""
main.py
-------
Entry point for the full pipeline.

Run from your project root:
    python main.py

What happens
------------
1. Load raw KDD99 data.
2. Preprocess: decode → encode categoricals → scale.
3. Train all three models (Isolation Forest, One-Class SVM, Autoencoder).
4. Evaluate each model and save plots to reports/figures/.
5. Print a final comparison table.
"""

import os
import config

from src.data_loader   import load_kdd_data, print_summary
from src.preprocessing import preprocess, print_class_balance
from src.train         import train_isolation_forest, train_one_class_svm, train_autoencoder
from src.evaluate      import evaluate_all
import numpy as np
import pandas as pd

def main() -> None:
    # ── 0. Ensure output directories exist ───────────────────────────────
    os.makedirs(config.DATA_PROCESSED_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    # 1. Load
    print("\n[1/4] Loading data...")
    df = load_kdd_data(
        sample_size=config.SAMPLE_SIZE,
        random_state=config.RANDOM_STATE,
    )
    print_summary(df)

    # 2. Preprocess
    print("\n[2/4] Preprocessing...")
    X, y, preprocessor = preprocess(df)
    from sklearn.model_selection import train_test_split
    import numpy as np

    # Separate normal vs anomaly
    X_normal = X[y == 1]
    X_anomaly = X[y == -1]

    # Split NORMAL data only
    X_train, X_normal_test = train_test_split(
        X_normal,
        test_size=0.3,
        random_state=42
    )

    # Downsample anomalies
    X_anomaly_sample = X_anomaly[np.random.choice(
        len(X_anomaly),
        size=len(X_normal_test),  # balance
        replace=False
    )]

    X_test = np.vstack([X_normal_test, X_anomaly_sample])
    y_test = np.concatenate([
        np.ones(len(X_normal_test)),
        -np.ones(len(X_anomaly_sample))
    ])

    from sklearn.preprocessing import StandardScaler

    print_class_balance(y_test)

    # 3. Train
    print("\n[3/4] Training models...")
    models = []

    iso = train_isolation_forest(
        X_train,
        contamination=config.CONTAMINATION,
        n_estimators=config.N_ESTIMATORS,
        random_state=config.RANDOM_STATE,
        models_dir=config.MODELS_DIR,
    )
    models.append(iso)

    svm = train_one_class_svm(
        X_train,
        nu=config.SVM_NU,
        models_dir=config.MODELS_DIR,
    )
    models.append(svm)

    ae = train_autoencoder(
        X_train,
        epochs=config.AE_EPOCHS,
        batch_size=config.AE_BATCH_SIZE,
        threshold_percentile=config.AE_THRESHOLD_PCT,
        models_dir=config.MODELS_DIR,
    )

    if ae is not None:
        models.append(ae)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    # 4. Evaluate
    print("\n[4/4] Evaluating...")
    summary = evaluate_all(
        models = models,
        X = X_test,
        y = y_test,
        reports_dir=config.REPORTS_DIR,
    )

    print("\nAll done.")
    print(f"  Models saved in  : {config.MODELS_DIR}/")
    print(f"  Plots saved in   : {config.REPORTS_DIR}/")


if __name__ == "__main__":
    main()