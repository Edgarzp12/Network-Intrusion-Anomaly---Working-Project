"""
train.py
--------
Trains the three anomaly-detection models and saves them to disk.

Each model is wrapped in a small dataclass so the rest of the codebase
always gets back a uniform object with `.predict(X)` and `.score(X)`
methods, regardless of which model is underneath.

Saving strategy
---------------
- Isolation Forest / One-Class SVM → joblib pickle (.pkl)
- Autoencoder                       → Keras native format (.keras)
  The threshold (percentile of training MSE) is saved alongside as a
  small .npy file so evaluation can reuse it.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

# Unified wrapper

@dataclass
class TrainedModel:
    """
    Common interface returned by every train_* function.

    Attributes
    ----------
    name        : Human-readable label used in reports.
    _model      : The underlying sklearn or Keras object.
    _threshold  : Only used by the Autoencoder to store the MSE cutoff.
    train_time  : Seconds taken to fit.
    """
    name: str
    _model: object
    _threshold: float | None = field(default=None, repr=False)
    train_time: float = 0.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Return an array of +1 (normal) or -1 (anomaly) for each sample.
        Matches the sklearn convention used by Isolation Forest and SVM.
        """
        if self.name == "Autoencoder":
            mse = _reconstruction_mse(self._model, X)
            return np.where(mse > self._threshold, -1, 1)
        return self._model.predict(X)

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Return a raw anomaly score for each sample.
        Higher values → more anomalous (we negate where needed so the
        direction is always consistent: high score = more suspicious).
        """
        if self.name == "Autoencoder":
            # Reconstruction error: high MSE = high suspicion
            return _reconstruction_mse(self._model, X)
        # sklearn's decision_function: higher = more normal, so we negate
        return -self._model.decision_function(X)

# Isolation Forest

def train_isolation_forest(
    X: np.ndarray,
    contamination: float = 0.1,
    n_estimators: int = 100,
    random_state: int = 42,
    models_dir: str = "models",
) -> TrainedModel:
    """
    Fit an Isolation Forest.

    How it works (recap)
    --------------------
    Builds `n_estimators` random trees. Each tree recursively splits
    a random feature at a random threshold. Anomalies live in sparse
    regions and get isolated near the root → short average path length
    → high anomaly score.

    `contamination` sets where on the score distribution the decision
    boundary sits.  For KDD99, tune this to match the actual attack
    fraction in your sample.

    Parameters
    ----------
    X             : Scaled feature matrix (n_samples, n_features).
    contamination : Expected fraction of anomalies.
    n_estimators  : Number of isolation trees.
    """
    print(f"  Training Isolation Forest (trees={n_estimators}, contamination={contamination})...")
    t0 = time.time()

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,       # use all CPU cores
    )
    model.fit(X)

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    path = os.path.join(models_dir, "isolation_forest.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")

    return TrainedModel(name="Isolation Forest", _model=model, train_time=elapsed)

# One-Class SVM

def train_one_class_svm(
    X: np.ndarray,
    nu: float = 0.1,
    models_dir: str = "models",
) -> TrainedModel:
    """
    Fit a One-Class SVM with an RBF kernel.

    How it works
    ------------
    Learns a hypersphere (in kernel space) that encloses most of the
    training data.  Points outside the sphere are flagged as anomalies.
    `nu` is an upper bound on the fraction of outliers AND a lower bound
    on the fraction of support vectors — treat it like `contamination`.

    Caveat: scales as O(n²) with sample size.  Works fine at 10 000
    rows; can be slow at 100 000+.  Consider SGDOneClassSVM for large sets.
    """
    print(f"  Training One-Class SVM (nu={nu}, kernel=rbf)...")
    t0 = time.time()

    model = OneClassSVM(kernel="rbf", nu=nu, gamma="scale")
    model.fit(X)

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    path = os.path.join(models_dir, "one_class_svm.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")

    return TrainedModel(name="One-Class SVM", _model=model, train_time=elapsed)


# Autoencoder

def train_autoencoder(
    X: np.ndarray,
    epochs: int = 20,
    batch_size: int = 256,
    threshold_percentile: int = 95,
    models_dir: str = "models",
) -> TrainedModel | None:
    """
    Build and train a symmetric autoencoder.

    Architecture
    ------------
    Input(n_features)
        → Dense(2×enc_dim, ReLU)   # encoder: compress
        → Dense(enc_dim, ReLU)     # bottleneck
        → Dense(2×enc_dim, ReLU)   # decoder: reconstruct
        → Dense(n_features, linear)

    How it works
    ------------
    Trained only on the full dataset (unsupervised).  Normal traffic
    patterns are seen so often that the network learns to reconstruct
    them well.  Attack traffic — rare, different — produces high MSE.
    The threshold (a percentile of training MSE) separates the two.

    Returns None if TensorFlow is not installed.
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError:
        print("  [Autoencoder] TensorFlow not found — skipping. Install with: pip install tensorflow")
        return None

    n_features = X.shape[1]
    enc_dim = max(4, n_features // 4)

    print(f"  Training Autoencoder (features={n_features}, bottleneck={enc_dim}, epochs={epochs})...")
    t0 = time.time()

    # Architecture 
    inp     = keras.Input(shape=(n_features,))
    encoded = keras.layers.Dense(enc_dim * 2, activation="relu")(inp)
    encoded = keras.layers.Dense(enc_dim,     activation="relu")(encoded)
    decoded = keras.layers.Dense(enc_dim * 2, activation="relu")(encoded)
    decoded = keras.layers.Dense(n_features,  activation="linear")(decoded)

    autoencoder = keras.Model(inp, decoded, name="autoencoder")
    autoencoder.compile(optimizer="adam", loss="mse")

    autoencoder.fit(
        X, X,                          # input == target (reconstruction task)
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        validation_split=0.1,
        verbose=0,
    )

    # Threshold 
    # Compute reconstruction error on the training set and use the
    # `threshold_percentile`-th percentile as the anomaly cutoff.
    # Points above the threshold at inference time are flagged as anomalies.
    train_mse = _reconstruction_mse(autoencoder, X)
    threshold = float(np.percentile(train_mse, threshold_percentile))
    print(f"  Anomaly threshold (p{threshold_percentile} of train MSE): {threshold:.4f}")

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Save 
    model_path = os.path.join(models_dir, "autoencoder.keras")
    thresh_path = os.path.join(models_dir, "autoencoder_threshold.npy")
    autoencoder.save(model_path)
    np.save(thresh_path, np.array([threshold]))
    print(f"  Saved → {model_path}")
    print(f"  Saved → {thresh_path}")

    return TrainedModel(
        name="Autoencoder",
        _model=autoencoder,
        _threshold=threshold,
        train_time=elapsed,
    )


# Loading helpers (for inference / evaluation without retraining)

def load_isolation_forest(models_dir: str = "models") -> TrainedModel:
    model = joblib.load(os.path.join(models_dir, "isolation_forest.pkl"))
    return TrainedModel(name="Isolation Forest", _model=model)


def load_one_class_svm(models_dir: str = "models") -> TrainedModel:
    model = joblib.load(os.path.join(models_dir, "one_class_svm.pkl"))
    return TrainedModel(name="One-Class SVM", _model=model)


def load_autoencoder(models_dir: str = "models") -> TrainedModel | None:
    try:
        from tensorflow import keras
    except ImportError:
        return None
    model = keras.models.load_model(os.path.join(models_dir, "autoencoder.keras"))
    threshold = float(np.load(os.path.join(models_dir, "autoencoder_threshold.npy"))[0])
    return TrainedModel(name="Autoencoder", _model=model, _threshold=threshold)


# Internal helper

def _reconstruction_mse(model, X: np.ndarray) -> np.ndarray:
    """Per-sample mean squared reconstruction error."""
    X_hat = model.predict(X, verbose=0)
    return np.mean(np.square(X - X_hat), axis=1)