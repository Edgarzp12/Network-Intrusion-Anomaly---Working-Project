"""
preprocessing.py
----------------
Transforms the raw KDD99 DataFrame into numeric arrays ready for
model training and evaluation.

Three responsibilities:
  1. Decode byte-string columns that sklearn returns on some platforms.
  2. Encode categorical columns (protocol_type, service, flag) as integers.
  3. Scale all features to zero mean / unit variance.

The fitted scaler and encoders are returned so you can apply the
*same* transformation to new data at inference time without re-fitting.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Types

class FittedPreprocessor:
    """
    Thin container that holds the fitted objects produced by `preprocess()`.
    Lets you call `transform_new(df)` on unseen data using the same fitting.
    """
    def __init__(
        self,
        encoder: OneHotEncoder,
        feature_names: list[str],
    ):
        self.encoder = encoder
        self.feature_names = feature_names

    def transform_new(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the fitted encoders + scaler to a new raw DataFrame."""
        df = _decode_bytes(df.copy())
        df, _ = _encode_categoricals(df, self.encoder, fit=False)
        df = df[self.feature_names]   # enforce column order
        return df.values.astype(float)  # ensure numeric dtype


# Public API

def preprocess(df: pd.DataFrame) -> tuple[np.ndarray, pd.Series, FittedPreprocessor]:
    """
    Full preprocessing pipeline.

    Steps
    -----
    1. Copy the dataframe so we never mutate the original.
    2. Extract binary ground-truth labels (normal=1, attack=-1).
    3. Decode any byte-string columns (sklearn quirk on some builds).
    4. Label-encode the three categorical columns.
    5. StandardScale all numeric features.

    Parameters
    ----------
    df : pd.DataFrame
        Raw output from `load_kdd_data()`.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
        Scaled feature matrix.
    y : pd.Series
        Binary labels: +1 = normal, -1 = anomaly/attack.
    preprocessor : FittedPreprocessor
        Holds fitted scaler + encoders for reuse.
    """
    df = df.copy()

    # Step 1: extract labels
    # KDD99 labels are byte strings like b'normal.' or b'neptune.'
    # We convert to a simple binary signal:  normal → +1,  anything else → -1
    y = df["labels"].apply(_binarize_label)
    df = df.drop(columns=["labels"])

    # Step 2: decode byte strings
    df = _decode_bytes(df)

    # Step 3: encode categoricals
    # OneHotEncoder turns string categories into binary columns (e.g. 'tcp'→[1,0], 'udp'→[0,1]).
    # We fit here and store the fitted encoders in the preprocessor object.
    encoder = None
    df, encoder = _encode_categoricals(df, encoder, fit=True)

    feature_names = df.columns.tolist()

    # Step 4: scale features
    # StandardScaler: x' = (x - mean) / std
    # Essential for One-Class SVM; beneficial for the Autoencoder too.
    # Isolation Forest is scale-invariant, but scaling doesn't hurt it.
    X_raw = df.values.astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)          # ✅ fit scaler here

    preprocessor = FittedPreprocessor(encoder, scaler, feature_names)
    return X_scaled, y, preprocessor                # ✅ return scaled X

    preprocessor = FittedPreprocessor(encoder, feature_names)
    return X_raw, y, preprocessor


def print_class_balance(y: pd.Series) -> None:
    """Show how many normal vs anomaly samples are in the processed set."""
    n_normal = (y == 1).sum()
    n_anom   = (y == -1).sum()
    total    = len(y)
    print(f"  Normal  (+1): {n_normal:>6}  ({100*n_normal/total:.1f}%)")
    print(f"  Anomaly (-1): {n_anom:>6}  ({100*n_anom/total:.1f}%)")


# Private helpers

def _binarize_label(label) -> int:
    """
    Map a raw KDD99 label to +1 (normal) or -1 (anomaly).
    Handles both byte strings (b'normal.') and plain strings ('normal.').
    """
    decoded = label.decode() if isinstance(label, bytes) else str(label)
    return 1 if decoded.strip() == "normal." else -1


def _decode_bytes(df: pd.DataFrame) -> pd.DataFrame:
    """
    On some sklearn / platform combinations, object columns contain
    Python byte strings (b'tcp') instead of plain strings.
    This function decodes them uniformly.
    """
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].dropna().iloc[0] if len(df) > 0 else None:
            try:
                df[col] = df[col].apply(
                    lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
                )
            except Exception:
                pass   # already a string, skip
    return df


def _encode_categoricals(
    df: pd.DataFrame,
    encoder: OneHotEncoder | None,
    fit: bool,
):
    categorical_cols = df.select_dtypes(include=["object"]).columns

    if len(categorical_cols) == 0:
        return df, encoder

    if fit:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
        encoded = encoder.fit_transform(df[categorical_cols])
    else:
        encoded = encoder.transform(df[categorical_cols])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(categorical_cols),
        index=df.index
    )

    # Drop original categorical columns
    df = df.drop(columns=categorical_cols)

    # Concatenate encoded columns
    df = pd.concat([df, encoded_df], axis=1)

    return df, encoder