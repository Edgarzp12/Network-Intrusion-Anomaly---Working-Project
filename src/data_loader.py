"""
data_loader.py
--------------
Responsible for one thing only: fetching the raw KDD Cup 99 dataset
and returning it as a pandas DataFrame.

Keeping I/O separate from preprocessing means you can swap the data
source later (e.g. a live CSV, a database) without touching any other
module.
"""

import pandas as pd
from sklearn.datasets import fetch_kddcup99


def load_kdd_data(sample_size: int | None = None, random_state: int = 42) -> pd.DataFrame:
    """
    Download (or load from sklearn's cache) the KDD Cup 99 dataset.

    Parameters
    ----------
    sample_size : int | None
        If given, randomly sample this many rows.  Useful during
        development to keep iteration fast.  Pass None for the full set.
    random_state : int
        Seed for reproducibility when sampling.

    Returns
    -------
    pd.DataFrame
        Raw dataframe including the 'labels' column.
    """
    # fetch_kddcup99 downloads the dataset once and caches it locally.
    # as_frame=True returns a DataFrame directly instead of a numpy array.
    data = fetch_kddcup99(as_frame=True)
    df: pd.DataFrame = data.frame

    if sample_size is not None:
        # Stratified sampling would be ideal here, but KDD99 is already
        # heavily imbalanced, so plain random sampling is fine for a baseline.
        df = df.sample(n=sample_size, random_state=random_state)

    return df.reset_index(drop=True)


def print_summary(df: pd.DataFrame) -> None:
    """Print a quick overview of shape, types, and label distribution."""
    print(f"Shape       : {df.shape}")
    print(f"\nColumn types:\n{df.dtypes}")
    print(f"\nLabel distribution (top 10):\n{df['labels'].value_counts().head(10)}")