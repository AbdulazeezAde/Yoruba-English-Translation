"""Data loading utilities for English->Yoruba translation project.

Functions:
- load_dataframe(path): load CSV/TSV into pandas DataFrame
- clean_dataframe(df): drop NA, force types, reset index
- to_hf_dataset(df, test_size=0.1): convert to Hugging Face Dataset and split
"""
from typing import Tuple
import pandas as pd
from datasets import Dataset


def load_dataframe(path: str, sep: str = "\t") -> pd.DataFrame:
    """Load a CSV/TSV file into a pandas DataFrame."""
    df = pd.read_csv(path, sep=sep)
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Perform minimal cleaning: drop NA and cast text columns to str."""
    df = df.dropna()
    if "English" in df.columns:
        df["English"] = df["English"].astype(str)
    if "Yoruba" in df.columns:
        df["Yoruba"] = df["Yoruba"].astype(str)
    return df.reset_index(drop=True)


def to_hf_dataset(df: pd.DataFrame, test_size: float = 0.1) -> Tuple[Dataset, Dataset]:
    """Convert pandas DataFrame to a Hugging Face Dataset and split into train/test."""
    ds = Dataset.from_pandas(df)
    split = ds.train_test_split(test_size=test_size)
    return split["train"], split["test"]
