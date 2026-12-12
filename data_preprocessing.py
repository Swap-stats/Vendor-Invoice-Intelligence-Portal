import sqlite3
from contextlib import closing
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

def load_vendor_invoice_data(db_path: str | Path):
    """
    Load vendor invoice data from SQLite database.
    """
    db_path = Path(db_path).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Invoice database not found at {db_path}")

    query = "SELECT * FROM vendor_invoice"
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(query, conn)


def prepare_features(df: pd.DataFrame):
    """
    Select features and target variable.
    """
    X = df[["Dollars"]]
    y = df["Freight"]
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split dataset into train and test sets.
    """
    return train_test_split(
    X,y, test_size= test_size, random_state = random_state
    )
