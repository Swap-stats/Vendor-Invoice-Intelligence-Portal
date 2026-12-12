import sqlite3
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Database path (resolve relative to this file so the script works from any directory)
PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "data" / "inventory.db"
if not DB_PATH.exists():
    DB_PATH = PROJECT_DIR.parent / "inventory.db"


# Load and extract data
def load_vendor_invoice_data():

    conn = sqlite3.connect(DB_PATH)

    query = """
    WITH purchase_agg AS (
        SELECT
            p.PONumber,
            COUNT(DISTINCT p.Brand) AS total_brands,
            SUM(p.Quantity) AS total_item_quantity,
            SUM(p.Dollars) AS total_item_dollars,
            AVG(
                julianday(p.ReceivingDate) - julianday(p.PODate)
            ) AS avg_receiving_delay

        FROM purchases p
        GROUP BY p.PONumber
    )

    SELECT
        vi.PONumber,
        vi.Quantity AS invoice_quantity,
        vi.Dollars AS invoice_dollars,
        vi.Freight,

        (julianday(vi.InvoiceDate) -
         julianday(vi.PODate)) AS days_po_to_invoice,

        (julianday(vi.PayDate) -
         julianday(vi.InvoiceDate)) AS days_to_pay,

        pa.total_brands,
        pa.total_item_quantity,
        pa.total_item_dollars,
        pa.avg_receiving_delay

    FROM vendor_invoice vi

    LEFT JOIN purchase_agg pa
        ON vi.PONumber = pa.PONumber
    """

    df = pd.read_sql_query(query, conn)

    conn.close()

    return df


# Create invoice risk labels
def create_invoice_risk_label(row):

    if abs(
        row["invoice_dollars"] -
        row["total_item_dollars"]
    ) > 5:

        return 1

    if row["avg_receiving_delay"] > 10:

        return 1

    return 0


# Prepare features and target
def prepare_features(df):

    df["flag_invoice"] = df.apply(
        create_invoice_risk_label,
        axis=1
    )

    # Selected features from your notebook
    features = [
        "invoice_quantity",
        "invoice_dollars",
        "Freight",
        "total_item_quantity",
        "total_item_dollars"
    ]

    X = df[features]

    y = df["flag_invoice"]

    return X, y


# Split data and scale features
def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler
    )