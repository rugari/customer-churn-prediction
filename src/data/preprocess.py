import pandas as pd

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # leak: active always churns 0 & inactive always churns 1
    df = df.drop(columns=["Customer Status"])

    # mixed-type Support Calls
    df["Support Calls"] = pd.to_numeric(
        df["Support Calls"].replace("none", 0), errors="coerce"
    )

    # rebuild Payment Delay from dates
    due = pd.to_datetime("2026-" + df["Last Due Date"])
    paid = pd.to_datetime("2026-" + df["Last Payment Date"])
    df["Payment Delay"] = (paid - due).dt.days
    df = df.drop(columns=["Last Due Date", "Last Payment Date"])

    # new column
    df["High Support"] = (df["Support Calls"] >= 5).where(df["Support Calls"].notna()).astype("float")

    return df