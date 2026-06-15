import os
import pandas as pd

_script_dir = os.path.dirname(os.path.abspath(__file__))
_local_csv_path = os.path.join(_script_dir, "..", "data", "bank_raw.csv")
_remote_csv_url = "https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv"


def load_bank_dataset(drop_unknown: bool = True) -> pd.DataFrame:
    if os.path.exists(_local_csv_path):
        df = pd.read_csv(_local_csv_path)
    else:
        df = pd.read_csv(_remote_csv_url, sep=None, engine="python")

    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].astype(str).str.strip()

    if drop_unknown:
        for col in ["job", "marital", "education", "housing", "loan", "default"]:
            if col in df.columns:
                df = df[df[col] != "unknown"]
        df = df.reset_index(drop=True)

    df["subscribed"] = (df["y"] == "yes").astype(int)
    df["has_housing_loan"] = (df["housing"] == "yes").astype(int)

    return df



if __name__ == "__main__":
    data = load_bank_dataset()
    print("Shape:", data.shape)
    print("\nColumn types:")
    print(data.dtypes)
    print("\nDerived boolean columns (proportion of 1s):")
    print(data[["subscribed", "has_housing_loan"]].mean())
