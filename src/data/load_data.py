
import pandas as pd


def load_transactions(path="data/raw/transactions.csv"):

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])

    print("Dataset loaded successfully!")
    print("Shape:", df.shape)

    return df


if __name__ == "__main__":
    df = load_transactions()
    print(df.head())
