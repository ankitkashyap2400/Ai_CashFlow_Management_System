
import pandas as pd


def clean_data(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df = df.drop_duplicates(subset=["date"])

    df = df.sort_values("date")

    df = df.fillna(0)

    df = df.reset_index(drop=True)

    return df
