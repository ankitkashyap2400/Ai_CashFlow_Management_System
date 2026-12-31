
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor


def build_xgboost():

    model = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    )

    return model

from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor


def build_xgboost():

    model = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    )

    return model
