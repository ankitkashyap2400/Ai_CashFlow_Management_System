
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.database import get_db

from api.services.feature_service import (
    prepare_latest_sequence,
    prepare_cashflow_history
)

from api.services.prediction_service import prediction_service


router = APIRouter(
    prefix="/predictions",
    tags=["Predictions"]
)


# Existing next-day endpoint
@router.post("/next-day")
def predict_next_day(db: Session = Depends(get_db)):

    try:
        sequence = prepare_latest_sequence(db)

        prediction = prediction_service.predict_next_day(
            sequence
        )

        return prediction

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# New 7-day and 30-day forecast endpoint
@router.post("/future")
def predict_future(
    forecast_days: int,
    db: Session = Depends(get_db)
):

    try:

        if forecast_days not in [7, 30]:
            raise ValueError(
                "forecast_days must be either 7 or 30."
            )

        history_df = prepare_cashflow_history(db)

        predictions = prediction_service.predict_future(
            history_df=history_df,
            forecast_days=forecast_days
        )

        return {
            "forecast_days": forecast_days,
            "predictions": predictions
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
