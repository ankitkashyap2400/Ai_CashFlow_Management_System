from datetime import date
from pydantic import BaseModel



class ForecastResponse(BaseModel):
    forecast_date: date
    cash_inflow: float
    cash_outflow: float
    net_cashflow: float