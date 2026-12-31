
from datetime import date
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, Field, ConfigDict


class TransactionCreate(BaseModel):

    date: date
    type: Literal["Income", "Expense"]
    category: Optional[str] = None

    amount: Decimal = Field(
        gt=0,
        max_digits=14,
        decimal_places=2
    )

    payment_method: Optional[str] = None


class TransactionResponse(BaseModel):

    id: int
    date: date
    type: str
    category: Optional[str]
    amount: Decimal
    payment_method: Optional[str]

    model_config = ConfigDict(from_attributes=True)
