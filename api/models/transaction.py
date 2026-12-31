
from sqlalchemy import Column, Integer, String, Float, Date, DateTime
from sqlalchemy.sql import func

from api.database import Base

class Transaction(Base):

    __tablename__ = "transactions"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    date = Column(
        Date,
        nullable=False,
        index=True
    )

    type = Column(
        String(20),
        nullable=False
    )

    category = Column(
        String(100),
        nullable=True
    )

    amount = Column(
        Float,
        nullable=False
    )

    payment_method = Column(
        String(50),
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )