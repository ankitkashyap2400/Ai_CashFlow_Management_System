
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func, case

from api.database import get_db
from api.models.transaction import Transaction


router = APIRouter(
    prefix="/analytics",
    tags=["Cash Flow Analytics"]
)


# Daily cash flow aggregation
@router.get("/daily")
def get_daily_cashflow(db: Session = Depends(get_db)):

    daily_data = (
        db.query(
            Transaction.date.label("date"),

            func.coalesce(
                func.sum(
                    case(
                        (Transaction.type == "Income", Transaction.amount),
                        else_=0
                    )
                ), 0
            ).label("cash_inflow"),

            func.coalesce(
                func.sum(
                    case(
                        (Transaction.type == "Expense", Transaction.amount),
                        else_=0
                    )
                ), 0
            ).label("cash_outflow")
        )
        .group_by(Transaction.date)
        .order_by(Transaction.date.asc())
        .all()
    )

    results = []

    for row in daily_data:

        inflow = row.cash_inflow
        outflow = row.cash_outflow

        results.append({
            "date": row.date,
            "cash_inflow": inflow,
            "cash_outflow": outflow,
            "net_cashflow": inflow - outflow
        })

    return {
        "total_days": len(results),
        "daily_cashflow": results
    }


# Overall cash flow summary
@router.get("/summary")
def get_cashflow_summary(db: Session = Depends(get_db)):

    result = db.query(
        func.coalesce(
            func.sum(
                case(
                    (Transaction.type == "Income", Transaction.amount),
                    else_=0
                )
            ), 0
        ).label("total_inflow"),

        func.coalesce(
            func.sum(
                case(
                    (Transaction.type == "Expense", Transaction.amount),
                    else_=0
                )
            ), 0
        ).label("total_outflow"),

        func.count(Transaction.id).label("total_transactions")

    ).first()

    total_inflow = result.total_inflow
    total_outflow = result.total_outflow

    return {
        "total_inflow": total_inflow,
        "total_outflow": total_outflow,
        "net_cashflow": total_inflow - total_outflow,
        "total_transactions": result.total_transactions
    }
