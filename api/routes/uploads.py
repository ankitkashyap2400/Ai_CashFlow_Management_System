
import csv
import io

from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from api.database import get_db
from api.models.transaction import Transaction


router = APIRouter(
    prefix="/transactions",
    tags=["CSV Upload"]
)


@router.post("/upload")
async def upload_transactions(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

    # Validate file extension
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    # Read CSV file
    content = await file.read()

    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 5 MB."
        )

    if not content.strip():
        raise HTTPException(
            status_code=400,
            detail="CSV file is empty."
        )

    try:
        csv_text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="CSV must use UTF-8 encoding."
        )

    # Read CSV data
    reader = csv.DictReader(io.StringIO(csv_text))

    if not reader.fieldnames:
        raise HTTPException(
            status_code=400,
            detail="CSV headers are missing."
        )

    reader.fieldnames = [
        name.strip().lower() for name in reader.fieldnames
    ]

    # Validate required columns
    required_columns = {"date", "type", "amount"}

    if not required_columns.issubset(set(reader.fieldnames)):
        raise HTTPException(
            status_code=400,
            detail="Required columns: date, type, amount. "
                   "Optional columns: category, payment_method."
        )

    transactions = []

    # Process each CSV row
    for row_number, row in enumerate(reader, start=2):

        if row_number > 10001:
            raise HTTPException(
                status_code=400,
                detail="Maximum 10,000 transactions allowed."
            )

        try:
            # Parse date
            raw_date = (row.get("date") or "").strip()

            try:
                transaction_date = datetime.strptime(
                    raw_date, "%d-%m-%Y"
                ).date()
            except ValueError:
                try:
                    transaction_date = date.fromisoformat(raw_date)
                except ValueError:
                    raise ValueError(
                        "Date must be DD-MM-YYYY or YYYY-MM-DD"
                    )

            # Normalize transaction type
            raw_type = (row.get("type") or "").strip().lower()

            if raw_type in ["income", "inflow", "credit"]:
                transaction_type = "Income"
            elif raw_type in ["expense", "outflow", "debit"]:
                transaction_type = "Expense"
            else:
                raise ValueError(
                    "Type must be Income or Expense"
                )

            # Validate amount
            amount = Decimal(
                (row.get("amount") or "").strip()
            )

            if not amount.is_finite() or amount <= 0:
                raise ValueError(
                    "Amount must be a positive number"
                )

            if amount.as_tuple().exponent < -2:
                raise ValueError(
                    "Amount cannot have more than 2 decimal places"
                )

            if amount >= Decimal("1000000000000"):
                raise ValueError("Amount is too large")

            # Optional fields
            category = (
                (row.get("category") or "").strip() or None
            )

            payment_method = (
                (row.get("payment_method") or "").strip() or None
            )

            transaction = Transaction(
                date=transaction_date,
                type=transaction_type,
                category=category,
                amount=amount,
                payment_method=payment_method
            )

            transactions.append(transaction)

        except (ValueError, InvalidOperation, AttributeError) as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid data at CSV row {row_number}: {str(e)}"
            )

    if not transactions:
        raise HTTPException(
            status_code=400,
            detail="No transaction records found in CSV."
        )

    # Insert records into PostgreSQL
    try:
        db.add_all(transactions)
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Database error. CSV upload failed."
        )

    return {
        "message": "CSV uploaded successfully",
        "total_records_inserted": len(transactions)
    }
