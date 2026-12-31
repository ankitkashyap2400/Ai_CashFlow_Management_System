
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

try:
    with engine.connect() as connection:

        result = connection.execute(
            text("SELECT version();")
        )

        print("PostgreSQL connected successfully!")
        print(result.scalar())

except Exception as e:
    print("Database connection failed:")
    print(e)
