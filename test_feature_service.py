
from api.database import SessionLocal

from api.services.feature_service import (
    prepare_latest_sequence
)


db = SessionLocal()

try:

    sequence = prepare_latest_sequence(
        db,
        expected_features=28
    )

    print("Feature preparation successful!")

    print("Sequence shape:", sequence.shape)

    print("Last 30 days prepared successfully!")

    print("\nFirst row:")
    print(sequence[0])

    print("\nLast row:")
    print(sequence[-1])

except Exception as e:

    print("Feature preparation failed:")
    print(e)

finally:

    db.close()
