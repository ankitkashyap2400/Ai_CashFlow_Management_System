
from fastapi import FastAPI

# Database
from api.database import Base, engine
from api.models.transaction import Transaction





from api.routes.predictions import router as prediction_router
# API routers
from api.routes.transactions import router as transaction_router
from api.routes.uploads import router as upload_router
from api.routes.analytics import router as analytics_router


# Initialize FastAPI application FIRST
app = FastAPI(
    title="AI Cash Flow Prediction API",
    description="Backend for AI-based cash flow forecasting",
    version="1.0.0"
)


# Create database tables
Base.metadata.create_all(bind=engine)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "AI Cash Flow Prediction API is running"
    }


# Health check
@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


# Register routers AFTER app creation
app.include_router(transaction_router)
app.include_router(upload_router)
app.include_router(analytics_router)
app.include_router(prediction_router)