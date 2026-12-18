from fastapi import FastAPI

app = FastAPI(
    title="BasketAII API",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "BasketAII",
    }
