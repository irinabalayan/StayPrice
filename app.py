"""Run with: python -m uvicorn app:app --reload"""
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from backend.model import Listing, PriceModel, ROOT

app = FastAPI(title="StayPrice AI", version="2.0", description="Historical Berlin nightly-price estimation")

@lru_cache(maxsize=1)
def get_model():
    return PriceModel()

@app.get("/api/health")
def health():
    model = get_model()
    return {"status": "ok", "model": model.metadata["model_name"], "engine": "python_catboost"}

@app.get("/api/metadata")
def metadata():
    return get_model().metadata

@app.get("/api/market")
def market():
    d = get_model().data
    return {key: d[key] for key in ("districts", "rooms", "market", "counts")}

@app.post("/api/predict")
def predict(listing: Listing):
    try:
        return get_model().predict(listing)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

# Register the API first; all other paths serve the dashboard.
app.mount("/", StaticFiles(directory=str(ROOT / "docs"), html=True), name="dashboard")
