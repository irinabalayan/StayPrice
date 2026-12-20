"""Server-side feature engineering and native CatBoost inference."""
import json
from pathlib import Path
from math import radians, sin, cos, asin, sqrt, log1p, isfinite

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


class Listing(BaseModel):
    """User-entered property characteristics; derived features are computed here."""
    model_config = ConfigDict(extra="forbid")
    district: str = Field(min_length=1, max_length=100)
    neighbourhood: str = Field(min_length=1, max_length=100)
    room_type: str = Field(min_length=1, max_length=100)
    property_type: str = Field(min_length=1, max_length=150)
    guests: int = Field(ge=1, le=16)
    bedrooms: int = Field(ge=0, le=14)
    beds: int = Field(ge=1, le=29)
    baths: float = Field(ge=0, le=10, multiple_of=0.5)
    shared_bathroom: bool = False
    minimum_nights: int = Field(ge=1, le=365)
    availability_365: int = Field(ge=0, le=365)
    instant_bookable: bool = False
    reviews: int = Field(ge=0, le=2363)
    rating: float | None = Field(default=None, ge=0, le=5)


def distance_km(lat, lon, ref_lat, ref_lon):
    lat, lon, ref_lat, ref_lon = map(radians, (lat, lon, ref_lat, ref_lon))
    a = sin((lat - ref_lat) / 2)**2 + cos(lat)*cos(ref_lat)*sin((lon - ref_lon) / 2)**2
    return 12742 * asin(sqrt(min(1, max(0, a))))


class PriceModel:
    def __init__(self):
        self.metadata = json.loads((ARTIFACTS / "metadata.json").read_text())
        self.data = json.loads((ROOT / "docs" / "data.json").read_text())
        self.model = joblib.load(ARTIFACTS / "model.joblib")
        if not isinstance(self.model, CatBoostRegressor):
            raise RuntimeError("Expected the original final CatBoost model.")
        if self.model.feature_names_ != self.metadata["features"]:
            raise RuntimeError("Model and metadata feature schema do not match.")
        if not self.metadata.get("log_target_external"):
            raise RuntimeError("Expected log-price target metadata.")
        self.features = self.metadata["features"]
        self.locations = {(r["neighbourhood_group_cleansed"], r["neighbourhood_cleansed"]): r
                          for r in self.data["locations"]}
        self.market = {(r["neighbourhood_group_cleansed"],r["room_type"]): r
                       for r in self.data["market"]}

    def feature_row(self, listing: Listing):
        key = (listing.district, listing.neighbourhood)
        if key not in self.locations:
            raise ValueError("Choose a valid district and matching neighbourhood.")
        cats = self.data["categories"]
        if listing.room_type not in cats["room_type"] or listing.property_type not in cats["property_type"]:
            raise ValueError("Unknown room or property type.")
        loc = self.locations[key]
        n = listing.reviews
        rating = listing.rating if n > 0 else None
        row = dict(self.data["defaults"])
        row.update(
            neighbourhood_group_cleansed=listing.district,
            neighbourhood_cleansed=listing.neighbourhood,
            room_type=listing.room_type, property_type=listing.property_type,
            latitude=loc["latitude"], longitude=loc["longitude"],
            accommodates=listing.guests, bedrooms_extracted=listing.bedrooms,
            beds=listing.beds, bathrooms_extracted=listing.baths,
            shared_bathroom=int(listing.shared_bathroom),
            guests_per_bed=listing.guests / listing.beds,
            minimum_nights=listing.minimum_nights,
            log_minimum_nights=log1p(listing.minimum_nights),
            long_term_listing=int(listing.minimum_nights >= 30),
            availability_ratio=listing.availability_365 / 365,
            instant_bookable=int(listing.instant_bookable),
            number_of_reviews=n, log_reviews=log1p(n), has_reviews=int(n > 0),
            review_scores_rating=rating, rating_missing=int(rating is None),
        )
        for name, lat, lon in [
            ("distance_km", 52.516275, 13.377704),
            ("distance_alexanderplatz", 52.5219, 13.4132),
            ("distance_central_station", 52.5251, 13.3694),
        ]:
            row[name] = distance_km(row["latitude"], row["longitude"], lat, lon)
        if n == 0:
            row["reviews_per_month"] = None
            for key in row:
                if key.startswith("review_scores_"):
                    row[key] = None
        return row

    def predict_rows(self, rows):
        frame = pd.DataFrame(rows, columns=self.features)
        for f in self.metadata["numerical_features"]:
            frame[f] = pd.to_numeric(frame[f], errors="coerce").astype(float)
        prices = np.maximum(0, np.expm1(self.model.predict(frame, thread_count=2)))
        if not np.isfinite(prices).all():
            raise RuntimeError("Non-finite model prediction")
        return prices.tolist()

    def predict(self, listing: Listing):
        row = self.feature_row(listing)
        counts = sorted({1, 2, 4, 6, 8, listing.guests})
        values = self.predict_rows([{**row, "accommodates": g, "guests_per_bed": g/listing.beds} for g in counts])
        benchmark = self.market.get((listing.district, listing.room_type))
        price = values[counts.index(listing.guests)]
        return {"price": price, "scenarios": [{"guests": g, "price": v} for g,v in zip(counts,values)],
                "benchmark": benchmark, "model": self.metadata["model_name"], "source": "python_catboost"}
