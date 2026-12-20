"""Run: python -m unittest discover -s tests -p 'test_*.py'"""
import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from app import app, get_model


class StayPriceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.payload = dict(district="Mitte", neighbourhood="Alexanderplatz",
                            room_type="Entire home/apt", property_type="Entire rental unit",
                            guests=4, bedrooms=2, beds=2, baths=1, minimum_nights=2,
                            availability_365=168, reviews=11, rating=4.84)

    def test_frontend_and_api(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/app.mjs").status_code, 200)
        self.assertEqual(self.client.get("/api/health").json()["engine"], "python_catboost")
        self.assertAlmostEqual(self.client.get("/api/metadata").json()["test_metrics"]["MAE"], 42.17308292212702)
        self.assertEqual(self.client.get("/api/market").json()["counts"]["valid"], 9374)

    def test_original_model_prediction(self):
        res = self.client.post("/api/predict", json=self.payload)
        self.assertEqual(res.status_code, 200)
        result = res.json()
        self.assertAlmostEqual(result["price"], 196.69198132331982, places=5)
        self.assertEqual(result["source"], "python_catboost")
        self.assertAlmostEqual(next(x["price"] for x in result["scenarios"] if x["guests"] == 4), result["price"])
        self.assertEqual(result["benchmark"]["median"], 120.0)
        res = self.client.post("/api/predict", json={**self.payload,"guests":6})
        self.assertAlmostEqual(res.json()["price"], 223.61962341845776, places=5)

    def test_invalid_input(self):
        for bad in ({"guests": 0}, {"beds": 0}, {"rating": 6}, {"neighbourhood":"Not a neighbourhood"}):
            self.assertEqual(self.client.post("/api/predict", json={**self.payload, **bad}).status_code, 422)

    def test_no_reviews(self):
        result = self.client.post("/api/predict", json={**self.payload, "reviews": 0, "rating": None})
        self.assertEqual(result.status_code, 200)
        self.assertGreater(result.json()["price"], 0)


if __name__ == "__main__":
    unittest.main()
