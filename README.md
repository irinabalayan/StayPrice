# StayPrice AI 2.0 — Berlin Airbnb price prediction

An end-to-end machine learning project for our university course. The system estimates the nightly listed price of a Berlin property and presents historical market insights, benchmark comparisons, guest-capacity scenarios, and model evaluation.

## Problem statement

Airbnb listing prices depend on many interacting and nonlinear factors including location, capacity, room type, property type, minimum stay and reviews. This supervised regression project predicts prices of previously unseen listings using historical Berlin listing data.

## Website and original trained model

The project has two working modes using the **same original saved Tuned CatBoost model**, not an independently retrained model:

1. **Full-stack mode (recommended for the professor demo)** — FastAPI serves the frontend and uses native CatBoost in Python.
2. **GitHub Pages mode** — the same frontend automatically uses an equivalent JavaScript export of the original model when a Python API is unavailable. No separate server is needed to demonstrate the predictor on a static host.

The sidebar and prediction status indicate the active inference engine. All market statistics are derived from historical observations, not a live Airbnb service.

## Project structure

```text
StayPrice_Complete/
├── app.py                     FastAPI application and API routes
├── backend/
│   └── model.py               Validated inputs, feature engineering, inference
├── docs/                      HTML, CSS, JS, original model export, market data
├── artifacts/                 Original model.joblib, metadata, aggregate results
├── data/                      Local raw data (excluded from Git)
├── scripts/export_web.py      Recreate the original browser-model export
├── tests/                     Native API and browser inference tests
├── StayPrice_AI_2.ipynb       Final full ML experiment notebook
├── train.py                   Optional selected-model training script
├── requirements.txt
├── requirements-notebook.txt
├── Dockerfile
└── README.md
```

## 1. Run the full-stack website locally

Use Python 3.11 or 3.12. In a terminal, open the extracted project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open **http://127.0.0.1:8000**. The interactive API documentation is available at **http://127.0.0.1:8000/docs** (FastAPI Swagger UI). Stop with Ctrl+C.

The original final model is already bundled; you do not need to run training before opening the application. No external API key, login, or database is required. Use your existing Conda data science environment instead of a virtualenv if preferred. If you encounter an OpenMP error on an Apple Silicon Mac, install the matching OpenMP runtime in that environment (e.g. `conda install -c conda-forge llvm-openmp`). On Windows, activate with `.venv\Scripts\activate`.

### Backend API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Verify the Python model is loaded |
| GET | /api/metadata | Original model metadata and evaluation |
| GET | /api/market | Historical aggregate market data |
| POST | /api/predict | Predict price and capacity scenarios from property inputs |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"district":"Mitte","neighbourhood":"Alexanderplatz","room_type":"Entire home/apt","property_type":"Entire rental unit","guests":4,"bedrooms":2,"beds":2,"baths":1,"minimum_nights":2,"availability_365":168,"reviews":11,"rating":4.84}'
```

The original model estimates approximately **196.69 price units** for these inputs. This is a different example from the notebook's 173.02 calculation because location coordinates and other inputs differ.

Optional Docker deployment:
```bash
docker build -t stayprice .
docker run --rm -p 8000:8000 stayprice
```
The Docker setup is supplied for portability; a container build was not tested here.

## 2. Run the Jupyter notebook

```bash
python -m pip install -r requirements-notebook.txt
jupyter notebook StayPrice_AI_2.ipynb
```

Open the notebook from the project root. The original experiment includes EDA, cleaning, feature engineering, host-grouped cross-validation, nine candidate models, five randomized CatBoost configurations, hold-out evaluation, sensitivity analysis, permutation importance, SHAP, and a demonstration prediction. The final notebook's historical outputs have been cleared for the GitHub version; its results are recorded in the aggregate artifacts. Run all cells to regenerate the outputs in the local `experiments/` folder. Training time and results can differ by environment.

To retrain **only** the selected configuration:

```bash
python train.py
```

This writes to `experiments/retrained/`. It never overwrites the original approved model in `artifacts/` by default. Replacing the deployed model would also require matching metadata, evaluation and browser export.

To regenerate the browser export from the shipped original model:
```bash
python scripts/export_web.py
```

## 3. Upload to GitHub

Create an empty GitHub repository in your own account. In the project root:
```bash
git init
git add .
git status
git commit -m "Complete StayPrice AI ML project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

If you already have a cloned repository, copy the new project files into it, merge any existing README/requirements carefully, and use your existing remote rather than adding another one.

**Check `git status` before committing.** The private ZIP includes the original data for local experiments, but `data/` individual listing files, generated experiments, virtual environments and other local files are ignored. If they were previously committed to Git, .gitignore does not untrack them automatically.

### GitHub Pages demo

Open your repository's **Settings → Pages**, choose **Deploy from a branch**, the default branch (usually main), and **/docs**. The browser uses the exact original CatBoost export. GitHub Pages does not run Python; for the Python API, use the local server (or deploy the included server to a Python-capable host). The Python service automatically serves the same web interface.

## Original results and model selection

| Metric | Tuned CatBoost (held-out test) | Median baseline |
|---|---:|---:|
| MAE | 42.1731 | 61.1224 |
| RMSE | 112.8281 | 134.5228 |
| R² | 0.2579 | -0.0549 |

**31.0% lower MAE than the baseline.** The selected original model has 700 trees, depth 7, learning rate 0.05, L2 leaf regularization 3, and random strength 2. The notebook uses a log1p target and expm1 to return to the original price scale.

The optional selected-model training script was tested and reproduced the original test metrics exactly in the current environment. The original saved model was verified on all 1,805 saved held-out test examples; its predictions agree with the recorded test predictions to numerical precision. The browser export was checked against native CatBoost for 50 held-out inputs (maximum absolute difference less than 0.000001 price units). The notebook's original custom example predicts **173.02** using its particular training-default feature values.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
node tests/test_browser.mjs
```

These test the API, invalid input handling, guest scenarios, and agreement between the exported browser and native Python model. Node is needed only for the browser inference test.

## Data and limitations

The supplied historical snapshot contains 13,327 listing records from Berlin, December 2023; 9,374 valid positive prices remain after target cleaning. Development and hold-out sets are grouped by host: 7,569 and 1,805 observations respectively. Currency was not independently verified. All priced listings have empty amenities arrays; amenity effects cannot be estimated. The website uses neighbourhood median coordinates and training defaults for unspecified host/review information. Historical listed prices do not represent actual bookings or guaranteed current rates. Obtain permission for any public data/model redistribution. Do not commit individual listings or credentials.
