# Loadly: State-Level Electricity Demand Forecasting for India

[![Tests](https://github.com/Riwan000/Loadly/actions/workflows/test.yml/badge.svg)](https://github.com/Riwan000/Loadly/actions/workflows/test.yml)
[![Docker Build](https://github.com/Riwan000/Loadly/actions/workflows/deploy.yml/badge.svg)](https://github.com/Riwan000/Loadly/actions/workflows/deploy.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB)

Loadly forecasts daily electricity demand (energy met, in million units / MU) for 36 Indian states and union territories, 1 to 30 days ahead, with 90% intervals. It combines a demand-lag regression model with live Open-Meteo weather forecasts, refreshes itself from Grid-India's daily Power Supply Position (PSP) reports, and logs every forecast so it can be scored against what actually happened.

It is built for planning-horizon questions (how much energy will Maharashtra need next week, and how hot will it be) rather than intraday scheduling.

**Stack:** Python, FastAPI, scikit-learn, pandas · React 18, Vite, Tailwind, Recharts · FAISS + sentence-transformers for the assistant · Docker, GitHub Actions.

---

## Results

All numbers come from a **held-out recursive backtest**: the model is trained on data before 2025-08-30, then forecasts 1 to 30 days ahead from origins every 5 days across the following 12 months (2025-08-30 to 2026-08-29, 33 states), using actual weather and only the demand history available at each origin. The deployed model is afterwards refit on all data through 2026-08-29, so these are conservative estimates.

**Pooled RMSE across states (MU), lower is better:**

| Horizon | Previous 15-feature model | **Deployed `LR_lags`** | Persistence ("same as today") | Seasonal-naive |
| :-: | :-: | :-: | :-: | :-: |
| 1 day | 11.69 | **8.69** | 9.61 | 21.04 |
| 7 days | 20.05 | **19.07** | 20.94 | 20.94 |
| 14 days | 23.88 | **22.75** | 25.58 | 25.58 |
| 30 days | 29.89 | **28.59** | 30.71 | 32.57 |

One-step held-out accuracy: RMSE 9.12 MU, MAE 5.14 MU, R² 0.997. Summed to a national total, backtest RMSE is 92 / 224 / 255 / 292 MU at 1 / 7 / 14 / 30 days.

**Where it does and doesn't help:**
- It beats persistence at 1 day in **16 of 33 states**. The large states drive the pooled gain; for small states and UTs, whose demand barely moves day to day, "repeat yesterday" is as good or better.
- At 7 to 30 days the gain over the better naive baseline is modest: about 9% at 7 days, 11% at 14 days and 7% at 30 days.
- Ridge (alpha tuned with forward-chaining validation) and XGBoost on the same features score the same as plain least squares on mean 1..30-day RMSE (22.56 / 22.56 / 22.54), so the simplest model is deployed.

**Promotion gate.** A retrained model only replaces the current one if it beats persistence at 1 day and is at most 2% worse than the better naive baseline at 7, 14 and 30 days. If no candidate passes, the existing artifacts are left untouched (`utils/backtest.py`, `utils/train_pipeline.py`).

### Per-state error and intervals

Intervals are state-specific and widen with horizon: `forecast ± 1.645 × RMSE(state, horizon)`, using the backtest RMSE for that state at that horizon.

| State / UT | 1-day backtest RMSE | 7-day backtest RMSE | 90% margin at 7 days |
| :--- | :-: | :-: | :-: |
| Sikkim | 1.72 MU | 3.60 MU | ±5.9 MU |
| Kerala | 3.44 MU | 5.09 MU | ±8.4 MU |
| Bihar | 9.00 MU | 14.39 MU | ±23.7 MU |
| Tamil Nadu | 16.53 MU | 26.71 MU | ±43.9 MU |
| Maharashtra | 17.02 MU | 31.96 MU | ±52.6 MU |
| Gujarat | 16.11 MU | 38.88 MU | ±64.0 MU |
| Uttar Pradesh | 23.35 MU | 53.55 MU | ±88.1 MU |

---

## Data and provenance

| Source | Used for | Period |
| :--- | :--- | :--- |
| State-wise daily energy met, Zenodo dataset (originally Grid-India / POSOCO) | Demand history | 2013 to 2024-04-28 |
| Grid-India daily PSP reports, downloaded and parsed (`utils/fetch_psp_reports.py`, `utils/parse_psp_reports.py`) | Demand history and daily updates | 2024-04-29 onward |
| ERA5 reanalysis, Zenodo dataset | Historical weather features | Training period |
| Open-Meteo forecast and archive APIs | Recent and forecast weather | Live |

Earlier versions of this project filled the post-2024-04-28 gap with generated data. Those rows were removed and replaced with values parsed from real PSP reports (`utils/replace_fabricated_demand.py`); dates without a report are left missing, never interpolated. The training table was checked against the PSP data row by row: all 28,079 state-day rows from 2024-04-29 to 2026-08-29 match exactly. Re-run the check with:

```bash
python -m scripts.verify_training_provenance
```

---

## How it works

```mermaid
flowchart LR
    subgraph Data
        A1["Demand history<br/>Zenodo 2013–2024 + Grid-India PSP"]
        A2["Weather<br/>ERA5 history + Open-Meteo forecast"]
        A3["Climatology<br/>(days 17–30)"]
    end
    subgraph Model
        B1["features.py<br/>weather, CDD, calendar"]
        B2["predict_recursive<br/>demand lags and rolling stats,<br/>each prediction fed back"]
        B3["LR_lags<br/>17 features"]
    end
    subgraph Serving
        C1["FastAPI<br/>/api/forecast, analytics, ledger, mlops"]
        C2["React dashboard"]
        C3["Assistant<br/>FAISS retrieval + LLM"]
    end
    subgraph Ops
        D1["Daily update<br/>PSP + weather"]
        D2["Prediction ledger<br/>forecast vs actual"]
        D3["Drift check, retrain,<br/>promotion gate, rollback"]
    end
    A1 & A2 & A3 --> B1 --> B2 --> B3 --> C1
    C1 --> C2
    C1 --> C3
    D1 --> A1 & A2
    C1 --> D2
    D2 --> D3 --> B3
```

**Model.** `LR_lags` is a scikit-learn linear regression on the raw MU target with 17 features: demand rolling means (7/14/30 days), rolling standard deviations (7/30), day-over-day change and percent change, direct lags y(t-1) and y(t-7), mean and max temperature, the previous day's temperature, diurnal range, cooling degree days, month, day of week and a weekend flag. It is trained on all states pooled. Because it is a one-step-ahead model, multi-day forecasts run recursively: each day's prediction is appended to the demand history before the next day's features are computed (`features.predict_recursive`). Training and serving share one feature list (`features.PRODUCTION_FEATURE_NAMES`), and tests check that both compute lags identically and that no feature looks ahead.

**Weather.** Days 1 to 16 use the Open-Meteo forecast at each state's centroid (`config.py`); days 17 to 30 use climatology (per-day averages from the local weather history when available, otherwise the monthly `artifacts/climatology_reference.json`, which is what the Docker image uses). Climatology is also the fallback if the API is unreachable. Cooling degree days use a 24 °C (297.15 K) base. Extreme-heat days are those above the 95th percentile of training temperatures, about 305.3 K (32.1 °C), stored in the model metadata.

**Assistant.** The chat tab answers questions about the current forecast. Retrieval runs locally (FAISS with `all-MiniLM-L6-v2` embeddings over model metrics, state benchmarks and feature importance). The active forecast numbers are passed to the LLM (via OpenRouter) as a fixed block it is told to quote, not recompute. A keyword filter turns away clearly off-topic questions (sports, coding, general news) before any model call. Without an `OPENROUTER_API_KEY`, the assistant returns a deterministic summary built from the same forecast and retrieved snippets. The chat endpoint is limited to 10 requests per minute and 100 per day per client IP (429 with `Retry-After` beyond that), and to 500 upstream OpenRouter requests per UTC day in total (each fallback-model attempt counts), after which it falls back to the same deterministic summary; see `LOADLY_CHAT_RATE_PER_MIN`, `LOADLY_CHAT_RATE_PER_DAY`, `LOADLY_LLM_DAILY_CAP` and `LOADLY_TRUSTED_PROXY_HOPS` below. The counters are kept in memory, so they reset on restart and assume a single server process.

**Operations.**
- `utils/daily_update.py` fetches missing PSP reports and weather, upserts them, and reconciles the prediction ledger. It is idempotent and lock-protected, and can run inside the server (`LOADLY_AUTO_UPDATE=1`) or from cron or Task Scheduler.
- The **prediction ledger** stores every issued forecast and scores it (error, MAPE, interval hit) once the actual value arrives.
- The **drift detector** compares the ledger's recent verified errors (RMSE, MAPE) with baseline error levels and recommends retraining when they degrade. Retraining goes through the promotion gate and swaps artifacts atomically. Rollback restores the previous model and its metadata.
- State-changing endpoints require an `X-Admin-Key` header that matches `LOADLY_ADMIN_KEY`. If the key is unset or shorter than 24 characters, those endpoints return 503, never running unauthenticated.

---

## Quick start

Requires Python 3.10+ and Node 18+.

```bash
git clone https://github.com/Riwan000/Loadly.git
cd Loadly
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # all settings are optional
```

| Variable | Purpose |
| :--- | :--- |
| `OPENROUTER_API_KEY` | LLM replies in the assistant. Without it the assistant uses its deterministic summary. |
| `LOADLY_ADMIN_KEY` | Enables operator endpoints (retrain, rollback, data update). At least 24 characters. |
| `LOADLY_AUTO_UPDATE=1` | Runs the daily data update inside the server (`LOADLY_UPDATE_TIME`, IST, default 13:00). |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins. Defaults to localhost. |
| `LOADLY_CHAT_RATE_PER_MIN`, `LOADLY_CHAT_RATE_PER_DAY` | Assistant requests allowed per client IP (default 10 per minute, 100 per day). Over the limit the API returns 429 with `Retry-After`. |
| `LOADLY_LLM_DAILY_CAP` | Upstream OpenRouter requests per UTC day across all clients, counting each fallback-model attempt (default 500). After that the assistant returns its deterministic summary. |
| `LOADLY_TRUSTED_PROXY_HOPS` | Number of reverse proxies in front of the app (default 0). Only when it is above 0 is `X-Forwarded-For` used to find the client IP, taking the Nth entry from the right. |

**Development** (API on :8000, dashboard on :5173):

```bash
python server.py                   # API docs at http://localhost:8000/docs
cd frontend && npm install && npm run dev
```

**Docker** (API and built dashboard on one port):

```bash
docker build -t loadly .
docker run -d -p 8000:8000 --env-file .env --name loadly loadly
curl http://localhost:8000/api/health
```

The image ships the model artifacts and `data/daily_energy_met_MU.csv`, which is enough to serve forecasts. To keep data current in a container, mount a persistent volume at `/app/data` containing the data files and enable `LOADLY_AUTO_UPDATE=1`.

`streamlit run app.py` starts an older analysis workbench (charts, correlations, seasonal comparisons). The React dashboard is the main interface.

### Hosting on Google Cloud Run

The app needs about 750 MB of RAM once the assistant has loaded its embedding model, so 512 MB free tiers are too small. Cloud Run runs the Dockerfile as is with 2 GiB, scales to zero when idle, and bills only while a request is being served.

Expected cost for a demo: about $0 for compute, which stays inside the Cloud Run free tier (180,000 vCPU-seconds and 360,000 GiB-seconds a month in Tier 1 regions such as `us-central1`, roughly 50 hours of active request time at 1 vCPU and 2 GiB), plus roughly $0.15-0.30 a month for image storage in Artifact Registry above its free 0.5 GiB (the image is likely 1-1.5 GB; a cleanup policy keeps the two most recent images and removes older ones after a day). Set a budget alert (below) to catch anything unexpected. The first request after an idle period starts a new instance and takes about 20-40 s.

1. In a Google Cloud project with billing enabled, open Cloud Shell, clone this repository and run `bash deploy/cloudrun/setup.sh PROJECT_ID` (region defaults to `us-central1`). It enables the APIs, creates the image repository, a runtime service account with no roles, a deploy service account limited to deploying this one service, pushing to this one image repository and running it as the runtime account, and a Workload Identity Federation provider that accepts only this repository's `main` branch and the Cloud Run workflow. No service account keys are created. Run it with `SETUP_OPENROUTER_SECRET=1` to store `OPENROUTER_API_KEY` in Secret Manager and attach it to the service (without it the assistant gives its built-in summaries).
2. Add the four repository variables the script prints (`GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_DEPLOY_SA`) under Settings, Secrets and variables, Actions, Variables.
3. Run the **Deploy to Cloud Run** workflow from the Actions tab. After that it runs automatically whenever the Docker Build passes on `main`, and prints the service URL.
4. Create a budget alert of $1 for the project (Billing, Budgets & alerts). A budget only notifies; it does not stop spending.

Environment variables and secrets set on the service (for example with `gcloud run services update loadly --region REGION --update-env-vars ...`) are kept across deploys; the workflow only replaces the image and the resource settings.

Limitations of this setup:

- The service is capped at one instance, because the chat rate limit and the daily LLM cap are kept in memory per process. A second instance would double both. The cap also bounds the bill.
- The container filesystem is in memory and discarded when the instance stops. The prediction ledger, the FAISS index and any data updates reset on every cold start and redeploy; the image serves the model artifacts and `data/daily_energy_met_MU.csv` as of the build. Do not enable `LOADLY_AUTO_UPDATE` here: CPU is only allocated while a request is being served, so the scheduler would not run reliably.
- Leave `LOADLY_ADMIN_KEY` unset on a public demo so the operator endpoints stay disabled.

Leave `LOADLY_TRUSTED_PROXY_HOPS` unset (0). Google does not document the `X-Forwarded-For` layout for requests to a `*.run.app` URL, so the app keys the chat limit on the TCP peer address, which on Cloud Run belongs to Google's serving infrastructure rather than the visitor. All visitors then share one chat rate limit (10 per minute, 100 per day by default), which is safe but strict. To check whether 1 would be correct:

1. `gcloud run services update loadly --region REGION --update-env-vars LOADLY_TRUSTED_PROXY_HOPS=1`
2. Send 11 chat requests with forged headers: `for i in $(seq 1 11); do curl -s -o /dev/null -w '%{http_code} ' -X POST -H "X-Forwarded-For: 203.0.113.$i" https://SERVICE_URL/api/assistant/chat; done`. The first 10 return 422 (empty body, still counted) and the 11th must return 429. If all 11 return 422, a forged or changing value is being used as the client.
3. Within the same minute, send one request from a different network (for example a phone on mobile data). It must not return 429.

Keep 1 only if steps 2 and 3 both pass; otherwise remove it with `--remove-env-vars LOADLY_TRUSTED_PROXY_HOPS`.

A Hugging Face Docker Space also runs the image, but Docker Spaces need a Hugging Face PRO account. The **Sync to Hugging Face Space** workflow (`.github/workflows/hf-space.yml`) deploys there once the `HF_SPACE_ID` variable and `HF_TOKEN` secret are set.

### Keeping data current

```bash
python -m utils.daily_update               # fetch up to yesterday (IST), 14-day catch-up
python -m utils.daily_update --dry-run     # report what is missing without writing
```

Missing dates are reported (not yet published, not listed, download failed), never filled in. The last 7 days of weather are treated as provisional and re-fetched until final. Logs go to `logs/daily_update.log`, status to `data/daily_update_status.json`.

The training table (`data/processed/feature_engineered_dataset.csv`) is not rebuilt by the daily job. To train on newer data, rebuild it with the notebooks, then run `python utils/train_pipeline.py` or `POST /api/mlops/retrain`. Both apply the backtest and promotion gate before anything is replaced. The deployed model was trained on data through 2026-08-29; newer demand and weather are used as forecast inputs.

---

## API

Interactive docs at `/docs`. 🔒 marks endpoints that require `X-Admin-Key`.

| Method | Route | Purpose |
| :-: | :--- | :--- |
| GET | `/api/health` | Model, vector store and API-key status |
| GET | `/api/config/states` | Supported states and UTs with coordinates and region |
| GET | `/api/model/metadata` | Error metrics, per-state and per-horizon RMSE, thresholds |
| POST | `/api/forecast` | 1 to 30-day forecast for a state or `All-India`, with intervals and weather |
| POST | `/api/analytics/weather-impact` | Demand vs temperature series and correlations |
| GET | `/api/analytics/feature-importance` | Feature importances grouped by driver |
| GET | `/api/analytics/seasonal-comparison` | Historical demand by season |
| POST | `/api/assistant/chat` | Assistant reply with source snippets (rate-limited per client IP; `llm_unavailable` is true when the daily LLM cap is spent) |
| GET | `/api/assistant/suggestions` | Suggested questions for a state |
| GET | `/api/ledger/records`, `/api/ledger/metrics` | Issued forecasts and their verified accuracy |
| POST | `/api/ledger/actuals` 🔒 | Submit actual demand for verification |
| POST | `/api/ingestion/run` 🔒 | Run the actuals ingestion worker |
| GET | `/api/data/update-status` | Last data update and newest available dates |
| POST | `/api/data/update` 🔒 | Start the data update in the background (202, or 409 if running) |
| GET | `/api/mlops/drift-status`, `/api/mlops/history` | Drift status and retraining history |
| POST | `/api/mlops/retrain` 🔒, `/api/mlops/rollback` 🔒 | Retrain through the promotion gate; restore the previous model |

```bash
curl -X POST http://localhost:8000/api/forecast \
  -H "Content-Type: application/json" \
  -d '{"state": "Kerala", "horizon_days": 7, "use_weather_api": true}'
```

The response contains a `summary` (average, peak and minimum demand, peak date, number of extreme-heat days), a daily `timeline` with point forecast, 90% bounds, temperature and CDD, and `warnings` when inputs were incomplete (for example, when recent demand data is missing and had to be bridged).

---

## Tests

```bash
pip install -r requirements-test.txt
pytest
```

About 390 tests cover:
- feature engineering and lag computation, including leakage checks between training and serving
- recursive forecasting and gap bridging
- the training pipeline and promotion gate
- retrainer safety (locking, atomic swap, rollback)
- drift detection and the prediction ledger
- PSP report parsing, the daily update job and its input hardening
- admin authentication, the API endpoints, and the RAG engine

CI runs them on Python 3.10–3.12. A separate workflow builds the Docker image and smoke-tests it, checking that the container starts, serves the dashboard and returns a real 7-day forecast.

---

## Repository layout

```text
api/            FastAPI routes, schemas, admin auth
artifacts/      deployed model, metadata, climatology, legacy XGBoost models
frontend/       React dashboard (Vite + Tailwind)
notebooks/      data preprocessing, EDA, feature engineering, original model experiments
prompts/        assistant system prompt
scripts/        provenance check and manual demo/analysis scripts
tests/          pytest suite
ui/, app.py     Streamlit workbench
utils/          data ingestion, daily update, training, backtest, retrainer, ledger, RAG
features.py     feature engineering and recursive prediction (shared by training and serving)
forecasting.py  forecast orchestration used by the API
models.py       model and metadata loading
weather.py      Open-Meteo client and climatology fallback
server.py       FastAPI app and static hosting of the built dashboard
```

---

## Limitations

- **Daily energy only.** Forecasts are daily energy (MU) per state. There is no peak demand (MW) forecast and no 15-minute block forecast, which is what day-ahead scheduling and power trading need.
- **Small states.** For small states and UTs the model is no better than persistence at 1 day (see Results).
- **Weather beyond 16 days is climatology,** so 17 to 30-day forecasts reflect normal conditions, not specific heatwaves.
- **Model age.** The model was trained on data through 2026-08-29. Newer data is used as input, but the coefficients are not refit until the training table is rebuilt and the promotion gate passes.
- **Legacy XGBoost models** in `artifacts/` (`xgb1`, `xgb2`) are kept for reference and are not served by default. They group Eastern Region states with the Northern Region. The API currently attaches that warning to every Eastern Region forecast, even though the deployed model is not affected.

## Roadmap

- Peak demand (MW) forecasts alongside energy (MU)
- 96-block (15-minute) day-ahead forecasts for scheduling
- Automated rebuild of the training table from the daily update, so retraining needs no notebook step
- Hosted demo

---

## License and data

Code is released under the [MIT License](LICENSE).

- Demand data: Grid Controller of India (Grid-India, formerly POSOCO), daily PSP reports, and a Zenodo-published compilation of the same.
- Weather: ECMWF ERA5 reanalysis (via Zenodo) and [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
