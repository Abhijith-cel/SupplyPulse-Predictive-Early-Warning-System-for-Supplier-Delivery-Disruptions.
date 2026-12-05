## Modules 12 and 14 - Risk scoring and early warnings

Install everything with one command (requirements.txt now includes requirements-ml.txt):

    python -m pip install -r requirements.txt

Run order (after preprocessing and model training):

    python -m scripts.run_preprocessing
    python -m scripts.train_delay_model
    python -m scripts.train_stockout_model
    python -m scripts.generate_alerts --dry-run     # preview
    python -m scripts.generate_alerts               # store alerts in supplypulse.db
    python -m streamlit run dashboard/Home.py

New pages: **5 Supply Chain Risk** (supplier / shipment / product rankings) and **6 Early Warnings**
(active alerts, recommendations, history, acknowledge / resolve).

Composite risk = Delay x 0.35 + Stockout x 0.45 + Anomaly x 0.20 (config/settings.yaml). Missing components are
left out and the remaining weights re-normalised; they are never counted as zero. The anomaly component is
provisional: it uses the IQR outlier flags from preprocessing until Module 11 exists.

Tests: `python -m pytest`  (database tests need SQLAlchemy installed, which requirements.txt provides).

Note: the dashboard talks to the database and the model files directly. FastAPI currently exposes only /health,
so the API does not need to be running for any page.

## Modules 13 and 15 - Explanations and executive dashboard

    python -m pip install -r requirements.txt     # now also installs reportlab (PDF export); shap is already listed

- **Delay Risk page -> "Why was it flagged?"**: pick an open order to see the SHAP explanation (plain-language reasons, waterfall chart) and the model's global drivers.
- **Executive Summary page** (first page in the sidebar): KPIs, risk overview, analytics, filters (date, supplier, product, warehouse, risk level) and downloads: CSV reports (KPI summary, supplier risk, shipment delay, stockout risk), a ZIP of all reports and a PDF management report.
- Always start Python from the project's virtual environment (`.\.venv\Scripts\Activate.ps1`, or call `.\.venv\Scripts\python.exe`).

## Modules 11 and 2 - Anomaly detection and data management

    python -m pip install -r requirements.txt     # now also installs python-multipart (CSV upload)
    python -m pytest -q
    python -m app.main                            # API; interactive docs at http://127.0.0.1:8000/docs
    python -m streamlit run dashboard/Home.py

Add to `app/main.py` once:

    from app.api.routes import api_router
    app.include_router(api_router)

- **Anomaly Monitoring page (7)**: unusual PO quantities, abnormal transit durations, unexpected inventory drops, stock integrity and unusual shipment profiles, each with score, severity and plain-language explanation. Settings: `anomaly_detection` in `config/settings.yaml`. These scores now feed the 20% anomaly weight of the composite risk score (Module 12); the IQR flags are only a fallback.
- **Data Management page (8)** and **REST API `/api/v1`**: list, create, replace, patch and delete suppliers, products, orders, shipments and inventory; bulk CSV upload (`POST /api/v1/uploads/{entity}?dry_run=true` to validate only; template at `GET /api/v1/uploads/{entity}/template`). Uploads never overwrite existing records, so re-uploading a file is rejected as duplicates.
- Database edits reach dashboards and models only after re-running preprocessing (and retraining). There is no authentication yet (Module 1).

## Module 1 - Sign-in, roles and access control

Everything now requires a login: the API (bearer token) and every Streamlit page.

**One-time setup**

    python -m pip install -r requirements.txt                       # installs bcrypt and PyJWT
    copy .env.example .env                                          # then put a secret in .env (never share or commit it)
    python -c "import secrets; print(secrets.token_urlsafe(48))"    # paste the output after SUPPLYPULSE_JWT_SECRET=
    python -m scripts.manage_users create-admin                     # first administrator (password asked, hidden)
    python -m scripts.add_auth_guard --dry-run                      # then without --dry-run: protects Home, EDA, Forecasting and any other page missing the guard

There is no default account or password. Without `SUPPLYPULSE_JWT_SECRET` the API answers 503 and the dashboard refuses sign-in.

**Roles**

| Role | Can do |
|---|---|
| Admin | everything, including User Management, Activity Log and deleting records |
| Manager | all analytics, read / create / update / bulk-upload data, generate alerts, acknowledge / resolve alerts |
| Viewer | read-only analytics, reports, alerts and (API) data |

**Using it**: sign in on any dashboard page; sign out and change password are in the sidebar. API: `POST /api/v1/auth/login` (form fields `username`, `password`), then send `Authorization: Bearer <token>`; in `/docs` use the Authorize button. Tokens expire after 60 minutes (`auth.token_minutes` in `config/settings.yaml`). Five wrong passwords lock an account for 15 minutes.

**Admin tools**: pages *User Management* (create, change role, reset password, deactivate / reactivate; accounts are never deleted) and *Activity Log* (sign-ins, user changes, alert status changes, data changes, refused actions). Offline: `python -m scripts.manage_users reset-password --username NAME`.

Existing data is untouched: three new tables (`user_security`, `activity_log`, `revoked_tokens`) are created automatically; the `users` table is not altered.
