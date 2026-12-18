---
title: Sponsor a Long-Stayer
emoji: 🐾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Sponsor a Long-Stayer

A risk-ranked sponsorship demo built for the Kaggle **PetFinder.my — AI Fur Good** hackathon.

Donors see a feed of real competition listings ordered by a modelled **long-stay risk score**, sponsor a pet
through a **simulated test-mode checkout**, and follow the pledge on a receipt. Rescuers get a triage queue:
posting an update releases the allocated pledges on that pet (a simulated payout). A platform admin sees the
ledger, automatic review flags, rate-limit activity and an audit log.

> **Local-first:** run the app locally with the steps under [Run locally](#run-locally); hosted deployment is optional
> and happens only after local verification passes.
>
> **Framing:** the model ranks listings by modelled risk of staying listed for a long time. It is a triage and
> ranking aid, **not a verdict on any pet** and not a prediction that a specific pet will or will not be adopted.
> _Ranking, not a verdict._

All money movement is simulated. No real payment keys, no real charges, and no real sponsor brands appear here.

---

## Demo accounts & test cards

The first boot seeds a SQLite database from `model_bundle/catalog.json`: 600 scored competition test listings
(355 dogs, 245 cats; 486 with a photo), 8 demo rescuer profiles and an admin account.

| Role | Email | Password | Notes |
|---|---|---|---|
| Rescuer (large) | `rescuer1@demo.local` | `demo-rescuer` | 21 listings |
| Rescuer (large) | `rescuer2@demo.local` | `demo-rescuer` | 25 listings |
| Rescuer (large) | `rescuer3@demo.local` | `demo-rescuer` | 26 listings |
| Rescuer (large) | `rescuer4@demo.local` | `demo-rescuer` | 26 listings |
| Rescuer (medium) | `rescuer5@demo.local` | `demo-rescuer` | 8 listings |
| Rescuer (medium) | `rescuer6@demo.local` | `demo-rescuer` | 8 listings |
| Rescuer (single) | `rescuer7@demo.local` | `demo-rescuer` | 1 listing |
| Rescuer (single) | `rescuer8@demo.local` | `demo-rescuer` | 1 listing |
| Platform admin | `admin@demo.local` | `demo-admin` | ledger, review flags, audit log |

The `/rescuer/login` page has quick-fill buttons for `rescuer1`, `rescuer5`, `rescuer7`, `rescuer8` and `admin`.

**Simulated gateway test cards** (any Luhn-valid number works):

| Card number | Result |
|---|---|
| `4242 4242 4242 4242` | Approved (also try any other Luhn-valid number) |
| `4000 0000 0000 0002` | Declined (`402 card_declined`) |
| `4000 0000 0000 9995` | Insufficient funds (`402 insufficient_funds`) |

Three declines from one network in 10 minutes pause checkout for that network (`429 declines_paused`) and open
a `decline_burst` review flag. No card data is ever stored — only the last four digits appear on receipts and
in the ledger.

---

## What you can do

- **Sponsor feed** (`/`) — 600 listings, highest modelled risk first. Filter by band, species, state and
  photo availability, or search; filters are URL-synced. Each card shows the band, risk percentage, the top
  two reasons behind the score, and how much of the pet's RM 500 monthly cap is still open.
- **Pet page** (`/pet/:id`) — full reason breakdown grouped by listing facts / rescuer load / description /
  photo, band context (out-of-fold long-stay rate for that band), rescuer info, similar listings, updates,
  and the sponsor call-to-action.
- **Checkout** (`/checkout/:id`) — amount tiers, one-time or monthly cadence, donor name/email/message,
  test-mode card fields, a simple math challenge and a honeypot. Validated inline and on submit; the server
  re-checks everything. Re-submitting with the same idempotency key replays the receipt instead of charging
  twice. Success returns a reference and a `201` with an allocated pledge.
- **Receipt** (`/receipt/:ref`) — status timeline (`Paid → Allocated → Released after update`), donor message,
  masked email, rescuer info and updates. Works for one-time (`PL-`), brand-match (`SM-`) and seeded example
  (`EX-`) references.
- **Rescuer queue** (`/rescuer`) — the rescuer's own listings ranked by risk, with per-pet allocated vs
  released totals, pledges waiting on an update, and two actions: post an update (releases every allocated
  pledge on that pet, simulated payout) or change availability (`available`, `reserved`, `medical_hold`;
  non-available pets are hidden from the feed and checkout is paused). Rescuers cannot touch another
  rescuer's listings.
- **Admin ledger** (`/admin`) — full pledge ledger with status/search filters, simulated refunds while a
  pledge is still `allocated` (released pledges cannot be refunded), review queue (`large_pledge` over
  RM 400 and `decline_burst` flags: approve / resolve / dismiss / refund), recent rate-limit events, audit log
  and mock sponsor matches.
- **Mock sponsors** (`/sponsors`) — three invented brands (Meowtain Supply Co., PawPrint Kopitiam, Rimba Pet
  Goods) with monthly matching pools. "Simulate a match" credits the highest-risk available pet that still has
  cap room; per-brand pools can be exhausted or exceeded.
- **Score a fresh listing** (`/score`) — rescuer-facing form (listing facts, optional photo upload up to
  8 MB JPEG/PNG/WebP, optional description, rescuer's listing count). Runs the real serving model on the input
  in the browser, returning risk, band, grouped reasons, notes about missing inputs and per-stage latency.
  Fresh listings are **never stored**.
- **How it works** (`/about`) — the model card, validation numbers, cost math, safeguards, limitations and
  submission links, written for non-technical readers too.

All routes work on mobile widths (390 px tested) and with keyboard/screen-reader navigation: skip link,
`aria-live` toasts, focus moved to headings on route change, visible labels and hints, error summaries.

---

## Architecture

```
Browser (vanilla ES-module SPA, no build step)
   │  fetch /api/*  (same-origin JSON / multipart)
   ▼
FastAPI app (single uvicorn process)  ── app/main.py
   ├── SQLite (stdlib sqlite3)         ── runtime/app.db, seeded on first boot
   ├── Auth                          ── PBKDF2-SHA256 passwords, HMAC-signed HttpOnly SameSite=Lax cookie
   ├── Rate limits / flags           ── SQLite rate_events + flags + audit_log
   ├── Simulated gateway             ── app/payments.py (Luhn, expiry, test cards, deterministic auth codes)
   └── Scoring                       ── app/model_service.py
                                         ├── XGBoost Booster (622 trees, 2.0 MB, JSON, 195 features)
                                         ├── preprocessors.joblib (TF-IDF+SVD, image PCA ×2, state/breed frequency tables)
                                         └── efficientnet_b0_embed.onnx (16 MB, onnxruntime CPU, 224×224 -> 1280-d)
```

Runtime dependencies are deliberately small: FastAPI, uvicorn, XGBoost, onnxruntime, scikit-learn, Pillow,
numpy and pandas. **PyTorch is not needed at serving time.** Everything runs in one container on CPU with no
external services.

### Repository layout

```
app/                 FastAPI backend + static SPA
  main.py            routes, middleware, security headers, SPA fallback
  config.py          env-driven settings (auto-loads local .env, real env wins)
  features.py        the exact 195-feature pipeline shared by bundle export, catalog scoring and serving
  model_service.py   bundle loader, scoring, bands, reasons metadata
  reasons.py         human-readable reason text from TreeSHAP / XGBoost contributions
  score_input.py     fresh-listing / photo validation
  payments.py        simulated payment gateway
  abuse.py           rate limits, decline pauses, review flags
  security.py        password hashing, signed sessions, challenge tokens, references
  db.py  seed.py  schemas.py  errors.py
  static/            index.html, styles.css, js/ (views + components), assets/pets/ (972 WebP photos)
model_bundle/        frozen artifacts used by the app (bundle long-stay-v1.1)
  long_stay_model.json  preprocessors.joblib  efficientnet_b0_embed.onnx
  bands.json  metrics.json  catalog.json  test_scores_all.csv  risk_bundle.json
  golden_inputs.json  golden_embeddings.npz  golden_scores.csv
scripts/             offline bundle export and catalog scoring
src/                 legacy notebook-aligned baseline ablation scripts (not the shipped pipeline)
tests/               40 automated tests (34 API + 6 golden model tests)
Dockerfile  requirements.txt  requirements-dev.txt  .env.example
```

---

## The model

- **Task:** `long_stay = (AdoptionSpeed == 4)` — the listing stayed listed for the longest documented wait.
  Base rate **28.0%** (4,197 of 14,993 training listings).
- **Validation:** 5-fold cross-validation **grouped by `RescuerID`** (a rescuer's listings never span train
  and validation folds), repeated with seeds 42/43/44 and reported as mean ± sd. Grouping matters: with
  random folds the baseline scores 0.8172, which is inflated by rescuer leakage.
- **Features (195):**
  - 22 listing + rescuer-load features
  - 12 description sentiment features from the competition NLP JSONs
  - 22 first-photo Vision JSON features
  - 20 TF-IDF→SVD text components
  - 32 PCA components of a 1280-d EfficientNet-B0 first-photo embedding
  - 18 label-free rescuer snapshot profile features (count, averages and listing-vs-rescuer gaps)
  - 37 engineered listing/description features (ratios, care flags, frequency encodings, keyword flags)
  - 32 PCA components of the mean EfficientNet-B0 embedding of up to 4 photos per listing

  Sentiment and Vision JSONs exist only for the training split, so inference uses them as missing where
  absent (`sent_has_sentiment=0`) — the same handling as training rows without JSON files.
- **Model:** XGBoost (`hist`, depth 5, native categorical `state`), 622 trees, exported as a 2.0 MB JSON
  booster. The local 3-repeat grouped-OOF recompute reproduces **0.8017 ± 0.0020** (matching the exported
  booster); the Kaggle notebook reported 0.8024 ± 0.0010 (~658 trees). Scores are mapped to four bands using
  training out-of-fold quantiles: `Critical` ≥ 0.6026 (71.1% OOF long-stay), `High` 0.4576–0.6026 (55.4%),
  `Watch` 0.1985–0.4576 (34.5%), `Lower` < 0.1985 (10.0%). Cutoffs and rates ship in `bands.json`.

| Model (5-fold × 3 seeds, rescuer-grouped) | AUC (mean ± sd) | Gain vs baseline |
|---|---|---|
| Listing + rescuer-load baseline | 0.7622 ± 0.0033 | — |
| + description sentiment | 0.7621 ± 0.0019 | −0.0001 (noise) |
| + first-photo Vision labels/colours | 0.7718 ± 0.0009 | +0.0097 |
| + description TF-IDF → SVD-20 | 0.7676 ± 0.0050 | −0.0042 (noise) |
| + EfficientNet-B0 first-photo PCA-32 | 0.7836 ± 0.0020 | +0.0160 |
| **+ rescuer profile, engineered features, mean4 photos, XGBoost (shipped)** | **0.8017 ± 0.0020** | **+0.0181** |
| Image features only (logistic on 32 PCs) | 0.6682 ± 0.0004 | — |

`metrics.json` (also summarised on `/about`) carries these numbers, calibration deciles, slice metrics,
Pawpularity checks and known limitations. Golden tests pin real rows to the exported booster's scores within
1e-6, and check feature order, booster tree count and SHAP additivity.

**What it is not:** a causal claim that sponsorship or a better photo changes adoption, or a judgement about
any individual pet. `AdoptionSpeed` is a coarse label, the data is Malaysia-specific and historical, and
features like `rescuer_listings` can encode shelter workload rather than pet quality. See `/about` →
Limitations.

**Serving footprint:** 17.6 ms per 1,000 listings without photos on CPU; about 0.4 CPU-seconds per month for
1,000 active users each scoring 20 fresh listings. Hosting is estimated at **$7–12/month** (managed container),
so inference adds **$0.00** and total hosting is about **$0.01 per 1,000 active users per month**. In a simple
fundraising illustration (1,000 active users, 5% monthly conversion, RM 25 average pledge) gross pledges are
RM 1,250/month; after RM 88 estimated processing fees and RM 50 hosting, about RM 1,110/month reaches rescuers.
Those are planning assumptions, not measured revenue.

---

## Payments, sponsorship hooks and safeguards (all simulated)

- **Status model:** `paid → allocated → released` (released when the rescuer posts an update), or
  `refunded` while still allocated. Pledges are allocated to the pet's rescuer immediately after the simulated
  charge.
- **Per-pet cap:** RM 500 per calendar month (RM 10–RM 500 per pledge); the cap counts `paid + allocated +
  released` this month and frees up on a simulated refund.
- **Review flags:** any pledge over RM 400 opens a `large_pledge` flag; three declines from one network in
  10 minutes pauses checkout (`429 declines_paused`) and opens a `decline_burst` flag. Admins can approve,
  resolve, dismiss or refund a flag.
- **Sponsor hooks:** `/sponsors` exposes three mock brands with monthly pool caps (RM 300 / RM 200 / RM 400)
  via `GET /api/sponsors`; `POST /api/sponsors/{brand_id}/match` simulates a 1:1 match credited to the
  highest-risk available pet with enough cap room. Matches appear as `SM-` pledges, count toward the pet cap
  and appear in the ledger, receipt and rescuer queue.
- **Rate limits (per IP, `X-Forwarded-For` aware when `TRUST_PROXY=1`):** checkout 10/hour and 30/day, email
  5/hour, score 20 per 10 minutes, sponsor match 10/hour, login 20 per 10 minutes. Every response carries
  `Retry-After` when limited.
- **Safety:** CSP (`default-src 'self'`, no inline scripts or style attributes), `X-Content-Type-Options:
  nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, same-origin check on state-changing API
  calls, parameterised SQL only, PBKDF2 password hashes, signed `HttpOnly` session cookies, no card data
  stored, emails masked in admin views, HTML built via DOM APIs (no `innerHTML` with user data).
- **Production-only notes** (listed on `/about`): real payment-provider fraud tooling / 3-D Secure, email
  verification, CAPTCHA, verified bank payouts and KYC for large rescues, a formal refund policy and a
  data-retention policy.

---

## Run locally

Requires Python 3.11 (3.12 should also work).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

# optional: copy settings template (the app auto-loads .env; real env vars win)
cp .env.example .env

python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860>. On first boot the app creates `runtime/app.db` from `model_bundle/` and seeds
it (takes ~2 s; watch for `startup model_sha256=… model_loaded=True seeded=True` in the log). Delete the
`runtime/` directory to reset to a clean demo. Health check: `GET /api/health`.

No `.env` is required. Useful variables are documented in `.env.example`:

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `7860` | Port used by container launchers |
| `TRUST_PROXY` | `0` | `1` behind a reverse proxy / HF Spaces so limits use `X-Forwarded-For` |
| `DATA_DIR` | `./runtime` | Where `app.db` lives |
| `SECRET_KEY`, `RATE_SALT` | random per boot | Set for stable sessions / stable IP hashing across restarts |
| `NOTEBOOK_URL`, `REPO_URL`, `VIDEO_URL` | empty | Submission links rendered on `/about` |
| `DEMO_RESCUER_PASSWORD`, `DEMO_ADMIN_PASSWORD` | demo defaults | Seeded demo account passwords |
| `SCORE_LIMIT`, `CHECKOUT_HOURLY`, … | see `config.py` | Rate-limit overrides |

## Tests

```bash
python -m pytest tests -q
```

- `tests/test_model_golden.py` (6 tests) — the serving pipeline must reproduce the exported XGBoost scores
  on golden rows, with and without photos, plus feature-order, SHAP-additivity and no-photo checks.
- `tests/test_api.py` (34 tests) — drives the real app through Starlette's TestClient on a throwaway
  `DATA_DIR`: feed filters/pagination, checkout approve/decline/insufficient/idempotency/cap/challenge/
  honeypot, all rate limits and the decline-burst pause, auth roles and ownership, rescuer update releases,
  status pausing, admin refunds and flag actions, mock sponsor matches and pool exhaustion, `/api/score`
  (JSON, multipart photo, base64 photo, invalid inputs, rate limit, not stored), cross-origin blocking,
  security headers, static MIME types and SPA/API fallbacks.

Expected: **40 passed** in roughly 10 seconds. No network access is needed.

## Docker

```bash
docker build -t long-stayer .
docker run --rm -p 7860:7860 --env-file .env long-stayer
# or: docker run --rm -p 7860:7860 -e SECRET_KEY=… -e RATE_SALT=… long-stayer
```

The image is `python:3.11-slim` + `libgomp1` (OpenMP runtime for XGBoost), runs as an unprivileged user,
exposes `/api/health` through a `HEALTHCHECK`, listens on `$PORT` (default 7860) and seeds
`/app/runtime/app.db` on first boot. Local Docker is the primary packaging check; hosted deployment is
optional and should wait until the local run, tests and fresh-DB smoke are green.

## Optional hosted deployment: Hugging Face Spaces (Docker)

1. Create a Docker Space (port 7860) and push this repository to it. The YAML front-matter at the top of
   this README is the Space configuration (`sdk: docker`, `app_port: 7860`).
2. Optional but recommended: add Space secrets `SECRET_KEY`, `RATE_SALT` (any long random strings) and the
   submission links (`NOTEBOOK_URL`, `REPO_URL`, `VIDEO_URL`). `TRUST_PROXY=1` and `DATA_DIR=/app/runtime`
   are set in the Dockerfile.
3. Run a single uvicorn worker. SQLite plus an in-process ONNX session is intentional for a demo at this
   scale; free Docker Spaces have ephemeral disk, so `app.db` resets to the seeded state whenever the Space
   restarts. The catalog, model bundle and static assets are baked into the image.
4. Configure secrets/variables, then check `https://<owner>-<space>.hf.space/api/health` returns
   `{"status":"ok","model_loaded":true,...}`.

Fly.io and Render can run the same Dockerfile (set `TRUST_PROXY=1` and a persistent volume at `/app/runtime`
if you want state to survive restarts).

---

## Data and reproducibility

- Only competition-provided files were used: the PetFinder.my Adoption Prediction and Pawpularity tabular
  CSVs plus the competition JSON metadata and photos. **No live PetFinder.my pages or APIs were scraped or
  queried.** Raw data lives in `data/` and is gitignored (multi-GB); the deployed app never needs it.
- The training notebook (`petfinder-long-stay-model.ipynb` on Kaggle, Tesla T4) produced the early LightGBM
  baseline artifacts (`long_stay_model_result.txt`, `risk_bundle_result.json`), kept for reference. The shipped
  bundle (`long-stay-v1.1`) is rebuilt locally by `scripts/build_serving_bundle.py` from cached features using
  the notebook Section 10.10 configuration (XGBoost, 195 features, 622 trees); `scripts/score_catalog.py`
  scores the 3,972 test listings with the ONNX encoder and builds the 600-pet catalog plus WebP assets.
- `model_bundle/` is committed so the app runs without re-training or downloading anything.

## Mock assets and disclaimer

- The three sponsor brands, their pools and the "match" action are simulated and use invented names, text and
  monograms — no real logos or brands.
- Payments use a local simulated gateway; no Stripe account, API key or real card network is involved. Test
  card numbers are the standard public test values.
- Listing photos are competition photos shown only inside this hackathon demo.
- The risk score is a ranking/triage signal. It is not an adoption guarantee, a diagnosis or a verdict on any
  pet or rescuer. _Ranking, not a verdict._
