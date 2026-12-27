# HISAB SE — Report Facts (`REPORT_FACTS.md`)

- **Generated:** `2026-12-26T23:51:06.515990+00:00`
- **Mode:** **FINAL + DEVELOPMENT** (Freeze commit: `df547f3ec5d114ce236493233b33f6b1276fdb56`)
- **Rule notice:** Development metrics and final test metrics are strictly separated below. No modelling code, planner code, splits, `planner_params.json`, or trained bundles were changed after freeze.

## 1. Data Sources, Terms, Sizes, Splits & Gaps

- **Source:** Official YouTube Data API v3 (`search.list`, `channels.list`, `playlistItems.list`, `videos.list`), `regionCode=IN`, 44 English/Hindi/Hinglish gaming & tech-review queries. No HTML scraping.
- **Terms:** YouTube API Services Terms of Service & Google Developer Policies (public metadata only; API keys never logged or committed).
- **Collection timestamp (`collected_at`):** `2026-12-25T23:53:33.184748+00:00`
- **Qualifying panel:** `307` channels, `32,542` long-form videos (`duration_seconds > 180`, Shorts excluded)
- **Date range (`published_at`):** `2014-07-06T13:44:00+00:00` to `2026-12-25T18:40:46+00:00` (`4555` days)
- **Follower bands:** `{"nano": 80, "micro": 32, "mid": 51, "macro": 48, "mega": 96}`
- **Missing values preserved as NULL:** likes `1000`, comments `266`
- **Channel drops:** `{"total_api_videos_under_45": 907, "fewer_than_45_qualifying_videos": 293, "span_under_365_days": 237}`
- **Video drops:** `{"video_short_le_3min": 48109, "video_zero_or_live_duration": 218}`

### Locked Splits (`seed = 2027`, `31` unseen creators = 10% excluded from train & tuning)
- **Train (`seen`):** `< 2026-08-05T23:53:33.184748+00:00` (`21,943` scored rows with >=10 allowed earlier posts)
- **Tuning (`seen`):** `2026-08-05T23:53:33.184748+00:00` to `< 2026-09-30T23:53:33.184748+00:00` (`1,419` scored rows; read-only unseen diagnostic `139` rows)
- **Final test:** `2026-09-30T23:53:33.184748+00:00` to `<= 2026-11-25T23:53:33.184748+00:00` (`1,751` scored rows: `1,583` seen across `181` creators + `168` unseen across `17` creators)
- **Maturity cutoff:** `collected_at - 30 days` (`1,017` newer immature videos excluded from evaluation splits)

## 2. Models, Libraries & AI Tools Declared

Full table maintained in [`DECLARATIONS.md`](../../DECLARATIONS.md):
- **Influencer Intel (`POST` & `PLAN`):** LightGBM Quantile Regression (`alpha` in `{0.10, 0.50, 0.90}`, >3-year exponential age decay) + 5-fold creator-grouped CQR.
- **Trend Scout:** `Ridge(alpha=10.0)` over lagged weekly counts/growth/momentum & seasonal sin/cos on 80 frozen pre-test seen-only topics (`backend/data/topics.json`); compared against Holt-Winters ETS, LightGBM, random choice, and last-month's-fastest-growers baseline.
- **Campaign Auditor:** `HistGradientBoostingClassifier` (dev seeds `1–200`, `gb_weight=1.0`) + `IsolationForest` diagnostic score (`iso_anomaly_norm`); deterministic TF-IDF brief-fit rule with avoid-list blocker.
- **Budget Planner:** Google OR-Tools CP-SAT integer optimizer with frozen dev-selected params `{"risk_lambda": 0.25, "trend_beta": 0.3, "trust_threshold": 0.2}`.
- **LLM Layer:** Gemini Interactions API (`gemini-3.8-flash`, `thinking_level="low"`, `LLM_TIMEOUT_SECONDS=12`, `LLM_MAX_RETRIES=1`, immediate deterministic fallback on timeout/`5xx`, strict number-grounding checker on `/chat`).
- **Core Libraries:** Python `3.12`, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy, Alembic, `psycopg`, Pandas, NumPy, SciPy, Scikit-learn, LightGBM, Statsmodels, OR-Tools, Joblib, `httpx`, Pytest (plus `matplotlib` dev-only for PNG charts).
- **AI Coding Tools:** ChatGPT (OpenAI), Claude (Anthropic), Google Antigravity / Gemini (Google DeepMind).

## 3. Development Metrics (Train & Tuning ONLY — Historical Pre-Freeze)

### 3.1 Influencer Intel (`tuning_seen` OOF-CQR, `182` creators, `1,419` rows)
| Mode | Model MAE | Baseline MAE | Improvement (95% CI) | Coverage (80% target) | Mean Width | Base Width |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `POST` | `0.72778` | `0.77296` | `+0.04518 (95% CI [+0.02270, +0.06849])` | `80.06%` | `2.2938` | `2.7944` |
| `PLAN` | `0.74584` | `0.77296` | `+0.02712 (95% CI [+0.00843, +0.04828])` | `80.06%` | `2.3415` | `2.7944` |

### 3.2 Trend Scout (`tuning`, first 5 weeks, seen creators only, `80` topics)
| Method | Avg Hits@10 | Weekly Hits |
| --- | ---: | --- |
| `holt_winters_ets` | `4.0` | `[1, 5, 6, 3, 5]` |
| `ridge` | `6.8` | `[5, 8, 9, 6, 6]` |
| `lightgbm` | `5.4` | `[4, 6, 6, 4, 7]` |
| `baseline_last_month_fastest` | `0.0` | `[0, 0, 0, 0, 0]` |
| `random_choice_simulated` | `2.052` | `[]` |

### 3.3 Spending Plan — Development (`8` scenarios: 4 tuning weeks × 2 briefs)
- **Selection rule:** Among all grid points with dev_total_views >= 0.98 * max_dev_views, pick highest risk_lambda, then highest trend_beta, then lowest trust_threshold.
- **Chosen params:** `{"risk_lambda": 0.25, "trend_beta": 0.3, "trust_threshold": 0.2}` (max dev views `60,246,129`, 2% cutoff `59,041,206`)
| Method | Total Views | Cost (INR) | Views / ₹1,000 | Posts Pub/Bought |
| --- | ---: | ---: | ---: | ---: |
| `full` | `60,003,122` | `₹7,976,000` | `7,522.96` | `56/68` |
| `baseline_most_followed` | `48,730,732` | `₹8,000,000` | `6,091.34` | `47/48` |
| `baseline_usual` | `59,146,187` | `₹7,980,000` | `7,411.80` | `62/78` |
| `no_trend_scout` | `59,534,640` | `₹7,980,000` | `7,460.48` | `58/74` |
| `no_influencer_intel` | `59,829,361` | `₹7,976,000` | `7,501.17` | `56/70` |
| `no_auditor` | `59,681,563` | `₹7,980,000` | `7,478.89` | `58/74` |

## 4. Final Test Metrics (One-Time Run After Freeze)

### 4.1 Final Influencer Intel (`final_influencer_intel_20261226T233200Z.json`)
| Mode | Cohort | N Rows (Creators) | Model MAE | Base MAE | Improvement (95% CI) | Verdict | Coverage (75–85%?) | Mean Width (vs 2.7944) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `POST` | `test_seen_scored` | `1583` (`181`) | `0.70867` | `0.73088` | `+0.02221 (95% CI [-0.00491, +0.04524])` | Inconclusive (CI crosses 0) | `78.52%` (Yes) | `2.2374` |
| `POST` | `test_unseen_all_posts_scored` | `168` (`17`) | `0.54210` | `0.61372` | `+0.07161 (95% CI [+0.03837, +0.11367])` | Clear win (CI > 0) | `83.93%` (Yes) | `1.9464` |
| `POST` | `test_unseen_latest_3_reported_only` | `168` (`17`) | `0.58964` | `0.61372` | `+0.02407 (95% CI [+0.00104, +0.04027])` | Clear win (CI > 0) | `73.21%` (No) | `1.7091` |
| `PLAN` | `test_seen_scored` | `1583` (`181`) | `0.70966` | `0.73088` | `+0.02123 (95% CI [+0.00074, +0.03957])` | Clear win (CI > 0) | `78.27%` (Yes) | `2.2323` |
| `PLAN` | `test_unseen_all_posts_scored` | `168` (`17`) | `0.54274` | `0.61372` | `+0.07097 (95% CI [+0.04149, +0.11614])` | Clear win (CI > 0) | `82.74%` (Yes) | `1.9286` |
| `PLAN` | `test_unseen_latest_3_reported_only` | `168` (`17`) | `0.58540` | `0.61372` | `+0.02832 (95% CI [+0.01086, +0.04393])` | Clear win (CI > 0) | `71.43%` (No) | `1.7223` |

### 4.2 Final Trend Scout (`final_trend_scout_20261226T233244Z.json`)
| Method | Avg Hits@10 | Weekly Hits |
| --- | ---: | --- |
| `holt_winters_ets` | `3.6` | `[3, 4, 3, 5, 3]` |
| `ridge` | `4.0` | `[3, 4, 5, 5, 3]` |
| `lightgbm` | `3.0` | `[1, 3, 2, 4, 5]` |
| `baseline_last_month_fastest` | `0.8` | `[1, 1, 1, 1, 0]` |
| `random_choice_simulated` | `2.021` | `[]` |
- Selected on tuning: **`ridge`** (`4.0/10` on final vs `2.021` random, `0.8` last-month-fastest, `3.6` ETS, `3.0` LightGBM).

### 4.3 Campaign Auditor — Held-Out Seeds `9001–9020`, Full Pool `307` Creators (`final_campaign_auditor_20261226T233244Z.json`)
| Method | Avg Total (of 10) | Sudden Spike (of 3) | Missing History (of 3) | Content Drift (of 4) | Meets `>=6/10`? |
| --- | ---: | ---: | ---: | ---: | :---: |
| `Campaign Auditor (HGB+ISO)` | `8.450` | `1.550` | `2.900` | `4.000` | Yes |
| `baseline_largest_jump` | `2.700` | `0.650` | `0.400` | `1.650` | No |
- Frozen `backend/trained_models/campaign_auditor/auditor_bundle.joblib` was **not** overwritten (verification ran to `/tmp/auditor_verify.joblib`).

### 4.4 Final Spending Plan (`final_spending_plan_20261226T234411Z.json`, `10` scenarios: 5 final weeks × 2 briefs)
| Method | Total Views | Cost (INR) | Views / ₹1,000 | Posts Pub/Bought | Publish Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | `52,182,453` | `₹9,942,000` | `5,248.69` | `93/111` | `83.8%` |
| `baseline_most_followed` | `37,791,674` | `₹9,996,000` | `3,780.68` | `57/62` | `91.9%` |
| `baseline_usual` | `51,304,550` | `₹9,983,000` | `5,139.19` | `108/133` | `81.2%` |
| `no_trend_scout` | `52,182,453` | `₹9,942,000` | `5,248.69` | `93/111` | `83.8%` |
| `no_influencer_intel` | `50,010,334` | `₹9,985,000` | `5,008.55` | `91/107` | `85.0%` |
| `no_auditor` | `52,525,760` | `₹9,974,000` | `5,266.27` | `98/114` | `86.0%` |

Bootstrap 95% CIs (`full - comparator`, 1,000 creator resamples):
- `vs_most_followed`: `+14,390,779 (95% CI [-7,282,359, +39,224,263])` — **Inconclusive (CI crosses 0)**
- `vs_baseline_usual`: `+877,903 (95% CI [-10,738,741, +10,916,822])` — **Inconclusive (CI crosses 0)**
- `vs_no_trend_scout`: `+0 (95% CI [+0, +0])` — **Inconclusive (CI crosses 0)**
- `vs_no_influencer_intel`: `+2,172,119 (95% CI [-1,079,178, +7,560,799])` — **Inconclusive (CI crosses 0)**
- `vs_no_auditor`: `-343,307 (95% CI [-6,816,767, +7,337,565])` — **Inconclusive (CI crosses 0)**

Auditor 20%-tampered stress test (final, 10 scenarios):
- `full`: `47,696,372` views, wasted `₹507,000`
- `no_auditor`: `47,636,905` views, wasted `₹868,000`
- Saved by Auditor: **`+59,467` views**, avoided **`₹361,000`** wasted spend (`-41.6%` waste).

### 4.5 Zero-Shot LLM Baseline (200 Final-Test Posts, `gemini-3.5-flash-lite` Default Thinking)
- **Model selection:** All 3 post-freeze test probes to `gemini-3.8-flash` returned HTTP `429` (`0.28s`, `0.26s`, `0.07s`; Free Tier `20` requests/day limit hit, shared with alias `gemini-3.7-flash`). From 75 models returned by `v1beta/models`, 3 flash-class models returned HTTP `200` on `POST /v1/interactions`: `gemini-3.1-flash-lite` (`0.73s`), `gemini-3.5-flash-lite` (`1.13s`), and `gemini-3.5-flash` (`20.00s`). Executed `python -m eval.llm_baseline --max-workers 4` resuming from disk cache with **`GEMINI_MODEL=gemini-3.5-flash-lite`** via environment only (zero code changes).
- **Run summary (`llm_baseline_20261227T000901Z.json`):** `200/200` completed and parsed validly (`0` invalid JSON, `0` inverted bounds; `190` cache hits on resume + `10` newly fetched). Thinking level: `default (model native; medium on gemini-3.5-flash-lite)`. Prompt template & all 200 raw answers recorded in the JSON.
- **Usage:** `68,391` input tokens, `8,223` raw output tokens, `0` thought tokens (`8,223` billed output). *(Hardcoded script price table uses `gemini-3.8-flash` rates: `$0.082129` at `$0.75/$3.75`, `$0.164259` at `$1.50/$7.50`; actual model executed was `gemini-3.5-flash-lite`, so raw token counts are authoritative.)*
- **Comparison (`llm_baseline_comparison.json`, 1,000-resample sorted creator bootstrap, positive gain = lower MAE than comparator):** `POST` predictions on these exact 200 posts come directly from `saved_predictions/influencer_intel_post_final.csv` (exact vectorized eval pipeline matching `final_influencer_intel_20261226T233200Z.json` to `0.00000`, `max |y_true diff| < 1e-5`). *(Correction: supersedes earlier read-only `predictor.predict()` call that omitted `duration_seconds`, passing `NaN` and inflating `POST` MAE.)*

| Cohort (N, Cr.) | `POST` MAE | Usual (`0`) MAE | LLM MAE | `POST` Gain vs LLM (95% CI) | `POST` Gain vs Usual (95% CI) | LLM Gain vs Usual (95% CI) | 80% Cov (`POST` / LLM / Base) | Mean Width (`POST` / LLM / Base) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `all` (`200`, `85`) | `0.59948` | `0.62657` | `0.67703` | `+0.07755 (95% CI [+0.01577, +0.13181])` | `+0.02708 (95% CI [-0.02111, +0.06603])` | `-0.05047 (95% CI [-0.08573, -0.02055])` | `81.50%` / `53.50%` / `88.50%` | `2.06749` / `1.31778` / `2.79436` |
| `seen` (`100`, `70`) | `0.66088` | `0.62738` | `0.70500` | `+0.04412 (95% CI [-0.03668, +0.12550])` | `-0.03350 (95% CI [-0.08890, +0.02263])` | `-0.07761 (95% CI [-0.13550, -0.02535])` | `79.00%` / `53.00%` / `89.00%` | `2.18495` / `1.42046` / `2.79436` |
| `unseen` (`100`, `15`) | `0.53808` | `0.62575` | `0.64907` | `+0.11099 (95% CI [+0.04721, +0.19189])` | `+0.08767 (95% CI [+0.04234, +0.14310])` | `-0.02332 (95% CI [-0.05394, +0.00231])` | `84.00%` / `54.00%` / `88.00%` | `1.95004` / `1.21510` / `2.79436` |

## 5. Error Analysis & Range Calibration by Follower Band (`FINAL test_seen_scored`, `n=1,583`)

| Band | Mode | N Rows | N Creators | MAE | Baseline MAE | 80% Coverage | In 75–85%? | Mean Width |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `nano` | `POST` | `261` | `30` | `0.99793` | `1.02600` | `77.78%` | Yes | `3.0661` |
| `nano` | `PLAN` | `261` | `30` | `0.99664` | `1.02600` | `80.46%` | Yes | `3.1633` |
| `micro` | `POST` | `87` | `14` | `1.00366` | `1.08434` | `82.76%` | Yes | `3.1918` |
| `micro` | `PLAN` | `87` | `14` | `1.01934` | `1.08434` | `81.61%` | Yes | `3.2347` |
| `mid` | `POST` | `155` | `24` | `0.64406` | `0.64795` | `86.45%` | No | `2.4125` |
| `mid` | `PLAN` | `155` | `24` | `0.63421` | `0.64795` | `85.16%` | No | `2.4136` |
| `macro` | `POST` | `272` | `34` | `0.63890` | `0.65081` | `81.25%` | Yes | `2.0953` |
| `macro` | `PLAN` | `272` | `34` | `0.65934` | `0.65081` | `80.88%` | Yes | `2.0497` |
| `mega` | `POST` | `808` | `79` | `0.61936` | `0.64036` | `75.87%` | Yes | `1.8811` |
| `mega` | `PLAN` | `808` | `79` | `0.61502` | `0.64036` | `75.00%` | Yes | `1.8504` |

### 20 Worst Posts (`POST` model, `FINAL test_seen_scored`)

| # | Video ID | Band | Published | Usual Views | Actual Views | Pred Mid | `y_true` | `y_pred` | `|err|` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `DGy_l6SX5OY` | `nano` | `2026-10-07` | `15,722` | `172` | `12,110.3` | `-4.510` | `-0.261` | `4.249` |
| 2 | `OgUJQ8_8bHQ` | `nano` | `2026-10-22` | `1,645` | `38` | `1,929.7` | `-3.743` | `+0.160` | `3.902` |
| 3 | `eCaf9rZVwcY` | `micro` | `2026-11-23` | `562` | `19,901` | `534.7` | `+3.565` | `-0.050` | `3.615` |
| 4 | `X1Z67Kh9Z0w` | `nano` | `2026-11-08` | `1,274` | `30` | `1,000.2` | `-3.716` | `-0.241` | `3.475` |
| 5 | `brrtuTdN1Pk` | `macro` | `2026-11-07` | `31,485` | `1,075` | `33,345.4` | `-3.376` | `+0.057` | `3.434` |
| 6 | `2RRQkpwQ0mA` | `micro` | `2026-11-13` | `562` | `16,460` | `576.3` | `+3.376` | `+0.025` | `3.350` |
| 7 | `j3LsnE155C4` | `macro` | `2026-11-09` | `38,004` | `675,513` | `25,386.5` | `+2.878` | `-0.404` | `3.281` |
| 8 | `Rv6OMGOf9_k` | `nano` | `2026-10-16` | `62` | `3` | `96.6` | `-2.765` | `+0.430` | `3.194` |
| 9 | `sb4DjIkmeqw` | `nano` | `2026-10-02` | `430` | `18` | `433.7` | `-3.123` | `+0.007` | `3.130` |
| 10 | `q5H-tNZNW3Y` | `mid` | `2026-11-12` | `1,483` | `31,581` | `1,439.5` | `+3.058` | `-0.030` | `3.088` |
| 11 | `q7AxYSFTy4Y` | `nano` | `2026-10-01` | `30` | `729` | `32.7` | `+3.143` | `+0.067` | `3.076` |
| 12 | `tmfgIgjRpV8` | `nano` | `2026-10-11` | `64` | `2,075` | `96.1` | `+3.456` | `+0.394` | `3.063` |
| 13 | `DHT88e8owRo` | `nano` | `2026-10-25` | `30` | `814` | `37.3` | `+3.285` | `+0.229` | `3.057` |
| 14 | `FHJkQF_IKKY` | `mega` | `2026-10-14` | `57,142` | `1,340,457` | `63,286.0` | `+3.155` | `+0.102` | `3.053` |
| 15 | `-S4rPhVjtCo` | `mid` | `2026-11-25` | `2,508` | `63,573` | `3,167.8` | `+3.232` | `+0.233` | `2.999` |
| 16 | `XkNh0rqsI38` | `mega` | `2026-11-25` | `251,377` | `11,007` | `220,634.7` | `-3.128` | `-0.130` | `2.998` |
| 17 | `I-xkp0wP7w4` | `macro` | `2026-10-27` | `116,937` | `2,176,333` | `108,884.3` | `+2.924` | `-0.071` | `2.995` |
| 18 | `d44UO_kb6Mk` | `nano` | `2026-11-05` | `1,031` | `53` | `1,057.4` | `-2.950` | `+0.025` | `2.976` |
| 19 | `zxVHeK3YFeI` | `nano` | `2026-10-26` | `30` | `663` | `33.7` | `+3.081` | `+0.128` | `2.953` |
| 20 | `m2A4IrD5Zb0` | `nano` | `2026-10-01` | `124` | `2,302` | `119.8` | `+2.910` | `-0.038` | `2.948` |

## 6. Planner Per-Date Table (`FINAL`, Tech + Gaming Combined — Sums Match JSON Exactly)

| Plan Date | Full | Usual Planner | Most-Followed | No Trend Scout | No Inf. Intel | No Auditor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2026-09-30` | `5,546,840` | `5,909,657` | `4,226,227` | `5,546,840` | `5,482,962` | `6,133,260` |
| `2026-10-07` | `4,260,848` | `3,966,004` | `3,380,317` | `4,260,848` | `4,330,236` | `3,963,909` |
| `2026-10-14` | `19,934,370` | `19,562,948` | `14,834,804` | `19,934,370` | `19,952,833` | `19,540,855` |
| `2026-10-21` | `8,429,804` | `7,855,350` | `4,508,802` | `8,429,804` | `6,233,712` | `8,877,145` |
| `2026-10-28` | `14,010,591` | `14,010,591` | `10,841,524` | `14,010,591` | `14,010,591` | `14,010,591` |

## 7. Latency & LLM Cost per Plan (Both Price Tiers)

- **Official `gemini-3.8-flash` pricing (verified 2026-12-26; reasoning/thought tokens billed as output):**
  - Intro tier (through `2026-12-31`): `$0.75` / 1M input tokens, `$3.75` / 1M output tokens.
  - Standard tier (from `2027-01-01`): `$1.50` / 1M input tokens, `$7.50` / 1M output tokens.
- **Measured interactive live flow (`gaming_headset_*`, fallback active due to upstream HTTP `503`):**

| Example Plan | Total (ms) | LLM (ms) | Opt (ms) | `llm_used` | Tokens (in/out) | Cost Intro (≤2026-12-31) | Cost Std (≥2027-01-01) | Constraints OK |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `gaming_headset_final_approved` | `3821` | `0` | `1` | `False` | `0/0` | `$0.000000` | `$0.000000` | `True` |
| `gaming_headset_plan_v1` | `28387` | `0` | `4` | `False` | `0/0` | `$0.000000` | `$0.000000` | `True` |

- **Reference non-zero per-call Gemini cost** (measured earlier when HTTP `200` succeeded prior to freeze): `parse_brief` (`89` in / `78` out / `0` thought) = `$0.000359` intro / `$0.000718` std2027; `classify_chat` (`158` in / `32` out / `0` thought) = `$0.000238` intro / `$0.000477` std2027.
- **Live Gemini retry check (Phase 2):** Attempts 1 (`23:27Z`) and 2 (`23:30Z`) returned HTTP `503`; attempt 3 (`23:36Z`) returned `ReadTimeout` (`45s`).
- **Live interactive flow with `GEMINI_MODEL=gemini-3.5-flash-lite` (`example_plans/gaming_llm_flow.json`, env-only, zero code changes):**

| Step | Wall (ms) | LLM (ms) | `llm_used` | Input Tokens | Output Tokens (incl. thought) | Price |
| --- | ---: | ---: | :---: | ---: | ---: | :---: |
| `plan v1` | `31,556` | `2,004` | `True` | `250` | `109` | `PENDING` |
| `chat: cut_600k` | `6,156` | `2,278` | `True` | `1,276` | `152` | `PENDING` |
| `chat: why_not` | `1,611` | `1,572` | `True` | `1,213` | `83` | `PENDING` |
| `chat: riskiest` | `2,505` | `2,470` | `True` | `1,273` | `798` (`692` thought) | `PENDING` |
| `chat: max_posts_2` | `5,454` | `1,604` | `True` | `1,071` | `114` | `PENDING` |
| **Total (1 plan + 4 chat turns)** | `47,282` | `9,928` | **`True` (5/5)** | **`5,083`** | **`1,256`** | **`PENDING`** |

## 8. Limitations

- **Deploy CSV vs parquet parity check (read-only, `plan_as_of_date = 2026-12-25T18:40:47+00:00`):** `deploy/minimal_creator_posts.csv.gz` has **`32,542` rows (`307` creators)** vs `youtube_videos.parquet` **`32,542` rows (`307` creators)** (`diff = 0`). Comparing `predict(mode="plan")` `mid_views` for 5 random creators (`seed=2027`, gaming-headset brief) yielded **exact `0.000000%` difference** on all 5 (`UCH4T1hEF92dvMbi3QSH1X9g`: `57,802.59`, `UC8JKFWM1-B8EWG2wuG8aiIA`: `1,443.78`, `UCN3x2ilVTpQYfatOc8PsHgA`: `10,117.74`, `UC-_ay-faUme5-SBc71Zuogw`: `16.00`, `UCb2y3fAB0mt6Chk7fTko7eg`: `3,558,741.69`). No deploy-vs-parquet drift observed.
- **Wide spending-plan CIs:** Only `10` final scenarios (`27–34` distinct creators across comparisons); every final spending-plan bootstrap CI crosses zero despite large point gains over `most_followed` (`+14.39M`, `+38.1%`) and `usual` (`+0.88M`).
- **Trend Scout had zero impact on final allocations:** Although `ridge` ranked best on both tuning (`6.8/10`) and final (`4.0/10`) topic prediction, `full` and `no_trend_scout` produced identical final allocations (`52,182,453` views) under frozen `trend_beta=0.3`.
- **Untampered Auditor trade-off:** On clean final histories, `no_auditor` beat `full` by `+343,307` views (CI crosses zero), while under 20% tampering `full` avoided `₹361,000` (`41.6%`) in wasted spend and gained `+59,467` views.
- **`POST test_seen_scored` CI & `latest_3` coverage:** `POST` on `test_seen` gave `+0.02221` with CI `[-0.00491, +0.04524]` (marginally crosses zero). Unseen `latest_3` diagnostics had slightly low coverage (`73.21%` POST, `71.43%` PLAN) because 3 posts carry less history variance info than 10+ posts.
- **Nano-band variance:** Small channels (`<10k` followers) exhibit extreme multiplicative jumps, dominating the 20 worst posts.
- **Domain coverage:** Dataset covers Indian gaming and tech reviews only; unrelated briefs (sunscreen, high-protein snack) return `infeasible` (`0` eligible creators).
- **Upstream Gemini availability:** `gemini-3.8-flash` experienced HTTP `503` / `ReadTimeout` during Phase 2; interactive routes degrade cleanly via immediate fallback (`llm_used=false`, `< 15s`), while the 200-post LLM baseline could not be completed during this window.

## 9. Required Rule Statements

- **Past posts do not prove future results:** All predictions, intervals, and spending plans are probabilistic estimates derived from historical public YouTube data; historical view performance never guarantees future campaign outcomes.
- **Later-information exceptions used:** (1) `subscriber_count` is a single collection-date snapshot (`2026-12-25T23:53:33Z`) used **only** for rate-card tier bucketing and the offline most-followed baseline — strictly forbidden as an ML model input. (2) Earlier posts published `7+` days before each prediction date use snapshot view counts collected at `collected_at`. (3) Evaluation splits stop at `collected_at - 30 days` for 30-day maturity.
- **Declared tools:** See [`DECLARATIONS.md`](../../DECLARATIONS.md) for datasets, models, libraries, AI coding tools (ChatGPT, Claude, Google Antigravity / Gemini), and optional runtime LLM (`gemini-3.8-flash`).

## 10. Figures

- `figures/mae_by_follower_band.png` (FINAL `test_seen_scored`)
- `figures/coverage_by_follower_band.png` (FINAL `test_seen_scored`)
- `figures/planner_views_per_date.png` (FINAL first 5 test weeks)
- `figures/auditor_caught_by_type.png` (held-out seeds `9001–9020`, `307` creators)
