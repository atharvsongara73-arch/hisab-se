# HISAB SE — Report Facts (`REPORT_FACTS.md`)

- **Generated:** `2026-12-26T23:18:09.163914+00:00`
- **Mode:** **DEVELOPMENT ONLY (final runs PENDING)**
- **Rule notice:** Development metrics and final test metrics are strictly separated below. All figures live in `backend/results/figures/`.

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
- **Final test (`test_all`):** `2026-09-30T23:53:33.184748+00:00` to `<= 2026-11-25T23:53:33.184748+00:00` (`1,751` total rows: `1,583` seen + `168` unseen)
- **Maturity cutoff:** `collected_at - 30 days` (`1,017` newer immature videos excluded from evaluation splits)

## 2. Models, Libraries & AI Tools Declared

Full table maintained in [`DECLARATIONS.md`](../../DECLARATIONS.md):
- **Influencer Intel (`POST` & `PLAN`):** LightGBM Quantile Regression (`alpha` in `{0.10, 0.50, 0.90}`, >3-year exponential age decay) + 5-fold creator-grouped split-conformal calibration (CQR).
- **Trend Scout:** `Ridge(alpha=10.0)` over lagged weekly counts/growth/momentum & seasonal sin/cos on 80 frozen pre-test seen-only topics (`backend/data/topics.json`); compared against Holt-Winters ETS, LightGBM, random choice, and last-month's-fastest-growers baseline.
- **Campaign Auditor:** `HistGradientBoostingClassifier` (dev seeds `1–200`, `gb_weight=1.0`) + `IsolationForest` diagnostic score (`iso_anomaly_norm`); deterministic TF-IDF brief-fit rule with avoid-list blocker.
- **Budget Planner:** Google OR-Tools CP-SAT integer optimizer with frozen dev-selected params `{"risk_lambda": 0.25, "trend_beta": 0.3, "trust_threshold": 0.2}`.
- **LLM Layer:** Gemini Interactions API (`gemini-3.8-flash`, `thinking_level="low"`, `LLM_TIMEOUT_SECONDS=12`, `LLM_MAX_RETRIES=1`, immediate deterministic fallback on timeout/5xx, strict number-grounding checker on `/chat`).
- **Core Libraries:** Python `3.12`, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy, Alembic, `psycopg`, Pandas, NumPy, SciPy, Scikit-learn, LightGBM, Statsmodels, OR-Tools, Joblib, `httpx`, Pytest (plus `matplotlib` dev-only for PNG charts).
- **AI Coding Tools:** ChatGPT (OpenAI), Claude (Anthropic), Google Antigravity / Gemini (Google DeepMind).

## 3. Development Metrics (Train & Tuning ONLY)

### 3.1 Influencer Intel (`tuning_seen` OOF-CQR, `182` creators, `1,419` rows)
| Mode | Model MAE | Baseline MAE | Improvement (95% CI) | Coverage (80% target) | Mean Width | Base Width |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `POST` | `0.72778` | `0.77296` | `+0.04518 (95% CI [+0.02270, +0.06849])` | `80.06%` | `2.2938` | `2.7944` |
| `PLAN` | `0.74584` | `0.77296` | `+0.02712 (95% CI [+0.00843, +0.04828])` | `80.06%` | `2.3415` | `2.7944` |

Read-only `tuning_unseen` diagnostic (`18` creators, `139` rows; NOT used for tuning):
| Mode | Setting | MAE | Base MAE | Coverage | Mean Width |
| --- | --- | ---: | ---: | ---: | ---: |
| `POST` | all allowed | `0.68727` | `0.67062` | `87.77%` | `2.2064` |
| `POST` | latest 3 | `0.68565` | `0.67062` | `76.98%` | `1.9697` |
| `PLAN` | all allowed | `0.64808` | `0.67062` | `88.49%` | `2.2792` |
| `PLAN` | latest 3 | `0.68070` | `0.67062` | `76.26%` | `2.0364` |

### 3.2 Trend Scout (`tuning`, first 5 weeks, seen creators only, `80` topics)
| Method | Avg Hits@10 | Weekly Hits |
| --- | ---: | --- |
| `holt_winters_ets` | `4.0` | `[1, 5, 6, 3, 5]` |
| `ridge` | `6.8` | `[5, 8, 9, 6, 6]` |
| `lightgbm` | `5.4` | `[4, 6, 6, 4, 7]` |
| `baseline_last_month_fastest` | `0.0` | `[0, 0, 0, 0, 0]` |
| `random_choice_simulated` | `2.052` | `[]` |

### 3.3 Campaign Auditor (Held-Out Seeds `9001–9020`, Full Pool `307` Creators)
| Method | Avg Total (of 10) | Sudden Spike (of 3) | Missing History (of 3) | Content Drift (of 4) |
| --- | ---: | ---: | ---: | ---: |
| `Campaign Auditor (HGB+ISO)` | `8.450` | `1.550` | `2.900` | `4.000` |
| `baseline_largest_jump` | `2.700` | `0.650` | `0.400` | `1.650` |

### 3.4 Spending Plan — Development (`8` scenarios: 4 tuning weeks × 2 briefs)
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

Bootstrap 95% CIs (`full - comparator`, 1,000 creator resamples):
- `vs_most_followed`: `+11272390 (95% CI [-6713970, +30758375])`
- `vs_baseline_usual`: `+856935 (95% CI [-4082858, +6167865])`
- `vs_no_trend_scout`: `+468482 (95% CI [-2738872, +4812696])`
- `vs_no_influencer_intel`: `+173761 (95% CI [-1606352, +2280796])`
- `vs_no_auditor`: `+321559 (95% CI [-2684772, +5040137])`

Auditor 20%-tampered stress test (dev):
- `full`: `59,285,435` views, wasted `₹420,000`
- `no_auditor`: `58,747,135` views, wasted `₹576,000`
- Saved by Auditor: `+538,300` views, avoided `₹156,000` wasted spend

Risk-width example: Same tier (macro) and comparable expected views (56,932 vs 57,511), but Pratima Adhikari has a 2.08x narrower prediction range (106,366 vs 220,878 views), giving a higher uncertainty-penalized score under risk_lambda=0.25.

## 4. Final Test Metrics

**PENDING** — No `final_*.json` or `llm_baseline_*.json` files exist yet. Final evaluation runs only after code freeze.

## 5. Error Analysis & Range Calibration by Follower Band (DEV tuning_seen)

| Band | Mode | N Rows | N Creators | MAE | Baseline MAE | 80% Coverage | In 75–85%? | Mean Width |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `nano` | `POST` | `229` | `30` | `1.23049` | `1.26128` | `71.62%` | No | `3.2077` |
| `nano` | `PLAN` | `229` | `30` | `1.23692` | `1.26128` | `73.80%` | No | `3.3100` |
| `micro` | `POST` | `90` | `16` | `1.06427` | `1.06997` | `80.00%` | Yes | `3.1641` |
| `micro` | `PLAN` | `90` | `16` | `1.05276` | `1.06997` | `82.22%` | Yes | `3.2806` |
| `mid` | `POST` | `154` | `24` | `0.65280` | `0.72731` | `80.52%` | Yes | `2.3142` |
| `mid` | `PLAN` | `154` | `24` | `0.67295` | `0.72731` | `80.52%` | Yes | `2.3390` |
| `macro` | `POST` | `264` | `32` | `0.57919` | `0.58367` | `81.82%` | Yes | `2.0300` |
| `macro` | `PLAN` | `264` | `32` | `0.60384` | `0.58367` | `83.71%` | Yes | `2.0735` |
| `mega` | `POST` | `682` | `80` | `0.58903` | `0.65339` | `82.11%` | Yes | `1.9695` |
| `mega` | `PLAN` | `682` | `80` | `0.61188` | `0.65339` | `80.35%` | Yes | `1.9967` |

### 20 Worst Posts (`POST` model, DEV tuning_seen)

| # | Video ID | Band | Published | Usual Views | Actual Views | Pred Mid | `y_true` | `y_pred` | `|err|` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `LqS5YBFeNls` | `nano` | `2026-09-03` | `18` | `9,012` | `8.8` | `+6.162` | `-0.663` | `6.825` |
| 2 | `9LZlQpFY9kY` | `nano` | `2026-09-07` | `18` | `9,017` | `9.6` | `+6.162` | `-0.581` | `6.744` |
| 3 | `E8m11Yf06kI` | `nano` | `2026-09-05` | `18` | `2,408` | `7.5` | `+4.843` | `-0.809` | `5.652` |
| 4 | `IabTaL_mJlU` | `nano` | `2026-09-01` | `18` | `1,438` | `8.5` | `+4.327` | `-0.696` | `5.023` |
| 5 | `a_8t2Xq8w2c` | `nano` | `2026-08-31` | `18` | `1,890` | `13.4` | `+4.600` | `-0.277` | `4.878` |
| 6 | `gyzC4pGtFeo` | `nano` | `2026-09-02` | `18` | `1,166` | `8.6` | `+4.118` | `-0.679` | `4.796` |
| 7 | `eVHPGi8x6rI` | `mid` | `2026-09-02` | `266` | `19,258` | `297.5` | `+4.280` | `+0.113` | `4.167` |
| 8 | `idYg3uofpAg` | `micro` | `2026-09-05` | `473` | `12,088` | `234.2` | `+3.239` | `-0.701` | `3.940` |
| 9 | `z4rhyAyDM6s` | `nano` | `2026-09-19` | `2` | `85` | `0.9` | `+3.356` | `-0.445` | `3.801` |
| 10 | `AupczNeMPKo` | `nano` | `2026-09-16` | `4,600` | `74,233` | `1,738.3` | `+2.781` | `-0.973` | `3.754` |
| 11 | `7WjFg3NfC-w` | `nano` | `2026-09-09` | `18` | `4,259` | `119.5` | `+5.413` | `+1.847` | `3.566` |
| 12 | `HrJyPLBJmI0` | `nano` | `2026-08-30` | `208` | `12,658` | `358.0` | `+4.106` | `+0.543` | `3.563` |
| 13 | `twXnRK8hlEo` | `macro` | `2026-09-15` | `25,446` | `887,462` | `25,663.6` | `+3.552` | `+0.009` | `3.543` |
| 14 | `71F3ayTdq38` | `nano` | `2026-09-30` | `674` | `16,531` | `490.0` | `+3.199` | `-0.318` | `3.517` |
| 15 | `njaH2I5jM1U` | `micro` | `2026-09-08` | `11,600` | `311` | `8,567.6` | `-3.616` | `-0.303` | `3.313` |
| 16 | `H_VYTB31YrI` | `mega` | `2026-08-13` | `458,886` | `13,897` | `368,229.9` | `-3.497` | `-0.220` | `3.277` |
| 17 | `FAgBzKnRKUM` | `nano` | `2026-09-24` | `3,334` | `158` | `3,953.0` | `-3.043` | `+0.170` | `3.214` |
| 18 | `s8j3IBdmd8c` | `micro` | `2026-08-11` | `11,680` | `337` | `7,996.9` | `-3.543` | `-0.379` | `3.164` |
| 19 | `FghCGy0ILSs` | `nano` | `2026-09-11` | `3,486` | `102` | `2,242.3` | `-3.522` | `-0.441` | `3.081` |
| 20 | `inzezmDFPY0` | `nano` | `2026-08-29` | `41` | `934` | `43.8` | `+3.103` | `+0.065` | `3.038` |

## 6. Planner Per-Date Table (DEV, Tech + Gaming Combined)

| Plan Date | Full | Usual Planner | Most-Followed | No Trend Scout | No Inf. Intel | No Auditor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2026-08-05` | `15,809,543` | `15,577,527` | `11,428,375` | `15,809,543` | `15,956,466` | `15,956,466` |
| `2026-08-12` | `12,256,019` | `12,237,945` | `9,106,029` | `12,256,019` | `12,237,945` | `12,256,019` |
| `2026-08-19` | `13,435,941` | `13,297,578` | `12,527,306` | `13,435,941` | `13,532,025` | `13,435,941` |
| `2026-08-26` | `18,501,619` | `18,033,137` | `15,669,022` | `18,033,137` | `18,102,925` | `18,033,137` |

## 7. Latency & LLM Cost per Plan (Both Price Tiers)

- **Official `gemini-3.8-flash` pricing (verified 2026-12-26; reasoning/thought tokens billed as output):**
  - Intro tier (through `2026-12-31`): `$0.75` / 1M input tokens, `$3.75` / 1M output tokens.
  - Standard tier (from `2027-01-01`): `$1.50` / 1M input tokens, `$7.50` / 1M output tokens.

| Example Plan | Total (ms) | LLM (ms) | Opt (ms) | `llm_used` | Tokens (in/out) | Cost Intro (≤2026-12-31) | Cost Std (≥2027-01-01) | Constraints OK |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `gaming_headset_final_approved` | `3821` | `0` | `1` | `False` | `0/0` | `$0.000000` | `$0.000000` | `True` |
| `gaming_headset_plan_v1` | `28387` | `0` | `4` | `False` | `0/0` | `$0.000000` | `$0.000000` | `True` |

## 8. Limitations

- **Small dev/eval scenario count:** Spending-plan evaluation uses 8 development scenarios (4 dates × 2 briefs) and 10 final scenarios; wide creator-bootstrap CIs mean point gains over strong baselines can overlap zero.
- **Nano-band under-coverage:** Very small channels (`<10k` followers) exhibit extreme multiplicative variance (e.g. `18` usual views jumping to `9,012`), causing lower empirical coverage than mid/macro/mega bands.
- **Dataset domain coverage:** Collected channels target Indian gaming and tech reviews only; unrelated verticals (e.g. sunscreen/skincare or high-protein snacks) have few or zero genuinely relevant creators.
- **Snapshot bias & survivorship:** Deleted/private/unlisted videos are invisible; Shorts (`<= 3 min`) are excluded; `search.list` favors discoverable active channels.
- **LLM latency variance:** `gemini-3.8-flash` occasionally exceeded `60s` or returned HTTP `503` in live checks; interactive API routes cap wait at `LLM_TIMEOUT_SECONDS=12` and fall back immediately to deterministic parsing/templates (`llm_used=false`).

## 9. Required Rule Statements

- **Past posts do not prove future results:** All predictions, intervals, and spending plans are probabilistic estimates derived from historical public YouTube data; historical view performance never guarantees future campaign outcomes.
- **Later-information exceptions used:** (1) `subscriber_count` is a single collection-date snapshot (`2026-12-25T23:53:33Z`) and is used **only** for rate-card tier bucketing and the offline most-followed baseline — it is strictly forbidden as an ML model input. (2) Historical views of earlier posts published `7+` days before each prediction date come from the single snapshot collection (`collected_at`). (3) Evaluation splits stop at `collected_at - 30 days` so every scored video had at least 30 days to mature; evergreen videos older than 30 days may still accumulate views over time.
- **Declared tools:** See [`DECLARATIONS.md`](../../DECLARATIONS.md) for the complete list of datasets, ML/statistical models, open-source libraries, AI coding tools (ChatGPT, Claude, Google Antigravity / Gemini), and optional runtime LLM (`gemini-3.8-flash`).

## 10. Figures

- `figures/mae_by_follower_band.png`
- `figures/coverage_by_follower_band.png`
- `figures/planner_views_per_date.png`
- `figures/auditor_caught_by_type.png`
