# HISAB SE — Data Documentation & Limitations

## 1. Data Provenance & Labeling

The default dataset bundled for development and ENCODE 2027 evaluation is **100% synthetic demo data**, generated deterministically via [`scripts/generate_synthetic_data.py`](../../scripts/generate_synthetic_data.py) with seed `2027`.

| Attribute | Value |
| --- | --- |
| Provenance Label | `data_source = "synthetic_demo"` |
| Synthetic Flag | `is_synthetic = true` (stored on every creator, post, forecast, and prediction row, and surfaced in every API response) |
| License | Project-internal synthetic dataset (CC0-equivalent / no third-party PII or scraped platform data) |
| Creators | **360 creators** across 5 follower tiers (80 nano, 100 micro, 90 mid, 60 macro, 30 mega) |
| Historical Posts | **45–55 posts per creator** (~18,000 posts total) |
| Time Span | **12 months** (365-day rolling window ending `2026-12-20T23:59:59Z`) |
| Categories | 10 categories (`technology`, `fitness`, `beauty`, `finance`, `food`, `travel`, `gaming`, `fashion`, `education`, `lifestyle`) |
| Topics | 31 topics with simulated rising, emerging, seasonal, and declining trajectories |

> **Important:** Do **not** present synthetic demo data or outputs computed on it as real-world creator endorsements, live Instagram/YouTube API metrics, or production performance guarantees.

## 2. Replacing With Real / Licensed Datasets

Use [`scripts/ingest_csv.py`](../../scripts/ingest_csv.py) to ingest licensed, anonymized, or first-party creator exports without modifying application code. Imported rows are tagged `data_source = "imported_dataset"` and `is_synthetic = false`.

Required CSV columns:
- **Creators:** `handle`, `display_name`, `platform`, `primary_category`, `follower_count`
- **Posts:** `handle`, `external_post_id`, `published_at` (ISO-8601), `topic`, `views`, `likes`, `comments`, `shares`

Optional columns: `secondary_categories`, `language`, `region`, `account_age_months`, `content_type`, `caption`, `hashtags`, `saves`, `follower_count_at_post`, `is_sponsored`.

Ensure any external dataset's license permits ML training and hackathon evaluation (e.g., check platform Terms of Service before scraping; do not store private PII).

## 3. Missing Values & Quality Flags

The synthetic generator intentionally mirrors real social analytics gaps:

| Field | Approx. Missing Rate | Handling Strategy |
| --- | --- | --- |
| `saves` | ~3% | Stored as SQL `NULL`; flagged `missing_saves` in `quality_flags`; excluded from mandatory engagement total (`likes + comments + shares`). |
| `caption` | ~2% | Stored as SQL `NULL`; flagged `missing_caption`; Campaign Auditor falls back to hashtags + topic + category for relevance scoring. |
| `follower_count_at_post` | ~1% | Stored as SQL `NULL`; flagged `missing_follower_snapshot`; ML feature builder falls back strictly to prior known value or creator current follower count with train-only median imputation. |
| Weekly topic bins | Variable | Zero-filled for post volume in Trend Scout; sparse topics (`< 8` active weeks) trigger lower confidence and moving-average fallback. |

## 4. Injected Anomaly Evaluation Labels

Approximately **6% (~22 creators)** receive synthetic anomalous engagement patterns (`inflated_likes_low_comments`, `extreme_er_pod`, `uniform_bot_views`, `burst_spam_spikes`). Ground-truth labels are written **only** to `data/processed/synthetic_anomaly_eval_labels.csv` for offline auditor evaluation — they are **never** loaded into PostgreSQL and **never** passed to any ML feature or agent.

## 5. Known Limitations

1. **Simulated distributions:** Synthetic data follows parameterized log-normal reach, tier-decay engagement, and sinusoidal seasonality; real social platforms exhibit viral fat tails, algorithm shifts, and cross-post cannibalization not fully captured here.
2. **Static rate card:** Pricing is fixed to the ENCODE 2027 INR follower-tier table; real creator fees vary by niche, exclusivity, usage rights, and seasonality.
3. **No live platform connectors:** The backend operates on ingested historical tables rather than live OAuth APIs.
4. **English-primary text matching:** TF-IDF brief relevance is best suited for English/transliterated captions and hashtags; multilingual semantic embeddings are recommended if heavy regional-script briefs are added later.
5. **Prediction uncertainty:** Lower/upper prediction bounds are empirically calibrated via split conformal calibration on the validation period (~80% nominal target coverage); actual future shocks (platform outages, sudden viral news) can fall outside calibrated intervals.
