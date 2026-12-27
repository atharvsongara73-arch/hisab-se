# HISAB SE — Final Evaluation Summary

- **Generated:** `2026-12-26T23:51:06.515990+00:00`
- **Freeze Commit (verified before Phase 2):** `df547f3ec5d114ce236493233b33f6b1276fdb56`
- **Tests Passed (Phase 2 start, unchanged codebase):** **`81 passed, 2038 warnings in 179.62s`**
- **Deploy CSV vs Parquet Parity:** Exact match — `32,542` rows (`307` creators) in both, `0.000000%` diff on 5 random creators (`seed=2027`) at `plan_as_of_date = 2026-12-25T18:40:47+00:00`.

## 1. Development Results (Train & Tuning ONLY)

| Component | Metric | Model | Baseline | Improvement / Delta |
| --- | --- | --- | --- | --- |
| Influencer Intel `POST` (`tuning_seen`, `n=1,419`) | MAE / Cov / Width | `0.72778` / `80.06%` / `2.2938` | `0.77296` / `84.78%` / `2.7944` | `+0.04518` CI `[+0.02270, +0.06849]` |
| Influencer Intel `PLAN` (`tuning_seen`, `n=1,419`) | MAE / Cov / Width | `0.74584` / `80.06%` / `2.3415` | `0.77296` / `84.78%` / `2.7944` | `+0.02712` CI `[+0.00843, +0.04828]` |
| Trend Scout (`tuning`, 5 wks, 80 topics) | Avg Hits@10 | `ridge` `6.8/10` | random `2.052`, fastest `0.0` | `+4.748` vs random |
| Campaign Auditor (held-out `9001–9020`, `307` cr.) | Avg caught / 10 | `8.450/10` | jump `2.700/10` | `+5.750` |
| Spending Plan (`8` dev scenarios) | Total views | `60,003,122` | `most_followed` `48,730,732`, `usual` `59,146,187` | `+11.27M` vs MF, `+0.86M` vs usual |

## 2. Final Test Results (One-Time Run After Freeze)

### Influencer Intel (`final_influencer_intel_20261226T233200Z.json`)
| Mode | Cohort | N (Cr.) | MAE | Base MAE | Improvement (95% CI) | Clear Win? | 80% Cov | Width (vs 2.7944) |
| --- | --- | ---: | ---: | ---: | --- | :---: | ---: | ---: |
| `POST` | `test_seen_scored` | `1583` (`181`) | `0.70867` | `0.73088` | `+0.02221 (95% CI [-0.00491, +0.04524])` | Inconclusive (CI crosses 0) | `78.52%` | `2.2374` |
| `POST` | `test_unseen_all_posts_scored` | `168` (`17`) | `0.54210` | `0.61372` | `+0.07161 (95% CI [+0.03837, +0.11367])` | Clear win (CI > 0) | `83.93%` | `1.9464` |
| `POST` | `test_unseen_latest_3_reported_only` | `168` (`17`) | `0.58964` | `0.61372` | `+0.02407 (95% CI [+0.00104, +0.04027])` | Clear win (CI > 0) | `73.21%` | `1.7091` |
| `PLAN` | `test_seen_scored` | `1583` (`181`) | `0.70966` | `0.73088` | `+0.02123 (95% CI [+0.00074, +0.03957])` | Clear win (CI > 0) | `78.27%` | `2.2323` |
| `PLAN` | `test_unseen_all_posts_scored` | `168` (`17`) | `0.54274` | `0.61372` | `+0.07097 (95% CI [+0.04149, +0.11614])` | Clear win (CI > 0) | `82.74%` | `1.9286` |
| `PLAN` | `test_unseen_latest_3_reported_only` | `168` (`17`) | `0.58540` | `0.61372` | `+0.02832 (95% CI [+0.01086, +0.04393])` | Clear win (CI > 0) | `71.43%` | `1.7223` |

### Trend Scout (`final_trend_scout_20261226T233244Z.json`)
- **`ridge` (selected on tuning): `4.0/10`** (`[3, 4, 5, 5, 3]`) vs `holt_winters_ets` `3.6/10`, `lightgbm` `3.0/10`, `random_choice_simulated` `2.021/10`, `baseline_last_month_fastest` `0.8/10`. **Clear win over both random and momentum baselines** (top model on both tuning and final).

### Campaign Auditor (`final_campaign_auditor_20261226T233244Z.json`, held-out seeds `9001–9020`, `307` creators)
- **Agent: `8.450/10`** (`sudden_spike` `1.550/3`, `missing_history` `2.900/3`, `content_drift` `4.000/4`) vs **`baseline_largest_jump`: `2.700/10`** (`0.650/3`, `0.400/3`, `1.650/4`). **Clear win; exceeds `>= 6/10` target.**

### Spending Plan (`final_spending_plan_20261226T234411Z.json`, `10` scenarios: 5 final weeks × 2 briefs)
| Method | Total Views | Cost (INR) | Views / ₹1,000 | Diff vs Full (95% CI) | Clear Win? |
| --- | ---: | ---: | ---: | --- | :---: |
| `full` | `52,182,453` | `₹9,942,000` | `5,248.69` | — | — |
| `baseline_most_followed` | `37,791,674` | `₹9,996,000` | `3,780.68` | `+14,390,779 (95% CI [-7,282,359, +39,224,263])` | Inconclusive (CI crosses 0) |
| `baseline_usual` | `51,304,550` | `₹9,983,000` | `5,139.19` | `+877,903 (95% CI [-10,738,741, +10,916,822])` | Inconclusive (CI crosses 0) |
| `no_trend_scout` | `52,182,453` | `₹9,942,000` | `5,248.69` | `+0 (95% CI [+0, +0])` | Inconclusive (CI crosses 0) |
| `no_influencer_intel` | `50,010,334` | `₹9,985,000` | `5,008.55` | `+2,172,119 (95% CI [-1,079,178, +7,560,799])` | Inconclusive (CI crosses 0) |
| `no_auditor` | `52,525,760` | `₹9,974,000` | `5,266.27` | `-343,307 (95% CI [-6,816,767, +7,337,565])` | Inconclusive (CI crosses 0) |

- **Auditor 20%-tampered stress test (final, 10 scenarios):** `full` `47,696,372` views (`₹507,000` wasted) vs `no_auditor` `47,636,905` views (`₹868,000` wasted) → **`+59,467` views saved, `₹361,000` (`-41.6%`) waste avoided.**

## 3. Zero-Shot LLM Baseline (200 Final-Test Posts)
- **Model executed:** `gemini-3.5-flash-lite` (via `GEMINI_MODEL` env override, zero code changes; `gemini-3.8-flash` hit the Free Tier 20 RPD limit with HTTP `429` on all 3 single probes after earlier `503`/timeout). Thinking level: `default (model native; medium on gemini-3.5-flash-lite)`.
- **Artifacts:** `llm_baseline_20261227T000901Z.json` (`200/200` valid JSON parses, `0` inverted bounds), `llm_baseline_comparison.json`. Tokens: `68,391` input / `8,223` output / `0` thought (`8,223` billed out). *(Script price table uses `gemini-3.8-flash` rates `$0.75/$3.75` intro → `$0.082129`, `$1.50/$7.50` std2027 → `$0.164259`; raw token counts are authoritative for `gemini-3.5-flash-lite`.)*
- **Note:** `final_influencer_intel_20261226T233200Z.json` stores aggregate stats + `worst_20_posts` only; `POST` predictions on these exact `200` posts were scored read-only with the frozen `post_bundle.joblib` (`max |y_true diff| = 0.00000000`).

| Cohort (N, Cr.) | `POST` MAE | Usual (`0`) MAE | LLM MAE | `POST` Gain vs LLM (95% CI) | `POST` Gain vs Usual (95% CI) | LLM Gain vs Usual (95% CI) | 80% Cov (`POST` / LLM / Base) | Width (`POST` / LLM / Base) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `all` (`200`, `85`) | `0.66839` | `0.62657` | `0.67703` | `+0.00864 [-0.07708, +0.08639]` | `-0.04182 [-0.12280, +0.02856]` | `-0.05047 [-0.08573, -0.02055]` | `83.5%` / **`53.5%`** / `88.5%` | `2.1322` / `1.3178` / `2.7944` |
| `seen` (`100`, `70`) | `0.76839` | `0.62738` | `0.70500` | `-0.06339 [-0.17277, +0.04080]` | `-0.14100 [-0.22989, -0.05175]` | `-0.07761 [-0.13550, -0.02535]` | `78.0%` / **`53.0%`** / `89.0%` | `2.2748` / `1.4205` / `2.7944` |
| `unseen` (`100`, `15`) | `0.56840` | `0.62575` | `0.64907` | `+0.08067 [-0.03127, +0.20749]` | `+0.05736 [-0.03530, +0.15300]` | `-0.02332 [-0.05394, +0.00231]` | `89.0%` / **`54.0%`** / `88.0%` | `1.9896` / `1.2151` / `2.7944` |

- **Takeaway:** On MAE over this 200-post sample, `POST` vs LLM CIs cross zero (small sample), while the LLM **lost significantly to the usual-result `0` baseline** on `all` and `seen`. On **80% range calibration**, `gemini-3.5-flash-lite` is severely overconfident (**`53.5%`** coverage vs `75–85%` target), whereas the frozen `POST` CQR model hit **`83.5%`** (and `78.52%` / `83.93%` on full final test cohorts) while remaining narrower than `2.7944`.

## 4. Per-Plan Latency & Cost
- Cold `/plan` (`gaming_headset_plan_v1`, fresh SQLite): `28,387 ms` total (`4 ms` optimizer, `0 ms` LLM after immediate `503` fallback, `llm_used=false`, `$0.000000`).
- Warm `/chat` replan (`cut_600k`, `max_posts_2`): `3,821–3,860 ms` (`llm_used=false`, `$0.000000`); Q&A (`why_not`, `riskiest`): `128–167 ms`.
- Reference live Gemini HTTP `200` call costs (measured pre-freeze): `parse_brief` `$0.000359` intro / `$0.000718` std2027; `classify_chat` `$0.000238` intro / `$0.000477` std2027 (reasoning tokens counted as output).

## 5. Key Assumptions
- Used `backend/results/` (existing directory) for all final JSONs, `summary.md`, `REPORT_FACTS.md`, `example_plans/`, and `figures/`.
- Ran `eval.run_campaign_auditor` with `--model-out /tmp/auditor_verify.joblib` so the frozen `auditor_bundle.joblib` in git was never overwritten.
- Generated `summary.md`, `REPORT_FACTS.md`, and PNG charts via a scratch script outside the repo so zero repository code files changed during Phase 2 (`make_report_assets.py` expects flat keys under `models[m]` rather than `models[m]['cohorts']`).
- Did not fabricate LLM baseline or live Gemini flow outputs when `gemini-3.8-flash` returned HTTP `503` / `ReadTimeout`.
