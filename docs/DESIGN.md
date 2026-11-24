# Design notes

Sections are added phase by phase. Phase 5 covers the categorizer, Phase 6 anomaly detection, Phase 7 the pipeline, database and API, Phase 8 the dashboard, Phase 9 the evaluation. The major decisions come first, then the per-phase notes, then failure cases and privacy.

## Major decisions

Each entry: what was chosen, what else was possible, and why. Measured results are in the README table; anything not measured says so.

**1. Regex parsers first, LLM only as a fallback.**
Alternatives: an LLM for every message; a trained named-entity model. Regex is free, takes microseconds, gives the same answer every time and sends no text anywhere. The LLM exists for the formats the regexes miss. A trained model needs labeled real data, which does not exist here. Not yet shown: whether LLM-only or hybrid is better on accuracy, latency or cost, because no LLM was configured (the table says `not run`).

**2. Mask first, before parsing, storing or any external call.**
Alternative: mask only at the LLM boundary. Masking once at the entrance means a bug later cannot store or send a phone number, and every stage sees the same text. Cost: masking is a heuristic with gaps (see Privacy), and an unknown business UPI ID is masked as a person, which loses the merchant name.

**3. Provider-neutral LLM through httpx and an OpenAI-compatible endpoint.**
Alternative: a vendor SDK. Any local or hosted server that speaks `/chat/completions` works, so the privacy choice (local or remote) is the user's, and the code has no vendor lock-in. The LLM is enabled only when `LLM_BASE_URL` and `LLM_MODEL` are both set; tests use a fake client and never a real endpoint.

**4. LLM replies are untrusted: validated, grounded, rejected and never repaired.**
Alternatives: trust the JSON; try to repair near-misses. The amount, date, reference, last four digits and merchant must each appear in the masked message, and the date must be a day-first reading of a date in it. A reply that fails is rejected with a reason that contains no values. Cost: a model that returns a canonical name (`TCS` for `TATA CONSULTANCY SERVICES`) has the whole transaction rejected. That was chosen on purpose and should be revisited with real model output.

**5. Dates are day first only.**
Alternative: guess between DD-MM and MM-DD. A guess silently moves a payment by months (`05-11-26` is 5 November, not 11 May). A message with an impossible day-first date (`11-13-26`) is unhandled, never swapped. Month-name dates are accepted because they are unambiguous.

**6. Merchant names: cleaning rules, an alias table, an explicit prefix alias, an optional fuzzy match.**
Alternatives: embeddings for every name; always fuzzy. Rules and a table are predictable and easy to correct. Prefix aliases are written out (`Amazon*`) rather than inferred from the first word, because brand words are shared (Tata, Apollo, Ola vs Ola Electric). Fuzzy matching (rapidfuzz, cutoff 90) is optional and its cutoff is a guess that was never tuned or run here.

**7. Duplicates: same UPI reference first, then a windowed fallback that needs two different sources.**
Alternatives: hash of the text; (amount, date, merchant) alone. One payment often produces a bank SMS and an app notification, with a reference in neither, one or both. Two identical messages from the same source are two payments (two 20 rupee teas), so only a different source can be the second copy. Cost: the same text imported twice with no timestamp or id is taken for a re-import and skipped.

**8. Three-tier categorizer: lookup and keywords, embedding similarity, LLM.**
Alternatives: one LLM call per transaction; a trained classifier. Most merchants repeat, so the free tier resolves most of them; the expensive tier is last and sees only a masked merchant name. A person (masked counterparty) goes to Transfers and a missing merchant to Uncategorized, never to the LLM. The embedding tier needs a similarity threshold, chosen on the train split by leaving each merchant out in turn. The model could not be loaded and the stand-in tried found no threshold meeting the precision target, so tier 2 ships off.

**9. Corrections go into the lookup, not into retraining.**
Alternative: retrain on corrections. One correction takes effect on the next payment to that merchant, is easy to explain and easy to delete. It does not generalize to similar merchants except through tier 2, which is not running.

**10. Anomalies: statistical rules, evaluated on injected synthetic spikes.**
Alternatives: IsolationForest or another learned detector. Rules can be explained in one sentence ("above both the z-score line and the IQR fence for that category"). An IsolationForest is included only as a comparison, and it was given the true anomaly rate. Real ground truth for unusual spending does not exist, so the evaluation injects 3x to 10x spikes into a synthetic history; it measures how well the rules find deliberate spikes, nothing more.

**11. SQLite with SQLAlchemy, amounts as integer paise, one store interface.**
Alternatives: Postgres; floats. A personal tool needs a file, not a server. Integers keep amounts exact. A small `Store` interface with an in-memory implementation let the pipeline and API logic be tested without a database. Cost: the SQL and FastAPI code could not be run where it was written; the same contract tests run against both stores and `scripts/run_all.sh` starts the server when the packages are present.

**12. The dashboard calls the same pipeline in-process, not the HTTP API.**
Alternative: dashboard as a client of the API. One process, one command, fewer moving parts. Cost: the dashboard and API are two writers if run together on the same database file.

**13. Evaluation: test split only, every figure with its sample size, "not measured" instead of blanks.**
Alternatives: report one headline accuracy. Train seeds the lookup and the threshold, the correction split only simulates corrections, and nothing is tuned on test. A slice with no rows says `n=0, not measured`. The README table is generated from `results/results.json` by a script, and a test checks that every number in it appears in that file.

**14. Synthetic data from a seeded generator, with templates meant to be missed.**
Alternative: wait for real data. Without data, nothing else could be built or tested. The generator writes some formats on purpose that the parsers do not cover (other banks, Hinglish, auto-debit, a USD card), so the fallback has work to do. The cost is that every accuracy number is optimistic and tells you about the code, not about real SMS.

## Categorizer

Code: `src/tracker/categorize.py`, `embed.py`, `corrections.py`. Categories are the fixed list in `schema.CATEGORIES`: ten spending and income classes plus `Transfers` and `Uncategorized`.

| Tier | What it does | Cost |
|---|---|---|
| 1 | Lookup (your corrections first, then `data/merchants.csv`), fuzzy lookup if rapidfuzz is installed, then keyword rules | none |
| 2 | Nearest categorized merchant by embedding cosine, accepted at or above a threshold chosen on the train split | local model |
| 3 | LLM picks one category from a fixed list. Only the masked merchant name is sent | one request, optional |

Rules that sit outside the tiers:
- A counterparty that is only mask tokens (`<UPI_PERSON>`, `<PHONE>`) is `Transfers`, tier 1, with no lookup and no LLM call. A masked person inside a longer name, or a missing merchant, is `Uncategorized` and never reaches the LLM.
- A merchant nothing could place is `Uncategorized` with `category_tier` None. Every transaction gets `category` and `category_tier` from `Categorizer.apply`; None means no tier placed it.
- Confidence is the cosine at tier 2. At the other tiers it is a fixed nominal value (lookup 1.0, fuzzy or keyword 0.8, LLM 0.5). These are labels, not calibrated probabilities.
- Tier 3 answers are only accepted if they are in the list without Income, Transfers and Uncategorized. Anything else is Uncategorized. Answers are remembered per merchant in memory for the life of the process; there is no disk cache for tier 3.
- Tier 2 reports `not run: <reason>` when there is no embedder (the model cannot load) or no threshold has been chosen for that model.

### Corrections

`POST /transactions/{id}/category` calls `record_correction`: it writes a row to the `corrections` table, sets that transaction to the new category at tier 1, and adds the merchant to the lookup. The next transaction from that merchant resolves at tier 1 with reason "your correction" (tested in `tests/test_categorize.py`). A correction also becomes a reference point for tier 2. A transaction whose merchant is masked or missing is changed alone and adds nothing to the lookup, otherwise every later payment to any person would get that category. A category outside the list gives 422, an unknown id gives 404.

### Tier 2 threshold

Question: how similar must the nearest categorized merchant be before its category is trusted?

How it was chosen (`scripts/choose_threshold.py`, rule written before the first run):
- Data: train split of `data/labeled/synthetic.csv` only (SYNTHETIC). Correction and test rows are not read.
- Queries: 34 distinct train merchants that are in the 37-merchant table.
- Protocol: leave one merchant out. Each query is matched against the table without itself, which is the case tier 2 exists for.
- Grid: 0.30 to 0.95 in steps of 0.05.
- Rule: the lowest value with precision at least 0.90 and at least 5 accepted queries; otherwise no threshold and tier 2 stays off.

Candidates tried:

| Embedder | Status |
|---|---|
| all-MiniLM-L6-v2 (sentence-transformers) | NOT RUN. `sentence-transformers` is not installed on the machine this was written on and package installs are blocked there. No number exists for it. |
| `char-ngram-standin` (hashed character trigrams) | Run. A stand-in that measures spelling overlap, not meaning. It is never picked automatically; `Categorizer.from_env` only loads MiniLM. |

Result for the stand-in, from `python scripts/choose_threshold.py --embedder standin` (saved in `results/tier2_threshold_standin.txt`). Guessing the most common table category (Bills) is right for 0.18 of the 34 queries.

| Threshold | Accepted | Correct | Precision |
|---|---|---|---|
| 0.30 | 9 | 2 | 0.22 |
| 0.35 | 2 | 2 | 1.00 |
| 0.40 | 2 | 2 | 1.00 |
| 0.45 | 2 | 2 | 1.00 |
| 0.50 and up | 0 | 0 | none |

No value qualifies: where precision is high only 2 queries are accepted, below the 5 required, and at 0.30 precision is 0.22. Stored threshold for `char-ngram-standin`: null, so tier 2 is off for it. This is what you should expect from an embedder that only sees spelling: Swiggy and Zomato share no letters.

Consequence: as shipped, tier 2 reports `not run: no threshold has been chosen for sentence-transformers/all-MiniLM-L6-v2; run scripts/choose_threshold.py`. On a machine with the model, run `python scripts/choose_threshold.py --embedder minilm`; it writes the threshold into `data/tier2_threshold.json` and tier 2 turns on. Whether MiniLM clears the 0.90 precision bar is NOT KNOWN.

Limits of this measurement:
- Synthetic data, and the table was written from the same merchant list the generator uses. Leave-one-out removes the merchant itself but not the shared assumptions.
- 34 queries is small. One query moves precision by about 3 points at 34 accepted and by much more at 5.
- Queries are clean canonical names. Real merchant strings (`PAYTM*SWIGGY*ORD123`) are cleaned by `normalize_merchant` first, but real names will be messier and rarer than these.
- The threshold is a single global number. It was not tuned per category.

### Not verified here
`db.py` (SQLAlchemy 2.0) and `api.py` (FastAPI) are written and have tests (`tests/test_db.py`, `tests/test_api.py`) that are skipped on this machine because `sqlalchemy` and `fastapi` are not installed. They only compile-check. The correction logic they call is tested through `MemoryStore`. The rapidfuzz fuzzy lookup in tier 1 is also unrun, as in Phase 4.

## Anomaly detection

Code: `src/tracker/anomaly.py`. Evaluation: `scripts/evaluate_anomaly.py`, recorded output in `results/anomaly_eval.txt`. Rules only; nothing is learned.

Scope: debits in the spending categories. Income, Transfers (amounts between people are arbitrary), Uncategorized and rows without a category are never flagged. History for a transaction is only what came before it (date, then input order), so no look-ahead. Earlier anomalies stay in the history and widen later baselines.

| Rule | Fires when | Needs |
|---|---|---|
| `category_outlier` | amount > mean + 3 std AND amount > Q3 + 1.5 IQR of earlier amounts in the category | 10 earlier transactions in the category; non-zero spread |
| `new_merchant_high` | merchant never seen before AND amount above the 95th percentile of earlier amounts in the category | same 10; a real merchant (masked or missing ones are skipped) |
| `weekly_total` | a category's Monday to Sunday total > 3x the mean of the previous 4 weeks (empty weeks count as 0) | 4 weeks of history since the category's first week; reported per week, not per transaction |

Both conditions of `category_outlier` are required on purpose: the z-score alone is fooled by a bimodal history, the IQR fence alone by one huge old amount (each has a test). A history with zero spread flags nothing, because any larger amount would look infinitely unusual (a subscription that changes price is not what this is for).

The defaults (3, 1.5, 10, 95, 3, 4, 4) were fixed before the first evaluation run and not changed after it.

### Evaluation (SYNTHETIC, injected anomalies)

Real ground truth for unusual spending does not exist. The history is generated (seed 42): 700 debits over 365 days from the generator's merchant list, plus a 10% share at one-off merchants. 40 transactions are replaced by inflated copies at 3x to 10x (30 inflated amount, 10 inflated and moved to a new merchant). Only transactions with at least 10 earlier ones in their category can be chosen, so recall excludes the cold start.

From `python scripts/evaluate_anomaly.py --iforest` (seed 42):

| | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| `category_outlier` | 15 | 1 | 25 | 0.938 | 0.375 |
| `new_merchant_high` | 8 | 3 | 32 | 0.727 | 0.200 |
| Both per-transaction rules, any | 20 | 3 | 20 | 0.870 | 0.500 |
| `weekly_total`, counted in weeks | 24 | 27 | 12 | 0.471 | 0.667 |
| IsolationForest (oracle contamination) | 19 | 24 | 21 | 0.442 | 0.475 |

- Of the 40 injected, the rules found 12 of 30 inflated amounts and 8 of 10 inflated-at-new-merchant. By factor: 5 of 14 at 3x to 5x, 4 of 10 at 5x to 8x, 11 of 16 at 8x to 10x.
- With nothing injected, the same rules flagged 7 of 700 transactions (1.0%) and 40 weeks.
- Weekly total: 36 weeks hold an injected anomaly, 51 weeks were flagged. Sensitivity to the factor (not used to choose the default): factor 5 gives TP 14, FP 9, FN 22 (precision 0.609, recall 0.389), with 15 clean weeks flagged; factor 8 gives TP 12, FP 5, FN 24 (0.706, 0.333), with 7 clean weeks flagged.
- Spread over seeds 0 to 9 (per-transaction rules, any): precision 0.640 to 0.947, recall 0.400 to 0.600, TP 16 to 24 of 40. The seed 42 figures are one draw, not an estimate.
- IsolationForest (scikit-learn, per category on log amount, `random_state=42`) is given the true share of anomalies as its contamination and is fit on the whole history, so it sees the future and is told the answer's size. It is an optimistic comparison, and it still has lower precision than the rules.

What this says: when a flag fires it is usually a real injected spike (precision 0.87 on this draw), but half of the injected spikes are missed. Recall is higher at 8x to 10x (11 of 16) than below 8x (9 of 24). Likely cause for the misses, NOT tested: a category such as Shopping mixes merchants whose normal amounts differ by 50x, so a 4x spike at a cheap merchant is still inside the category's spread. A baseline per merchant would probably help and was not built. The weekly rule is noisy as configured (40 weeks flagged on clean data) because weekly totals for sparse categories swing widely; at this default it is not a precise alert.

What it does not say: how the rules do on a real person's spending. The generator and the rules share assumptions, the amounts are lognormal, there is no seasonality, salary month-ends or one-off large purchases, and one user is simulated.

## Pipeline, database and API

Code: `pipeline.py` (`Tracker`), `store.py` (interface and `MemoryStore`), `db.py` (`SqlStore`, SQLAlchemy 2.0), `api.py` (FastAPI). Run: `make api`, which is `uvicorn tracker.api:app` on 127.0.0.1.

Per message, in order: mask; regex parsers; LLM fallback if no parser matched (both normalize the merchant); look for a duplicate among stored transactions dated within a day or sharing the UPI reference (`dedup.find_duplicate`, proven equal to `dedupe` by a randomized test); categorize; store. After a batch the anomaly rules run over everything stored and the report lists flags on the transactions the call created or changed.

Tables: `messages` (masked body, status created / merged / unparsed, reason, parser, arrival order), `transactions` (amounts as integer paise), `corrections`. Alerts are computed on request, not stored.

Endpoints: `POST /messages` (one message as `{body, id?, received_at?}` or a batch as `{messages: [...]}`, up to 1000), `GET /transactions?month=YYYY-MM&category=`, `POST /transactions/{id}/category`, `GET /alerts`, `GET /summary/monthly`, `DELETE /data`.

Decisions:
- A message is identified by its client `id` if given, otherwise by a hash of its masked text and `received_at`. Importing the same message again is a no-op (`already_imported`). Two payments with identical text need different `received_at` values or ids, or the second is taken for a re-import.
- A transaction's id is the id of the message that first produced it. A later message for the same payment (a bank SMS and an app notification) is stored as `merged` and fills the gaps of the existing transaction. A category the user set is kept; the merge re-categorizes only if it learned the merchant.
- Times are stored naive. An aware `received_at` is converted to UTC first; a naive one is kept as sent, so send one consistent form or dedup by time will miss.
- Privacy: only the masked body is stored; raw bodies are in memory for one call and never logged; responses never repeat a body. `DELETE /data` empties all three tables, forgets corrections held in memory, deletes the LLM reply cache, and on SQLite runs `VACUUM` with `secure_delete` on. A test checks the database file for leftover text.
- No accounts: one database is one user. Anyone who can reach the server can read or delete everything, so bind it to localhost.
- One lock in `Tracker` makes every call atomic, because the API serves requests on several threads.

### What was and was not run
Everything in `pipeline.py` runs in the test suite against `MemoryStore` (`tests/test_pipeline.py`). `SqlStore` and the FastAPI app were NOT RUN: sqlalchemy and fastapi are not installed on the machine this was written on, and packages cannot be installed there. The contract tests (`tests/test_store.py`) and the API integration tests (`tests/test_api.py`, on a temporary database) are written and skip there. Starting the server there fails at `import fastapi`, so `/docs` was never loaded.

## Dashboard

Code: `dashboard/app.py` (Streamlit, drawn by `main()`), `dashboard/frames.py` (pandas shaping, no streamlit). Run: `make dash`, which is `streamlit run dashboard/app.py`.

It uses the same `Tracker` as the API, in the Streamlit process, on the database in `TRACKER_DB_URL`. It does not call the API. Sections, top to bottom: add messages (paste, or a .txt upload; one message per line, or blank-line separated), monthly spending by category (stacked bar chart and a totals table), transactions (month and category filters, a table where only the category column is editable, a Save button), alerts (flagged transactions and flagged weeks), delete everything (behind a checkbox).

Decisions:
- Corrections are applied by a Save button, not on every edit, so one rerun does not write half-finished edits. Saving calls `Tracker.set_category`, so it teaches the lookup exactly as the API does. Setting a row to Uncategorized is refused with a message.
- Import results show counts and the reasons messages were not understood. Message text is never echoed back.
- Importing the module defines functions only and calls nothing; the Tracker is built when the page runs. A test reads the file's syntax tree to check this.
- Uploads are limited to 2 MB, messages to 2000 characters, as in the API.

Not verified: streamlit is not installed on the machine this was written on, so the app has never been started and real Streamlit has never accepted these calls. The tests use a fake `streamlit` that records calls; they check the app's own wiring (which Tracker calls happen, that every section renders, that Save writes corrections), not Streamlit's API. Possible first-run problems: the `st.data_editor` column config, `st.rerun`, and the index of the table returned by the editor.

## Evaluation

Code: `scripts/evaluate.py`, `scripts/render_results.py`. Output: `results/results.json`, `results/failures.csv`, the table in the README between the results markers (`make eval`).

- Scored on the test split only. The train split seeds the merchant lookup, the correction split only simulates user corrections, and nothing is tuned on test.
- Every figure is a cell `{correct, n, value, status}`; a slice with no rows says `n=0, not measured` and is never dropped. Real-source rows are always listed and are n=0 because no real labeled messages exist.
- Extraction is scored per field and overall (all five fields right), by source, and by mode: regex only, LLM only, hybrid. LLM modes say `not run (LLM not configured)` when LLM_BASE_URL or LLM_MODEL is unset. Cost is computed only with both price variables set and token counts reported. A rerun that reads replies from the cache reports latency and cost as not measured.
- Categories: lookup seeded from the train split only; "before" scores the test split; the correction split then fixes each wrong merchant once, as a user would; "after" scores the same test split. The tier that resolved each transaction is counted.
- Anomaly figures come from the separate synthetic injection history (Phase 6), not from the test split.
- `render_results.py` reads the json and replaces only the text between the markers. A test checks the rest of the README is byte for byte unchanged and that every number in the table appears in the json.

What the first run says (75 synthetic test rows, LLM not configured): regex only reads 68 of 75 and is right on all 68. The 7 misses are the formats marked uncovered in the generator, so this is by construction, not a finding. The LLM rows are not run, so the regex vs LLM vs hybrid comparison, the headline result, is not available yet. The categorizer scores 73 of 75 before and 75 of 75 after one simulated correction; only 2 test rows had a merchant missing from the train seed, so that gap is two rows.

## Failure cases

From `results/failures.csv`, written by `scripts/evaluate.py` on the 75 synthetic test messages with no LLM configured. There are 9 rows: 7 extraction failures in regex-only mode and 2 category failures before corrections (none after).

| Messages | What happened | Why |
|---|---|---|
| 3 HDFC card messages in USD with an INR equivalent (`syn-0025`, `syn-0110`, `syn-0215`) | no parser matched, so every field is wrong | no regex for the foreign-currency card format; the amount to keep is the INR equivalent |
| 2 Yes Bank card messages (`syn-0097`, `syn-0216`) | no parser matched | no Yes Bank parser |
| 1 Kotak UPI message (`syn-0034`) | no parser matched | no Kotak parser |
| 1 PNB UPI message (`syn-0183`) | no parser matched | no PNB parser |
| 2 Spotify rows (`syn-0076`, `syn-0097`) | category came out Uncategorized before corrections | Spotify does not appear in the train split, so the train-seeded lookup does not know it; the embedding tier did not run and the LLM tier is off |

What this does and does not tell you:
- All 7 extraction failures are templates the generator deliberately writes for formats the parsers do not cover. They are the coverage gap by construction, not a surprise. Among the 68 messages a parser did handle, no field was wrong, which is also by construction because the parsers and the generator share assumptions.
- The LLM fallback is the intended fix for all 7. Whether it fixes them was not measured, because no LLM was configured.
- The Spotify failures are fixed by one correction (the report shows the simulated user making it, and the after-corrections figure) or by a working tier 2 or tier 3.
- A real inbox will fail in ways this file cannot show. The failures that matter most are probably formats no one has seen and merchants outside the word list.

Failures found while building, from the tests rather than the evaluation:
- A PhonePe notification without `Txn ID` was not parsed; the pattern now treats it as optional.
- Kotak writes `AC 5010012345678`; `AC` was not a masking keyword, so the full number would have reached the LLM. Found by a test that checks what is sent, fixed, and the keyword list extended.
- A merchant that was only a phone number would have been sent to the LLM as `<PHONE>`. The categorizer now treats any name made only of mask tokens as a masked counterparty.
- `kroger@icici` is masked as a person because Kroger is not in the merchant word list, so it categorizes as Transfers. This is the safe direction and is a known limit of the heuristic.
- The weekly anomaly rule flagged 40 weeks on a history with no injected anomalies at the default factor of 3. The default was not changed after seeing this; the sensitivity table is in the Anomaly detection section.

## Privacy

What is stored: masked message text and parsed fields. Raw bodies live in memory for one call and are never logged or written. `DELETE /data` empties every table, forgets corrections held in memory, deletes the LLM reply cache and vacuums SQLite with `secure_delete` on; a test checks the database file for leftover text.

What can leave the machine: only when `LLM_BASE_URL` and `LLM_MODEL` are both set, (a) the masked text of messages no parser read and (b) a single masked merchant name for tier 3. Masked people and missing merchants are never sent. Prompts are fixed instruction text plus that data; replies are cached on disk keyed by a hash of the masked message and hold only the reply text and token counts.

Known gaps, listed so nobody assumes more protection than exists: names in free text are not masked; `91XXXXXXXXXX` without a separator is not masked (it looks like a 12-digit reference); an account number with no keyword before it is not masked; a business UPI ID outside the word list is masked as a person. The word list is shared by the masker and the generator, so synthetic merchants are always recognized and real ones may not be.

Other: the embedding model runs locally; Streamlit usage statistics are off in `.streamlit/config.toml`; the API has no authentication and should stay on localhost; real data files and `.env` are git-ignored and `scripts/run_all.sh` fails if any is tracked. The user-facing version is in the README.
