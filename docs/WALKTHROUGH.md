# Walkthrough

One message, start to finish, in plain words. The outputs below were captured by running the real code. Numbers are from `results/results.json`, which is synthetic data, so they are optimistic.

## The message

```
Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank
```

## File by file

1. `src/tracker/pipeline.py` (`Tracker.ingest`). The front door. It calls the steps below in order and holds a lock so two requests cannot write at once.

2. `src/tracker/masking.py` (`mask`). Runs first, before anything is stored or sent anywhere. It replaces phone numbers with `<PHONE>`, shortens account numbers to `XX1234`, and replaces a person's UPI handle with `<UPI_PERSON>`. This message comes out unchanged: the account is already `XX1234`, and `swiggy` is a known merchant, so the handle stays.

3. `src/tracker/parsers/` (`parse_message`). Tries each bank's regex parser until one matches. The `hdfc` parser matches and returns: amount 450.00, debit, date 2026-11-11, raw merchant `swiggy@icici`, UPI ref `631234567890`, account `1234`. Dates are read as day then month only, so `05-11-26` is 5 November, and a test enforces it. Amounts are `Decimal`, never float.

4. `src/tracker/normalize.py` (`clean_merchant`, `normalize_merchant`). Turns `swiggy@icici` into `Swiggy` using the alias table `data/merchants.csv`. `PAYTM*SWIGGY*ORD123` also becomes `Swiggy`.

5. `src/tracker/llm_fallback.py`. Only used when no regex parser matches and the LLM is configured. It sends the masked text, and the reply is checked against the message: an amount or reference that does not appear in the text is rejected, not repaired. With no LLM configured, an unmatched message is reported as unparsed.

6. `src/tracker/dedup.py` (`find_duplicate`). Checks whether this payment is already stored. Rule 1: same UPI ref. Rule 2: same amount, direction and merchant, from a different source, within 15 minutes. If a PhonePe notification for the same payment arrives later ("Paid ₹450.00 to SWIGGY ... UPI Ref 631234567890"), it is merged into the same transaction instead of counted twice. I saw exactly that: `created`, then `merged upi_ref`.

7. `src/tracker/categorize.py` (`Categorizer.categorize`). Three tiers. Tier 1: your corrections, then the merchant table, then keyword rules. Swiggy is in the table, so: Food, tier 1, confidence 1.0. Tier 2 compares embeddings, but only if an embedder and a threshold exist; here it reports "not run". Tier 3 asks an LLM, sending only the masked merchant name, and only if configured. A masked person goes straight to Transfers and never reaches the LLM.

8. `src/tracker/anomaly.py`. Looks at the stored history (only earlier transactions) and flags a category outlier, a large first payment to a new merchant, or a heavy week.

9. `src/tracker/store.py` and `db.py` (`MemoryStore`, `SqlStore`). Save the transaction. Amounts are stored as integer paise. `DELETE /data` really removes rows and vacuums the file.

10. `src/tracker/corrections.py`. When you change a category, a correction row is saved and the merchant is added to the lookup, so the next Swiggy is tier 1 from your own answer.

11. `src/tracker/api.py` and `dashboard/app.py`. FastAPI endpoints and a Streamlit page. Both are thin: they call `Tracker` and show what it returns.

12. `scripts/evaluate.py` and `scripts/render_results.py`. Measure everything on the held-out test split and write the README results table. No number is typed by hand.

## Ten interview questions

**1. Why regex first, and not just an LLM?**
Bank SMS formats are fixed templates. Regex is free, instant (about 0.06 ms per message here) and gives the same answer every time. The LLM is only a fallback for formats I have not seen. I have not measured the LLM side: it was never run against a real model.

**2. How do you know it works?**
Tests, plus an evaluation on a test split I never tuned on. On 75 synthetic test messages the regex parsers got all five fields right on 68 (7 failures, listed in `results/failures.csv`). Synthetic data was written by me with the same templates, so real-world accuracy is likely lower. I have no real labeled messages, so those rows say n=0.

**3. What if the LLM invents a value?**
Every value it returns is checked against the message text. A number that is not in the text is rejected and the message is left unparsed, not repaired. This is tested with a fake client. A real model has not been tried.

**4. How is privacy protected?**
Masking happens before storage and before any external call. Raw bodies are never logged. Tier 3 sends only a masked merchant name. `DELETE /data` really deletes. Limits I know about: masking depends on formats I have seen, and a bank that writes account numbers in an odd way could leak.

**5. How are duplicates handled?**
Two rules: same UPI ref, or same amount, direction and merchant from different sources within 15 minutes. A 300-case randomized test checks that the one-at-a-time check agrees with the batch version. Two identical payments with no timestamp can look like one, which I list as a limitation.

**6. How does the categorizer learn?**
From corrections. A correction is stored and becomes a tier 1 lookup. On the held-out split, accuracy went from 73/75 (97.3%) before corrections to 75/75 after, but only one correction was needed, and tier 1 is right by construction on synthetic data because the table was copied from the generator's merchant list.

**7. How was the tier 2 threshold chosen?**
On the train split only, for a given embedding model, by `scripts/choose_threshold.py`. MiniLM is not installed here, so tier 2 is "not run". The file in the repo was made with a character n-gram stand-in, which measures spelling, not meaning, and is never used automatically.

**8. Why is 05-11-26 the 5th of November?**
Indian messages are day first. I accept DD-MM only and never guess month-first, because guessing silently gives wrong dates. A required test covers this.

**9. How do you evaluate anomalies without ground truth?**
I inject spikes (3x to 10x) into synthetic history with a fixed seed and see how many are caught. Precision 87.0% (20/23), recall 50.0% (20/40). The weekly rule is noisy: it flagged 40 clean weeks. This says nothing about real spending.

**10. What is unverified, and what comes next?**
Never run here: the SQL store, the API and the dashboard (packages not installable in my environment), the LLM path, MiniLM and the fuzzy lookup. Next: run those on a real machine, collect real masked messages, measure LLM vs regex, and try a per-merchant anomaly baseline.
