These messages are illustrative. They were written by hand from knowledge of typical Indian bank and UPI SMS formats and have not been verified against real SMS. The labels (amount, date, merchant, category) are what a correct parser should produce, written by the same person who wrote the messages.

- `samples.csv` uses the labeled format (see `src/tracker/schema.py`), with `source=synthetic` and an empty `split`. The samples are for parser unit tests and are never part of train, correction or test.
- Messages are already masked (`<UPI_PERSON>`, `<PHONE>`), because the pipeline masks before it parses.
- A person counterparty has merchant `<UPI_PERSON>` and an empty category: unknown, not an error.
- Awkward cases on purpose: missing reference, lakh grouping (1,25,000.50 and 12,50,000.00), `Rs` without a dot, `INR`, the rupee sign, `credited` / `received` / `sent` / `paid` wording, a balance figure next to the amount, an account with three digits (ICICI), the ambiguous date 05-11-26 (5 November), and month-name dates (11Nov26, 11-Nov-26, 11 Nov 2026).
