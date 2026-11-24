Labeled messages. Columns: `id, message, bank, amount, txn_type, date, merchant, upi_ref, category, source, split`.

- `synthetic.csv` is SYNTHETIC. It is made by `scripts/make_synthetic.py` from templates, with a fixed seed, and is not real bank data. Accuracy measured on it is optimistic: the generator and the parsers share the same assumptions, so real-message accuracy will be lower.
- `real.csv` (gitignored) is made by `scripts/mask_file.py` from your own messages, masked, with labels filled in by hand.
- Splits: `train` about 50%, `correction` about 25% (only for simulating user corrections), `test` about 25% (held out, evaluation only). Never mix them.
- `message` is stored already masked. A person counterparty has merchant `<UPI_PERSON>` and an empty category (unknown).
