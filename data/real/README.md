# Real SMS collection

Real messages from team members and family, collected with the sender's permission.

1. Copy `collection_template.csv` to `raw_collection.csv` and fill it in. **`raw_collection.csv` stays on your own machine and is never committed** (it is listed in `.gitignore`).
2. Run `python -m scripts.anonymize_sms`. It writes `real_messages.csv` with phone numbers, links, card endings, codes, IBANs, e-mails and long numbers masked, and fills `domain` before the link is masked.
3. Open `real_messages.csv` and read every row. Names, addresses and anything personal that the script cannot find must be removed by hand. Rows with text in the `check` column need extra care.
4. Commit only `real_messages.csv` (and clear the `check` column once you have checked a row).
