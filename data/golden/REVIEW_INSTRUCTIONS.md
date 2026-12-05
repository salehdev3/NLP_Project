# Second reviewer instructions

You are the second reviewer for the golden test. Do not open `golden_test.csv` or ask who wrote the messages.

1. Open `review_sheet.csv` (50 messages, no reference labels).
2. For each message write `scam` or `legitimate` in the `reviewer_label` column. Use only those two words.
3. Label `scam` if a customer who followed the message would likely lose money, data or account access. Label `legitimate` if the message is a real notice, reminder, code or warning from the service.
4. Judge the message as written. Work alone and do not discuss labels with the others before you finish.
5. Send the filled file back. The agreement is computed with `python -m scripts.cohens_kappa data/golden/review_sheet.csv`.

The reviewer must be a team member who did not write or approve the golden test (not Saud Alfayez).
