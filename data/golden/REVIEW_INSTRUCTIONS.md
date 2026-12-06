# Second reviewer instructions

You are the second reviewer. Do not open `golden_test.csv`, `train_augmented.csv` or `validation.csv`, and do not ask who wrote or labelled the messages.

There are three sheets (the first one you may already have finished):

1. `data/golden/review_sheet.csv` – 50 golden-test messages.
2. `data/golden/review_sheet_rest.csv` – the other 100 golden-test messages. Both messages of a pair appear, so judge each one on its own.
3. `data/development/review_sheet_dev.csv` – 97 training and validation messages.

For each message write `scam` or `legitimate` in the `reviewer_label` column. Use only those two words.

- Label `scam` if a customer who followed the message would likely lose money, data or account access.
- Label `legitimate` if the message is a real notice, reminder, code or warning from the service.
- Judge the message as written. Work alone and do not discuss labels with the others before you finish.

When all three files are filled, run from the project root:

```
python -m scripts.cohens_kappa data/golden/review_sheet.csv data/golden/review_sheet_rest.csv data/development/review_sheet_dev.csv
```

This writes `results/golden_review_agreement.json` (150 golden messages) and `results/development_review_agreement.json` (97 training and validation messages).

The reviewer must be a team member who did not write or approve the labels (not Saud Alfayez).
