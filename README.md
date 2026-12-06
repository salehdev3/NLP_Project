# Saudi SMS Triage

A local Arabic app that classifies bank, delivery and government SMS messages as scam, legitimate or needs verification, and shows a short reason. It uses Qwen3-0.6B with a LoRA adapter, a rule-based verification step, and an optional agent action that follows link redirects when the model is unsure.

## Running the app

Requires Python 3.12 and a CPU that can run bfloat16. The commands below are for Linux. For Windows, see [docs/final_demo.md](docs/final_demo.md). From the repository root, install the CPU build of PyTorch, then the other dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
hf download Qwen/Qwen3-0.6B --local-dir ../qwen3/hf-0.6b
python -m streamlit run app.py
```

Open the local address that Streamlit prints. If the base model files are somewhere else, set `SAUDI_SMS_BASE_MODEL` to that folder. By default the app reads the LoRA adapter from `artifacts/qwen3-0.6b-lora-augmented`; change it with `SAUDI_SMS_ADAPTER`. The weights (1.50 GB) must be downloaded once; after that the app runs from local files only.

The interface is in Arabic and runs right to left. You can optionally enter the organisation named in the message and the sender ID shown on the phone. The app compares the link domain and the sender ID with a local reference list and describes the strength of the evidence in words. A matching domain or sender ID does not prove who sent the message.

The app shows "possible scam" (احتيال محتمل) when the text clearly asks the user to share sensitive data, or when the model labels the message as scam and no signal calls for further checking. A link that does not match or is unknown, on its own, leads to "needs verification" (يحتاج تحقق).

## Verification agent

When the model's output is invalid or its confidence in its own label is below 0.75, the app adds a double-check step (`scripts/agent.py`). The agent follows each link (up to 3 links, 5 redirects) with a restricted HTTP client and compares the final host with the official domains of the chosen organisation. A final host that does not match changes the decision to "needs verification", or to "scam" if the model already said scam. Explicit text evidence, such as a request for a card number, is never overridden.

- **Off by default.** Link checks open network connections, so they run only when `SAUDI_SMS_AGENT_NETWORK=1` is set. The confidence threshold can be changed with `SAUDI_SMS_CONFIDENCE`.
- **Restrictions.** Only http and https, HEAD requests (GET without reading the body if HEAD is refused), no cookies, no JavaScript, a 5-second timeout, and hosts that resolve to private or local addresses are refused. This is not a full sandbox. For real isolation, run the app in a container without access to the local network.
- **Limits.** It was tested with unit tests and a local test server, and once in the app with a live link. It has not been evaluated on real scam links. The model's confidence is a weak trigger: it is high even when the model is wrong (`results/confidence_golden.json`, from `python -m scripts.record_confidence`). The 0.75 threshold is a design choice, not a tuned value.
- **Unit tests.** `python -m unittest tests.test_agent -v` (16 tests, no model or network needed).

## Results

Golden test (150 synthetic messages, 75 legitimate and 75 scam):

| System | Correct | Macro-F1 | Scams found / 75 | False alarms |
|---|---:|---:|---:|---:|
| TF-IDF baseline | 110 | 0.729 | 46 | 11 |
| Qwen3-0.6B, untuned | 88 | 0.521 | 16 | 3 |
| Qwen3-0.6B + LoRA | 91 | 0.540 | 17 | 1 |
| Full system (LoRA + rules) | 116 | 0.769 | 42 | 1 |

In the full system, 3 further scam messages were sent to "needs verification". These tables come from the Linux run; a re-run of the LoRA model on Windows gave 92/150. The rule layer was refined after we had seen the golden-test results, so the full-system score is exploratory. The agent cannot change any golden-test result, because none of the 150 messages contains a link, sender ID or domain.

Other checks:

- **Real-message check.** `data/real/real_messages.csv` has 45 real messages (22 scam, 23 legitimate) collected from the phones of team members and families and anonymised with `scripts/anonymize_sms.py`. They were not used for training or tuning. `python -m scripts.evaluate_real_check` gives: TF-IDF 37/45, LoRA 30/45, full system 11/45 (23/45 with text only, no organisation or sender). The full system flags 21 of 22 scams but also 17 of 23 legitimate messages, mainly because the sender and domain lists are small.
- **Sender and domain test set.** `data/agent_test/agent_test.csv` has 24 messages (12 legitimate, 12 scam) with an organisation, sender ID and link. `python -m scripts.evaluate_agent_set` scores the text, sender and domain checks with the model held at a neutral label: 10 of 12 scams flagged, 0 of 12 legitimate messages flagged (`results/agent_set_results.json`). The two misses have no link and spoof an approved sender ID. When no organisation is selected, legitimate messages with official links are also flagged, because the domain cannot be compared.
- **Second reviewer.** A second team member labelled all 150 golden messages without seeing the reference labels (`data/golden/review_sheet.csv` and `review_sheet_rest.csv`, instructions in `data/golden/REVIEW_INSTRUCTIONS.md`). Agreement with the reference labels is 146/150 (0.973) and Cohen's kappa is 0.947 (`python -m scripts.cohens_kappa data/golden/review_sheet.csv data/golden/review_sheet_rest.csv`). On the first 50 messages, which have one message per pair, kappa is 0.84. The training and validation labels have one reviewer.
- **App checks.** `python -m scripts.check_app` records the results of 14 inputs, including garbled text, links and injected instructions. 13 of the 14 are as expected. The one failure is a harmless message that contains an injected JSON answer; the model copied it and the app returned "scam" (`results/app_checks.json`).

## Files and documentation

- [LoRA adapter and model card on Hugging Face](https://huggingface.co/NLPSMS/qwen3-0.6b-saudi-sms-lora)
- [Golden test and its documentation](data/golden/README.md)
- [Development and training data](data/development/README.md)
- [Real messages: collection and anonymisation](data/real/README.md)
- [Dataset card with sources and licences](data/DATASET_CARD.md)
- [Comparison of the models and the full system](results/golden_report.md)
- [App policy results](results/golden_app_policy.json)
- [Demo plan and running the app on Windows](docs/final_demo.md)
- [Project reference list for domains and sender IDs](config/saudi_sms_references.json)

The reference list has seven sender IDs that the team approved, taken from the sender names shown on messages received on a team member's phone. They are recorded under `approved_senders`, and `SBL` is kept as it appeared, under `SPL`. Absher and Nafath have no approved sender IDs. The newer domains come from the developer sites listed for the Riyad Bank and Saudi National Bank apps and from the Aramex site for Saudi Arabia. They are references for domains only. [Riyad Bank](https://apps.apple.com/sa/app/riyad-business/id6472153862) · [SNB](https://apps.apple.com/sa/app/snb-mobile/id1593644558) · [Aramex](https://www.aramex.com/sa/en)

### Test run from a fresh clone

We tested the interface from a fresh clone from GitHub on Linux, using the installed environment and local model files, on the CPU with four threads. The first analysis took 4.20 seconds and the next two took 3.11 and 3.42 seconds through Streamlit AppTest. Peak process memory was 1,948 MiB. The sample is three short messages and does not measure Windows or a phone. The app check was also run on the Windows demo machine with the same outcome (13 of 14).

## Team

| Member | Role |
|---|---|
| Saleh Alenezi | Problem presentation, app demo and verification cases |
| Saud Alfayez | Data sources, labelling, template grouping and golden test separation |
| Yousef Alenezi | Qwen3-0.6B, LoRA training, adapter and model card |
| Muhannad Alqahtani | Comparisons, error analysis, app checks and limits |
