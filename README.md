# Saudi SMS Triage

A local Arabic app that classifies bank, delivery and government SMS messages as scam, legitimate or needs verification. It uses Qwen3-0.6B with a LoRA adapter and a rule-based layer that checks the text for scam signals.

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

Open the local address that Streamlit prints. If the base model files are somewhere else, set `SAUDI_SMS_BASE_MODEL` to that folder. By default the app reads the LoRA adapter from `artifacts/qwen3-0.6b-lora-augmented`; change it with `SAUDI_SMS_ADAPTER`. The weights must be downloaded once; after that the app runs from local files only.

The interface is in Arabic and runs right to left. You can optionally enter the organisation named in the message and the sender ID shown on the phone. The system compares the link domain and the sender ID with a local reference list and describes the strength of the evidence in words. Link checking stays local: it looks only at the domain name and does not follow redirects. A matching domain or sender ID does not prove who sent the message.

The app shows "possible scam" (احتيال محتمل) when the text clearly asks the user to share sensitive data, or when the model labels the message as scam and no signal calls for further checking. A link that does not match or is unknown, on its own, leads to "needs verification" (يحتاج تحقق).

## Results and verification

- [LoRA adapter and model card on Hugging Face](https://huggingface.co/NLPSMS/qwen3-0.6b-saudi-sms-lora)
- [Golden test and its documentation](data/golden/README.md)
- [Development and training data](data/development/README.md)
- [Dataset card with sources and licences](data/DATASET_CARD.md)
- [Comparison of the models and the full system](results/golden_report.md)
- [App check results](results/app_checks.json)
- [Demo plan and running the app on Windows](docs/final_demo.md)

Golden test results (150 synthetic messages, 75 legitimate and 75 scam):

| System | Correct | Macro-F1 | Scams found / 75 | False alarms |
|---|---:|---:|---:|---:|
| TF-IDF baseline | 110 | 0.729 | 46 | 11 |
| Qwen3-0.6B, untuned | 88 | 0.521 | 16 | 3 |
| Qwen3-0.6B + LoRA | 91 | 0.540 | 17 | 1 |
| Full system (LoRA + rules) | 116 | 0.769 | 42 | 1 |

In the full system, 3 further scam messages were sent to "needs verification". The rule layer was refined after we had seen the golden test results, so the full-system score is exploratory. The strength of the evidence is a description based on the system's rules; no numeric probability is measured. The golden test has no sender ID or organisation, so sender and domain matching was checked through the interface instead. [App policy results](results/golden_app_policy.json)

To re-run the interface check with the local adapter, run `python -m scripts.check_app` from the project root. It records the results of 14 inputs, including garbled text, links and injected instructions. 13 of the 14 were as expected. The one failure is a harmless message that contains an injected JSON answer; the model copied it and the app returned "scam".

The reference file for domains and senders has seven sender IDs that the team approved, taken from the sender names shown on messages received on a team member's phone. They are recorded under `approved_senders`, and `SBL` is kept as it appeared, under `SPL`. After the organisation is chosen, the app shows the match result as a supporting signal next to the text and domain checks; explicit signals such as a request for the card number still cause a warning. [Project reference list](config/saudi_sms_references.json)

The newer domains come from the developer sites listed for the Riyad Bank and Saudi National Bank apps and from the Aramex site for Saudi Arabia. They are references for domains only. [Riyad Bank](https://apps.apple.com/sa/app/riyad-business/id6472153862) · [SNB](https://apps.apple.com/sa/app/snb-mobile/id1593644558) · [Aramex](https://www.aramex.com/sa/en)

### Test run from a fresh clone

We tested the interface from a fresh clone from GitHub on Linux, using the installed environment and local model files, on the CPU with four threads. The first analysis took 4.20 seconds and the next two took 3.11 and 3.42 seconds through Streamlit AppTest. Peak process memory was 1,948 MiB. The sample is three short messages and does not measure Windows or a phone.

## Team

| Member | Role |
|---|---|
| Saleh Alenezi | Problem presentation, app demo and verification cases |
| Saud Alfayez | Data sources, labelling, template grouping and golden test separation |
| Yousef Alenezi | Qwen3-0.6B, LoRA training, adapter and model card |
| Muhannad Alqahtani | Comparisons, error analysis, app checks and limits |
