# CallCheck — Conversation Tool A

Local English transcript and short-message screening prototype. The ZIP contains prepared datasets, fitted models and retraining code. This implements the trained path in the available v1 design. Audio recognition, LLM annotation, a trained subtype classifier, payment/account tools and customer timelines are outside this first step.

## Run on Windows in PowerShell from the extracted CallCheck folder

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe detector.py --file example.json
    .\.venv\Scripts\python.exe detector.py --caller "Never share your OTP."
    .\.venv\Scripts\python.exe detector.py --sms "Your delivery is scheduled tomorrow."
    .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000

On Linux or macOS use python3.12 -m venv .venv then source .venv/bin/activate and substitute python for the Windows executable. Use only trusted joblib files. To rebuild locally before prediction run train.py.

Visit http://127.0.0.1:8000/docs and POST /score with the full example.json object. For SMS add "channel":"sms" and use a single caller turn. On a call send the growing conversation after each turn. The server is stateless. The caller is the party being screened. Customer turns supply turn numbers only. Use redacted inputs. The demo has no authentication or production privacy controls.

## Files and order

1. prepare.py downloads Kaggle archives with curl if missing, verifies snapshot hashes and writes data/*.jsonl. The prepared files are included, so this step is optional. If the archive changes, inspect the new dataset before revising the hash. Neither a Kaggle token nor raw archives are needed for training from the included files.
2. train.py groups whole calls, builds growing prefixes and trains word and character TF-IDF plus signal tokens and logistic regression. Each call has equal total prefix weight before class balancing. supplemental.json contains 20 authored examples added only to training. The short-message model is separate. Evaluation precedes refitting on all retained data. Restart API after training.
3. detector.py handles caller-only signals and per-turn inference. The first score at least 0.80 or a direct secret/remote access rule triggers suspected_fraud. Otherwise a peak of at least 0.50 or missing caller text yields review (null). Lower scores yield no_alert (false). Flags persist across the submitted transcript. Rules may fire even at low scores. Scores are uncalibrated. A no-alert result cannot establish legitimacy. Subtype hints and evidence use patterns only. The source lacks confirmed type labels. Model-only alerts may have no matched phrase.
4. Run python -m unittest for API tests and python challenge.py to inspect 10 independent examples. Run python train.py to reproduce metrics.json. Use Python 3.12 and the pinned dependencies. No holdout is a company gold dataset.

## Data provenance and limits

Kaggle listed both sources as CC0 at collection. Check original sources and company approval before operational use. Regex masking covers some numbers, URLs, emails and placeholders only. Names and other sensitive information may remain. Treat any links or contact details as untrusted.

- https://www.kaggle.com/datasets/mealss/call-transcripts-scam-determinations — BETTER30.csv, 650 rows, 65 distinct IDs. The early block below ID 27 includes repeated steps, mixed speakers and unclear labels. We excluded it and the potential-only ID 29. Retained 34 scam and 7 legitimate calls. First explicit scam row serves as a proxy alert turn. Speaker roles are inferred by alternating turns starting with the recipient. This is an assumption. All 34 first scam labels occur at turn 2. The source lacks reliable independent onset labels. No CONTEXT, LABEL or annotation fields enter model features.
- https://www.kaggle.com/datasets/narayanyadav/fraud-call-india-dataset — fraud_call.file, 5,927 labeled lines. Despite its name the data includes SMS-style content. Normalizing, deduplicating and removing conflicts leaves 575 fraud and 5,013 normal short texts. These labels may mix spam with fraud.

## Reading results

The four-fold call evaluation groups prefixes by conversation and links similar caller texts above 0.72 cosine similarity before folding. All 34 positives alerted and none of seven negatives alerted. Review counts as no automatic alert. The source is tiny, repetitive and strongly patterned. Do not infer general accuracy from this result. The message evaluation uses a stratified 20% holdout after exact deduplication. Similar templates may still cross splits. Of 115 positives, 92 alerted. Four of 1,003 negatives alerted.

The separate challenge_results.txt shows 2 of 5 invented scams alerted and 3 routed to review. Four genuine examples got no alert and one went to review. No thresholds have been validated for live decisions. Before real use collect representative calls with verified speakers, include genuine look-alikes, label first actionable evidence independently and evaluate on untouched customer/time-separated gold data. Keep gold records out of all training inputs.
