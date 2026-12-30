"""Tool A. Each prefix uses only the other party's words seen so far."""

import json
import re

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from prepare import ROOT, clean

PATTERNS = {
    "OTP phishing": r"\b(?:read|give|tell|send|share|provide|confirm|repeat|forward|reveal)\b(?:\s+\w+){0,6}\s+(?:otp|verification code|security code|one[ -]time (?:password|code))\b",
    "Account takeover": r"\b(?:install|download|open)\b.{0,45}(?:anydesk|teamviewer|remote access)|\b(?:tell|send|give|share|provide)\b.{0,30}\b(?:password|pin|cvv)\b",
    "SIM swap / KYC": r"\b(?:kyc|sim card|sim swap)\b.{0,45}(?:expired|suspended|blocked|urgent)",
    "Refund scam": r"\brefund\b.{0,65}(?:fee|deposit|remote access)",
    "Impersonation": r"\b(?:police|government|federal|tax agency|bank)\b.{0,70}(?:arrest|blocked|warrant|urgent|frozen)",
    "Other": r"gift cards?|safe account|wire money|advance fee|claim your prize",
}
NEG = r"\b(?:never|do not|don't|will not|won't|shouldn't|must not|cannot|avoid)\b"


def signals(text):
    found = []
    for clause in re.split(r"[.!?;\n]", text.lower()):
        for kind, pattern in PATTERNS.items():
            for m in re.finditer(pattern, clause):
                if not re.search(NEG, clause[: m.start()]):
                    found.append((kind, m.group()))
    return found


def features(text):
    return (
        text
        + " "
        + " ".join("signal" + str(list(PATTERNS).index(k)) for k, _ in signals(text))
    )


def fit(texts, labels, weights=None):
    model = make_pipeline(
        FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
            ]
        ),
        LogisticRegression(
            C=4, max_iter=500, class_weight="balanced", solver="liblinear"
        ),
    )
    return model.fit(
        [features(x) for x in texts], labels, logisticregression__sample_weight=weights
    )


def prefixes(turns):
    other = []
    for i, t in enumerate(turns, 1):
        if t["speaker"] not in ("customer", "caller"):
            raise ValueError("Use caller or customer")
        if t["speaker"] == "caller":
            other.append(clean(t["text"]))
        yield i, "\n".join(other)


def call_model(rows):
    X, y, w = [], [], []
    for r in rows:
        items = [
            (i, x)
            for i, x in prefixes(r["turns"])
            if x and r["turns"][i - 1]["speaker"] == "caller"
        ]
        for i, x in items:
            X.append(x)
            y.append(int(bool(r["first"] and i >= r["first"])))
            w.append(5 / len(items))
    # Authored training examples kept separate from all Kaggle evaluation folds.
    for label, text in json.loads((ROOT / "supplemental.json").read_text()):
        X.append(clean(text))
        y.append(label)
        w.append(3)
    return fit(X, y, w)


def predict(model, turns, threshold=0.8):
    items = list(prefixes(turns))
    if not items:
        raise ValueError("Supply a conversation")
    probs = model.predict_proba([features(x) for _, x in items])[:, 1]
    history = []
    for (i, x), p in zip(items, probs):
        matches = signals(x)
        strong = any(k in ("OTP phishing", "Account takeover") for k, _ in matches)
        history.append(
            dict(
                turn=i,
                score=round(float(p), 4) if x else None,
                alert=bool(x and (p >= threshold or strong)),
                rule=strong,
            )
        )
    first = next((s for s in history if s["alert"]), None)
    peak = max((s["score"] for s in history if s["score"] is not None), default=None)
    status = (
        "suspected_fraud"
        if first
        else "review"
        if peak is None or peak >= 0.5
        else "no_alert"
    )
    at = first["turn"] if first else None
    matches = signals(items[at - 1][1]) if at else []
    matches.sort(key=lambda m: m[0] not in ("OTP phishing", "Account takeover"))
    return dict(
        tool="conversation",
        decision=status,
        is_fraud=True if first else None if status == "review" else False,
        first_alert_turn=at,
        peak_model_score=peak,
        trigger=("rule" if first["rule"] else "model") if first else None,
        fraud_type_hint=(matches[0][0] if matches else "Other") if first else None,
        evidence=matches[0][1] if matches else None,
        turn_scores=history,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str)
    group.add_argument("--caller")
    group.add_argument("--sms")
    args = p.parse_args()
    if args.file:
        with open(args.file, encoding="utf8") as f:
            turns = json.load(f)["turns"]
    else:
        turns = [dict(speaker="caller", text=args.caller or args.sms)]
    model = joblib.load(ROOT / ("messages.joblib" if args.sms else "calls.joblib"))
    result = predict(model, turns)
    if args.sms:
        result["tool"] = "message"
    print(json.dumps(result, indent=2))
