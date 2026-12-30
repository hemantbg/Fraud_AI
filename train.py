import json

import joblib
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from detector import ROOT, call_model, fit, predict


def read(name):
    return [
        json.loads(line)
        for line in (ROOT / "data" / (name + ".jsonl"))
        .read_text(encoding="utf8")
        .splitlines()
    ]


def metrics(y, pred):
    return dict(
        n=len(y),
        matrix_tn_fp_fn_tp=confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist(),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
    )


def train():
    calls = read("calls")
    y = [r["label"] for r in calls]
    # Use text similarity only to keep close calls together, never as model input.
    texts = [
        " ".join(t["text"] for t in r["turns"] if t["speaker"] == "caller")
        for r in calls
    ]
    X = TfidfVectorizer().fit_transform(texts)
    _, groups = connected_components((X @ X.T) > 0.72, directed=False)
    truth, pred, delays = [], [], []
    for train, test in StratifiedGroupKFold(4, shuffle=True, random_state=42).split(
        texts, y, groups
    ):
        m = call_model([calls[i] for i in train])
        for i in test:
            r = calls[i]
            a = predict(m, r["turns"])
            truth.append(y[i])
            pred.append(int(a["is_fraud"] is True))
            if y[i] and a["first_alert_turn"]:
                delays.append(a["first_alert_turn"] - r["first"])
    report = {
        "calls_grouped_4fold": metrics(truth, pred),
        "detected_call_delays_in_turns": delays,
    }
    joblib.dump(call_model(calls), ROOT / "calls.joblib")
    rows = read("messages")
    tr, te = train_test_split(
        rows, test_size=0.2, stratify=[r["label"] for r in rows], random_state=42
    )

    def train_sms(rs):
        return fit([r["text"] for r in rs], [r["label"] for r in rs])

    m = train_sms(tr)
    preds = [
        int(predict(m, [{"speaker": "caller", "text": r["text"]}])["is_fraud"] is True)
        for r in te
    ]
    report["short_message_holdout"] = metrics([r["label"] for r in te], preds)
    joblib.dump(train_sms(rows), ROOT / "messages.joblib")
    print(json.dumps(report, indent=2))
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
