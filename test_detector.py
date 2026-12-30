import json
import unittest

from fastapi.testclient import TestClient

from api import app
from detector import ROOT, signals


class Checks(unittest.TestCase):
    client = TestClient(app)

    def test_late(self):
        obj = json.loads((ROOT / "example.json").read_text())
        r = self.client.post("/score", json=obj).json()
        self.assertEqual(r["first_alert_turn"], 3)
        self.assertEqual(r["trigger"], "rule")

    def test_warning(self):
        text = "Please do not share your OTP with anyone."
        self.assertFalse(signals(text))
        r = self.client.post(
            "/score", json={"turns": [{"speaker": "caller", "text": text}]}
        ).json()
        self.assertIsNone(r["first_alert_turn"])

    def test_customer(self):
        r = self.client.post(
            "/score",
            json={
                "turns": [{"speaker": "customer", "text": "She said give me your OTP"}]
            },
        ).json()
        self.assertIsNone(r["is_fraud"])

    def test_bad(self):
        self.assertEqual(
            self.client.post("/score", json={"turns": []}).status_code, 422
        )

    def test_sms(self):
        r = self.client.post(
            "/score",
            json={
                "channel": "sms",
                "turns": [{"speaker": "caller", "text": "Send your PIN now."}],
            },
        ).json()
        self.assertTrue(r["is_fraud"])
