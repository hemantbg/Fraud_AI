from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from detector import ROOT, joblib, predict


class Turn(BaseModel):
    speaker: Literal["caller", "customer"]
    text: str = Field(min_length=1, max_length=4000, pattern=r"\S")


class Event(BaseModel):
    channel: Literal["call", "sms"] = "call"
    turns: list[Turn] = Field(min_length=1, max_length=150)


app = FastAPI(title="CallCheck • Tool A")
models = {k: joblib.load(ROOT / (k + ".joblib")) for k in ["calls", "messages"]}


@app.post("/score")
def score(event: Event):
    key = "messages" if event.channel == "sms" else "calls"
    result = predict(models[key], [t.model_dump() for t in event.turns])
    result["channel"] = event.channel
    return result
