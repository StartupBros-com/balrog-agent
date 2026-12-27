"""Model calls: one prompt in, one answer out, every call metered.

The meter is a file shared by all worker processes. A call is refused once the
recorded spend reaches HOV_SPEND_CAP dollars, so a runaway episode cannot drain
the account. Calls already under way when the cap is reached still finish, so
the total can pass it by one call per worker.

Keys come from the environment: OPENAI_API_KEY for gpt models, XAI_API_KEY for
grok models, GEMINI_API_KEY for gemini models. OPENAI_BASE_URL and XAI_BASE_URL
point the first two at another server that speaks the same API.

This is the one file of the agent that differs from what played our entries
(the run script, final.sh, differs too). They reached the same models another
way: GPT-6.3 Astra on a ChatGPT subscription, Grok 4.6 on Azure. The text sent
to the model is the same.
"""
import fcntl
import http.client
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

# dollars per million tokens: input, output, cached input (vendor pages, 2026-12-25; prompts here stay far below the
# length where the higher prices start). Add a line to play another model.
PRICES = {
    "gpt-6.3-astra": (8.0, 40.0, 0.40),
    "gpt-6-astra": (10.0, 50.0, 1.0),
    "gpt-6.2-sol": (2.0, 10.0, 0.10),
    "grok-4.6": (2.0, 6.0, 0.50),
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
}


class ModelUnavailable(RuntimeError):
    """The model could not be reached. The episode must fail, not play on without it."""


class SpendCapReached(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    usd: float
    refused: bool = False
    cached_tokens: int = 0


def _meter_path():
    return os.environ.get("HOV_SPEND_FILE", os.path.expanduser("~/hov_spend.json"))


def spend(add=0.0, model=None, lost=False):
    """Add to the shared meter and return the total the cap is held against.

    `lost` is a call that got no answer. The vendor may still bill it, so its
    largest possible cost counts towards the cap, apart from the known spend.
    """
    path = _meter_path()
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o644), "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        raw = f.read()
        try:
            data = json.loads(raw) if raw else {"usd": 0.0, "calls": 0, "by_model": {}}
            total = data["usd"] + data.get("usd_lost", 0.0)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise SpendCapReached(f"the spend meter {path} cannot be read, so the cap cannot be held: {e!r}")
        if model is not None:
            if lost:
                data["usd_lost"] = data.get("usd_lost", 0.0) + add
                data["calls_lost"] = data.get("calls_lost", 0) + 1
            else:
                data["usd"] += add
                data["calls"] += 1
                data["by_model"][model] = data["by_model"].get(model, 0.0) + add
            total += add
            # one write over the old text, then cut the rest: a process killed here never leaves an empty meter
            f.seek(0)
            f.write(json.dumps(data))
            f.flush()
            f.truncate()
        return total


def answered():
    """How many calls got an answer, by the shared meter."""
    with open(_meter_path()) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        raw = f.read()
    return json.loads(raw)["calls"] if raw else 0


def _key(name):
    """A key without stray line endings: an invalid header would print the whole key into the run's log."""
    key = "".join(os.environ.get(name, "").split())
    if not key:
        raise ModelUnavailable(f"{name} is not set")
    if not (key.isascii() and key.isprintable()):
        raise ModelUnavailable(f"{name} holds a character that cannot be in a key")
    return key


def _url(name, default):
    return (os.environ.get(name, "").strip() or default).rstrip("/")


def as_messages(prompt):
    return [("user", prompt)] if isinstance(prompt, str) else prompt


class Model:
    """One hosted model. A subclass knows its address, its request and its answer."""

    def __init__(self, model, thinking="low", max_tokens=8192, timeout=180):
        if model not in PRICES:  # it fails here, before any call is paid for
            raise ModelUnavailable(f"no price for {model} in PRICES (hov_agent/llm.py), so the spend cap could not be held")
        self.price = PRICES[model]
        self.model, self.thinking, self.max_tokens, self.timeout = model, thinking, max_tokens, timeout
        self.cap = float(os.environ.get("HOV_SPEND_CAP", "5"))
        # An outage is waited out: an episode that fails is left out of BALROG's average.
        self.patience = float(os.environ.get("HOV_PATIENCE", "1200"))

    def request(self, prompt):
        """(url, headers, body). A prompt is one text that asks for JSON, or the stock agent's messages, [(role, text), ...], as BALROG built them."""
        raise NotImplementedError

    def read(self, answer):
        """(text, input tokens, cached input tokens, output tokens)"""
        raise NotImplementedError

    def ask(self, prompt):
        if spend() >= self.cap:
            raise SpendCapReached(f"spend cap of ${self.cap:.2f} reached")
        url, headers, body = self.request(prompt)
        start, attempt, last = time.time(), 0, None
        while attempt == 0 or time.time() - start < self.patience:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={**headers, "content-type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    text, tin, cached, tout = self.read(json.load(r))
                pin, pout, pcache = self.price
                usd = ((tin - cached) * pin + cached * pcache + tout * pout) / 1e6
                spend(usd, self.model)
                return Reply(text, tin, tout, usd, cached_tokens=cached)
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {' '.join(e.read().decode(errors='replace').split())[:1500]}"
                if e.code in (400, 413, 422):
                    # A wrong key or setting can come back as a 400 too: then no call gets through, and playing on would be playing without the model.
                    if re.search(r"api.?key", last, re.I) or not answered():
                        raise ModelUnavailable(f"refused before any call was answered, or for its key: {last}")
                    # This one prompt was refused (a content filter, say). It counts as an answer with no plan.
                    return Reply(f"(refused: {last[:300]})", 0, 0, 0.0, refused=True)
                if e.code in (401, 403, 404) or "insufficient_quota" in last:  # waiting will not help
                    raise ModelUnavailable(last)
            except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError, AttributeError) as e:
                # no connection, a cut-off or garbled answer, or one that does not have the shape `read` expects
                last = repr(e)
                if not isinstance(e, urllib.error.URLError):  # that one never reached the vendor
                    spend((len(json.dumps(body)) * self.price[0] + self.max_tokens * self.price[1]) / 1e6, self.model, lost=True)
            time.sleep(min(60, 2**attempt) * (0.5 + random.random()))
            attempt += 1
        raise ModelUnavailable(f"no answer in {self.patience:.0f} s, {attempt} attempts: {last}")


class Gemini(Model):
    def request(self, prompt):
        body = {
            "contents": [{"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]} for role, text in as_messages(prompt)],
            "generationConfig": {
                "maxOutputTokens": self.max_tokens,
                "thinkingConfig": {"thinkingLevel": self.thinking},
            },
        }
        if isinstance(prompt, str):
            body["generationConfig"]["responseMimeType"] = "application/json"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        return url, {"x-goog-api-key": _key("GEMINI_API_KEY")}, body

    def read(self, r):
        u = r.get("usageMetadata", {})
        parts = ((r.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, u.get("promptTokenCount", 0), u.get("cachedContentTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)


class Chat(Model):
    """A model behind an OpenAI-style chat completions address, xAI's by default."""

    def request(self, prompt):
        body = {
            "model": self.model,
            "messages": [{"role": role, "content": text} for role, text in as_messages(prompt)],
            "max_completion_tokens": self.max_tokens,
            "reasoning_effort": self.thinking,
        }
        if isinstance(prompt, str):
            body["response_format"] = {"type": "json_object"}
        return _url("XAI_BASE_URL", "https://api.x.ai/v1") + "/chat/completions", {"authorization": "Bearer " + _key("XAI_API_KEY")}, body

    def read(self, r):
        u = r.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        text = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        # Grok can leave its reasoning out of completion_tokens, so the output is what the total has beyond the prompt
        tin = u.get("prompt_tokens", 0)
        return text, tin, cached, max(u.get("completion_tokens", 0), u.get("total_tokens", 0) - tin)


class OpenAI(Model):
    """An OpenAI model on the Responses API."""

    def __init__(self, model, thinking="low", timeout=900):
        super().__init__(model, thinking, timeout=timeout)

    def request(self, prompt):
        body = {
            "model": self.model,
            "input": [{"type": "message", "role": role, "content": [{"type": "output_text" if role == "assistant" else "input_text", "text": text}]} for role, text in as_messages(prompt)],
            "reasoning": {"effort": self.thinking},
            "store": False,
            "stream": False,
        }
        if isinstance(prompt, str):
            body["instructions"] = "Answer with one JSON object and nothing else."
        return _url("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/responses", {"authorization": "Bearer " + _key("OPENAI_API_KEY")}, body

    def read(self, r):
        if r.get("status") not in ("completed", "incomplete"):
            raise LookupError(f"answer with status {r.get('status')}: {str(r.get('error'))[:300]}")
        # the API may name the dated version of the model that was asked for
        if not re.fullmatch(re.escape(self.model) + r"(-\d{4}-\d{2}-\d{2})?", str(r.get("model"))):
            raise ModelUnavailable(f"asked for {self.model}, {r.get('model')} answered")
        text = "".join(c.get("text", "") for item in r["output"] if item.get("type") == "message" for c in item["content"])
        u = r["usage"]
        return text, u["input_tokens"], (u.get("input_tokens_details") or {}).get("cached_tokens") or 0, u["output_tokens"]


def make_model(model, thinking="low"):
    kind = Gemini if model.startswith("gemini") else Chat if model.startswith("grok") else OpenAI
    return kind(model, thinking)
