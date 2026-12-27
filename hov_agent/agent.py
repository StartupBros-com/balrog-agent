"""The agent: one loop for all six games.

The model reads the situation, the notes it left itself and what its last tools
did, then answers with a short plan of tool calls. Tools turn that plan into
single benchmark actions. The model is asked again when the plan ends, a tool
fails, or the game reports something the plan did not allow for.
"""
import json
import logging
import os
import re
import time
import traceback

from balrog.agents.base import BaseAgent
from balrog.client import LLMResponse

from .game import ToolFailed
from .games import make_game
from .llm import ModelUnavailable, SpendCapReached, make_model

ANSWER_FORMAT = """Answer with one JSON object and nothing else:
{"why": "<one or two sentences>", "notes": "<optional: replaces your notes to yourself>", "plan": [{"tool": "<name>", "args": {<arguments>}}]}
The plan runs in order. It stops early if a tool fails or something important changes, and you are asked again."""


def parse_answer(text):
    """The first JSON object in the answer, or None."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder(strict=False).raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class HovAgent(BaseAgent):
    MAX_ASKS_PER_STEP = 4
    LOG_KEEP = 14

    def __init__(self, client_factory, prompt_builder):
        super().__init__(client_factory, prompt_builder)
        self.model_id = self.client.model_id
        self.autopilot = os.environ.get("HOV_AUTOPILOT") == "1"
        self.llm = None if self.autopilot else make_model(self.model_id, os.environ.get("HOV_THINKING", "low"))
        self.trace_dir = os.environ.get("HOV_TRACE_DIR")
        self.reset()

    def reset(self):
        self.prompt_builder.reset()
        self.game = None
        self.running = None  # (label, generator)
        self.queue = []
        self.notes = ""
        self.log = []
        self.calls = 0
        self.bugs = 0
        self.usd = 0.0
        self._tin = self._tout = 0
        self._why = ""
        self._trace = None

    def act(self, obs, prev_action=None):
        text = obs["text"]["long_term_context"]
        short = obs["text"].get("short_term_context") or ""
        if self.game is None:
            self.game = make_game(self.prompt_builder.system_prompt)
            self._open_trace()
        self._tin = self._tout = 0
        self._why = ""
        self.game.steps += 1
        try:
            self.game.observe(text, short, prev_action)
            action = self._next_action()
        except (SpendCapReached, ModelUnavailable):
            raise
        except Exception as e:
            self._own_bug(e)
            action = self.game.fallback()
        return LLMResponse(self.model_id, action, None, self._tin, self._tout, self._why)

    def _own_bug(self, e, where="the loop"):
        """BALROG drops a crashed episode from the average, which would flatter us. So a bug of ours costs moves instead."""
        self.bugs += 1
        # eval.py sends this to the run's eval.log, where check_run.py counts it
        logging.error(f"hov_agent bug in {self.game.name}, {where}, step {self.game.steps}: {traceback.format_exc()[-1500:]}")
        self.log.append(f"{where}: broke on this input ({type(e).__name__}: {str(e)[:120]}). Try something else.")
        if self.running:
            self.running[1].close()
        self.running, self.queue = None, []

    def _next_action(self):
        asks = 0
        while True:
            forced = self.game.reflex()
            if forced:
                return forced
            if self.running:
                reason = self.game.interrupt()
                if reason:
                    self._end(f"stopped: {reason}", drop_queue=True)
                else:
                    try:
                        return next(self.running[1])
                    except StopIteration as e:
                        self._end(e.value or "done")
                    except ToolFailed as e:
                        self._end(f"failed: {e}", drop_queue=True)
                    except Exception as e:
                        self._own_bug(e, self.running[0])
            elif self.queue:
                self._begin(self.queue.pop(0))
            elif asks >= self.MAX_ASKS_PER_STEP:
                self.log.append("(no usable plan, took a default action)")
                return self.game.fallback()
            else:
                asks += 1
                self.queue = self._plan()

    def _begin(self, step):
        tool, args = step.get("tool"), step.get("args") or {}
        if not isinstance(args, dict):
            self.log.append(f"{tool}: failed: args must be an object of names and values")
            self.queue = []
            return
        label = f"{tool}({', '.join(f'{k}={v!r}' for k, v in args.items())})"
        try:
            self.running = (label, self.game.start(tool, args))
        except ToolFailed as e:
            self.log.append(f"{label}: failed: {e}")
            self.queue = []
        except Exception as e:
            self._own_bug(e, label)

    def _end(self, result, drop_queue=False):
        self.log.append(f"{self.running[0]}: {result}")
        self.running[1].close()
        self.running = None
        if drop_queue:
            self.queue = []

    def _plan(self):
        if self.autopilot:
            return list(self.game.autopilot())
        prompt = self.prompt()
        reply = self.llm.ask(prompt)
        self.calls += 1
        self.usd += reply.usd
        self._tin += reply.input_tokens
        self._tout += reply.output_tokens
        answer = parse_answer(reply.text)
        self._write_trace(prompt, reply, answer)
        if not answer or not isinstance(answer.get("plan"), list):
            self.log.append("(your last answer was not the JSON object asked for)")
            return []
        if isinstance(answer.get("notes"), str) and answer["notes"].strip():
            self.notes = answer["notes"].strip()[:4000]
        self._why = str(answer.get("why", ""))[:600]
        if self._why:
            self.log.append(f"You decided: {self._why}")
        return [s for s in answer["plan"] if isinstance(s, dict)][:12]

    def prompt(self):
        g = self.game
        parts = [
            g.instruction,
            "You do not type single actions. You play through these tools, which carry out many actions each:\n"
            + g.tool_help(),
            g.advice(),
            "Your notes to yourself:\n" + (self.notes or "(none yet)"),
            "What happened recently, oldest first:\n" + ("\n".join(self.log[-self.LOG_KEEP :]) or "(the game just started)"),
            "Now:\n" + g.situation(),
            ANSWER_FORMAT,
        ]
        return "\n\n".join(p for p in parts if p)

    # Traces are for reading our own games afterwards.
    def _open_trace(self):
        if self.trace_dir:
            os.makedirs(self.trace_dir, exist_ok=True)
            self._trace = os.path.join(self.trace_dir, f"{self.game.name}-{os.getpid()}-{time.time_ns()}.jsonl")

    def _write_trace(self, prompt, reply, answer):
        if self._trace:
            with open(self._trace, "a") as f:
                f.write(json.dumps({"step": self.game.steps, "prompt": prompt, "reply": reply.text, "ok": bool(answer), "usd": reply.usd, "in": reply.input_tokens, "out": reply.output_tokens}) + "\n")
