"""BALROG's own stock agent (one model call per action, no tools) on our model client.

The prompt is what BALROG's `naive` agent builds, message for message. Only the
transport is ours: the same metered calls our harness makes, with no added instruction.

It opens Crafter: asked before every step, a strong model collects and crafts faster
than through our tools. It is worse at living through the nights, so our tools take over.
"""
import os

WHOLE = 10**9
# game -> the step from which our tools play it; the stock agent plays the steps before. Named as the game modules name themselves.
PLAIN = {"crafter": 170}


def plain_games():
    """PLAIN, or for practice HOV_PLAIN="nethack,crafter:130" (no number: the whole game; empty: our tools everywhere).
    final.sh unsets it: a scored run plays what the commit says."""
    env = os.environ.get("HOV_PLAIN")
    if env is None:
        return PLAIN
    return {name: int(step or WHOLE) for name, _, step in (g.partition(":") for g in env.split(",") if g)}


class PlainClient:
    """Stands where BALROG's LLM client wrapper stands in its naive agent."""

    def __init__(self, ask):
        self.ask = ask  # [(role, text), ...] -> llm.Reply

    def generate(self, messages):
        from balrog.client import LLMResponse

        reply = self.ask([(m.role, m.content) for m in messages])
        text = "" if reply.refused else reply.text.strip()
        return LLMResponse(None, text, None, reply.input_tokens, reply.output_tokens, None)
