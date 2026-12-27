"""BabyAI: the text says where things are relative to the agent, one line per object."""
from ..game import Game, ToolFailed

ACTIONS = ("turn left", "turn right", "go forward", "pick up", "drop", "toggle")


class BabyAI(Game):
    name = "babyai"
    TOOLS = {
        "act": ("actions: list of action names", "do these single actions in order, for example [\"turn left\", \"go forward\"]"),
    }

    def __init__(self, instruction):
        super().__init__(instruction)
        self.text = ""
        self.done = []

    def observe(self, text, short, last_action):
        if last_action:
            self.done.append(last_action)
        self.changed = text != self.text
        self.text = text

    def situation(self):
        return f"{self.text}\n\nYour actions so far: {', '.join(self.done[-30:]) or 'none'}"

    def advice(self):
        return (
            "How this game works: distances are counted from you, and \"forward\" is the way you face. An object 1 step forward "
            "is right in front of you: you cannot walk onto it, and that is where you must be to pick it up, toggle it or drop next to it. "
            "After a turn, every direction changes. To pick up a second object, drop the first one. "
            "\"drop\" puts the object on the free cell in front of you. Locked doors need the key of their colour in hand, then toggle. "
            "If you see no target, turn to look around, then move. Plan the whole route to the object in one go."
        )

    def interrupt(self):
        return None

    def fallback(self):
        return "turn left"

    def autopilot(self):
        import random

        return [{"tool": "act", "args": {"actions": [random.choice(ACTIONS)]}}]

    def tool_act(self, actions):
        bad = [a for a in actions if a not in ACTIONS]
        if bad:
            raise ToolFailed(f"not an action: {bad[0]!r}. Use only: {', '.join(ACTIONS)}")
        for i, a in enumerate(actions):
            yield a
            if a == "go forward" and not self.changed:
                raise ToolFailed(f"action {i + 1} (go forward) changed nothing, the way is blocked")
        return "done"
