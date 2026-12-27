"""What a game module provides to the shared loop."""


class ToolFailed(Exception):
    """Raised inside a tool when it cannot do what was asked. The text goes to the model."""


class Game:
    """One episode of one game, seen only through the text the benchmark shows a language model.

    A subclass keeps its own memory of the episode in `observe`, describes it in
    `situation`, and offers tools. A tool is a generator method: it yields one
    benchmark action at a time, and by the time it is resumed `observe` has
    already seen the result. What it returns is reported to the model.
    """

    name = "game"
    #: tool name -> (argument description, one-line purpose); the method is `tool_<name>`
    TOOLS = {}

    def __init__(self, instruction):
        self.instruction = instruction
        self.steps = 0

    def observe(self, text, short, last_action):
        """Take in one observation. `last_action` is None on the first one."""
        raise NotImplementedError

    def situation(self):
        """The current state in words, as the model will read it."""
        raise NotImplementedError

    def advice(self):
        """What a player should know about this game. The same for every episode."""
        return ""

    def reflex(self):
        """An action that must come next whatever the plan is, or None."""
        return None

    def interrupt(self):
        """Why the running tool should stop and the model should look again, or None."""
        return None

    def in_a_fight(self):
        """True when this is no moment to take the game over from the stock agent."""
        return False

    def fallback(self):
        """A harmless legal action for when the model gives nothing usable."""
        raise NotImplementedError

    def autopilot(self):
        """Fixed rule for the next plan. Used to test tools without a model, never in an entry."""
        raise NotImplementedError

    def start(self, tool, args):
        if tool not in self.TOOLS:
            raise ToolFailed(f"there is no tool named {tool!r}")
        try:
            return getattr(self, "tool_" + tool)(**(args or {}))
        except TypeError as e:
            raise ToolFailed(f"wrong arguments for {tool}: {e}")

    def tool_help(self):
        return "\n".join(f"- {n}({a}): {d}" for n, (a, d) in self.TOOLS.items())
