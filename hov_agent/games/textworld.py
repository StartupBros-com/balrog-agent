"""TextWorld: keep a map of rooms, doors, containers and things from the text, and walk it for the model."""
import re
from collections import deque

from ..game import Game, ToolFailed

DIRS = {"north": "south", "south": "north", "east": "west", "west": "east"}
LIMIT = 80
STATUS = re.compile(r">\s*-= .*?=-\s*(\d+)/(\d+)\s*$")
HEADER = re.compile(r"^-= (.+?) =-", re.M)
DOOR = re.compile(r"\b[Aa]n? (?:(closed|open|opened|locked) )?([^,.!?]+?) (?:leading|leads|heading|facing) (north|south|east|west)")
# Descriptions often leave out whether a container is shut, so every known kind is tried once.
CONTAINERS = ("fridge refrigerator freezer chest box safe locker trunk coffer drawer cabinet basket case dresser "
              "suitcase portmanteau bureau crate display toolbox").split()
FAILED = re.compile(
    r"^(You can't|You can only|That's not|You have to|You're carrying|Your hands|You haven't|That doesn't|Which do you mean|You still|"
    r"It isn't|It is not|I only understood|You need|That's already|You already|There is nothing|Nothing |First,|You should|"
    r"That's fixed|That's hardly|That's unlocked|You'll have to|.{0,60} is already|.{0,60} seems to be locked|.{0,60} is welded shut|"
    r"You aren't|You don't)"
)
NOT_CHANGES = ("go", "look", "examine", "inventory", "goal")  # commands after which a refused one is still refused
STATES = "raw|roasted|fried|grilled|sliced|diced|chopped|burned|uncut|cooked"
COOK = {"fry": "stove", "roast": "oven", "grill": "BBQ"}
CUT = ("slice", "chop", "dice")
DONE_WORD = {"fry": "fried", "roast": "roasted", "grill": "grilled", "slice": "sliced", "chop": "chopped", "dice": "diced"}


def base(name):
    """An object's name as commands take it: no article, no cooking state."""
    name = re.sub(r"^(a|an|the|some) ", "", name.strip())
    return re.sub(rf"^(?:(?:{STATES}) )+", "", name)


def things(listing):
    return [base(x) for x in re.split(r", (?:and )?| and (?=(?:a|an|some) )", listing.strip(" .!")) if x.strip()]


def is_key(name):
    return name.endswith(("key", "keycard"))


def same(name, thing):
    """A command may name a thing by its last words only."""
    return name == thing or name.endswith(" " + thing)


def mentions(text, item):
    return re.search(rf"(?<![\w-]){re.escape(item)}(?![\w-])", text) is not None


class TextWorld(Game):
    name = "textworld"
    TOOLS = {
        "explore": ("", "walk to every unvisited exit, opening closed doors and containers and trying held keys on locks; stops when a cookbook or a coin appears, or nothing is left"),
        "goto": ("room: name from the map", "walk there, opening or unlocking doors on the way"),
        "fetch": ("items: list of exact object names", "walk to where each was seen and take it"),
        "process": ("item: exact name, method: fry|roast|grill|slice|chop|dice", "bring a held item to the right appliance, or get the knife, and do it"),
        "do": ("commands: list of game commands", "type these exactly, e.g. examine cookbook, unlock X with Y, drop X, prepare meal, eat meal; stops at the first that fails"),
    }

    def __init__(self, instruction):
        super().__init__(instruction)
        self.rooms = {}
        self.here = None
        self.inv = set()
        self.inv_known = False
        self.state = {}  # item -> what has been done to it
        self.recipe = ""
        self.score = 0
        self.moves_log = []
        self.last = ""
        self.failed = False
        self.over = False
        self.tried = set()  # (lock, key)
        self.locked = set()  # door names and (room, container) the game called locked
        self.refused = {}  # (room, command) -> (self.changes when refused, reply)
        self.changes = 0
        self.missing = False

    # memory
    def observe(self, text, short, last_action):
        m = STATUS.search(text)
        if m:
            self.score = int(m.group(1))
        text = STATUS.sub("", text).strip()
        self.last = text
        self.over = "*** " in text
        previous = self.here
        first = last_action is None
        cmd = last_action or ""
        # the first observation can carry the story's opening before the room
        h = HEADER.search(text) if first else HEADER.match(text)
        if h:
            self._enter(h.group(1), text[h.end():], cmd, previous)
        # the game may name what it understood first, as in "(the box) The box is welded shut."
        self.failed = bool(not h and FAILED.match(re.sub(r"^\([^)]*\) ", "", text)))
        if first:
            return
        self.moves_log.append(f"{cmd} -> {'(entered ' + self.here + ')' if h else ' '.join(text.split())[:200]}")
        self._messages(cmd, text)
        if self.failed:
            self.refused[(self.here, cmd)] = (self.changes, " ".join(text.split())[:200])
        elif cmd.split(" ")[0] not in NOT_CHANGES:
            self.changes += 1

    def _enter(self, name, desc, cmd, previous):
        desc = " ".join(desc.split())
        room = self.rooms.setdefault(name, {"exits": {}, "doors": {}, "shut": {}, "notes": [], "opened": set()})
        room["desc"] = desc
        room["notes"] = []
        self.here = name
        for sentence in re.split(r"(?<=[.!?]) ", desc):
            for d in re.findall(r"\b(north|south|east|west)\b", sentence):
                room["exits"].setdefault(d, None)
        for state, door, d in DOOR.findall(desc):
            old = room["doors"].get(d, {})
            state = "open" if state in ("", "opened") else state
            if state == "closed" and door in self.locked:  # a description calls a locked door closed
                state = "locked"
            room["doors"][d] = {"name": door, "state": state, "was": old.get("was", state)}
        rest = DOOR.sub("", desc)
        for noun in CONTAINERS:
            if not mentions(rest, noun) or noun in room["opened"]:
                continue
            if re.search(rf"\bopen(?:ed)? [\w' -]*?{noun}\b|\b{noun} contains\b", rest):
                room["shut"].pop(noun, None)
                room["opened"].add(noun)
            else:
                locked = re.search(rf"\blocked [\w' -]*?{noun}\b|\b{noun} is locked", rest)
                room["shut"][noun] = "locked" if locked or (name, noun) in self.locked else "closed"
        d = cmd.removeprefix("go ")
        if d in DIRS and previous and previous != name:
            self.rooms[previous]["exits"][d] = name
            room["exits"][DIRS[d]] = previous
            door = self.rooms[previous]["doors"].get(d)
            if door:
                was = room["doors"].get(DIRS[d], {}).get("was", door["was"])
                room["doors"][DIRS[d]] = {**door, "state": "open", "was": was if was != "open" else door["was"]}

    def _messages(self, cmd, text):
        room = self.rooms.get(self.here)
        if m := re.search(r"You are carrying:? (.*?)\.(?:\s|$)", text):
            self.inv = set() if m.group(1).startswith("nothing") else set(things(m.group(1)))
        if cmd == "inventory" and "You are carrying" in text:
            self.inv_known = True
        if m := re.match(r"You (?:take|pick up) the (.+?) from .+?\.", text):
            self.inv.add(base(m.group(1)))
            room["notes"].append(f"{base(m.group(1))} taken")
        elif cmd.startswith("take ") and text.startswith("Taken"):
            self.inv.add(base(cmd[5:]))
        elif m := re.match(r"You (?:drop|put) the (.+?) (?:on|in|into)\b", text):
            self.inv.discard(base(m.group(1)))
            room["notes"].append(f"{base(m.group(1))} left here")
        elif m := re.match(r"You (roasted|fried|grilled) the (.+?)\.", text):
            self.state.setdefault(base(m.group(2)), set()).add(m.group(1))
        elif m := re.match(r"You (slice|chop|dice) the (.+?)\.", text):
            self.state.setdefault(base(m.group(2)), set()).add(DONE_WORD[m.group(1)])
        elif m := re.match(r"You burned the (.+?)!", text):
            self.state.setdefault(base(m.group(1)), set()).add("burned")
        elif m := re.match(r"That's an? (.+?)!", text):
            words = set(re.findall(rf"\b(?:{STATES})\b", m.group(1)))
            if words:
                self.state.setdefault(base(cmd.removeprefix("examine ")), set()).update(words)
        elif re.match(r"You eat the ", text):
            self.inv.discard(base(cmd.removeprefix("eat ")))
        if "Recipe #" in text:
            self.recipe = text[text.index("Recipe #"):]
        if m := re.match(r"You open the (.+?), revealing (.*?)\.(?:\s|$)", text):
            self._opened(m.group(1))
            room["notes"].append(f"{m.group(1)} holds {m.group(2)}")
        elif m := re.match(r"You open (?:the )?(.+?)\.", text):
            if not text.startswith("You open the copy"):
                self._opened(m.group(1))
        if re.match(r"You unlock ", text):
            thing = cmd.removeprefix("unlock ").split(" with ")[0]
            noun = thing.split()[-1]
            for r in self.rooms.values():
                for door in r["doors"].values():
                    if same(door["name"], thing) and door["state"] == "locked":
                        door["state"] = "closed"
                        self.locked.discard(door["name"])
            self.locked.discard((self.here, noun))
            if noun in room["shut"]:
                room["shut"][noun] = "closed"
        if m := re.search(r"You have to open the (.+?) first", text):
            d = cmd.removeprefix("go ")
            if d in DIRS:
                room["doors"].setdefault(d, {"name": m.group(1), "state": "closed", "was": "closed"})["state"] = "closed"
        if m := re.match(r"You have to unlock the (.+?) with the .+? first", text):
            self._lock(m.group(1))
        elif cmd.startswith("open "):
            thing = cmd[5:]
            if "locked" in text:
                self._lock(thing)
            elif self.failed:
                if "already" in text:
                    self._opened(thing)
                else:
                    room["shut"].pop(thing.split()[-1], None)

    def _lock(self, thing):
        for r in self.rooms.values():
            for door in r["doors"].values():
                if same(door["name"], thing):
                    door["state"] = door["was"] = "locked"
                    self.locked.add(door["name"])
        noun = thing.split()[-1]
        if noun in self.rooms[self.here]["shut"]:
            self.rooms[self.here]["shut"][noun] = "locked"
            self.locked.add((self.here, noun))

    def _opened(self, thing):
        room = self.rooms[self.here]
        room["shut"].pop(thing, None)
        room["opened"].add(thing.split()[-1])
        room["shut"].pop(thing.split()[-1], None)
        for d, door in room["doors"].items():
            if same(door["name"], thing):
                door["state"] = "open"
                nxt = room["exits"].get(d)
                if nxt and DIRS[d] in self.rooms[nxt]["doors"]:
                    self.rooms[nxt]["doors"][DIRS[d]]["state"] = "open"

    # map
    def _keys(self):
        return sorted(x for x in self.inv if is_key(x))

    def _passable(self, lock):
        return lock["state"] != "locked" or any((lock["name"], k) not in self.tried for k in self._keys())

    def _paths(self, src):
        """room -> list of directions from src, over explored links."""
        out, queue = {src: []}, deque([src])
        while queue:
            a = queue.popleft()
            for d, b in self.rooms[a]["exits"].items():
                door = self.rooms[a]["doors"].get(d)
                if b and b not in out and (not door or self._passable(door)):
                    out[b] = out[a] + [d]
                    queue.append(b)
        return out

    def _unfinished(self, name):
        room = self.rooms[name]
        for d, b in room["exits"].items():
            door = room["doors"].get(d)
            if not b and (not door or self._passable(door)):
                return True
        return any(s == "closed" or self._passable({"name": t, "state": s}) for t, s in room["shut"].items())

    def situation(self):
        lines = [
            f"Step {self.steps} of {LIMIT}. Score {self.score}. You are in: {self.here}.",
            "You are carrying: " + (", ".join(self._describe(x) for x in sorted(self.inv)) or "nothing"),
        ]
        if self.recipe:
            lines.append("The recipe:\n" + self.recipe)
            todo = self._todo()
            lines.append("Still to do by the recipe: " + ("; ".join(todo) if todo else "prepare meal (in the kitchen), then eat meal"))
        lines.append("Map of the rooms seen. Room text is as it was when you last entered; changes since follow it.")
        for name, room in self.rooms.items():
            exits = []
            for d, b in room["exits"].items():
                door = room["doors"].get(d)
                extra = f" through {door['name']} ({door['state']}{', was ' + door['was'] if door['was'] != door['state'] else ''})" if door else ""
                exits.append(f"{d} -> {b or 'unexplored'}{extra}")
            lines.append(f"* {name}: {'; '.join(exits)}\n  {room['desc']}" + (f"\n  Since: {'; '.join(room['notes'])}" if room["notes"] else ""))
        lines.append("Your last commands and replies:\n" + "\n".join(self.moves_log[-8:]))
        lines.append("Latest reply:\n" + self.last)
        return "\n".join(lines)

    def _describe(self, item):
        s = self.state.get(item)
        return f"{item} ({', '.join(sorted(s))})" if s else item

    def _todo(self):
        held, out = self.inv, []
        names = self.recipe.partition("Ingredients:")[2].partition("Directions:")[0]
        for item in (base(x) for x in names.strip().splitlines() if x.strip()):
            if item not in held and "meal" not in held:
                out.append(f"take {item}")
        for line in self.recipe.partition("Directions:")[2].splitlines():
            m = re.match(r"\s*(\w+) the (.+?)\s*$", line)
            if m and m.group(1) in DONE_WORD and DONE_WORD[m.group(1)] not in self.state.get(base(m.group(2)), ()):
                out.append(f"{m.group(1)} {base(m.group(2))}")
        return out

    def advice(self):
        return (
            f"How these games work. You have {LIMIT} actions in total (ignore any smaller number in the instructions); each command a tool types is one. "
            "Commands use object names exactly as written, including hyphens and apostrophes. The game is one of three kinds.\n"
            "1. Cooking: the cookbook is in the kitchen. Read it (examine cookbook), gather every ingredient, process each as the directions say "
            "(fry with a stove, roast with an oven, grill with a BBQ; slicing, chopping and dicing need the knife in your hands), then in the kitchen prepare meal and eat meal. "
            "Each ingredient taken and each process done scores a point, and points count even if you run out of actions. Cooking a thing twice burns it and ends the game, "
            "as does eating the wrong thing; if an ingredient may already be cooked or cut, examine it first. If your hands are full, drop what you do not need.\n"
            "2. Coin collector: find the coin and take it. Just explore.\n"
            "3. Treasure hunt (the story gives you no recipe and no coin, and the goal is hidden): you must find one specific object and take it. "
            "There is no command that shows the goal, so do not spend actions looking for it or examining things. "
            "It may be in a closed or locked container. A key fits the lock with the same adjective and may be in another room or inside a container. "
            "Take the key whenever you can."
        )

    def interrupt(self):
        return None

    def reflex(self):
        if self.steps == 1 and not self.inv_known:
            return "inventory"
        # no room has been named yet: the tools need one to start from
        return "look" if self.steps == 2 and self.here is None else None

    def fallback(self):
        return "look"

    # tools
    def start(self, tool, args):
        return self._unrefused(super().start(tool, args))

    def _unrefused(self, steps):
        """Run a tool, holding back any command the game refused if nothing has changed since."""
        while True:
            try:
                cmd = next(steps)
            except StopIteration as e:
                return e.value
            reply = self._refusal(self.here, cmd)
            if reply:
                raise ToolFailed(f"{cmd!r} not sent: the game refused it before and nothing has changed. It said: {reply}")
            yield cmd

    def _refusal(self, room, cmd):
        changes, reply = self.refused.get((room, cmd), (None, None))
        return reply if changes == self.changes else None

    def _send(self, cmd):
        yield cmd
        if self.failed and not (cmd.startswith("open ") and "already open" in self.last):
            raise ToolFailed(f"{cmd!r} was answered: {' '.join(self.last.split())[:200]}")

    def _unlock(self, thing):
        for key in self._keys():
            if (thing, key) in self.tried:
                continue
            self.tried.add((thing, key))
            yield f"unlock {thing} with {key}"
            if not self.failed:
                return True
        return False

    def _step(self, d):
        """Walk through one exit, dealing with its door."""
        door = self.rooms[self.here]["doors"].get(d)
        if door and door["state"] == "locked" and not (yield from self._unlock(door["name"])):
            return False
        if door and door["state"] == "closed":
            yield from self._send(f"open {door['name']}")
        before = self.here
        yield f"go {d}"
        if self.here == before:
            door = self.rooms[before]["doors"].get(d)
            if door and door["state"] == "closed":
                yield from self._send(f"open {door['name']}")
                yield from self._send(f"go {d}")
                return True
            self.rooms[before]["exits"].pop(d, None)
            return False
        return True

    def _walk(self, room):
        while self.here != room:
            path = self._paths(self.here).get(room)
            if not path:
                raise ToolFailed(f"no known way from {self.here} to {room}")
            if not (yield from self._step(path[0])):
                raise ToolFailed(f"could not go {path[0]}: {' '.join(self.last.split())[:200]}")

    def tool_goto(self, room):
        match = next((n for n in self.rooms if n.lower() == str(room).lower()), None)
        if not match:
            raise ToolFailed(f"no room called {room!r} on the map")
        yield from self._walk(match)
        return f"in {match}"

    def _notable(self):
        text = " ".join(r["desc"] + " " + " ".join(r["notes"]) for r in self.rooms.values())
        return {w for w in ("cookbook", "coin") if mentions(text, w) and w not in self.inv}

    def tool_explore(self):
        seen = self._notable()
        while True:
            new = self._notable() - seen
            if new:
                return f"stopped: found the {new.pop()}"
            room = self.rooms[self.here]
            shut = next((t for t, s in room["shut"].items() if s == "closed" or self._passable({"name": t, "state": s})), None)
            if shut:
                if room["shut"][shut] == "locked" and not (yield from self._unlock(shut)):
                    continue
                yield f"open {shut}"
                if "Which do you mean" in self.last:
                    room["shut"].pop(shut, None)
                    return f"stopped: open the {shut} yourself. {' '.join(self.last.split())[:200]}"
                if room["shut"].get(shut) != "locked":
                    self._opened(shut)  # opened, or cannot be opened: do not try again
                continue
            d = next((d for d, b in room["exits"].items() if not b and (d not in room["doors"] or self._passable(room["doors"][d]))), None)
            if d:
                yield from self._step(d)
                continue
            paths = self._paths(self.here)
            goal = min((n for n in paths if n != self.here and self._unfinished(n)), key=lambda n: len(paths[n]), default=None)
            if goal is None:
                locked = [f"{door['name']} ({n}, {d})" for n, r in self.rooms.items() for d, door in r["doors"].items() if door["state"] == "locked"]
                locked += [f"{t} ({n})" for n, r in self.rooms.items() for t, s in r["shut"].items() if s == "locked"]
                return "nothing left to explore" + (f"; still locked: {', '.join(locked)}" if locked else "")
            yield from self._step(paths[goal][0])

    def _where(self, item):
        paths = self._paths(self.here)
        found = [n for n, r in self.rooms.items() if n in paths and self._has(r, item)]
        return min(found, key=lambda n: len(paths[n]), default=None)

    def _has(self, room, item):
        left = f"{item} left here" in room["notes"]
        gone = f"{item} taken" in room["notes"]
        return left or (not gone and mentions(room["desc"] + " " + " ".join(room["notes"]), item))

    def tool_fetch(self, items):
        items = [items] if isinstance(items, str) else list(items)
        got = []
        for item in items:
            item = base(item)
            if item in self.inv:
                continue
            room = self._where(item)
            if not room:
                self.missing = True
                raise ToolFailed(f"got {got}; {item!r} has not been seen anywhere reachable")
            yield from self._walk(room)
            yield from self._send(f"take {item}")
            got.append(item)
        return f"took {', '.join(got) or 'nothing new'}"

    def tool_process(self, item, method):
        item, method = base(item), str(method).lower()
        if method not in DONE_WORD:
            raise ToolFailed(f"method must be one of {', '.join(DONE_WORD)}")
        if item not in self.inv:
            yield from self.tool_fetch([item])
        if item not in self.state:
            yield from self._send(f"examine {item}")
            self.state.setdefault(item, set())
        done = self.state.get(item, set())
        if DONE_WORD[method] in done:
            return f"the {item} is already {DONE_WORD[method]}"
        if method in COOK:
            if done & {"roasted", "fried", "grilled", "burned", "cooked"}:
                raise ToolFailed(f"the {item} is already {', '.join(sorted(done))}; cooking it again would burn it")
            tool = COOK[method]
            room = self._where(tool)
            if not room:
                raise ToolFailed(f"no {tool} has been seen yet")
            yield from self._walk(room)
            yield from self._send(f"cook {item} with {tool}")
        else:
            if "knife" not in self.inv:
                yield from self.tool_fetch(["knife"])
            yield from self._send(f"{method} {item} with knife")
        return f"done: {method} {item}"

    def tool_do(self, commands):
        commands = [commands] if isinstance(commands, str) else list(commands)
        for cmd in commands:
            yield from self._send(str(cmd))
        return "replied: " + " ".join(self.last.split())[:300]

    # fixed rules, to test the tools without a model
    def autopilot(self):
        text = " ".join(r["desc"] + " ".join(r["notes"]) for r in self.rooms.values())
        recent = " ".join(self.moves_log[-4:])

        def plan(tool, **args):
            return [{"tool": tool, "args": args}]

        if not self.recipe and mentions(text, "cookbook") and "examine cookbook" not in recent:
            room = next(n for n, r in self.rooms.items() if mentions(r["desc"], "cookbook"))
            return plan("goto", room=room) + plan("do", commands=["examine cookbook"])
        if self.recipe:
            todo = sorted(self._todo(), key=lambda t: t.startswith("take ") or t.split(" ", 1)[1] not in self.inv)
            wanted = {base(x) for x in self.recipe.partition("Ingredients:")[2].partition("Directions:")[0].strip().splitlines()}
            verb, item = todo[0].split(" ", 1) if todo else ("", "")
            if "carrying too many" in (self.moves_log or [""])[-1]:
                spare = sorted(self.inv - wanted) or (["knife"] if "knife" in self.inv else sorted(self.inv - {item}))
                self.moves_log.append("")
                return plan("do", commands=[f"drop {spare[0]}"])
            if "meal" in self.inv:
                return plan("do", commands=["eat meal"])
            if not todo:
                kitchen = next((n for n, r in self.rooms.items() if mentions(r["desc"], "cookbook")), self.here)
                return plan("goto", room=kitchen) + plan("do", commands=["prepare meal", "eat meal"])
            if self.missing:
                self.missing = False
                return plan("explore")
            if todo and not self._can(verb, item):
                if any(self._unfinished(n) for n in self._paths(self.here)):
                    return plan("explore")
                waiting = set()  # items with an earlier step that cannot be done, so later ones must not jump ahead
                for step in todo:
                    verb, item = step.split(" ", 1)
                    if (verb == "take" or item not in waiting) and self._can(verb, item):
                        break
                    waiting.add(item)
                else:
                    return plan("do", commands=["look"])
            return plan("fetch", items=[item]) if verb == "take" else plan("process", item=item, method=verb)
        if mentions(text, "coin"):
            return plan("fetch", items=["coin"])
        # Rule: one unnamed object must be found, perhaps in a container, so take keys on sight, open everything, then try the other objects alphabetically.
        loose = self._loose()
        keys = [x for x in loose if is_key(x)]
        if keys:
            return plan("fetch", items=keys[:1])
        if any(self._unfinished(n) for n in self._paths(self.here)):
            return plan("explore")
        return plan("fetch", items=loose[:1]) if loose else plan("do", commands=["look"])

    def _can(self, verb, item):
        """Whether the script knows where everything this recipe step needs is."""
        needs = [item]
        if verb in COOK:
            needs.append(COOK[verb])
        elif verb in CUT:
            needs.append("knife")
        return all(x in self.inv or self._where(x) for x in needs)

    def _loose(self):
        """Objects seen lying or stored somewhere reachable, not yet held, whose taking has not just been refused."""
        seen = set()
        for r in self.rooms.values():
            desc = r["desc"]
            found = re.findall(r"On the [^.,!?]+? (?:you )?(?:can )?(?:see|make out) ([^.!?]+)", desc)
            found += re.findall(r"(?:see|There is|make out) (an? [^.!?]+?) (?:on|in) the ", desc)
            found += re.findall(r"contains (an? [^.!?]+)", desc)
            found += [note.split(" holds ", 1)[1] for note in r["notes"] if " holds " in note]
            seen.update(x for listing in found for x in things(listing))
        out = []
        for x in sorted(seen - self.inv):
            room = self._where(x)
            if room and not self._refusal(room, f"take {x}"):
                out.append(x)
        return out
