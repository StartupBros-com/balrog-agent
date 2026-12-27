"""MiniHack: a remembered map read from the text, and tools that walk it.

Cells are (column, screen row), the same numbers the observation's cursor line uses.
"""
import re
from collections import deque

from ..game import Game, ToolFailed
from .minihack_boxoban import solve

DIRS = {
    "north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0),
    "northeast": (1, -1), "southeast": (1, 1), "southwest": (-1, 1), "northwest": (-1, -1),
}
NAMES = {v: k for k, v in DIRS.items()}
# An item is chosen by its inventory letter. These actions send that letter as their NetHack key.
LETTERS = dict(zip("klhjunbyKLHJUNBYacoePqsz", [
    "north", "east", "west", "south", "northeast", "southeast", "southwest", "northwest",
    "far north", "far east", "far west", "far south", "far northeast", "far southeast", "far southwest", "far northwest",
    "apply", "close", "open", "eat", "puton", "quaff", "search", "zap",
]))
ITEMS = set('$%()[/!?="*')
TERRAIN = set(".#-|+<>{}")
ORTHOGONAL = ((0, -1), (1, 0), (0, 1), (-1, 0))
# cold rays travel 7 to 13 squares; a wall nearer than this can send one back into you
SAFE_RAY = 7


def add(a, d):
    return (a[0] + d[0], a[1] + d[1])


def is_monster(c):
    return c.isalpha() or c in ":;&'"


class MiniHack(Game):
    name = "minihack"

    def __init__(self, instruction):
        super().__init__(instruction)
        self.actions = set(re.findall(r"^([a-z ]+):", instruction, re.M))
        self.kind = "boxoban" if "Boxoban" in instruction else "quest" if "apply" in self.actions else "explore"
        self.terrain = {}
        self.pos = (0, 0)
        self.start_pos = None
        self.blocked = set()
        self.locked = set()
        self.searched = {}
        self.fountains = set()
        self.stairs = None
        self.message = ""
        self.language = ""
        self.inventory = {}
        self.hp = self.max_hp = 1
        self.monsters = {}
        self.items = {}
        self.boulders = set()
        self.adjacent = 0
        self.alarm = None
        self.fighting = False
        self.warned = set()
        self.expect_prompt = False
        self.heading = (1, 0)
        self.history = []
        self.spent = set()
        self.runs_tried = set()
        self.TOOLS = self._tools()

    def _tools(self):
        step = ("moves: list of direction names", "make these single moves in order (moving into a monster attacks it, into a boulder pushes it)")
        if self.kind == "boxoban":
            return {
                "solve": ("", "search for the shortest way to push all boulders onto the fountains and carry it out. Use this first"),
                "step": step,
            }
        tools = {
            "explore": ("", "walk to unexplored places until the stairs down can be reached, then go down them; stops when a monster gets next to you"),
            "go_to": ("x, y", "walk to that cell of the map by the shortest known way (going to the stairs ends the level)"),
            "attack": ("", "walk to the nearest visible monster and hit it. Only for a lone monster: it gives up as soon as two are next to you out in the open"),
            "ambush": ("", "fall back to the nearest narrow corridor cell, where one monster at a time can reach you, and fight there until none comes for a while"),
            "hold": ("turns", "stay here (shuffling one square) and hit whatever comes next to you, for this many actions"),
            "step": step,
        }
        if "search" in self.actions:
            tools["search"] = ("", "walk to likely places for a hidden door or passage and search there until something new appears. Slow: up to about 45 of your 100 actions")
        if "kick" in self.actions:
            tools["kick"] = ("direction", "kick that way (breaks a locked door, shoves the top item of a pile)")
        if self.kind == "quest":
            tools["take_items"] = ("x, y", "pick up what lies at that cell (leave both out for the square you stand on). A pile cannot be picked up at once: this kicks the top item off and collects both")
            tools["use_item"] = ("letter, direction", "zap the wand or blow the horn with that inventory letter in that direction, from where you stand")
        return tools

    # memory
    def observe(self, text, short, last_action):
        if last_action:
            self.history.append(last_action)
        old_pos, old_adjacent, old_hp = self.pos, self.adjacent, self.hp
        self.message = text.partition("message:\n")[2].partition("\nlanguage observation:")[0].strip()
        self.language = text.partition("language observation:\n")[2].partition("\ncursor:")[0].strip()
        rows = text.partition("\nmap:\n")[2].split("\n")
        inventory = short.partition("inventory:\n")[2]
        self.inventory = dict(re.findall(r"^([a-zA-Z$]): (.+)$", inventory, re.M))
        hp = re.search(r"HP:(-?\d+)\((\d+)\)", text)
        if hp:
            self.hp, self.max_hp = int(hp[1]), int(hp[2])
        cursor = re.search(r"\(x=(\d+), y=(\d+)\)", text)
        if cursor and int(cursor[2]) > 0:
            self.pos = (int(cursor[1]), int(cursor[2]))
        if self.start_pos is None:
            self.start_pos = self.pos

        chars = {}
        for y, row in enumerate(rows[:21], start=1):
            for x, c in enumerate(row):
                if c != " ":
                    chars[(x, y)] = c
        self.monsters, self.boulders = {}, set()
        for cell, c in chars.items():
            if c in TERRAIN:
                if c == "#" and self.kind == "boxoban":
                    c = "F"
                if self.terrain.get(cell) == "+" and c in "-|":
                    c = "o"
                if not (self.terrain.get(cell) == "o" and c in "-|"):
                    self.terrain[cell] = c
                self.items.pop(cell, None)
                if c == ">":
                    self.stairs = cell
                if c == "{":
                    self.fountains.add(cell)
                continue
            if c == "@" and cell == self.pos:
                self.terrain.setdefault(cell, ".")
                continue
            if self.terrain.get(cell) in (None, " "):
                self.terrain[cell] = "#" if any(self.terrain.get(add(cell, d)) == "#" for d in NAMES if 0 in d) and self.kind != "boxoban" else "."
            if c in "`0":
                self.boulders.add(cell)
            elif c in ITEMS:
                self.items[cell] = c
            elif is_monster(c):
                self.monsters[cell] = c
        for cell, c in self.terrain.items():
            if c in "-|" and self._open_door(cell, c):
                self.terrain[cell] = "o"
        # what is still blank next to us is rock or wall
        for d in NAMES:
            self.terrain.setdefault(add(self.pos, d), " ")
        self.items = {c: v for c, v in self.items.items() if c != self.pos}
        self.locked = {c for c in self.locked if self.terrain.get(c) == "+"}
        self._note_failure(old_pos, last_action)

        self.adjacent = sum(1 for d in NAMES if add(self.pos, d) in self.monsters)
        if not self.fighting:
            if self.adjacent > old_adjacent:
                self.alarm = "a monster is next to you"
                if self._open() and self._cover():
                    self.alarm += " and you are in the open, where more can reach you (ambush falls back to cover)"
            elif self.hp < old_hp and self.hp < self.max_hp / 2:
                self.alarm = "you are badly hurt"

    def _open_door(self, cell, c):
        """An open door is drawn as a piece of wall running the wrong way."""
        x, y = cell
        t = self.terrain.get
        wall = ("-", "|", "+")
        if c == "|":
            return t((x - 1, y)) in ("-", "+") or t((x + 1, y)) in ("-", "+")
        return (t((x, y - 1)) in ("|", "+") or t((x, y + 1)) in ("|", "+")) and t((x - 1, y)) not in wall and t((x + 1, y)) not in wall

    def _note_failure(self, old_pos, last_action):
        if last_action not in DIRS or self.pos != old_pos or "direction" in self.message:
            return
        target = add(self.pos, DIRS[last_action])
        if "locked" in self.message:
            self.locked.add(target)
        elif target in self.boulders:
            self.blocked.add((self.pos, target))
        elif target not in self.monsters and self.terrain.get(target) != "+" and not re.search(r"stuck|escape|miss|hit|kill", self.message):
            if not self.message or re.search(r"wall|carrying too much|in vain|diagonally|way", self.message):
                self.blocked.add((self.pos, target))

    # the map
    def passable(self, cell):
        return self.terrain.get(cell, " ") in ".#<>{+o" and cell not in self.boulders

    def moves_from(self, cell):
        for d in NAMES:
            to = add(cell, d)
            # a boulder can be walked into, which pushes it
            push = self.kind != "boxoban" and to in self.boulders and not (d[0] and d[1])
            if not (self.passable(to) or push) or (cell, to) in self.blocked or to in self.locked or NAMES[d] not in self.actions:
                continue
            if d[0] and d[1]:
                if self.terrain.get(cell) in ("+", "o") or self.terrain.get(to) in ("+", "o"):
                    continue
                if self.kind == "boxoban" and not (self.passable((cell[0], to[1])) or self.passable((to[0], cell[1]))):
                    continue
            yield d, to

    def paths(self, start=None, avoid=()):
        """cell -> the list of cells walked to get there, over everything known."""
        start = start or self.pos
        found = {start: []}
        queue, behind = deque([start]), deque()
        while queue or behind:
            cell = queue.popleft() if queue else behind.popleft()
            for _, to in sorted(self.moves_from(cell), key=lambda m: m[0] != self.heading):
                if to not in found and to not in avoid:
                    found[to] = found[cell] + [to]
                    (behind if to in self.monsters or to in self.boulders else queue).append(to)
        return found

    def frontiers(self):
        return {c for c in self.terrain if self.passable(c) and self._unknown_count(c)}

    def lava_options(self):
        """Where to stand and which way to fire to freeze a way across."""
        paths = self.paths()
        options = []
        for stand, path in paths.items():
            if stand in self.monsters:
                continue
            for d, name in NAMES.items():
                if self.terrain.get(add(stand, d)) != "}":
                    continue
                cell, n, lava = stand, 0, 0
                while n < 14:
                    cell = add(cell, d)
                    n += 1
                    c = self.terrain.get(cell)
                    if c is None or c not in ".#<>{}o":
                        break
                    lava += c == "}"
                wall = n if self.terrain.get(cell) is not None else None
                beyond = add(add(stand, d), d)
                crosses = self.terrain.get(beyond) not in ("}", " ", "-", "|")
                safe = wall is None or wall >= SAFE_RAY
                options.append((not safe, not crosses, d[0] != 0 and d[1] != 0, len(path), stand, name, lava, wall))
        return sorted(options)

    def ray_items(self):
        """[(letter, 'zap' or 'apply', description)] for the wands and horns we carry."""
        found = []
        for letter, what in self.inventory.items():
            if re.search(r"\bwand\b", what):
                found.append((letter, "zap", what))
            elif re.search(r"\bhorn\b", what) and not re.search(r"plenty|unicorn", what):
                found.append((letter, "apply", what))
        return found

    def usable_ray_items(self):
        return sorted((t for t in self.ray_items() if t[0] in LETTERS and t[0] not in self.spent), key=lambda t: t[1] != "zap")

    # what the model reads
    def situation(self):
        parts = []
        if self.message:
            parts.append(f"Message: {self.message}")
        parts.append(f"You are at (x={self.pos[0]}, y={self.pos[1]}). HP {self.hp}/{self.max_hp}. Actions used: {len(self.history)} of 100.")
        parts.append(self.draw())
        if self.kind == "boxoban":
            done = len(self.boulders & self.fountains)
            parts.append(f"Boulders on fountains: {done} of {len(self.fountains)}.")
            return "\n\n".join(parts)
        lines = []
        if self.stairs:
            path = self.paths().get(self.stairs)
            lines.append(f"Stairs down at {self.stairs}: " + (f"{len(path)} steps by a known way." if path is not None else "no known way there yet."))
        else:
            lines.append("Stairs down: not seen yet.")
        if self.monsters:
            lines.append("Monsters in sight: " + ", ".join(f"{c!r} at {p}{' (next to you)' if max(abs(p[0]-self.pos[0]), abs(p[1]-self.pos[1])) == 1 else ''}" for p, c in self.monsters.items()))
            reach = sum(self.passable(add(self.pos, d)) for d in NAMES)
            spot = self._cover()
            if self._open() and spot:
                lines.append(f"You are in the open: monsters can come at you from {reach} squares. The nearest narrow corridor cell is {spot}, {len(self.paths()[spot])} steps.")
        if self.items:
            lines.append("Items seen: " + ", ".join(f"{c!r} at {p}" for p, c in self.items.items()))
        lines.append(f"Unexplored edges left: {len(self.frontiers() & set(self.paths()))}.")
        parts.append("\n".join(lines))
        parts.append("What the game calls the things in sight:\n" + self.language)
        if self.kind == "quest":
            parts.append(self._quest_notes())
        if self.history:
            parts.append("Last actions: " + ", ".join(self.history[-15:]))
        return "\n\n".join(parts)

    def _quest_notes(self):
        lines = ["Inventory:"] + [f"  {k}: {v}{' (no charges left)' if k in self.spent else ''}" for k, v in self.inventory.items()]
        tools = self.ray_items()
        if tools:
            lines.append("Wands and horns you carry: " + "; ".join(f"{w} (letter {k}, {'can be typed' if k in LETTERS else 'cannot be typed, so it cannot be used'})" for k, _, w in tools))
        lines.append(self._letter_note())
        if "}" in self.terrain.values():
            options = self.lava_options()[:5]
            if options:
                lines.append("Straight lines across the lava from cells you can reach, for a ray:")
                for unsafe, partial, _, steps, stand, name, lava, wall in options:
                    lines.append(f"  from {stand} fire {name}: {steps} steps away, crosses {lava} lava square(s)" + (f", a wall {wall} squares off may bounce the ray back into you" if unsafe else ""))
        for stand_name, (steps, wall, hit) in self.lines_of_fire().items():
            lines.append(f"In a straight line {stand_name} of you: {hit} monster(s), the first {steps} squares off" + (f"; a wall {wall} squares off may bounce the ray back into you" if wall and wall < SAFE_RAY else ""))
        return "\n".join(lines)

    def _letter_note(self):
        """An item is used by typing its inventory letter, and only some letters are among the actions."""
        nxt = self._next_letter()
        after = chr(ord("a") + (ord(nxt) - ord("a") + 1) % 26)
        can = lambda k: "can be typed" if k in LETTERS else "cannot be typed"
        return (f"The next thing you pick up gets letter {nxt} ({can(nxt)}), the one after it {after} ({can(after)}). "
                "An item whose letter cannot be typed cannot be used, so the order in which you pick things up matters.")

    def lines_of_fire(self):
        """direction -> (distance to the first monster, distance to the wall or None, monsters on the line)."""
        found = {}
        for d, name in NAMES.items():
            cell, n, first, hit, wall = self.pos, 0, 0, 0, None
            while n < 13:
                cell, n = add(cell, d), n + 1
                if cell in self.monsters:
                    first, hit = first or n, hit + 1
                elif self.terrain.get(cell) not in (".", "#", "}", "<", ">", "o"):
                    wall = n if cell in self.terrain else None
                    break
            if hit:
                found[name] = (first, wall, hit)
        return found

    def draw(self):
        cells = [c for c, v in self.terrain.items() if v != " "]
        x0, x1 = min(c[0] for c in cells), max(c[0] for c in cells)
        y0, y1 = min(c[1] for c in cells), max(c[1] for c in cells)
        rows = ["     " + "".join(str(x // 10) for x in range(x0, x1 + 1)), "     " + "".join(str(x % 10) for x in range(x0, x1 + 1))]
        for y in range(y0, y1 + 1):
            row = ""
            for x in range(x0, x1 + 1):
                c = (x, y)
                t = self.terrain.get(c)
                if c == self.pos:
                    row += "@"
                elif c in self.boulders:
                    row += "0" if self.kind == "boxoban" and c in self.fountains else "`"
                elif c in self.monsters:
                    row += self.monsters[c]
                elif c in self.items:
                    row += self.items[c]
                elif c in self.fountains:
                    row += "{"
                elif self.kind == "boxoban" and t in ("F", " "):
                    row += "W"
                else:
                    row += "?" if t is None else "'" if t == "o" else t
            rows.append(f"{y:>4} {row}")
        legend = (
            "@ you, ` boulder, { fountain, 0 boulder on a fountain, W wall, . floor. Column numbers are written downwards."
            if self.kind == "boxoban"
            else "@ you, . floor, # corridor, > stairs down, + closed door, ' open door, - | wall, blank rock, ? never seen, } lava. Column numbers are written downwards."
        )
        return "Map you remember:\n" + "\n".join(rows) + "\n" + legend

    def advice(self):
        if self.kind == "boxoban":
            return (
                "This is a box puzzle with a budget of 100 actions, one square per action. A boulder moves when you walk into it "
                "and the square behind it is free. Pushing by hand often traps a boulder for good, so call solve first: it searches "
                "the whole puzzle. Only if solve says there is no way, or too long a way, think about moves yourself."
            )
        text = (
            "You have 100 actions for the whole level and only reaching the stairs down counts, so do not wander. "
            "explore does the walking; use the other tools when something needs a decision. "
        )
        if self.kind == "quest":
            text += (
                "Lava (}) kills whoever walks onto it. In NetHack a ray of cold, from a wand of cold or a frost horn, turns the lava it crosses into "
                "floor, and one such square is enough to walk over. A ray also hurts every monster in its line, which is far cheaper than fighting them one by one, "
                "and it can bounce back into you from a near wall. Unidentified wands and horns are worth trying out. "
                "A narrow gap is a good place to fight, since only one monster can reach you there. "
                "Do not expect prayer to help: this early in a game it is refused."
            )
        else:
            text += (
                "Several monsters in an open room will kill you, and in a dark room more are usually coming than you can see: when one "
                "shows up there while a corridor (#) is in reach, call ambush, which falls back to where only one can reach you, then explore "
                "on when it is done. If nothing is left to explore and there are no "
                "stairs, there is a hidden door or passage: search."
            )
        return text

    # control
    def interrupt(self):
        # never stop halfway through a command that is waiting for its answer
        return None if self.expect_prompt else self.alarm

    def reflex(self):
        pending = self.message.endswith("?") or re.search(r"\? \[", self.message)
        if pending and not self.expect_prompt and "more" in self.actions:
            return "more"
        return None

    def fallback(self):
        return "wait" if "wait" in self.actions else "north"

    def start(self, tool, args):
        self.alarm = None
        self.fighting = tool in ("attack", "ambush", "hold", "step", "go_to", "use_item")
        self.expect_prompt = False
        return super().start(tool, args)

    def autopilot(self):
        def plan(tool, **args):
            return [{"tool": tool, "args": args}]

        if self.kind == "boxoban":
            return plan("solve") if not self.history else plan("step", moves=["north", "east", "south", "west"])
        paths = self.paths()
        if self.kind == "quest" and self.usable_ray_items():
            shots = [(-hit, name) for name, (first, wall, hit) in self.lines_of_fire().items() if (hit > 1 and first <= 7 or first <= 2) and not (wall and wall < SAFE_RAY)]
            if shots:
                return plan("use_item", letter=self.usable_ray_items()[0][0], direction=min(shots)[1])
        if self.adjacent:
            spot = self._cover()
            return plan("ambush") if spot and len(self.paths()[spot]) <= 6 else plan("attack")
        if self.kind == "quest":
            if not self.usable_ray_items():
                loose = [c for c, v in self.items.items() if c in paths and v in "/("]
                other = [c for c, v in self.items.items() if c in paths and v == "%"]
                if other and self._next_letter() not in LETTERS:
                    loose = other
                elif self.ray_items() and self._next_letter() not in LETTERS:
                    loose = []
                if loose:
                    return plan("take_items", x=loose[0][0], y=loose[0][1])
            if self.stairs not in paths and not self.frontiers() & set(paths):
                options = self.lava_options()
                if options and self.usable_ray_items():
                    stand, name = options[0][4], options[0][5]
                    return plan("use_item", letter=self.usable_ray_items()[0][0], direction=name) if stand == self.pos else plan("go_to", x=stand[0], y=stand[1])
        if self.stairs in paths or self.frontiers() & set(paths):
            return plan("explore")
        if any(c in paths for c in self.monsters):
            return plan("attack")
        if "search" in self.actions:
            return plan("search")
        return plan("hold", turns=5)

    def _cover(self):
        """The nearest corridor cell that only two cells lead into."""
        paths = self.paths()
        spots = [c for c in paths if self.terrain.get(c) == "#" and c not in self.monsters and sum(1 for _ in self.moves_from(c)) <= 2]
        best = min(spots, key=lambda c: len(paths[c]), default=None)
        return best

    # tools
    def _move(self, cell):
        d = (cell[0] - self.pos[0], cell[1] - self.pos[1])
        self.heading = d
        return NAMES[d]

    def _toward(self, target):
        """One action on the way to `target`."""
        path = self.paths().get(target)
        if not path:
            raise ToolFailed(f"no known way to {target}")
        first = (path[0][0] - self.pos[0], path[0][1] - self.pos[1])
        n, cell = 0, self.pos
        for step in path:
            if step != add(cell, first):
                break
            n, cell = n + 1, step
        name = "far " + NAMES[first]
        # a run stops at a wall, so it is only used when the path goes straight up to one
        line = [self.pos] + path[:n]
        if name in self.actions and n >= 3 and not self.monsters and not self.passable(add(cell, first)) and all(self.terrain.get(c) == "." for c in line):
            self.heading = first
            return name
        return self._move(path[0])

    def _finish(self):
        """One action toward the stairs. A winning step that costs no game time scores
        nothing, and a run of two or more squares always costs time."""
        s = self.stairs
        best = None
        around = self.paths(avoid=(s,))
        for d, name in NAMES.items():
            if "far " + name not in self.actions:
                continue
            cell = (s[0] - d[0], s[1] - d[1])
            for k in range(2, 6):
                if self.terrain.get(cell) != ".":
                    break
                launch = (s[0] - k * d[0], s[1] - k * d[1])
                if self.terrain.get(launch) != ".":
                    break
                if launch in around and launch not in self.monsters and (launch, d) not in self.runs_tried:
                    cost = len(around[launch]) + 1
                    if best is None or cost < best[0]:
                        best = (cost, launch, "far " + name, d)
                cell = launch
        direct = self.paths().get(s)
        if best is None or direct is None or best[0] > len(direct) + 4:
            return self._toward(s)
        _, launch, run, d = best
        if launch == self.pos:
            self.heading = d
            self.runs_tried.add((launch, d))  # a run that stops short is not tried again
            return run
        path = around[launch]
        return self._move(path[0])

    def tool_go_to(self, x, y):
        target = (int(x), int(y))
        if target == self.pos:
            return "already there"
        stuck = 0
        while self.pos != target:
            before = self.pos
            yield self._finish() if target == self.stairs else self._toward(target)
            stuck = stuck + 1 if self.pos == before else 0
            if stuck >= 4:
                raise ToolFailed(f"cannot get past: {self.message or 'something is in the way'}")
        return "arrived"

    def tool_explore(self):
        stuck, goal = 0, None
        while True:
            paths = self.paths()
            if self.stairs in paths:
                action = self._finish()
            else:
                edges = [c for c in self.frontiers() if c in paths and c != self.pos]
                door = self._locked_door(paths)
                if door and (not edges or door[0] < min(len(paths[c]) for c in edges)):
                    _, stand, d = door
                    if stand != self.pos:
                        yield self._toward(stand)
                    else:
                        self.expect_prompt = True
                        yield "kick"
                        yield NAMES[d]
                        self.expect_prompt = False
                    continue
                if not edges:
                    lava = "}" in self.terrain.values()
                    return ("nothing left to explore" + (", the stairs are seen but cannot be reached" if self.stairs else " and no stairs seen")
                            + ("; lava lies between you and the rest of what you can see" if lava else ""))
                if goal not in edges:
                    # nearest first, leaning outward: corridors that lead away from the start pay more often
                    away = lambda c: max(abs(c[0] - self.start_pos[0]), abs(c[1] - self.start_pos[1]))
                    goal = min(edges, key=lambda c: (len(paths[c]) - 0.3 * away(c), len(paths[c])))
                action = self._toward(goal)
            before = self.pos
            yield action
            stuck = stuck + 1 if self.pos == before else 0
            if stuck >= 4:
                raise ToolFailed(f"cannot get past: {self.message or 'something is in the way'}")

    def _locked_door(self, paths):
        """(actions to get it open, where to stand, direction) for the cheapest locked door we can kick."""
        if "kick" not in self.actions:
            return None
        found = []
        for door in self.locked:
            for d in ORTHOGONAL:
                stand = (door[0] - d[0], door[1] - d[1])
                if stand in paths and stand not in self.monsters:
                    found.append((len(paths[stand]) + 3, stand, d))
        return min(found, default=None)

    def _unknown_count(self, cell):
        return sum(add(cell, d) not in self.terrain for d in ORTHOGONAL)

    def tool_step(self, moves):
        if isinstance(moves, str):
            moves = [moves]
        bad = [m for m in moves if m not in self.actions or m.replace("far ", "") not in DIRS]
        if bad:
            raise ToolFailed(f"not a move here: {bad[0]!r}")
        for m in moves:
            before, boulders = self.pos, set(self.boulders)
            to = add(self.pos, DIRS.get(m, (0, 0)))
            if self.terrain.get(to) == "}":
                raise ToolFailed(f"{m} of you is {to}, which is still lava: walking there kills you")
            yield m
            if self.pos == before and self.boulders == boulders and not self.adjacent:
                raise ToolFailed(f"{m} was blocked")
        return "done"

    def _beside(self):
        return [name for d, name in NAMES.items() if add(self.pos, d) in self.monsters and name in self.actions]

    def _open(self):
        return sum(self.passable(add(self.pos, d)) for d in NAMES) > 2

    def tool_attack(self):
        for _ in range(30):
            beside = self._beside()
            if beside:
                yield beside[0]
            else:
                paths = self.paths()
                seen = [c for c in self.monsters if c in paths]
                if not seen:
                    return "no monster left in sight"
                yield self._toward(min(seen, key=lambda c: len(paths[c])))
            if self.hp < self.max_hp / 3:
                return "stopped: you are badly hurt"
            if len(self._beside()) > 1 and self._open() and self._cover():
                return "stopped: two monsters are next to you in the open; ambush falls back to where only one can reach you"
        return "still fighting"

    def tool_ambush(self):
        spot = self._cover()
        if not spot:
            raise ToolFailed("no corridor cell is known to fall back to")
        for _ in range(20):
            if self.pos == spot:
                break
            yield self._toward(spot)
        quiet = 0
        for action in self.tool_hold(30):
            yield action
            quiet = 0 if self._beside() else quiet + 1
            if quiet >= 4:
                return f"nothing has come for {quiet} actions"
        return "still fighting"

    def tool_hold(self, turns):
        home, away = self.pos, None
        for _ in range(int(turns)):
            beside = self._beside()
            if beside:
                yield beside[0]
                home, away = self.pos, None
                continue
            if self.pos != home:
                yield self._toward(home)
                continue
            if away is None or away in self.monsters or (home, away) in self.blocked:
                # shuffle toward the more enclosed side, which is usually the way we came
                options = [to for _, to in self.moves_from(home) if to not in self.monsters and to != self.stairs]
                if not options:
                    raise ToolFailed("no room to shuffle")
                away = min(options, key=lambda c: sum(self.passable(add(c, d)) for d in NAMES))
            yield self._move(away)
        return "done waiting"

    def tool_search(self):
        def walls(c):
            return sum(self.terrain.get(add(c, d), " ") in " -|" for d in ORTHOGONAL)

        def beyond(c):
            # how much never-seen space lies behind the walls around this cell
            return sum((c[0] + dx, c[1] + dy) not in self.terrain for dx in range(-6, 7) for dy in range(-3, 4))

        for _ in range(6):
            paths = self.paths()
            spots = [c for c in paths if walls(c) and c not in self.monsters]
            if not spots:
                raise ToolFailed("no place to search")
            spot = max(spots, key=lambda c: (8 * (walls(c) == 3) + min(beyond(c), 60) / 10 - len(paths[c]) / 4 - self.searched.get(c, 0), c))
            while self.pos != spot:
                yield self._toward(spot)
            known = sum(self.passable(c) for c in self.terrain)
            for _ in range(6):
                yield "search"
                self.searched[spot] = self.searched.get(spot, 0) + 1
                if sum(self.passable(c) for c in self.terrain) > known:
                    return "found a way on"
        return "found nothing yet"

    def tool_kick(self, direction):
        if direction not in DIRS:
            raise ToolFailed(f"not a direction: {direction!r}")
        target = add(self.pos, DIRS[direction])
        far = self._lava_behind(target, DIRS[direction])
        if far and target in self.items and (self.pos, direction) not in self.warned:
            self.warned.add((self.pos, direction))
            raise ToolFailed(f"not kicked: lava or water lies {far} square(s) past the item at {target}, and what is kicked into it is lost. "
                             "Kick from another side, or call this again to do it anyway")
        self.expect_prompt = True
        yield "kick"
        yield direction
        self.expect_prompt = False
        self.locked.discard(add(self.pos, DIRS[direction]))
        return self.message or "kicked"

    def _lava_behind(self, cell, d):
        """How far past `cell` in direction `d` the lava or water starts, within the reach of a strong kick."""
        for n in range(1, 9):
            cell = add(cell, d)
            if self.terrain.get(cell) == "}":
                return n
            if not self.passable(cell):
                return None
        return None

    def tool_take_items(self, x=None, y=None):
        spot = self.pos if x is None or y is None else (int(x), int(y))
        while self.pos != spot:
            yield self._toward(spot)
        have = set(self.inventory)
        yield "pickup"
        if set(self.inventory) - have:
            return "picked up " + self._gained(have)
        if "nothing here" in self.message:
            raise ToolFailed(self._nothing_here(spot))
        # a pile: shove the top item off, from a neighbour with open floor on the far side
        for _ in range(3):
            choices = []
            for d, name in NAMES.items():
                stand = (spot[0] - d[0], spot[1] - d[1])
                run, cell = 0, add(spot, d)
                while run < 4 and self.terrain.get(cell) == "." and cell not in self.monsters:
                    run, cell = run + 1, add(cell, d)
                if run and not self._lava_behind(spot, d) and stand in self.paths() and self.terrain.get(stand) == ".":
                    choices.append((d[0] != 0 and d[1] != 0, -run, len(self.paths()[stand]), stand, name))
            if not choices:
                raise ToolFailed("no room to kick the pile apart")
            _, _, _, stand, name = min(choices)
            while self.pos != stand:
                yield self._toward(stand)
            if spot not in self.items:
                raise ToolFailed(self._nothing_here(spot))
            before = set(self.items)
            self.expect_prompt = True
            yield "kick"
            yield name
            self.expect_prompt = False
            flown = [c for c in set(self.items) - before if c != spot]
            if flown:
                break
        else:
            raise ToolFailed("could not kick the pile apart")
        got = []
        for target in [spot] + flown[:1]:
            if got and self._next_letter() not in LETTERS:
                return (f"picked up {got[0]}. Left the other item lying at {target}: it would get letter {self._next_letter()}, which cannot be typed. "
                        "Something else picked up first would take that letter instead")
            if target not in self.paths():
                continue
            while self.pos != target:
                yield self._toward(target)
            have = set(self.inventory)
            yield "pickup"
            if set(self.inventory) - have:
                got.append(self._gained(have))
        return "picked up " + (", ".join(got) or "nothing")

    def _nothing_here(self, spot):
        seen = ", ".join(f"{c!r} at {p}" for p, c in self.items.items())
        return f"nothing lies at {spot}. Items on the map: {seen or 'none'}"

    def _next_letter(self):
        letters = "abcdefghijklmnopqrstuvwxyz"
        used = [letters.index(k) for k in self.inventory if k in letters]
        return letters[(max(used) + 1) % 26] if used else "a"

    def _gained(self, have):
        return ", ".join(f"{k}: {v}" for k, v in self.inventory.items() if k not in have)

    def tool_use_item(self, letter, direction):
        if direction not in DIRS:
            raise ToolFailed(f"not a direction: {direction!r}")
        verb = next((v for k, v, _ in self.ray_items() if k == letter), None)
        if not verb:
            raise ToolFailed(f"letter {letter!r} is not a wand or horn you carry")
        if letter not in LETTERS:
            raise ToolFailed(f"letter {letter} cannot be typed, so this item cannot be used")
        lava = sum(v == "}" for v in self.terrain.values())
        self.expect_prompt = True
        yield verb
        if "What do you want to" in self.message:
            yield LETTERS[letter]
        if "Improvise" in self.message:
            yield "northwest"  # sends y
        asked = "direction" in self.message
        if asked:
            yield direction
        self.expect_prompt = False
        if "Nothing happens" in self.message:
            self.spent.add(letter)
            raise ToolFailed("nothing happens: it has no charges left")
        self.blocked.clear()
        left = sum(v == "}" for v in self.terrain.values())
        return ("" if asked else "it asked for no direction. ") + f"{lava - left} lava square(s) changed. {self.message}"

    def tool_solve(self):
        floor = {c for c, v in self.terrain.items() if v in ".{<>"}
        floor |= self.boulders | {self.pos}
        for attempt in range(2):
            moves = solve(floor, self.fountains, self.boulders, self.pos)
            if moves is None:
                raise ToolFailed("found no way to solve it from here")
            left = 100 - len(self.history)
            if len(moves) > left:
                raise ToolFailed(f"the shortest way found takes {len(moves)} moves and only {left} are left")
            for move in moves:
                before, boulders = self.pos, set(self.boulders)
                yield move
                if self.pos == before and self.boulders == boulders:
                    break
            else:
                return f"carried out {len(moves)} moves"
        raise ToolFailed("a move did not go as planned")
