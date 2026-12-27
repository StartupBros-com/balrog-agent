"""NetHack, seen only as text: the 80x21 ASCII map (no colours), the named things around the
hero, the message line, the status lines and the inventory. The module remembers each level
it has walked so that tools can cross it; the model decides what is worth doing."""
import heapq
import math
import re
from collections import Counter

from ..game import Game, ToolFailed

ROWS, COLS = 21, 80
DIRS = {
    "north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0),
    "northeast": (1, -1), "northwest": (-1, -1), "southeast": (1, 1), "southwest": (-1, 1),
}
DIR_OF = {v: k for k, v in DIRS.items()}
COMPASS = [
    "north", "northnortheast", "northeast", "eastnortheast", "east", "eastsoutheast", "southeast", "southsoutheast",
    "south", "southsouthwest", "southwest", "westsouthwest", "west", "westnorthwest", "northwest", "northnorthwest",
]
MONSTER_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHJKLMNOPQRSTUVWXYZ@:;'&~")
ITEM_CHARS = set(")[=\"(%!?/$*,")
NOT_MONSTER = re.compile(
    r"wall|corner|door|floor|dark area|stair|corridor|fountain|sink|altar|grave|throne|water|lava|trap|boulder|"
    r"gold piece|corpse|unexplored|iron bars|tree|ice|cloud"
)
# Hitting these with a weapon or a bare hand hurts or worse.
NO_MELEE = ("floating eye", "gas spore", "cockatrice", "chickatrice", "acid blob", "green mold", "red mold",
            "brown mold", "yellow mold", "blue jelly", "spotted jelly", "ochre jelly")
# Worth a second look by the model when one comes close.
DANGER = (
    "soldier ant", "fire ant", "giant ant", "killer bee", "queen bee", "leocrotta", "winged gargoyle", "owlbear",
    "troll", "ogre", "wraith", "mind flayer", "dragon", "vampire", "golem", "water moccasin", "python", "cobra",
    "pit viper", "tiger", "warhorse", "minotaur", "gas spore", "floating eye", "cockatrice", "mumak", "rothe",
    "werewolf", "wererat", "werejackal", "nymph", "leprechaun", "mimic", "unicorn", "mordor orc", "uruk-hai",
    "orc-captain", "bugbear", "warg", "winter wolf", "hell hound", "xorn", "umber hulk", "hill giant", "stone giant",
    "fire giant", "frost giant", "storm giant", "ettin", "lich", "demon",
    "naga", "purple worm", "disenchanter", "rust monster", "black pudding", "gelatinous cube", "quantum mechanic",
)
PEACEFUL_KINDS = ("shopkeeper", "priest", "watchman", "watch captain", "oracle")
CONDITIONS = ("Stone", "Slime", "Strngl", "FoodPois", "TermIll", "Ill", "Blind", "Stun", "Conf", "Hallu")
HUNGER = ("Satiated", "Hungry", "Weak", "Fainting", "Fainted")
FOOD = re.compile(r"\b(food ration|apple|orange|banana|carrot|pear|melon|fortune cookie|candy bar|cream pie|pancake|"
                  r"lembas wafer|cram ration|k-ration|c-ration|slime mold|kelp frond|lump of royal jelly|egg|tin|meatball|clove of garlic)s?\b"
                  r"(?! whistle| opener)")
DIGGER = re.compile(r"pick-axe|mattock")
BURDEN = ("Burdened", "Stressed", "Strained", "Overtaxed", "Overloaded")
# Corpses that are safe to eat while fresh, as the game's source has it.
SAFE_CORPSES = ("lichen", "lizard", "newt", "gecko", "iguana", "jackal", "coyote", "fox", "sewer rat", "giant rat", "rothe",
                "pony", "horse", "warhorse", "wolf", "jaguar", "lynx", "panther", "tiger", "rock mole", "wumpus", "mumak")
# Shown to the model: what the benchmark's score pays for.
SCORE = ("What counts is the larger of two values. By deepest dungeon level: 10 = 0.13, 12 = 0.21, 15 = 0.31, 20 = 0.38, "
         "25 = 0.47, 30 = 0.69. By experience level: 7 = 0.05, 10 = 0.13, 20 = 0.38, 30 = 0.69.")
WALLS = ("|", "-")


def compass(dx, dy):
    return COMPASS[int((math.degrees(math.atan2(dx, -dy)) % 360 + 11.25) // 22.5) % 16]


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def around(p, orthogonal=False):
    for dx, dy in DIRS.values():
        if orthogonal and dx and dy:
            continue
        x, y = p[0] + dx, p[1] + dy
        if 0 <= x < COLS and 0 <= y < ROWS:
            yield (x, y)


class Level:
    def __init__(self, depth):
        self.depth = depth
        self.t = [[" "] * COLS for _ in range(ROWS)]
        self.doors = set()
        self.walls = set()  # squares that looked like doorways and turned out solid
        self.visited = set()
        self.searched = {}
        self.blocked = {}  # (from, to) -> failed moves
        self.stuck = set()  # boulders that will not move
        self.links = {}  # stair position -> the level it leads to
        self.undiggable = False
        self.law = False  # a town watch has been seen here
        self.dead_end = False  # explored through without a way further down
        self.warned = set()

    def at(self, p):
        return self.t[p[1]][p[0]]

    def put(self, p, c):
        self.t[p[1]][p[0]] = c

    def find(self, c):
        return [(x, y) for y in range(ROWS) for x in range(COLS) if self.t[y][x] == c]

    def looks_like_mines(self):
        floor = sum(row.count(".") for row in self.t)
        return 3 <= self.depth <= 13 and floor > 150 and sum(row.count("#") for row in self.t) < 8 and not self.find("+")


class NetHack(Game):
    name = "nethack"
    TOOLS = {
        "descend": ("levels=1, rest_below=0.6", "explore as needed, walk to the stairs down and go down; with levels>1 it returns on each new level; never attacks; eats your food when Hungry, and when HP is under rest_below of maximum rests with nothing near before going on"),
        "explore": ("", "explore the whole of this level (finds other staircases and items) without going down"),
        "take_stairs": ("x, y", "walk to the staircase at x,y on the map and use it (up or down)"),
        "go_up": ("levels=1", "walk to a known staircase up and climb it, `levels` times (the way out of a dead-end branch)"),
        "dig_down": ("levels=1", "with a pick-axe or mattock in the inventory, dig through the floor; with levels>1 it returns on each new level"),
        "walk_to": ("x, y", "walk to a map position"),
        "pickup": ("x, y, name=''", "walk to x,y and pick up what is there (name picks one item out of a pile)"),
        "attack": ("", "melee the hostile monsters that are adjacent or close, letting them come to you first, until none is near or you lose much HP"),
        "rest": ("turns=50", "stay put and rest until hit points are full; also works next to a monster; stops if you are hurt"),
        "search": ("turns=20", "search around you for hidden doors and passages"),
        "pray": ("", "pray to your god for help"),
        "elbereth": ("wait=5, blade=False", "write Elbereth where you stand, then stay on it `wait` turns; many monsters will not attack you. Next to a monster it will not use a blade (slower, you may be hit meanwhile) unless blade=true"),
        "eat": ("letter='', floor=False", "eat the inventory item with that letter (no letter: any packaged food you carry), or with floor=True what lies where you stand"),
        "use": ("verb, letter='', direction=''", "quaff, read, zap, cast, fire (your quivered ammunition, give a direction), apply, wear, wield, puton, takeoff, remove, drop, throw, quiver, engrave or enhance; with the item letter (for cast: the spell letter, a is your first spell) and a direction (north.. , up, down, self) if asked"),
        "keys": ("actions: list", "send these raw game actions one by one, to step away from or around a monster, or for anything the other tools cannot do; a whole word is typed out at a text prompt; stops at new danger"),
    }

    def __init__(self, instruction):
        # The stock instruction lists single keys and how to type them; the model here chooses tools instead.
        super().__init__("You are an agent playing NetHack. Your goal is to get as far as possible in the game.")
        self.level = None
        self.pos = (0, 0)
        self.status = {"depth": 1, "hp": 1, "maxhp": 1, "pw": 0, "maxpw": 0, "ac": 10, "xl": 1, "turn": 0, "extra": ""}
        self.role = ""
        self.message = ""
        self.messages = []
        self.inventory = {}
        self.things = []  # (name, distance word, [directions])
        self.monsters = []  # (pos, char, name)
        self.boulders = set()
        self.menu = []
        self.prompting = False
        self.expecting = False
        self.refused = {}  # pos -> turn a peaceful monster was spared there
        self.alert = None
        self.last_prayer = None
        self.stall = 0
        self.stall_told = False
        self.unstick = 0
        self.hp_alarm = 0
        self.fails = 0
        self.ate = -99
        self.weapon = None
        self.ward = None  # (square, turn) where Elbereth was last written
        self.diggers_seen = False
        self.tool = ""
        self.tool_hp = 1
        self.faced = Counter()  # hostiles beside us that the model already knew of when the tool began
        self.kill = None  # (name, square, turn) of our last kill beside us
        self.watched = dict(self.status)  # as last looked over: a --More-- page updates the status without a look
        self.tool_squares = []  # where '(' shows on the map

    # memory
    def observe(self, text, short, last_action):
        self.message = text.partition("message:\n")[2].partition("\nlanguage observation:")[0].strip()
        if "Really attack" in self.message and last_action not in DIRS:
            self.message = ""  # only a step raises it; after that it is left over on the screen
        if self.message:
            self.messages = (self.messages + [self.message.replace("\n", " ")])[-8:]
        seen = text.partition("language observation:\n")[2].partition("\ncursor:")[0]
        cursor = text.partition("\ncursor:\n")[2].partition("\nmap:\n")[0]
        rows = text.partition("\nmap:\n")[2].split("\n")
        rows = [r.ljust(COLS) for r in rows] + [" " * COLS] * 23
        self.inventory = dict(re.findall(r"^([a-zA-Z$]): (.+)$", short, re.M))
        for letter, item in self.inventory.items():
            if "weapon in" in item and not DIGGER.search(item):
                self.weapon = letter
        old_status, old_pos, old_level = dict(self.status), self.pos, self.level
        self._read_status(rows[21], rows[22])
        role = re.search(r"Yourself an? (.+)", cursor)
        if role:
            self.role = role.group(1).strip()
        self.stall = 0 if self.status["turn"] != old_status["turn"] else self.stall + 1
        self.stall_told = self.stall_told and self.stall == 31
        grid = rows[:ROWS]
        self.menu = grid if any(re.search(r"\((end|\d+ of \d+)\)", r) for r in grid) else []
        self.prompting = bool(re.search(
            r"\[[^\]]*(yn|or \?\*|\?\*)[^\]]*\]|In what direction\?|What do you want to|Are you sure|For what do you wish|^Call |--More--|Pick up what",
            self.message))
        if "Really attack" in self.message and last_action in DIRS:
            dx, dy = DIRS[last_action]
            self.refused[(self.pos[0] + dx, self.pos[1] + dy)] = self.status["turn"]
        if self.menu or self.prompting:
            return
        m = re.search(r"\(x=(\d+), y=(\d+)\)", cursor)
        if not m:
            return
        pos = (int(m.group(1)), int(m.group(2)) - 1)
        if not (0 <= pos[0] < COLS and 0 <= pos[1] < ROWS):
            return
        self.pos = pos
        depth = self.status["depth"]
        if self.level is None:
            self.level = Level(depth)
        elif depth != self.level.depth:
            self._change_level(depth, old_pos, pos)
        killed = re.search(r"You (?:kill|destroy) the (?:poor )?([^!.]+)!", self.message)
        if killed:
            at = next((p for p, _, n in self.monsters if n == killed.group(1) and cheb(p, pos) == 1), None)
            if at:
                self.kill = (killed.group(1), at, self.status["turn"])
        self._read_things(seen)
        self._read_map(grid)
        self._note_move(last_action, old_pos, old_level)
        self._watch(old_status)

    def _read_status(self, title, line):
        m = re.search(r"Dlvl:(\d+).*?HP:(-?\d+)\((\d+)\) Pw:(\d+)\((\d+)\) AC:(-?\d+)\s+(Xp|Exp|HD):?(\d+)(?:/\d+)?(?: T:(\d+))?(.*)", line)
        if m:
            depth, hp, maxhp, pw, maxpw, ac, xl, turn = (int(v or 0) for v in m.group(1, 2, 3, 4, 5, 6, 8, 9))
            if m.group(7) == "HD":  # changed into a monster: this is its hit dice, not our level
                xl = self.status.get("xl", 1)
            self.status = dict(depth=depth, hp=hp, maxhp=maxhp, pw=pw, maxpw=maxpw, ac=ac, xl=xl, turn=turn, extra=m.group(10).strip())

    def _change_level(self, depth, old_pos, pos):
        old = self.level
        new = old.links.get(old_pos)
        if new is None or new.depth != depth:
            new = Level(depth)
            old.links[old_pos] = new
            new.links[pos] = old
        self.level = new
        self.monsters, self.refused = [], {}

    def _read_things(self, seen):
        self.things = []
        for line in seen.splitlines():
            m = re.match(r"(.+?) (adjacent|very near|near|very far|far) (.+)$", line.strip())
            if m:
                self.things.append((m.group(1), m.group(2), [d for d in re.split(r",\s*(?:and )?|\s+and ", m.group(3)) if d]))

    def _name_at(self, p, char):
        dx, dy = p[0] - self.pos[0], p[1] - self.pos[1]
        d, adjacent = compass(dx, dy), cheb(p, self.pos) == 1
        best = None
        for name, dist, dirs in self.things:
            if NOT_MONSTER.search(name) and "were" not in name:
                continue
            if (dist == "adjacent") != adjacent:
                continue
            for other in dirs:
                if other in COMPASS:
                    gap = abs(COMPASS.index(other) - COMPASS.index(d))
                    gap = min(gap, 16 - gap)
                    if gap <= (0 if adjacent else 1) and (best is None or gap < best[0]):
                        best = (gap, name)
        return best[1] if best else f"unidentified '{char}'"

    def _read_map(self, grid):
        level, monsters, boulders = self.level, [], set()
        self.tool_squares = [(x, y) for y in range(ROWS) for x in range(COLS) if grid[y][x] == "("]
        for y in range(ROWS):
            for x in range(COLS):
                c, p = grid[y][x], (x, y)
                if c == " ":
                    continue
                known = level.t[y][x]
                if p == self.pos:
                    if known == "+":
                        level.doors.add(p)
                    if known in (" ", "|", "-", "+"):
                        level.put(p, ".")
                    continue
                if c in WALLS:
                    if p in level.visited:
                        level.doors.add(p)  # stood here, so it is an open door
                    elif p not in level.walls:
                        self._judge_door(grid, p)
                    level.put(p, "." if p in level.doors else c)
                elif c == "+":
                    wall = lambda a, b: 0 <= a < COLS and 0 <= b < ROWS and grid[b][a] in WALLS
                    if known in WALLS or (wall(x - 1, y) and wall(x + 1, y)) or (wall(x, y - 1) and wall(x, y + 1)) or p in level.doors:
                        level.doors.add(p)
                        level.put(p, "+")
                    elif known == " ":
                        level.put(p, ".")
                elif c in ".#<>{_\\^}":
                    level.put(p, c)
                elif c == "`":
                    boulders.add(p)
                    if known in (" ", "|", "-", "+"):
                        level.put(p, ".")
                else:
                    # A monster or an object hides the terrain: keep what was known there.
                    if known in (" ", "|", "-", "+"):
                        level.put(p, "#" if known == " " and any(level.at(q) == "#" for q in around(p, True)) else ".")
                    if c in MONSTER_CHARS or c == "I":
                        name = self._name_at(p, c)
                        if "statue" not in name:
                            monsters.append((p, c, name))
                            if re.search(r"watchman|watch captain", name):
                                level.law = True
        self.monsters, self.boulders = monsters, boulders
        level.visited.add(self.pos)

    def _judge_door(self, grid, p):
        """Without colour an open door looks like a piece of the other wall: '|' across a '-' wall and the reverse."""
        x, y = p

        def get(a, b):
            if not (0 <= a < COLS and 0 <= b < ROWS):
                return " "
            return grid[b][a] if grid[b][a] in ".#|-+" else self.level.t[b][a]

        sides, ends = (get(x - 1, y), get(x + 1, y)), (get(x, y - 1), get(x, y + 1))
        if grid[y][x] == "|":
            sides, ends = ends, sides
        # `sides` run along the wall a '-' door would sit in, `ends` across it
        if any(c in WALLS for c in sides):
            self.level.doors.discard(p)
        elif any(c in WALLS for c in ends) or "#" in sides:
            self.level.doors.add(p)

    def _note_move(self, action, old_pos, old_level):
        if action not in DIRS or old_level is not self.level:
            return
        dx, dy = DIRS[action]
        target = (old_pos[0] + dx, old_pos[1] + dy)
        msg = self.message
        if "boulder" in msg and "in vain" in msg:
            self.level.stuck.add(target)
        if "You try to move the boulder" in msg:
            self.level.stuck.add(target)
        if self.pos != old_pos or not (0 <= target[0] < COLS and 0 <= target[1] < ROWS):
            return
        if any(p == target for p, _, _ in self.monsters) or re.search(r"caught|trap|\bpit\b|web|hit|miss|kill|destroy", msg):
            return
        if re.search(r"door is locked|door resists|WHAM", msg):
            self.level.doors.add(target)
            self.level.put(target, "+")
            return
        if re.search(r"in the way|door opens|crashes open", msg):
            return
        if re.search(r"It's a wall|solid stone", msg):
            self.level.put(target, "|")
            self.level.walls.add(target)
            self.level.doors.discard(target)
            return
        n = 3 if re.search(r"can't move diagonally|too much to get through|squeeze", msg) else 1
        self.level.blocked[(old_pos, target)] = self.level.blocked.get((old_pos, target), 0) + n

    def _watch(self, old):
        s, level = self.status, self.level
        old, self.watched = self.watched, dict(s)
        # ask once when a fight turns serious, and once more when it turns desperate
        if s["hp"] >= s["maxhp"] * 0.7:
            self.hp_alarm = 0
        level_now = 2 if s["hp"] <= max(5, s["maxhp"] * 0.25) else 1 if s["hp"] <= s["maxhp"] * 0.5 else 0
        if s["hp"] < old["hp"] and level_now > self.hp_alarm:
            self.hp_alarm = level_now
            self.alert = f"hit points fell to {s['hp']}/{s['maxhp']}"
        for word in (HUNGER[2:] if self._food() else HUNGER[1:]) + CONDITIONS + BURDEN:
            if word in s["extra"].split() and word not in old["extra"].split():
                self.alert = f"you are now {word}"
        for p, _, name in self.monsters:
            kind = next((k for k in DANGER if re.search(rf"\b{k}s?\b", name)), None)
            if kind and "tame" not in name and cheb(p, self.pos) <= 5 and kind not in level.warned:
                level.warned.add(kind)
                self.alert = f"a {name} is close"
        if not self.diggers_seen and not self._digger():
            for name, dist, dirs in self.things:
                if DIGGER.search(name):
                    self.diggers_seen = True
                    self.alert = f"there is a {name} {dist} to the {dirs[0]}: with it you could dig down through floors"
        self._watch_danger(old)
        if re.search(r"For what do you wish", self.message):
            self.alert = "you have been granted a wish"

    def _adjacent(self):
        return Counter(n for p, _, n in self._hostiles() if cheb(p, self.pos) == 1)

    def _watch_danger(self, old):
        """A monster newly beside us, or damage: stop the tool and say what did it."""
        s = self.status
        # on Elbereth, monsters come and go without harm: only damage matters there
        new = Counter() if self.ward and self.ward[0] == self.pos and s["turn"] - self.ward[1] < 200 else self._adjacent() - self.faced
        if self.tool == "attack":
            # fighting is what was asked for: only a kind that needs a second thought stops it
            new = [n for n in new if any(k in n for k in NO_MELEE + DANGER)]
            hurt = s["hp"] < old["hp"] and self.tool_hp - s["hp"] >= max(4, s["maxhp"] * 0.25)
        else:
            lost = old["hp"] - s["hp"]
            hurt = lost > 0 and (lost >= max(3, s["maxhp"] // 8) or any(cheb(p, self.pos) <= 5 for p, _, _ in self._hostiles()))
        what = f" Last message: {' '.join(self.message.split())[:200]}" if self.message else ""
        if hurt:
            self.alert = f"hit points fell from {old['hp']} to {s['hp']} of {s['maxhp']}.{what}"
        elif new:
            self.alert = f"{', '.join(new)} is now next to you.{what}"

    def _digger(self):
        return next((k for k, v in self.inventory.items() if DIGGER.search(v)), None)

    # moving about
    def _hostiles(self):
        out = []
        for p, c, name in self.monsters:
            if "tame" in name or c == "I" or any(k in name for k in PEACEFUL_KINDS):
                continue
            if self.status["turn"] - self.refused.get(p, -99) < 30:
                continue  # it would not be attacked without asking: peaceful
            out.append((p, c, name))
        return out

    def _cost(self, a, b):
        """Turns, roughly, to step from a to the neighbouring b; None if that cannot be done."""
        level = self.level
        c = level.at(b)
        if self.status["turn"] - self.refused.get(b, -99) < 30:
            return None  # something peaceful stands there
        if c in (" ", "|", "-", "}") or b in level.stuck or level.blocked.get((a, b), 0) >= 3:
            return None
        if a[0] != b[0] and a[1] != b[1] and (a in level.doors or b in level.doors):
            return None
        cost = 1.0
        if c == "+":
            cost = 4.0
        elif c == "^":
            cost = 60.0
        if b in self.boulders:
            if a[0] != b[0] and a[1] != b[1]:
                return None
            cost += 25
        for p, ch, name in self.monsters:
            if p == b and "tame" not in name:
                cost += 40 if any(k in name for k in NO_MELEE + PEACEFUL_KINDS) else 12
            elif cheb(p, b) == 1 and any(k in name for k in ("floating eye", "gas spore")):
                cost += 8
        return cost

    def _paths(self):
        dist, prev = {self.pos: 0.0}, {}
        heap = [(0.0, self.pos)]
        while heap:
            d, a = heapq.heappop(heap)
            if d > dist[a]:
                continue
            for b in around(a):
                cost = self._cost(a, b)
                if cost is not None and d + cost < dist.get(b, 1e9):
                    dist[b], prev[b] = d + cost, a
                    heapq.heappush(heap, (d + cost, b))
        return dist, prev

    @staticmethod
    def _first_step(prev, start, goal):
        while prev.get(goal) != start:
            goal = prev[goal]
        return goal

    def _toward(self, p):
        return DIR_OF[(p[0] - self.pos[0], p[1] - self.pos[1])]

    def _fight_adjacent(self):
        """The action that hits an adjacent hostile, or None."""
        doors = self.level.doors
        for p, _, name in self._hostiles():
            diagonal = p[0] != self.pos[0] and p[1] != self.pos[1]
            if cheb(p, self.pos) == 1 and not any(k in name for k in NO_MELEE) and not (diagonal and (self.pos in doors or p in doors)):
                return self._toward(p)
        return None

    def _rearm(self):
        """Fight with a weapon, not with the pick-axe left in hand after digging."""
        if self.weapon in self.inventory and any(DIGGER.search(v) and "weapon in" in v for v in self.inventory.values()):
            yield "wield"
            if "What do you want to wield" in self.message:
                yield self.weapon

    def _step_to(self, q):
        """Yield whatever it takes to move onto the neighbouring square q once."""
        level = self.level
        d = self._toward(q)
        if level.at(q) != "+":
            yield d
            return
        yield "open"
        if "In what direction" not in self.message:
            raise ToolFailed(f"cannot open the door: {self.message}")
        yield d
        if "locked" in self.message:
            if level.law or any("shopkeeper" in n and cheb(p, q) <= 5 for p, _, n in self.monsters):
                level.stuck.add(q)
                raise ToolFailed("that door is locked, and kicking it in a town or shop would turn the watch or shopkeeper on you")
            for _ in range(12):
                yield "kick"
                if "In what direction" not in self.message:
                    break
                yield d
                if level.at(q) != "+" or "crash" in self.message:
                    break
                if re.search(r"leg|foot|no shape", self.message):
                    raise ToolFailed("could not kick the door open: " + self.message)
        if "broken" in self.message or "crash" in self.message or "no door" in self.message:
            level.put(q, ".")
        elif "door opens" in self.message:
            level.put(q, ".")

    def _walk(self, goals, fight=True, limit=400):
        """Walk to the nearest square for which goals() holds a preference; returns it, or None."""
        for _ in range(limit):
            if fight and re.search(r"Hungry|Weak|Faint", self.status["extra"]) and self._food() and self.status["turn"] - self.ate > 5:
                if not any(cheb(p, self.pos) <= 2 for p, _, _ in self._hostiles()):
                    self.ate = self.status["turn"]
                    yield from self.tool_eat(self._food())
                    continue
            want = goals()
            if self.pos in want:
                return self.pos
            dist, prev = self._paths()
            reachable = [(dist[p] + bias, p) for p, bias in want.items() if p in dist]
            if not reachable:
                return None
            goal = min(reachable)[1]
            step = self._first_step(prev, self.pos, goal)
            if fight:
                foe = next((n for p, _, n in self._hostiles() if p == step), None)
                if foe:
                    raise ToolFailed(f"a {foe} is in the way at {step}: attack it or go another way")
            yield from self._step_to(step)
        raise ToolFailed("walked a long way without getting there")

    def _frontier(self):
        level, out = self.level, {}
        for y in range(ROWS):
            for x in range(COLS):
                c, p = level.t[y][x], (x, y)
                if c == "+":
                    out[p] = 3.0
                elif c not in (" ", "|", "-", "}") and p not in level.visited and any(level.at(q) == " " for q in around(p)):
                    # corridors and doorways lead on; dim room edges rarely do
                    out[p] = 0.0 if c == "#" or p in level.doors else 1.0
        return out

    def _search_spots(self):
        level, out = self.level, {}
        unknown = lambda x, y: 0 <= x < COLS and 0 <= y < ROWS and level.t[y][x] == " "
        for y in range(ROWS):
            for x in range(COLS):
                c, p = level.t[y][x], (x, y)
                if c not in ".#<>{_":
                    continue
                score = 0.0
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    wx, wy = x + dx, y + dy
                    if not (0 <= wx < COLS and 0 <= wy < ROWS) or level.t[wy][wx] not in ("|", "-", " "):
                        continue
                    behind = sum(unknown(wx + dx * k + dy * j, wy + dy * k + dx * j) for k in range(1, 7) for j in range(-2, 3))
                    score += min(behind, 24) / 24
                if c == "#" and sum(level.at(q) not in (" ", "|", "-") for q in around(p, True)) <= 1:
                    score += 2.0
                if score:
                    out[p] = 14.0 * level.searched.get(p, 0) / 5 - 8.0 * score
        return out

    def _explore(self, done):
        """Explore until done() is true; search for hidden ways when nothing is left to walk to."""
        searches = idle = level_retries = 0
        while not done():
            idle += 1
            if idle > 1000:
                raise ToolFailed("going round in circles here")
            found = yield from self._walk(lambda: {} if done() else self._frontier())
            if done():
                return True
            if found is not None:
                self.level.visited.add(found)
                continue
            doors = self.level.find("+")
            dist, _ = self._paths()
            spots = [(bias + dist[p], p) for p, bias in self._search_spots().items() if p in dist]
            if spots:
                target = min(spots)[1]
                if (yield from self._walk(lambda: {target: 0.0})) is None:
                    self.level.searched[target] = self.level.searched.get(target, 0) + 10
                    continue
            spot = self.pos
            if not spots:
                if level_retries < 4:
                    # a monster may be in the way, or a move failed for a passing reason
                    level_retries += 1
                    self.level.blocked.clear()
                    for _ in range(8):
                        yield "search"
                    continue
                if doors:
                    raise ToolFailed(f"a door at {doors[0]} cannot be reached or opened")
                raise ToolFailed("there is nowhere left to explore or search from here; a boulder, trap or peaceful monster may block the way")
            known = set(self._frontier())
            for _ in range(5):
                yield "search"
                searches += 1
                if done() or set(self._frontier()) - known:
                    break
            for q in [spot, *around(spot)]:
                self.level.searched[q] = self.level.searched.get(q, 0) + (5 if q == spot else 2)
            if searches > 500:
                self.level.dead_end = not self.level.find(">")
                raise ToolFailed("searched a very long time without finding a way on; if this is the bottom of the Gnomish Mines, "
                                 "go_up to the level that has a second staircase down")
        return True

    # tools
    def start(self, tool, args):
        generator = super().start(tool, args)
        self.alert = None
        self.tool, self.tool_hp, self.faced = tool, self.status["hp"], self._adjacent() if self.level else Counter()
        self.expecting = tool in ("use", "eat", "keys", "pray", "elbereth", "dig_down", "pickup", "descend", "explore", "walk_to", "take_stairs", "go_up")
        return self._run(generator)

    def _run(self, generator):
        try:
            return (yield from generator)
        finally:
            self.expecting = False

    def _down_stairs(self):
        stairs = self.level.find(">")
        live = [p for p in stairs if not (p in self.level.links and self.level.links[p].dead_end)]
        return {p: 0.0 for p in live}

    def _recover(self, below):
        """Out of danger but hurt: heal up before walking into the next fight."""
        if self.status["hp"] >= self.status["maxhp"] * below or re.search(r"Weak|Faint", self.status["extra"]):
            return
        for _ in range(250):
            if self.status["hp"] >= self.status["maxhp"] * 0.85 or any(cheb(p, self.pos) <= 3 for p, _, _ in self._hostiles()):
                return
            if re.search(r"Weak|Faint", self.status["extra"]):
                return
            yield "search"

    def tool_descend(self, levels=1, rest_below=0.6):
        # one level at a time whatever is asked, so each new level is looked at
        start = self.status["depth"]
        yield from self._recover(float(rest_below))
        yield from self._explore(lambda: bool(self._reachable(self._down_stairs())) or self.status["depth"] != start)
        if self.status["depth"] == start:
            if (yield from self._walk(lambda: self._reachable(self._down_stairs()))) is None:
                raise ToolFailed("lost the way to the stairs")
            yield "down"
            if self.status["depth"] == start:
                raise ToolFailed("going down did not work: " + self.message)
        return f"went from depth {start} to depth {self.status['depth']}"

    def _reachable(self, want):
        dist, _ = self._paths()
        return {p: b for p, b in want.items() if p in dist}

    def tool_explore(self):
        level = self.level
        known = set(level.find(">"))
        try:
            yield from self._explore(lambda: self.level is not level or bool(set(self.level.find(">")) - known))
        except ToolFailed as e:
            if "nowhere" in str(e) or "long time" in str(e):
                return "explored everything that could be found"
            raise
        return f"found stairs down at {sorted(set(level.find('>')) - known)}"

    def tool_take_stairs(self, x, y):
        p = (int(x), int(y))
        kind = self.level.at(p)
        if kind not in ("<", ">"):
            raise ToolFailed(f"no known staircase at {p}")
        if (yield from self._walk(lambda: {p: 0.0})) is None:
            raise ToolFailed("no known way to that staircase")
        depth = self.status["depth"]
        yield "down" if kind == ">" else "up"
        if self.status["depth"] == depth:
            raise ToolFailed("the stairs did not take you anywhere: " + self.message)
        return f"now at depth {self.status['depth']}"

    def tool_go_up(self, levels=1):
        start = self.status["depth"]
        for _ in range(max(1, min(int(levels), 30))):
            yield from self._climb()
        return f"went up from depth {start} to depth {self.status['depth']}"

    def _climb(self):
        stairs = self.level.find("<") or [p for p, lv in self.level.links.items() if lv.depth < self.level.depth]
        if not stairs:
            raise ToolFailed("no staircase up is known here")
        depth = self.status["depth"]
        if depth <= 1:
            raise ToolFailed("going up from depth 1 leaves the dungeon")
        if (yield from self._walk(lambda: {p: 0.0 for p in stairs})) is None:
            raise ToolFailed("no known way to the staircase up")
        yield "up"
        if self.status["depth"] == depth:
            raise ToolFailed("the stairs did not take you up: " + self.message)

    def tool_walk_to(self, x, y):
        p = (int(x), int(y))
        if (yield from self._walk(lambda: {p: 0.0})) is not None:
            return "arrived"
        dist, _ = self._paths()
        near = min(dist, key=lambda q: (cheb(q, p), dist[q]))
        yield from self._walk(lambda: {near: 0.0})
        return f"there is no known way to {p}; stopped at the closest square that can be reached, {near}"

    def tool_pickup(self, x, y, name=""):
        yield from self.tool_walk_to(x, y)
        if self.pos != (int(x), int(y)):
            raise ToolFailed(f"cannot reach {(x, y)}")
        yield "pickup"
        if self.menu or "Pick up what" in self.message:
            wanted = [m.group(1) for r in self.menu for m in [re.search(r"\b([a-zA-Z]) - (.+)", r)] if m and name.lower() in m.group(2).lower()]
            for letter in wanted[:1] if name else wanted:
                yield letter
            yield "more"
            if self.menu:
                yield "space"
        return self.message or "done"

    def tool_attack(self):
        yield from self._rearm()
        waited = 0
        for _ in range(60):
            hit = self._fight_adjacent()
            if hit:
                yield hit
                continue
            near = {p: 0.0 for p, c, n in self._hostiles() if cheb(p, self.pos) <= 4 and not any(k in n for k in NO_MELEE)}
            if not near:
                return "nothing hostile is near that can safely be hit"
            if waited < 3:
                waited += 1  # let it come: a doorway or corridor lets only one reach you
                yield "search"
                continue
            want = {q: 0.0 for p in near for q in around(p) if self.level.at(q) not in (" ", "|", "-", "}")}
            dist, prev = self._paths()
            options = [(dist[p], p) for p in want if p in dist and p != self.pos]
            if not options:
                yield "wait"
                continue
            yield from self._step_to(self._first_step(prev, self.pos, min(options)[1]))
        return "still fighting"

    def tool_rest(self, turns=50):
        for i in range(max(1, min(int(turns), 300))):
            if self.status["hp"] >= self.status["maxhp"] and i:
                return "hit points are full"
            yield "search"
        return f"rested, HP {self.status['hp']}/{self.status['maxhp']}"

    def tool_search(self, turns=20):
        for _ in range(max(1, min(int(turns), 100))):
            yield "search"
            if re.search(r"You find", self.message):
                return self.message
        self.level.searched[self.pos] = self.level.searched.get(self.pos, 0) + int(turns)
        return "found nothing"

    def tool_pray(self):
        self.last_prayer = self.status["turn"]
        yield "pray"
        if "Are you sure" in self.message:
            yield "y"
        return self.message

    def _stylus(self, blade=True):
        """An item to write with: fingers need '-', which the benchmark does not offer."""
        patterns = (r"athame", r"\b(arrows?|ya|bolts?|darts?|shuriken|boomerang|mace|club|aklys|flail|quarterstaff|staff|bow|yumi|sling|war hammer)\b",
                    r"\bgems?\b|\bstones?\b|\brocks?\b", r"dagger|knife|sword|scalpel|axe|spear|saber|katana")
        for pattern in patterns if blade else patterns[:-1]:
            for k, v in self.inventory.items():
                if re.search(pattern, v) and "being worn" not in v and "pick-axe" not in v and not re.search(r"wand of|spellbook|scroll|potion", v):
                    return k
        return None

    def tool_elbereth(self, wait=5, blade=False):
        accepted = str(blade).lower() == "true"
        stylus = self._stylus(blade=False) or (self._stylus() if accepted or not self._adjacent() else None)
        if not stylus:
            if self._stylus():
                raise ToolFailed("only a blade to write with: it is slower and you may be hit meanwhile; call elbereth with blade=true to accept that")
            raise ToolFailed("nothing to write with quickly: a blade takes many turns and leaves you helpless while a monster is next to you")
        yield "engrave"
        if "What do you want to write with" not in self.message:
            raise ToolFailed("cannot write here: " + self.message)
        yield stylus
        for _ in range(3):
            if "add to the current" in self.message:
                yield "n"
            elif "What do you want to" not in self.message and re.search(r"You (write|engrave|burn|wipe)", self.message):
                yield "more"  # the prompt is on a second page that the message does not show
        if not re.search(r"What do you want to (write|engrave|burn|scrawl|add)", self.message):
            raise ToolFailed("could not start writing: " + self.message)
        for ch in "Elbereth":
            yield ch
        yield "more"
        self.ward = (self.pos, self.status["turn"])
        for _ in range(max(0, min(int(wait), 100))):
            yield "search"
        return "wrote Elbereth and waited on it (attacking or moving spoils it)"

    def tool_eat(self, letter="", floor=False):
        if not floor and not letter:
            letter = self._food() or ""
            if not letter:
                raise ToolFailed("you carry no packaged food; eat a fresh harmless corpse with floor=True, or pray once you are Weak")
        if not floor and letter not in self.inventory:
            raise ToolFailed(f"nothing in the inventory has letter {letter!r}")
        yield "eat"
        while "eat it?" in self.message or "eat one?" in self.message:
            yield "y" if floor else "n"
            if floor:
                break
        if "What do you want to eat" in self.message:
            if floor:
                yield "esc"
                raise ToolFailed("there is nothing to eat here")
            yield letter
        for _ in range(3):
            if "Continue eating" in self.message or "Stop eating" in self.message:
                yield "y" if "Stop" in self.message else "n"
        return self.message

    def tool_use(self, verb, letter="", direction=""):
        verbs = ("quaff", "read", "zap", "cast", "fire", "apply", "wear", "wield", "puton", "takeoff", "remove", "drop", "throw", "quiver", "engrave", "enhance")
        if verb not in verbs:
            raise ToolFailed(f"verb must be one of {', '.join(verbs)}")
        if letter and letter not in self.inventory and verb != "cast":
            raise ToolFailed(f"nothing in the inventory has letter {letter!r}")
        yield verb
        for _ in range(5):
            m = self.message
            if re.search(r"(drink from|dip .* into) the", m):
                yield "n"
            elif ("What do you want to" in m or "Cast which spell" in m or (verb == "cast" and self.menu)) and letter:
                yield letter
                letter = ""
            elif "In what direction" in m and direction:
                yield {"self": "wait", ".": "wait", ">": "down", "<": "up"}.get(direction, direction)
                direction = ""
            else:
                break
        return self.message or "done"

    def tool_dig_down(self, levels=1):
        pick = self._digger()
        if not pick:
            raise ToolFailed("you carry no pick-axe or mattock")
        if self.level.undiggable:
            raise ToolFailed("the floor of this level cannot be dug")
        start = self.status["depth"]
        yield from self._recover(0.6)
        for _ in range(20):
            if self.level.at(self.pos) in "<>{_\\" or self.pos in self.level.doors:
                spot = {q: 0.0 for q in around(self.pos) if self.level.at(q) in (".", "#") and q not in self.level.doors}
                yield from self._walk(lambda: spot)
            yield "apply"
            if "What do you want to use" not in self.message:
                raise ToolFailed("could not apply the pick-axe: " + self.message)
            yield pick
            for _ in range(3):
                if "In what direction" in self.message:
                    break
                if re.search(r"welded|cannot|can't", self.message):
                    raise ToolFailed(self.message)
                yield "wait"
            if "In what direction" not in self.message:
                continue
            yield "down"
            if "too hard" in self.message:
                self.level.undiggable = True
                raise ToolFailed("the floor here is too hard to dig; use the stairs")
            if self.status["depth"] != start:
                break
        if self.status["depth"] == start:
            raise ToolFailed("digging got nowhere: " + self.message)
        yield from self._rearm()
        return f"dug from depth {start} to depth {self.status['depth']}"

    def tool_keys(self, actions=None):
        if not isinstance(actions, list):
            raise ToolFailed("actions must be a list")
        for a in self._expand(actions)[:40]:
            a = {"enter": "more", "return": "more", "comma": "pickup", "period": "wait", "escape": "esc"}.get(str(a), str(a))
            if a in ("-", "minus"):
                yield "esc"
                raise ToolFailed("'-' (bare fingers) cannot be typed in this game; write with an item, as the elbereth tool does")
            if a not in DIRS and len(a) != 1 and a not in (
                "up down wait more esc space apply call cast chat close dip drop droptype eat engrave enhance fire fight force "
                "inventory invoke jump kick look loot monster offer open pay pickup pray puton quaff quiver read remove rub search swap takeoff "
                "takeoffall throw turnundead twoweapon untrap wear wield wipe zap zero one two three".split()
            ):
                raise ToolFailed(f"not an action: {a!r}")
            yield {">": "down", "<": "up", ".": "wait", " ": "space", ",": "pickup"}.get(a, a)
        return self.message or "done"

    def _expand(self, actions):
        """Accept what the model writes for a count ("10.") or for typed text ("Elbereth\\n")."""
        out = []
        typing = re.search(r"What do you want to (write|engrave|burn|scrawl|add)|For what do you wish|^Call ", self.message)
        for a in map(str, actions):
            count = re.fullmatch(r"(\d+) ?(\.|s|search|wait)", a)
            word = a.rstrip("\r\n")
            if count:
                out += [{".": "wait", "s": "search"}.get(count[2], count[2])] * min(int(count[1]), 40)
            elif a.lower() in ("esc", "escape", "enter", "return", "more", "space", "wait"):  # keys, also where text is typed
                out.append(a.lower())
            elif len(word) > 1 and (typing or word != a or word.lower() == "elbereth"):
                out += [*word, "more"]
            elif a in ("\n", "\r"):
                out.append("more")
            else:
                out.append(a)
        return out

    # control
    def reflex(self):
        msg = self.message
        if 'who are you?"' in msg:
            # a vault guard wants a typed name; nothing else is accepted until it is given
            return "a" if msg.rstrip().endswith("-") else "more"
        if self.stall > 40:
            self.stall = 36
            self.unstick += 1
            return ("more", "esc", "space", "search")[self.unstick % 4]
        if "Really attack" in msg:
            return "n"
        if "Still climb?" in msg:
            return "n"
        if "--More--" in msg:
            return "more"
        if self.expecting:
            return None
        if 6 <= self.stall and self.stall % 3 == 0 and not self.prompting:
            return "more"  # a second page of a message can wait unseen for this key
        if self.menu:
            return "space"
        if "Stop eating" in msg or "Die?" in msg:
            return "y" if "Stop" in msg else "n"
        if re.search(r"\[[^\]]*yn", msg):
            return "n"
        if self.prompting and "For what do you wish" not in msg:
            return "esc"
        return None

    def interrupt(self):
        alert, self.alert = self.alert, None
        if self.stall == 31 and not self.stall_told:
            self.stall_told = True  # said once, or it would stop every new plan too
            return "no game time is passing: " + self.message
        return alert

    def fallback(self):
        return "esc" if (self.prompting or self.menu) else "search"

    def _food(self):
        return next((k for k, v in self.inventory.items() if FOOD.search(v) and "tinning" not in v and "opener" not in v), None)

    def _prayer_note(self):
        s = self.status
        since = s["turn"] - self.last_prayer if self.last_prayer is not None else None
        trouble = s["hp"] <= 5 or s["hp"] * 7 <= s["maxhp"] or re.search(r"Weak|Faint|Stone|Slime|Strngl|FoodPois|Ill", s["extra"])
        waited = s["turn"] >= 300 if since is None else since >= 1000
        when = "you have not prayed yet" if since is None else f"you last prayed {since} turns ago"
        verdict = ("a prayer is very likely to work NOW" if trouble and waited else
                   "you are not in serious trouble, so a prayer would fix little and may anger your god" if not trouble else
                   "you are in trouble but it may be too soon; pray only if you would die anyway")
        return f"Prayer: {when}; {verdict}."

    def situation(self):
        s, level = self.status, self.level
        if level is None or self.menu or self.prompting:
            return "Message: " + self.message + ("\n" + "\n".join(r.strip() for r in self.menu if r.strip()) if self.menu else "")
        x, y = self.pos
        out = [
            f"You are a {self.role}. Dungeon depth {s['depth']}, experience level {s['xl']}, turn {s['turn']}. HP {s['hp']}/{s['maxhp']}, "
            f"power {s['pw']}/{s['maxpw']}, AC {s['ac']}. Status: {s['extra'] or 'fine'}.",
            self._prayer_note(),
            "Last messages: " + " | ".join(self.messages[-4:]),
        ]
        dist, _ = self._paths()
        for c, label in ((">", "Stairs down"), ("<", "Stairs up")):
            found = level.find(c)
            if found:
                out.append(f"{label}: " + ", ".join(f"({a},{b})" + (" reachable" if (a, b) in dist else " no known way") + (f" to depth {level.links[(a, b)].depth}" if (a, b) in level.links else "") for a, b in found))
        if level.looks_like_mines():
            out.append("This level looks like the Gnomish Mines (open cave walls, no corridors).")
        if self._digger() and not level.undiggable:
            out.append("You carry a digging tool: dig_down is the fastest way down.")
        out += self._worth_knowing()
        if level.undiggable:
            out.append("The floor of this level cannot be dug.")
        out.append(f"You are at x={x}, y={y}.")
        mons = []
        for p, c, name in sorted(self.monsters, key=lambda m: cheb(m[0], self.pos))[:12]:
            note = ", DO NOT MELEE" if any(k in name for k in NO_MELEE) else ""
            note += ", spared as peaceful" if s["turn"] - self.refused.get(p, -99) < 30 else ""
            mons.append(f"{name} '{c}' at ({p[0]},{p[1]}), {cheb(p, self.pos)} away {compass(p[0] - x, p[1] - y)}{note}")
        out.append("Creatures in sight: " + ("; ".join(mons) or "none"))
        things = [f"{n} {d} {', '.join(dirs)}" for n, d, dirs in self.things
                  if not re.search(r"wall|corner|door|dark area|floor", n) and not any(n == m[2] for m in self.monsters)]
        if things:
            out.append("Also seen: " + "; ".join(things[:12]))
        view = [row[:] for row in level.t]
        for p in self.boulders:
            view[p[1]][p[0]] = "`"
        for p, c, _ in self.monsters:
            view[p[1]][p[0]] = c
        view[y][x] = "@"
        used_rows = [r for r in range(ROWS) if "".join(view[r]).strip()]
        used_cols = [c for c in range(COLS) if any(view[r][c] != " " for r in range(ROWS))]
        x0, x1 = used_cols[0], used_cols[-1]
        head = f"Map you have seen (top-left corner is x={x0}, y={used_rows[0]}; '+' closed door, '>' down, '<' up, '^' trap, '`' boulder):"
        out.append(head + "\n" + "\n".join(f"{r:>2} " + "".join(view[r][x0 : x1 + 1]) for r in range(used_rows[0], used_rows[-1] + 1)))
        out.append("Inventory:\n" + "\n".join(f"{k}: {v}" for k, v in self.inventory.items()))
        return "\n\n".join(out[:3]) + "\n" + "\n".join(out[3:])

    def _worth_knowing(self):
        s, out = self.status, []
        out.append(f"You are at depth {s['depth']} and experience level {s['xl']}. {SCORE}")
        if not self._digger():
            for name, dist, dirs in self.things:
                if DIGGER.search(name) and dirs:
                    at = [p for p in self.tool_squares if compass(p[0] - self.pos[0], p[1] - self.pos[1]) == dirs[0]]
                    where = f" at ({at[0][0]},{at[0][1]})" if at else ""
                    out.append(f"In sight: a {name}, {dist} to the {dirs[0]}{where}. It is a digging tool: with it a level takes a few turns instead of a search for stairs.")
                    break
        if self.kill and self.kill[0] in SAFE_CORPSES and s["turn"] - self.kill[2] <= 30 and "Satiated" not in s["extra"]:
            name, (x, y), turn = self.kill
            out.append(f"You killed a {name} at ({x},{y}) {s['turn'] - turn} turns ago. If it left a corpse, it is safe to eat while fresh: walk_to there, then eat(floor=true).")
        return out

    def advice(self):
        return (
            "How to score: only the deepest dungeon level reached (or your experience level, whichever is worth more) counts, and it is kept even if you die later. "
            "Depth 5 is worth 0.03, 8 is 0.07, 10 is 0.13, 12 is 0.21, 15 is 0.31, 20 is 0.38, 30 is 0.69. So go DOWN: use `descend` with several levels, and do not stop to loot, "
            "explore side areas or hunt monsters. Monsters get harder as you go, but running down stairs is usually safer than fighting.\n"
            "Staying alive: keep food and eat when Hungry (never wait until Fainting). Out of food, a corpse you have just killed can be eaten where it lies "
            "(eat floor=True): lichen, jackal, rat, iguana, gecko and newt are safe; never kobolds, zombies, mummies, bats or anything you were not the one to kill just now. Do not melee floating eyes, gas spores, cockatrices or molds. Do not attack peaceful creatures. "
            "When badly hurt: drink a healing potion (use quaff), cast a healing spell, write Elbereth and rest on it, step away and rest, or take stairs up or down. "
            "You cannot write with your fingers here; the elbereth tool writes with an item (a blade is slow). "
            "Pray only in serious trouble (HP below 1/7 of maximum or under 6, Weak with no food, or deadly illness), not in the first 300 turns, and not again for 1000 turns. A prayer at the wrong time often kills you. "
            "Wands and scrolls can help: a wand of digging zapped down drops you a level.\n"
            "A pick-axe or dwarvish mattock is very valuable: `dig_down` goes down a level in a few turns without looking for stairs. Dwarves ('h') in the Gnomish Mines often carry one. "
            "The Mines are a side branch (a second staircase down on depth 2-4) that ends around depth 10-13; if you find a dead end there, climb back and take the other stairs.\n"
            "Fight several enemies from a doorway or corridor, not in the open. A room crowded with monsters (throne room, zoo, barracks) is one to back out of. "
            "Kill at range when you can (fire, throw, zap) what is dangerous to touch.\n"
            "The tools walk and open doors but never attack on their own. They stop and ask you when a monster comes next to you, when you are hurt, "
            "on a new level or a new status word, so that you choose: attack(), step away with keys, write Elbereth, take stairs, dig, eat or pray. "
            "A weak monster is usually best killed with attack() before going on; from a fast or strong one, leave early, while HP is still high. Coordinates are x to the right, y downward."
        )

    def autopilot(self):
        s = self.status
        hp, maxhp = s["hp"], s["maxhp"]
        food = self._food()
        adjacent = [n for p, _, n in self._hostiles() if cheb(p, self.pos) == 1]
        ready = s["turn"] >= 300 if self.last_prayer is None else s["turn"] - self.last_prayer >= 1000
        if (hp <= 5 or hp * 7 <= maxhp or re.search(r"Weak|Faint", s["extra"]) and not food) and ready:
            return [{"tool": "pray"}]
        if food and re.search(r"Hungry|Weak|Faint", s["extra"]):
            return [{"tool": "eat", "args": {"letter": food}}]
        heal = next((k for k, v in self.inventory.items() if "of healing" in v or "extra healing" in v), None)
        if hp < maxhp * 0.35 and heal:
            return [{"tool": "use", "args": {"verb": "quaff", "letter": heal}}]
        if hp < maxhp * 0.5:
            if adjacent:
                if self._stylus(blade=False) and self.status["turn"] - getattr(self, "_wrote", -99) > 40:
                    self._wrote = self.status["turn"]
                    return [{"tool": "elbereth", "args": {"wait": 15}}]
                return [{"tool": "attack"}]
            return [{"tool": "rest", "args": {"turns": 60}}]
        if any(any(k in n for k in NO_MELEE) for n in adjacent):
            return [{"tool": "search", "args": {"turns": 5}}]
        if adjacent:
            return [{"tool": "attack"}]
        failed = self.fails_recently()
        if self._digger() and not self.level.undiggable and s["depth"] >= 2 and not failed:
            return [{"tool": "dig_down", "args": {"levels": 5}}]
        if failed:
            return [{"tool": "go_up"}] if self.fails % 4 == 0 and s["depth"] > 1 else [{"tool": "search", "args": {"turns": 20}}]
        return [{"tool": "descend", "args": {"levels": 30}}]

    def fails_recently(self):
        same = getattr(self, "_auto", None) == (self.status["depth"], self.pos)
        self._auto = (self.status["depth"], self.pos)
        self.fails = self.fails + 1 if same else 0
        return self.fails % 2 == 1
