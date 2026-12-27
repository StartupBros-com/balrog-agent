"""Crafter: keep a map by dead reckoning, and give the model tools that walk, gather, build, fight and shelter."""
import heapq
import math
import re

from ..game import Game, ToolFailed
from .crafter_map import CREATURES, MATERIALS, WALKABLE, WINDOW, Map, add, dist, parse

MOVE = {(-1, 0): "Move West", (1, 0): "Move East", (0, -1): "Move North", (0, 1): "Move South"}
DIRS = list(MOVE)
HOSTILE = ("zombie", "skeleton")
DIG = ("stone", "coal", "iron", "diamond")  # solid, and open ground once collected with a wood pickaxe
PICK_FOR = {"tree": None, "water": None, "grass": None, "stone": "wood_pickaxe", "coal": "wood_pickaxe", "iron": "stone_pickaxe", "diamond": "iron_pickaxe"}
GAIN = {"wood": "tree", "stone": "stone", "coal": "coal", "iron": "iron", "diamond": "diamond", "drink": "water", "sapling": "grass"}
MAKE = {
    "wood_pickaxe": ({"wood": 1}, False), "wood_sword": ({"wood": 1}, False),
    "stone_pickaxe": ({"wood": 1, "stone": 1}, False), "stone_sword": ({"wood": 1, "stone": 1}, False),
    "iron_pickaxe": ({"wood": 1, "coal": 1, "iron": 1}, True), "iron_sword": ({"wood": 1, "coal": 1, "iron": 1}, True),
}
PLACE = {"table": ({"wood": 2}, ("grass", "sand", "path")), "furnace": ({"stone": 4}, ("grass", "sand", "path")),
         "stone": ({"stone": 1}, ("grass", "sand", "path", "water", "lava")), "plant": ({"sapling": 1}, ("grass",))}
ALL_ACHIEVEMENTS = (
    "collect_wood place_table make_wood_pickaxe make_wood_sword collect_sapling place_plant collect_drink eat_cow wake_up "
    "collect_stone place_stone make_stone_pickaxe make_stone_sword defeat_zombie place_furnace collect_coal collect_iron "
    "make_iron_pickaxe make_iron_sword collect_diamond defeat_skeleton eat_plant"
).split()
RIPE = 310  # updates a sapling needs; it only grows while the player is within NEAR of it
NEAR = 17
EDGE = 27  # nearer the edge of the world than this, the text describes nothing
DANGER = 3  # a zombie or skeleton this close is put to the model
MAP_SIGNS = {"grass": ".", "sand": ",", "path": "_", "water": "~", "tree": "T", "stone": "S", "coal": "C", "iron": "I",
             "diamond": "D", "lava": "L", "table": "t", "furnace": "F", "zombie": "Z", "skeleton": "K", "cow": "c", "plant": "p", "arrow": "a"}
SIDES = {(0, -1): "north", (1, 0): "east", (0, 1): "south", (-1, 0): "west"}
FIGHTING = (
    "nothing fights or runs for you: you are asked when a zombie or skeleton comes within 3 steps and whenever you lose health, "
    "and you choose whether to fight, step away, wall yourself in or carry on. A zombie hurts only from the tile beside you, about every 5 steps, "
    "2 health (7 if you are asleep), and has 5 health; a skeleton has 3; your hit takes 1 bare-handed, 2 with a wood sword, 3 with a stone sword, 5 with an iron one. "
    "hunt(animal=zombie) chases and hits it; for one exact move use act. Arrows do 2 damage. "
)


class Crafter(Game):
    name = "crafter"
    TOOLS = {
        "collect": ("what: wood|stone|coal|iron|diamond|drink|sapling, count", "find the nearest source, walk (tunnelling if needed) and collect until you have count MORE of it (drink: until full)"),
        "make": ("item: wood_pickaxe|stone_pickaxe|iron_pickaxe|wood_sword|stone_sword|iron_sword", "walk to your table (and furnace) and craft it; places a new table/furnace first if none is near and you can afford it"),
        "place": ("thing: table|furnace|stone|plant", "put it on a suitable tile beside you (stone: gets the achievement, no particular spot)"),
        "hunt": ("animal: cow|zombie|skeleton", "find the nearest one, chase it and hit it until dead (cow: eats it, +6 food)"),
        "sleep": ("", "find or build a closed pocket with stone, then sleep until energy is full; safe from monsters once closed in; if it is stopped while building, calling it again carries on"),
        "tend_plant": ("", "plant a sapling if you have no plant, wall it in with stone so nothing can trample it, or eat it once it is ripe"),
        "explore": ("target: material or animal to look for, steps", "walk into unmapped ground until the target is on the map"),
        "act": ("actions: list of raw game actions", "do exactly these, 1 to 8 of them: Move North, Move South, Move East, Move West "
                "(toward a tile you cannot enter this only turns you), Do (hit or collect what you face), Noop, Place Stone"),
    }

    def __init__(self, instruction):
        super().__init__(instruction)
        self.map = Map()
        self.pos = (0, 0)
        self.facing = (0, 1)
        self.front = None
        self.sights = {}
        self.inv = {}
        self.vital = {k: 9 for k in ("health", "food", "drink", "energy")}
        self.done = set()
        self.sleeping = False
        self.plant = None
        self.plant_age = 0
        self.plant_walled = False
        self.alarm = None
        self.warned = -99
        self.hits = 0
        self.keep = set()  # walls being built: never tunnel back through them
        self.active = None
        self.home = None  # where the last shelter was
        self.failures = []
        self.cows = {}  # where cows were last seen -> step
        self.asked_near = 99  # how close a hostile was when the model was last told of one
        self.quarry = None  # what the running hunt is after
        self.starved = -99
        self.hurt = False  # health fell at the last step
        self.walls, self.site = set(), None  # the six sides of the shelter being built, and its two tiles

    # memory
    def observe(self, text, short, last_action):
        sights, front = parse(text)
        inv = {k: int(v) for k, v in re.findall(r"- (\w+): (\d+)", short)}
        vital = {k: inv.pop(k, self.vital[k]) for k in list(self.vital)}
        was_sleeping, self.sleeping = self.sleeping, "You are sleeping" in text
        old_front, old_front_name = add(self.pos, self.facing), self.front
        if last_action in MOVE.values() and not was_sleeping:
            self._moved(next(d for d, a in MOVE.items() if a == last_action), sights, front)
        self.sights, self.front = sights, front
        new, bad = self.map.reading(self.pos, self.facing, sights, front)
        if bad >= 4:  # the reckoning slipped: see whether a neighbouring tile explains the view
            for d in DIRS:
                other, b = self.map.reading(add(self.pos, d), self.facing, sights, front)
                if b == 0:
                    self.pos, new = add(self.pos, d), other
                    break
        self.map.cells.update(new)
        self._learn(last_action, inv, vital, old_front, old_front_name, was_sleeping)
        self._watch(vital)
        self.inv, self.vital = inv, vital
        if self.steps % 300 == 110:
            self.alarm = "night starts in about 40 steps: decide where you will shelter"
        if "cow" in self.sights:
            self.cows = {c: t for c, t in self.cows.items() if dist(c, self.pos) > 3}
            self.cows[self._animals("cow")[0]] = self.steps

    def _watch(self, vital):
        """Alarms: any lost health, and going without food or water."""
        self.hurt = vital["health"] < self.vital["health"]
        if self.hurt:
            self.alarm = f"you lost health ({self.vital['health']} -> {vital['health']})"
        elif min(vital["food"], vital["drink"]) == 0 and self.steps - self.starved >= 30:
            self.starved = self.steps
            self.alarm = f"{'food' if vital['food'] == 0 else 'drink'} is 0: your health is falling"
        if self._hostile()[0] > DANGER + 1:
            self.asked_near = 99

    def _hostile(self):
        """(distance, kind) of the nearest zombie or skeleton in view, (99, None) without one."""
        return min(((self.sights[n][0], n) for n in HOSTILE if n in self.sights), default=(99, None))

    def _moved(self, d, sights, front):
        target = add(self.pos, d)
        stay = self.map.reading(self.pos, d, sights, front)[1]
        go = self.map.reading(target, d, sights, front)[1]
        can = self.map.get(target) & (WALKABLE | {"lava"})
        self.facing = d
        # a creature that was already in the way is still in the way
        blocked = front in CREATURES and self.sights.get(front, (0, []))[0] == 1 and d in self.sights[front][1]
        if can and not blocked and (go < stay or (go == stay and self.map.walkable(target))):
            self.pos = target

    def _learn(self, last, inv, vital, target, front_name, was_sleeping):
        if last is None:
            return
        for item, n in inv.items():
            gained = n - self.inv.get(item, 0)
            if gained > 0:
                self.done.add(("make_" if item.endswith(("pickaxe", "sword")) else "collect_") + item)
        if was_sleeping and not self.sleeping and vital["energy"] >= 9:
            self.done.add("wake_up")
        if last == "Do" and front_name == "water" and vital["drink"] >= self.vital["drink"]:
            self.done.add("collect_drink")
        if last == "Do" and front_name == "cow" and vital["food"] > self.vital["food"]:
            self.done.add("eat_cow")
        if last == "Do" and front_name in HOSTILE:
            self.hits += 1
            if self.front != front_name and self.hits * self._damage() >= (5 if front_name == "zombie" else 3):
                self.done.add("defeat_" + front_name)
                self.hits = 0
        if last == "Do" and front_name == "plant" and vital["food"] > self.vital["food"] + 1:
            self.done.add("eat_plant")
            self.plant_age = 0
        if last.startswith("Place "):
            thing = last.split()[1].lower()
            if thing == "plant" and self.front == "plant":
                self.done.add("place_plant")
                self.plant, self.plant_age, self.plant_walled = target, 0, False
            elif thing != "plant" and self.front == thing and front_name != thing:
                self.done.add("place_" + thing)
                self.map.cells[target] = frozenset((thing,))
        if self.plant:
            if dist(self.pos, self.plant) <= NEAR:
                self.plant_age += 1
            off = (self.plant[0] - self.pos[0], self.plant[1] - self.pos[1])
            if off in WINDOW and "plant" not in self.sights:
                self.plant = None
        for k, low in (("health", 4), ("food", 3), ("drink", 3), ("energy", 2)):
            if vital[k] < self.vital[k] and vital[k] <= low:
                self.alarm = f"{k} is down to {vital[k]}"
        if vital["health"] <= self.vital["health"] - 2 and (self.steps - self.warned > 30 or vital["health"] <= 3):
            self.warned = self.steps
            self.alarm = f"you were hit, health {vital['health']}"

    def _light(self):
        return 1 - abs(math.cos(math.pi * ((self.steps / 300) % 1 + 0.3))) ** 3

    def _clock(self):
        t = self.steps % 300
        return f"NIGHT for another {273 - t} steps: many zombies" if 147 <= t < 273 else f"Night starts in {(147 - t) % 300} steps"

    def _damage(self):
        return 5 if self.inv.get("iron_sword") else 3 if self.inv.get("stone_sword") else 2 if self.inv.get("wood_sword") else 1

    # looking things up
    def _known(self, material):
        return [c for c, s in self.map.cells.items() if s == {material}]

    def _near(self, material, chebyshev=1):
        return any(max(abs(c[0] - self.pos[0]), abs(c[1] - self.pos[1])) <= chebyshev for c in self._known(material))

    def _animals(self, name):
        if name not in self.sights:
            return []
        return [add(self.pos, o) for o in self.sights[name][1]]

    def _beside(self, name):
        """Direction of a creature of this kind right next to the player."""
        if name in self.sights and self.sights[name][0] == 1:
            return self.sights[name][1][0]
        return None

    def _achievable(self):
        return [a for a in ALL_ACHIEVEMENTS if a not in self.done]

    def situation(self):
        def where(c):
            dx, dy = c[0] - self.pos[0], c[1] - self.pos[1]
            parts = [f"{abs(dy)} {'north' if dy < 0 else 'south'}"] if dy else []
            parts += [f"{abs(dx)} {'west' if dx < 0 else 'east'}"] if dx else []
            return " ".join(parts) or "here"

        # the model is looking now: what it is shown must not stop its next plan
        self.alarm, self.hurt = None, False
        if self._hostile()[0] <= DANGER:
            self.asked_near = min(self.asked_near, self._hostile()[0])
        lines = [
            f"Step {self.steps} of 2000. " + ", ".join(f"{k} {v}/9" for k, v in self.vital.items()) + ("  (asleep)" if self.sleeping else "")
            + f". Daylight {self._light():.1f} of 1. " + self._clock(),
            "Inventory: " + (", ".join(f"{k} {v}" for k, v in self.inv.items()) or "empty"),
            f"Achievements unlocked {len(self.done)}: {', '.join(a for a in ALL_ACHIEVEMENTS if a in self.done) or 'none'}",
            "Still locked: " + ", ".join(self._achievable()),
            "In view now: " + (", ".join(f"{n} {d} step{'s' if d > 1 else ''} away" for n, (d, _) in self.sights.items()) or "nothing") + f". You face {self.front}.",
        ]
        known = []
        for m in ("water", "tree", "stone", "coal", "iron", "diamond", "lava", "sand", "table", "furnace"):
            cells = sorted(self._known(m), key=lambda c: dist(c, self.pos))
            if cells:
                known.append(f"{m} x{len(cells)} (nearest {where(cells[0])})")
        lines.append("On your map: " + (", ".join(known) or "nothing yet"))
        if self.plant:
            lines.append(f"Your sapling is {where(self.plant)}, grown {self.plant_age} of {RIPE}, {'walled in' if self.plant_walled else 'NOT walled in'}. It grows only while you are within {NEAR} steps.")
        if self.failures:
            lines.append("Recent tool failures: " + " | ".join(self.failures[-3:]))
        return "\n".join(lines + self._board(where))

    def _board(self, where):
        """The tiles around the player, what is beside them, and what food and water are doing."""
        creatures = {}
        for name in CREATURES:
            for c in self._animals(name):
                creatures.setdefault(c, []).append(name)
        plant = {self.plant: ["plant"]} if self.plant else {}

        def look(c):
            names = creatures.get(c) or plant.get(c)
            if names and len(self.sights.get(names[0], (0, [c]))[1]) == 1:
                return names[0]
            material = self.map.get(c)
            return next(iter(material)) if len(material) == 1 else None

        rows = [" ".join("@" if (dx, dy) == (0, 0) else MAP_SIGNS.get(look(add(self.pos, (dx, dy))), "?") for dx in range(-4, 5))
                for dy in range(-3, 4)]
        signs = ", ".join(f"{v} {k}" for k, v in MAP_SIGNS.items() if any(v in row.split() for row in rows))
        lines = [f"Around you (north is up, @ is you, ? not known; {signs}):"] + ["  " + row for row in rows]
        for name in CREATURES:
            if name in self.sights:
                spots = " or ".join(where(c) for c in self._animals(name))
                lines.append(f"Nearest {name}: {self.sights[name][0]} away, {spots}.")
        beside = [f"{side} {look(add(self.pos, d)) or 'unknown'}" for d, side in SIDES.items()]
        lines.append(f"Beside you: {', '.join(beside)}. You face {SIDES[self.facing]}.")
        if self._pocket(self.pos, self.map.walkable):
            lines.append("You are closed in: nothing on the ground can reach you.")
        for name, per in (("food", 28), ("drink", 22)):
            level = self.vital[name]
            lines.append(f"{name.title()} {level}/9, " + (f"empty in about {level * per} steps." if level else "EMPTY: health is falling."))
        if self.cows:
            spot = min(self.cows, key=lambda c: dist(c, self.pos))
            lines.append(f"Cow last seen {where(spot)}, {self.steps - self.cows[spot]} steps ago.")
        return lines

    def advice(self):
        return (
            "Rules of this game. Score is the number of different achievements unlocked in 2000 steps; repeats give nothing, but staying alive the whole time matters, because a late unlock counts as much as an early one.\n"
            "Recipes: a table costs 2 wood (placing one needs grass, sand or path). Wood pickaxe or sword: 1 wood, next to a table. Stone pickaxe or sword: 1 wood + 1 stone, next to a table. "
            "Furnace: 4 stone. Iron pickaxe or sword: 1 wood + 1 coal + 1 iron, next to both a table and a furnace. Stone and coal need a wood pickaxe, iron a stone pickaxe, diamond an iron pickaxe. "
            "Each tree gives one wood. Saplings drop from grass now and then.\n"
            "Order that works: wood, table, wood pickaxe and sword, a sapling collected and planted right away (two quick achievements), stone, stone pickaxe and sword, the plant walled in (it ripens only after about 500 steps and only while you stay near), "
            "coal, iron, furnace, iron tools, diamond. Iron and diamond sit in mountain areas with stone, so explore there; lava is deadly, the tools never walk into it.\n"
            "Staying alive: food, drink and energy drop steadily; health falls when any is empty and recovers when none is. Drink at water before it gets low, hunt cows for food. "
            "Nights (daylight below 0.5, about steps 150-270 of every 300) bring many zombies, and every one that reaches you costs health that returns slowly: most players die there. "
            "Before the first night get a wood sword, a wood pickaxe and at least 6 stone, then spend the nights in a shelter (the sleep tool waits there until morning). "
            "Call sleep when night starts, before anything else; never hunt or mine in the dark with health under 7, and a mountain (rock) is the safest place to live. "
            "Go into the night with food and water at 6 or more so you do not have to come out. "
            "Sleep when energy is 3 or less, or once early for wake_up (energy must be below 9). Sleep only with the sleep tool: asleep in the open, one zombie kills you. "
            "Zombies live on grassland, mostly at night; skeletons in dark tunnels inside mountains. Fight with the best sword you can make; " + FIGHTING +
            "A walled sapling is eaten with tend_plant once grown.\n"
            "Give long plans (several tools); the tools stop by themselves when something needs your attention. "
            "With a zombie or skeleton near, answer with a short plan."
        )

    # control
    def reflex(self):
        if self.sleeping:
            return "Noop"
        return None

    def _strike(self):
        for name in HOSTILE:
            d = self._beside(name)
            if d and self.vital["health"] > 0:
                return "Do" if self.facing == d and self.front == name else MOVE[d]
        return None

    def _stop_sleep(self):
        """Why sleep() should stop. Slow news (food, drink, energy, night) stays in self.alarm until it is over."""
        if self._pocket(self.pos, self.map.walkable):  # closed in: the tool's own wake rules are enough
            return None
        near, kind = self._hostile()
        if near == 1 and self.asked_near > 1:
            self.asked_near, reason = 1, f"a {kind} is right beside you"
        elif self.hurt and self.vital["health"] <= 3:
            reason = f"you lost health and have {self.vital['health']} left"
        else:
            return None
        self.alarm = None
        if self.walls:
            closed = sum(self._solid(c) for c in self.walls)
            reason += f" (your shelter has {closed} of 6 sides closed; call sleep to carry on with it)"
        return reason

    def interrupt(self):
        if self.active == "sleep":
            return self._stop_sleep()
        reason, self.alarm = self.alarm, None
        near, kind = self._hostile()
        if near <= DANGER and near < self.asked_near:
            self.asked_near = near
            if not (self.active == "hunt" and self.quarry in HOSTILE):  # not news to a model that chose to hunt it
                reason = reason or f"a {kind} is {near} step{'s' if near > 1 else ''} away"
        return reason

    def in_a_fight(self):
        """A zombie or skeleton is beside the player: no moment to hand the game from one player to another."""
        return any(self._beside(name) for name in HOSTILE)

    def fallback(self):
        return "Noop"

    # walking
    def _cost(self, c, dig, avoid):
        if max(abs(c[0]), abs(c[1])) > EDGE or c in avoid:
            return None
        s = self.map.get(c)
        if "lava" in s:
            return None
        if s <= WALKABLE:
            return 1
        if s & WALKABLE:
            return 1.6
        if dig and c not in self.keep and self.inv.get("wood_pickaxe") and len(s) == 1 and next(iter(s)) in ("stone", "coal"):
            return 3
        return None

    def _path(self, goal, dig=True, start=None):
        """Cells to step through to reach the nearest cell satisfying goal, or None."""
        start = start or self.pos
        avoid = {self.plant} if self.plant else set()
        avoid |= {c for n in CREATURES if n in self.sights and len(self.sights[n][1]) == 1 for c in self._animals(n)}
        queue, best, back = [(0, start)], {start: 0}, {}
        while queue:
            d, c = heapq.heappop(queue)
            if d > best[c]:
                continue
            if goal(c):
                path = []
                while c != start:
                    path.append(c)
                    c = back[c]
                return path[::-1]
            for v in DIRS:
                n = add(c, v)
                cost = self._cost(n, dig, avoid)
                if cost is not None and d + cost < best.get(n, 1e9):
                    best[n], back[n] = d + cost, c
                    heapq.heappush(queue, (d + cost, n))
        return None

    def _go(self, goal, what, limit=200):
        """Walk until standing on a cell that satisfies goal."""
        for _ in range(limit):
            if goal(self.pos):
                return
            path = self._path(goal)
            if path is None:
                raise ToolFailed(f"no way to {what}")
            nxt = path[0]
            d = (nxt[0] - self.pos[0], nxt[1] - self.pos[1])
            material = self.map.get(nxt)
            if len(material) == 1 and material <= set(DIG):
                if not (self.facing == d and self.front in DIG):
                    yield MOVE[d]
                if self.front in DIG:
                    yield "Do"
                continue
            yield MOVE[d]
        raise ToolFailed(f"could not reach {what} in {limit} steps")

    def _face(self, cell):
        """Turn toward an adjacent blocked cell. Moving into something solid only turns."""
        d = (cell[0] - self.pos[0], cell[1] - self.pos[1])
        if self.facing != d:
            yield MOVE[d]

    def _explore(self, found, what, limit=150, ground=WALKABLE):
        """Walk toward cells never seen until found() holds. Frontiers on `ground` are preferred."""
        skipped = set()
        for _ in range(limit):
            if found():
                return True
            def frontier(c):
                return c != self.pos and c not in skipped and any(
                    add(c, (dx, dy)) not in self.map.cells and abs(c[0] + dx) <= EDGE and abs(c[1] + dy) <= EDGE
                    for dx, dy in ((-4, 0), (4, 0), (0, -3), (0, 3)))

            path = self._path(lambda c: frontier(c) and self.map.get(c) <= ground, dig=False) or self._path(frontier)
            if not path:
                return False
            goal = path[-1]
            before = len(self.map.cells)
            for _ in range(12):
                if found() or self.pos == goal or len(self.map.cells) > before + 12:
                    break
                yield from self._toward(goal)
            else:
                skipped.add(goal)
        return found()

    def _toward(self, goal):
        path = self._path(lambda c: c == goal)
        if not path:
            yield "Noop"
            return
        nxt = path[0]
        d = (nxt[0] - self.pos[0], nxt[1] - self.pos[1])
        if len(self.map.get(nxt)) == 1 and self.map.get(nxt) <= set(DIG) and self.facing == d and self.front in DIG:
            yield "Do"
        else:
            yield MOVE[d]

    def _approach(self, material, what):
        """Stand next to a tile of this material and face it, exploring if none is mapped."""
        def beside(c):
            return any(self.map.is_(add(c, v), material) for v in DIRS)

        for _ in range(4):
            if self._path(beside) is None:
                if not (yield from self._explore(lambda: self._path(beside) is not None, what, 250)):
                    raise ToolFailed(f"explored but found no reachable {material}")
            try:
                yield from self._go(beside, what)
            except ToolFailed:
                if not (yield from self._explore(lambda: self._path(beside) is not None, what, 100)):
                    raise
                continue
            cell = next((add(self.pos, v) for v in DIRS if self.map.is_(add(self.pos, v), material)), None)
            if cell is None:
                continue
            yield from self._face(cell)
            if self.front == material:
                return
        raise ToolFailed(f"could not get to face {material}")

    def _face_open(self, kinds, extra=lambda front: True):
        """Face a free tile of one of these materials, by arriving at its neighbour from the far side."""
        def ready():
            t = add(self.pos, self.facing)
            return self.front in kinds and self.map.get(t) <= set(kinds) and extra(t)

        def goal(c):
            return self._runup(c, kinds, extra) is not None

        for _ in range(8):
            if ready():
                return
            yield from self._go(goal, "an open spot")
            d = self._runup(self.pos, kinds, extra)
            back = add(self.pos, (-d[0], -d[1]))
            yield MOVE[(-d[0], -d[1])]
            if self.pos == back:
                yield MOVE[d]
        raise ToolFailed(f"found no free {'/'.join(kinds)} tile to face")

    def _runup(self, c, kinds, extra):
        """A direction d such that stepping back from c and forward again leaves c facing a free tile."""
        for d in DIRS:
            t, b = add(c, d), (c[0] - d[0], c[1] - d[1])
            if self.map.get(t) <= set(kinds) and t != self.plant and self.map.walkable(b) and b != self.plant and extra(t):
                return d
        return None

    # tools
    def tool_act(self, actions):
        for a in [actions] if isinstance(actions, str) else actions:
            yield str(a)
        return "done"

    def tool_collect(self, what, count=1):
        what = "drink" if what == "water" else "wood" if what == "tree" else what
        if what not in GAIN:
            raise ToolFailed(f"cannot collect {what!r}")
        material, count = GAIN[what], max(1, min(int(count), 9))
        tool = PICK_FOR[material]
        if tool and not self.inv.get(tool):
            raise ToolFailed(f"{what} needs a {tool}")
        if what == "drink":
            yield from self._approach("water", "water")
            for _ in range(12):
                if self.vital["drink"] >= 9 or self.front != "water":
                    break
                yield "Do"
            return f"drink is {self.vital['drink']}"
        start = self.inv.get(what, 0)
        if start >= 9:
            return f"you already carry 9 {what}, the most there is"
        want = min(start + count, 9)
        for _ in range(150 if what == "sapling" else 40):
            if self.inv.get(what, 0) >= want:
                break
            if what == "sapling":
                if not (self.front == "grass"):
                    yield from self._face_open(("grass",))
                yield "Do"
            else:
                yield from self._approach(material, material)
                yield "Do"
                if self.front == material:  # did not give way: the map was wrong
                    yield "Do"
        got = self.inv.get(what, 0) - start
        if got < 1:
            raise ToolFailed(f"got no {what}")
        return f"collected {got} {what}"

    def _need(self, uses):
        short = [f"{n - self.inv.get(k, 0)} more {k}" for k, n in uses.items() if self.inv.get(k, 0) < n]
        if short:
            raise ToolFailed("needs " + " and ".join(short))

    def tool_place(self, thing):
        if thing not in PLACE:
            raise ToolFailed(f"cannot place {thing!r}")
        uses, where = PLACE[thing]
        self._need(uses)
        if thing == "furnace" and not self._near("table", 3) and self._known("table"):
            yield from self._go(lambda c: any(max(abs(c[0] - t[0]), abs(c[1] - t[1])) <= 1 for t in self._known("table")), "your table")
        for _ in range(3):
            yield from self._face_open(where)
            have = sum(self.inv.get(k, 0) for k in uses)
            yield f"Place {thing.title()}"
            if sum(self.inv.get(k, 0) for k in uses) < have:
                return f"placed {thing}"
        raise ToolFailed(f"placing {thing} did not work")

    def tool_make(self, item):
        if item not in MAKE:
            raise ToolFailed(f"cannot make {item!r}")
        if self.inv.get(item):
            raise ToolFailed(f"you already have a {item}")
        uses, furnace = MAKE[item]
        self._need(uses)
        stations = ["table"] + (["furnace"] if furnace else [])

        def at(c):
            return all(any(max(abs(c[0] - x[0]), abs(c[1] - x[1])) <= 1 for x in self._known(s)) for s in stations)

        if self._path(at) is None or len(self._path(at)) > 45:
            for station in stations:
                if not self._known(station) or min(dist(c, self.pos) for c in self._known(station)) > 12:
                    yield from self.tool_place(station)
        yield from self._go(at, "your " + " and ".join(stations))
        yield f"Make {item.replace('_', ' ').title()}"
        if not self.inv.get(item):
            for s in stations:
                if s not in self.sights:
                    for c in self._known(s):
                        self.map.cells[c] = MATERIALS
            raise ToolFailed(f"crafting {item} failed; is the {' and '.join(stations)} still there?")
        return f"made {item}"

    def tool_hunt(self, animal):
        if animal not in ("cow", "zombie", "skeleton"):
            raise ToolFailed(f"cannot hunt {animal!r}")
        unlocked = ("eat_" if animal == "cow" else "defeat_") + animal
        food, had = self.vital["food"], unlocked in self.done
        ground = frozenset(("grass",)) if animal != "skeleton" else frozenset(("path",))
        blocked, struck = 0, False
        for _ in range(220):
            if (not had and unlocked in self.done) or (had and animal == "cow" and self.vital["food"] > food):
                return f"killed a {animal}"
            d = self._beside(animal)
            if struck and not d and self.front != animal:
                return f"the {animal} beside you is gone"
            if d:
                if not (self.facing == d and self.front == animal):
                    yield MOVE[d]
                if self.front == animal:
                    struck = animal in HOSTILE
                    yield "Do"
                continue
            if animal not in self.sights:
                if animal == "cow" and self.cows:
                    spot = min(self.cows, key=lambda c: dist(c, self.pos))
                    path = self._path(lambda c: dist(c, spot) <= 2) if dist(spot, self.pos) > 2 else None
                    if path:
                        yield from self._toward(path[-1])
                        continue
                    del self.cows[spot]
                    continue
                if not (yield from self._explore(lambda: animal in self.sights, animal, 200, ground)):
                    raise ToolFailed(f"found no {animal}")
                continue
            targets = self._animals(animal)
            path = self._path(lambda c: any(dist(c, t) == 1 for t in targets))
            if not path:
                blocked += 1
                if blocked > 4:
                    raise ToolFailed(f"the {animal} in view cannot be reached")
                yield from self._toward(min(targets, key=lambda t: dist(t, self.pos)))
                continue
            d = (path[0][0] - self.pos[0], path[0][1] - self.pos[1])
            if len(self.map.get(path[0])) == 1 and self.map.get(path[0]) <= set(DIG) and self.facing == d and self.front in DIG:
                yield "Do"
            else:
                yield MOVE[d]
        raise ToolFailed(f"could not catch a {animal}")

    def tool_explore(self, target="water", steps=60):
        def found():
            return target in self.sights or bool(self._known(target))

        already = found()
        start = len(self.map.cells)
        ok = yield from self._explore((lambda: False) if already else found, target, max(5, min(int(steps), 200)))
        if already:
            return f"{target} was already on the map; explored {len(self.map.cells) - start} new tiles anyway"
        return f"found {target}" if ok else f"no {target} seen yet ({len(self.map.cells) - start} new tiles mapped)"

    # shelter. A side can only be walled from inside if the tile opposite is open, so a pocket is two
    # tiles in a line: wall the far sides from outside, walk to the far tile, step back and close the door.
    def _put_stone(self, cell):
        """Place a stone on this free tile from wherever it can be faced."""
        for _ in range(4):
            if self._solid(cell):
                return
            if self.inv.get("stone", 0) < 1:
                raise ToolFailed("ran out of stone")
            if not (add(self.pos, self.facing) == cell and self.front in ("grass", "sand", "path", "water")):
                stands = self._stands(cell, self.map.walkable)
                if not stands or self._path(lambda c: c in stands) is None:
                    # tiles only maybe open: walking up to them settles what they are
                    stands = self._stands(cell, lambda c: bool(self.map.get(c) & WALKABLE))
                if not stands:
                    raise ToolFailed("no way to face the spot for a wall")
                yield from self._go(lambda c: c in stands, "the wall spot")
                v, back = stands[self.pos]
                yield MOVE[(-v[0], -v[1])]
                if self.pos == back:
                    yield MOVE[v]
                if add(self.pos, self.facing) != cell:
                    continue
            yield "Place Stone"
        if not self._solid(cell):
            raise ToolFailed("could not put a stone there")

    def _stands(self, cell, open_):
        """Where to stand to face this tile after stepping up from behind: {tile: (direction, tile behind)}."""
        stands = {}
        for v in DIRS:
            near, back = (cell[0] - v[0], cell[1] - v[1]), (cell[0] - 2 * v[0], cell[1] - 2 * v[1])
            if open_(near) and open_(back) and self.plant not in (near, back):
                stands[near] = (v, back)
        return stands

    def _solid(self, c):
        s = self.map.get(c)
        return len(s) == 1 and not s & (WALKABLE | {"lava"})

    def _shelters(self):
        """(cost, door, near tile, far tile, sides still to wall), cheapest first."""
        pick, out = bool(self.inv.get("wood_pickaxe")), []
        stones = self.inv.get("stone", 0)

        def room(c):
            return max(abs(c[0]), abs(c[1])) <= EDGE and c != self.plant and (self.map.walkable(c) or pick and self.map.is_(c, "stone"))

        for p in list(self.map.cells):
            if dist(p, self.pos) > 14 or not room(p):
                continue
            for d in DIRS:
                w, r = add(p, d), (p[0] - d[0], p[1] - d[1])
                if not room(w) or not room(r):
                    continue
                e = (d[1], d[0])
                sides = [add(w, d), add(w, e), add(w, (-e[0], -e[1])), add(p, e), add(p, (-e[0], -e[1]))]
                if any(len(self.map.get(c)) != 1 or "lava" in self.map.get(c) for c in sides):
                    continue
                gaps = [c for c in sides if not self._solid(c)]
                gained = sum(self.map.is_(c, "stone") for c in (p, w, r))
                if len(gaps) + 1 <= stones + gained:
                    out.append((dist(r, self.pos) + 7 * len(gaps), r, p, w, gaps))
        return sorted(out, key=lambda x: x[0])

    def _build(self, door, p, w, gaps):
        d = (w[0] - p[0], w[1] - p[1])
        e = (d[1], d[0])
        self.keep = {add(w, d), add(w, e), add(w, (-e[0], -e[1])), add(p, e), add(p, (-e[0], -e[1]))}
        self.walls, self.site = self.keep | {door}, (p, w)
        for cell in gaps:
            yield from self._put_stone(cell)
        if not (self.pos == p and self._solid(door)):
            yield from self._go(lambda c: c == door, "the shelter door")
            for target in (p, w):
                if self.map.is_(target, "stone"):
                    yield MOVE[d]  # turns toward the rock
                    yield "Do"
                yield MOVE[d]
                if self.pos != target:
                    raise ToolFailed("something is in the way of the shelter")
            yield MOVE[(-d[0], -d[1])]
            if self.pos != p:
                raise ToolFailed("something is in the way of the shelter")
            yield from self._put_stone(door)

    def _pocket(self, pos, free):
        area, todo = {pos}, [pos]
        while todo:
            c = todo.pop()
            for d in DIRS:
                n = add(c, d)
                if n not in area and free(n):
                    area.add(n)
                    todo.append(n)
                    if len(area) > 3:
                        return False
        return all(free(add(c, d)) or self._solid(add(c, d)) for c in area for d in DIRS)

    def _day(self):
        """Light enough to go out. The game is still dim for a while at both ends of the night."""
        return self._light() > 0.4 and not 147 <= self.steps % 300 < 273

    def tool_sleep(self):
        if self.vital["energy"] >= 9 and self.vital["health"] >= 8 and self._day():
            raise ToolFailed("energy and health are fine; you cannot sleep yet")
        home = self.home
        if home and 2 < dist(home, self.pos) <= 25 and self._path(lambda c: c == home) is not None:
            yield from self._go(lambda c: c == home, "your shelter")
        why = "no suitable spot is mapped"
        tried = set()
        for _ in range(5):
            if self._pocket(self.pos, self.map.walkable):
                break
            # carry on with a half-built one before starting another
            spots = sorted(self._shelters(), key=lambda x: (x[2], x[3]) != self.site)
            spot = next((x for x in spots if (x[2], x[3]) not in tried
                         and self._path(lambda c: c == x[1]) is not None), None)
            if spot:
                try:
                    yield from self._build(*spot[1:])
                except ToolFailed as e:
                    why = str(e)
                    tried.add((spot[2], spot[3]))
            elif self.inv.get("wood_pickaxe") and self.inv.get("stone", 0) < 7:
                yield from self.tool_collect("stone", 7 - self.inv.get("stone", 0))
            else:
                break
        if not self._pocket(self.pos, self.map.walkable):
            raise ToolFailed(f"could not close a shelter: {why}. Carry 6 stone and a wood pickaxe.")
        self.home = self.pos
        health = self.vital["health"]
        began = self.steps

        def attempt_over():
            return self.steps - began > 300

        for _ in range(400):
            if self.vital["energy"] >= 9 and self.vital["health"] >= 8 and not self.sleeping and (self._day() or attempt_over()):
                return "slept until rested"
            yield "Noop" if self.sleeping or self.vital["energy"] >= 9 else "Sleep"
            if self.vital["health"] < health - 1 or min(self.vital["food"], self.vital["drink"]) <= 1:
                return "woke early: hurt, hungry or thirsty"
            health = self.vital["health"]
        return "stopped sleeping"

    def tool_tend_plant(self):
        if not self.plant:
            if not self.inv.get("sapling"):
                yield from self.tool_collect("sapling", 1)
            yield from self.tool_place("plant")
        plant = self.plant
        if not plant:
            raise ToolFailed("the sapling is gone")
        if self.plant_age >= RIPE:
            yield from self._go(lambda c: dist(c, plant) == 1, "your sapling")
            yield from self._face(plant)
            food = self.vital["food"]
            yield "Do"
            if food >= 8 and self.front == "plant":
                self.plant_age = 0
                self.done.add("eat_plant")  # food was too full to show it
            if "eat_plant" not in self.done:
                self.plant_age = RIPE - 60
                raise ToolFailed("the sapling was not ripe yet")
            return "ate the ripe plant"
        sides = [add(plant, d) for d in DIRS]
        if all(self._solid(c) for c in sides):
            self.plant_walled = True
            return f"sapling walled in, {RIPE - self.plant_age} more steps of growth needed; stay within {NEAR} steps"
        need = sum(not self._solid(c) for c in sides)
        if self.inv.get("stone", 0) < need:
            if not self.inv.get("wood_pickaxe"):
                raise ToolFailed("planted, but walling it needs stone (get a wood pickaxe)")
            yield from self.tool_collect("stone", need - self.inv.get("stone", 0) + 1)
        for _ in range(6):
            gaps = [c for c in sides if not self._solid(c)]
            if not gaps:
                self.plant_walled = True
                return "sapling planted and walled in"
            why = None
            for gap in gaps:
                try:
                    yield from self._put_stone(gap)
                    break
                except ToolFailed as e:
                    why = e
            else:
                raise why  # none of the open sides can be reached
        return "sapling partly walled"

    # fixed rules, to test the tools without a model
    def autopilot(self):
        def plan(tool, **args):
            return [{"tool": tool, "args": args}]

        inv, v, done = self.inv, self.vital, self.done

        if self._strike():
            return plan("act", actions=[self._strike()])
        if v["drink"] <= 4:
            return plan("collect", what="drink")
        if v["food"] <= 4:
            return plan("hunt", animal="cow")
        night = self._light() < 0.5
        safe = inv.get("wood_pickaxe") and min(v["food"], v["drink"]) > 3 and not any("sleep" in f and self.steps - at < 100 for f, at in self.failed_at)
        if (safe and (night or v["health"] <= 5) and (v["energy"] < 9 or v["health"] < 8)) or v["energy"] <= 3 or (v["energy"] < 8 and "wake_up" not in done and inv.get("stone", 0) >= 4):
            return plan("sleep")
        if v["food"] <= 6 and "cow" in self.sights:
            return plan("hunt", animal="cow")
        if v["drink"] <= 6 and "water" in self.sights and self.sights["water"][0] <= 4:
            return plan("collect", what="drink")
        if "collect_drink" not in done and self._known("water"):
            return plan("collect", what="drink")
        options = []

        def want(cond, tool, **args):
            if cond:
                options.append(plan(tool, **args))

        wood = inv.get("wood", 0)
        table = bool(self._known("table"))
        want(not table and wood < 4, "collect", what="wood", count=4 - wood)
        want(not table, "place", thing="table")
        for item in ("wood_sword", "wood_pickaxe"):
            want(not inv.get(item) and wood < 1, "collect", what="wood", count=2)
            want(not inv.get(item), "make", item=item)
        want(self.plant and self.plant_age >= RIPE and "eat_plant" not in done, "tend_plant")
        want("eat_cow" not in done and "cow" in self.sights, "hunt", animal="cow")
        want("collect_sapling" not in done, "collect", what="sapling")
        want(inv.get("wood_pickaxe") and ("collect_stone" not in done or inv.get("stone", 0) < 2), "collect", what="stone", count=6)
        want("place_stone" not in done and inv.get("stone"), "place", thing="stone")
        for item in ("stone_pickaxe", "stone_sword"):
            want(not inv.get(item) and wood < 1 and inv.get("stone"), "collect", what="wood", count=3)
            want(not inv.get(item) and inv.get("stone"), "make", item=item)
        want("eat_plant" not in done and inv.get("stone_pickaxe") and (not self.plant or not self.plant_walled), "tend_plant")
        want("defeat_zombie" not in done and inv.get("wood_sword") and "zombie" in self.sights, "hunt", animal="zombie")
        want("defeat_skeleton" not in done and inv.get("stone_sword") and "skeleton" in self.sights, "hunt", animal="skeleton")
        want(inv.get("wood_pickaxe") and "collect_coal" not in done, "collect", what="coal", count=2)
        furnace = bool(self._known("furnace"))
        want(inv.get("stone_pickaxe") and not furnace and inv.get("stone", 0) < 6, "collect", what="stone", count=8)
        want(inv.get("stone_pickaxe") and not furnace, "place", thing="furnace")
        for item in ("iron_pickaxe", "iron_sword"):
            if inv.get("stone_pickaxe") and not inv.get(item):
                want(not inv.get("iron"), "collect", what="iron")
                want(not inv.get("coal"), "collect", what="coal")
                want(wood < 1, "collect", what="wood", count=3)
                want(True, "make", item=item)
        want(inv.get("iron_pickaxe") and "collect_diamond" not in done, "collect", what="diamond")
        want("eat_cow" not in done, "hunt", animal="cow")
        want("defeat_zombie" not in done, "hunt", animal="zombie")
        want("defeat_skeleton" not in done, "hunt", animal="skeleton")
        want(v["energy"] < 9 and "wake_up" not in done, "sleep")
        want(self.plant and "eat_plant" not in done, "explore", target="iron", steps=15)
        want(v["drink"] < 8, "collect", what="drink")
        want(True, "explore", target="diamond", steps=40)
        # skip what just failed, so one impossible goal does not block the rest
        for option in options:
            name = f"{option[0]['tool']}{option[0]['args']}"
            if not any(name in f and self.steps - at < 150 for f, at in self.failed_at):
                return option
        return options[-1]

    failed_at = ()

    def start(self, tool, args):
        gen = super().start(tool, args)
        self.active, self.quarry = tool, args.get("animal")  # interrupt() looks before the tool has run a step
        return self._reporting(gen, tool, args)

    def _reporting(self, gen, tool, args):
        self.active = tool
        self.keep, self.walls = set(), set()
        try:
            return (yield from gen)
        except ToolFailed as e:
            self.failures.append(f"{tool}: {e}")
            self.failed_at = (*self.failed_at, (f"{tool}{args}", self.steps))[-12:]
            raise
