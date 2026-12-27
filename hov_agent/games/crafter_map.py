"""The Crafter map, worked out by dead reckoning from what the text says about the 9x7 window around the player."""
import re

MATERIALS = frozenset("water grass stone path sand tree lava coal iron diamond table furnace".split())
CREATURES = ("cow", "zombie", "skeleton", "arrow", "plant")
WALKABLE = frozenset(("grass", "path", "sand"))
VECTORS = {"west": (-1, 0), "east": (1, 0), "north": (0, -1), "south": (0, 1)}
# the order the game scans the window in: the first of several nearest things is the one it reports
WINDOW = [(dx, dy) for dx in range(-4, 5) for dy in range(-3, 4) if (dx, dy) != (0, 0)]


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def inside(c):
    """Whether a cell relative to the start is part of the 64x64 world (the player starts in its middle)."""
    return -32 <= c[0] < 32 and -32 <= c[1] < 32


def sign(v):
    return (v > 0) - (v < 0)


def parse(text):
    """-> ({name: (distance, [offsets it could be at])}, what is in front)."""
    sights = {}
    for name, n, where in re.findall(r"^- (\w+) (\d+) steps? to your ([\w-]+)$", text, re.M):
        sx = sy = 0
        for word in where.split("-"):
            x, y = VECTORS[word]
            sx, sy = sx + x, sy + y
        n = int(n)
        cands = [(dx, dy) for dx, dy in WINDOW if abs(dx) + abs(dy) == n and sign(dx) == sx and sign(dy) == sy]
        sights[name] = (n, cands)
    front = re.search(r"You face (\w+) at your front", text)
    return sights, front.group(1) if front else None


class Map:
    def __init__(self):
        self.cells = {}  # cell -> set of materials it could be

    def get(self, c):
        return self.cells.get(c, MATERIALS)

    def is_(self, c, material):
        return self.get(c) == {material}

    def walkable(self, c):
        return self.get(c) <= WALKABLE

    def reading(self, pos, facing, sights, front):
        """What this observation says, if the player stands at pos -> (changed cells, contradictions)."""
        new, bad = {}, 0
        if not sights:  # near the edge of the world the game describes nothing
            return new, bad
        listed = {m: v for m, v in sights.items() if m in MATERIALS}
        hidden = {off for name, (_, cands) in sights.items() if name in CREATURES for off in cands}
        first = {m: min((WINDOW.index(o) for o in cands), default=0) for m, (_, cands) in listed.items()}

        def narrow(c, allowed, weight=1):
            nonlocal bad
            old = new.get(c, self.get(c))
            s = old & allowed
            if not s:
                bad += weight
                s = frozenset(allowed) or MATERIALS
            new[c] = s

        for k, off in enumerate(WINDOW):
            c = add(pos, off)
            if off in hidden or not inside(c):
                continue
            d = abs(off[0]) + abs(off[1])
            narrow(c, frozenset(m for m, (n, _) in listed.items() if d > n or (d == n and k >= first[m])))
        narrow(pos, WALKABLE)
        if front in MATERIALS:
            narrow(add(pos, facing), frozenset((front,)), 6)
        elif front in CREATURES:
            narrow(add(pos, facing), WALKABLE, 3)
        for m, (_, cands) in listed.items():
            if front == m and abs(facing[0]) + abs(facing[1]) == sights[m][0] and facing in cands:
                continue
            fits = [add(pos, o) for o in cands if m in new.get(add(pos, o), self.get(add(pos, o)))]
            if len(fits) == 1:
                new[fits[0]] = frozenset((m,))
            elif not fits:
                bad += 2
        return new, bad
