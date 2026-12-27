"""Baba Is You: the text gives every object's offset from Baba, which is enough to rebuild the level.

The model decides which rule to make, break or use. The tools find the moves by
searching a small copy of the level, and check every move against what happened.
"""
import heapq
import re
import time
from collections import Counter

from ..game import Game, ToolFailed

MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
NOUNS = {"baba", "wall", "ball", "door", "key"}


def rules_of(words):
    """Active rules as (subject, property or noun). `words` maps cell -> word."""
    found = set()
    for (x, y), w in words.items():
        if w != "is":
            continue
        for dx, dy in ((1, 0), (0, 1)):
            a, b = words.get((x - dx, y - dy)), words.get((x + dx, y + dy))
            if a in NOUNS and b and b != "is":
                found.add((a, b))
    return frozenset(found)


class Level:
    """What the last observation showed, in coordinates that stay fixed while YOU move."""

    def __init__(self):
        self.you = (0, 0)
        self.words, self.things = {}, {}
        self.lo, self.hi = [-99, -99], [99, 99]  # edges, learned by bumping into them
        self.seen = None  # the box that held everything seen so far
        self.margin = 0  # how far outside that box the search may go

    def inside(self, c):
        # The text never says where the level ends, and a word pushed into a corner is lost,
        # so cells outside the box count as wall until nothing inside it works.
        return all(max(self.lo[i], self.seen[i] - self.margin) <= c[i] <= min(self.hi[i], self.seen[i + 2] + self.margin) for i in (0, 1))

    def update(self, objects, moved, fresh):
        if fresh:
            self.__init__()
            origin = (0, 0)
        else:
            # everything but YOU and what YOU pushed stays put, so the most common shift is ours
            old = Counter()
            for name, x, y in objects:
                for c, n in list(self.words.items()) + [(c, "=" + n) for c, n in self.things.items()]:
                    if n == name:
                        old[(c[0] - x, c[1] - y)] += 1
            guess = (self.you[0] + moved[0], self.you[1] + moved[1])
            old[guess] += 1
            old[self.you] += 1
            top = max(old.values())
            origin = next((g for g in (guess, self.you) if old[g] == top), None) or max(old, key=old.get)
        self.you = origin
        self.words, self.things = {}, {}
        for name, x, y in objects:
            c = (origin[0] + x, origin[1] + y)
            if name.startswith("="):
                self.things[c] = name[1:]
            else:
                self.words[c] = name
        cells = [self.you, *self.words, *self.things]
        xs, ys = [c[0] for c in cells], [c[1] for c in cells]
        box = (min(xs), min(ys), max(xs), max(ys))
        old = self.seen or box
        self.seen = (min(old[0], box[0]), min(old[1], box[1]), max(old[2], box[2]), max(old[3], box[3]))

    def push(self, you, words, rules, d, gone=frozenset()):
        """One move. Returns (you, words, cell that blocked it, thing stepped on, cell of a thing destroyed).
        `gone` holds the cells of things destroyed earlier in the plan."""
        n = (you[0] + d[0], you[1] + d[1])
        stop = {a for a, b in rules if b == "stop"}
        line, c = [], n
        while c in words:
            line.append(c)
            c = (c[0] + d[0], c[1] + d[1])
        thing = None if c in gone else self.things.get(c)
        if not self.inside(c) or thing in stop:
            return you, words, c, None, None
        lost = c if thing and thing != "wall" else None
        if line:
            words = dict(words)
            moved = [(k, words.pop(k)) for k in line]
            for k, w in moved:
                words[(k[0] + d[0], k[1] + d[1])] = w
            return n, words, None, None, lost
        return n, words, None, thing, lost

    def search(self, goal, estimate, seconds=6, keep=None, margins=(0, 1, 2)):
        """Moves to a state where goal(you, words, rules, stepped_on) holds, or None.
        Things named `keep` are never destroyed on the way; destroying another one counts as 6 moves."""
        for self.margin in margins:
            path = self._search(goal, estimate, seconds, keep)
            if path is not None:
                return path
        return None

    def _search(self, goal, estimate, seconds, keep):
        end = time.process_time() + seconds  # CPU time, so a busy machine does not change the answer
        none = frozenset()
        start = (self.you, frozenset(self.words.items()), none)
        seen, count = {start: 0}, 0
        heap = [(0, 0, 0, self.you, self.words, none, ())]
        cache = {}
        you_types = {a for a, b in rules_of(self.words) if b == "you"}
        while heap:
            _, _, cost, you, words, gone, path = heapq.heappop(heap)
            count += 1
            if count % 256 == 0 and time.process_time() > end:
                return None
            key = frozenset(words.items())
            rules = cache.get(key)
            if rules is None:
                rules = cache[key] = rules_of(words)
            if len(path) >= 60:
                continue
            for name, d in MOVES.items():
                y2, w2, blocked, thing, lost = self.push(you, words, rules, d, gone)
                if blocked:
                    continue
                if thing and (thing, "lose") in rules:
                    continue
                k2 = key if w2 is words else frozenset(w2.items())
                r2 = cache.get(k2)
                if r2 is None:
                    r2 = cache[k2] = rules_of(w2)
                p2 = path + (name,)
                if goal(y2, w2, r2, thing) and not (lost and self.things[lost] == keep and thing is None):
                    return list(p2)
                if not any(b == "you" for _, b in r2) or not you_types & {a for a, b in r2 if b == "you"}:
                    continue
                c2, g2 = cost + 1, gone
                if lost:
                    if self.things[lost] == keep:
                        continue
                    c2, g2 = cost + 6, gone | {lost}
                s2 = (y2, k2, g2)
                if seen.get(s2, 1 << 30) <= c2:
                    continue
                seen[s2] = c2
                heapq.heappush(heap, (c2 + 2 * estimate(y2, w2), count, c2, y2, w2, g2, p2))
        return None


def far(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Baba(Game):
    name = "babaisai"
    TOOLS = {
        "make_rule": ("subject, property", 'push words until "SUBJECT IS PROPERTY" is active, keeping a YOU rule; property may be win, you, stop, ... or a noun'),
        "break_rule": ("subject, property", "push a word out of that rule, keeping a YOU rule"),
        "go_to": ("thing", "walk onto the nearest thing of that name (wins if that thing IS WIN, otherwise it destroys the thing)"),
        "put_word": ("word, x, y", "push the nearest copy of that word to the cell x, y of the grid"),
        "act": ("moves: list of up, down, left, right or idle", "make these moves in order, for anything the other tools cannot do"),
    }

    def __init__(self, instruction):
        super().__init__(instruction)
        self.text, self.rules = "", ""
        self.done = []
        self.level = Level()
        self.changed = self.was_reset = False
        self.risky = set()
        self.tried = set()

    def observe(self, text, short, last_action):
        moved = MOVES.get(last_action, (0, 0))
        if last_action:
            self.done.append(last_action)
        self.changed = text != self.text
        self.was_reset = "environment reset" in text
        first = not self.text
        self.text = text
        self.rules = text.partition("Active rules:")[2].partition("Objects on the map:")[0].strip()
        objects = []
        for line in text.partition("Objects on the map:")[2].strip().splitlines():
            x = y = 0
            for n, d in re.findall(r"(-?\d+) steps? (to the right|to the left|up|down)", line):
                n = int(n)
                x += {"to the right": n, "to the left": -n}.get(d, 0)
                y += {"down": n, "up": -n}.get(d, 0)
            name = re.split(r" -?\d+ step", line)[0].strip()
            word = re.match(r"rule `(.+)`", name)
            if name:
                objects.append((word.group(1).lower() if word else "=" + name, x, y))
        self.level.update(objects, moved if self.changed else (0, 0), first or self.was_reset)

    def situation(self):
        lv = self.level
        cells = {c: w for c, w in lv.things.items()}
        cells.update({c: w.upper() for c, w in lv.words.items()})
        cells[lv.you] = "@me@"
        xs, ys = [c[0] for c in cells], [c[1] for c in cells]
        w = max(len(v) for v in cells.values()) + 1
        rows = ["y\\x".rjust(4) + "".join(str(x).rjust(w) for x in range(min(xs), max(xs) + 1))]
        for y in range(min(ys), max(ys) + 1):
            rows.append(str(y).rjust(4) + "".join(cells.get((x, y), ".").rjust(w) for x in range(min(xs), max(xs) + 1)))
        return (
            "The level as a grid. x grows to the right, y grows downward. CAPITALS are rule words, small letters are things, @me@ is where you are:\n"
            + "\n".join(rows)
            + f"\n\nActive rules:\n{self.rules}\n\nYour moves so far ({len(self.done)} of 100): {', '.join(self.done[-40:]) or 'none'}"
        )

    def advice(self):
        return (
            "How this version works: a rule is three words in a line, left to right or top to bottom: THING IS PROPERTY. Words can always be pushed, "
            "one cell per move, several in a row at once. A thing that IS STOP blocks you and blocks words. You win by walking onto a thing that IS WIN. "
            "A thing you walk over, or push a word onto, is destroyed. That is fine for things you do not need. If no YOU rule is left the level starts over as a new one.\n"
            "Think about: which thing can be WIN, and can you reach it? A wall of things only blocks you while their STOP rule holds, so breaking that rule opens the way. "
            "If the words you need cannot be moved, you can become another thing: push its word so that THING IS YOU, which moves you to where that thing is. "
            "If the thing that IS WIN does not exist on the map, make another thing WIN. Consider every word on the map, also one that is part of a rule you do not need. A word on the outer edge can only slide along that edge. If a rule cannot be made one way, use another copy of a word or line it up vertically. "
            "Usually a plan is break_rule and/or make_rule, then go_to."
        )

    def interrupt(self):
        reset, self.was_reset = self.was_reset, False  # said once, or it would stop every new plan too
        return "the level started over because nothing was YOU any more" if reset else None

    def fallback(self):
        return "idle"

    def autopilot(self):
        """Fixed order: walk to a thing that is WIN, else make one WIN, else break a STOP rule, else a random move.
        Each choice is made once per state of the rule words."""
        import random

        state = frozenset(self.level.words.items())
        rules, words = rules_of(self.level.words), set(self.level.words.values())
        things = sorted(set(self.level.things.values()))
        steps = [("go_to", {"thing": t}) for t in things if (t, "win") in rules]
        steps += [("make_rule", {"subject": t, "property": "win"}) for t in things if (t, "win") not in rules and {t, "win"} <= words]
        steps += [("break_rule", {"subject": a, "property": b}) for a, b in sorted(rules) if b == "stop"]
        for tool, args in steps:
            key = (tool, *args.values(), state)
            if key not in self.tried:
                self.tried.add(key)
                return [{"tool": tool, "args": args}]
        return [{"tool": "act", "args": {"moves": [random.choice(list(MOVES))]}}]

    def _follow(self, plan_again):
        """Search, walk, and search again whenever a move is blocked by an edge we did not know."""
        for _ in range(12):
            moves = plan_again()
            if moves is None:
                raise ToolFailed("found no way to do this from here")
            for m in moves:
                d = MOVES[m]
                lv = self.level
                blocker = lv.push(lv.you, lv.words, rules_of(lv.words), d)
                before = rules_of(lv.words)
                end = lv.you
                while True:
                    end = (end[0] + d[0], end[1] + d[1])
                    if end not in lv.words:
                        break
                yield m
                if not self.changed and blocker[2] is None:
                    axis = 0 if d[0] else 1
                    if d[axis] > 0:
                        lv.hi[axis] = min(lv.hi[axis], end[axis] - 1)
                    else:
                        lv.lo[axis] = max(lv.lo[axis], end[axis] + 1)
                    break
                if {r for r in before if r[1] == "you"} != {r for r in rules_of(self.level.words) if r[1] == "you"}:
                    return "done: what counts as YOU has changed, look again"
            else:
                return "done, rules now: " + self.rules.replace("\n", "; ")
        raise ToolFailed("kept getting blocked")

    def _names(self, subject, prop):
        s, p = str(subject).strip().lower(), str(prop).strip().lower()
        have = Counter(self.level.words.values())
        for w in (s, p):
            if not have[w]:
                raise ToolFailed(f"there is no word {w.upper()} on the map")
        return s, p

    def tool_make_rule(self, subject, property):
        s, p = self._names(subject, property)

        if (s, p) in rules_of(self.level.words):
            return "that rule is already active"
        if p in ("win", "you") and s != "baba" and s not in self.level.things.values():
            raise ToolFailed(f"there is no {s} thing on the map, only the word, so {s.upper()} IS {p.upper()} would be useless")
        if self._path(s, p, (0,), 4) is None:
            yield from self._find_edges()
        key = (s, p, frozenset(self.level.words.items()))
        if key not in self.risky and self._path(s, p, (0,), 6) is None:
            # Do not start on a plan that needs room we have never seen: half of it would wreck the level.
            sure = []
            for b in ("win", "you"):
                for a in sorted({"baba", *self.level.things.values()}):
                    if (a, b) != (s, p) and (a, b) not in rules_of(self.level.words) and {a, b} <= set(self.level.words.values()) and (a, b) != ("baba", "win"):
                        path = self._path(a, b, (0,), 2)
                        if path:
                            sure.append(f"{a.upper()} IS {b.upper()} ({len(path)} moves)")
            if sure:
                self.risky.add(key)
                raise ToolFailed(
                    f"{s.upper()} IS {p.upper()} cannot be made inside the level as drawn, nothing was moved. Rules that can be made from here: "
                    + ", ".join(sure) + ". Asking for the same rule again will try it anyway, in case the level is larger than drawn"
                )
        return (yield from self._follow(lambda: self._path(s, p, (0, 1, 2), 6)))

    def _find_edges(self):
        """Walk to each side we can reach without pushing anything and step outward until something stops us."""
        lv = self.level
        while True:
            back, queue = {lv.you: None}, [lv.you]
            goal = None
            for c in queue:
                for name, d in MOVES.items():
                    n = (c[0] + d[0], c[1] + d[1])
                    axis = 0 if d[0] else 1
                    known = lv.hi[axis] < 99 if d[axis] > 0 else lv.lo[axis] > -99
                    if not all(lv.seen[i] <= n[i] <= lv.seen[i + 2] for i in (0, 1)):
                        if not known:
                            goal = (c, name)
                            break
                    elif n not in back and n not in lv.words and n not in lv.things:
                        back[n] = (c, name)
                        queue.append(n)
                if goal:
                    break
            if not goal or len(self.done) > 60:
                return
            path, c = [goal[1]], goal[0]
            while back[c]:
                c, name = back[c]
                path.append(name)
            for name in reversed(path):
                yield name
            d = MOVES[goal[1]]
            axis = 0 if d[0] else 1
            if not self.changed:
                if d[axis] > 0:
                    lv.hi[axis] = lv.you[axis]
                else:
                    lv.lo[axis] = lv.you[axis]

    def _path(self, s, p, margins, seconds):
        def estimate(you, words):
            at = {}
            for c, w in words.items():
                at.setdefault(w, []).append(c)
            best = 99
            for i in at.get("is", []):
                for dx, dy in ((1, 0), (0, 1)):
                    a = min((far(c, (i[0] - dx, i[1] - dy)) for c in at.get(s, [])), default=99)
                    b = min((far(c, (i[0] + dx, i[1] + dy)) for c in at.get(p, [])), default=99)
                    best = min(best, a + b)
            return best

        return self.level.search(lambda y, w, r, t: (s, p) in r and any(b == "you" for _, b in r), estimate, seconds, keep=s, margins=margins)

    def tool_break_rule(self, subject, property):
        s, p = self._names(subject, property)
        if (s, p) not in rules_of(self.level.words):
            return "that rule is not active"
        return (yield from self._follow(lambda: self.level.search(lambda y, w, r, t: (s, p) not in r and any(b == "you" for _, b in r), lambda y, w: 0)))

    def tool_put_word(self, word, x, y):
        w, _ = self._names(word, word)
        to = (int(x), int(y))
        return (yield from self._follow(lambda: self.level.search(lambda you, words, r, t: words.get(to) == w, lambda you, words: min(far(c, to) for c, n in words.items() if n == w))))

    def tool_go_to(self, thing):
        t = str(thing).strip().lower()
        spots = [c for c, n in self.level.things.items() if n == t]
        if not spots:
            raise ToolFailed(f"there is no {t} on the map (small letters are things, capitals are only words)")
        return (yield from self._follow(lambda: self.level.search(lambda y, w, r, on: on == t, lambda y, w: min(far(y, c) for c in spots) / 2, keep=t)))

    def tool_act(self, moves):
        bad = [m for m in moves if m not in MOVES and m != "idle"]
        if bad:
            raise ToolFailed(f"not a move: {bad[0]!r}")
        for i, m in enumerate(moves):
            yield m
            if m != "idle" and not self.changed:
                raise ToolFailed(f"move {i + 1} ({m}) was blocked, nothing moved")
        return "done, rules now: " + self.rules.replace("\n", "; ")
