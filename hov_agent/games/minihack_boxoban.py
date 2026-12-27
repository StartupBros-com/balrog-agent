"""A push planner for the box puzzles: four-way moves, fewest actions first."""
import heapq
import time
from collections import deque
from itertools import permutations

STEPS = ((0, -1, "north"), (1, 0, "east"), (0, 1, "south"), (-1, 0, "west"))


def solve(floor, goals, boulders, player, seconds=18.0):
    """A list of move names that puts every boulder on a fountain, or None.

    `floor` is the set of cells that are not walls. A greedy search finds some
    solution first, then less greedy ones shorten it while time remains.
    """
    end = time.time() + seconds
    cells = sorted(floor)
    index = {c: i for i, c in enumerate(cells)}
    near = [[(index.get((x + dx, y + dy)), index.get((x - dx, y - dy)), name, dx, dy) for dx, dy, name in STEPS] for x, y in cells]
    goal_set = frozenset(index[g] for g in goals)

    # pushes needed to bring one boulder from each cell to each goal
    dist = []
    for g in sorted(goal_set):
        d = {g: 0}
        queue = deque([g])
        while queue:
            c = queue.popleft()
            x, y = cells[c]
            for dx, dy, _ in STEPS:
                src, stand = index.get((x - dx, y - dy)), index.get((x - 2 * dx, y - 2 * dy))
                if src is not None and stand is not None and src not in d:
                    d[src] = d[c] + 1
                    queue.append(src)
        dist.append(d)
    alive = set().union(*dist)
    orders = list(permutations(range(len(dist))))
    cache = {}

    def estimate(boxes):
        h = cache.get(boxes)
        if h is None:
            h = min(sum(dist[g].get(b, 999) for b, g in zip(boxes, order)) for order in orders)
            cache[boxes] = h
        return h

    def jammed(boxes, t):
        x, y = cells[t]
        for ox in (-1, 0):
            for oy in (-1, 0):
                block = [index.get((x + ox + i, y + oy + j)) for i in (0, 1) for j in (0, 1)]
                if all(c is None or c in boxes for c in block) and any(c in boxes and c not in goal_set for c in block):
                    return True
        return False

    def search(weight, bound):
        start = (tuple(sorted(index[b] for b in boulders)), index[player])
        best = {start: 0}
        parent = {start: None}
        heap = [(weight * estimate(start[0]), 0, start)]
        count = 0
        while heap:
            _, g, state = heapq.heappop(heap)
            if g > best[state]:
                continue
            boxes, p = state
            if frozenset(boxes) == goal_set:
                moves = []
                while parent[state]:
                    state, path = parent[state]
                    moves = path + moves
                return moves
            count += 1
            if count % 256 == 0 and time.time() > end:
                return None
            occupied = set(boxes)
            walk = {p: (0, None, None)}
            queue = deque([p])
            while queue:
                c = queue.popleft()
                for to, _, name, _, _ in near[c]:
                    if to is not None and to not in walk and to not in occupied:
                        walk[to] = (walk[c][0] + 1, c, name)
                        queue.append(to)
            for box in boxes:
                for to, stand, name, _, _ in near[box]:
                    if to is None or stand not in walk or to in occupied or to not in alive:
                        continue
                    cost = g + walk[stand][0] + 1
                    after = occupied - {box} | {to}
                    new = (tuple(sorted(after)), box)
                    if cost >= best.get(new, 1 << 30):
                        continue
                    h = estimate(new[0])
                    if h >= 999 or cost + h >= bound or jammed(after, to):
                        continue
                    best[new] = cost
                    path = [name]
                    c = stand
                    while walk[c][1] is not None:
                        path.append(walk[c][2])
                        c = walk[c][1]
                    parent[new] = (state, path[::-1])
                    heapq.heappush(heap, (cost + weight * h, cost, new))
        return None

    answer = None
    for weight in (5.0, 2.0, 1.3, 1.0):
        if time.time() > end:
            break
        found = search(weight, len(answer) if answer else 1 << 30)
        if found is not None:
            answer = found
    return answer
