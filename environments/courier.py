"""Deterministic 2-D courier with visible neighbours, remembered walls and a moving gate."""
from functools import lru_cache
from itertools import groupby
from operator import index

from environments import MOVES, path, world

MAPS = ("local", "forget", "survey")


def bit(point, side):
    return 1 << (point[1]*side+point[0])


def location(mask, side):
    pos = mask.bit_length()-1
    return pos % side, pos//side


def gate(side, walls):
    """Prefer the centre column. Bail out to other columns for a connected track."""
    for x in sorted(range(side), key=lambda v: abs(v-side//2)):
        runs = (list(g) for open_, g in groupby(range(side), key=lambda y: (x, y) not in walls) if open_)
        track = [(x, y) for y in max(runs, key=len, default=[])]
        if len(track) > 1:
            return tuple(track+track[-2:0:-1])
    raise ValueError("no moving gate possible")


@lru_cache(maxsize=8)
def geometry(side):
    if type(side) is not int or not 5 <= side <= 20:
        raise ValueError("unsupported board size")
    all_cells = (1 << (side*side))-1
    left_edge = sum(1 << (side*i) for i in range(side))
    right_edge = left_edge << (side-1)
    directions = {}
    for pos in range(side*side):
        x, y = pos % side, pos//side
        directions[1 << pos] = tuple(bit((x+i, y+j), side) for i, j in MOVES
                                     if 0 <= x+i < side and 0 <= y+j < side)
    return all_cells, all_cells ^ left_edge, all_cells ^ right_edge, directions


def advance(position, target, blocked, side):
    """First step of shortest known path. One Python integer stores the BFS frontier."""
    if position == target:
        return position
    grid, from_left, from_right, moves = geometry(side)
    allowed = grid & ~blocked
    frontier = target & allowed
    adjacent = moves[position]
    visible = sum(adjacent)
    while frontier:
        options = visible & frontier
        if options:
            return next(a for a in adjacent if options & a)
        allowed &= ~frontier
        frontier = ((frontier << side) | (frontier >> side) |
                    ((frontier & from_left) >> 1) | ((frontier & from_right) << 1)) & allowed
    return position


class Courier:
    """A plan is committed before navigation. True task labels never enter this class."""

    def __init__(self, seed, side, step_factor=12):
        if type(step_factor) is not int or not 1 <= step_factor <= 50:
            raise ValueError("invalid time budget")
        self.limit = side*step_factor
        self.side = side
        env = world(seed, side)
        self.stations = tuple(bit(point, side) for point in env.resources)
        self.start, self.depot = bit(env.start, side), bit(env.home, side)
        self.track = tuple(bit(p, side) for p in gate(side, env.tiles))
        self.walls = sum(bit(p, side) for p in env.tiles)
        self.near = geometry(side)[3]
        places = [env.start, *env.resources, env.home]
        self.distances = [[len(path(x, y, side, env.tiles)) for y in places] for x in places]

    def describe(self):
        side = self.side
        return {"side": side, "depot": location(self.depot, side),
                "start": location(self.start, side), "limit": self.limit,
                "stations": [location(p, side) for p in self.stations],
                "gate": [location(p, side) for p in self.track],
                "walls": [location(p, side) for p in self.near if p & self.walls]}

    def run(self, itinerary, mode="local", *, trace=False):
        task = tuple(index(x) for x in itinerary)
        if mode not in MAPS or len(task) != 4 or min(task) < 0 or max(task) >= 4:
            raise ValueError("invalid plan")
        visits = [0, *(i+1 for i in task), 5]
        shortest = sum(self.distances[a][b] for a, b in zip(visits, visits[1:]))
        side, position, walls = self.side, self.start, self.walls
        carried = moved = 0
        remembered = walls if mode == "survey" else 0
        history = []
        delivered = False
        for t in range(self.limit):
            visible = sum(self.near[position])
            remembered = (0 if mode == "forget" else remembered) | (visible & walls)
            hazard = self.track[t % len(self.track)]
            target = self.stations[task[carried]] if carried < 4 else self.depot
            before = position
            if position == target and carried < 4:
                carried += 1
                action = "collect"
            else:
                position = advance(position, target, remembered | (hazard & visible), side)
                if position != before:
                    if position & (walls | hazard) or not position & visible:
                        raise ArithmeticError("invalid movement")
                    moved += 1
                    action = "move"
                else:
                    action = "wait"
            delivered = carried == 4 and position == self.depot
            if trace:
                history.append({"tick": t+1, "action": action, "position": location(position, side),
                    "previous": location(before, side), "target": location(target, side),
                    "gate": location(hazard, side), "cargo": carried,
                    "known": [location(p, side) for p in self.near if p & remembered]})
            if delivered:
                break
        if delivered and (moved < shortest or t+1 < shortest+4):
            raise ArithmeticError("violated path lower bound")
        measures = (int(delivered), t+1, moved, shortest, carried, remembered.bit_count())
        if trace:
            return measures, history
        return measures
