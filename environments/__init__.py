"""Procedurally seeded 2D worlds with sensor noise and replanning."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from datasets import observe

MOVES = ((0, 1), (1, 0), (0, -1), (-1, 0))


def neighbours(point, size):
    for dx, dy in MOVES:
        x, y = point[0] + dx, point[1] + dy
        if 0 <= x < size and 0 <= y < size:
            yield x, y


def path(start, goal, size, blocked):
    queue = deque([start])
    previous = {start: None}
    while queue:
        current = queue.popleft()
        if current == goal:
            route = []
            while previous[current] is not None:
                route.append(current)
                current = previous[current]
            return route[::-1]
        for pos in neighbours(current, size):
            if pos not in blocked and pos not in previous:
                previous[pos] = current
                queue.append(pos)
    return []


@dataclass
class World:
    size: int
    tiles: set
    resources: list
    home: tuple
    start: tuple
    hazard_track: list


def world(seed, size):
    if not 5 <= size <= 20:
        raise ValueError("grid size outside benchmark bound")
    rng = np.random.default_rng(seed)
    start, home = (0, 0), (size - 1, size - 1)
    interior = [(x, y) for x in range(size) for y in range(size) if (x, y) not in (start, home)]
    shuffled = [interior[i] for i in rng.permutation(len(interior))]
    targets = shuffled[:4]
    tiles = set(shuffled[4:4 + size * size // 5])
    for target in [*targets, home]:
        if not path(start, target, size, tiles):
            # Reserve a Manhattan corridor only when necessary.
            tiles.difference_update((x, 0) for x in range(target[0] + 1))
            tiles.difference_update((target[0], y) for y in range(target[1] + 1))
    row = size // 2
    track = [(row, y) for y in range(size) if (row, y) not in tiles]
    return World(size, tiles, targets, home, start, track or [(0, 1)])


def episode(router, seed, size=7, noise=0.85, change=True, memory=True, detail=False):
    env = world(seed, size)
    rng = np.random.default_rng([seed, 412])
    required = int(rng.integers(4))
    alternate = (required + 1) % 4
    current, blocked, timeline = env.start, set(), []
    cargo = collisions = travelled = 0
    target_symbol = required
    shortest = None
    switch = max(4, size - 1)
    budget = size * 7
    for step in range(budget):
        if step == 0 or (change and step == switch and cargo == 0):
            target_symbol = required if step == 0 else alternate
            readings = np.asarray([observe(target_symbol, rng, noise) for _ in range(3)])
            selected, _, _, _ = router.classify(readings)
            goal_code = int(np.bincount(selected, minlength=4).argmax())
            if step == 0:
                shortest = len(path(current, env.resources[target_symbol], size, env.tiles))
        visible = set(neighbours(current, size))
        if not memory:
            blocked.clear()
        blocked.update(env.tiles & visible)
        hazard = env.hazard_track[step % len(env.hazard_track)]
        goal = env.home if cargo else env.resources[goal_code]
        route = path(current, goal, size, blocked | ({hazard} & visible))
        if route:
            candidate = route[0]
            if candidate == hazard:
                collisions += 1
            elif candidate not in env.tiles:
                current = candidate
                travelled += 1
        if not cargo and current == env.resources[target_symbol]:
            cargo = 1
        if detail:
            timeline.append({"tick": step, "agent": current, "hazard": hazard, "goal": goal,
                             "known_obstacles": sorted(blocked), "cargo": cargo,
                             "instruction": target_symbol, "decoded": goal_code})
        if cargo and current == env.home:
            break
    success = bool(cargo and current == env.home)
    result = {"success": success, "steps": step + 1, "travelled": travelled, "collisions": collisions,
              "initial_oracle_pickup_distance": shortest, "known_obstacles": len(blocked)}
    if detail:
        result.update(world={"size": size, "obstacles": sorted(env.tiles), "resources": env.resources,
                             "home": env.home}, timeline=timeline)
    return result
