from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple
from itertools import combinations
import time

import pulp
from backend.logic.explainer import explain_solution, build_structured_steps
from backend.logic.models import Tile, TileSet, GameState


ALL_COLORS = ["red", "blue", "yellow", "black"]
MAX_JOKERS_IN_GAME = 2
MAX_COPIES = 2
# Any run of 6+ tiles can be split into runs of 3-5, so longer ones are not needed.
MAX_NEW_RUN = 5
# Playing one more tile always outweighs every "keep the board as it is" bonus.
TILE_WEIGHT = 1000


@dataclass(frozen=True)
class CandidateSet:
    """A legal set described by tile types, not by physical tiles."""
    kind: str  # "run" or "group"
    slots: Tuple[Tuple[int, str], ...]  # (value, color) of every position
    jokers: Tuple[int, ...]  # positions in slots that are filled by a joker

    def real_tiles(self) -> Counter:
        return Counter(slot for i, slot in enumerate(self.slots) if i not in self.jokers)


def solve_max_rack_tiles_ilp(game_state: GameState):
    start_time = time.time()

    board_joker_count = count_jokers_in_board(game_state)
    rack_joker_count = count_jokers_in_rack(game_state)
    total_jokers_available = board_joker_count + rack_joker_count

    def failure(message, solver_status, candidate_count=0):
        return {
            "status": "error",
            "message": message,
            "solver_status": solver_status,
            "candidate_count": candidate_count,
            "solve_time_seconds": round(time.time() - start_time, 4),
            "tiles_used_count": 0,
            "remaining_rack": game_state.rack,
            "new_board": game_state.board,
        }

    if total_jokers_available > MAX_JOKERS_IN_GAME:
        return failure("Invalid input: Rummikub has at most 2 jokers", "Invalid input")

    board_count = count_types(t for s in game_state.board for t in s.tiles)
    rack_count = count_types(game_state.rack)
    available = board_count + rack_count

    candidates = generate_candidate_sets(game_state, available, total_jokers_available)

    if not candidates:
        return failure("No legal candidate sets found", "No candidates")

    problem = pulp.LpProblem("Rummikub_Max_Rack_Tiles", pulp.LpMaximize)

    # How many times each set is built (a set can appear twice).
    x = [
        pulp.LpVariable(f"set_{i}", lowBound=0, upBound=MAX_COPIES, cat="Integer")
        for i in range(len(candidates))
    ]

    uses = {}
    for i, candidate in enumerate(candidates):
        for tile_type, amount in candidate.real_tiles().items():
            uses.setdefault(tile_type, []).append(amount * x[i])

    # For every tile type: board copies must be used, rack copies may be used.
    for index, tile_type in enumerate(sorted(available)):
        used = pulp.lpSum(uses.get(tile_type, []))
        problem += used >= board_count[tile_type], f"board_{index}"
        problem += used <= available[tile_type], f"available_{index}"

    jokers_used = pulp.lpSum(len(c.jokers) * x[i] for i, c in enumerate(candidates))
    problem += jokers_used >= board_joker_count, "all_board_jokers_must_be_used"
    problem += jokers_used <= total_jokers_available, "cannot_use_more_jokers_than_available"

    tiles_on_board = pulp.lpSum(len(c.slots) * x[i] for i, c in enumerate(candidates))
    problem += TILE_WEIGHT * tiles_on_board + keep_board_bonus(problem, game_state, candidates, x)

    problem.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=3))

    solver_status = pulp.LpStatus[problem.status]

    if solver_status != "Optimal":
        message = (
            "Solver ran out of time before finding a solution"
            if solver_status == "Not Solved"
            else f"No optimal solution found: {solver_status}"
        )
        return failure(message, solver_status, len(candidates))

    chosen = [
        candidate
        for i, candidate in enumerate(candidates)
        for _ in range(round(x[i].value() or 0))
    ]
    chosen = merge_new_runs(chosen, game_state)

    new_board = []
    joker_assignments = []
    used = Counter()

    for candidate in chosen:
        tiles = []
        for position, (value, color) in enumerate(candidate.slots):
            is_joker = position in candidate.jokers
            tiles.append(Tile(value=value, color=color, is_joker=is_joker))
            if is_joker:
                joker_assignments.append(
                    {"value": value, "color": color, "type": candidate.kind}
                )
        new_board.append(TileSet(tiles=sort_tiles(tiles)))
        used += candidate.real_tiles()

    # Rack tiles that were not needed to cover the new board stay in the rack.
    to_play = used - board_count
    jokers_to_play = len(joker_assignments) - board_joker_count
    tiles_used_count = sum(to_play.values()) + jokers_to_play

    remaining_rack = []
    for tile in game_state.rack:
        if tile.is_joker:
            if jokers_to_play > 0:
                jokers_to_play -= 1
                continue
        elif to_play[(tile.value, tile.color.value)] > 0:
            to_play[(tile.value, tile.color.value)] -= 1
            continue
        remaining_rack.append(tile)

    result = {
        "status": "success",
        "message": "ILP solved successfully",
        "solver_status": solver_status,
        "candidate_count": len(candidates),
        "solve_time_seconds": round(time.time() - start_time, 4),
        "tiles_used_count": tiles_used_count,
        "remaining_rack": remaining_rack,
        "new_board": new_board,
        "joker_assignments": joker_assignments,
    }

    result["steps"] = explain_solution(game_state, result)
    result["structured_steps"] = build_structured_steps(game_state, result)

    return result


def count_jokers_in_board(game_state: GameState) -> int:
    return sum(
        1
        for tile_set in game_state.board
        for tile in tile_set.tiles
        if tile.is_joker
    )


def count_jokers_in_rack(game_state: GameState) -> int:
    return sum(1 for tile in game_state.rack if tile.is_joker)


def count_types(tiles) -> Counter:
    return Counter((t.value, t.color.value) for t in tiles if not t.is_joker)


def generate_candidate_sets(
    game_state: GameState,
    available: Counter,
    max_jokers: int,
) -> List[CandidateSet]:
    candidates = {}

    def add(kind, slots):
        # Positions that have no real tile must be jokers.
        missing = [i for i, slot in enumerate(slots) if not available[slot]]
        if len(missing) > max_jokers:
            return
        others = [i for i in range(len(slots)) if i not in missing]
        for extra in range(max_jokers - len(missing) + 1):
            for chosen in combinations(others, extra):
                jokers = tuple(sorted(missing + list(chosen)))
                candidates[CandidateSet(kind, tuple(slots), jokers)] = None

    for value in range(1, 14):
        for size in (3, 4):
            for colors in combinations(ALL_COLORS, size):
                add("group", [(value, color) for color in colors])

    for color in ALL_COLORS:
        for start in range(1, 12):
            for length in range(3, MAX_NEW_RUN + 1):
                if start + length - 1 <= 13:
                    add("run", [(v, color) for v in range(start, start + length)])

    # Longer runs that are already on the board (or grow from them), so they
    # can stay in one piece.
    for tile_set in game_state.board:
        real = [t for t in tile_set.tiles if not t.is_joker]
        if len(tile_set.tiles) < 3 or not real or len({t.color for t in real}) != 1:
            continue
        values = [t.value for t in real]
        color = real[0].color.value
        for start in range(1, min(values) + 1):
            first_end = max(max(values), start + max(len(tile_set.tiles), MAX_NEW_RUN + 1) - 1)
            for end in range(first_end, 14):
                add("run", [(v, color) for v in range(start, end + 1)])

    return list(candidates)


def keep_board_bonus(problem, game_state, candidates, x):
    """Among equally good solutions, prefer the ones that keep board sets together."""
    matches = {}
    for index, tile_set in enumerate(game_state.board):
        real = count_types(tile_set.tiles)
        jokers = len(tile_set.tiles) - sum(real.values())
        for i, c in enumerate(candidates):
            tiles = c.real_tiles()
            if len(c.jokers) >= jokers and all(tiles[k] >= n for k, n in real.items()):
                exact = len(c.slots) == len(tile_set.tiles) and len(c.jokers) == jokers
                score = 2 * len(tile_set.tiles) + (1 if exact else 0)
                y = pulp.LpVariable(f"keep_{index}_{i}", cat="Binary")
                matches.setdefault(index, []).append((i, score, y))

    by_candidate = {}
    for index, options in matches.items():
        problem += pulp.lpSum(y for _, _, y in options) <= 1, f"keep_once_{index}"
        for i, _, y in options:
            by_candidate.setdefault(i, []).append(y)
    for i, ys in by_candidate.items():
        problem += pulp.lpSum(ys) <= x[i], f"keep_needs_set_{i}"

    return pulp.lpSum(score * y for options in matches.values() for _, score, y in options)


def merge_new_runs(chosen, game_state):
    """Join back-to-back runs (1-3 + 4-6), but never touch sets already on the board."""
    old = Counter(
        tuple(sorted(count_types(s.tiles).items())) for s in game_state.board
    )
    kept, loose = [], []
    for c in chosen:
        key = tuple(sorted(c.real_tiles().items()))
        if old[key] > 0:
            old[key] -= 1
            kept.append(c)
        else:
            loose.append(c)

    runs = sorted((c for c in loose if c.kind == "run"), key=lambda c: (c.slots[0][1], c.slots[0][0]))
    merged = []
    while runs:
        current = runs.pop(0)
        while True:
            last_value, color = current.slots[-1]
            following = next((r for r in runs if r.slots[0] == (last_value + 1, color)), None)
            if following is None:
                break
            runs.remove(following)
            offset = len(current.slots)
            current = CandidateSet(
                "run",
                current.slots + following.slots,
                current.jokers + tuple(j + offset for j in following.jokers),
            )
        merged.append(current)

    return kept + [c for c in loose if c.kind == "group"] + merged


def sort_tiles(tiles: List[Tile]) -> List[Tile]:
    if not tiles:
        return tiles

    same_color = all(tile.color == tiles[0].color for tile in tiles)
    same_value = all(tile.value == tiles[0].value for tile in tiles)

    if same_color:
        return sorted(tiles, key=lambda tile: tile.value)

    if same_value:
        return sorted(tiles, key=lambda tile: tile.color.value)

    return tiles