from collections import Counter
from typing import List, Dict, Any, Optional

from backend.logic.models import Tile, GameState


def tile_key(tile: Tile) -> tuple:
    """
    Identity of a physical tile. All jokers are the same tile, whatever value
    they currently stand for.
    """
    if tile.is_joker:
        return ("joker",)
    return (tile.value, tile.color.value)


def tile_counter(tiles: List[Tile]) -> Counter:
    return Counter(tile_key(tile) for tile in tiles)


def take_tile(wanted: Tile, available: List[Tile]) -> Optional[Tile]:
    """Remove and return a matching tile, so it can never be used twice."""
    for index, tile in enumerate(available):
        if tile_key(tile) == tile_key(wanted):
            return available.pop(index)
    return None


def plan_moves(game_state: GameState, solver_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Decide, once, where every tile of the new board comes from. Both the text
    explanation and the simulation are built from this plan.
    """
    old_board = game_state.board
    new_board = solver_result.get("new_board", [])
    old_counts = [tile_counter(s.tiles) for s in old_board]
    new_counts = [tile_counter(s.tiles) for s in new_board]

    # new set index -> (old set index, move type)
    origin = {}
    matched_old = set()

    # Unchanged sets first, then extended ones (largest old set first).
    for move_type in ("keep_set", "extend_set"):
        for old_index in sorted(range(len(old_board)), key=lambda i: -len(old_board[i].tiles)):
            if old_index in matched_old:
                continue
            for new_index in range(len(new_board)):
                if new_index in origin:
                    continue
                if move_type == "keep_set":
                    matches = old_counts[old_index] == new_counts[new_index]
                else:
                    matches = not (old_counts[old_index] - new_counts[new_index])
                if matches:
                    origin[new_index] = (old_index, move_type)
                    matched_old.add(old_index)
                    break

    # Tiles that are free to move: every tile of a broken set, and the rack
    # tiles that are being played.
    broken = {
        i: list(old_board[i].tiles)
        for i in range(len(old_board))
        if i not in matched_old
    }
    rack = list(game_state.rack)
    for tile in solver_result.get("remaining_rack", []):
        take_tile(tile, rack)

    moves = []

    for new_index, new_set in enumerate(new_board):
        old_index, move_type = origin.get(new_index, (None, None))
        needed = list(new_set.tiles)
        from_board = {}
        from_rack = []

        if old_index is not None:
            from_board[old_index] = list(old_board[old_index].tiles)
            for tile in old_board[old_index].tiles:
                take_tile(tile, needed)

        for tile in needed:
            # Board tiles must all end up somewhere, so they are used first.
            for set_index, tiles in broken.items():
                taken = take_tile(tile, tiles)
                if taken is not None:
                    from_board.setdefault(set_index, []).append(taken)
                    break
            else:
                taken = take_tile(tile, rack)
                if taken is not None:
                    from_rack.append(taken)

        if move_type is None:
            move_type = "rebuild_set" if from_board else "create_from_rack"

        moves.append({
            "type": move_type,
            "old_index": old_index,
            "tiles": new_set.tiles,
            "from_rack": from_rack,
            "from_board": from_board,
        })

    order = ["keep_set", "extend_set", "create_from_rack", "rebuild_set"]
    return sorted(moves, key=lambda move: order.index(move["type"]))


def explain_solution(game_state: GameState, solver_result: Dict[str, Any]) -> List[str]:
    """
    Build human-readable explanation steps from:
    - original board/rack
    - ILP new_board result
    """
    old_board = game_state.board
    moves = plan_moves(game_state, solver_result)
    steps = []

    kept = [move for move in moves if move["type"] == "keep_set"]
    if kept:
        steps.append("Keep these board sets unchanged:")
        for move in kept:
            index = move["old_index"]
            steps.append(f"- Board set #{index}: {format_tiles(old_board[index].tiles)}")

    for move in moves:
        if move["type"] != "extend_set":
            continue
        index = move["old_index"]
        old_tiles = old_board[index].tiles
        added = subtract_tiles(move["tiles"], old_tiles)
        steps.append(
            f"Add {format_tiles(added)} to board set #{index}: "
            f"{format_tiles(old_tiles)} -> {format_tiles(move['tiles'])}"
        )

    for move in moves:
        if move["type"] == "create_from_rack":
            steps.append(f"Create a new set from your rack: {format_tiles(move['tiles'])}")

    rebuilt = [move for move in moves if move["type"] == "rebuild_set"]
    broken_indexes = sorted(
        set(range(len(old_board)))
        - {move["old_index"] for move in moves if move["old_index"] is not None}
    )
    if broken_indexes:
        steps.append("Break/rearrange these board sets:")
        for index in broken_indexes:
            steps.append(f"- Board set #{index}: {format_tiles(old_board[index].tiles)}")

    for move in rebuilt:
        steps.append(f"Create a new set: {format_tiles(move['tiles'])}")
        if move["from_rack"]:
            steps.append(f"- Take from your rack: {format_tiles(move['from_rack'])}")
        for set_index, tiles in move["from_board"].items():
            steps.append(f"- Take {format_tiles(tiles)} from broken board set #{set_index}")

    joker_assignments = solver_result.get("joker_assignments", [])
    if joker_assignments:
        steps.append("Joker usage:")
        for assignment in joker_assignments:
            steps.append(
                f"- Use a joker as {assignment.get('value')} {assignment.get('color')} "
                f"in a {assignment.get('type')}"
            )

    remaining_rack = solver_result.get("remaining_rack", [])
    if remaining_rack:
        steps.append(f"Tiles left in your rack: {format_tiles(remaining_rack)}")
    else:
        steps.append("No tiles remain in your rack.")

    return steps


def build_structured_steps(game_state: GameState, solver_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The same plan as explain_solution, in the shape the simulation screen reads."""
    steps = []

    for move in plan_moves(game_state, solver_result):
        tiles = format_tiles(move["tiles"])
        index = move["old_index"]

        if move["type"] == "keep_set":
            description = f"Keep board set #{index} unchanged: {tiles}"
        elif move["type"] == "extend_set":
            old_tiles = game_state.board[index].tiles
            description = (
                f"Add {format_tiles(subtract_tiles(move['tiles'], old_tiles))} to board set #{index}: "
                f"{format_tiles(old_tiles)} -> {tiles}"
            )
        elif move["type"] == "create_from_rack":
            description = f"Create a new set from your rack: {tiles}"
        else:
            description = f"Create a new set: {tiles}"

        step = {
            "type": move["type"],
            "description": description,
            "take_from_rack": [tile_to_dict(t) for t in move["from_rack"]],
            "take_from_board": [
                {"set_index": i, "tiles": [tile_to_dict(t) for t in taken]}
                for i, taken in move["from_board"].items()
            ],
            "result_set": {"tiles": [tile_to_dict(t) for t in move["tiles"]]},
        }
        if index is not None:
            step["target_board_set_index"] = index
        steps.append(step)

    return steps


def subtract_tiles(base: List[Tile], to_remove: List[Tile]) -> List[Tile]:
    """Return the tiles in base that are left after removing to_remove."""
    remaining = list(to_remove)
    return [tile for tile in base if take_tile(tile, remaining) is None]


def tile_to_dict(tile: Tile) -> Dict[str, Any]:
    return {
        "value": tile.value,
        "color": tile.color.value if tile.color else None,
        "is_joker": tile.is_joker,
    }


def format_tile(tile: Tile) -> str:
    if tile.is_joker:
        if tile.value is not None and tile.color is not None:
            return f"joker as {tile.value} {tile.color.value}"
        return "joker"

    return f"{tile.value} {tile.color.value}"


def format_tiles(tiles: List[Tile]) -> str:
    return ", ".join(format_tile(tile) for tile in tiles)
