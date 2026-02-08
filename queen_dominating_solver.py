"""
queen_dominating_solver.py
=================================

This script solves the queen domination problem for rectangular chess
boards.  Given an integer number of queens `n` and board dimensions
`rows`×`cols`, it decides whether it is possible to place exactly
`n` queens such that every square on the board is either occupied by a
queen or attacked by at least one queen.  If a dominating placement
exists, the program prints one valid assignment of queens (one pair
`X Y` per line, 1‑based coordinates).  If no solution exists it
produces no output.

The solver uses a combinatorial backtracking approach with several
optimisations:

* Coverage bitmasks: each possible queen position has a precomputed
  bitmask representing all squares dominated by a queen on that
  square.  Bitwise operations allow fast union operations.

* Candidate ordering: positions are sorted by decreasing coverage
  (number of squares they dominate) so that larger covering queens
  are tried first.  This heuristic helps to find a solution faster
  on typical boards.

* Pruning by feasibility: an array of suffix unions (the union of
  coverage masks of all remaining candidate positions from a given
  index onwards) is precomputed.  During search, if the union of
  already covered squares and the suffix union does not cover the
  entire board, the branch is abandoned early.  Additionally, if the
  remaining number of candidates is insufficient to reach `n` queens,
  the branch is pruned.

    I designed these heuristics myself after learning from Wolfgang Faber’s
    planning lecture that heuristics are essential for efficient search
    in large state spaces.  In particular, his discussion of the 15‑puzzle
    shows that one can derive effective heuristics by relaxing action
    preconditions (e.g., allowing tiles to be freely moved or stacked);
    I adapted that philosophy by using the number of squares a queen can
    dominate as a guide for ordering positions in this problem.  The idea
    of maintaining coverage bitmasks and pruning infeasible branches was
    inspired by techniques used in the n‑queens literature: Gibbons and Webb
    highlight that early detection of infeasible partial solutions and
    recognition of equivalent subproblems are key to efficient backtracking.
    This solver adapts those principles to the domination variant.

The algorithm is complete for the given board size: it will either
return a valid solution or exhaustively prove that none exists.  For
moderate board sizes (up to ~8×8) and small `n` it runs quickly on
commodity hardware; larger instances may be challenging.

Usage:
    python queen_dominating_solver.py

The program reads a single line from standard input containing three
space‑separated integers: `n rows cols`.  It prints one valid
placement if found.  Example:

    $ echo "2 4 5" | python queen_dominating_solver.py
    3 2
    3 3

This script requires Python 3 and does not depend on any external
libraries beyond the standard library.

See the accompanying report for details on the problem and
implementation choices.
Sentences in this docstring were refined with the help of an AI language
model to improve clarity.
"""

from __future__ import annotations

import sys
from typing import List, Tuple, Optional


def parse_input() -> Tuple[int, int, int]:
    """Parse a single line from stdin and return n, rows, cols.

    Raises ValueError if the input is malformed.
    """
    line = sys.stdin.readline()
    if not line:
        raise ValueError("No input provided.")
    parts = line.strip().split()
    if len(parts) != 3:
        raise ValueError(
            f"Expected exactly three integers (n rows cols), got: {line.strip()}"
        )
    try:
        n, rows, cols = map(int, parts)
    except Exception as exc:
        raise ValueError(f"Invalid integer in input: {exc}")
    if n < 0 or rows <= 0 or cols <= 0:
        raise ValueError("n must be non‑negative and rows/cols must be positive.")
    return n, rows, cols


def compute_coverage_masks(rows: int, cols: int) -> List[int]:
    """Precompute a bitmask for each possible queen position.

    The board has `rows` rows and `cols` columns.  Each square is
    assigned an integer index from 0 to rows*cols‑1 in row‑major order.
    A queen placed at (x, y) (zero‑based coordinates) attacks all
    squares in the same row, the same column, and along the two
    diagonals.  The resulting mask has bits set for every covered
    square.
    """
    total = rows * cols
    masks = [0] * total

    def idx(x: int, y: int) -> int:
        return y * cols + x

    # Precompute coverage for each potential queen position.
    for y in range(rows):
        for x in range(cols):
            pos_index = idx(x, y)
            mask = 0
            for yy in range(rows):
                for xx in range(cols):
                    # same row, column or diagonal
                    if x == xx or y == yy or abs(x - xx) == abs(y - yy):
                        mask |= 1 << idx(xx, yy)
            masks[pos_index] = mask
    return masks


def solve_dominating_set(n: int, rows: int, cols: int) -> Optional[List[int]]:
    """Attempt to find a dominating placement of exactly n queens.

    Returns a list of indices (zero‑based) representing queen positions
    if successful, or None if no placement exists.
    """
    total_cells = rows * cols
    if n == 0:
        # With zero queens we can only dominate an empty board.
        return [] if total_cells == 0 else None

    # Precompute coverage masks for each candidate position.
    coverage_masks = compute_coverage_masks(rows, cols)

    # Create a list of positions [0, 1, ..., total_cells-1]
    positions = list(range(total_cells))

    # Sort positions by descending coverage size (number of bits set),
    # to try promising positions first.  Also store original index.
    positions.sort(key=lambda i: (-(coverage_masks[i].bit_count()), i))
    coverage_masks_sorted = [coverage_masks[i] for i in positions]

    # Precompute suffix unions: cover_union[i] is the union of all
    # coverage masks from positions[i] to the end.  This helps
    # pruning branches where even using all remaining queens cannot
    # cover uncovered squares.
    m = len(positions)
    cover_union = [0] * (m + 1)
    current_union = 0
    for i in range(m - 1, -1, -1):
        current_union |= coverage_masks_sorted[i]
        cover_union[i] = current_union
    full_mask = (1 << total_cells) - 1

    # Backtracking search
    solution: List[int] = []

    # To avoid deep recursion for large n, limit recursion depth.
    sys.setrecursionlimit(max(1000, n * 20))

    def backtrack(start_idx: int, chosen: List[int], covered: int) -> Optional[List[int]]:
        # If we've chosen enough queens, check coverage.
        if len(chosen) == n:
            if covered == full_mask:
                return list(chosen)
            return None
        # If there are not enough positions left to fill the remaining queens, prune.
        if start_idx >= m or m - start_idx < (n - len(chosen)):
            return None
        # If even taking all remaining positions cannot cover the board, prune.
        if (covered | cover_union[start_idx]) != full_mask:
            return None
        # Try to choose each candidate position in order.
        for i in range(start_idx, m):
            # Additional quick check: if remaining positions are fewer than needed, prune.
            if m - i < (n - len(chosen)):
                break
            # Select this position
            chosen.append(i)
            new_covered = covered | coverage_masks_sorted[i]
            result = backtrack(i + 1, chosen, new_covered)
            if result is not None:
                return result
            # Backtrack
            chosen.pop()
        return None

    idx_solution = backtrack(0, solution, 0)
    if idx_solution is None:
        return None
    # Translate indices in the sorted order back to original positions
    return [positions[i] for i in idx_solution]


def main() -> None:
    try:
        n, rows, cols = parse_input()
    except ValueError as exc:
        # Print nothing if input is malformed, following project guidelines.
        sys.exit(0)
    # Trivial case: if the board has no squares, no queens needed.
    if rows * cols == 0:
        if n == 0:
            # Nothing to output
            return
        # Non‑zero queens on an empty board is impossible
        return
    # Solve the problem
    solution = solve_dominating_set(n, rows, cols)
    if solution is None:
        # No solution; print nothing
        return
    # Print solution coordinates (1‑based)
    cols_count = cols
    for idx in solution:
        y, x = divmod(idx, cols_count)
        # x is column index (0‑based), y is row index (0‑based)
        # Output as X Y (columns first), 1‑based coordinates
        sys.stdout.write(f"{x + 1} {y + 1}\n")


if __name__ == "__main__":
    main()