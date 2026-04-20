from typing import Optional, Tuple

Grid = list[list[int]]


def find_empty(board: Grid) -> Optional[Tuple[int, int]]:
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                return r, c
    return None


def is_valid(board: Grid, row: int, col: int, val: int) -> bool:
    if any(board[row][c] == val for c in range(9)):
        return False
    if any(board[r][col] == val for r in range(9)):
        return False

    box_r = (row // 3) * 3
    box_c = (col // 3) * 3
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            if board[r][c] == val:
                return False

    return True


def candidates(board: Grid, row: int, col: int) -> list[int]:
    if board[row][col] != 0:
        return []

    used = set(board[row])
    used.update(board[r][col] for r in range(9))

    box_r = (row // 3) * 3
    box_c = (col // 3) * 3
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            used.add(board[r][c])

    return [v for v in range(1, 10) if v not in used]


def find_best_empty(board: Grid) -> Optional[Tuple[int, int, list[int]]]:
    """MRV heuristic: choose empty cell with the fewest candidates."""
    best = None
    best_len = 10

    for r in range(9):
        for c in range(9):
            if board[r][c] != 0:
                continue
            opts = candidates(board, r, c)
            if len(opts) == 0:
                return (r, c, [])
            if len(opts) < best_len:
                best = (r, c, opts)
                best_len = len(opts)
                if best_len == 1:
                    return best

    return best


def is_consistent_grid(board: Grid) -> bool:
    """Check whether current givens violate Sudoku constraints."""
    for r in range(9):
        vals = [v for v in board[r] if v != 0]
        if len(vals) != len(set(vals)):
            return False

    for c in range(9):
        vals = [board[r][c] for r in range(9) if board[r][c] != 0]
        if len(vals) != len(set(vals)):
            return False

    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            vals = []
            for r in range(br, br + 3):
                for c in range(bc, bc + 3):
                    if board[r][c] != 0:
                        vals.append(board[r][c])
            if len(vals) != len(set(vals)):
                return False

    return True


def solve_sudoku(board: Grid) -> bool:
    if not is_consistent_grid(board):
        return False

    best = find_best_empty(board)
    if best is None:
        return True

    row, col, options = best
    for val in options:
        board[row][col] = val
        if solve_sudoku(board):
            return True
        board[row][col] = 0

    return False
