"""Chess engine with Minimax, Alpha-Beta Pruning, and CSP layer.

This single file contains three logical parts:

1) Game rules (board representation, legal move generation, check/checkmate)
2) Minimax search with Alpha-Beta pruning and a heuristic evaluation function
3) A simple constraint satisfaction (CSP) layer that filters moves before search

The Pygame interface (chess_ui.py) imports this module and uses:

- GameState.initial()                        → starting position
- GameState.get_legal_moves()                → legal moves for current player
- GameState.make_move(move)                  → apply a move, get new state
- choose_ai_move(state, ai_color, depth)     → pure Minimax + Alpha-Beta
- choose_move_with_csp_and_minimax(...)      → CSP-filtered Minimax

Castling, en passant and the draw rules are left out; the aim is a clear search, not a full chess engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Iterable, Protocol


# =============================================================================
# 1) Game rules: board, pieces, moves, legal move generation
# =============================================================================

BOARD_SIZE = 8

Color = str  # "white" or "black"
WHITE: Color = "white"
BLACK: Color = "black"


def opponent(color: Color) -> Color:
    return BLACK if color == WHITE else WHITE


@dataclass(frozen=True)
class Move:
    """A chess move: from (row, col) to (row, col), optional promotion.

    Rows: 0..7  (0 = White's back rank, 7 = Black's back rank)
    Cols: 0..7  (0 = "a" file, 7 = "h" file)
    """

    from_row: int
    from_col: int
    to_row: int
    to_col: int
    promotion: Optional[str] = None  # "Q", "R", "B", "N"

    def __str__(self) -> str:
        """Very simple algebraic-style for debugging: e2e4, a7a8Q, etc."""
        return (
            f"{self._square_str(self.from_row, self.from_col)}"
            f"{self._square_str(self.to_row, self.to_col)}"
            f"{self.promotion or ''}"
        )

    @staticmethod
    def _square_str(row: int, col: int) -> str:
        file_char = chr(ord("a") + col)
        rank_char = str(row + 1)
        return f"{file_char}{rank_char}"


class Piece:
    """Minimal piece model: just color + kind.

    kind:
        "K" = King
        "Q" = Queen
        "R" = Rook
        "B" = Bishop
        "N" = Knight
        "P" = Pawn
    """

    __slots__ = ("color", "kind")

    def __init__(self, color: Color, kind: str):
        self.color = color
        self.kind = kind

    def __repr__(self) -> str:
        return f"{self.color[0].upper()}{self.kind}"

    def symbol(self) -> str:
        """Returns a single-character representation.

        Uppercase = white, lowercase = black.
        """

        base = self.kind
        return base.upper() if self.color == WHITE else base.lower()


class GameState:
    """A simple chess board and rules engine.

    Features:
    - Standard 8×8 board
    - Normal pawn/knight/bishop/rook/queen/king moves
    - Captures
    - Pawn promotions (Q/R/B/N)
    - Check, checkmate, stalemate detection
    - Legal move generation that respects pins

    Simplifications (deliberately omitted for this project):
    - Castling
    - En-passant
    - 50-move rule
    - Threefold repetition
    """

    def __init__(
        self,
        board: List[List[Optional[Piece]]],
        turn: Color = WHITE,
        move_number: int = 1,
    ):
        self.board = board
        self.turn = turn
        self.move_number = move_number

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def initial() -> "GameState":
        """Return the standard chess starting position."""
        return GameState(_make_starting_board(), WHITE, 1)

    def clone(self) -> "GameState":
        """Deep copy of the board and game state, for safe what-if moves."""
        new_board: List[List[Optional[Piece]]] = [
            [
                piece if piece is None else Piece(piece.color, piece.kind)
                for piece in row
            ]
            for row in self.board
        ]
        return GameState(new_board, self.turn, self.move_number)

    # ------------------------------------------------------------------
    # Basic board helpers
    # ------------------------------------------------------------------
    def inside(self, row: int, col: int) -> bool:
        return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

    def get_piece(self, row: int, col: int) -> Optional[Piece]:
        if not self.inside(row, col):
            return None
        return self.board[row][col]

    def set_piece(self, row: int, col: int, piece: Optional[Piece]) -> None:
        if not self.inside(row, col):
            raise IndexError("Position out of board")
        self.board[row][col] = piece

    def find_king(self, color: Color) -> Tuple[int, int]:
        """Return (row, col) of the king of the given color."""
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                piece = self.board[r][c]
                if piece and piece.color == color and piece.kind == "K":
                    return r, c
        raise ValueError(f"No king found for color {color}")

    # ------------------------------------------------------------------
    # Printing
    # ------------------------------------------------------------------
    def pretty_print(self) -> None:
        """Print the board in a simple ASCII-art style."""
        print("   +------------------------+")
        for r in range(BOARD_SIZE - 1, -1, -1):
            row_str = f" {r + 1} |"
            for c in range(BOARD_SIZE):
                piece = self.board[r][c]
                ch = piece.symbol() if piece else "."
                row_str += f" {ch}"
            row_str += " |"
            print(row_str)
        print("   +------------------------+")
        print("     a b c d e f g h")
        print(f"Side to move: {self.turn}")

    # ------------------------------------------------------------------
    # Move generation
    # ------------------------------------------------------------------
    def get_legal_moves(self, color: Optional[Color] = None) -> List[Move]:
        """Return all legal moves for the given color.

        If color is None, use the side to move (self.turn).
        """

        if color is None:
            color = self.turn

        pseudo_moves: List[Move] = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                piece = self.board[r][c]
                if piece is None or piece.color != color:
                    continue
                if piece.kind == "P":
                    pseudo_moves.extend(self._pawn_moves(r, c, color))
                elif piece.kind == "N":
                    pseudo_moves.extend(self._knight_moves(r, c, color))
                elif piece.kind == "B":
                    pseudo_moves.extend(self._bishop_moves(r, c, color))
                elif piece.kind == "R":
                    pseudo_moves.extend(self._rook_moves(r, c, color))
                elif piece.kind == "Q":
                    pseudo_moves.extend(self._queen_moves(r, c, color))
                elif piece.kind == "K":
                    pseudo_moves.extend(self._king_moves(r, c, color))

        # Filter out moves that leave own king in check (handle pins)
        legal: List[Move] = []
        for move in pseudo_moves:
            new_state = self.make_move(move)
            if not new_state.is_in_check(color):
                legal.append(move)
        return legal

    # --- piece-specific pseudo moves (ignore check for now) ------------
    def _pawn_moves(self, r: int, c: int, color: Color) -> List[Move]:
        moves: List[Move] = []
        direction = 1 if color == WHITE else -1  # white moves "up" (increasing row)

        start_row = 1 if color == WHITE else 6
        last_rank = 7 if color == WHITE else 0

        # One step forward
        fwd_r = r + direction
        if self.inside(fwd_r, c) and self.get_piece(fwd_r, c) is None:
            # Promotion?
            if fwd_r == last_rank:
                for promo in ("Q", "R", "B", "N"):
                    moves.append(Move(r, c, fwd_r, c, promo))
            else:
                moves.append(Move(r, c, fwd_r, c))

            # Two steps from starting rank
            if r == start_row:
                fwd2_r = r + 2 * direction
                if (
                    self.inside(fwd2_r, c)
                    and self.get_piece(fwd2_r, c) is None
                ):
                    moves.append(Move(r, c, fwd2_r, c))

        # Captures
        for dc in (-1, 1):
            cap_r, cap_c = r + direction, c + dc
            if not self.inside(cap_r, cap_c):
                continue
            target = self.get_piece(cap_r, cap_c)
            if target is not None and target.color != color:
                # Promotion capture?
                if cap_r == last_rank:
                    for promo in ("Q", "R", "B", "N"):
                        moves.append(Move(r, c, cap_r, cap_c, promo))
                else:
                    moves.append(Move(r, c, cap_r, cap_c))

        return moves

    def _knight_moves(self, r: int, c: int, color: Color) -> List[Move]:
        moves: List[Move] = []
        for dr, dc in [
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
            (1, 2),
            (1, -2),
            (-1, 2),
            (-1, -2),
        ]:
            nr, nc = r + dr, c + dc
            if not self.inside(nr, nc):
                continue
            target = self.get_piece(nr, nc)
            if target is None or target.color != color:
                moves.append(Move(r, c, nr, nc))
        return moves

    def _bishop_moves(self, r: int, c: int, color: Color) -> List[Move]:
        return self._get_sliding_moves(r, c, color, directions=[(1, 1), (1, -1), (-1, 1), (-1, -1)])

    def _rook_moves(self, r: int, c: int, color: Color) -> List[Move]:
        return self._get_sliding_moves(r, c, color, directions=[(1, 0), (-1, 0), (0, 1), (0, -1)])

    def _queen_moves(self, r: int, c: int, color: Color) -> List[Move]:
        directions = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
        return self._get_sliding_moves(r, c, color, directions=directions)

    def _king_moves(self, r: int, c: int, color: Color) -> List[Move]:
        moves: List[Move] = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if not self.inside(nr, nc):
                    continue
                target = self.get_piece(nr, nc)
                if target is None or target.color != color:
                    moves.append(Move(r, c, nr, nc))
        return moves

    def _get_sliding_moves(
        self,
        r: int,
        c: int,
        color: Color,
        directions: Iterable[Tuple[int, int]],
    ) -> List[Move]:
        moves: List[Move] = []
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            while self.inside(nr, nc):
                target = self.get_piece(nr, nc)
                if target is None:
                    moves.append(Move(r, c, nr, nc))
                else:
                    if target.color != color:
                        moves.append(Move(r, c, nr, nc))
                    break
                nr += dr
                nc += dc
        return moves

    # ------------------------------------------------------------------
    # Check / checkmate / stalemate
    # ------------------------------------------------------------------
    def is_square_attacked(self, row: int, col: int, by_color: Color) -> bool:
        """Return True if (row, col) is attacked by `by_color`."""

        # Knight attacks
        for dr, dc in [
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
            (1, 2),
            (1, -2),
            (-1, 2),
            (-1, -2),
        ]:
            nr, nc = row + dr, col + dc
            if not self.inside(nr, nc):
                continue
            piece = self.get_piece(nr, nc)
            if piece and piece.color == by_color and piece.kind == "N":
                return True

        # King attacks (adjacent squares)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if not self.inside(nr, nc):
                    continue
                piece = self.get_piece(nr, nc)
                if piece and piece.color == by_color and piece.kind == "K":
                    return True

        # Pawn attacks
        pawn_dir = 1 if by_color == WHITE else -1
        for dc in (-1, 1):
            nr, nc = row - pawn_dir, col + dc
            if not self.inside(nr, nc):
                continue
            piece = self.get_piece(nr, nc)
            if piece and piece.color == by_color and piece.kind == "P":
                return True

        # Sliding pieces: bishop/rook/queen
        directions = [
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),  # diagonals
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),  # straight
        ]
        for dr, dc in directions:
            nr, nc = row + dr, col + dc
            while self.inside(nr, nc):
                piece = self.get_piece(nr, nc)
                if piece is None:
                    nr += dr
                    nc += dc
                    continue
                if piece.color != by_color:
                    break
                if dr == 0 or dc == 0:
                    # rook or queen
                    if piece.kind in ("R", "Q"):
                        return True
                else:
                    # bishop or queen
                    if piece.kind in ("B", "Q"):
                        return True
                break

        return False

    def is_in_check(self, color: Color) -> bool:
        kr, kc = self.find_king(color)
        return self.is_square_attacked(kr, kc, by_color=opponent(color))

    def is_checkmate(self, color: Color) -> bool:
        if not self.is_in_check(color):
            return False
        return len(self.get_legal_moves(color)) == 0

    def is_stalemate(self, color: Color) -> bool:
        if self.is_in_check(color):
            return False
        return len(self.get_legal_moves(color)) == 0

    # ------------------------------------------------------------------
    # Move application
    # ------------------------------------------------------------------
    def make_move(self, move: Move) -> "GameState":
        """Return a NEW GameState with the given move applied.

        This function does *not* check whether the move is legal.
        Use get_legal_moves(...) first if you need legality.
        """

        new_state = self.clone()

        piece = new_state.get_piece(move.from_row, move.from_col)
        if piece is None:
            raise ValueError("No piece on from-square")

        # Remove from the source square
        new_state.set_piece(move.from_row, move.from_col, None)

        # Handle promotion if a pawn reaches the last rank
        moved_piece = piece
        if piece.kind == "P" and (move.to_row == 7 or move.to_row == 0) and move.promotion:
            moved_piece = Piece(piece.color, move.promotion)

        # Place on the target square
        new_state.set_piece(move.to_row, move.to_col, moved_piece)

        # Use the mover's color instead of self.turn 
        mover_color = piece.color
        new_state.turn = opponent(mover_color)

        # Full-move number increases after each Black move
        if mover_color == BLACK:
            new_state.move_number = self.move_number + 1
        else:
            new_state.move_number = self.move_number

        return new_state


# Helper to build the initial board
def _make_starting_board() -> List[List[Optional[Piece]]]:
    board: List[List[Optional[Piece]]] = [[None for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]

    # White pieces (bottom, rows 0 and 1)
    board[0][0] = Piece(WHITE, "R")
    board[0][1] = Piece(WHITE, "N")
    board[0][2] = Piece(WHITE, "B")
    board[0][3] = Piece(WHITE, "Q")
    board[0][4] = Piece(WHITE, "K")
    board[0][5] = Piece(WHITE, "B")
    board[0][6] = Piece(WHITE, "N")
    board[0][7] = Piece(WHITE, "R")
    for c in range(BOARD_SIZE):
        board[1][c] = Piece(WHITE, "P")

    # Black pieces (top, rows 7 and 6)
    board[7][0] = Piece(BLACK, "R")
    board[7][1] = Piece(BLACK, "N")
    board[7][2] = Piece(BLACK, "B")
    board[7][3] = Piece(BLACK, "Q")
    board[7][4] = Piece(BLACK, "K")
    board[7][5] = Piece(BLACK, "B")
    board[7][6] = Piece(BLACK, "N")
    board[7][7] = Piece(BLACK, "R")
    for c in range(BOARD_SIZE):
        board[6][c] = Piece(BLACK, "P")

    return board


# =============================================================================
# 2) Minimax + Alpha-Beta search with evaluation function
# =============================================================================

PIECE_VALUES = {
    "K": 0,      # King is special; checkmate is handled in search.
    "Q": 900,
    "R": 500,
    "B": 330,
    "N": 320,
    "P": 100,
}

CENTER_SQUARES = {(3, 3), (3, 4), (4, 3), (4, 4)}

MATE_SCORE = 10_000
INFINITY = 10_000_000


def evaluate(state: GameState, perspective: Color) -> int:
    """Heuristic evaluation of a position from 'perspective' point of view.

    Returns a score in centipawns:
    - Positive: good for 'perspective'
    - Negative: bad for 'perspective'
    """

    material_score = 0
    center_score = 0
    pawn_advance_score = 0

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            piece = state.get_piece(r, c)
            if piece is None:
                continue
            base_value = PIECE_VALUES.get(piece.kind, 0)
            value = base_value if piece.color == perspective else -base_value
            material_score += value

            # Center control bonus
            if (r, c) in CENTER_SQUARES:
                center_bonus = 10
                center_score += center_bonus if piece.color == perspective else -center_bonus

            # Pawn advancement bonus
            if piece.kind == "P":
                if piece.color == perspective:
                    pawn_advance_score += (r if perspective == WHITE else (7 - r)) * 2
                else:
                    pawn_advance_score -= (r if piece.color == WHITE else (7 - r)) * 2

    return material_score + center_score + pawn_advance_score


@dataclass
class SearchResult:
    score: int
    best_move: Optional[Move]


def _alphabeta(
    state: GameState,
    depth: int,
    alpha: int,
    beta: int,
    root_color: Color,
) -> SearchResult:
    """Minimax search with alpha-beta pruning.

    root_color: the color whose perspective we are evaluating from
                (the "AI color").
    """

    # Terminal or depth limit
    if depth == 0:
        return SearchResult(score=evaluate(state, root_color), best_move=None)

    legal_moves = state.get_legal_moves()

    # No legal moves => game over (checkmate or stalemate)
    if not legal_moves:
        if state.is_in_check(state.turn):
            # Side to move is checkmated
            if state.turn == root_color:
                # Root side is mated -> very bad
                return SearchResult(score=-MATE_SCORE - depth, best_move=None)
            else:
                # Opponent is mated -> very good
                return SearchResult(score=MATE_SCORE + depth, best_move=None)
        else:
            # Stalemate = draw
            return SearchResult(score=0, best_move=None)

    maximizing = (state.turn == root_color)

    # Move ordering (captures of high-value pieces first)
    ordered_moves = _order_moves(state, legal_moves)

    best_move: Optional[Move] = None
    if maximizing:
        value = -INFINITY
        for move in ordered_moves:
            child_state = state.make_move(move)
            result = _alphabeta(child_state, depth - 1, alpha, beta, root_color)
            if result.score > value:
                value = result.score
                best_move = move
            alpha = max(alpha, value)
            if alpha >= beta:
                break  # beta cut-off
    else:
        value = INFINITY
        for move in ordered_moves:
            child_state = state.make_move(move)
            result = _alphabeta(child_state, depth - 1, alpha, beta, root_color)
            if result.score < value:
                value = result.score
                best_move = move
            beta = min(beta, value)
            if alpha >= beta:
                break  # alpha cut-off

    return SearchResult(score=value, best_move=best_move)


def _order_moves(state: GameState, moves: List[Move]) -> List[Move]:
    """Heuristic ordering: prefer captures of high-value pieces first."""

    def capture_value(move: Move) -> int:
        target = state.get_piece(move.to_row, move.to_col)
        if target is None:
            return 0
        return PIECE_VALUES.get(target.kind, 0)

    # Sort descending by capture value
    return sorted(moves, key=capture_value, reverse=True)


def choose_ai_move(state: GameState, ai_color: Color, depth: int = 3) -> Move:
    """Public helper: choose a move for 'ai_color' using Minimax + Alpha-Beta.

    depth: search depth (in plies). 3 or 4 is reasonable for a project.
    """

    if state.turn != ai_color:
        raise ValueError(f"It's {state.turn}'s turn, not {ai_color}'s turn")

    result = _alphabeta(state, depth, -INFINITY, INFINITY, root_color=ai_color)
    if result.best_move is None:
        raise RuntimeError("No legal moves available (checkmate or stalemate)")
    return result.best_move


# =============================================================================
# 3) CSP layer: constraints + Minimax integration
# =============================================================================

class Constraint(Protocol):
    """Protocol for CSP-style constraints on moves."""

    def is_satisfied(
        self,
        state: GameState,
        move: Move,
        resulting_state: GameState,
    ) -> bool:
        ...


class KingSafetyConstraint:
    """Constraint: after the move, my king must not be in check."""

    def __init__(self, color: Color):
        self.color = color

    def is_satisfied(
        self,
        state: GameState,
        move: Move,
        resulting_state: GameState,
    ) -> bool:
        return not resulting_state.is_in_check(self.color)


class MaterialSafetyConstraint:
    """Constraint: do not lose more than 'max_loss' centipawns at once."""

    def __init__(self, color: Color, max_loss: int = 200):
        self.color = color
        self.max_loss = max_loss

    def is_satisfied(
        self,
        state: GameState,
        move: Move,
        resulting_state: GameState,
    ) -> bool:
        before = evaluate(state, perspective=self.color)
        after = evaluate(resulting_state, perspective=self.color)
        delta = after - before
        # If delta < -max_loss, we reject the move
        return delta >= -self.max_loss


def filter_moves_by_constraints(
    state: GameState,
    moves: List[Move],
    constraints: List[Constraint],
) -> List[Move]:
    """Return only moves that satisfy *all* given constraints."""

    filtered: List[Move] = []
    for move in moves:
        resulting_state = state.make_move(move)
        ok = True
        for constraint in constraints:
            if not constraint.is_satisfied(state, move, resulting_state):
                ok = False
                break
        if ok:
            filtered.append(move)
    return filtered


def choose_move_with_csp_and_minimax(
    state: GameState,
    ai_color: Color,
    depth: int = 3,
    max_material_loss: int = 200,
) -> Move:
    """Choose a move using CSP (constraints) + Minimax.

    Steps:
    1) Generate all legal moves (GameState.get_legal_moves())
    2) Define constraints (king safety + max material loss)
    3) Filter moves by constraints (CSP)
    4) Run Minimax + Alpha-Beta for each candidate move and pick the best
    """

    if state.turn != ai_color:
        raise ValueError(f"It's {state.turn}'s turn, not {ai_color}'s turn")

    legal_moves = state.get_legal_moves(ai_color)
    if not legal_moves:
        raise RuntimeError("No legal moves available (checkmate or stalemate)")

    constraints: List[Constraint] = [
        KingSafetyConstraint(ai_color),
        MaterialSafetyConstraint(ai_color, max_loss=max_material_loss),
    ]

    candidate_moves = filter_moves_by_constraints(state, legal_moves, constraints)
    # If CSP removed everything, fall back to all legal moves
    if not candidate_moves:
        candidate_moves = legal_moves

    best_move: Optional[Move] = None
    best_score = -INFINITY

    for move in candidate_moves:
        child_state = state.make_move(move)
        # We already spent 1 ply, so search depth-1 from here
        result = _alphabeta(child_state, depth - 1, -INFINITY, INFINITY, root_color=ai_color)
        if result.score > best_score:
            best_score = result.score
            best_move = move

    if best_move is None:
        # Should not happen, but just in case
        best_move = candidate_moves[0]

    return best_move


# =============================================================================
# Self-tests (for your own debugging / demonstration)
# =============================================================================

def _self_test_game_state() -> None:
    print("Running quick self-test for GameState ...")
    state = GameState.initial()
    state.pretty_print()

    white_moves = state.get_legal_moves(WHITE)
    black_moves = state.get_legal_moves(BLACK)
    print(f"Initial legal moves: white={len(white_moves)}, black={len(black_moves)}")

    # Simple test move: e2e4 then e7e5
    move_e2e4 = None
    move_e7e5 = None
    for m in white_moves:
        if str(m) == "e2e4":
            move_e2e4 = m
            break
    if move_e2e4 is None:
        print("Did not find e2e4 in white's moves (unexpected)")
        return

    state = state.make_move(move_e2e4)
    black_moves2 = state.get_legal_moves(BLACK)
    for m in black_moves2:
        if str(m) == "e7e5":
            move_e7e5 = m
            break
    if move_e7e5 is None:
        print("Did not find e7e5 in black's moves (unexpected)")
        return

    state = state.make_move(move_e7e5)
    state.pretty_print()
    print("Self-test finished.")
    print()


def _self_test_ai_minimax() -> None:
    print("Running quick self-test for Minimax + Alpha-Beta ...")
    state = GameState.initial()
    state.pretty_print()
    print()

    # White to move
    best_move_white = choose_ai_move(state, ai_color=WHITE, depth=2)
    print(f"Best move for White at depth 2: {best_move_white}")

    state = state.make_move(best_move_white)
    state.pretty_print()
    print()

    # Black to move
    best_move_black = choose_ai_move(state, ai_color=BLACK, depth=2)
    print(f"Best reply for Black at depth 2: {best_move_black}")

    print("Minimax + Alpha-Beta self-test finished.")
    print()


def _self_test_csp() -> None:
    print("Running quick self-test for CSP + Minimax ...")
    state = GameState.initial()
    state.pretty_print()
    print()

    legal_moves = state.get_legal_moves()
    print(f"Total legal moves for {state.turn}: {len(legal_moves)}")

    best_move = choose_move_with_csp_and_minimax(state, ai_color=WHITE, depth=2)
    print(f"CSP+Minimax best move for White at depth 2: {best_move}")

    print("CSP self-test finished.")
    print()


if __name__ == "__main__":
    # You can comment/uncomment these for local testing or demonstration.
    _self_test_game_state()
    _self_test_ai_minimax()
    _self_test_csp()
