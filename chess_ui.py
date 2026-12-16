"""
Chess game interface in Pygame.

Features:
- Responsive window sizing (resizable)
- Pink and white theme with gradient background
- Image-based chess pieces (PNG icons, with text fallback)
- Smooth animations and visual feedback
- AI depth/mode selection
- Game status notifications
- Check/checkmate/stalemate detection
"""

import pygame
import sys
import os
import subprocess
from enum import Enum
from typing import Optional, Tuple, List, Dict
from chess_engine_full import (
    GameState, Move, Piece, WHITE, BLACK,
    choose_ai_move, choose_move_with_csp_and_minimax,
)

# ============================================================================
# Constants & Configuration
# ============================================================================

WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
MIN_WINDOW_WIDTH = 800
MIN_WINDOW_HEIGHT = 600

BOARD_SIZE = 8
SQUARE_SIZE_BASE = 70
SIDE_PANEL_WIDTH = 300

# Colors - Pink & White Theme with gradient
COLOR_BACKGROUND = (255, 240, 245)  # Light pink
COLOR_PRIMARY_PINK = (255, 192, 203)  # Pink
COLOR_DARK_PINK = (230, 160, 175)  # Nude rose
COLOR_ACCENT_PURPLE = (255, 228, 240)  # Light purple
COLOR_LIGHT_SQUARE = (255, 250, 250)  # Almost white
COLOR_DARK_SQUARE = (255, 200, 220)  # Light pink
COLOR_HIGHLIGHT = (255, 255, 150, 100)  # Yellow highlight
COLOR_LEGAL = (100, 200, 100, 80)  # Green for legal moves
COLOR_LAST_MOVE = (200, 200, 50, 80)  # Gold for last move
COLOR_CHECK = (255, 0, 0, 100)  # Red for check
COLOR_WHITE_PIECE = (250, 250, 250)  # Almost white
COLOR_BLACK_PIECE = (40, 40, 40)  # Dark gray

COLORS = {
    "white": COLOR_WHITE_PIECE,
    "black": COLOR_BLACK_PIECE,
}

# Piece image configuration
PIECE_IMAGE_BASES: Dict[Tuple[str, str], "pygame.Surface"] = {}

PIECE_IMAGE_FILENAMES: dict[tuple[str, str], str] = {
    ("white", "K"): "wK.png",
    ("white", "Q"): "wQ.png",
    ("white", "R"): "wR.png",
    ("white", "B"): "wB.png",
    ("white", "N"): "wN.png",
    ("white", "P"): "wP.png",
    ("black", "K"): "bK.png",
    ("black", "Q"): "bQ.png",
    ("black", "R"): "bR.png",
    ("black", "B"): "bB.png",
    ("black", "N"): "bN.png",
    ("black", "P"): "bP.png",
}

# UI Positioning
BOARD_PADDING = 15
BUTTON_PADDING = 8
BUTTON_HEIGHT = 36
TEXT_MARGIN = 12


def load_piece_images() -> None:
    """Load piece PNG images from the assets folder (optional)."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.join(base_dir, "assets")

    for (color, kind), filename in PIECE_IMAGE_FILENAMES.items():
        path = os.path.join(assets_dir, filename)
        try:
            image = pygame.image.load(path).convert_alpha()
            PIECE_IMAGE_BASES[(color, kind)] = image
        except Exception:
            # Silent fallback to vector shapes
            pass


class GameMode(Enum):
    """AI game modes."""
    MINIMAX = "Minimax"
    CSP_MINIMAX = "CSP+Min"


class GameStatus(Enum):
    """Current game status."""
    NORMAL = "Normal"
    CHECK = "Check!"
    CHECKMATE = "Checkmate!"
    STALEMATE = "Stalemate"


# ============================================================================
# Drawing Functions - Pieces
# ============================================================================

def draw_pawn(surface, x, y, size, color):
    """Draw a pawn shape."""
    points = [
        (x, y - size // 2),
        (x - size // 3, y - size // 4),
        (x - size // 2, y + size // 4),
        (x + size // 2, y + size // 4),
        (x + size // 3, y - size // 4),
    ]
    pygame.draw.polygon(surface, color, points)
    pygame.draw.circle(surface, color, (x, y - size // 2), size // 6)


def draw_knight(surface, x, y, size, color):
    """Draw a knight shape."""
    points = [
        (x - size // 4, y + size // 2),
        (x + size // 4, y + size // 2),
        (x + size // 3, y - size // 4),
        (x + size // 2, y - size // 3),
        (x + size // 3, y - size // 2),
        (x - size // 3, y - size // 2),
        (x - size // 3, y - size // 4),
    ]
    pygame.draw.polygon(surface, color, points)


def draw_bishop(surface, x, y, size, color):
    """Draw a bishop shape."""
    points = [
        (x, y - size // 2),
        (x - size // 3, y - size // 4),
        (x - size // 2, y),
        (x - size // 2, y + size // 4),
        (x + size // 2, y + size // 4),
        (x + size // 2, y),
        (x + size // 3, y - size // 4),
    ]
    pygame.draw.polygon(surface, color, points)
    pygame.draw.circle(surface, color, (x, y - size // 2 + size // 6), size // 8)


def draw_rook(surface, x, y, size, color):
    """Draw a rook shape."""
    points = [
        (x - size // 2, y + size // 2),
        (x - size // 2, y - size // 4),
        (x - size // 3, y - size // 4),
        (x - size // 3, y - size // 2),
        (x + size // 3, y - size // 2),
        (x + size // 3, y - size // 4),
        (x + size // 2, y - size // 4),
        (x + size // 2, y + size // 2),
    ]
    pygame.draw.polygon(surface, color, points)


def draw_queen(surface, x, y, size, color):
    """Draw a queen shape."""
    points = [
        (x - size // 2, y + size // 2),
        (x - size // 3, y - size // 4),
        (x - size // 2, y - size // 2),
        (x - size // 6, y - size // 4),
        (x, y - size // 2),
        (x + size // 6, y - size // 4),
        (x + size // 2, y - size // 2),
        (x + size // 3, y - size // 4),
        (x + size // 2, y + size // 2),
    ]
    pygame.draw.polygon(surface, color, points)


def draw_king(surface, x, y, size, color):
    """Draw a king shape."""
    pygame.draw.rect(surface, color, (x - size // 3, y - size // 4, size // 1.5, size // 2))
    pygame.draw.polygon(surface, color, [(x - size // 2, y + size // 2),
                                         (x + size // 2, y + size // 2),
                                         (x + size // 3, y + size // 4),
                                         (x - size // 3, y + size // 4)])
    pygame.draw.line(surface, color, (x - size // 6, y - size // 2), (x - size // 6, y - size // 1.3), 2)
    pygame.draw.line(surface, color, (x + size // 6, y - size // 2), (x + size // 6, y - size // 1.3), 2)
    pygame.draw.line(surface, color, (x - size // 3, y - size // 1.5), (x + size // 3, y - size // 1.5), 2)


def draw_piece(surface, piece: Piece, x, y, size):
    """Draw a piece at the given position."""
    if piece is None:
        return

    piece_size = int(size * 0.75)

    # Try PNG image first
    base_image = PIECE_IMAGE_BASES.get((piece.color, piece.kind))
    if base_image is not None:
        scaled = pygame.transform.smoothscale(base_image, (piece_size, piece_size))
        rect = scaled.get_rect(center=(x, y))
        surface.blit(scaled, rect)
        return

    # Fallback: draw a big letter instead of vector shapes
    # Example: 'K', 'Q', 'R', 'B', 'N', 'P'
    font_size = int(piece_size * 0.8)
    if font_size <= 0:
        font_size = 16
    font = pygame.font.SysFont("arial", font_size, bold=True)

    text = piece.kind  # single letter

    if piece.color == "white":
        text_color = (255, 255, 255)
        outline_color = (0, 0, 0)
    else:
        text_color = (0, 0, 0)
        outline_color = (255, 255, 255)

    pygame.draw.circle(surface, outline_color, (x, y), piece_size // 2)

    text_surf = font.render(text, True, text_color)
    rect = text_surf.get_rect(center=(x, y))
    surface.blit(text_surf, rect)



def draw_board(surface, state: GameState, selected_square: Optional[Tuple[int, int]],
               legal_dest_squares: List[Tuple[int, int]], last_move: Optional[Move],
               square_size: int, board_x: int, board_y: int):
    """Draw the chessboard."""

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            screen_row = 7 - row
            x = board_x + col * square_size
            y = board_y + screen_row * square_size

            is_light = (row + col) % 2 == 0
            square_color = COLOR_LIGHT_SQUARE if is_light else COLOR_DARK_SQUARE

            if last_move and ((last_move.from_row, last_move.from_col) == (row, col) or
                              (last_move.to_row, last_move.to_col) == (row, col)):
                surface.fill(COLOR_LAST_MOVE, (x, y, square_size, square_size))
            else:
                surface.fill(square_color, (x, y, square_size, square_size))

            if selected_square == (row, col):
                pygame.draw.rect(surface, (255, 255, 0), (x, y, square_size, square_size), 4)

            if (row, col) in legal_dest_squares:
                pygame.draw.circle(surface, (100, 200, 100),
                                   (x + square_size // 2, y + square_size // 2),
                                   square_size // 6)

            piece = state.get_piece(row, col)
            if piece:
                if piece.kind == "K" and state.is_in_check(piece.color):
                    pygame.draw.rect(surface, COLOR_CHECK, (x, y, square_size, square_size))
                draw_piece(surface, piece, x + square_size // 2, y + square_size // 2, square_size)

    pygame.draw.rect(surface, (0, 0, 0), (board_x, board_y, square_size * 8, square_size * 8), 3)

    font = pygame.font.Font(None, 22)
    for i in range(BOARD_SIZE):
        file_text = chr(ord("a") + i)
        text_surf = font.render(file_text, True, (0, 0, 0))
        x = board_x + i * square_size + square_size // 2
        y = board_y + 8 * square_size + 3
        surface.blit(text_surf, (x - text_surf.get_width() // 2, y))

        rank_text = str(i + 1)
        text_surf = font.render(rank_text, True, (0, 0, 0))
        x = board_x - 22
        y = board_y + (7 - i) * square_size + square_size // 2
        surface.blit(text_surf, (x, y - text_surf.get_height() // 2))


def draw_button(surface, x, y, width, height, text, font, is_hovered=False, is_active=False):
    """Draw a button."""
    if is_active:
        color = COLOR_DARK_PINK
        outline = (100, 50, 100)
    elif is_hovered:
        color = COLOR_PRIMARY_PINK
        outline = (0, 0, 0)
    else:
        color = (255, 210, 230)
        outline = (180, 100, 140)

    pygame.draw.rect(surface, color, (x, y, width, height), border_radius=6)
    pygame.draw.rect(surface, outline, (x, y, width, height), 2, border_radius=6)

    text_surf = font.render(text, True, (0, 0, 0))
    text_x = x + (width - text_surf.get_width()) // 2
    text_y = y + (height - text_surf.get_height()) // 2
    surface.blit(text_surf, (text_x, text_y))

    return pygame.Rect(x, y, width, height)


def draw_side_panel(surface, state: GameState, ai_depth: int, ai_mode: GameMode,
                    status: GameStatus, font, small_font, panel_x: int, panel_y: int,
                    panel_width: int, panel_height: int, game_over: bool, winner: Optional[str],
                    message: str, ai_thinking: bool,
                    total_games: int, ai_wins: int, human_wins: int,
                    draws: int, avg_game_length: float):
    """Draw the right-side control panel. Returns button rects."""

    pygame.draw.rect(surface, COLOR_ACCENT_PURPLE, (panel_x, panel_y, panel_width, panel_height))
    pygame.draw.rect(surface, (0, 0, 0), (panel_x, panel_y, panel_width, panel_height), 2)

    y = panel_y + TEXT_MARGIN

    # Title
    title_surf = font.render("CHESS", True, COLOR_DARK_PINK)
    surface.blit(title_surf, (panel_x + TEXT_MARGIN, y))
    y += 35

    # Turn & Status
    turn_text = f"Turn: {state.turn.upper()}"
    turn_surf = small_font.render(turn_text, True, (0, 0, 0))
    surface.blit(turn_surf, (panel_x + TEXT_MARGIN, y))
    y += 22

    if game_over and winner:
        status_text = f" {winner} wins!"
        status_color = (200, 0, 0)
    elif game_over:
        status_text = "Draw!"
        status_color = (0, 0, 150)
    elif ai_thinking:
        status_text = "AI thinking..."
        status_color = (200, 100, 0)
    else:
        status_color = (200, 0, 0) if status == GameStatus.CHECK else (0, 120, 0)
        status_text = status.value

    status_surf = small_font.render(status_text, True, status_color)
    surface.blit(status_surf, (panel_x + TEXT_MARGIN, y))
    y += 24

    # Message
    if message:
        msg_lines = [message[i:i + 28] for i in range(0, len(message), 28)]
        for line in msg_lines[:2]:
            msg_surf = pygame.font.Font(None, 16).render(line, True, (30, 30, 30))
            surface.blit(msg_surf, (panel_x + TEXT_MARGIN, y))
            y += 18

    y += 8

    # AI Settings
    ai_label = small_font.render("AI Settings", True, (0, 0, 0))
    surface.blit(ai_label, (panel_x + TEXT_MARGIN, y))
    y += 24

    # Depth buttons
    depth_label = small_font.render("Depth:", True, (50, 50, 50))
    surface.blit(depth_label, (panel_x + TEXT_MARGIN, y))

    depth_button_rects = []
    btn_x = panel_x + TEXT_MARGIN + 87
    for d in [2, 3, 4]:
        rect = draw_button(surface, btn_x, y - 2, 45, 24, f"D{d}",
                           pygame.font.Font(None, 16), is_active=(d == ai_depth))
        depth_button_rects.append(rect)
        btn_x += 50

    y += 32

    # Mode buttons
    mode_label = small_font.render("Mode:", True, (50, 50, 50))
    surface.blit(mode_label, (panel_x + TEXT_MARGIN, y))

    mode_button_rects = []
    btn_x = panel_x + TEXT_MARGIN + 60
    btn_w = 100

    for mode in [GameMode.MINIMAX, GameMode.CSP_MINIMAX]:
        rect = draw_button(surface, btn_x, y - 2, btn_w, 24, mode.value,
                           pygame.font.Font(None, 14), is_active=(mode == ai_mode))
        mode_button_rects.append(rect)
        btn_x += btn_w + 6

    y += 32

    # AI Explanation
    expl_label = small_font.render("AI Info:", True, (50, 50, 50))
    surface.blit(expl_label, (panel_x + TEXT_MARGIN, y))
    y += 22

    info_text = f"Depth: {ai_depth} \nMode: {ai_mode.value}"
    for line in info_text.split('\n'):
        line_surf = pygame.font.Font(None, 20).render(line, True, (40, 40, 40))
        surface.blit(line_surf, (panel_x + TEXT_MARGIN, y))
        y += 18

    # Stats section
    y += 10
    stats_label = small_font.render("Stats:", True, (50, 50, 50))
    surface.blit(stats_label, (panel_x + TEXT_MARGIN, y))
    y += 20

    if total_games > 0:
        win_rate = round((ai_wins / total_games) * 100)
        stats_lines = [
            f"Games: {total_games}",
            f"AI Wins: {ai_wins}",
            f"Human Wins: {human_wins}",
            f"Draws: {draws}",
            f"AI Win Rate: {win_rate}%",
        ]
        if avg_game_length > 0:
            stats_lines.append(f"Avg moves: {avg_game_length:.1f}")
    else:
        stats_lines = ["No completed games yet."]

    # Leave room for bottom buttons
    max_y = panel_y + panel_height - 2 * BUTTON_HEIGHT - 3 * TEXT_MARGIN
    for line in stats_lines:
        if y > max_y:
            break
        line_surf = pygame.font.Font(None, 18).render(line, True, (40, 40, 40))
        surface.blit(line_surf, (panel_x + TEXT_MARGIN, y))
        y += 18

    # Bottom buttons
    button_y = panel_y + panel_height - BUTTON_HEIGHT - TEXT_MARGIN - BUTTON_HEIGHT - 8
    visualizer_rect = draw_button(surface, panel_x + TEXT_MARGIN, button_y,
                                  panel_width - 2 * TEXT_MARGIN, BUTTON_HEIGHT,
                                  "Minimax Visualizer", small_font)

    new_game_rect = draw_button(surface, panel_x + TEXT_MARGIN,
                                panel_y + panel_height - BUTTON_HEIGHT - TEXT_MARGIN,
                                panel_width - 2 * TEXT_MARGIN, BUTTON_HEIGHT,
                                "New Game", small_font)

    return new_game_rect, depth_button_rects, mode_button_rects, visualizer_rect


# ============================================================================
# Game Logic Helpers
# ============================================================================

def screen_to_engine_coords(screen_row: int, screen_col: int) -> Tuple[int, int]:
    """Convert screen coordinates to engine coordinates."""
    return 7 - screen_row, screen_col


def pixel_to_board_coords(x: int, y: int, board_x: int, board_y: int, square_size: int) -> Optional[Tuple[int, int]]:
    """Convert pixel coordinates to board coordinates."""
    if x < board_x or x >= board_x + square_size * 8:
        return None
    if y < board_y or y >= board_y + square_size * 8:
        return None

    col = (x - board_x) // square_size
    screen_row = (y - board_y) // square_size

    engine_row, engine_col = screen_to_engine_coords(screen_row, col)
    return engine_row, engine_col


def get_game_status(state: GameState) -> Tuple[GameStatus, Optional[str]]:
    """Determine current game status."""
    for color in [WHITE, BLACK]:
        if state.is_checkmate(color):
            winner = "White" if color == BLACK else "Black"
            return GameStatus.CHECKMATE, winner
        if state.is_stalemate(color):
            return GameStatus.STALEMATE, None

    if state.is_in_check(state.turn):
        return GameStatus.CHECK, None

    return GameStatus.NORMAL, None


# ============================================================================
# Main Game Class
# ============================================================================

class ChessGame:
    """Main game controller."""

    def __init__(self):
        # Global statistics (persist across games)
        self.total_games = 0
        self.ai_wins = 0
        self.human_wins = 0
        self.draws = 0
        self.moves_per_game: List[int] = []
        self.avg_game_length: float = 0.0

        self.reset_game()
        self.ai_depth = 3
        self.ai_mode = GameMode.CSP_MINIMAX
        self.human_color = WHITE
        self.ai_color = BLACK
        self.ai_thinking = False

    def reset_game(self):
        """Reset to initial game state (per-game)."""
        self.state = GameState.initial()
        self.selected_square: Optional[Tuple[int, int]] = None
        self.legal_moves: List[Move] = []
        self.last_move: Optional[Move] = None
        self.game_over = False
        self.winner: Optional[str] = None
        self.message: str = "New game! You are White."
        self.moves_this_game: int = 0

    def _finish_game(self, status: GameStatus, winner: Optional[str]) -> None:
        """Finalize game stats when game ends."""
        if self.game_over:
            return

        self.game_over = True
        self.winner = winner
        self.total_games += 1

        if status == GameStatus.STALEMATE or winner is None:
            self.draws += 1
            self.message = "Draw by stalemate."
        elif winner == "White":
            self.human_wins += 1
            self.message = "You win! (White)"
        elif winner == "Black":
            self.ai_wins += 1
            self.message = "AI wins as Black."

        self.moves_per_game.append(self.moves_this_game)
        if self.moves_per_game:
            self.avg_game_length = sum(self.moves_per_game) / len(self.moves_per_game)

    def handle_click(self, pos: Tuple[int, int], new_game_rect: pygame.Rect,
                     visualizer_rect: pygame.Rect, board_x: int, board_y: int,
                     square_size: int, depth_button_rects: List[pygame.Rect],
                     mode_button_rects: List[pygame.Rect]) -> None:
        """Handle mouse click."""
        x, y = pos

        # Buttons
        if new_game_rect.collidepoint(x, y):
            self.reset_game()
            return

        if visualizer_rect.collidepoint(x, y):
            try:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                script_path = os.path.join(base_dir, "minimax_visualizer.py")
                if os.path.exists(script_path):
                    subprocess.Popen([sys.executable, script_path])
                    self.message = "Visualizer opened."
            except Exception:
                pass
            return

        # Depth buttons
        for i, rect in enumerate(depth_button_rects):
            if rect.collidepoint(x, y):
                self.ai_depth = [2, 3, 4][i]
                return

        # Mode buttons
        for i, rect in enumerate(mode_button_rects):
            if rect.collidepoint(x, y):
                self.ai_mode = [GameMode.MINIMAX, GameMode.CSP_MINIMAX][i]
                return

        # Board clicks
        coords = pixel_to_board_coords(x, y, board_x, board_y, square_size)
        if coords is None:
            return

        if self.game_over or self.state.turn != self.human_color:
            if self.game_over:
                self.message = "Game over! Click New Game."
            return

        engine_row, engine_col = coords

        # Select piece
        if self.selected_square is None:
            piece = self.state.get_piece(engine_row, engine_col)
            if piece and piece.color == self.human_color:
                self.selected_square = (engine_row, engine_col)
                legal_moves = self.state.get_legal_moves()
                self.legal_moves = [m for m in legal_moves
                                    if m.from_row == engine_row and m.from_col == engine_col]
                self.message = "Choose destination."
            else:
                self.message = "Select your piece."
            return

        # Move piece
        from_row, from_col = self.selected_square
        to_row, to_col = engine_row, engine_col

        if (from_row, from_col) == (engine_row, engine_col):
            self.selected_square = None
            self.legal_moves = []
            self.message = "Selection cancelled."
            return

        move = None
        for m in self.legal_moves:
            if m.to_row == to_row and m.to_col == to_col:
                move = m
                break

        if not move:
            self.message = "Illegal move."
            return

        # Handle promotion
        origin_piece = self.state.get_piece(from_row, from_col)
        if origin_piece and origin_piece.kind == "P" and move.promotion is None:
            if (move.to_row == 7 and self.human_color == WHITE) or \
                    (move.to_row == 0 and self.human_color == BLACK):
                move = Move(move.from_row, move.from_col, move.to_row, move.to_col, "Q")

        # Make move
        self.state = self.state.make_move(move)
        self.last_move = move
        self.moves_this_game += 1

        status, winner = get_game_status(self.state)
        if status in (GameStatus.CHECKMATE, GameStatus.STALEMATE):
            self._finish_game(status, winner)

        self.selected_square = None
        self.legal_moves = []

    def update_ai(self) -> None:
        """Make AI move."""
        if self.game_over or self.state.turn != self.ai_color or self.ai_thinking:
            return

        self.ai_thinking = True

        try:
            if self.ai_mode == GameMode.MINIMAX:
                best_move = choose_ai_move(self.state, ai_color=self.ai_color, depth=self.ai_depth)
            else:
                best_move = choose_move_with_csp_and_minimax(self.state, ai_color=self.ai_color,
                                                             depth=self.ai_depth)

            self.state = self.state.make_move(best_move)
            self.last_move = best_move
            self.moves_this_game += 1

            status, winner = get_game_status(self.state)
            if status in (GameStatus.CHECKMATE, GameStatus.STALEMATE):
                self._finish_game(status, winner)

        finally:
            self.ai_thinking = False


# ============================================================================
# Main
# ============================================================================

def main():
    """Main game loop."""
    pygame.init()
    pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE)
    pygame.display.set_caption("♟ Chess - Pink & White Edition ♟")

    load_piece_images()

    screen = pygame.display.get_surface()
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 35)
    small_font = pygame.font.Font(None, 24)

    game = ChessGame()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                width, height = screen.get_size()
                board_size = min((width - SIDE_PANEL_WIDTH - 3 * BOARD_PADDING) // 8,
                                 (height - 2 * BOARD_PADDING) // 8)
                board_x = BOARD_PADDING
                board_y = BOARD_PADDING

                panel_x = width - SIDE_PANEL_WIDTH - BOARD_PADDING
                panel_y = BOARD_PADDING
                panel_height = height - 2 * BOARD_PADDING

                status, winner = get_game_status(game.state)
                new_game_rect, depth_button_rects, mode_button_rects, visualizer_rect = draw_side_panel(
                    screen, game.state, game.ai_depth, game.ai_mode, status, font, small_font,
                    panel_x, panel_y, SIDE_PANEL_WIDTH, panel_height, game.game_over, game.winner,
                    game.message, game.ai_thinking,
                    game.total_games, game.ai_wins, game.human_wins,
                    game.draws, game.avg_game_length)

                game.handle_click(event.pos, new_game_rect, visualizer_rect, board_x, board_y,
                                  board_size, depth_button_rects, mode_button_rects)

        game.update_ai()

        # Draw
        width, height = screen.get_size()
        screen.fill(COLOR_BACKGROUND)

        board_size = min((width - SIDE_PANEL_WIDTH - 3 * BOARD_PADDING) // 8,
                         (height - 2 * BOARD_PADDING) // 8)
        board_x = BOARD_PADDING
        board_y = BOARD_PADDING

        draw_board(screen, game.state, game.selected_square,
                   [(m.to_row, m.to_col) for m in game.legal_moves],
                   game.last_move, board_size, board_x, board_y)

        panel_x = width - SIDE_PANEL_WIDTH - BOARD_PADDING
        panel_y = BOARD_PADDING
        panel_height = height - 2 * BOARD_PADDING

        status, winner = get_game_status(game.state)
        new_game_rect, depth_button_rects, mode_button_rects, visualizer_rect = draw_side_panel(
            screen, game.state, game.ai_depth, game.ai_mode, status, font, small_font,
            panel_x, panel_y, SIDE_PANEL_WIDTH, panel_height, game.game_over, game.winner,
            game.message, game.ai_thinking,
            game.total_games, game.ai_wins, game.human_wins,
            game.draws, game.avg_game_length)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
