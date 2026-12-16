# AI Chess Engine

Artificial Intelligence course project (CIT 401), Fall 2025.

A chess game where you play against an AI that searches ahead with **Minimax** and **Alpha-Beta pruning**.

- Legal move generation with check, checkmate, stalemate and promotion
- Evaluation of material, piece position, king safety and pawn structure
- A constraint layer that filters moves before the search
- Pygame interface with difficulty (search depth) selection
- A separate visualiser that animates how Minimax explores and prunes the tree

## Run
```powershell
pip install pygame
python chess_ui.py
```
Visualiser: `python minimax_visualizer.py`

Castling and en passant are not implemented.

[Report.pdf](Report.pdf)
