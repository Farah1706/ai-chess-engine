import pygame
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# ============== CONFIG ==============

WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 700
FPS = 60

# Playback / animation tuning
BASE_STEP_INTERVAL = 0.7   # seconds per event at speed 1.0
MIN_SPEED = 0.25
MAX_SPEED = 4.0

# Tree shape: depth 2, branching factor 4
MAX_DEPTH = 2          # 0 (root), 1, 2 (leaves)
BRANCHING_FACTOR = 4   # 4 children per internal node

# Colors
BG_COLOR = (245, 245, 255)
NODE_OUTLINE = (0, 0, 0)
NODE_UNVISITED = (200, 200, 200)
NODE_CURRENT = (255, 220, 150)
NODE_VISITED = (150, 200, 255)
NODE_PRUNED = (180, 180, 180)
NODE_BEST_PATH = (150, 255, 150)

EDGE_COLOR = (80, 80, 80)
PRUNED_EDGE_COLOR = (150, 150, 150)

TEXT_COLOR = (0, 0, 0)
PANEL_BG = (230, 230, 255)
PANEL_BORDER = (40, 40, 80)

NODE_RADIUS = 20

# Fixed leaf values so the example is deterministic (16 values = 4^2)
LEAF_VALUES = [
    3, 5, 6, 9,
    1, 2, 0, -1,
    4, 3, 7, 2,
    5, 1, -2, 0
]


# ============== DATA STRUCTURES ==============

@dataclass
class Node:
    id: int
    depth: int
    is_max: bool
    children: List["Node"] = field(default_factory=list)
    value: Optional[int] = None      # final minimax evaluation (for leaves & internal)
    static_value: Optional[int] = None  # leaf's raw evaluation (only for leaves)
    x: int = 0
    y: int = 0
    state: str = "unvisited"         # unvisited / current / visited / pruned / best
    best_child: Optional["Node"] = None


# Events that describe what happens during Minimax + Alpha-Beta
# We replay these in the visualizer.
# Types:
#   ("focus", node_id, alpha, beta, is_max)
#   ("leaf", node_id, value)
#   ("update", node_id, best_value, alpha, beta)
#   ("prune", node_id, from_child_id)
#   ("backtrack", node_id, final_value, alpha, beta)
#   ("mark_best_path", node_id)  # one event per node in best path, from leaf up
Event = Tuple[str, ...]


# ============== TREE CREATION ==============

_node_id_counter = 0
_leaf_index = 0


def new_node(depth: int, is_max: bool) -> Node:
    global _node_id_counter
    n = Node(id=_node_id_counter, depth=depth, is_max=is_max)
    _node_id_counter += 1
    return n


def build_tree(depth: int, is_max: bool) -> Node:
    """
    Build a full balanced tree of depth MAX_DEPTH and branching factor BRANCHING_FACTOR.
    Leaves get fixed values from LEAF_VALUES.
    """
    global _leaf_index
    node = new_node(depth, is_max)
    if depth == MAX_DEPTH:
        # Leaf
        node.static_value = LEAF_VALUES[_leaf_index]
        _leaf_index += 1
        return node

    # Internal node
    for _ in range(BRANCHING_FACTOR):
        child = build_tree(depth + 1, not is_max)
        node.children.append(child)
    return node


def assign_positions(root: Node, width: int, height: int) -> None:
    """
    Assign (x, y) positions for each node level by level.
    """
    levels: List[List[Node]] = [[] for _ in range(MAX_DEPTH + 1)]

    def collect(n: Node):
        levels[n.depth].append(n)
        for c in n.children:
            collect(c)

    collect(root)

    # vertical spacing
    top_margin = 80
    bottom_margin = 80
    total_height = height - top_margin - bottom_margin
    if MAX_DEPTH > 0:
        level_gap = total_height // MAX_DEPTH
    else:
        level_gap = 0

    for d, nodes in enumerate(levels):
        if not nodes:
            continue
        y = top_margin + d * level_gap
        # spread nodes across width
        gap = width // (len(nodes) + 1)
        for i, n in enumerate(nodes, start=1):
            n.x = i * gap
            n.y = y


# ============== MINIMAX + ALPHA-BETA (EVENT RECORDING) ==============

def minimax_alpha_beta(root: Node) -> Tuple[int, List[Event]]:
    """
    Run alpha-beta search on the built tree and record "events"
    to replay in the animation.
    """
    events: List[Event] = []

    def alpha_beta(node: Node, depth: int, alpha: int, beta: int, maximizing: bool) -> int:
        # Focus on this node
        events.append(("focus", str(node.id), str(alpha), str(beta), "max" if maximizing else "min"))

        if depth == MAX_DEPTH:
            # Leaf: use its static value
            assert node.static_value is not None
            node.value = node.static_value
            events.append(("leaf", str(node.id), str(node.static_value)))
            return node.static_value

        if maximizing:
            value = -10**9
            best_child = None
            for child in node.children:
                child_val = alpha_beta(child, depth + 1, alpha, beta, False)
                if child_val > value:
                    value = child_val
                    best_child = child
                    # Node's current best update
                    events.append(("update", str(node.id), str(value), str(alpha), str(beta)))
                alpha = max(alpha, value)
                if beta <= alpha:
                    # prune remaining children
                    events.append(("prune", str(node.id), str(child.id)))
                    break
            node.value = value
            node.best_child = best_child
            events.append(("backtrack", str(node.id), str(value), str(alpha), str(beta)))
            return value
        else:
            value = 10**9
            best_child = None
            for child in node.children:
                child_val = alpha_beta(child, depth + 1, alpha, beta, True)
                if child_val < value:
                    value = child_val
                    best_child = child
                    events.append(("update", str(node.id), str(value), str(alpha), str(beta)))
                beta = min(beta, value)
                if beta <= alpha:
                    events.append(("prune", str(node.id), str(child.id)))
                    break
            node.value = value
            node.best_child = best_child
            events.append(("backtrack", str(node.id), str(value), str(alpha), str(beta)))
            return value

    best = alpha_beta(root, 0, -10**9, 10**9, True)

    # Now mark the best path from root following best_child links
    path_nodes: List[Node] = []
    cur = root
    while cur is not None:
        path_nodes.append(cur)
        cur = cur.best_child

    for n in path_nodes:
        events.append(("mark_best_path", str(n.id)))

    return best, events


# ============== DRAWING ==============

def draw_node(surface, node: Node, font_small):
    if node.state == "current":
        color = NODE_CURRENT
    elif node.state == "visited":
        color = NODE_VISITED
    elif node.state == "pruned":
        color = NODE_PRUNED
    elif node.state == "best":
        color = NODE_BEST_PATH
    else:
        color = NODE_UNVISITED

    pygame.draw.circle(surface, color, (node.x, node.y), NODE_RADIUS)
    pygame.draw.circle(surface, NODE_OUTLINE, (node.x, node.y), NODE_RADIUS, 2)

    # Draw value if it exists
    text = ""
    if node.value is not None:
        text = str(node.value)
    elif node.static_value is not None:
        # optional: show leaf static value faintly before visited
        # text = str(node.static_value)
        text = ""

    if text:
        t_surf = font_small.render(text, True, TEXT_COLOR)
        tx = node.x - t_surf.get_width() // 2
        ty = node.y - t_surf.get_height() // 2
        surface.blit(t_surf, (tx, ty))

    # MAX/MIN label above node
    label = "MAX" if node.is_max else "MIN"
    l_surf = font_small.render(label, True, (80, 80, 80))
    surface.blit(l_surf, (node.x - l_surf.get_width() // 2, node.y - NODE_RADIUS - 15))


def draw_edges(surface, node: Node):
    for child in node.children:
        # Edge color depends on child state; if pruned, grey it out
        color = EDGE_COLOR
        if child.state == "pruned":
            color = PRUNED_EDGE_COLOR
        pygame.draw.line(surface, color, (node.x, node.y + NODE_RADIUS),
                         (child.x, child.y - NODE_RADIUS), 2)
        draw_edges(surface, child)


def draw_tree(surface, root: Node, font_small):
    draw_edges(surface, root)
    # Then nodes
    def draw_all(n: Node):
        draw_node(surface, n, font_small)
        for c in n.children:
            draw_all(c)
    draw_all(root)


def draw_side_panel(
    surface,
    root: Node,
    events,
    event_index: int,
    current_info,
    visited_count: int,
    pruned_count: int,
    best_count: int,
    root_value: Optional[int],
    speed_scale: float,
    playing: bool,
    font,
    font_small,
):
    panel_x = WINDOW_WIDTH - 320
    panel_w = 300
    panel_y = 0
    panel_h = WINDOW_HEIGHT

    pygame.draw.rect(surface, PANEL_BG, (panel_x, panel_y, panel_w, panel_h))
    pygame.draw.rect(surface, PANEL_BORDER, (panel_x, panel_y, panel_w, panel_h), 2)

    button_rects = {}

    x = panel_x + 10
    y = 10

    # Title
    title = font.render("Minimax + Alpha-Beta", True, (40, 40, 100))
    surface.blit(title, (x, y))
    y += 40

    # Current node / alpha-beta info
    node_id, alpha, beta, role = current_info
    surface.blit(font_small.render(f"Current node: {node_id}", True, TEXT_COLOR), (x, y))
    y += 20
    surface.blit(font_small.render(f"Role: {role}", True, TEXT_COLOR), (x, y))
    y += 20
    surface.blit(font_small.render(f"Alpha: {alpha}", True, TEXT_COLOR), (x, y))
    y += 20
    surface.blit(font_small.render(f"Beta:  {beta}", True, TEXT_COLOR), (x, y))
    y += 20

    surface.blit(
        font_small.render(
            f"Event: {event_index}/{len(events)}", True, TEXT_COLOR
        ),
        (x, y),
    )
    y += 30

    # Playback controls (Prev / Play-Pause / Next)
    btn_h = 26
    btn_w = 50
    gap = 8

    prev_rect = pygame.Rect(x, y, btn_w, btn_h)
    play_rect = pygame.Rect(x + btn_w + gap, y, btn_w + 20, btn_h)
    next_rect = pygame.Rect(x + 2 * (btn_w + gap) + 20, y, btn_w, btn_h)

    def draw_button(rect, label, active=True):
        base_color = (215, 215, 240) if active else (195, 195, 215)
        pygame.draw.rect(surface, base_color, rect)
        pygame.draw.rect(surface, PANEL_BORDER, rect, 2)
        t_surf = font_small.render(label, True, TEXT_COLOR)
        t_rect = t_surf.get_rect(center=rect.center)
        surface.blit(t_surf, t_rect.topleft)

    draw_button(prev_rect, "<", active=event_index > 0)
    draw_button(play_rect, "Pause" if playing else "Play", active=True)
    draw_button(next_rect, ">", active=event_index < len(events))

    button_rects["prev"] = prev_rect
    button_rects["play"] = play_rect
    button_rects["next"] = next_rect

    y += btn_h + 14

    # Speed controls
    surface.blit(
        font_small.render(f"Speed: {speed_scale:.2f}x", True, TEXT_COLOR), (x, y)
    )

    slower_rect = pygame.Rect(x + 120, y - 4, 24, 22)
    faster_rect = pygame.Rect(x + 150, y - 4, 24, 22)

    draw_button(slower_rect, "-", active=True)
    draw_button(faster_rect, "+", active=True)

    button_rects["slower"] = slower_rect
    button_rects["faster"] = faster_rect

    y += 30

    # Summary stats
    surface.blit(
        font_small.render(f"Visited nodes: {visited_count}", True, TEXT_COLOR),
        (x, y),
    )
    y += 20
    surface.blit(
        font_small.render(f"Pruned nodes: {pruned_count}", True, TEXT_COLOR),
        (x, y),
    )
    y += 20
    surface.blit(
        font_small.render(f"Best-path nodes: {best_count}", True, TEXT_COLOR),
        (x, y),
    )
    y += 20

    root_val_text = "-" if root_value is None else str(root_value)
    surface.blit(
        font_small.render(f"Root value: {root_val_text}", True, TEXT_COLOR), (x, y)
    )
    y += 30

    # Explain tree shape
    surface.blit(font_small.render("Tree shape:", True, TEXT_COLOR), (x, y))
    y += 20
    surface.blit(font_small.render(f"Depth = {MAX_DEPTH}", True, TEXT_COLOR), (x, y))
    y += 20
    surface.blit(
        font_small.render(
            f"Branching factor = {BRANCHING_FACTOR}", True, TEXT_COLOR
        ),
        (x, y),
    )
    y += 20
    total_nodes = sum(BRANCHING_FACTOR ** d for d in range(MAX_DEPTH + 1))
    surface.blit(
        font_small.render(f"Total nodes = {total_nodes}", True, TEXT_COLOR), (x, y)
    )
    y += 30

    # Explanation paragraph (short)
    lines = [
        "This visualizer shows a",
        "fixed depth-2 Minimax tree.",
        "MAX nodes choose the",
        "highest value they can.",
        "MIN nodes choose the",
        "lowest value they can.",
        "Alpha-Beta prunes branches",
        "that cannot change the",
        "final decision at the root.",
    ]
    for line in lines:
        surface.blit(font_small.render(line, True, TEXT_COLOR), (x, y))
        y += 18

    return button_rects


# ============== EVENT REPLAY LOGIC ==============

def find_node_by_id(root: Node, node_id: int) -> Optional[Node]:
    if root.id == node_id:
        return root
    for c in root.children:
        r = find_node_by_id(c, node_id)
        if r is not None:
            return r
    return None


def mark_subtree_pruned(node: Node):
    node.state = "pruned"
    for c in node.children:
        mark_subtree_pruned(c)


def reset_tree_states(root: Node) -> None:
    """Reset all nodes to their initial visual state before replaying events."""
    def _reset(n: Node):
        n.state = "unvisited"
        n.value = None
        for child in n.children:
            _reset(child)
    _reset(root)


def replay_events(root: Node, events: List[Event], upto_index: int) -> Tuple[str, str, str, str]:
    """Apply the first `upto_index` events to the tree and return the current info tuple.

    This lets us freely move the event index forward *or* backward:
    we simply clear the tree state, then re-apply events[0:upto_index].
    """
    reset_tree_states(root)

    current_info: Tuple[str, str, str, str] = ("-", "-", "-", "-")
    prev_current_node: Optional[Node] = None

    for i in range(upto_index):
        ev = events[i]
        etype = ev[0]

        if etype == "focus":
            node_id = int(ev[1])
            alpha = ev[2]
            beta = ev[3]
            role = ev[4]

            node = find_node_by_id(root, node_id)
            if node:
                if prev_current_node and prev_current_node.state == "current":
                    # only mark visited if not pruned or best
                    if prev_current_node.state not in ("pruned", "best"):
                        prev_current_node.state = "visited"
                if node.state not in ("pruned", "best"):
                    node.state = "current"
                prev_current_node = node

            current_info = (str(node_id), alpha, beta, role)

        elif etype == "leaf":
            node_id = int(ev[1])
            value = int(ev[2])
            node = find_node_by_id(root, node_id)
            if node:
                node.value = value
                if node.state != "pruned":
                    node.state = "visited"

        elif etype == "update":
            node_id = int(ev[1])
            best_val = int(ev[2])
            alpha = ev[3]
            beta = ev[4]
            node = find_node_by_id(root, node_id)
            if node and node.state != "pruned":
                node.value = best_val
                # keep "current" if it's the active node
            current_info = (
                str(node_id),
                alpha,
                beta,
                "max" if node and node.is_max else "min",
            )

        elif etype == "prune":
            node_id = int(ev[1])
            from_child = int(ev[2])
            parent = find_node_by_id(root, node_id)
            if parent:
                # Mark all children AFTER from_child as pruned
                seen = False
                for c in parent.children:
                    if c.id == from_child:
                        seen = True
                        continue
                    if seen:
                        mark_subtree_pruned(c)

        elif etype == "backtrack":
            node_id = int(ev[1])
            final_val = int(ev[2])
            alpha = ev[3]
            beta = ev[4]
            node = find_node_by_id(root, node_id)
            if node and node.state != "pruned":
                node.value = final_val
                if node.state == "current":
                    node.state = "visited"
            current_info = (
                str(node_id),
                alpha,
                beta,
                "max" if node and node.is_max else "min",
            )

        elif etype == "mark_best_path":
            node_id = int(ev[1])
            node = find_node_by_id(root, node_id)
            if node:
                node.state = "best"

    return current_info


def count_states(root: Node) -> Tuple[int, int, int]:
    """Return counts of (visited_or_current, pruned, best_path_nodes)."""
    visited = 0
    pruned = 0
    best = 0

    def _walk(n: Node):
        nonlocal visited, pruned, best
        if n.state in ("visited", "current"):
            visited += 1
        if n.state == "pruned":
            pruned += 1
        if n.state == "best":
            best += 1
        for child in n.children:
            _walk(child)

    _walk(root)
    return visited, pruned, best


# ============== MAIN LOOP ==============

def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Depth-2 Minimax + Alpha-Beta Visualization")
    clock = pygame.time.Clock()

    font = pygame.font.Font(None, 32)
    font_small = pygame.font.Font(None, 20)

    # Build tree
    global _node_id_counter, _leaf_index
    _node_id_counter = 0
    _leaf_index = 0
    root = build_tree(0, True)
    assign_positions(root, WINDOW_WIDTH - 340, WINDOW_HEIGHT)

    # Run minimax + alpha-beta and record events
    best, events = minimax_alpha_beta(root)
    print(f"Best value at root (Minimax + Alpha-Beta) = {best}")

    # Animation / playback state
    event_index = 0
    playing = False          # start paused so user can step manually
    time_since_last_step = 0.0
    speed_scale = 1.0        # 1.0x == BASE_STEP_INTERVAL

    current_info: Tuple[str, str, str, str] = ("-", "-", "-", "-")
    button_rects = {}

    running = True

    while running:
        dt = clock.tick(FPS) / 1000.0
        time_since_last_step += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    # Toggle play/pause
                    if event_index >= len(events):
                        event_index = 0
                    playing = not playing
                    time_since_last_step = 0.0
                elif event.key == pygame.K_RIGHT:
                    # step forward
                    if event_index < len(events):
                        event_index += 1
                    playing = False
                    time_since_last_step = 0.0
                elif event.key == pygame.K_LEFT:
                    # step backward
                    if event_index > 0:
                        event_index -= 1
                    playing = False
                    time_since_last_step = 0.0
                elif event.key in (
                    pygame.K_PLUS,
                    pygame.K_EQUALS,
                    pygame.K_KP_PLUS,
                ):
                    speed_scale = min(MAX_SPEED, speed_scale * 1.3)
                elif event.key in (
                    pygame.K_MINUS,
                    pygame.K_UNDERSCORE,
                    pygame.K_KP_MINUS,
                ):
                    speed_scale = max(MIN_SPEED, speed_scale / 1.3)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                # Check clicks inside the side panel only
                if mx >= WINDOW_WIDTH - 320:
                    # Guard in case rects aren't ready yet
                    prev_rect = button_rects.get("prev")
                    next_rect = button_rects.get("next")
                    play_rect = button_rects.get("play")
                    slower_rect = button_rects.get("slower")
                    faster_rect = button_rects.get("faster")

                    if prev_rect and prev_rect.collidepoint(mx, my):
                        if event_index > 0:
                            event_index -= 1
                        playing = False
                        time_since_last_step = 0.0
                    elif next_rect and next_rect.collidepoint(mx, my):
                        if event_index < len(events):
                            event_index += 1
                        playing = False
                        time_since_last_step = 0.0
                    elif play_rect and play_rect.collidepoint(mx, my):
                        if event_index >= len(events):
                            event_index = 0
                        playing = not playing
                        time_since_last_step = 0.0
                    elif slower_rect and slower_rect.collidepoint(mx, my):
                        speed_scale = max(MIN_SPEED, speed_scale / 1.3)
                    elif faster_rect and faster_rect.collidepoint(mx, my):
                        speed_scale = min(MAX_SPEED, speed_scale * 1.3)

        # Auto-advance events when playing
        if playing and event_index < len(events):
            step_interval = BASE_STEP_INTERVAL / speed_scale
            if time_since_last_step >= step_interval:
                time_since_last_step = 0.0
                event_index += 1
        if event_index >= len(events):
            playing = False

        # Rebuild tree state up to current event_index
        current_info = replay_events(root, events, event_index)
        visited_count, pruned_count, best_count = count_states(root)
        root_value = root.value

        # Draw
        screen.fill(BG_COLOR)
        draw_tree(screen, root, font_small)
        button_rects = draw_side_panel(
            screen,
            root,
            events,
            event_index,
            current_info,
            visited_count,
            pruned_count,
            best_count,
            root_value,
            speed_scale,
            playing,
            font,
            font_small,
        )

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
