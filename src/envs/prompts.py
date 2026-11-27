"""把游戏状态写成 prompt，带上剩余时间和每 token 毫秒数。

规则描述改写自 RealtimeGym 的 prompt（MIT）。
"""

TIERS = [0, 256, 1024]

FREEWAY_RULES = """You are playing Freeway. You start at (0, y) on a grid with y = 0..9 and must reach y = 9. Freeways y = 1..8 have cars.
- Actions: U (y+1), D (y-1), S (stay).
- A car on a freeway has head h, tail t, direction d and speed s. After T turns a left-moving car spans [h - sT, t - sT]; a right-moving car spans [t + sT, h + sT].
- You collide at turn T if you are on freeway y_T and 0 is inside the span of a car on that freeway. Collision sends you back to y = 0.
- If you move at turn T, you are not on the new freeway until turn T+1.
- Fewer turns to reach y = 9 means a higher score."""

SNAKE_RULES = """You are playing Snake on a grid. Eat food (+1 each) and do not die (-1, game over).
- Actions: U (x, y+1), D (x, y-1), L (x-1, y), R (x+1, y). You cannot reverse direction.
- Death: hitting a wall, an obstacle or your own body. Moving into the current tail cell is safe.
- Food disappears when its life span reaches 0. If the head is next to the tail and the tail cell has food, eating it kills you."""

TIME_RULES = """The game does not wait for you. Each turn lasts {step_ms} ms. Generating one token currently takes about {ms_per_token:.0f} ms.
If you answer late, the default action {default} is played for every turn you missed.
First choose a thinking budget from {tiers} tokens, then think within it, then act.
Answer format:
<budget>N</budget><think>your reasoning (skip this part if N is 0)</think><action>X</action>"""


def freeway_state(s):
    text = f"Turn {s['turn']}. Player position: (0, {s['player']}).\nCars (head, tail, direction, speed) per freeway:\n"
    lanes = {}
    for lane, h, d, sp, length in s["cars"]:
        if h is None:
            continue
        tail = h + length if d == "left" else h - length
        lanes.setdefault(lane, []).append(f"({h}, {tail}, {d}, {sp})")
    for lane in range(1, 9):
        text += f"  y={lane}: {', '.join(lanes.get(lane, [])) or 'none'}\n"
    return text


def snake_state(s):
    text = f"Turn {s['turn']}.\nWalls: x=0, x={s['size'] - 1}, y=0, y={s['size'] - 1}. Obstacles: {s['obstacles'] or 'none'}\n"
    text += f"Snake (head first): {s['snake']}\nDirection: {s['dir']}\n"
    text += "Food (x, y, life span, value): " + ", ".join(str(f) for f in s["foods"]) + "\n"
    return text


def build_prompt(game, state, step_ms, ms_per_token, default):
    rules = FREEWAY_RULES if game == "freeway" else SNAKE_RULES
    desc = freeway_state(state) if game == "freeway" else snake_state(state)
    time = TIME_RULES.format(step_ms=step_ms, ms_per_token=ms_per_token, default=default, tiers=TIERS)
    return f"{rules}\n\n{time}\n\nCurrent state:\n{desc}"
