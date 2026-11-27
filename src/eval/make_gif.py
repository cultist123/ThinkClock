"""把一局存成 GIF（每帧标出这一步选的档位、是否超时），再画一张「每步档位」折线图。

游戏是确定性的：用种子 + 实际执行过的动作回放即可。

python -m src.eval.make_gif --trajs results/tables/snake_token_grpo_trajs.jsonl --game snake
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from ..envs.freeway import Freeway
from ..envs.snake import Snake


def frame(text, caption):
    img = Image.new("RGB", (260, 230), "white")
    d = ImageDraw.Draw(img)
    d.multiline_text((10, 10), text, fill="black", spacing=4)
    d.text((10, 205), caption, fill="red")
    return img


def main(args):
    os.makedirs("results/gifs", exist_ok=True)
    trajs = [json.loads(l) for l in open(args.trajs)]
    t = max(trajs, key=lambda x: x["score"]) if args.index < 0 else trajs[args.index]
    game = Freeway(t["seed"]) if args.game == "freeway" else Snake(1000 + t["seed"])

    labels = []  # 每个执行过的动作对应一条说明
    for b, m in zip(t["budgets"], t["missed"]):
        labels += ["timeout -> default"] * m + [f"budget {b}"]
    frames = [frame(game.grid(), "start")]
    for a, lab in zip(t["executed"], labels):
        game.step(a)
        frames.append(frame(game.grid(), f"turn {game.game_turn}  {lab}  action {a}"))
        if game.terminal:
            break
    name = os.path.basename(args.trajs).replace("_trajs.jsonl", "")
    frames[0].save(f"results/gifs/{name}.gif", save_all=True, append_images=frames[1:], duration=400, loop=0)

    plt.figure(figsize=(6, 2.5))
    plt.step(range(len(t["budgets"])), t["budgets"], where="post")
    plt.xlabel("model step")
    plt.ylabel("thinking budget")
    plt.title(f"{name}  score {t['score']}")
    plt.tight_layout()
    plt.savefig(f"results/figures/{name}_budgets.png", dpi=150)
    print("saved", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trajs", required=True)
    p.add_argument("--game", default="snake")
    p.add_argument("--index", type=int, default=-1, help="-1 = 取分数最高的一局")
    main(p.parse_args())
