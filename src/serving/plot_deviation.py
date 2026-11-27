"""画 token 时钟和真实耗时的偏差图，并导出 TableClock 用的表。

token 时钟估计 = 生成 token 数 x 单并发时的 TPOT
偏差 = (真实耗时 - 估计) / 真实耗时

python -m src.serving.plot_deviation --csv data/profiles/cache_on.csv data/profiles/cache_off.csv
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def main(args):
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for path in args.csv:
        df = pd.read_csv(path)
        df["tpot_ms"] = (df.total_ms - df.ttft_ms) / (df.n_tokens - 1).clip(lower=1)
        tpot1 = df[(df.concurrency == 1) & (df.gen_len > 16)].tpot_ms.median()
        df["dev"] = (df.total_ms - df.n_tokens * tpot1) / df.total_ms * 100
        name = os.path.basename(path).replace(".csv", "")
        for n, g in df.groupby("gen_len"):
            m = g.groupby("concurrency").dev.mean()
            ax.plot(m.index, m.values, marker="o", label=f"{name}, {n} tokens")
        print(name, "最大偏差 %.1f%%" % df.groupby(["concurrency", "gen_len"]).dev.mean().max())

        if path == args.csv[0]:  # 第一个文件导出查表时钟
            long = df[df.gen_len > 16]
            table = {str(c): {"ttft_ms": float(g.ttft_ms.median()), "tpot_ms": float(g.tpot_ms.median())}
                     for c, g in long.groupby("concurrency")}
            json.dump(table, open(args.table, "w"), indent=2)
            print("table:", table)

    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrent requests")
    ax.set_ylabel("token clock error (%)")
    ax.set_title("tokens x TPOT underestimates real latency")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.fig, dpi=150)
    print("saved", args.fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", nargs="+", default=["data/profiles/cache_on.csv"])
    p.add_argument("--table", default="data/profiles/table.json")
    p.add_argument("--fig", default="results/figures/token_clock_error.png")
    main(p.parse_args())
