"""三种时钟：把一次回答换算成「花了多少毫秒」。

- TokenClock：生成 token 数 x 固定 TPOT（AgileThinker 的做法）
- WallClock ：真实耗时（部署 / 评测用）
- TableClock：查压测表，每局随机抽一个负载（训练用）
"""
import json
import random


class TokenClock:
    def __init__(self, tpot_ms):
        self.tpot = tpot_ms

    def new_episode(self):
        pass

    def ms_per_token(self):
        return self.tpot

    def latency(self, n_tokens, n_calls, wall_ms):
        return n_tokens * self.tpot


class WallClock:
    def __init__(self, init_tpot_ms):
        self.est = init_tpot_ms  # 给模型看的速度：最近几次的滑动平均

    def new_episode(self):
        pass

    def ms_per_token(self):
        return self.est

    def latency(self, n_tokens, n_calls, wall_ms):
        if n_tokens > 0:
            self.est = 0.8 * self.est + 0.2 * wall_ms / n_tokens
        return wall_ms


class TableClock:
    """表来自 src/serving/plot_deviation.py：{并发数: {"ttft_ms": .., "tpot_ms": ..}}"""

    def __init__(self, table_path):
        self.table = json.load(open(table_path))
        self.new_episode()

    def new_episode(self):
        self.load = random.choice(list(self.table))
        self.row = self.table[self.load]

    def ms_per_token(self):
        return self.row["tpot_ms"]

    def latency(self, n_tokens, n_calls, wall_ms):
        return n_calls * self.row["ttft_ms"] + n_tokens * self.row["tpot_ms"]


def make_clock(name, tpot_ms=12.0, table=None):
    if name == "token":
        return TokenClock(tpot_ms)
    if name == "wall":
        return WallClock(tpot_ms)
    return TableClock(table)
