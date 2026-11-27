"""解析 <budget> <think> <action>。"""
import re

from ..envs.prompts import TIERS


def parse_budget(text):
    """取 <budget> 里的数字，对齐到最近的档位；解析不了就当 0。"""
    m = re.search(r"<budget>\s*(\d+)", text)
    if not m:
        return 0
    n = int(m.group(1))
    return min(TIERS, key=lambda t: abs(t - n))


def parse_action(text, actions):
    """取 <action> 里的第一个合法字母；没有就返回空串（环境会当作非法动作）。"""
    m = re.search(r"<action>\s*([A-Za-z])", text)
    if m and m.group(1).upper() in actions:
        return m.group(1).upper()
    return ""


def force_suffix(text):
    """超出档位被截断时，补上让模型直接出动作的标签。"""
    if "</think>" in text:
        return "<action>"
    if "<think>" in text:
        return "</think><action>"
    return "<action>"
