"""Состав N1, число параметров и оценок, частота переоценки — по `decisions_HJ22.json` (шаг N1) и коду `upr8/harj.py`, `t1s5/spec.py` (чтение)."""
from __future__ import annotations

import json

from ..t1s5 import spec as s5
from . import spec

# блок RV по ключу `rv` (upr8/harj.py:46-57, 69): имена регрессоров ln RV окон d (1 сессия), w (5), m (22)
RV_NAMES = {"dwm": ["d", "w", "m"], "d_wm": ["d", "w+m"], "sum": ["d+w+m"], "w_m": ["w", "m"], "wm": ["w+m"]}
DEV_LAST = max(spec.DEV_YEARS)


def n1_step() -> dict:
    d = json.loads(spec.DECISIONS.read_text(encoding="utf-8"))
    st = [s for s in d["steps"] if s["id"] == spec.SERIES_ID]
    if len(st) != 1:
        raise ValueError(f"шагов {spec.SERIES_ID} в decisions_HJ22.json: {len(st)}")
    return st[0]


def describe(n_tickers: int) -> dict:
    """Что содержит N1 (да/нет по компонентам), параметры и оценки. Число параметров считается из состава и сверяется с `cx.params` решения."""
    st = n1_step()
    cfg = st["cfg"]
    names = RV_NAMES[cfg["rv"]]
    regs = names + (["J"] if cfg["jump"] else [])
    intercepts = n_tickers if cfg["het"] == "fe" else 1
    params = len(regs) + intercepts
    if params != int(st["cx"]["params"]) or len(regs) != int(st["cx"]["features"]):
        raise ValueError(f"параметров {params} / наклонов {len(regs)} ≠ cx {st['cx']}")
    k = int(cfg["k"])
    anchors_full = s5.anchors(k)
    anchors_dev = [a for a in anchors_full if a <= DEV_LAST]
    return {"cfg": cfg, "regs": regs, "slopes": len(regs), "intercepts": intercepts, "params": params, "k": k, "anchors_full": anchors_full,
            "anchors_dev": anchors_dev, "est_dev": len(anchors_dev) * params, "est_full": len(anchors_full) * params,
            "d": "d" in names, "w": any(n in ("w", "w+m", "d+w+m") for n in names), "m": any(n in ("m", "w+m", "d+w+m") for n in names),
            "w_separate": "w" in names and "m" in names, "jump": bool(cfg["jump"]), "jump_form": cfg["jt"], "calibration": st["kl"] != "KL0", "sigma2_half": bool(cfg["sig"])}
