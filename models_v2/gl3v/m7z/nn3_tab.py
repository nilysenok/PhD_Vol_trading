"""Таблицы отчёта Р3-NN: основной против простого, сопоставимость выборок (3 910 / 4 284), DM и Холм, к2, строка КЛ1 (только чтение).

Читает сохранённые ряды: основные `M7-{LSTM,GRU}-*`, упрощённые `M7-NN3-{LSTM,GRU}-*`, HAR-J FINAL `T1-FULL-FINAL`, печатные `test_2019/*`.
Общие ключи — одна `align` (строки с RV ≤ 0 исключены у всех). Единица владельцу — QLIKE и проценты разности.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats

from . import nn_close_tab as T
from ..m7 import spec

SER = ("lstm", "lstms", "gru", "grus", "final")
FAMILY = ("lstm", "lstms", "gru", "grus")
LABEL = {"lstm": "LSTM 2×64 (основной)", "lstms": "LSTM 2×32 (простой)", "gru": "GRU 2×64 (основной)", "grus": "GRU 2×32 (простой)", "final": "HAR-J FINAL"}
WINDOWS = {"тест 2019": ("full", (2019,)), "dev 2017–2021": ("dev", tuple(range(2017, 2022))), "full 2017–2025": ("full", tuple(range(2017, 2026)))}
KAL = spec.ROOT / "docs/otchety/gl3v/KAL/KAL.md"


def load(name: str, scope: str, h: int) -> pd.DataFrame:
    if name == "final":
        p = spec.ROOT / f"data/regen/gl3v/T1/T1-FULL-FINAL_h{h}.parquet"
    else:
        base = f"M7-NN3-{name[:-1].upper()}" if name.endswith("s") else f"M7-{name.upper()}"
        p = spec.OUT / f"{base}-{scope}_h{h}.parquet"
    d = T.fr(pd.read_parquet(p))
    d["date"] = pd.to_datetime(d["date"])
    return d


def common_L(names: tuple, scope: str, h: int, years: tuple) -> pd.DataFrame:
    """Таблица потерь на ключах, общих для всех рядов `names` в годах `years`."""
    fr = {n: load(n, scope, h) for n in names}
    fr = {n: d[d["date"].dt.year.isin(years)] for n, d in fr.items()}
    ix = T.common_keys(fr)
    return evalq.align({n: T.cut(d, ix) for n, d in fr.items()})


def rows_table() -> pd.DataFrame:
    """window, h, series, n_keys, m17, d1, pct_vs_final (положительное — хуже FINAL)."""
    out = []
    for win, (scope, years) in WINDOWS.items():
        for h in spec.HORIZONS:
            L = common_L(SER, scope, h, years)
            q, d1 = m17.m17(m17.per_ticker(L, list(SER), years)), evalq.d1(L, list(SER), years)
            out += [{"window": win, "h": h, "series": s, "n_keys": len(L), "m17": q[s], "d1": float(d1[s]), "pct_vs_final": 100 * (q[s] / q["final"] - 1)} for s in SER]
    return pd.DataFrame(out)


def pair_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Основной против простого: М17 обоих, разность и процент (простой − основной; отрицательное — простой лучше)."""
    out = []
    for (win, h), g in rows.groupby(["window", "h"], sort=False):
        q = g.set_index("series")["m17"]
        for a in ("lstm", "gru"):
            out.append({"window": win, "h": h, "arch": a.upper(), "m17_main": q[a], "m17_simple": q[a + "s"], "diff": q[a + "s"] - q[a],
                        "pct": 100 * (q[a + "s"] / q[a] - 1), "m17_final": q["final"], "n_keys": int(g["n_keys"].iloc[0])})
    return pd.DataFrame(out)


def comp_table() -> pd.DataFrame:
    """Тест 2019: М17 на 3 910 строках печатного ряда и на 4 284 строках M7; сохранённый печатный ряд — на своих 3 910."""
    out = []
    for h in spec.HORIZONS:
        L = common_L(SER, "full", h, (2019,))
        L39 = T.restrict(L, T.keys_3910(h))
        for m in ("lstm", "gru"):
            L_p = evalq.align({"x": T.saved(m, h)})
            pq = float(m17.m17(m17.per_ticker(L_p, ["x"], (2019,)))["x"])
            for s in (m, m + "s", "final"):
                out.append({"h": h, "series": s, "n_3910": len(L39), "n_common": len(L), "m17_3910": float(m17.m17(m17.per_ticker(L39, [s], (2019,)))[s]),
                            "m17_common": float(m17.m17(m17.per_ticker(L, [s], (2019,)))[s]), "printed_for": m.upper(), "m17_printed": pq})
    return pd.DataFrame(out)


def keys_table() -> pd.DataFrame:
    """Тест 2019 по бумагам: ключи печатного ряда, ключи M7, выпавшие и признак «выпавшие = первые 22 сессии бумаги» (по h)."""
    out = []
    for h in spec.HORIZONS:
        d = load("lstm", "full", h)
        d = d[d["date"].dt.year == 2019]
        sv = T.keys_3910(h)
        first22 = d.sort_values("date").groupby("ticker").head(22)
        miss = d[~pd.MultiIndex.from_frame(d[["date", "ticker"]]).isin(sv)]
        ok = set(zip(miss["date"], miss["ticker"])) == set(zip(first22["date"], first22["ticker"]))
        sk = pd.Series(1, index=sv).groupby(level=1).sum()
        for tk, g in d.groupby("ticker"):
            out.append({"h": h, "ticker": tk, "n_m7": len(g), "n_printed": int(sk.get(tk, 0)), "n_dropped": len(g) - int(sk.get(tk, 0)), "dropped_are_first22": ok})
    return pd.DataFrame(out)


def stats_table(n_own: int) -> pd.DataFrame:
    """DM каждой строки семейства против HAR-J FINAL (t > 0 — строка лучше FINAL); Холм по m = 12 в окне и по N программы (свой ключ)."""
    out = []
    for win, (scope, years) in list(WINDOWS.items())[1:]:
        rows = []
        for h in spec.HORIZONS:
            L = common_L(SER, scope, h, years)
            for s in FAMILY:
                d = stats.dm(L, "final", s, h)
                rows.append({"window": win, "h": h, "series": s, "n": d["n"], "T": d["T"], "mean_diff": d["mean_diff"], "pct_of_final": 100 * d["mean_diff"] / float(L["final"].mean()),
                             "t_nw": d["nw"]["t"], "lag": d["nw"]["lag"], "p1": d["nw"]["p1"]})
        p = np.array([r["p1"] for r in rows])
        out += [{**r, "p_holm_m12": float(a), "p_holm_N": float(b), "N": n_own} for r, a, b in zip(rows, stats.holm(p), stats.holm(p, n_own))]
    return pd.DataFrame(out)


def k2_table(k: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, scope, h), g in k.groupby(["series", "scope", "h"], sort=False):
        real, sh = g[g["draw"] == 0].iloc[0], g[g["draw"] > 0]["m17"]
        out.append({"series": m, "window": "dev 2017–2021" if scope == "dev" else "full 2017–2025", "h": h, "m17_real": real["m17"], "shift_mean": sh.mean(), "shift_min": sh.min(), "shift_max": sh.max(), "p": real["p"], "n_draw": len(sh)})
    return pd.DataFrame(out)


def accept_table() -> pd.DataFrame:
    """Правило приёмки «лучшая эпоха = 1 ≤ 5 %» (карточка M7, разд. 3) для основного кэша и кэша упрощённых рядов: три прочтения «шага без сходимости»."""
    out = []
    for label, d in (("2×64 основной", spec.OUT / "cache"), ("2×32 простой", spec.OUT / "cache_nn3")):
        rows = []
        for p in sorted(d.glob("*.parquet")):
            c = pd.read_parquet(p, columns=[f"best{s}" for s in spec.SEEDS]).iloc[0]
            rows.append({"arch": p.stem.split("_")[0], **{f"b{s}": int(c[f"best{s}"]) for s in spec.SEEDS}})
        t = pd.DataFrame(rows)
        for a, g in t.groupby("arch"):
            b = g[[f"b{s}" for s in spec.SEEDS]].to_numpy() == 1
            out.append({"variant": label, "arch": a.upper(), "n_steps": len(g), "share_seed": float(b.mean()), "share_all3": float(b.all(axis=1).mean()),
                        "share_any": float(b.any(axis=1).mean()), "pass_5pct_seed": bool(b.mean() <= 0.05)})
    return pd.DataFrame(out)


def kal_table() -> pd.DataFrame:
    """Строки КЛ1 для LSTM и GRU из `KAL.md` (раздел 1) как есть; калибровка не пересчитывается."""
    out = []
    for ln in KAL.read_text(encoding="utf-8").split("\n## 2.")[0].splitlines():   # только раздел 1
        c =[x.strip() for x in ln.strip("|").split("|")]
        if len(c) == 9 and c[0] in ("LSTM", "GRU") and re.fullmatch(r"\d+", c[1]):
            out.append({"model": c[0], "h": int(c[1]), "chosen": c[2], "m17_full_kl0": c[3], "m17_full_chosen": c[4], "drop_full_pct": c[5], "drop_dev_pct": c[6], "accepted": c[7]})
    if len(out) != 6:
        raise SystemExit(f"KAL.md: строк LSTM/GRU раздела 1 {len(out)}, ожидалось 6")
    return pd.DataFrame(out)
