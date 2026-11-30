"""Входы Р5-DX: снимок версий («наиболее точные» по FIX, (59)) с sha файлов и широкая таблица компонентов на общих ключах.

Только чтение сохранённых рядов; строки с датой > 2025-12-31 не материализуются (`stat.series.read_frame`). Цель t⁺ — из панели full (`kal.calc`).
Многозерновой компонент: потеря = среднее потерь зёрен (61, как в FIX); прогноз для смешивания — геометрическое среднее зёрен (потеря ≤ среднего потерь: выпуклость).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..common import data, evalq, m17_extra
from ..common import fix_h_hyb as HB
from ..common.data import ROOT
from ..kal import calc as kcalc
from ..stat import series as ss

FIX = ss.FIX
OUT = ROOT / "docs/otchety/gl3v/T4/DX5"
ECON, ML, NN = ("HAR-J", "HAR-C"), ("XGBoost", "LightGBM"), ("GRU", "LSTM")
ORDER = ("HAR-J", "HAR-C", "XGBoost", "LightGBM", "GRU", "LSTM")
# манифест FIX_h22 перечисляет для LightGBM T3c3.F3 dev-файл; full-ряд — соседний файл (как в `m17_series`: `T3c3.F3.full.h{h}.s0`)
FULL_OF = {"data/regen/gl3v/T3/T3c3.F3.h22.s0.parquet": "data/regen/gl3v/T3/T3c3.F3.full.h22.s0.parquet"}
PANEL_FILE =str(data.FEATURES_DISS.relative_to(ROOT))


def sha(path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def pick(h: int) -> list:
    """Версии `exact` из живого манифеста FIX (только при `--write`): имя, id ряда, КЛ, файлы."""
    d = json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    out = []
    for v in d["versions"]:
        if "exact" in v["r4"]["roles"] and v["model"] in ORDER:
            c = {"name": v["model"], "series_id": v["series_id"], "kl": v["kl"], "h": h, "series": [FULL_OF.get(p, p) for p in v["series"]],
                 "fix_m17_dev": v["numbers"]["m17_dev"], "fix_m17_full": v["numbers"]["m17_full"]}
            if v.get("files_by_window"):  # выпуск R8: файлы по окнам явно (dev + добавка 2022–2025) — окно full берётся из манифеста, а не из списка `series`
                c["files_by_window"] = {"full": v["files_by_window"]["full"]}
                c["series"] = sorted({p for grp in c["files_by_window"]["full"] for p in grp})
            out.append(c)
    for nn in NN:
        out.append({"name": nn, "series_id": f"KAL.{nn}.KL1", "kl": "KL1", "h": h, "fix_m17_dev": None, "fix_m17_full": None,
                    "series": [f"data/regen/gl3v/KAL/KAL.{nn}.KL1.full.h{h}.parquet"]})
    if h == 1:  # канал гибрида — блок `hybrid` манифеста FIX (выпуск R8: HH½): файл и столбцы оттуда, констант id нет
        b = d["hybrid"]
        out.append({"name": "Гибрид", "series_id": b["id"], "kl": b["kl"], "h": 1, "series": [b["frame"]["file"]], "frame": b["frame"], "fix_m17_dev": None, "fix_m17_full": None})
    for c in out:
        c["sha"] = {p: sha(p) for p in c["series"]}
    return out


def take_snapshot() -> dict:
    fix = {str(h): hashlib.sha256((FIX / f"FIX_h{h}.json").read_bytes()).hexdigest() for h in (1, 5, 22)}
    return {"fix_manifests": fix, "panel": {PANEL_FILE: sha(PANEL_FILE)}, "components": {str(h): pick(h) for h in (1, 5, 22)}}


def verify(snap: dict) -> list:
    """Расхождения sha входов со снимком (список строк; пусто — совпали). Манифест FIX не читается: версии берутся из снимка."""
    bad = []
    for k, v in snap["panel"].items():
        if sha(k) != v:
            bad.append(f"панель {k}")
    for h, comps in snap["components"].items():
        for c in comps:
            bad += [f"h{h} {c['name']}: {p}" for p, s in c["sha"].items() if sha(p) != s]
    return bad


def _hyb(c: dict) -> list:
    """Кадр гибрида по описанию канала в снимке (`frame` блока `hybrid`): f = exp(ln F), строки после 2025 не материализуются."""
    return [HB.frame({"frame": c["frame"]}, "f", ss.LAST)]


def comp_frames(c: dict) -> list:
    """Кадры (date, ticker, rv, f) по зёрнам компонента из снимка (КЛ — как в манифесте FIX)."""
    if c["name"] == "Гибрид":
        return _hyb(c)
    v = {"h": c["h"], "kl": c["kl"], "series": c["series"], "series_id": c["series_id"]}
    if c.get("files_by_window"):
        v["files_by_window"] = c["files_by_window"]
    return ss.version_frames(v, "full")


def one(frames: list, name: str) -> pd.DataFrame:
    """Компонент: date, ticker, rv, lnF_<имя> (геом. среднее зёрен), L_<имя> (среднее потерь зёрен)."""
    frames = [f[f["rv"] > 0] for f in frames]  # как `evalq.align`: строки с rv <= 0 исключаются
    base = frames[0][["date", "ticker", "rv"]].sort_values(["date", "ticker"]).reset_index(drop=True)
    lns, ls = [], []
    for f in frames:
        f = f.sort_values(["date", "ticker"]).reset_index(drop=True)
        if len(f) != len(base) or not (f["date"].values == base["date"].values).all() or not (f["ticker"].values == base["ticker"].values).all():
            raise evalq.KeyMismatch(f"{name}: зёрна на разных ключах")
        lns.append(np.log(f["f"].to_numpy(float)))
        ls.append(evalq.qlike(base["rv"].to_numpy(float), f["f"].to_numpy(float)))
    base[f"lnF_{name}"] = np.mean(lns, axis=0)
    base[f"L_{name}"] = np.mean(ls, axis=0)
    return base


def table(snap: dict, h: int) -> pd.DataFrame:
    """Широкая таблица общих ключей компонентов горизонта h: date, ticker, rv, tp, year, dev (строгое окно), lnF_*, L_*."""
    T = None
    for c in snap["components"][str(h)]:
        o = one(comp_frames(c), c["name"])
        if T is None:
            T = o
            continue
        T = T.merge(o, on=["date", "ticker"], how="inner", suffixes=("", "_x"))
        if not np.allclose(T["rv"], T["rv_x"], rtol=1e-9, atol=0):
            raise evalq.KeyMismatch(f"h{h} {c['name']}: факт rv не совпал")
        T = T.drop(columns="rv_x")
    P = kcalc._tp_table()[["date", "ticker", f"tp{h}"]].rename(columns={f"tp{h}": "tp"})
    T = T.merge(P, on=["date", "ticker"], how="left")
    T["year"] = T["date"].dt.year
    T["dev"] = pd.MultiIndex.from_frame(T[["date", "ticker"]]).isin(m17_extra.strict_keys(h))
    return T.sort_values(["ticker", "date"]).reset_index(drop=True)


def names(T: pd.DataFrame, with_hybrid: bool = False) -> list:
    got = [c[4:] for c in T.columns if c.startswith("lnF_")]
    return [n for n in ORDER if n in got] + (["Гибрид"] if with_hybrid and "Гибрид" in got else [])
