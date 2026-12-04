"""Лист Р: что отличается у соседних узлов по СЛУЖЕБНЫМ файлам рядов (не по карточкам) и число деревьев узлов 1–3 по столбцу `trees` рядов. Только чтение.

Служебные файлы — json рядов (`hp`, `cfg`, `features`) и `*_meta.json` (`spec`) в `data/regen/gl3v/**`. Строки с датой прогноза после 31.12.2025 не читаются.
"""
from __future__ import annotations

import json

import pandas as pd

from . import razl_data as D

HP_KEYS = ("max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda", "gamma")
SERVICE = {"D1": "U/T2S2/D1_h5.json", "K2": "T2/T2S5.K2_h5_dev_s42.json", "I5": "UPR8/UPR8.XG5.I5_dev_s42.json", "XL6": "LEST/XG5/LEST.XG5.XL6_dev_s42.json"}
META = {"T2FULLR2": "T2/T2-FULL.r2_h5_meta.json", "KVR2": "U/T2U.Kv.r2_h5_meta.json"}


def load(rel: str) -> dict:
    return json.loads((D.R / rel).read_text(encoding="utf-8"))


def series_trees(key: str) -> dict:
    """Число деревьев {(якорь, зерно): n} из столбца `trees` рядов (якоря 2017–2025). Нет файлов — {}."""
    if not D.available(key):
        return {}
    out = {}
    for grp, seed in zip(D.SERIES[key], D.SEEDS):
        d = pd.read_parquet(grp[0], columns=["date", "step", "trees"], filters=[("date", "<=", pd.Timestamp("2025-12-31"))]).drop_duplicates("step")
        out.update({(int(s), seed): int(t) for s, t in zip(d["step"], d["trees"])})
    return out


def series_trees_text(key: str) -> str:
    t = list(series_trees(key).values())
    return f"{D._fmt(sum(t) / len(t))} ({min(t)}–{max(t)}) по {len(t)} моделям (якорь 2017–2025 × зерно; столбец trees рядов)" if t else ""


def changed(a: dict, b: dict, keys: tuple) -> list:
    return [f"{k} {a.get(k)} → {b.get(k)}" for k in keys if a.get(k) != b.get(k)]


def inputs_of(j: dict) -> set:
    return set(j.get("features") or j["features_all"])


def diff_text(i: int) -> str:
    """Отличие узла i от узла i−1 по служебным файлам. Узлы 0, 1 (печатный ряд и ряд без json гиперпараметров) и 7 — пустая строка; нет файлов — пустая строка."""
    from models_v2.gl3v.t2.spec import H0  # noqa: PLC0415
    try:
        if i == 1:
            sp = load(META["T2FULLR2"])["spec"]
            return "spec служебного json T2-FULL.r2 (HP json печатного ряда не используются): " + ", ".join(f"{k} {sp[k]}" for k in sorted(sp) if sp[k] != "")
        if i == 2:
            a, b = load(META["T2FULLR2"])["spec"], load(META["KVR2"])["spec"]
            return "spec служебных json (T2-FULL.r2 → T2U.Kv.r2): " + ("; ".join(changed(a, b, tuple(sorted(a)))) or "без отличий")
        if i == 3:
            d1 = load(SERVICE["D1"])
            return (f"HP-H0 (`t2.spec.H0`) → HP D1: {'; '.join(changed(H0, d1['hp'], HP_KEYS)) or 'без отличий'}; потолок ES {d1['cfg']['cap']}; входов {len(d1['features'])} "
                    "(те же 8, что у Kv.r2: HARJ_D0)")
        if i in (4, 5, 6):
            a, b = load(SERVICE[("D1", "K2", "I5")[i - 4]]), load(SERVICE[("K2", "I5", "XL6")[i - 4]])
            fa, fb = inputs_of(a), inputs_of(b)
            hp = changed(a["hp"], b["hp"], HP_KEYS)
            sel = f"; отбор верхних {b['cfg']['topk']} по total_gain из {len(fb)} на каждом якоре" if b["cfg"].get("topk") else ""
            return (f"HP: {'; '.join(hp) or 'без отличий'}; потолок ES {a['cfg']['cap']} → {b['cfg']['cap']}; список входов: убраны {sorted(fa - fb) or 'нет'}, добавлены {sorted(fb - fa) or 'нет'}{sel}")
    except (FileNotFoundError, KeyError):
        return ""
    return ""
