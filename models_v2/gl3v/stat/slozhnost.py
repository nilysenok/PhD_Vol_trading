"""SLOZHNOST.csv — мера сложности (толкование (43)) для каждой версии `FIX_h*.json` и GJR / LSTM / GRU. CLI: `--write` | `--check`.

Берётся только то, что есть в метаданных: число входов (`n_inputs` манифеста), число деревьев (столбец `trees` ряда), число параметров линейной модели
(= входов, как в подписях рядов) и сети (по архитектуре M7: слои, ширина, число признаков — аналитически). Листья, глубина и число гиперпараметров по версии без файла модели
не оцениваются: «нет файла модели». Время — только из метаданных рядов (`sec` у LSTM) и `M7_time.csv` (GJR); иначе «не измерено».
Граница Парето — (М17 dev, число параметров); при отсутствии числа параметров — «нет числа параметров». Справочно — граница по (М17 dev, числу входов).
"""
from __future__ import annotations

import sys

import pandas as pd

from ..common.data import ROOT
from . import series as S
from .csvio import run, to_text
from .series import STAT

OUT = STAT / "SLOZHNOST.csv"
NO_MODEL = "нет файла модели"
NOT_MEASURED = "не измерено"
FC_N, HID, LAYERS = 21, 64, 2  # M7: признаков (`m7.spec.FC`), ширина, слоёв
COLS = ["h", "model", "version", "role", "kl", "recommended", "m17_dev", "features", "params", "params_source", "trees_mean", "trees_min", "trees_max",
        "trees_source", "depth", "leaves", "hyperparams", "seed_files", "time_fit", "time_source", "pareto_params", "pareto_features"]
LINEAR = ("HAR-J",)  # у линейной модели параметров столько же, сколько входов (подпись ряда «20 параметров»)


def rnn_params(arch: str, n_in: int = FC_N, h: int = HID, layers: int = LAYERS) -> int:
    """Число параметров PyTorch LSTM/GRU (`nn.LSTM`, `nn.GRU`, 2 слоя, смещения двойные) плюс `Linear(h, 1)`."""
    g = 4 if arch == "lstm" else 3
    total = sum(g * h * ((n_in if i == 0 else h) + h) + 2 * g * h for i in range(layers))
    return total + h + 1


def trees_of(v: dict) -> dict:
    """Число деревьев по шагам и бумагам из столбца `trees` исходных файлов версии (только 2017–2025); пусто — нет столбца."""
    vals = []
    for p in S.version_files({**v, "kl": "KL0"}, "full"):
        t = pd.read_parquet(p, filters=[("date", "<=", pd.Timestamp("2025-12-31"))])
        if "trees" not in t.columns:
            return {}
        vals.append(t["trees"].astype(float))
    s = pd.concat(vals)
    return {"trees_mean": float(s.mean()), "trees_min": float(s.min()), "trees_max": float(s.max()), "trees_source": "столбец trees рядов (деревьев на шаг и бумагу)"}


def version_row(h: int, v: dict) -> dict:
    lin = v["model"] in LINEAR and v.get("n_inputs") is not None
    raw = [p for p in v["series"] if "/KAL/" not in p]
    r = {"h": h, "model": v["model"], "version": v["series_id"], "role": v["role"], "kl": v["kl"], "recommended": bool(v["recommended"]),
         "m17_dev": v["numbers"].get("m17_dev"), "features": v.get("n_inputs"), "params": v["n_inputs"] if lin else NO_MODEL,
         "params_source": "n_inputs манифеста = число коэффициентов (подпись ряда)" if lin else "число листьев всех деревьев — файла модели нет",
         "trees_source": NO_MODEL, "depth": NO_MODEL, "leaves": NO_MODEL, "hyperparams": NO_MODEL, "seed_files": len(raw),
         "time_fit": NOT_MEASURED, "time_source": "нет записи времени на бумагу и горизонт"}
    if v["model"] != "HAR-J":
        r |= trees_of(v) or {}
    return r


def m17_dev(model: str, h: int) -> float | None:
    t = pd.read_csv(ROOT / "docs/otchety/gl3v/M17/M17_ALL.csv")
    x = t[(t["model"] == model) & (t["h"] == h) & (t["window"] == "dev")]["M17"]
    return float(x.iloc[0]) if len(x) else None


def nn_rows(h: int) -> list:
    tm = pd.read_csv(ROOT / "data/regen/gl3v/M7/M7_time.csv")
    gt = tm[tm["task"].str.startswith("GJR")]["sec_fit"].astype(float)
    out = [{"h": h, "model": "GJR-GARCH", "version": "M7-GJRZ", "role": "самостоятельная", "kl": "", "recommended": "", "m17_dev": m17_dev("gjrz", h),
            "features": None, "params": NO_MODEL, "params_source": "GJR(1,1,1): omega, alpha, gamma, beta (4) по `M7_time.csv`; сезонная часть основного ряда в метаданных не записана",
            "trees_source": "не применимо", "depth": "не применимо", "leaves": "не применимо", "hyperparams": NO_MODEL, "seed_files": 1,
            "time_fit": float(gt.median()), "time_source": "M7_time.csv: медиана sec_fit шага GJR (одна бумага, один год)"}]
    for arch, key in (("lstm", "LSTM"), ("gru", "GRU")):
        d = pd.read_parquet(S.ms.R / f"M7/M7-{key}-full_h{h}.parquet", columns=["date", "sec"], filters=[("date", "<=", pd.Timestamp("2025-12-31"))])
        out.append({"h": h, "model": key, "version": f"M7-{key}", "role": "самостоятельная", "kl": "", "recommended": "", "m17_dev": m17_dev(arch, h), "features": FC_N,
                    "params": rnn_params(arch), "params_source": f"архитектура M7: {LAYERS} слоя, ширина {HID}, {FC_N} признаков (аналитически)",
                    "trees_source": "не применимо", "depth": LAYERS, "leaves": "не применимо", "hyperparams": NO_MODEL, "seed_files": 3,
                    "time_fit": float(d["sec"].median()), "time_source": "столбец sec ряда: медиана шага (бумага × год, три зерна)"})
    return out


def pareto(rows: list, key: str) -> None:
    """Отметка границы Парето (меньше М17 dev и меньше `key` — лучше) внутри горизонта; не определена без обоих чисел."""
    col = "pareto_params" if key == "params" else "pareto_features"
    for r in rows:
        x, y = r.get("m17_dev"), r.get(key)
        if not isinstance(x, float) or not isinstance(y, (int, float)) or isinstance(y, bool):
            r[col] = "нет числа параметров" if key == "params" else "нет данных"
            continue
        dom = any(isinstance(o.get("m17_dev"), float) and isinstance(o.get(key), (int, float)) and o["h"] == r["h"] and o["m17_dev"] <= x and o[key] <= y
                  and (o["m17_dev"] < x or o[key] < y) for o in rows)
        r[col] = "нет" if dom else "да"


def build() -> str:
    rows = [version_row(h, v) for h in (1, 5, 22) for v in S.fix_versions(h)]
    rows += [r for h in (1, 5, 22) for r in nn_rows(h)]
    for k in ("params", "features"):
        pareto(rows, k)
    return to_text(rows, COLS)


def main(argv: list) -> int:
    return run(argv, OUT, build, "slozhnost", snap=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
