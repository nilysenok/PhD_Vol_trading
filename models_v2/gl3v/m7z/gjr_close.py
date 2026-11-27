"""Отчёт и проверка закрытия GJR (Ж-312 Р1-B): таблицы М17 / D1, устойчивость против HAR-J К0, DM — только чтение сохранённых рядов.

python3 -m models_v2.gl3v.m7z.gjr_close --write        # GJR_REPORT.md, GJR_ALL.csv, GJR_TICK.csv, GJR_DM.csv
python3 -m models_v2.gl3v.m7z.gjr_close --check        # пересобирает и сверяет с файлами и с GJR_FREEZE.json, ничего не пишет
python3 -m models_v2.gl3v.m7z.gjr_close --check-known  # известный ответ профиля, прогноза, проверок сходимости (синтетика)
Любой другой аргумент и запуск без аргумента — отказ (rc 2), ничего не пишется.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats

from . import gjr_close_fit as F
from . import gjr_close_run as R
from ..m7 import spec
from .gjr_close_known import check_known
from .gjr_close_tab import render

K0 = spec.ROOT / "data/regen/gl3v/T1/T1-FULL-K0_h{h}.parquet"
V2B = spec.ROOT / "moex_volatility/results/garch_10min_v2b/garch_10min_v2b_h{h}.parquet"
DOC = R.DOC
NAMES_TXT = {"main": "основная: прогноз вперёд + сезонность", "print": "как печатано (σ² баров дня t, свечи v2b)",
             "sig2t": "σ² баров дня t (M7, все бары)", "noirao": "как печатано, бар IRAO исключён из подгонки",
             "v2b_file": "печатный файл v2b (4 284 ключа)", "harj_k0": "HAR-J К0"}
WINDOWS = {"тест 2019": ("full", (2019,), ("main", "print", "sig2t", "noirao", "v2b_file", "harj_k0")),
           "dev 2017–2021": ("dev", tuple(range(2017, 2022)), ("main", "sig2t", "harj_k0")),
           "full 2017–2025": ("full", tuple(range(2017, 2026)), ("main", "print", "sig2t", "noirao", "harj_k0"))}
OUTS = ("GJR_REPORT.md", "GJR_ALL.csv", "GJR_TICK.csv", "GJR_DM.csv")


def _rd(path, rv: str, f: str) -> pd.DataFrame:
    d = pd.read_parquet(path).rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]]
    d["date"] = pd.to_datetime(d["date"])
    return d


def load_frames(scope: str, h: int) -> dict:
    out = {"main": _rd(R.OUT / f"M7-GJRZ-{scope}_h{h}.parquet", "y", "f"), "harj_k0": _rd(str(K0).format(h=h), "y", "f"),
           "v2b_file": evalq.from_saved(pd.read_parquet(str(V2B).format(h=h)))}
    now = pd.read_parquet(R.OUT / f"M7-GJRNOW-{scope}.parquet")
    now["date"] = pd.to_datetime(now["date"])
    out["sig2t"] = out["main"][["date", "ticker", "rv"]].merge(now[["date", "ticker", "f"]], on=["date", "ticker"], how="inner")
    if scope == "full":
        for k in ("print", "noirao"):
            out[k] = _rd(R.OUT / f"M7-GJRZD-{k}-full_h{h}.parquet", "y", "f")
    out["v2b_file"]["date"] = pd.to_datetime(out["v2b_file"]["date"])
    return out


def common_L(fr: dict, names: tuple, years: tuple):
    """Строки лет окна на общих ключах всех рядов (одна таблица потерь `align`) и счётчики ключей."""
    sel = {n: fr[n][fr[n]["date"].dt.year.isin(years)].set_index(["date", "ticker"]) for n in names}
    common = None
    for d in sel.values():
        common = d.index if common is None else common.intersection(d.index)
    L = evalq.align({n: d.loc[common].reset_index() for n, d in sel.items()})  # align исключает строки с RV <= 0 у всех рядов одинаково
    return L, {"n_main": len(sel["main"]), "n_k0": len(sel["harj_k0"]), "n_common": len(L)}


def window_rows(win: str, h: int):
    scope, years, names = WINDOWS[win]
    L, cnt = common_L(load_frames(scope, h), names, years)
    rb = m17.robust(L, list(names), years, base="harj_k0", tol=1e-9)
    d1 = evalq.d1(L, list(names), years)
    rows = []
    for n in names:
        r = rb[n]
        rows.append({"window": win, "h": h, "series": n, "n_keys": cnt["n_common"], "n_tickers": r["n_tickers"], "m17": r["m17"], "d1": float(d1[n]),
                     "median": r["median"], "min": r["min"], "min_ticker": r["min_ticker"], "max": r["max"], "max_ticker": r["max_ticker"],
                     "std": r["std"], "n_impr": r["n_impr"], "n_worse": r["n_worse"], "n_eq": r["n_eq"], "loto_min": r["loto"]["min"],
                     "loto_max": r["loto"]["max"], **{f"cr_{k}": v for k, v in r["crisis"].items()},
                     "n_main": cnt["n_main"], "n_k0": cnt["n_k0"]})
    tick = m17.per_ticker(L, list(names), years).reset_index().melt(id_vars="ticker", var_name="series", value_name="qlike")
    tick = tick.assign(window=win, h=h)
    d = stats.dm(L, "harj_k0", "main", h)
    dm = {"window": win, "h": h, "n": d["n"], "T": d["T"], "mean_diff_k0_minus_main": d["mean_diff"], "t_nw": d["nw"]["t"], "lag_nw": d["nw"]["lag"],
          "p1_nw": d["nw"]["p1"], "p2_nw": d["nw"]["p2"], "t_nw_auto": d["nw_auto"]["t"], "p1_nw_auto": d["nw_auto"]["p1"],
          "t_simple": d["simple"]["t"], "p1_simple": d["simple"]["p1"], "t_dk": d["dk"]["t"], "p1_dk": d["dk"]["p1"]}
    return rows, tick, dm


def build() -> dict:
    allr, tick, dm = [], [], []
    for win in WINDOWS:
        for h in spec.HORIZONS:
            r, t, d = window_rows(win, h)
            allr += r
            tick.append(t)
            dm.append(d)
    A, T, M = pd.DataFrame(allr), pd.concat(tick, ignore_index=True), pd.DataFrame(dm)
    steps = {s: pd.read_csv(R.OUT / f"M7-GJRZ-{s}_steps.csv") for s in ("dev", "full")}
    rep = pd.concat([_repro(h) for h in spec.HORIZONS], ignore_index=True)
    return {"all": A, "tick": T, "dm": M, "steps": steps, "repro": rep}


def _repro(h: int) -> pd.DataFrame:
    """«Как печатано» (шаг 2019) против печатного файла v2b: те же ключи, относительная разность прогнозов."""
    a = load_frames("full", h)
    p, v = a["print"][a["print"]["date"].dt.year == 2019], a["v2b_file"]
    m = p.merge(v, on=["date", "ticker"], how="inner", suffixes=("", "_v"))
    return pd.DataFrame([{"h": h, "n_print": len(p), "n_file": len(v), "n_common": len(m),
                          "max_rel": float(np.max(np.abs(m["f"] / m["f_v"] - 1.0)))}])


def outputs(res: dict) -> dict:
    csv = {"GJR_ALL.csv": res["all"], "GJR_TICK.csv": res["tick"], "GJR_DM.csv": res["dm"]}
    out = {k: v.to_csv(index=False, float_format="%.12g") for k, v in csv.items()}
    out["GJR_REPORT.md"] = render(res)
    return out


def cmd_write() -> int:
    for k, v in outputs(build()).items():
        (DOC / k).write_text(v, encoding="utf-8")
    print("записано:", ", ".join(OUTS))
    return 0


def _freeze_problems() -> list:
    if not R.FREEZE.exists():
        return ["нет GJR_FREEZE.json"]
    fz, bad = json.loads(R.FREEZE.read_text(encoding="utf-8")), []
    now = {f.name: R.sha_of([f]) for f in R.series_files()}
    bad += [f"ряд {k}: sha не совпал или файла нет" for k, v in fz["series"].items() if now.get(k) != v]
    bad += [f"новый ряд {k} вне заморозки" for k in now if k not in fz["series"]]
    bad += [f"код {k}: sha не совпал" for k, v in fz["code_files"].items() if R.sha_of([spec.ROOT / k]) != v]
    return bad


def cmd_check() -> int:
    want, bad = outputs(build()), []
    for k, v in want.items():
        p = DOC / k
        if not p.exists() or p.read_text(encoding="utf-8") != v:
            bad.append(f"{k}: не совпал с пересборкой из рядов")
    bad += _freeze_problems()
    print("OK: отчёт совпал с пересборкой, заморозка цела" if not bad else "ПРОВАЛ:\n" + "\n".join(bad))
    return 1 if bad else 0


def main(argv: list) -> int:
    if len(argv) == 1 and argv[0] == "--write":
        return cmd_write()
    if len(argv) == 1 and argv[0] == "--check":
        return cmd_check()
    if len(argv) == 1 and argv[0] == "--check-known":
        return check_known()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
