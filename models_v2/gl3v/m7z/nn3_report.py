"""Отчёт и проверка листа Р3-NN (Ж-313 п. 5): таблицы, `NN3_REPORT.md`, рисунок, заморозка `NN_FREEZE_R3.json`.

python3 -m models_v2.gl3v.m7z.nn3_report --write         # CSV, NN3_REPORT.md, fig/NN3_M17.png
python3 -m models_v2.gl3v.m7z.nn3_report --check         # пересобирает из рядов и сверяет; ряды против заморозки; params_sha реестра; ничего не пишет
python3 -m models_v2.gl3v.m7z.nn3_report --freeze REF    # NN_FREEZE_R3.json на коммит REF (не перезаписывается)
python3 -m models_v2.gl3v.m7z.nn3_report --check-known   # известные ответы (синтетика)
Красный `--check` — расхождение рядов, чисел или params_sha реестра; изменённый код и файлы не равны блобам коммита — предупреждение (толкование (14)).
Любой другой аргумент — отказ (rc 2), ничего не пишется.
"""
from __future__ import annotations

import csv
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr

from . import frz
from . import nn3_k2 as K2
from . import nn3_render as RN
from . import nn3_repro as RP
from . import nn3_tab as TB
from . import nn3_train as TR
from ..m7 import spec

DOC = TR.R.DOC
FREEZE = DOC / "NN_FREEZE_R3.json"
FIG = DOC / "fig" / "NN3_M17.png"
ZAP = reestr.ROOT / "docs/otchety/gl3v/ZAPUSKI.csv"
CSVS = {"NN3_ROWS.csv": "rows", "NN3_PAIR.csv": "pair", "NN3_COMP.csv": "comp", "NN3_KEYS.csv": "keys", "NN3_STATS.csv": "stats", "NN3_K2.csv": "k2",
        "NN3_KAL.csv": "kal", "NN3_ACCEPT.csv": "accept"}


def n_own() -> int:
    """N программы по своему ключу: пары реестра до последней регистрации СВОИХ id (NN, не любых `M7r3.*`: класс № 178) + прежние."""
    mine = {i for d in TR.IDS.values() for i in d.values()} | {i for d in K2.IDS.values() for i in d.values()}
    rows, last = reestr.read(), -1
    for i, r in enumerate(rows):
        if r["kind"] == "reg" and r["id"] in mine:
            last = i
    if last < 0:
        raise SystemExit("нет регистрации своих id NN3")
    pairs = {(r["id"], r.get("h")) for r in rows[:last + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    return len(pairs) + reestr.n_prior()


def runs() -> pd.DataFrame:
    with open(ZAP, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["task_id"].startswith("R3NN-")]
    return pd.DataFrame(list({r["task_id"]: r for r in rows}.values()))


def build() -> dict:
    rows = TB.rows_table()
    return {"rows": rows, "pair": TB.pair_table(rows), "comp": TB.comp_table(), "keys": TB.keys_table(), "stats": TB.stats_table(n_own()),
            "k2": TB.k2_table(pd.read_csv(K2.K2_CSV)), "kal": TB.kal_table(), "accept": TB.accept_table(), "cache": pd.read_csv(RP.CSV)}


def outputs(T: dict) -> dict:
    out = {k: T[v].to_csv(index=False, float_format="%.10g") for k, v in CSVS.items()}
    out["NN3_REPORT.md"] = RN.report(T, runs())
    return out


def fig(T: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R_ = T["rows"]
    fg, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    w = 0.8 / len(TB.SER)
    for a, win in zip(ax, TB.WINDOWS):
        g = R_[R_["window"] == win]
        for i, s in enumerate(TB.SER):
            v = g[g["series"] == s].sort_values("h")
            a.bar(np.arange(3) + i * w, v["m17"], w, label=TB.LABEL[s], color=f"C{i}")
        a.set_xticks(np.arange(3) + 0.4 - w / 2, [f"h={h}" for h in spec.HORIZONS])
        a.set_title(win)
        a.set_ylabel("М17 (QLIKE)")
    ax[0].legend(fontsize=7, loc="upper left")
    fg.suptitle("LSTM и GRU: основной (2×64) и простой (2×32) варианты, HAR-J FINAL (М17)")
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fg.savefig(FIG, dpi=110, metadata={"Software": None})
    plt.close(fg)


def cmd_write() -> int:
    T = build()
    for k, v in outputs(T).items():
        (DOC / k).write_text(v, encoding="utf-8")
    fig(T)
    print("записано:", ", ".join(outputs(T)), "+ fig/NN3_M17.png")
    return 0


def series_now() -> dict:
    fs = sorted(spec.OUT.glob("M7-NN3-*")) + [K2.K2_CSV]
    return {frz.rel(f): frz.sha_of(f) for f in fs}


def inputs_now() -> dict:
    fs = [spec.OUT / f"M7-{a}-{s}_h{h}.parquet" for a in ("LSTM", "GRU") for s in ("dev", "full") for h in spec.HORIZONS]
    fs += [spec.ROOT / f"data/regen/gl3v/T1/T1-FULL-FINAL_h{h}.parquet" for h in spec.HORIZONS] + [RP.CSV, TB.KAL]
    return {frz.rel(f): frz.sha_of(f) for f in sorted(set(fs))}


def registry_problems() -> tuple:
    """params_sha строк `M7r3.*` = текущему — красное; code_sha — предупреждение; результат записан на каждую пару."""
    red, warn, rows = [], [], reestr.read()
    items = [(sid, TR.params_sha(a, s), TR.calc_sha()) for a, d in TR.IDS.items() for s, sid in d.items()]
    items += [(sid, K2.params_sha(m, s), K2.calc_sha()) for m, d in K2.IDS.items() for s, sid in d.items()]
    for sid, psha, csha in items:
        reg = [r for r in rows if r["kind"] == "reg" and r["id"] == sid]
        res = [r for r in rows if r["kind"] == "res" and r["id"] == sid]
        if {r["h"] for r in reg} != {str(h) for h in spec.HORIZONS} or {r["h"] for r in res} != {str(h) for h in spec.HORIZONS}:
            red.append(f"{sid}: нет регистрации или результата на все h")
        if any(r["params_sha"] != psha for r in reg):
            red.append(f"{sid}: params_sha реестра != текущему (карточка NN3_CARD.md правилась после регистрации)")
        if any(r["code_sha"] != csha for r in reg):
            warn.append(f"{sid}: code_sha реестра != sha кода счёта сейчас")
    return red, warn


def cmd_check() -> int:
    bad = []
    for k, v in outputs(build()).items():
        p = DOC / k
        if not p.exists() or p.read_text(encoding="utf-8") != v:
            bad.append(f"{k}: не совпал с пересборкой из рядов")
    if not FIG.exists() or FIG.stat().st_size < 5000:
        bad.append("fig/NN3_M17.png: нет файла")
    fz = frz.load(FREEZE)
    red, warn = frz.verify(fz, series_now(), inputs_now()) if fz else (["нет NN_FREEZE_R3.json"], [])
    rr, rw = registry_problems()
    return frz.report(bad + red + rr, warn + rw, "OK: отчёты совпали с пересборкой, ряды заморожены, params_sha реестра совпал")


def cmd_freeze(ref: str) -> int:
    import torch
    code = TR.R.closure([TR.HERE.parent / "nn3_report.py", TR.HERE.parent / "nn3_repro.py"])
    extra = {"calc_sha_train": TR.calc_sha(), "calc_sha_k2": K2.calc_sha(), "card_sha": TR.R.file_sha(TR.CARD), "torch": torch.__version__, "numpy": np.__version__,
             "ids": sorted([i for d in TR.IDS.values() for i in d.values()] + [i for d in K2.IDS.values() for i in d.values()])}
    frz.write(FREEZE, frz.build(ref, code, series_now(), inputs_now(), extra))
    print("записано:", FREEZE.name)
    return 0


def main(argv: list) -> int:
    if len(argv) == 1 and argv[0] == "--write":
        return cmd_write()
    if len(argv) == 1 and argv[0] == "--check":
        return cmd_check()
    if len(argv) == 2 and argv[0] == "--freeze":
        return cmd_freeze(argv[1])
    if len(argv) == 1 and argv[0] == "--check-known":
        from .nn3_known import check_known
        return check_known()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
