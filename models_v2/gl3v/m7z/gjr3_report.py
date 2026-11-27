"""Отчёт и проверка листа Р3-GJR (Ж-313 п. 2 и п. 5): таблицы, `GJR3_REPORT.md`, `GJR_IRAO.md`, рисунок, заморозка `GJR_FREEZE_R3.json`.

python3 -m models_v2.gl3v.m7z.gjr3_report --write         # CSV, оба .md, fig/GJR3_M17.png
python3 -m models_v2.gl3v.m7z.gjr3_report --check         # пересобирает из рядов и сверяет; ряды против заморозки; params_sha реестра; ничего не пишет
python3 -m models_v2.gl3v.m7z.gjr3_report --freeze REF    # GJR_FREEZE_R3.json на коммит REF (не перезаписывается)
python3 -m models_v2.gl3v.m7z.gjr3_report --check-known   # известные ответы (синтетика)
Красный `--check` — расхождение рядов, чисел или params_sha реестра; изменённый код и файлы не равны блобам коммита — предупреждение (толкование (14)).
Любой другой аргумент — отказ (rc 2), ничего не пишется.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr

from . import frz
from . import gjr3_data as GD
from . import gjr3_irao as IR
from . import gjr3_render as RN
from . import gjr3_run as RUN
from . import gjr3_tab as TB
from . import gjr_close_run as R
from ..m7 import spec

DOC = R.DOC
FREEZE = DOC / "GJR_FREEZE_R3.json"
ZAP = reestr.ROOT / "docs/otchety/gl3v/ZAPUSKI.csv"
FIG = DOC / "fig" / "GJR3_M17.png"
CSVS = {"GJR3_ROWS.csv": "rows", "GJR3_KEYS.csv": "keys", "GJR3_COMMON.csv": "common", "GJR3_STATS.csv": "stats", "GJR3_K2.csv": "k2", "GJR3_STEPS.csv": "steps",
        "GJR3_IRAO_SRC.csv": "src", "GJR3_IRAO_DEC.csv": "dec", "GJR3_IRAO_PARAMS.csv": "par"}


def runs() -> pd.DataFrame:
    """Журнал запусков листа (`task_id` начинается с R3GJR-): последняя строка каждой задачи по порядку записи."""
    with open(ZAP, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["task_id"].startswith("R3GJR-")]
    last = {r["task_id"]: r for r in rows}
    return pd.DataFrame(list(last.values()))


def build() -> dict:
    return {"rows": TB.rows_table(), "keys": TB.keys_table(), "common": TB.common_table(), "stats": TB.stats_table(RUN.n_own()), "k2": TB.k2_table(),
            "steps": TB.steps_table(), "src": IR.sources_table(), "dec": IR.decomposition(), "par": IR.params_by_step(), "eq": IR.forecast_equality()}


def outputs(T: dict) -> dict:
    out = {k: T[v].to_csv(index=False, float_format="%.10g") for k, v in CSVS.items()}
    out["GJR3_REPORT.md"] = RN.report(T, runs())
    out["GJR_IRAO.md"] = RN.irao(T)
    return out


def fig(T: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R_ = T["rows"]
    fg, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
    order = ["printed", "print", "noirao", "gjr_m7", "gjrz", "gjrd", "sym", "final"]  # один порядок и цвет на все окна
    w = 0.8 / len(order)
    for a, win in zip(ax, GD.WINDOWS):
        g = R_[R_["window"] == win]
        for i, s in enumerate(order):
            v = g[g["series"] == s].sort_values("h")
            if len(v):
                a.bar(np.arange(3) + i * w, v["m17"], w, label=GD.LABEL[s][:34], color=f"C{i}")
        a.set_xticks(np.arange(3) + 0.4 - w / 2, [f"h={h}" for h in spec.HORIZONS])
        a.set_title(win)
        a.set_ylabel("М17 (QLIKE)")
    hs = {}
    for a in ax:
        for h_, l_ in zip(*a.get_legend_handles_labels()):
            hs.setdefault(l_, h_)
    ax[0].legend(hs.values(), hs.keys(), fontsize=6, loc="upper left")
    fg.suptitle("GJR-GARCH: печать, воспроизведение, исправленные строки и HAR-J FINAL (М17)")
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fg.savefig(FIG, dpi=110, metadata={"Software": None})
    plt.close(fg)


def cmd_write() -> int:
    T = build()
    for k, v in outputs(T).items():
        (DOC / k).write_text(v, encoding="utf-8")
    fig(T)
    print("записано:", ", ".join(outputs(T)), "+ fig/GJR3_M17.png")
    return 0


def series_now() -> dict:
    fs = sorted(spec.OUT.glob("M7-GJR3-SYM-*")) + [RUN.K2_CSV]
    return {frz.rel(f): frz.sha_of(f) for f in fs}


def inputs_now() -> dict:
    fs = [p for s in ("dev", "full") for p in GD.paths_of(s)] + [GD.ROOT / f"data/regen/gl3v/T1/T1-FULL-FINAL_h{h}.parquet" for h in spec.HORIZONS]
    fs += [Path(str(GD.V2B).format(h=h)) for h in spec.HORIZONS]
    for k in ("t2", "t3"):
        for h in spec.HORIZONS:
            fs += GD._ser(k).load(h)[1]
    return {frz.rel(f): frz.sha_of(f) for f in sorted(set(fs))}


def registry_problems() -> tuple:
    """params_sha строк `M7r3.*` = текущему (карточка не правилась после регистрации) — красное; code_sha — предупреждение; своя запись результата на каждую пару."""
    red, warn, rows = [], [], reestr.read()
    for kind, d in RUN.IDS.items():
        for scope, sid in d.items():
            reg = [r for r in rows if r["kind"] == "reg" and r["id"] == sid]
            res = [r for r in rows if r["kind"] == "res" and r["id"] == sid]
            if {r["h"] for r in reg} != {str(h) for h in spec.HORIZONS} or {r["h"] for r in res} != {str(h) for h in spec.HORIZONS}:
                red.append(f"{sid}: нет регистрации или результата на все h")
            if any(r["params_sha"] != RUN.params_sha(kind, scope) for r in reg):
                red.append(f"{sid}: params_sha реестра != текущему (карточка GJR3_CARD.md правилась после регистрации)")
            if any(r["code_sha"] != RUN.calc_sha() for r in reg):
                warn.append(f"{sid}: code_sha реестра != sha кода счёта сейчас")
    return red, warn


def cmd_check() -> int:
    bad = []
    for k, v in outputs(build()).items():
        p = DOC / k
        if not p.exists() or p.read_text(encoding="utf-8") != v:
            bad.append(f"{k}: не совпал с пересборкой из рядов")
    if not FIG.exists() or FIG.stat().st_size < 5000:
        bad.append("fig/GJR3_M17.png: нет файла")
    fz = frz.load(FREEZE)
    red, warn = frz.verify(fz, series_now(), inputs_now()) if fz else (["нет GJR_FREEZE_R3.json"], [])
    rr, rw = registry_problems()
    return frz.report(bad + red + rr, warn + rw, "OK: отчёты совпали с пересборкой, ряды заморожены, params_sha реестра совпал")


def cmd_freeze(ref: str) -> int:
    import arch
    import numpy
    code = R.closure([Path(__file__)])
    extra = {"calc_sha": RUN.calc_sha(), "card_sha": R.sha_of([RUN.CARD]), "arch": arch.__version__, "numpy": numpy.__version__,
             "ids": sorted(i for d in RUN.IDS.values() for i in d.values())}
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
        from .gjr3_known import check_known
        return check_known()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
