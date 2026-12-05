"""Т-004, Л19: команда открытия ворот (`cel.py --vorota <S3> <S4>`). НЕ запускалась на данных в Л19 — только на синтетике (tests/test_trend_cel.py).

Условия: пара есть в `cel/propuska.csv` (строку вписывает дирижёр после независимой проверки); пары нет в `cel/vorota.csv` (один раз на пару).
Счёт: 03.01.2022 … 03.02.2026 (история до 2022 — только прогрев индикаторов), оба исполнения, ставка — ряд диссертации (`kr_diss`).
Результат — строка в `cel/vorota.csv` (только дописывание) и позиции в `cel/vorota/<№>/<имя>.parquet`.
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_sel as SEL  # noqa: E402

PROPUSK = R.CEL / "propuska.csv"
VOROTA = R.CEL / "vorota.csv"
PROPUSK_COLS = ["data", "s3", "s4", "proveril"]
WIN = (pd.Timestamp("2022-01-03"), D.LAST["vorota"])
PARTS = ["sharpe", "ret", "expo", "tpy", "dd", "wr", "sharpe_next", "ret_next", "lag_sharpe", "lag_ret", "lag_dd", "lag_wr", "mera"]
VCOLS = ["num", "time", "s3", "s4"] + [f"{s}_{k}" for s in ("S3", "S4") for k in PARTS] + ["mera_pair", "planka"]


def read_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_pass(s3, s4, path=PROPUSK):
    """Пропуск: строка пары с заполненными `data` и `proveril`. Нет файла или строки — отказ."""
    ok = [r for r in read_rows(path) if r.get("s3") == s3 and r.get("s4") == s4 and r.get("data", "").strip() and r.get("proveril", "").strip()]
    if not ok:
        raise SystemExit(f"отказ: пары ({s3}, {s4}) нет в {path} (строку data,s3,s4,proveril вписывает дирижёр после проверки)")


def check_not_opened(s3, s4, path=VOROTA):
    if any(r["s3"] == s3 and r["s4"] == s4 for r in read_rows(path)):
        raise SystemExit(f"отказ: пара ({s3}, {s4}) уже открывалась (см. {path}); повторное открытие запрещено")


def check_names(s3, s4):
    g = G2.all_by_name()                                                  # точки кругов 1–2
    if s3 not in g or g[s3].strat != "S3" or s4 not in g or g[s4].strat != "S4":
        raise SystemExit(f"отказ: {s3!r} не точка S3 кругов 1–2 или {s4!r} не точка S4 кругов 1–2")
    return g[s3], g[s4]


def needs_m10(*pts):
    return any(getattr(p, "tf", "") == "M10" for p in pts)


def eval_pair(mk, kr, p3, p4, outdir=None, gfile=SEL.GFILE):
    """Показатели двух точек на воротах. Возвращает словарь {strat: показатели} и мера пары (доля). Точка G берёт параметры по бумагам из сохранённого файла выбора
    (сделанного на разработке); отбор бумаг семейства E на воротах идёт по тем же правилам «только прошлое»."""
    win = {"full": WIN}
    res = {}
    gch = SEL.load_g(gfile) if any(getattr(p, "kind", "") == "g" for p in (p3, p4)) else None
    for pt in (p3, p4):
        wc, wn = R2.wides2(mk, pt, gch)
        r = R.eval_wides(wc, wn, kr, pt.strat, win={"full": WIN})
        res[pt.strat] = r
        if outdir is not None:
            R.save_series(Path(outdir) / f"{pt.name}.parquet", wc, wn, WIN)
    return res, max(res["S3"]["mera"], res["S4"]["mera"])


def open_pair(s3, s4, propusk=PROPUSK, vorota=VOROTA, outroot=None, loader=D.load_market, kr=None, now=None, gfile=SEL.GFILE):
    """Открытие ворот для пары. Порядок: имена → пропуск → «не открывалась» → загрузка данных до 03.02.2026 (внутри gate) → счёт → запись."""
    p3, p4 = check_names(s3, s4)
    check_pass(s3, s4, propusk)
    check_not_opened(s3, s4, vorota)
    if kr is None:
        import chest_lib as C
        kr = C.kr_diss()
    num = len(read_rows(vorota)) + 1
    outdir = (Path(outroot) if outroot is not None else Path(vorota).parent / "vorota") / str(num)
    with D.gate():
        mk = loader("vorota", m10=True) if needs_m10(p3, p4) else loader("vorota")
    res, mp = eval_pair(mk, kr, p3, p4, outdir, gfile)
    row = {"num": num, "time": (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"), "s3": s3, "s4": s4,
           **{f"{s}_{k}": res[s][k] for s in ("S3", "S4") for k in PARTS}, "mera_pair": mp, "planka": M.planka(mp, res["S3"]["sharpe"], res["S4"]["sharpe"])}
    vp = Path(vorota)
    vp.parent.mkdir(parents=True, exist_ok=True)
    new = not vp.exists()
    with open(vp, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=VCOLS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
