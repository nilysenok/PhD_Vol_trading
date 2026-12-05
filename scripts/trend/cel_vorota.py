"""Т-004, Л19: команда открытия ворот (`cel.py --vorota <S3> <S4>`). НЕ запускалась на данных в Л19 — только на синтетике (tests/test_trend_cel.py).

Условия: пара есть в `cel/propuska.csv` (строку вписывает дирижёр после независимой проверки); пары нет в `cel/vorota.csv` (один раз на пару).
Счёт: 03.01.2022 … 03.02.2026 (история до 2022 — только прогрев индикаторов), оба исполнения, ставка — ряд диссертации (`kr_diss`).
Результат — строка в `cel/vorota.csv` (только дописывание) и позиции в `cel/vorota/<№>/<имя>.parquet`. Любая пара точек кругов 1–5 (Л23: круг 5 — `cel_run5.wides5`); для точек кругов 3–5 с весами 1/N
справочно просадка портфеля `dd_port` — в `cel/vorota_dop.csv` (формат `vorota.csv` и его строки не меняются).
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run3 as R3  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run5 as R5  # noqa: E402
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


# Сколько первых строк `vorota.csv` (только имена пар) уже были открыты, когда назывались варианты круга k: документы кругов не должны меняться от более поздних открытий
# (иначе `--check` краснеет после каждого открытия). Круг 2 назван до открытий, круг 3 — после открытий 1–2, круг 4 — после открытий 1–4, круг 5 — после открытий 1–7.
OPENED_BEFORE = {2: 0, 3: 2, 4: 4, 5: 7}


def opened_pairs(krug, path=VOROTA):
    """Имена пар (S3, S4), открытых до названия вариантов круга `krug`; значения открытий не читаются."""
    return [(r["s3"], r["s4"]) for r in read_rows(path)[:OPENED_BEFORE[krug]]]


def check_pass(s3, s4, path=PROPUSK):
    """Пропуск: строка пары с заполненными `data` и `proveril`. Нет файла или строки — отказ."""
    ok = [r for r in read_rows(path) if r.get("s3") == s3 and r.get("s4") == s4 and r.get("data", "").strip() and r.get("proveril", "").strip()]
    if not ok:
        raise SystemExit(f"отказ: пары ({s3}, {s4}) нет в {path} (строку data,s3,s4,proveril вписывает дирижёр после проверки)")


def check_not_opened(s3, s4, path=VOROTA):
    if any(r["s3"] == s3 and r["s4"] == s4 for r in read_rows(path)):
        raise SystemExit(f"отказ: пара ({s3}, {s4}) уже открывалась (см. {path}); повторное открытие запрещено")


def check_names(s3, s4):
    g = G5.all_by_name5()                                                 # точки кругов 1–5
    if s3 not in g or g[s3].strat != "S3" or s4 not in g or g[s4].strat != "S4":
        raise SystemExit(f"отказ: {s3!r} не точка S3 кругов 1–5 или {s4!r} не точка S4 кругов 1–5")
    return g[s3], g[s4]


def needs_m10(*pts):
    return any(getattr(p, "tf", "") == "M10" for p in pts)


def eval_pair(mk, kr, p3, p4, outdir=None, gfile=SEL.GFILE):
    """Показатели двух точек на воротах. Возвращает словарь {strat: показатели} и мера пары (доля). Точка G берёт параметры по бумагам из сохранённого файла выбора
    (сделанного на разработке); отбор бумаг семейства E на воротах идёт по тем же правилам «только прошлое». mk — рынок кругов 1–2, либо {"old": рынок, "dh": рынок на барах
    из часовых} — тогда точки круга 3 считаются на втором, точки кругов 1–2 на первом (их числа не меняются)."""
    win = {"full": WIN}
    res = {}
    gch = SEL.load_g(gfile) if any(getattr(p, "kind", "") == "g" for p in (p3, p4)) else None
    for pt in (p3, p4):
        wc, wn = R5.wides5(mk[("dh" if R3.uses_dh(pt) else "old")] if isinstance(mk, dict) else mk, pt, gch)
        r = R.eval_wides(wc, wn, kr, pt.strat, win={"full": WIN})
        if R4.is_nw(pt):                                                 # веса 1/N кругов 3–4: справочно просадка портфеля (в `vorota.csv` не идёт — `vorota_dop.csv`)
            r["dd_port"] = R4.port_dd(wc, WIN)
        res[pt.strat] = r
        if outdir is not None:
            R.save_series(Path(outdir) / f"{pt.name}.parquet", wc, wn, WIN)
    return res, max(res["S3"]["mera"], res["S4"]["mera"])


def load_gate_market(p3, p4, loader, loader3):
    """Рынок(ки) для открытия: кругов 1–2 (loader, с M10 при необходимости) и/или круга 3 (loader3 — дневные бары из часовых, ставка — фактическая ключевая на дату);
    нужные — только те, что требуют точки пары. Вызывается внутри `D.gate()`."""
    old = [p for p in (p3, p4) if not R3.uses_dh(p)]
    mk = {}
    if old:
        mk["old"] = loader("vorota", m10=True) if needs_m10(*old) else loader("vorota")
    if len(old) < 2:
        mk["dh"] = loader3("vorota")
    return mk["old"] if len(mk) == 1 and "old" in mk else mk


def open_pair(s3, s4, propusk=PROPUSK, vorota=VOROTA, outroot=None, loader=D.load_market, kr=None, now=None, gfile=SEL.GFILE, loader3=D3.load_market3):
    """Открытие ворот для пары (точки кругов 1–3). Порядок: имена → пропуск → «не открывалась» → загрузка данных до 03.02.2026 (внутри gate) → счёт → запись."""
    p3, p4 = check_names(s3, s4)
    check_pass(s3, s4, propusk)
    check_not_opened(s3, s4, vorota)
    if kr is None:
        import chest_lib as C
        kr = C.kr_diss()
    num = len(read_rows(vorota)) + 1
    outdir = (Path(outroot) if outroot is not None else Path(vorota).parent / "vorota") / str(num)
    with D.gate():
        mk = load_gate_market(p3, p4, loader, loader3)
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
    return {**row, **write_dop(vp.parent / DOP_NAME, row, res)}


DOP_NAME = "vorota_dop.csv"
DOP_COLS = ["num", "time", "s3", "s4", "S3_dd_port", "S4_dd_port"]


def write_dop(path, row, res):
    """Просадка портфеля (справочно) для точек с весами 1/N кругов 3–4 — отдельный файл рядом с `vorota.csv` (его формат и строки не меняются; только дописывание).
    Нет таких точек в паре — файл не трогается. Возвращает {S3_dd_port, S4_dd_port} (пусто — нет)."""
    dd = {f"{s}_dd_port": res[s]["dd_port"] for s in ("S3", "S4") if "dd_port" in res[s]}
    if not dd:
        return {}
    path = Path(path)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DOP_COLS)
        if new:
            w.writeheader()
        w.writerow({"num": row["num"], "time": row["time"], "s3": row["s3"], "s4": row["s4"], **dd})
    return dd
