"""Т-004, Л19: команда открытия ворот (`cel.py --vorota <S3> <S4>`). НЕ запускалась на данных в Л19 — только на синтетике (tests/test_trend_cel.py).

Условия: пара есть в `cel/propuska.csv` (строку вписывает дирижёр после независимой проверки); пары нет в `cel/vorota.csv` (один раз на пару).
Счёт: 03.01.2022 … 03.02.2026 (история до 2022 — только прогрев индикаторов), оба исполнения, ставка — ряд диссертации (`kr_diss`).
Результат — строка в `cel/vorota.csv` (только дописывание) и позиции в `cel/vorota/<№>/<имя>.parquet`. Любая пара точек кругов 1–7 (Л23: круг 5 — `cel_run5.wides5`; Л25: круг 7 — `cel_run7.wides7`; круги 9–10 — `cel_run10.wides10`); для точек кругов 3–7 с весами 1/N
справочно просадка портфеля `dd_port` — в `cel/vorota_dop.csv` (формат `vorota.csv` и его строки не меняются).
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_bd as BD  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_grid8 as G8  # noqa: E402
import cel_dannye13 as D13  # noqa: E402
import cel_grid45 as G45  # noqa: E402
import cel_grid46 as G46  # noqa: E402
import cel_grid47 as G47  # noqa: E402
import cel_grid48 as G48  # noqa: E402
import cel_grid49 as G49  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_kal as KAL  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run3 as R3  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_sel as SEL  # noqa: E402
import cel_wrt as W  # noqa: E402

_STANDARD_LOADER, _STANDARD_LOADER3 = D.load_market, D3.load_market3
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
OPENED_BEFORE = {2: 0, 3: 2, 4: 4, 5: 7, 6: 10, 7: 13, 8: 17, 9: 24, 10: 29, 11: 47, 12: 54, 13: 61, 14: 66, 15: 74, 16: 80, 17: 82, 18: 86, 19: 92, 20: 96, 21: 96, 22: 96, 23: 99, 24: 102, 25: 107, 26: 111, 27: 114, 28: 114, 29: 116, 30: 116, 31: 119, 32: 120, 33: 120, 34: 120, 35: 120, 36: 120, 37: 120, 38: 121, 39: 121, 40: 121, 41: 121, 42: 121, 43: 121, 44: 122, 45: 123, 46: 126, 47: 127, 48: 127, 49: 129}   # круг 6 назван после открытий 1–10 (плюс три пары круга 5, названные в коде круга 6: `cel_doc6.OPEN5`);
#                                                                          круг 7 — после открытий 1–13 (плюс две пары круга 6, названные в коде круга 7: `cel_doc7.OPEN6`);
#                                                                          круг 8 — после открытий 1–17 (плюс пара круга 7, названная в коде круга 8: `cel_doc8.OPEN7`)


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
    g = G49.all_by_name49()                                               # точки кругов 1–37 (и двойники `exd` точек кругов 11–37)
    if s3 not in g or g[s3].strat != "S3" or s4 not in g or g[s4].strat != "S4":
        raise SystemExit(f"отказ: {s3!r} не точка S3 кругов 1–37 или {s4!r} не точка S4 кругов 1–37")
    return g[s3], g[s4]


def dop_point(pt):
    """Точка, для которой в `vorota_dop.csv` пишутся dd_port и исправленные числа: веса 1/N (круги 3–7) и любая точка круга 8 (Л28: без отбора доля прибыльных дней тоже может отличаться)."""
    return R4.is_nw(pt) or isinstance(pt, G8.P8)


def needs_m10(*pts):
    return any(getattr(p, "tf", "") == "M10" for p in pts)


def make_bundle(mk, *pts, bundle_factory=None):
    """Рынки круга 9 (дивиденды режима ворот читаются здесь — вызывать только внутри `D.gate()`); None — в паре нет точек круга 9."""
    if not any(isinstance(p, G9.P9) for p in pts):
        return None
    base = mk["dh"] if isinstance(mk, dict) else mk
    if any(x[0] == "st" for p in pts for x in getattr(p, "fl", ())):                  # Л41: Supertrend индекса (`mxSTp`) — дневные high, low IMOEX режима ворот читаются здесь же, внутри `D.gate()`
        D13.attach_idx_hl(base, "vorota")
    needs43 = any(getattr(p, "q43_kind", "") == "tr" for p in pts)
    if needs43 and base.rate is None:
        raise ValueError("reference43 requires loader-provided rate; no production fallback")
    bundle = (R9.Bundle if bundle_factory is None else bundle_factory)(base, "vorota")
    if needs43:
        from cel_ref43 import prepare_reference
        prepare_reference(bundle, base.rate)
    return bundle


def eval_pair(mk, kr, p3, p4, outdir=None, gfile=SEL.GFILE, bundle=None):
    """Показатели двух точек на воротах. Возвращает словарь {strat: показатели} и мера пары (доля). Точка G берёт параметры по бумагам из сохранённого файла выбора
    (сделанного на разработке); отбор бумаг семейства E на воротах идёт по тем же правилам «только прошлое». mk — рынок кругов 1–2, либо {"old": рынок, "dh": рынок на барах
    из часовых} — тогда точки круга 3 считаются на втором, точки кругов 1–2 на первом (их числа не меняются). bundle — рынки круга 9 с дивидендами ворот (`make_bundle`)."""
    win = {"full": WIN}
    res = {}
    gch = SEL.load_g(gfile) if any(getattr(p, "kind", "") == "g" for p in (p3, p4)) else None
    for pt in (p3, p4):
        wc, wn = R13.wides13(bundle, pt, None) if isinstance(pt, G9.P9) else R8.wides8(mk[("dh" if R3.uses_dh(pt) else "old")] if isinstance(mk, dict) else mk, pt, gch)
        r = R.eval_wides(wc, wn, kr, pt.strat, win={"full": WIN})
        if dop_point(pt):                                                # веса 1/N кругов 3–8 и точки круга 8: справочно просадка портфеля (в `vorota.csv` не идёт — `vorota_dop.csv`)
            r["dd_port"] = R4.port_dd(wc, WIN)
        res[pt.strat] = r
        if outdir is not None:
            R.save_series(Path(outdir) / f"{pt.name}.parquet", wc, wn, WIN)
            BD.save_extra(bundle, pt, wc, wn, outdir, WIN)                    # Л31а: у точки с дивидендами в том же проходе — ряд зачислений и ряд основы без дивидендов
    return res, max(res["S3"]["mera"], res["S4"]["mera"])


def load_gate_market(p3, p4, loader, loader3):
    """Рынок(ки) для открытия: кругов 1–2 (loader, с M10 при необходимости) и/или круга 3 (loader3 — дневные бары из часовых, ставка — фактическая ключевая на дату);
    нужные — только те, что требуют точки пары. Вызывается внутри `D.gate()`."""
    old = [p for p in (p3, p4) if not R3.uses_dh(p)]
    mk = {}
    if old:
        mk["old"] = loader("vorota", m10=True) if needs_m10(*old) else loader("vorota")
    if len(old) < 2:
        # Only the new gap phase needs the actual bounded H1 membership.
        # An explicitly injected synthetic loader remains under the caller's control.
        if any(getattr(p, "q40_kind", "") == "gap" for p in (p3, p4)) and loader3 is D3.load_market3:
            from cel_dannye40 import load_market40
            mk["dh"] = load_market40("vorota")
        else:
            mk["dh"] = loader3("vorota")
    return mk["old"] if len(mk) == 1 and "old" in mk else mk


def open_pair(s3, s4, propusk=PROPUSK, vorota=VOROTA, outroot=None, loader=_STANDARD_LOADER, kr=None, now=None, gfile=SEL.GFILE, loader3=_STANDARD_LOADER3, bundle_factory=None):
    """Открытие ворот для пары (точки кругов 1–3). Порядок: имена → пропуск → «не открывалась» → загрузка данных до 03.02.2026 (внутри gate) → счёт → запись."""
    p3, p4 = check_names(s3, s4)
    check_pass(s3, s4, propusk)
    check_not_opened(s3, s4, vorota)
    needs43 = any(getattr(p, "q43_kind", "") == "tr" for p in (p3, p4))
    if needs43 and bundle_factory is None and (loader is not _STANDARD_LOADER or loader3 is not _STANDARD_LOADER3):
        raise ValueError("reference43 custom loader requires explicit bundle_factory before production IO")
    if kr is None:
        import chest_lib as C
        kr = C.kr_diss()
    num = len(read_rows(vorota)) + 1
    outdir = (Path(outroot) if outroot is not None else Path(vorota).parent / "vorota") / str(num)
    with D.gate():
        mk = load_gate_market(p3, p4, loader, loader3)
        bundle = make_bundle(mk, p3, p4) if bundle_factory is None else make_bundle(mk, p3, p4, bundle_factory=bundle_factory)
    res, mp = eval_pair(mk, kr, p3, p4, outdir, gfile, bundle)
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
    dd = write_dop(vp.parent / DOP_NAME, row, res)
    if dop_point(p3) or dop_point(p4):                                   # Л24: у пар с отбором бумаг (веса 1/N) и у точек круга 8 рядом — исправленная доля прибыльных дней и планка (иначе wr_t = wr, файл не создаётся)
        backfill_dop(vp, vp.parent / DOP_NAME, outdir.parent)
    KAL.backfill_k(vp, vp.parent / KAL.NAME, outdir.parent, kr)          # Л29 (Т-006): три строки пары в `vorota_k.csv` (из только что сохранённых рядов; бары не читаются)
    BD.backfill_bd(vp, vp.parent / BD.NAME, outdir.parent, kr)           # Л31а: у пары с дивидендами — три строки «без дивидендов» в `vorota_bd.csv` (из сохранённых рядов основ)
    return {**row, **dd}


DOP_NAME = "vorota_dop.csv"
DOP_COLS = ["num", "time", "s3", "s4", "S3_dd_port", "S4_dd_port"]
DOP_WRT = ["S3_wr_t", "S4_wr_t", "S3_lag_wr_t", "S4_lag_wr_t", "S3_mera_t", "S4_mera_t", "mera_pair_t", "planka_t"]


def read_dop(path):
    """(заголовок, строки) файла `vorota_dop.csv`; нет файла — (DOP_COLS + DOP_WRT, [])."""
    p = Path(path)
    if not p.exists():
        return DOP_COLS + DOP_WRT, []
    with open(p, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames), list(rd)


def wrt_of_opening(row, series_dir):
    """Исправленные числа открытия (строка `vorota.csv`) по СОХРАНЁННЫМ рядам позиций открытой пары `vorota/<№>/<имя>.parquet` (бары ворот не читаются): wr_t, lag_wr_t, mera_t каждой стратегии,
    мера пары и планка по исправленной мере (Шарп — из строки открытия). Прежний wr обязан воспроизвестись по ряду (иначе отказ)."""
    out = {}
    for s in ("S3", "S4"):
        wc, _ = R.load_series(Path(series_dir) / f"{row[s.lower()]}.parquet")
        wr_old, wrt = W.wr_pair(wc, M.rows_of(wc, *WIN))
        if abs(wr_old - float(row[f"{s}_wr"])) > 1e-6:
            raise SystemExit(f"vorota_dop: {row[s.lower()]} не воспроизводит wr открытия {row['num']} ({wr_old} != {row[f'{s}_wr']})")
        lw = W.lag_wr_t(s, wrt)
        out.update({f"{s}_wr_t": wrt, f"{s}_lag_wr_t": lw, f"{s}_mera_t": W.mera_t(float(row[f"{s}_lag_sharpe"]), float(row[f"{s}_lag_ret"]), float(row[f"{s}_lag_dd"]), lw)})
    out["mera_pair_t"] = max(out["S3_mera_t"], out["S4_mera_t"])
    out["planka_t"] = M.planka(out["mera_pair_t"], float(row["S3_sharpe"]), float(row["S4_sharpe"]))
    return out


def backfill_dop(vorota=VOROTA, dop=None, series_root=None):
    """Дописать в `vorota_dop.csv` столбцы wr_t… всем открытиям, у которых их ещё нет (нет строки — строка создаётся: num, time, s3, s4 из `vorota.csv`). Файл читается заново прямо перед записью,
    строки, добавленные открытиями, сохраняются; `vorota.csv` не меняется. Возвращает число дополненных открытий."""
    vorota = Path(vorota)
    dop = Path(dop) if dop is not None else vorota.parent / DOP_NAME
    root = Path(series_root) if series_root is not None else vorota.parent / "vorota"
    done = {d["num"] for d in read_dop(dop)[1] if d.get("mera_pair_t")}
    new = {r["num"]: wrt_of_opening(r, root / r["num"]) for r in read_rows(vorota) if r["num"] not in done}
    head, rows = read_dop(dop)                                            # перечитано перед записью
    head = head + [c for c in DOP_COLS + DOP_WRT if c not in head]
    by = {d["num"]: d for d in rows}
    for r in read_rows(vorota):
        if r["num"] in new:
            d = by.get(r["num"])
            if d is None:
                d = by[r["num"]] = {"num": r["num"], "time": r["time"], "s3": r["s3"], "s4": r["s4"]}
                rows.append(d)
            d.update(new[r["num"]])
    rows.sort(key=lambda d: int(d["num"]))
    with open(dop, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head, restval="")
        w.writeheader()
        w.writerows(rows)
    return len(new)


def write_dop(path, row, res):
    """Просадка портфеля (справочно) для точек с весами 1/N кругов 3–4 — отдельный файл рядом с `vorota.csv` (его формат и строки не меняются; только дописывание).
    Нет таких точек в паре — файл не трогается. Возвращает {S3_dd_port, S4_dd_port} (пусто — нет)."""
    dd = {f"{s}_dd_port": res[s]["dd_port"] for s in ("S3", "S4") if "dd_port" in res[s]}
    if not dd:
        return {}
    path = Path(path)
    new, head = not path.exists(), read_dop(path)[0]                      # заголовок файла (после Л24 — с wr_t…); новый файл — DOP_COLS + DOP_WRT
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head, restval="")
        if new:
            w.writeheader()
        w.writerow({"num": row["num"], "time": row["time"], "s3": row["s3"], "s4": row["s4"], **dd})
    return dd
