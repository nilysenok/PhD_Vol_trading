"""Т-005, Л31а (П18, п. 1): «та же точка без дивидендов» рядом с точками круга 9, у которых есть дивиденды (CA `+dv`, CB `+dvs`, CC `+exd`, `+runA`, `+runB`). Карточка (круг 9): показатели точек с дивидендами
считаются с дивидендами, рядом в таблицах — та же точка без дивидендов; повторно читать ворота ради неё нельзя, поэтому всё считается и сохраняется при открытии, в том же проходе по барам.
Что сохраняется в `cel/vorota/<№>/` (`save_extra`, из `cel_vorota.eval_pair`): `<точка>.zach.parquet` — ряд зачислений дивидендов по дням (доходность точки с дивидендами минус доходность её же состояния без
дивидендов, оба исполнения; позиции и комиссии — те же), `<основа>.parquet` — ряд точки-основы (столбец `base` реестра) на сырых ценах без зачислений (те же правила). Показатели основы в трёх периодах Т-006 —
`cel/vorota_bd.csv` (только дописывание; столбцы `vorota_k.csv` плюс `S3_base`, `S4_base`): у стратегии без дивидендов в паре «основа» — сама точка. Всё из сохранённых рядов, бары ворот не читаются."""
from __future__ import annotations

import csv
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid12 as G12  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid49 as G49  # noqa: E402                                           # Л70: точки кругов 1–37 (`all_by_name37`)
import cel_grid9 as G9  # noqa: E402
import cel_kal as KAL  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run11 as R11  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_run9 as R9  # noqa: E402

NAME = "vorota_bd.csv"
HEAD = KAL.HEAD + ["S3_base", "S4_base"]
FAMS = ("CA", "CB", "CC", "DA", "DB", "DC", "DE", "EA", "EB", "EC", "ED", "EE", "FA", "FB", "FC", "FD", "FE", "GA", "GB", "GC", "GD", "GE", "HA", "HB", "HC", "HD", "HE", "HF", "HG", "JA", "JB", "JC", "JD", "JE", "KA", "KB", "KC", "KD", "KE", "LA", "LB", "LC", "LD", "LE", "MA", "MB", "MC", "MD", "MAu", "NA", "NB", "NC", "ND", "PA", "PB", "PC", "QA", "QB", "QC", "QD", "RA", "RB", "RC", "SA", "SB", "SC", "TA", "TB", "TC", "UA", "UB", "UC", "VA", "VB", "VC", "WA", "WB", "WC", "XA", "XB", "XC", "YA", "YB", "YC", "ZA", "ZB", "ZC", "A1A", "A1B", "A1C", "B2A", "B2B", "B2C", "C3A", "C3B", "C3C", "D4A", "D4B", "D4C", "E5A", "E5B", "E5C", "F6A", "F6B", "F6C", "G7A", "G7B", "G7C", "G8A", "G8B", "G8C", "G9A", "G9B", "G9D", "G40A", "G40B", "G40C", "G41A", "G41B", "G41C", "G42A", "G42B", "G42C", "G43A", "G43B", "G43C", "G44A", "G44B", "G44C", "G45A", "G45B", "G45C", "G46A", "G46B", "G46C", "G47A", "G47B", "G47C", "G48A", "G48B", "G48C", "G49A")          # семейства кругов 9–37 с дивидендами (CD — внутридневные правила без дивидендов)


def div_base(pt):
    """Имя точки-основы без дивидендов у точки с дивидендами (круг 9, CA, CB, CC), у остальных точек — None."""
    return pt.base if isinstance(pt, G9.P9) and pt.fam in FAMS else None


def no_div_market(mk):
    """Тот же рынок без поля дивидендов: цены, скорректированный ряд сигнала, маски отсечки — прежние, доходность — без зачислений."""
    return replace(mk, bars={tf: {t: replace(b, div=None) for t, b in per.items()} for tf, per in mk.bars.items()})


def base_wides(bundle, pt):
    """Пара Wide точки-основы без дивидендов: правила основы на сырых ценах (`cel_run9.wides9` для точки кругов 4–8)."""
    return R13.wides13(bundle, G49.all_by_name49()[pt.base])


def credit_wides(bundle, pt, wc, wn):
    """Пара Wide зачислений дивидендов точки: доходность `wc`, `wn` точки минус доходность её состояния на рынке без дивидендов (состояния — из кэша точки, сигнал дивидендами не меняется)."""
    kind = R9.kind_of(pt)
    mk0 = no_div_market(bundle.market(kind))
    if isinstance(pt, G13.P13):                                                     # Л41: правило круга 13 — на рынке без зачислений, те же состояния
        w0c, w0n = R13.wides_on(mk0, pt, bundle.cache(kind))
    elif isinstance(pt, G12.P12):                                                   # Л38: правило круга 12 — на рынке без зачислений, те же состояния
        w0c, w0n = R12.wides_on(mk0, pt, bundle.cache(kind))
    elif isinstance(pt, G11.P11):                                                   # Л34: правило круга 11 — на рынке без зачислений, те же состояния
        w0c, w0n = R11.wides_on(mk0, pt, bundle.cache(kind))
    else:
        w0c, w0n = R8.wides8(mk0, G11.all_by_name11()[pt.src], None, bundle.cache(kind))
    return replace(wc, G=wc.G - w0c.G), replace(wn, G=wn.G - w0n.G)


def save_extra(bundle, pt, wc, wn, outdir, win):
    """При открытии: у точки с дивидендами — ряд зачислений и ряд основы в `outdir`; у остальных ничего (поведение прежнее)."""
    base = div_base(pt)
    if base is None:
        return
    zc, zn = credit_wides(bundle, pt, wc, wn)
    R.save_series(Path(outdir) / f"{pt.name}.zach.parquet", zc, zn, win)
    bc, bn = base_wides(bundle, pt)
    R.save_series(Path(outdir) / f"{base}.parquet", bc, bn, win)


def bd_names(row):
    """{S3: имя ряда, S4: имя ряда} «без дивидендов» для открытия (строка `vorota.csv`): основа у точки с дивидендами, сама точка у остальных; None — в паре нет точек с дивидендами."""
    pts = G49.all_by_name49()
    base = {s: div_base(pts[row[s.lower()]]) for s in KAL.STRATS}
    return {s: base[s] or row[s.lower()] for s in KAL.STRATS} if any(base.values()) else None


def opening_rows(row, series_dir, kr):
    """Три строки `vorota_bd.csv` открытия (формат `vorota_k.csv` + имена основ) по сохранённым рядам основ."""
    names = bd_names(row)
    out = KAL.opening_rows({**row, "s3": names["S3"], "s4": names["S4"]}, series_dir, kr)
    return [{**x, "s3": row["s3"], "s4": row["s4"], "S3_base": names["S3"], "S4_base": names["S4"]} for x in out]


def wanted(vorota_rows, root, kr):
    """Строки файла по открытиям `vorota.csv`, у которых в паре есть точка с дивидендами (в порядке открытий и периодов)."""
    return [{k: KAL.fmt(v) for k, v in x.items()} for r in vorota_rows if bd_names(r) for x in opening_rows(r, Path(root) / r["num"], kr)]


def read_bd(path):
    return KAL.read_csv_rows(path)


def backfill_bd(vorota, bdfile=None, series_root=None, kr=None):
    """Дописать в `vorota_bd.csv` три строки каждому открытию с дивидендной точкой, которого там ещё нет (прежние строки не меняются; файл создаётся при первом таком открытии). Возвращает число открытий."""
    vorota = Path(vorota)
    bdfile = Path(bdfile) if bdfile is not None else vorota.parent / NAME
    root = Path(series_root) if series_root is not None else vorota.parent / "vorota"
    if kr is None:
        import chest_lib as CL
        kr = CL.kr_diss()
    done = {r["num"] for r in read_bd(bdfile)}
    rows = [r for r in KAL.read_csv_rows(vorota) if r["num"] not in done]
    new = wanted(rows, root, kr)
    if new:
        fresh = not bdfile.exists()
        with open(bdfile, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HEAD, restval="")
            if fresh:
                w.writeheader()
            w.writerows(new)
    return len({x["num"] for x in new})


def check_bd(vorota, bdfile, kr):
    """`--check`: строки `vorota_bd.csv` равны пересчёту по сохранённым рядам основ; у каждого открытия с дивидендной точкой — три строки в порядке периодов; открытий без дивидендных точек в файле нет."""
    import cel_kalchk as KC
    root = Path(vorota).parent / "vorota"
    try:
        want = wanted(KAL.read_csv_rows(vorota), root, kr)
    except (FileNotFoundError, OSError) as e:
        return [f"vorota_bd.csv: нет сохранённого ряда основы ({e})"]
    got = read_bd(bdfile)
    if [(r["num"], r["period"]) for r in got] != [(r["num"], r["period"]) for r in want]:
        return [f"vorota_bd.csv: строки {len(got)} не равны ожидаемым {len(want)} (три на открытие с дивидендной точкой)"]
    return [f"vorota_bd.csv: открытие {g['num']} {g['period']} {c}: {g[c]} != {x[c]}" for g, x in zip(got, want) for c in HEAD if not KC.close(g[c], x[c])]
