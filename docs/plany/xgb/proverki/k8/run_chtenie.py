"""К8-П1, пункт 4: чтения А и Б — (а) из рядов HAR-J K14 (число снятых строк, шесть знаков); (б) таблица «старая опора в двух чтениях» из файлов ячеек и панели своим кодом.
Запуск: PYTHONDONTWRITEBYTECODE=1 python3 run_chtenie.py"""
from __future__ import annotations

import glob
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/docs/plany/xgb/proverki/k8")
import my_opora as M

K14 = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h%d.parquet"
CELLS = M.ROOT + "/data/regen/gl3v/XGBTIK/cells/"
DOC_A = {1: 0.482459, 5: 0.729579, 22: 0.901400}
DOC_B = {1: 0.482583, 5: 0.730143, 22: 0.904356}
DOC_N = {1: 17, 5: 85, 22: 374}


def m17(t, rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    q = pd.Series(r - np.log(r) - 1).groupby(np.asarray(t)).mean()
    assert len(q) == 17
    return float(q.mean())


def part_a():
    print("(а) ряды HAR-J K14: чтение А (год даты 2017–2025, rv > 0) и Б (+ цель не позже 31.12.2025)")
    for h in (1, 5, 22):
        d = pd.read_parquet(K14 % h)
        d = d[d["date"].dt.year.between(2017, 2025) & (d["rv"] > 0)]
        b = d[d["tp"] <= "2025-12-31"]
        a6, b6 = round(m17(d["ticker"], d["rv"], d["f"]), 6), round(m17(b["ticker"], b["rv"], b["f"]), 6)
        print(f"h{h}: А {a6:.6f} (записано {DOC_A[h]:.6f}, {'=' if a6 == DOC_A[h] else 'РАСХ'}); Б {b6:.6f} (записано {DOC_B[h]:.6f}, {'=' if b6 == DOC_B[h] else 'РАСХ'}); "
              f"Б-А {b6 - a6:.6f}; снято строк {len(d) - len(b)} (записано {DOC_N[h]}, {'=' if len(d) - len(b) == DOC_N[h] else 'РАСХ'}); строк А {len(d)}, tp макс {d['tp'].max().date()}, "
              f"дата макс {d['date'].max().date()}, rv<=0 в строках до 2025: {int(((pd.read_parquet(K14 % h)['rv'] <= 0)).sum())}")


def cell_rows(stage, h):
    out = []
    for f in sorted(glob.glob(f"{CELLS}{stage}/*_h{h}_*.parquet")):
        mt = re.search(r"/(\w+)_h(\d+)_(\d{4})\.parquet$", f)
        out.append(pd.read_parquet(f).assign(anchor=int(mt.group(3)), file_t=mt.group(1)))
    return pd.concat(out, ignore_index=True)


def form(rows, name):
    c = {"T2a": 0.5, "T2c30": 0.30}[name]
    return np.clip(np.exp(rows["yhat"] + c * rows["s2_tr"]), 1e-10, None)


PAIRS = (("П1", 1, "T12_18gp12", "T2c30", 0.3808, 0.2698), ("П2", 5, "T12_20v100", "T2c30", 0.6726, 0.3726), ("П3", 22, "T12_20v100", "T2a", 0.7763, 0.4305),
         ("П4", 22, "T19u25", "T2a", 0.7795, 0.4491), ("С1", 1, "T18gp_0", "T2c30", 0.3825, 0.2780), ("С2", 5, "T18gp_0", "T2c30", 0.6736, 0.3820), ("С3", 22, "T18gp_0", "T2a", 0.7557, 0.4512))
TABLE_A = {"П1": 0.3807, "П2": 0.6721, "П3": 0.7742, "П4": 0.7774, "С1": 0.3823, "С2": 0.6730, "С3": 0.7539}


def part_b():
    p = M.load_panel()
    print("\n(б) таблица STARAYA_OPORA: чтение Б и 2019 из файлов ячеек своим кодом; чтение А — только проверки (строк конца декабря в ячейках нет)")
    for code, h, stage, form_name, docB, doc19 in PAIRS:
        r = cell_rows(stage, h)
        r = r[(r["rv"] > 0)]
        r = r.assign(f=form(r, form_name))
        full = round(m17(r["ticker"], r["rv"], r["f"]), 4)
        r19 = r[r["date"].dt.year == 2019]
        v19 = round(m17(r19["ticker"], r19["rv"], r19["f"]), 4)
        # ключи: ячейки против панели (rv цели = y{h} панели в строке t, дата цели = tp{h})
        q = p[np.isfinite(p[f"y{h}"]) & (p["date"].dt.year >= 2017)][["ticker", "date", f"y{h}", f"tp{h}"]]
        mg = q.merge(r[["ticker", "date", "tdate", "rv", "anchor"]], on=["ticker", "date"], how="outer", indicator=True, validate="one_to_one")
        both = mg[mg["_merge"] == "both"]
        n_only_cell, n_only_panel = int((mg["_merge"] == "right_only").sum()), int((mg["_merge"] == "left_only").sum())
        rvq = int((both[f"y{h}"] > 0).sum())
        rv_eq = bool(np.array_equal(both[f"y{h}"].to_numpy(), both["rv"].to_numpy()) and (both[f"tp{h}"] == both["tdate"]).all())
        # строки конца декабря 2025: дата <= 31.12.2025, цель в январе–феврале 2026
        ext = p[(p["date"] > "2025-11-01") & (p["tp" + str(h)] > "2025-12-31")]
        n_ext, n_ext_pos = len(ext), int((ext[f"y{h}"] > 0).sum())
        # нижняя граница чтения А: добавленные строки имеют потерю >= 0
        tc = r.assign(q=lambda d: (d["rv"] / d["f"]) - np.log(d["rv"] / d["f"]) - 1).groupby("ticker")["q"].agg(["mean", "size"])
        e = ext[ext[f"y{h}"] > 0].groupby("ticker").size().reindex(tc.index).fillna(0)
        lowA = float(((tc["size"] * tc["mean"]) / (tc["size"] + e)).mean())
        print(f"{code} h{h} {stage}·{form_name}: Б full {full:.4f} (таблица {docB:.4f}, {'=' if full == docB else 'РАСХ'}); 2019 {v19:.4f} (таблица {doc19:.4f}, {'=' if v19 == doc19 else 'РАСХ'}); "
              f"А в таблице {TABLE_A[code]:.4f}, нижняя граница А при нулевой потере новых строк {lowA:.4f} ({'А выше границы' if TABLE_A[code] >= round(lowA, 4) else 'А НИЖЕ ГРАНИЦЫ'}); "
              f"строк ячеек (rv>0) {len(r)}, ключи: только в ячейках {n_only_cell}, только в панели {n_only_panel}, rv цели и дата цели совпали с панелью: {rv_eq}; "
              f"строк конца декабря 2025 по панели {n_ext} (ожидается 17·h = {17 * h}), с rv>0 {n_ext_pos}, цель до {ext['tp' + str(h)].max().date()}")


part_a()
part_b()
