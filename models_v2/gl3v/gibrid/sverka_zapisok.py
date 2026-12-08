"""Сверка чтений рядов с числами записок до 6 знака (`chtenie --check`): таблица «число / записка / по файлам / |Δ| / совпало»."""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from . import chtenie as C, metr, puti, zapiski as Z

OUT = puti.REPO / "docs/plany/gibrid/sverka"


@lru_cache(maxsize=None)
def _z(comp, period, h, bez=False, klyuch=None):
    return C.zagruzit(comp, period, h, bez, klyuch)


def _po(*a, **k):
    return _z(*a, **k)[1]


def _row(rows, comp, name, ozhid, fakt):
    rows.append(dict(komponenta=comp, chislo=name, zapiska=ozhid, po_failam=fakt, delta=abs(fakt - ozhid),
                     sovpalo=round(fakt, 6) == round(ozhid, 6)))


def harj_rows(rows):
    for h in Z.H:
        full, y, t = _po("harj", "full", h), _po("harj", "Y2026", h), _po("harj", "T2019", h)
        n = f"HAR-J h{h}"
        _row(rows, "HARJ", f"{n} full А 2017–2025", Z.HARJ_A[h], C.m17_files(full))
        _row(rows, "HARJ", f"{n} full А до 03.02.2026", Z.HARJ_DO0302[h], C.m17_period2(full, y))
        _row(rows, "HARJ", f"{n} т2019 А", Z.HARJ_T2019[h], C.m17_files(t))
        _row(rows, "HARJ", f"{n} full Б (цель ≤ 31.12.2025)", Z.HARJ_B[h], C.m17_files(full, "B"))
        _row(rows, "HARJ", f"{n} строк снято в Б", Z.HARJ_B_SNYATO[h], float((full["v_m17"] & ~full["tp_le_2025"]).sum()))
        _row(rows, "HARJ", f"{n} янв–фев 2026 (README ryady_2026)", Z.HARJ_Y2026[h], C.m17_files(y))


def lgbm_rows(rows):
    for h in Z.H:
        n = f"LGBM h{h}"
        _row(rows, "LGBM", f"{n} full А" + (" с сигналом" if h == 22 else ""), Z.LGBM_FULL[h], C.m17_files(_po("lgbm", "full", h)))
        _row(rows, "LGBM", f"{n} т2019 А" + (" с сигналом" if h == 22 else ""), Z.LGBM_T2019[h], C.m17_files(_po("lgbm", "T2019", h)))
    for (per, h, var), v in Z.LGBM_SRAVN.items():
        k = {"bez": puti.lgbm_key(per, h, True), "P": "T2019_h1P", "A18": "T2019_h5A"}[var]
        _row(rows, "LGBM", f"LGBM h{h} {per} {k} (сравнение) А", v, C.m17_files(_po("lgbm", per, h, False, k)))
    for (h, var), v in Z.LGBM_DO0302.items():
        full, y = _po("lgbm", "full", h, var == "bez"), _po("lgbm", "Y2026", h, var == "bez")
        _row(rows, "LGBM", f"LGBM h{h} {var} 2017–03.02.26", v, C.m17_period2(full, y))
        _row(rows, "LGBM", f"LGBM h{h} {var} янв–фев 26", Z.LGBM_Y2026[(h, var)], C.m17_files(y))
    for k, v in Z.LGBM_STROK_A.items():
        _row(rows, "LGBM", f"LGBM {k} строк А", v, float(_by_key(k)["v_m17"].sum()))
    for h, v in Z.LGBM_Y_STROKI.items():
        _row(rows, "LGBM", f"LGBM Y2026 h{h} строк", v, float(len(_z("lgbm", "Y2026", h)[0])))
    baz = pd.read_csv(puti.LGBM_DOCS / "BAZOVYE.csv")  # указатель базовых: А и Б по каждой версии
    for _, r in baz.iterrows():
        po = _by_key(r["klyuch"])
        _row(rows, "LGBM", f"BAZOVYE.csv {r['klyuch']} А", r["m17_A"], C.m17_files(po))
        _row(rows, "LGBM", f"BAZOVYE.csv {r['klyuch']} Б", r["m17_B"], C.m17_files(po, "B"))


def _by_key(k: str):
    """Потери LightGBM по ключу записки (`full_h22k1`, `T2019_h1P`…)."""
    per, hh = k.split("_")
    return _po("lgbm", per, int(re.match(r"h(\d+)", hh).group(1)), False, k)


def xgb_rows(rows):
    for h in Z.H:
        full, t19 = _z("xgb", "full", h), _z("xgb", "T2019", h)
        n = f"XGB h{h}"
        _row(rows, "XGB", f"{n} full А", Z.XGB_A[h], C.m17_files(full[1]))
        _row(rows, "XGB", f"{n} full Б", Z.XGB_B[h], C.m17_files(full[1], "B"))
        _row(rows, "XGB", f"{n} т2019", Z.XGB_T2019[h], C.m17_files(t19[1]))
        _row(rows, "XGB", f"{n} опора А (столбец opora)", Z.XGB_OPORA[h], metr.m17(full[0], "opora"))
        pan = full[0].merge(_z("harj", "full", h)[0][["ticker", "date", "f"]], on=["ticker", "date"], suffixes=("_xgb", "_harj"))
        d = metr.d_t(pan, "f_xgb", "f_harj")
        _row(rows, "XGB", f"{n} дат d_t против HAR-J K14", Z.XGB_DT[h][0], float(len(d)))
        _row(rows, "XGB", f"{n} сумма d_t против HAR-J K14", Z.XGB_DT[h][1], float(d.sum()))


def run() -> int:
    rows: list = []
    try:
        harj_rows(rows)
        lgbm_rows(rows)
        xgb_rows(rows)
    except C.ShaMismatch as e:
        print("SHA256 НЕ СОВПАЛ:", e)
        return 1
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "SVERKA_CHISLA.csv", index=False, float_format="%.9f")
    sha = pd.DataFrame([(n, s, o, s == o, p) for n, (s, o, p) in sorted(C.SHA_LOG.items())], columns=["fajl", "sha256", "zapiska", "sovpalo", "put"])
    sha.to_csv(OUT / "SVERKA_SHA.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 70)
    print(t.assign(zapiska=t["zapiska"].map("{:.6f}".format), po_failam=t["po_failam"].map("{:.6f}".format), delta=t["delta"].map("{:.2e}".format),
                   sovpalo=t["sovpalo"].map({True: "да", False: "НЕТ"})).to_string(index=False))
    ok = bool(t["sovpalo"].all() and sha["sovpalo"].all())
    print(f"\nsha256: {len(sha)} файлов, совпали {int(sha['sovpalo'].sum())}; чисел: {len(t)}, совпало {int(t['sovpalo'].sum())}; итог: {'ВСЕ СОВПАЛО' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ'}")
    return 0 if ok else 1
