"""Пакет Z50: сравнительная таблица цепочек Г7д, Г19д, Г19р, Г21, Г21р, С21р — `docs/plany/gibrid/paket/SRAVNENIE_K21.csv`; ничего не отбирает и не меняет прогнозы.

`python3 -m models_v2.gl3v.gibrid.paket_sravn_k21 [--check]` — читает ряды (Г7д — круг 13, Г19д и Г19р — круг 19 ступень «второй проход», Г21, Г21р, С21р — круг 21), ряды второго периода на пуле 2026 года (`UREZ_*` пакетов — пакеты собираются раньше)
и панели круга 7; пишет таблицу (`--check` — пересчитывает и сверяет с записанной, а М17 — с таблицами пакетов и кругов, значимость против HAR-J — с `ZNACH` кругов; rc 0 — всё совпало). Счёт — функции `paket_sravn_k18` с набором цепочек
`CEPI` и парами `PARY` (Г21 против Г19д, Г21р против Г21, С21р против Г21р; Г7д, Г19д, Г19р — рядом в числах). Знак: «разность» = М17(следующая) − М17(предыдущая), минус — следующая лучше; d_t = потеря предыдущей − потеря следующей, плюс —
следующая лучше; p двусторонний — основной (У-08), HLN рядом; Холм — по трём горизонтам среза. Разделы (`razdel`): shest_chisel, bez_2022, po_godam, po_bumagam, po_bumagam_chislo, poparno, rmse_mae и znach_harj — значимость каждой цепочки против HAR-J
(`znach.protiv_harj`: full, без 2022, т2019, по 03.02.2026; двусторонний, HLN; Холм на 3 — три горизонта full, на 9 — три горизонта × full, без 2022, т2019 по цепочке, как `znach.s_holm` кругов; по 03.02.2026 — без Холма).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import paket_dannye as PD, paket_prilozhenie as PR, paket_sravn as SR, paket_sravn_k18 as SK, paket_sravn_k19 as S19, puti, znach as Z
from .paket import _ravny, stupen

OUT = puti.REPO / "docs/plany/gibrid/paket/SRAVNENIE_K21.csv"
DATA = SK.DATA
CEPI = ("G7d", "G19d", "G19r", "G21", "G21r", "S21r")
PARY = (("G21", "G19d"), ("G21r", "G21"), ("S21r", "G21r"))  # (следующая, предыдущая)
KATALOGI = {"G7d": DATA / "krug_13", "G19d": DATA / "krug_19/ab/vtoroj", "G19r": DATA / "krug_19/ab/vtoroj", "G21": DATA / "krug_21", "G21r": DATA / "krug_21", "S21r": DATA / "krug_21"}
TOL = SK.TOL
ZNAK = SK.ZNAK
SREZY_ZNACH = (("full", "full", (2017, 2025), False), ("full_bez2022", "full", (2017, 2025), True), ("T2019", "T2019", (2019, 2019), False))  # (срез, источник, окно, без 2022)
KOLONKI_P = ("p2", "p1", "p2_hln", "p1_hln")


def sreza_cepochki(imya: str) -> dict:
    """Срезы цепочки как в пакете: `paket_dannye.vse_sreza` с рядом на урезанном пуле 2026 года из `UREZ_<имя>_h*.parquet` пакета."""
    urez = {h: pd.read_parquet(DATA / f"paket/{imya}/UREZ_{imya}_h{h}.parquet") for h in PD.GOR}
    return PD.vse_sreza(KATALOGI[imya], imya, KATALOGI[imya], PR.SPRAVKI[imya]["panel"], urez)


def znach_harj(D: dict, cepi: tuple = CEPI) -> list:
    """Значимость каждой цепочки против HAR-J (`znach.protiv_harj`) по срезам full, без 2022, т2019 и по 03.02.2026 (последний — без Холма): строки `znach_harj` с Холмом на 3 и на 9 (`znach.s_holm`, по цепочке)."""
    rows = []
    for c in cepi:
        for per, src, god, b22 in SREZY_ZNACH:
            for h in PD.GOR:
                rows.append(dict(pravilo=c, period=per, h=h, **Z.protiv_harj(D[(src, h)], f"f_{c}", h, god, b22)))
    rows = Z.s_holm(rows)
    for c in cepi:
        for h in PD.GOR:
            rows.append(dict(pravilo=c, period="full2026", h=h, **Z.protiv_harj(D[("full2026", h)], f"f_{c}", h, (2017, 2026))))
    return [SR._stroka("znach_harj", r.pop("period"), r.pop("h"), cepochka=r.pop("pravilo"), **r) for r in rows]


def tablica(D: dict) -> pd.DataFrame:
    t = pd.concat([SK.tablica(D, CEPI, PARY), pd.DataFrame(znach_harj(D))], ignore_index=True)
    return t.assign(znak=ZNAK)


def istochniki_rez() -> dict:
    """Цепочка → (таблица REZ круга, имя ряда в ней): Г7д — круг 13, Г19д и Г19р — `REZ_AB.csv` (ступень «второй проход»), Г21, Г21р, С21р — `krug_21/REZ.csv`."""
    r19, r21 = S19.istochniki_rez(), pd.read_csv(PR.REG / "krug_21/REZ.csv")
    return {c: (r21 if c.startswith(("G21", "S21")) else r19[c][0], c) for c in CEPI}


def istochniki_znach() -> dict:
    """Цепочка → таблица ZNACH круга (строки против HAR-J, `baza` = HAR-J): Г7д — круг 13, Г19д, Г19р — `ZNACH_AB.csv` (ступень «второй проход»), остальные — `krug_21/ZNACH.csv`."""
    z = {"G7d": pd.read_csv(PR.REG / "krug_13/ZNACH.csv"), "G19": stupen(pd.read_csv(PR.REG / "krug_19/ZNACH_AB.csv"), PR.SPRAVKI["G19d"]), "G21": pd.read_csv(PR.REG / "krug_21/ZNACH.csv")}
    return {c: z["G7d"] if c == "G7d" else (z["G19"] if c.startswith("G19") else z["G21"]) for c in CEPI}


def sverka_znach(t: pd.DataFrame) -> list:
    """p, p HLN, Холм на 3 и на 9 каждой цепочки против HAR-J против таблиц `ZNACH` кругов (относительно 1e-6; NaN против NaN — равны; период по 03.02.2026 в кругах нет)."""
    out, zz = [], istochniki_znach()
    cols = [f"{k}{s}" for k in ("p2", "p2_hln") for s in ("", "_holm9", "_holm3")]
    for r in t[(t["razdel"] == "znach_harj") & (t["period"] != SR.IMENA["full2026"])].itertuples():
        per = {v: k for k, v in SR.IMENA.items()}[r.period]
        z = zz[r.cepochka]
        baza = z["baza"].fillna("HAR-J") if "baza" in z else pd.Series("HAR-J", index=z.index)  # в таблице круга 13 колонки `baza` нет: все строки — против HAR-J
        e = z[(z["pravilo"] == r.cepochka) & (z["period"] == per) & (z["h"] == r.h) & (baza == "HAR-J")]
        for k in cols:
            a, b = getattr(r, k), float(e[k].iloc[0]) if len(e) else float("inf")
            out.append((f"znach_harj {r.cepochka} {per} h{r.h}: {k} против ZNACH круга", 0.0 if (np.isnan(a) and np.isnan(b)) else abs(a / b - 1), 1e-6))
    return out


def sverki(t: pd.DataFrame) -> list:
    """Сверки `paket_sravn_k19.sverki` для цепочек и пар этого набора (М17 против `PO_GODAM` пакетов и `REZ` кругов; Σ разностей вкладов по годам = разность М17 full) и значимость против HAR-J против `ZNACH` кругов."""
    return S19.sverki(t, CEPI, PARY, istochniki_rez()) + sverka_znach(t)


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    t = tablica(SK.soedinit({c: sreza_cepochki(c) for c in CEPI}, CEPI))
    if check:
        same = OUT.exists() and _ravny(t, pd.read_csv(OUT))
        print(f"SRAVNENIE_K21.csv: {len(t)} строк — {'совпала' if same else 'РАСХОДИТСЯ'}")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT, index=False)
        same = True
    sv = sverki(t)
    bad = [x for x in sv if not x[1] <= x[2]]
    print(f"сверок: {len(sv)}, расхождений: {len(bad)}; макс. отклонение {max((x[1] for x in sv), default=0.0):.2e}")
    for x in bad:
        print("РАСХОДИТСЯ:", x)
    ok = same and not bad
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
