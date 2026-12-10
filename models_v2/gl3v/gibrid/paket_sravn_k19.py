"""Пакет Z47: сравнительная таблица цепочек Г7д, Г18д, Г19д, Г19р, С19р — `docs/plany/gibrid/paket/SRAVNENIE_K19.csv`; ничего не отбирает и не меняет прогнозы.

`python3 -m models_v2.gl3v.gibrid.paket_sravn_k19 [--check]` — читает ряды (Г7д — круг 13, Г18д — круг 18, Г19д, Г19р, С19р — круг 19, ступень «второй проход»), ряды второго периода на пуле 2026 года (`UREZ_*` пакетов — пакеты собираются раньше)
и панели круга 7; пишет таблицу (`--check` — пересчитывает и сверяет с записанной, а М17 — с таблицами пакетов и кругов; rc 0 — всё совпало). Счёт — функции `paket_sravn_k18` с набором цепочек `CEPI` и парами `PARY`
(Г19д против Г7д, Г19р против Г19д, С19р против Г19р; Г18д — рядом в числах, в пары не входит). Знак: «разность» = М17(следующая) − М17(предыдущая), минус — следующая лучше; d_t = потеря предыдущей − потеря следующей,
плюс — следующая лучше; p двусторонний — основной (У-08), HLN рядом; Холм — по трём горизонтам среза. Разделы (`razdel`): shest_chisel, bez_2022, po_godam, po_bumagam, po_bumagam_chislo, poparno, rmse_mae.
"""
from __future__ import annotations

import sys

import pandas as pd

from . import paket_dannye as PD, paket_prilozhenie as PR, paket_sravn as SR, paket_sravn_k18 as SK, puti
from .paket import _ravny, stupen

OUT = puti.REPO / "docs/plany/gibrid/paket/SRAVNENIE_K19.csv"
DATA = SK.DATA
CEPI = ("G7d", "G18d", "G19d", "G19r", "S19r")
PARY = (("G19d", "G7d"), ("G19r", "G19d"), ("S19r", "G19r"))  # (следующая, предыдущая)
KATALOGI = {"G7d": DATA / "krug_13", "G18d": DATA / "krug_18/a", "G19d": DATA / "krug_19/ab/vtoroj", "G19r": DATA / "krug_19/ab/vtoroj", "S19r": DATA / "krug_19/ab/vtoroj"}
TOL = SK.TOL
ZNAK = SK.ZNAK


def sreza_cepochki(imya: str) -> dict:
    """Срезы цепочки как в пакете: `paket_dannye.vse_sreza` с рядом на урезанном пуле 2026 года из `UREZ_<имя>_h*.parquet` пакета."""
    urez = {h: pd.read_parquet(DATA / f"paket/{imya}/UREZ_{imya}_h{h}.parquet") for h in PD.GOR}
    return PD.vse_sreza(KATALOGI[imya], imya, KATALOGI[imya], PR.SPRAVKI[imya]["panel"], urez)


def tablica(D: dict) -> pd.DataFrame:
    t = SK.tablica(D, CEPI, PARY)
    return t.assign(znak=ZNAK)


def istochniki_rez() -> dict:
    """Цепочка → (таблица REZ круга, имя ряда в ней): Г7д — круг 13, Г18д — круг 18, цепочки круга 19 — `REZ_AB.csv`, строки ступени «второй проход»."""
    r19 = stupen(pd.read_csv(PR.REG / "krug_19/REZ_AB.csv"), PR.SPRAVKI["G19d"])
    return {"G7d": (pd.read_csv(PR.REG / "krug_13/REZ.csv"), "G7d"), "G18d": (pd.read_csv(PR.REG / "krug_18/REZ_A.csv"), "G18d")} | {c: (r19, c) for c in CEPI[2:]}


def sverki(t: pd.DataFrame, cepi: tuple = CEPI, pary: tuple = PARY, rz: dict | None = None) -> list:
    """М17 цепочек `cepi` против таблиц пакетов (PO_GODAM «итого») и таблиц кругов (`REZ`; `rz` — цепочка → (таблица, имя ряда)); Σ разностей вкладов по годам = разность М17 full для каждой пары `pary`."""
    out, rz = [], rz or istochniki_rez()
    for c in cepi:
        g = pd.read_csv(PR.REG / f"paket/{c}/PO_GODAM.csv")
        for per, rper, pk in (("full", "full", "full"), ("T2019", "T2019", "T2019"), ("full_bez2022", "full_bez2022", None), ("full2026", None, "full2026")):
            for h in PD.GOR:
                a = float(t[(t["razdel"].isin(["shest_chisel", "bez_2022"])) & (t["period"] == SR.IMENA[per]) & (t["h"] == h)][f"m17_{c}"].iloc[0])
                if pk:
                    b = g[(g["period"] == pk) & (g["h"] == h) & (g["god"] == "итого")]["m17_gibrid"].iloc[0]
                    out.append((f"{c} {per} h{h}: сравнение против PO_GODAM пакета", abs(a - float(b)), TOL))
                if rper:
                    r, nm = rz[c]
                    e = r[(r["pravilo"] == nm) & (r["h"] == h) & (r["period"] == rper)]["m17"].iloc[0]
                    out.append((f"{c} {per} h{h}: сравнение против REZ круга", abs(a - float(e)), TOL))
    for h in PD.GOR:
        for a, b in pary:
            y = t[(t["razdel"] == "po_godam") & (t["period"] == SR.IMENA["full"]) & (t["h"] == h)]
            r = t[(t["razdel"] == "shest_chisel") & (t["period"] == SR.IMENA["full"]) & (t["h"] == h)][f"raznost_{a}_{b}"].iloc[0]
            out.append((f"по годам: Σ разностей вкладов {a}/{b} = разность М17 full h{h}", abs(float(y[f"vklad_raznost_{a}_{b}"].sum()) - float(r)), TOL))
    return out


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    t = tablica(SK.soedinit({c: sreza_cepochki(c) for c in CEPI}, CEPI))
    if check:
        same = OUT.exists() and _ravny(t, pd.read_csv(OUT))
        print(f"SRAVNENIE_K19.csv: {len(t)} строк — {'совпала' if same else 'РАСХОДИТСЯ'}")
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
