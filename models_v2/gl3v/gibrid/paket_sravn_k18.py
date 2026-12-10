"""Пакет Z38: сравнительная таблица цепочек Г7д, Г18д, Г18р, С18р — `docs/plany/gibrid/paket/SRAVNENIE_K18.csv`; ничего не отбирает и не меняет прогнозы.

`python3 -m models_v2.gl3v.gibrid.paket_sravn_k18 [--check]` — читает ряды (Г7д — круг 13, остальные — `krug_18/a`), ряды второго периода на пуле 2026 года (`UREZ_*` пакетов — пакеты собираются раньше) и панели круга 7;
пишет таблицу (`--check` — пересчитывает и сверяет с записанной, а М17 — с таблицами пакетов и кругов; rc 0 — всё совпало).
Пары «следующая против предыдущей»: Г18д против Г7д, Г18р против Г18д, С18р против Г18р. Знак: «разность» = М17(следующая) − М17(предыдущая), минус — следующая лучше. Попарный тест: d_t = потеря предыдущей − потеря
следующей (`metr.d_t(P, f_след, f_пред)`), плюс — следующая лучше; p двусторонний — основной (У-08), HLN рядом; Холм — по трём горизонтам среза.
Разделы (`razdel`): shest_chisel (full, т2019; рядом без 2022 — bez_2022, 2017 – 03.02.2026 и 05.01–03.02.2026), po_godam, po_bumagam (по бумагам), po_bumagam_chislo (число бумаг, где следующая лучше / равна / хуже),
poparno (попарные тесты), rmse_mae (×10⁴, определения `tab3`). Срезы и их подписи — как в `paket_sravn`.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import metr, paket_dannye as PD, paket_metr as PM, paket_prilozhenie as PR, paket_sravn as SR, puti, znach as Z
from .paket import _ravny

OUT = puti.REPO / "docs/plany/gibrid/paket/SRAVNENIE_K18.csv"
DATA = puti.REPO / "data/regen/gl3v_gibrid"
CEPI = ("G7d", "G18d", "G18r", "S18r")
NAZV = {"G7d": "Г7д", "G18d": "Г18д", "G18r": "Г18р", "S18r": "С18р", "G19d": "Г19д", "G19r": "Г19р", "S19r": "С19р", "G21": "Г21", "G21r": "Г21р", "S21r": "С21р"}  # имена цепочек и кругов 19, 21 (`paket_sravn_k19`, `paket_sravn_k21` вызывают функции этого модуля со своими `cepi`, `pary`)
KATALOGI = {"G7d": DATA / "krug_13", "G18d": DATA / "krug_18/a", "G18r": DATA / "krug_18/a", "S18r": DATA / "krug_18/a"}
PARY = tuple(zip(CEPI[1:], CEPI[:-1]))  # (следующая, предыдущая)
PERIODY = ("full", "full_bez2022", "T2019", "full2026")
TOL = 1e-9
ZNAK = "разность = М17(следующая) − М17(предыдущая), минус — следующая лучше; mean_d = потеря предыдущей − потеря следующей, плюс — следующая лучше"


def para(a: str, b: str) -> str:
    return f"{NAZV[a]} против {NAZV[b]}"


def sreza_cepochki(imya: str) -> dict:
    """Срезы цепочки как в пакете: `paket_dannye.vse_sreza` с рядом на урезанном пуле 2026 года из `UREZ_<имя>_h*.parquet` пакета."""
    urez = {h: pd.read_parquet(DATA / f"paket/{imya}/UREZ_{imya}_h{h}.parquet") for h in PD.GOR}
    return PD.vse_sreza(KATALOGI[imya], imya, KATALOGI[imya], PR.SPRAVKI[imya]["panel"], urez)


def soedinit(Ds: dict, cepi: tuple = CEPI) -> dict:
    """{(срез, h): кадр}: строки первой цепочки со столбцами `f_<цепочка>` всех цепочек `cepi`; ключи, tp и rv обязаны совпасть."""
    D = {}
    for k, P0 in Ds[cepi[0]].items():
        P = P0.rename(columns={"f_gib": f"f_{cepi[0]}"})
        for c in cepi[1:]:
            Pc = Ds[c][k]
            if len(P) != len(Pc) or (P[["ticker", "date", "tp"]].to_numpy() != Pc[["ticker", "date", "tp"]].to_numpy()).any() or not np.allclose(P["rv"], Pc["rv"], rtol=1e-9, atol=0):
                raise ValueError(f"{k}: строки {c} и {cepi[0]} расходятся")
            P = P.assign(**{f"f_{c}": Pc["f_gib"].to_numpy()})
        D[k] = P
    return D


def razn(rows: dict, pref: str, pary: tuple = PARY) -> dict:
    """Разности цепочек пар (следующая, предыдущая) по значениям `<pref>_<цепочка>` строки."""
    return {f"raznost_{a}_{b}": rows[f"{pref}_{a}"] - rows[f"{pref}_{b}"] for a, b in pary}


def m17_razdely(D: dict, cepi: tuple = CEPI, pary: tuple = PARY) -> list:
    """shest_chisel (full, т2019, 2017 – 03.02.2026, 05.01–03.02.2026), bez_2022: М17 цепочек `cepi`, разности пар (минус — следующая лучше) и число строк."""
    rows = []
    for per, rz in (("full", "shest_chisel"), ("T2019", "shest_chisel"), ("full_bez2022", "bez_2022"), ("full2026", "shest_chisel"), ("y2026", "shest_chisel")):
        for h in PD.GOR:
            P, god = SR._srez(D, per, h) if per != "y2026" else (D[("full2026", h)][D[("full2026", h)]["date"].dt.year == 2026], (2026, 2026))
            m = {f"m17_{c}": metr.m17(P, f"f_{c}", god) for c in cepi}
            rows.append(SR._stroka(rz, per, h, **m, **razn(m, "m17", pary), n_strok=int(metr.okno(P, god).sum())))
    return rows


def po_godam(D: dict, cepi: tuple = CEPI, pary: tuple = PARY) -> list:
    """По годам даты прогноза 2017–2025 (полный пул) и 05.01–03.02.2026 (пул 2026): М17 года и вклад года в М17 окна каждой цепочки, разности пар (Σ разностей вкладов по годам 2017–2025 = разность М17)."""
    rows = []
    for h in PD.GOR:
        for per, P, god in (("full", D[("full", h)], (2017, 2025)), ("y2026", D[("full2026", h)][D[("full2026", h)]["date"].dt.year == 2026], (2026, 2026))):
            t = {c: PM.po_godam(P, f"f_{c}", god).set_index("god") for c in cepi}
            for y in t[cepi[0]].index:
                r = {f"m17_{c}": t[c].loc[y, "m17_goda"] for c in cepi} | {f"vklad_{c}": t[c].loc[y, "vklad"] for c in cepi}
                rows.append(SR._stroka("po_godam", per, h, klyuch=str(y), **r, **razn(r, "m17", pary), **{k.replace("raznost", "vklad_raznost"): v for k, v in razn(r, "vklad", pary).items()}, n_strok=int(t[cepi[0]].loc[y, "n"])))
    return rows


def po_bumagam(D: dict, cepi: tuple = CEPI, pary: tuple = PARY) -> list:
    """Средний QLIKE по бумагам цепочек `cepi`; для каждой пары — следующая лучше предыдущей у бумаги (строки `po_bumagam`) и число бумаг, где она лучше / равна / хуже (`po_bumagam_chislo`): full, без 2022, т2019, 2017 – 03.02.2026."""
    rows = []
    for per in PERIODY:
        for h in PD.GOR:
            P, god = SR._srez(D, per, h)
            q = {c: PM.po_bumagam(P, f"f_{c}", god) for c in cepi}
            rows += [SR._stroka("po_bumagam", per, h, klyuch=t, **{f"m17_{c}": q[c][t] for c in cepi}, **{f"luchshe_{a}_{b}": bool(q[a][t] < q[b][t]) for a, b in pary}) for t in q[cepi[0]].index]
            for a, b in pary:
                rows.append(SR._stroka("po_bumagam_chislo", per, h, klyuch=para(a, b), m17_sled=float(q[a].mean()), m17_pred=float(q[b].mean()), raznost=float(q[a].mean() - q[b].mean()),
                                       chislo_luchshe=int((q[a] < q[b]).sum()), chislo_ravno=int((q[a] == q[b]).sum()), chislo_huzhe=int((q[a] > q[b]).sum())))
    return rows


def poparno(D: dict, pary: tuple = PARY) -> list:
    """Дибольд — Мариано для пар `pary` (следующая, предыдущая): d_t = потеря предыдущей − потеря следующей (плюс — следующая лучше); обычный (нормальное, Ньюи — Уэст) и HLN; Холм по трём горизонтам среза каждой пары."""
    rows = []
    for a, b in pary:
        for per in PERIODY:
            r3 = []
            for h in PD.GOR:
                P, god = SR._srez(D, per, h)
                d = metr.d_t(P, f"f_{a}", f"f_{b}", god).to_numpy()
                ma, mb = metr.m17(P, f"f_{a}", god), metr.m17(P, f"f_{b}", god)
                r3.append(SR._stroka("poparno", per, h, para=para(a, b), m17_sled=ma, m17_pred=mb, raznost=ma - mb, **Z.dm(d, h)))
            for k in ("p2", "p2_hln"):
                for r, x in zip(r3, Z.holm([r[k] for r in r3])):
                    r[f"{k}_holm3h"] = float(x)
            rows += r3
    return rows


def rmse_mae(D: dict, cepi: tuple = CEPI) -> list:
    """RMSE и MAE ×10⁴ (уровни RV, пул строк; `tab3.metr`) и М17 цепочек `cepi`: full, без 2022, т2019, 2017 – 03.02.2026."""
    rows = []
    for per in PERIODY:
        for h in PD.GOR:
            P, god = SR._srez(D, per, h)
            m = {c: PM.metriki(P, f"f_{c}", god) for c in cepi}
            rows.append(SR._stroka("rmse_mae", per, h, **{f"{k}_{c}": m[c][k] for c in cepi for k in ("rmse", "mae")}, **{f"m17_{c}": m[c]["qlike"] for c in cepi}, n_strok=m[cepi[0]]["n"]))
    return rows


def tablica(D: dict, cepi: tuple = CEPI, pary: tuple = PARY) -> pd.DataFrame:
    t = pd.DataFrame([*m17_razdely(D, cepi, pary), *po_godam(D, cepi, pary), *po_bumagam(D, cepi, pary), *poparno(D, pary), *rmse_mae(D, cepi)])
    t["znak"] = ZNAK
    return t


def sverki(t: pd.DataFrame) -> list:
    """М17 четырёх цепочек против таблиц пакетов (PO_GODAM «итого») и таблиц кругов (`REZ.csv` круга 13, `REZ_A.csv` круга 18); Σ разностей вкладов по годам = разность М17 full для каждой пары."""
    out, rz = [], {"G7d": (pd.read_csv(PR.REG / "krug_13/REZ.csv"), "G7d")} | {c: (pd.read_csv(PR.REG / "krug_18/REZ_A.csv"), c) for c in CEPI[1:]}
    for c in CEPI:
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
        for a, b in PARY:
            y = t[(t["razdel"] == "po_godam") & (t["period"] == SR.IMENA["full"]) & (t["h"] == h)]
            r = t[(t["razdel"] == "shest_chisel") & (t["period"] == SR.IMENA["full"]) & (t["h"] == h)][f"raznost_{a}_{b}"].iloc[0]
            out.append((f"по годам: Σ разностей вкладов {a}/{b} = разность М17 full h{h}", abs(float(y[f"vklad_raznost_{a}_{b}"].sum()) - float(r)), TOL))
    return out


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    t = tablica(soedinit({c: sreza_cepochki(c) for c in CEPI}))
    if check:
        same = OUT.exists() and _ravny(t, pd.read_csv(OUT))
        print(f"SRAVNENIE_K18.csv: {len(t)} строк — {'совпала' if same else 'РАСХОДИТСЯ'}")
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
