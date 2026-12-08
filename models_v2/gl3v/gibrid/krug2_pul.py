"""Круг 2, лист П (К02 — пул компонент): P1, P2×4, P4×2 и P-мета на расширенной панели; таблицы, ряды основного числа, реестры листа.

`python3 -m models_v2.gl3v.gibrid.krug2_pul` — считает и пишет `docs/plany/gibrid/krug_2/pul/*.csv` и `data/regen/gl3v_gibrid/krug_2/pul/*.parquet`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет), сверяет основу A2 и базовые компоненты с кругом 1, проверяет утечку на
настоящих рядах; rc 0 — всё совпало. `--tablicy` печатает таблицы шести чисел из записанных файлов; `--otchet` сверяет числа OTCHET.md с таблицами.
Общие реестры (`POPYTKI.csv`, `OTKRYTIYA.csv`) не трогаются: свои — `POPYTKI_pul.csv`, `OTKRYTIYA_pul.csv`.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1, metr, potolki as POT, pravila_p as PP, puti
from . import krug2_pul_otchet as O, krug2_pul_tabl as T
from .krug1 import GOR, _ravny

OUT_T, OUT_D = puti.REPO / "docs/plany/gibrid/krug_2/pul", puti.REPO / "data/regen/gl3v_gibrid/krug_2/pul"
PANEL_R, K1, REG = puti.REPO / "data/regen/gl3v_gibrid/panel_r", puti.REPO / "docs/plany/gibrid/krug_1", puti.REPO / "docs/plany/gibrid"
TOCHKI_UTECHKI = ("2018-07-02", "2021-03-15")
KONEC_UTECHKI = "2021-06-30"  # настоящие ряды для проверки утечки обрезаны по дате прогноза (счёт в ~3 раза короче)


def chitat(h: int):
    return (pd.read_parquet(PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "T2019"))


def dannye(h: int, full: pd.DataFrame, t19, period: str):
    """Строки и пул периода. full — строки v_m17 2017–2025. T2019 — история 2017–2018 общего прогона + строки 2019 года ряда T2019;
    в пуле только компоненты, у которых в 2019 году ряд T2019 есть на всех строках (остальные в прогон теста не входят)."""
    cols = PP.sostav(h)
    base = ["ticker", "date", "tp", "rv"]
    if period == "full":
        return full[full["v_m17"]][base + cols].reset_index(drop=True), cols
    b = t19[t19["v_m17"] & (t19["date"].dt.year == 2019)]
    cols = [c for c in cols if b[c].notna().all()]
    if not set(PP.BAZA) <= set(cols):
        raise ValueError("в T2019 нет базовой компоненты")
    a = full[full["v_m17"] & (full["date"].dt.year <= 2018)]
    return pd.concat([a[base + cols], b[base + cols]], ignore_index=True), cols


def ryady(Pf, Pt) -> dict:
    out = {}
    for per, P in (("full", Pf), ("T2019", Pt[Pt["date"].dt.year == 2019])):
        d = P[["ticker", "date", "tp"]].assign(f=P[f"f_{PP.META}"].to_numpy(), rv=P["rv"].to_numpy())
        d["loss"] = metr.qlike(d["f"], d["rv"])
        out[f"{PP.META}_{per}"] = d.reset_index(drop=True)
    return out


def schitat_gorizont(h: int) -> dict:
    """Всё по одному горизонту (процесс-исполнитель): правила на full и на окне теста 2019, значимость, справочные таблицы."""
    full, t19 = chitat(h)
    komp = krug1.komponenty(h, full, t19)
    run = {}
    for per in ("full", "T2019"):
        df, cols = dannye(h, full, t19, per)
        P = PP.Pul(df, cols)
        it = P.schitat()
        run[per] = (P, it, it.panel())
    Pf, Pt = run["full"][2], run["T2019"][2]
    pf, pt = run["full"][0], run["T2019"][0]
    dif = float("nan")  # история 2017–2018 теста 2019 = прогон full, если пул тот же
    if pf.cols == pt.cols:
        a, b = Pf[Pf["date"].dt.year <= 2018], Pt[Pt["date"].dt.year <= 2018]
        fc = [c for c in Pf if c.startswith("f_")]
        dif = float(np.abs(a[fc].to_numpy() - b[fc].to_numpy()).max()) if len(a) == len(b) else float("inf")
    ref = ["f_harj", "f_lgbm", "f_xgb", "f_A2", "f_P1", f"f_{PP.META}"]
    best = min((x for x in komp if x["period"] == "full"), key=lambda x: x["m17"])["komponenta"]
    vd = pd.concat([T.vklad_dat(Pf, f"f_{PP.META}").assign(ryad=PP.META), T.vklad_dat(Pf, f"f_{best}").assign(ryad=best)]).assign(h=h)
    return dict(h=h, komp=komp, rez=T.rez(h, Pf, Pt, komp), znach=T.znach(h, Pf, Pt), ryady=ryady(Pf, Pt), dif_istorii=dif,
                bez=[x for per in ("full", "T2019") for x in T.bez_odnoj(h, per, *run[per])], pul={p: run[p][0].cols for p in run},
                vesa=pd.concat([T.vesa(h, per, run[per][0], run[per][1]) for per in ("full", "T2019")]),
                vklad_dat=vd, vklad_god=POT.vklad(Pf, ref).assign(h=h))


def schitat_vse() -> dict:
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(schitat_gorizont, GOR))
    rez = pd.DataFrame([x for r in res for x in r["rez"]])
    bez = pd.DataFrame([x for r in res for x in r["bez"]])
    tab = {"REZ": rez, "ZNACH": T.s_holm([x for r in res for x in r["znach"]]), "BEZ_ODNOJ": bez, "LUCHSHIE": T.luchshie(rez),
           "VESA": pd.concat([r["vesa"] for r in res]), "VKLAD_DATY": pd.concat([r["vklad_dat"] for r in res])[["h", "ryad", "rang", "data", "vklad", "dolya"]],
           "VKLAD_GOD_MES": pd.concat([r["vklad_god"] for r in res])[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok"]]}
    pop = T.popytki(rez, bez)
    k1pop, k1otk = pd.read_csv(REG / "POPYTKI.csv"), pd.read_csv(REG / "OTKRYTIYA.csv")
    tab["POPYTKI_pul"], tab["OTKRYTIYA_pul"] = pop, T.otkrytiya(pop, k1pop, k1otk)
    tab = {k: v.reset_index(drop=True) for k, v in tab.items()}
    return dict(tab=tab, ryady={f"{k}_h{r['h']}": v for r in res for k, v in r["ryady"].items()}, res=res)


def sverka_kruga1(res) -> float:
    """Макс. |Δ| М17: основа A2 против REZ_A круга 1 и базовые компоненты против KOMPONENTY круга 1 (full, full без 2022, T2019, три горизонта)."""
    a, k = pd.read_csv(K1 / "REZ_A.csv"), pd.read_csv(K1 / "KOMPONENTY.csv")
    d = 0.0
    for r in res:
        for x in r["rez"]:
            if x["pravilo"] == "A2":
                d = max(d, abs(x["m17"] - a[(a["h"] == x["h"]) & (a["period"] == x["period"]) & (a["pravilo"] == "A2")]["m17"].iloc[0]))
        for x in r["komp"]:
            y = k[(k["h"] == x["h"]) & (k["period"] == x["period"]) & (k["komponenta"] == x["komponenta"])]
            d = max(d, abs(x["m17"] - y["m17"].iloc[0]), abs(x["m17_po_f"] - y["m17_po_f"].iloc[0]))
    return d


def utechka_real() -> dict:
    full, _ = chitat(22)
    df, cols = dannye(22, full, None, "full")
    return PP.proverka_utechki(df[df["date"] <= KONEC_UTECHKI], cols, TOCHKI_UTECHKI)


def zapis_ili_sverka(R: dict, check: bool) -> bool:
    """Пишет таблицы и ряды листа; при `check` ничего не пишет, а сверяет с записанным (True — всё совпало)."""
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    ok = True
    for k, v in R["tab"].items():
        f = OUT_T / f"{k}.csv"
        if check:
            same = f.exists() and _ravny(v, pd.read_csv(f))
            ok &= same
            print(f"{k}.csv: {len(v)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        else:
            v.to_csv(f, index=False)
    for k, v in R["ryady"].items():
        f = OUT_D / f"{k}.parquet"
        if check:
            ok &= f.exists() and _ravny(v, pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    return ok


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(O.tablicy())
        return 0
    if argv[1:] == ["--otchet"]:
        lishnie = O.sverka_otcheta()
        print("числа OTCHET.md не из таблиц:", lishnie or "нет")
        return 1 if lishnie else 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    R = schitat_vse()
    ok = zapis_ili_sverka(R, check)
    d1 = sverka_kruga1(R["res"])
    dif = [r["dif_istorii"] for r in R["res"]]
    print(f"основа и базовые компоненты против круга 1: макс. |Δ| М17 = {d1:.2e}")
    print(f"история 2017–2018 теста 2019 против full (h1, h5, h22; NaN — пул другой): {dif}")
    print("пул T2019:", {r["h"]: [c for c in r["pul"]["full"] if c not in r["pul"]["T2019"]] for r in R["res"]})
    ok &= d1 < 1e-9 and all(x == 0.0 or np.isnan(x) for x in dif)
    if check:
        u = utechka_real()
        print(f"утечка (подмена rv с tp > d, h22, даты {TOCHKI_UTECHKI}): веса {u['vesa']:.1e}, прогнозы {u['prognoz']:.1e}, выбор меты {u['meta']}")
        ok &= u["vesa"] == 0.0 and u["prognoz"] == 0.0 and u["meta"] == 0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
