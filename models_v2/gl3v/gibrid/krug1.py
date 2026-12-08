"""Круг 1 (Z03, карточка К01): прогон правил A1–A4, A-меты, значимости и потолков; пишет таблицы, ряды и реестры.

`python3 -m models_v2.gl3v.gibrid.krug1` — считает и пишет `docs/plany/gibrid/krug_1/*.csv`, `data/regen/gl3v_gibrid/krug_1/*.parquet`, дописывает реестры.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет), сверяет М17 компонент с SVERKA.md, проверяет утечку на настоящих рядах; rc 0 — всё совпало.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import metr, panel as PAN, potolki as POT, pravila_a as A, puti, znach as Z
from .smes import KOMP

KRUG, KARTOCHKA = 1, "K01"
OUT_T, OUT_D, REG = puti.REPO / "docs/plany/gibrid/krug_1", puti.REPO / "data/regen/gl3v_gibrid/krug_1", puti.REPO / "docs/plany/gibrid"
GOR, PERIODY = (1, 5, 22), ("full", "full_bez2022", "T2019")
CELI = {("full", 1): 0.292, ("full", 5): 0.469, ("full", 22): 0.678, ("T2019", 1): 0.207, ("T2019", 5): 0.293, ("T2019", 22): 0.310}
ZERNA = ["f_lgbm_z42", "f_lgbm_z43", "f_lgbm_z44"]
TOL = 1e-9


def m17_per(P: pd.DataFrame, col, period: str) -> float:
    if period == "T2019":
        return metr.m17(P, col, (2019, 2019))
    return metr.m17(P[P["date"].dt.year != 2022] if period == "full_bez2022" else P, col, (2017, 2025))


def komponenty(h: int, full: pd.DataFrame, t19: pd.DataFrame) -> list:
    """М17 трёх компонент на общем ядре панели (v_m17); LightGBM h5 — по зёрнам (число записки)."""
    rows = []
    for per in PERIODY:
        P = (t19 if per == "T2019" else full)
        P = P[P["v_m17"]]
        for c in KOMP:
            col = ZERNA if (c == "lgbm" and h == 5) else f"f_{c}"
            rows.append(dict(h=h, period=per, komponenta=c, m17=m17_per(P, col, per), m17_po_f=m17_per(P, f"f_{c}", per)))
    return rows


def rez_a(h, Pf, Pt, komp) -> list:
    best = {(r["period"]): min((x for x in komp if x["period"] == r["period"]), key=lambda x: x["m17"]) for r in komp}
    rows = []
    for per in PERIODY:
        P = Pt if per == "T2019" else Pf
        b = best[per]
        for imya in [p.imya for p in A.spisok_pravil()] + [A.META]:
            m = m17_per(P, f"f_{imya}", per)
            cel = CELI.get((per, h), np.nan)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def ryady(Pf, Pt) -> dict:
    out = {}
    for imya in (A.META, "A2"):
        for per, P in (("full", Pf), ("T2019", Pt[Pt["date"].dt.year == 2019])):
            d = P[["ticker", "date", "tp", "rv"]].assign(f=P[f"f_{imya}"].to_numpy())
            d["loss"] = metr.qlike(d["f"], d["rv"])
            out[f"{imya}_{per}"] = d.reset_index(drop=True)
    return out


def schitat_gorizont(h: int) -> dict:
    """Всё по одному горизонту (процесс-исполнитель): правила на full и на окне теста 2019, значимость, потолки."""
    full, t19 = pd.read_parquet(PAN.fajl("full", h)), pd.read_parquet(PAN.fajl("T2019", h))
    cols = ["ticker", "date", "tp", "rv"] + [f"f_{c}" for c in KOMP]
    itf, itt = A.schitat(full[full["v_m17"]][cols]), A.schitat(A.stroki_dlya_oceny(full, t19))
    Pf, Pt = itf.panel(), itt.panel()
    # история 2017–2018 теста 2019 = прогон full (то же окно известных строк): расхождение должно быть 0
    a, b = Pf[Pf["date"].dt.year <= 2018], Pt[Pt["date"].dt.year <= 2018]
    fc = [c for c in Pf if c.startswith("f_")]
    dif = float(np.abs(a[fc].to_numpy() - b[fc].to_numpy()).max()) if len(a) == len(b) else float("nan")
    komp = komponenty(h, full, t19)
    zn = []
    for imya in (A.META, "A2"):
        c = f"f_{imya}"
        zn += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)),
               dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
               dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    pot = POT.staticheskie(Pf) + POT.vybor(Pf) + POT.kalibrovka(Pf) + POT.kontrol_konstanta(Pf)
    vk, kr = POT.vklad(Pf, ["f_harj", "f_lgbm", "f_xgb", "f_A2", "f_A_meta"]), POT.korr(Pf)
    mes = [itf.mesyatsy.assign(h=h, period="full"), itt.mesyatsy[itt.mesyatsy["mesyac"] >= "2019-01"].assign(h=h, period="T2019")]
    return dict(h=h, komp=komp, rez=rez_a(h, Pf, Pt, komp), znach=zn, potolki=pot, vklad=vk.assign(h=h), korr=kr.assign(h=h),
                mesyatsy=pd.concat(mes), ryady=ryady(Pf, Pt), dif_istorii=dif)


def potolki_tablica(res, rez, komp) -> pd.DataFrame:
    rows = []
    for r in res:
        h = r["h"]
        a2 = next(x for x in rez if x["h"] == h and x["period"] == "full" and x["pravilo"] == "A2")["m17"]
        b = min((x for x in komp if x["h"] == h and x["period"] == "full"), key=lambda x: x["m17"])
        for p in r["potolki"]:
            w = p["w"] if p["w"] is not None else [np.nan] * 3
            rows.append(dict(h=h, potolok=p["potolok"], variant=p["variant"], m17=p["m17"], m17_A2=a2, luchshaya=b["komponenta"], m17_luchshej=b["m17"],
                             cel=CELI[("full", h)], ot_celi_pct=100 * (p["m17"] / CELI[("full", h)] - 1), ot_luchshej_pct=100 * (p["m17"] / b["m17"] - 1),
                             w_harj=w[0], w_lgbm=w[1], w_xgb=w[2]))
    return pd.DataFrame(rows)


def schitat_vse() -> dict:
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(schitat_gorizont, GOR))
    komp = [x for r in res for x in r["komp"]]
    rez = [x for r in res for x in r["rez"]]
    zn = pd.DataFrame(Z.s_holm([x for r in res for x in r["znach"]]))
    tab = {"REZ_A": pd.DataFrame(rez), "KOMPONENTY": pd.DataFrame(komp), "ZNACH_A": zn,
           "VESA_A_meta": pd.concat([r["mesyatsy"] for r in res])[["h", "period", "mesyac", "data", "izvestnyh_dat", "pravilo", "vesa", "m17_istorii", "w_harj", "w_lgbm", "w_xgb"]],
           "POTOLKI": potolki_tablica(res, rez, komp), "VKLAD_GOD_MES": pd.concat([r["vklad"] for r in res])[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok"]],
           "KORR_OSHIBOK": pd.concat([r["korr"] for r in res])[["h", "para", "god", "korr_obshch", "korr_po_bumagam", "n"]]}
    tab = {k: v.reset_index(drop=True) for k, v in tab.items()}
    seriya = {f"{k}_h{r['h']}": v for r in res for k, v in r["ryady"].items()}
    return dict(tab=tab, ryady=seriya, popytki=popytki(tab), dif=max(r["dif_istorii"] for r in res))


def popytki(tab) -> pd.DataFrame:
    rez, pot = tab["REZ_A"], tab["POTOLKI"]
    a = pd.DataFrame(dict(pravilo=rez["pravilo"], gorizont=rez["h"], period=rez["period"], m17=rez["m17"], pometka="по карточке"))
    b = pd.DataFrame(dict(pravilo=pot["potolok"] + "_" + pot["variant"], gorizont=pot["h"], period="full", m17=pot["m17"], pometka="потолок"))
    d = pd.concat([a, b], ignore_index=True)
    d.insert(0, "krug", KRUG)
    d.insert(1, "kartochka", KARTOCHKA)
    return d


def otkrytiya(pop: pd.DataFrame, nach: dict | None = None) -> pd.DataFrame:
    """Нарастающий счёт открытий full и T2019 по строкам попыток: пара «правило × период», число — пара × горизонт; full_bez2022 — срез full, отдельно не считается."""
    nach = nach or dict(pary=set(), chisla=0, full=0, t2019=0)
    seen, rows = set(nach["pary"]), []
    n = {"full": nach["full"], "T2019": nach["t2019"]}
    ch = {"full": 0, "T2019": 0}
    for r in pop[pop["period"].isin(["full", "T2019"])].sort_values(["period", "gorizont"], kind="stable").itertuples():
        par = (r.pravilo, r.period)
        if par not in seen:
            seen.add(par)
            n[r.period] += 1
        ch[r.period] += 1
        rows.append(dict(krug=r.krug, pravilo=r.pravilo, vid="потолок" if r.pometka == "потолок" else ("мета" if r.pravilo == A.META else "правило"),
                         period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"]))
    return pd.DataFrame(rows)


def _ravny(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        if a[c].dtype.kind == "f" or b[c].dtype.kind == "f":
            if not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=TOL, atol=TOL, equal_nan=True):
                return False
        elif not (a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all():
            return False
    return True


def reestr(path, df: pd.DataFrame, zapis: bool) -> bool:
    """Строки круга КРУГ — дописываются в конец (нумерация сквозная); уже есть — проверяются на совпадение, не переписываются."""
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    mine = old[old["krug"] == KRUG].drop(columns="nomer") if len(old) else old
    if len(mine):
        return _ravny(mine.reset_index(drop=True), df.reset_index(drop=True))
    if not zapis:
        return False  # проверка: строк круга в реестре нет
    start = int(old["nomer"].max()) if len(old) else 0
    new = df.copy()
    new.insert(0, "nomer", np.arange(start + 1, start + 1 + len(new)))
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
    return True


def sverka_komponent(komp: pd.DataFrame) -> float:
    """Макс. |Δ| М17 компонент против SVERKA_M17_OBSHCHIE.csv (full и T2019); больше 5e-7 — расхождение."""
    s = pd.read_csv(REG / "sverka/SVERKA_M17_OBSHCHIE.csv")
    d = 0.0
    for r in s[s["period"].isin(["full", "T2019"])].itertuples():
        for c in KOMP:
            x = komp[(komp["h"] == r.h) & (komp["period"] == r.period) & (komp["komponenta"] == c)]["m17"].iloc[0]
            d = max(d, abs(x - getattr(r, c)))
    return d


def utechka_real() -> dict:
    full = pd.read_parquet(PAN.fajl("full", 22))
    cols = ["ticker", "date", "tp", "rv"] + [f"f_{c}" for c in KOMP]
    return A.proverka_utechki(full[full["v_m17"]][cols], ["2018-07-02", "2021-03-15"])


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    R = schitat_vse()
    ok = True
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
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
            same = f.exists() and _ravny(v, pd.read_parquet(f))
            ok &= same
        else:
            v.to_parquet(f, index=False)
    if check:
        print(f"ряды parquet: {len(R['ryady'])} — {'совпали' if ok else 'проверь выше'}")
    pop = R["popytki"]
    for nm, df in (("POPYTKI.csv", pop), ("OTKRYTIYA.csv", otkrytiya(pop))):
        r = reestr(REG / nm, df, not check)
        ok &= r
        print(f"{nm}: {'ок' if r else 'РАСХОДИТСЯ'}")
    dk = sverka_komponent(R["tab"]["KOMPONENTY"])
    print(f"М17 компонент против SVERKA: макс. |Δ| = {dk:.2e}")
    print(f"история 2017–2018 теста 2019 против full: макс. |Δ| прогнозов = {R['dif']:.2e}")
    ok &= dk < 5e-7 and R["dif"] == 0.0
    if check:
        u = utechka_real()
        print(f"утечка (подмена rv с tp > d, h22, 2 даты): веса {u['vesa']:.1e}, прогнозы {u['prognoz']:.1e}, выбор меты {u['meta']}")
        ok &= u["vesa"] == 0.0 and u["prognoz"] == 0.0 and u["meta"] == 0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
