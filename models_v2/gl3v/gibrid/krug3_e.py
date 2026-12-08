"""Круг 3, лист Е (Z06, карточка К06): второй уровень — E1 (гамма-регрессия), E2 (бустинг), E-ср = среднее Б, E1, E2 в логарифмах.

`python3 -m models_v2.gl3v.gibrid.krug3_e` — считает и пишет `docs/plany/gibrid/krug_3/e/*.csv` и ряды E-ср `data/regen/gl3v_gibrid/krug_3/e/*.parquet`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет), сверяет М17 A2 и компонент с кругом 1, Б с D1 круга 2, историю теста 2019 с full, утечку на настоящих рядах; rc 0 — всё совпало.
Основа Б — D1 поверх A2 (без пула). Все числа несут пометку «отбор по full на уровне семейств». Правила — `pravila_e.py`.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import krug1 as K1, metr, panel as PAN, potolki as POT, pravila_e as E, puti, znach as Z

KRUG, KARTOCHKA = 3, "K06"
OUT_T, OUT_D = puti.REPO / "docs/plany/gibrid/krug_3/e", puti.REPO / "data/regen/gl3v_gibrid/krug_3/e"
K1_DIR, K2_SVED = puti.REPO / "docs/plany/gibrid/krug_1", puti.REPO / "docs/plany/gibrid/krug_2/sved"
PANEL_R = puti.REPO / "data/regen/gl3v_gibrid/panel_r"
GOR, PERIODY, TOL = K1.GOR, K1.PERIODY, 1e-9
IME, KONTR = ("A2", "B", "E1", "E2", "E_sr"), ("E1", "E2", "E_sr")
GODY, GODY_T19 = tuple(range(E.PERVYJ_GOD, 2026)), (2018, 2019)
POM = "отбор по full на уровне семейств"
OKNA = (("okno_2022_01_02", 2022, (1, 2)), ("okno_2020_02_03", 2020, (2, 3)))


def stroki(h: int):
    """Входы расчёта: full (`v_m17`) и окно теста 2019 — история 2017–2018 общего прогона плюс 2019 год ряда T2019."""
    full, t19 = (pd.read_parquet(PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "T2019"))
    a, b = full[full["v_m17"] & (full["date"].dt.year <= 2018)], t19[t19["v_m17"] & (t19["date"].dt.year == 2019)]
    return E.vhod(full[full["v_m17"]]), E.vhod(pd.concat([a, b], ignore_index=True))


def komponenty(h: int) -> list:
    return K1.komponenty(h, pd.read_parquet(PAN.fajl("full", h)), pd.read_parquet(PAN.fajl("T2019", h)))


def maska(P: pd.DataFrame, per: str):
    god = metr.okno(P, (2019, 2019) if per == "T2019" else (2017, 2025))
    return god & (P["date"].dt.year != 2022) if per == "full_bez2022" else god


def rez_h(h: int, Pf, Pt, komp, imena=IME) -> list:
    best = {per: min((x for x in komp if x["period"] == per), key=lambda x: x["m17"]) for per in PERIODY}
    rows = []
    for per in PERIODY:
        P, b = (Pt if per == "T2019" else Pf), best[per]
        base, god = K1.m17_per(P, "f_B", per), maska(P, per)
        for imya in imena:
            m, cel = K1.m17_per(P, f"f_{imya}", per), K1.CELI.get((per, h), np.nan)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, m17_osnovy=base, ot_osnovy=m - base, ot_osnovy_pct=100 * (m / base - 1), cel=cel,
                             ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"],
                             ot_luchshej_pct=100 * (m / b["m17"] - 1), strok_izm=int((god & ((P[f"f_{imya}"] - P["f_B"]).abs() > 0)).sum())))
    return rows


def znach_h(h: int, Pf, Pt):
    """E-ср против HAR-J (У-08) и справочно E1, E2, E-ср против основы Б (плюс — слой лучше основы)."""
    zn, zo = [], []
    for per, P, god, b in (("full", Pf, (2017, 2025), False), ("full_bez2022", Pf, (2017, 2025), True), ("T2019", Pt, (2019, 2019), False)):
        zn.append(dict(pravilo="E_sr", period=per, h=h, **Z.protiv_harj(P, "f_E_sr", h, god, bez_2022=b)))
        Q = P[P["date"].dt.year != 2022] if b else P
        for s in KONTR:
            zo.append(dict(sloj=s, period=per, h=h, **Z.dm(metr.d_t(Q, f"f_{s}", "f_B", god).to_numpy(), h), m17_sloj=metr.m17(Q, f"f_{s}", god), m17_osnova=metr.m17(Q, "f_B", god)))
    return zn, zo


def kontrol_h(h: int, Pf, Pt, Kf, Kt) -> list:
    """Контроль к2: те же модели на признаках, сдвинутых на 250 строк бумаги; выигрыш к Б обязан исчезнуть."""
    rows = []
    for per in PERIODY:
        P, K = (Pt, Kt) if per == "T2019" else (Pf, Kf)
        base = K1.m17_per(P, "f_B", per)
        for s in KONTR:
            m, k = K1.m17_per(P, f"f_{s}", per), K1.m17_per(K, f"f_{s}", per)
            rows.append(dict(h=h, period=per, pravilo=s, sdvig=E.SDVIG_K2, m17_B=base, m17_model=m, m17_k2=k, razn_model=m - base, razn_k2=k - base,
                             ostalos_pct=100 * (k - base) / (m - base) if m < base else np.nan))
    return rows


def vklad_god_mes(h: int, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Б, E1, E2, E-ср и разности к Б (минус — второй уровень помогает)."""
    v = POT.vklad(Pf, ["f_B", "f_E1", "f_E2", "f_E_sr"]).pivot_table(index=["god", "mes"], columns="ryad", values="vklad").reset_index()
    d = pd.DataFrame(dict(h=h, god=v["god"], mes=v["mes"], **{f"vklad_{k}": v[f"f_{k}"] for k in ("B", "E1", "E2", "E_sr")}))
    return d.assign(**{f"razn_{k}": d[f"vklad_{k}"] - d["vklad_B"] for k in KONTR})


def mnozhitel(h: int, Pf, vgm: pd.DataFrame) -> pd.DataFrame:
    """Средний множитель второго уровня (f / Б, простое среднее по строкам) по годам, месяцам и двум окнам; вклад — из `vgm`."""
    P = Pf[metr.okno(Pf, (2017, 2025))].assign(god=lambda x: x["date"].dt.year, mes=lambda x: x["date"].dt.month)

    def agg(x, srez, god, mes, kl):
        v = vgm[(vgm["god"] == god) & vgm["mes"].isin(kl)]
        return dict(h=h, srez=srez, god=god, mes=mes, strok=len(x), **{f"mnozh_{k}": x[f"m_{k}"].mean() for k in KONTR},
                    mnozh_geo_E_sr=float(np.exp(np.log(x["m_E_sr"]).mean())), vklad_B=v["vklad_B"].sum(), vklad_E_sr=v["vklad_E_sr"].sum(),
                    **{f"razn_{k}": v[f"razn_{k}"].sum() for k in KONTR})
    rows = [agg(x, "god", g, 0, [0]) for g, x in P.groupby("god")] + [agg(x, "mes", g, m, [m]) for (g, m), x in P.groupby(["god", "mes"])]
    for nm, g, ms in OKNA:
        rows.append(agg(P[(P["god"] == g) & P["mes"].isin(ms)], nm, g, 0, list(ms)))
    return pd.DataFrame(rows)


def vazhnost_h(h: int, imp: pd.DataFrame) -> pd.DataFrame:
    m = imp.groupby(["model", "priznak"], as_index=False)[["znachenie", "dolya"]].mean().assign(god=0)
    t = pd.concat([imp, m], ignore_index=True)
    t["rang"] = t.groupby(["model", "god"])["dolya"].rank(ascending=False, method="first").astype(int)
    return t.assign(h=h)[["h", "model", "god", "rang", "priznak", "znachenie", "dolya"]].sort_values(["model", "god", "rang"])


def ryady(Pf, Pt) -> dict:
    out = {}
    for per, P in (("full", Pf), ("T2019", Pt[Pt["date"].dt.year == 2019])):
        d = P[["ticker", "date", "tp", "rv"]].assign(f=P["f_E_sr"].to_numpy())
        d["loss"] = metr.qlike(d["f"], d["rv"])
        out[f"E_sr_{per}"] = d.reset_index(drop=True)
    return out


def schitat_h(h: int) -> dict:
    with threadpool_limits(1):
        (df, dt), komp = stroki(h), komponenty(h)
        itf, itt = E.schitat(df, GODY), E.schitat(dt, GODY_T19)
        kf, kt = E.schitat(df, GODY, E.SDVIG_K2).panel(), E.schitat(dt, GODY_T19, E.SDVIG_K2).panel()
    Pf, Pt = itf.panel(), itt.panel()
    a, b = Pf[Pf["date"].dt.year == 2018], Pt[Pt["date"].dt.year == 2018]
    dif = float(max(np.abs(a[f"f_{k}"].to_numpy() - b[f"f_{k}"].to_numpy()).max() for k in IME[1:])) if len(a) == len(b) else float("nan")
    zn, zo = znach_h(h, Pf, Pt)
    vgm = vklad_god_mes(h, Pf)
    return dict(h=h, komp=komp, rez=rez_h(h, Pf, Pt, komp), zn=zn, zo=zo, kon=kontrol_h(h, Pf, Pt, kf, kt), vgm=vgm, mn=mnozhitel(h, Pf, vgm),
                vaz=vazhnost_h(h, itf.vazhnost), ryady={f"{k}_h{h}": v for k, v in ryady(Pf, Pt).items()}, dif=dif)


def planki(rez: pd.DataFrame, zn: pd.DataFrame) -> pd.DataFrame:
    """Планки 0–3 по основному числу E-ср (блок Г-001): 0 — ниже лучшей компоненты на шести числах; 1 — 0,300/0,600/0,700 full; 2 — p дв. < 0,01 на трёх горизонтах; 3 — все шесть целей."""
    e = rez[(rez["pravilo"] == "E_sr") & rez["period"].isin(["full", "T2019"])]
    f = e[e["period"] == "full"].set_index("h")["m17"]
    p = zn[zn["period"] == "full"].set_index("h")["p2"]
    pl = [(0, "ниже лучшей компоненты на шести числах", int((e["ot_luchshej"] < 0).sum()), 6),
          (1, "0,300 / 0,600 / 0,700 на full", int(f[1] <= 0.300) + int(f[5] <= 0.600) + int(f[22] <= 0.700), 3),
          (2, "p двусторонний < 0,01 на трёх горизонтах (full)", int((p < 0.01).sum()), 3),
          (3, "все шесть целей таблицы", int((e["ot_celi"] <= 0).sum()), 6)]
    return pd.DataFrame([dict(planka=n, uslovie=u, vypolneno=k, iz=m, vzyata=int(k == m)) for n, u, k, m in pl])


def tablicy(res: list) -> dict:
    cat = lambda k: [x for r in res for x in r[k]]  # noqa: E731
    rez, zn = pd.DataFrame(cat("rez")), pd.DataFrame(Z.s_holm(cat("zn")))
    t = {"REZ": rez, "ZNACH": zn, "ZNACH_K_OSNOVE": pd.DataFrame(cat("zo")), "KONTROL_K2": pd.DataFrame(cat("kon")),
         "VKLAD_GOD_MES": pd.concat([r["vgm"] for r in res]), "MNOZHITEL_GOD_MES": pd.concat([r["mn"] for r in res]),
         "VAZHNOST": pd.concat([r["vaz"] for r in res]), "PLANKI": planki(rez, zn)}
    return {k: v.reset_index(drop=True) for k, v in t.items()}


def popytki(rez: pd.DataFrame, kon: pd.DataFrame) -> pd.DataFrame:
    """Все просмотренные числа: E1, E2, E-ср и их контроли к2 (Б — это D1 круга 2, в счёте листа Д)."""
    a = rez[rez["pravilo"].isin(KONTR)]
    d = pd.concat([pd.DataFrame(dict(pravilo=a["pravilo"], gorizont=a["h"], period=a["period"], m17=a["m17"], pometka=POM)),
                   pd.DataFrame(dict(pravilo=kon["pravilo"] + "_k2", gorizont=kon["h"], period=kon["period"], m17=kon["m17_k2"], pometka=POM + "; контроль к2"))], ignore_index=True)
    d = pd.DataFrame(dict(krug=KRUG, kartochka=KARTOCHKA, **{c: d[c] for c in d}))
    return d.assign(nomer=np.arange(1, len(d) + 1))[["nomer", *[c for c in d if c != "nomer"]]]


def otkrytiya(pop: pd.DataFrame) -> pd.DataFrame:
    o = K1.otkrytiya(pop.drop(columns="nomer"))
    o["vid"] = np.where(o["pravilo"].str.endswith("_k2"), "контроль", "правило")
    o["pometka"] = POM
    return o.assign(nomer=np.arange(1, len(o) + 1))[["nomer", *[c for c in o if c != "nomer"]]]


def sverka(res: list) -> dict:
    """Макс. |Δ| М17: A2 и компонент против круга 1 (REZ_A, KOMPONENTY), Б против D1 круга 2 (sved/REZ.csv, основа A2)."""
    ra, kp, sv = pd.read_csv(K1_DIR / "REZ_A.csv"), pd.read_csv(K1_DIR / "KOMPONENTY.csv"), pd.read_csv(K2_SVED / "REZ.csv")
    d = dict(A2=0.0, B=0.0, komp=0.0)
    for r in res:
        for x in r["rez"]:
            if x["pravilo"] == "A2":
                e = ra[(ra["h"] == x["h"]) & (ra["period"] == x["period"]) & (ra["pravilo"] == "A2")]["m17"].iloc[0]
                d["A2"] = max(d["A2"], abs(x["m17"] - e))
            if x["pravilo"] == "B":
                e = sv[(sv["h"] == x["h"]) & (sv["period"] == x["period"]) & (sv["osnova"] == "A2") & (sv["pravilo"] == "D1")]["m17"].iloc[0]
                d["B"] = max(d["B"], abs(x["m17"] - e))
        for x in r["komp"]:
            e = kp[(kp["h"] == x["h"]) & (kp["period"] == x["period"]) & (kp["komponenta"] == x["komponenta"])].iloc[0]
            d["komp"] = max(d["komp"], abs(x["m17"] - e["m17"]), abs(x["m17_po_f"] - e["m17_po_f"]))
    return d


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(schitat_h, GOR))
    T = tablicy(res)
    pop = popytki(T["REZ"], T["KONTROL_K2"])
    T |= {"POPYTKI_e": pop, "OTKRYTIYA_e": otkrytiya(pop)}
    ryd = {k: v for r in res for k, v in r["ryady"].items()}
    ok = True
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    for k, v in T.items():
        f = OUT_T / f"{k}.csv"
        if check:
            same = f.exists() and K1._ravny(v, pd.read_csv(f))
            ok &= same
            print(f"{k}.csv: {len(v)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        else:
            v.to_csv(f, index=False)
    for k, v in ryd.items():
        f = OUT_D / f"{k}.parquet"
        if check:
            ok &= f.exists() and K1._ravny(v, pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    s, dif = sverka(res), max(r["dif"] for r in res)
    print(f"М17 A2 против REZ_A.csv: {s['A2']:.2e}; компонент против KOMPONENTY.csv: {s['komp']:.2e}; Б против D1 круга 2: {s['B']:.2e}")
    print(f"история 2018 теста 2019 против full: макс. |Δ| прогнозов = {dif:.2e}")
    ok &= max(s.values()) < TOL and dif == 0.0
    if check:
        with threadpool_limits(1):
            u = {h: E.utechka(stroki(h)[0], ["2018-07-02", "2021-03-15"]) for h in (5, 22)}
        print(f"утечка (подмена rv с tp > d и признаков с date > d, h5/h22, 2 даты): макс. |Δ| прогнозов {u[5]:.1e} / {u[22]:.1e}")
        ok &= u[5] == 0.0 and u[22] == 0.0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
