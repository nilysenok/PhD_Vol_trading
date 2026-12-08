"""Круг 2, лист К (Z05, карточка К03): калибровка уровня и режимы — прогон правил C1–C4, C-меты, значимости и справочных таблиц.

`python3 -m models_v2.gl3v.gibrid.krug2_kalibr` — считает и пишет `docs/plany/gibrid/krug_2/kalibr/*.csv`, `data/regen/gl3v_gibrid/krug_2/kalibr/*.parquet`
(ряды C-меты: ticker, date, tp, f, rv, loss). Общие реестры POPYTKI.csv и OTKRYTIYA.csv не трогает: пишет POPYTKI_kalibr.csv и OTKRYTIYA_kalibr.csv.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); сверяет М17 основы A2 и базовых компонент с кругом 1 и проверяет утечку на настоящих рядах.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import metr, potolki as POT, pravila_c as C, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, _ravny, m17_per
from .smes import KOMP

KRUG, KARTOCHKA = 2, "K03"
POMETKA = "по карточке; список правил составлен после просмотра круга 1"
REG = puti.REPO / "docs/plany/gibrid"
OUT_T, OUT_D = REG / "krug_2/kalibr", puti.REPO / "data/regen/gl3v_gibrid/krug_2/kalibr"
PREDEL_CELI = pd.Timestamp("2026-02-27")
TOL_KRUG1 = 1e-9
ISTORIYA_T2019 = 2018


def fajl_r(period: str, h: int):
    return puti.REPO / f"data/regen/gl3v_gibrid/panel_r/PANEL_R_{period}_h{h}.parquet"


def vhod(h: int):
    """Строки full и окна теста 2019 (история 2017–2018 общего прогона + 2019 год ряда T2019) со всеми столбцами `KOLONKI`; охрана: цели не позже 27.02.2026."""
    full, t19 = pd.read_parquet(fajl_r("full", h)), pd.read_parquet(fajl_r("T2019", h))
    a, b = full[full["v_m17"]], t19[t19["v_m17"] & (t19["date"].dt.year == 2019)]
    cols = list(C.KOLONKI)
    dt = pd.concat([a[a["date"].dt.year <= ISTORIYA_T2019][cols], b[cols]], ignore_index=True)
    for d in (a[cols], dt):
        assert d["tp"].max() <= PREDEL_CELI, "в расчёт попали цели позже 27.02.2026"
    return a[cols].reset_index(drop=True), dt


def komponenty_krug1(h: int, per: str) -> pd.Series:
    k = pd.read_csv(REG / "krug_1/KOMPONENTY.csv")
    k = k[(k["h"] == h) & (k["period"] == per)]
    return k.loc[k["m17"].idxmin()]


def semejstvo(n: str):
    """(семейство, граница C4) варианта по имени."""
    if n == C.META:
        return "meta", "vybor"
    base, _, c4 = n.partition("_C4_")
    fam = "osnova" if n == "A2" else ("C4" if base == "A2" else base[:2])
    return fam, c4 or "net"


def rez_tablica(h: int, Pf, Pt, imena: list) -> list:
    rows = []
    for per in PERIODY:
        P = Pt if per == "T2019" else Pf
        base, b = m17_per(P, "f_A2", per), komponenty_krug1(h, per)
        cel = CELI.get((per, h), np.nan)
        for n in imena + [C.META]:
            m = m17_per(P, f"f_{n}", per)
            fam, c4 = semejstvo(n)
            rows.append(dict(h=h, period=per, variant=n, semejstvo=fam, c4=c4, m17=m, osnova_m17=base, k_osnove_pct=100 * (m / base - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], k_luchshej_pct=100 * (m / b["m17"] - 1),
                             cel=cel, k_celi_pct=100 * (m / cel - 1)))
    return rows


def znach_stroki(h: int, Pf, Pt) -> list:
    zn = []
    for imya in (C.META, "A2"):
        c = f"f_{imya}"
        zn += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)),
               dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
               dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return zn


def mnozhiteli_tablica(h: int, per: str, it: C.Itog, nach: str) -> pd.DataFrame:
    """Множители во времени: C1 — среднее/мин/макс m̂ по бумагам на первый день месяца; C2 — 12 ячеек; C3 — β по годам (1 января)."""
    R, rows = it.R, []
    j0s = np.unique(R.m0)
    for name, (m, ch) in it.tab["c1"].items():
        for j in j0s:
            for kl, v in (("sred", m[j].mean()), ("min", m[j].min()), ("max", m[j].max())):
                rows.append(dict(pravilo=name, data=str(R.D[j])[:10], klyuch=kl, znachenie=float(v), n=float(ch[j].mean())))
    for j, mh, n in it.tab["c2"]:
        rows += [dict(pravilo="C2", data=str(R.D[j])[:10], klyuch=C.imya_yachejki(c), znachenie=float(mh[c]), n=float(n[c])) for c in range(12)]
    for j, b0, beta, n in it.tab["c3"]:
        rows += [dict(pravilo="C3", data=str(R.D[j])[:10], klyuch=k, znachenie=float(v), n=float(n)) for k, v in zip(("b0",) + C.PRIZNAKI_C3, (b0, *beta))]
    d = pd.DataFrame(rows)
    d = d[d["data"] >= nach]
    return d.assign(h=h, period=per)[["h", "period", "pravilo", "data", "klyuch", "znachenie", "n"]]


def vklad_tablica(h: int, Pf, imena: list) -> pd.DataFrame:
    """Вклад вариантов в М17 по годам и месяцам (месяц 0 — год) и разность к основе A2 (минус — поправка помогла)."""
    v = POT.vklad(Pf, [f"f_{n}" for n in imena + [C.META]])
    v["ryad"] = v["ryad"].str.removeprefix("f_")
    a = v[v["ryad"] == "A2"].set_index(["god", "mes"])["vklad"]
    v["vklad_A2"] = a.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    v["razn_k_A2"] = v["vklad"] - v["vklad_A2"]
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "vklad_A2", "razn_k_A2"]]


def m17_podvyborki(L: pd.Series, tick: pd.Series) -> float:
    return float(L.groupby(tick).mean().mean())


def vyhodnye(h: int, Pf, imena: list) -> pd.DataFrame:
    """М17 основы и вариантов по годам на строках, где цель приходится на сессию выходного дня (vyh_tp = 1), и на остальных строках тех же лет."""
    ok = metr.okno(Pf, (2017, 2025))
    god = Pf["date"].dt.year
    godv = sorted(god[ok & (Pf["vyh_tp"] == 1)].unique())
    rows = []
    for n in imena + [C.META]:
        L = metr.poteri(Pf, f"f_{n}")
        for g in godv:
            for flag, nm in ((1, "vyhodnoj"), (0, "ostalnye")):
                m = ok & (god == g) & (Pf["vyh_tp"] == flag) & L.notna()
                rows.append(dict(h=h, variant=n, god=int(g), podvyborka=nm, n_strok=int(m.sum()), n_bumag=int(Pf.loc[m, "ticker"].nunique()),
                                 m17=m17_podvyborki(L[m], Pf.loc[m, "ticker"])))
    d = pd.DataFrame(rows)
    a = d[d["variant"] == "A2"].set_index(["god", "podvyborka"])["m17"]
    d["osnova_m17"] = a.reindex(pd.MultiIndex.from_frame(d[["god", "podvyborka"]])).to_numpy()
    d["k_osnove_pct"] = 100 * (d["m17"] / d["osnova_m17"] - 1)
    return d


def vybor_tablica(h: int, per: str, it: C.Itog, nach: str) -> pd.DataFrame:
    R = it.R
    rows = [dict(h=h, period=per, mesyac=str(R.D[j])[:7], data=str(R.D[j])[:10], izvestnyh_dat=int(R.nk[j]), variant=it.imena[s], m17_istorii=it.m17[j])
            for j, s in sorted(it.sel.items())]
    d = pd.DataFrame(rows)
    return d[d["data"] >= nach]


def ryad_meta(P: pd.DataFrame, per: str) -> pd.DataFrame:
    X = P if per == "full" else P[P["date"].dt.year == 2019]
    d = X[["ticker", "date", "tp", "rv"]].assign(f=X[f"f_{C.META}"].to_numpy())
    d["loss"] = metr.qlike(d["f"], d["rv"])
    return d[["ticker", "date", "tp", "f", "rv", "loss"]].reset_index(drop=True)


def schitat_gorizont(h: int) -> dict:
    """Всё по одному горизонту (процесс-исполнитель): варианты на full и на окне теста 2019, таблицы, ряды C-меты, сверка с кругом 1."""
    df_f, df_t = vhod(h)
    itf, itt = C.schitat(df_f), C.schitat(df_t)
    Pf, Pt = itf.panel(), itt.panel()
    fc = [c for c in Pf if c.startswith("f_") and c in Pt]
    a, b = Pf[Pf["date"].dt.year <= ISTORIYA_T2019], Pt[Pt["date"].dt.year <= ISTORIYA_T2019]
    dif = float(np.abs(a[fc].to_numpy() / b[fc].to_numpy() - 1).max()) if len(a) == len(b) else float("nan")
    komp = [dict(h=h, period=per, komponenta=c, m17=m17_per(Pt if per == "T2019" else Pf, f"f_{c}", per)) for per in PERIODY for c in KOMP]
    t19 = "2019-01-01"
    return dict(h=h, rez=rez_tablica(h, Pf, Pt, itf.imena), znach=znach_stroki(h, Pf, Pt), komp=komp, dif_istorii=dif,
                mnozh=pd.concat([mnozhiteli_tablica(h, "full", itf, "0"), mnozhiteli_tablica(h, "T2019", itt, t19)]),
                vyh=vyhodnye(h, Pf, itf.imena), vklad=vklad_tablica(h, Pf, itf.imena),
                vybor=pd.concat([vybor_tablica(h, "full", itf, "0"), vybor_tablica(h, "T2019", itt, t19)]),
                ryady={f"{C.META}_{per}_h{h}": ryad_meta(P, per) for per, P in (("full", Pf), ("T2019", Pt))})


def nachalo_otkrytij() -> dict:
    """Состояние счёта открытий на конец круга 1 (общий реестр, только чтение)."""
    o = pd.read_csv(REG / "OTKRYTIYA.csv")
    o = o[o["krug"] == 1]
    return dict(pary=set(zip(o["pravilo"], o["period"])), full=int(o["nakop_pary_full"].max()), t2019=int(o["nakop_pary_T2019"].max()),
                ch_full=int(o["nakop_chisla_full"].max()), ch_t2019=int(o["nakop_chisla_T2019"].max()))


def popytki(rez: pd.DataFrame) -> pd.DataFrame:
    """Строки попыток круга 2, лист К: все варианты кроме основы A2 (она — круг 1) и C-мета; три периода; нумерация локальная (сведёт дирижёр)."""
    r = rez[rez["variant"] != "A2"]
    d = pd.DataFrame(dict(krug=KRUG, kartochka=KARTOCHKA, pravilo=r["variant"], gorizont=r["h"], period=r["period"], m17=r["m17"], pometka=POMETKA))
    d.insert(0, "nomer", np.arange(1, len(d) + 1))
    return d.reset_index(drop=True)


def otkrytiya(pop: pd.DataFrame, nach: dict) -> pd.DataFrame:
    """Нарастающий счёт открытий full и T2019 от конца круга 1: пара «правило × период» (число — пара × горизонт); full_bez2022 — срез full."""
    seen, rows = set(nach["pary"]), []
    n, ch = {"full": nach["full"], "T2019": nach["t2019"]}, {"full": nach["ch_full"], "T2019": nach["ch_t2019"]}
    for r in pop[pop["period"].isin(["full", "T2019"])].sort_values(["period", "gorizont"], kind="stable").itertuples():
        if (r.pravilo, r.period) not in seen:
            seen.add((r.pravilo, r.period))
            n[r.period] += 1
        ch[r.period] += 1
        rows.append(dict(nomer=len(rows) + 1, krug=r.krug, pravilo=r.pravilo, vid="мета" if r.pravilo == C.META else "правило", period=r.period,
                         gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"], nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"]))
    return pd.DataFrame(rows)


def schitat_vse() -> dict:
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(schitat_gorizont, GOR))
    zn = pd.DataFrame(Z.s_holm([x for r in res for x in r["znach"]]))
    rez = pd.DataFrame([x for r in res for x in r["rez"]])
    tab = {"REZ": rez, "ZNACH": zn, "MNOZHITELI": pd.concat([r["mnozh"] for r in res]), "VYHODNYE": pd.concat([r["vyh"] for r in res]),
           "VKLAD_GOD_MES": pd.concat([r["vklad"] for r in res]), "VYBOR_C_meta": pd.concat([r["vybor"] for r in res])}
    pop = popytki(rez)
    tab["POPYTKI_kalibr"], tab["OTKRYTIYA_kalibr"] = pop, otkrytiya(pop, nachalo_otkrytij())
    tab = {k: v.reset_index(drop=True) for k, v in tab.items()}
    return dict(tab=tab, ryady={k: v for r in res for k, v in r["ryady"].items()}, komp=pd.DataFrame([x for r in res for x in r["komp"]]),
                dif=max(r["dif_istorii"] for r in res))


def sverka_krug1(tab: dict, komp: pd.DataFrame) -> float:
    """Макс. |Δ| М17 основы A2 (против REZ_A.csv) и трёх базовых компонент (против KOMPONENTY.csv, столбец m17_po_f) круга 1 на full, full без 2022 и тесте 2019."""
    a = pd.read_csv(REG / "krug_1/REZ_A.csv")
    a = a[a["pravilo"] == "A2"].set_index(["h", "period"])["m17"]
    r = tab["REZ"]
    r = r[r["variant"] == "A2"].set_index(["h", "period"])["m17"]
    d = float((r - a.reindex(r.index)).abs().max())
    k = pd.read_csv(REG / "krug_1/KOMPONENTY.csv").set_index(["h", "period", "komponenta"])["m17_po_f"]
    x = komp.set_index(["h", "period", "komponenta"])["m17"]
    return max(d, float((x - k.reindex(x.index)).abs().max()))


def utechka_real() -> dict:
    df_f, _ = vhod(22)
    return C.proverka_utechki(df_f, ["2018-07-02", "2021-03-15"])


def sverit(R: dict) -> bool:
    ok = True
    for k, v in R["tab"].items():
        f = OUT_T / f"{k}.csv"
        same = f.exists() and _ravny(v, pd.read_csv(f))
        ok &= same
        print(f"{k}.csv: {len(v)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
    same = all((OUT_D / f"{k}.parquet").exists() and _ravny(v, pd.read_parquet(OUT_D / f"{k}.parquet")) for k, v in R["ryady"].items())
    print(f"ряды parquet: {len(R['ryady'])} — {'совпали' if same else 'РАСХОДЯТСЯ'}")
    return ok and same


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    R = schitat_vse()
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    if check:
        ok = sverit(R)
    else:
        ok = True
        for k, v in R["tab"].items():
            v.to_csv(OUT_T / f"{k}.csv", index=False)
        for k, v in R["ryady"].items():
            v.to_parquet(OUT_D / f"{k}.parquet", index=False)
    dk = sverka_krug1(R["tab"], R["komp"])
    print(f"М17 основы A2 и компонент против круга 1: макс. |Δ| = {dk:.2e}")
    print(f"история 2017–2018 теста 2019 против full: макс. относит. |Δ| прогнозов = {R['dif']:.2e}")
    ok &= dk < TOL_KRUG1 and R["dif"] < 1e-12
    if check:
        u = utechka_real()
        print(f"утечка (подмена rv с tp > d, h22, 2 даты): множители {u['mnozh']:.1e}, прогнозы {u['prognoz']:.1e}, выбор меты {u['meta']}")
        ok &= u["mnozh"] == 0.0 and u["prognoz"] == 0.0 and u["meta"] == 0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
