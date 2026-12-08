"""Круг 2, лист Д (Z05, карточка К04): сведения, известные заранее — дивидендный гэп (D1, D2) и заседание по ставке (D3), D-мета.

`python3 -m models_v2.gl3v.gibrid.krug2_sved` — считает и пишет `docs/plany/gibrid/krug_2/sved/*.csv` и ряды `data/regen/gl3v_gibrid/krug_2/sved/*.parquet`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет), сверяет М17 основы и компонент с кругом 1, единицы g² и rv с рядом K1s, утечку на настоящих рядах; rc 0 — всё совпало.
Основа — A2 (круг 1); для h22 — ещё A2_bs (LightGBM без дивидендного сигнала вместо `f_lgbm`). Правила известности: строгое `div_s_*` (кандидат), мягкое `div_m_*` — справочно.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import krug1 as K1, metr, panel as PAN, pravila_d as D, puti, znach as Z
from .smes import KOMP

KRUG, KARTOCHKA = 2, "K04"
OUT_T, OUT_D = puti.REPO / "docs/plany/gibrid/krug_2/sved", puti.REPO / "data/regen/gl3v_gibrid/krug_2/sved"
K1_DIR = puti.REPO / "docs/plany/gibrid/krug_1"
PANEL_R = puti.REPO / "data/regen/gl3v_gibrid/panel_r"
K1S = puti.UP / "PhD_Vol_trading_gl3v/data/regen/gl3v/T4/T4K1SH1.K1.full_h1.parquet"
GOR, PERIODY, OSNOVY = K1.GOR, K1.PERIODY, ("A2", "A2_bs")
POM, POM_M = "по карточке; список правил составлен после просмотра круга 1", "мягкое правило, не кандидат; справочно"
TOL = 1e-9
TOL_G2 = 0.10  # g² панели и K1s берут P_d из разных рядов закрытия: тот же масштаб — отличие не больше 10 % (ошибка единиц дала бы разы)


def fajl_r(period: str, h: int):
    return PANEL_R / f"PANEL_R_{period}_h{h}.parquet"


def osnovy_h(h: int) -> tuple:
    return OSNOVY if h == 22 else OSNOVY[:1]


def stroki(h: int, pref: str | None, osnova: str):
    """Входы расчёта (full, окно теста 2019): строки `v_m17`; T2019 — история 2017–2018 общего прогона плюс 2019 год ряда T2019 (как в круге 1)."""
    full, t19 = pd.read_parquet(fajl_r("full", h)), pd.read_parquet(fajl_r("T2019", h))
    a, b = full[full["v_m17"] & (full["date"].dt.year <= 2018)], t19[t19["v_m17"] & (t19["date"].dt.year == 2019)]
    out = []
    for P in (full[full["v_m17"]], pd.concat([a, b], ignore_index=True)):
        P = P.reset_index(drop=True)
        d = D.vhod(P, pref)
        if osnova == "A2_bs":
            d["f_lgbm"] = P["f_lgbm_bs"].to_numpy()
        out.append((P, d))
    return out


def m17_per(P: pd.DataFrame, col: str, period: str) -> float:
    return K1.m17_per(P, col, period)


def komponenty(h: int) -> list:
    return K1.komponenty(h, pd.read_parquet(PAN.fajl("full", h)), pd.read_parquet(PAN.fajl("T2019", h)))


def rez_h(h: int, osn: str, Pf, Pt, komp, imena=D.IMENA, suffix="") -> list:
    best = {per: min((x for x in komp if x["period"] == per), key=lambda x: x["m17"]) for per in PERIODY}
    rows = []
    for per in PERIODY:
        P, b = (Pt if per == "T2019" else Pf), best[per]
        base = m17_per(P, "f_A2", per)
        god = metr.okno(P, (2019, 2019) if per == "T2019" else (2017, 2025)) & ((P["date"].dt.year != 2022) if per == "full_bez2022" else True)
        for imya in imena:
            m, cel = m17_per(P, f"f_{imya}", per), K1.CELI.get((per, h), np.nan)
            izm = int((god & ((P[f"f_{imya}"] - P["f_A2"]).abs() > 0)).sum())
            rows.append(dict(h=h, osnova=osn, period=per, pravilo="osnova" if imya == "A2" else imya + suffix, m17=m, m17_osnovy=base, ot_osnovy=m - base,
                             ot_osnovy_pct=100 * (m / base - 1), cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), luchshaya=b["komponenta"],
                             m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), strok_izm=izm))
    return rows


def protiv_osnovy(P, col, h, god, bez_2022=False) -> dict:
    """DM слоя против своей основы A2 (справочно): ряд d_t той же записки, плюс — слой лучше основы."""
    P = P[P["date"].dt.year != 2022] if bez_2022 else P
    return Z.dm(metr.d_t(P, f"f_{col}", "f_A2", god).to_numpy(), h) | {"m17_sloj": metr.m17(P, f"f_{col}", god), "m17_osnova": metr.m17(P, "f_A2", god)}


def znach_h(h: int, osn: str, Pf, Pt, suffix: str):
    zn, zo = [], []
    for per, P, god, b in (("full", Pf, (2017, 2025), False), ("full_bez2022", Pf, (2017, 2025), True), ("T2019", Pt, (2019, 2019), False)):
        zn.append(dict(pravilo="D_meta" + suffix, period=per, h=h, **Z.protiv_harj(P, "f_D_meta", h, god, bez_2022=b)))
        for s in ("D1", "D2_poverh", "D3", "D_meta"):
            zo.append(dict(sloj=s + suffix, period=per, h=h, **protiv_osnovy(P, s, h, god, b)))
    return zn, zo


def top5(h: int, osn: str, per: str, P, sloj: str) -> list:
    god = (2019, 2019) if per == "T2019" else (2017, 2025)
    d = metr.d_t(P, "f_A2", f"f_{sloj}", god)
    tot, rows = float(d.sum()), []
    if tot == 0.0 and (d == 0.0).all():
        return rows  # слой пуст (D1 на h22 при строгом правиле): вклада по датам нет
    for r,(dt, v) in enumerate(d.reindex(d.abs().sort_values(ascending=False).index).head(5).items(), 1):
        rows.append(dict(h=h, osnova=osn, period=per, sloj=sloj, rang=r, data=str(pd.Timestamp(dt))[:10], vklad=float(v), dolya=float(v / tot) if tot else np.nan, vklad_vsego=tot))
    return rows


def vklad_god_mes(h: int, osn: str, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): слой минус основа; сумма по годам = ΔМ17."""
    from . import potolki as POT
    cols = ["f_A2", "f_D1", "f_D_meta"]
    v = POT.vklad(Pf, cols).pivot_table(index=["god", "mes"], columns="ryad", values="vklad").reset_index()
    return pd.DataFrame(dict(h=h, osnova=osn, god=v["god"], mes=v["mes"], vklad_A2=v["f_A2"], vklad_D1=v["f_D1"], vklad_D_meta=v["f_D_meta"],
                             razn_D1=v["f_D1"] - v["f_A2"], razn_D_meta=v["f_D_meta"] - v["f_A2"]))


def stroki_po_godam(h: int) -> pd.DataFrame:
    P = pd.read_parquet(fajl_r("full", h))
    P = P[P["v_m17"]].assign(god=lambda x: x["date"].dt.year)
    g = P.groupby("god").agg(strok=("rv", "size"), gap_tp_strogoe=("div_s_gap_tp", "sum"), okno_strogoe=("div_s_okno", "sum"), zasedanie_cbr=("cbr_okno", "sum"),
                             gap_tp_myagkoe=("div_m_gap_tp", "sum"), okno_myagkoe=("div_m_okno", "sum")).reset_index()
    tot = g.drop(columns="god").sum().to_frame().T.assign(god=0)
    return pd.concat([g, tot], ignore_index=True).astype(int).assign(h=h)[["h", "god", "strok", "gap_tp_strogoe", "okno_strogoe", "zasedanie_cbr", "gap_tp_myagkoe", "okno_myagkoe"]]


def edinicy(h: int, pn: pd.DataFrame) -> dict:
    """Единицы: rv и g² — дисперсия дневной лог-доходности. Строки гэпа дня цели (строгое правило); сверка g² и rv с рядом K1s (h1, соседняя копия)."""
    m = (pn["d_gap"] == 1).to_numpy()
    f0, g2, rv = pn.loc[m, "f_A2"].to_numpy(), pn.loc[m, "d_g2"].to_numpy(), pn.loc[m, "rv"].to_numpy()
    nan = float("nan")
    out = dict(h=h, strok_gep=int(m.sum()), med_rv=np.median(rv) if m.any() else nan, med_f0=np.median(f0) if m.any() else nan,
               med_g2=np.median(g2) if m.any() else nan, med_rv_na_g2=np.median(rv / g2) if m.any() else nan,
               doli_blizhe=np.mean(np.abs(np.log(rv / (f0 + g2))) < np.abs(np.log(rv / f0))) if m.any() else nan,
               strok_K1s=0, gep_K1s=0, mnozhestva_sovpali=-1, max_otn_dg2_K1s=nan, max_drv_K1s=nan)
    if h == 1 and K1S.exists():
        L = pd.read_parquet(K1S)[["ticker", "date", "y", "g2"]]
        x = pn[["ticker", "date", "rv", "d_g2", "d_gap"]].assign(g2p=lambda t: np.where(t["d_gap"] == 1, t["d_g2"], 0.0)).merge(L, on=["ticker", "date"], how="inner")
        z = x[x["g2"] > 0]
        out |= dict(strok_K1s=len(x), gep_K1s=len(z), mnozhestva_sovpali=int(((x["g2p"] > 0) == (x["g2"] > 0)).all()),
                    max_otn_dg2_K1s=float((z["g2p"] / z["g2"] - 1).abs().max()), max_drv_K1s=float((x["rv"] - x["y"]).abs().max()))
    return out


def ryady(Pf, Pt, suffix: str) -> dict:
    out = {}
    for per, P in (("full", Pf), ("T2019", Pt[Pt["date"].dt.year == 2019])):
        d = P[["ticker", "date", "tp", "rv"]].assign(f=P["f_D_meta"].to_numpy())
        d["loss"] = metr.qlike(d["f"], d["rv"])
        out[f"D_meta{suffix}_{per}"] = d.reset_index(drop=True)
    return out


def schitat_h(h: int) -> dict:
    komp = komponenty(h)
    R = dict(rez=[], myag=[], zn=[], zo=[], top=[], vgm=[], mes=[], ryady={}, ed=[], komp=komp)
    for osn in osnovy_h(h):
        sf = "_bs" if osn == "A2_bs" else ""
        (Rf, df), (Rt, dt) = stroki(h, None, osn)  # None — строгое правило (`pravila_d.PREFIKS`)
        itf, itt = D.schitat(df), D.schitat(dt)
        Pf, Pt = itf.panel(), itt.panel()
        R["rez"] += rez_h(h, osn, Pf, Pt, komp, suffix="")
        zn, zo = znach_h(h, osn, Pf, Pt, sf)
        R["zn"] += zn
        R["zo"] += zo
        for per, P, s in (("full", Pf, itf), ("T2019", Pt, itt)):
            R["top"] += top5(h, osn, per, P, "D1") + top5(h, osn, per, P, "D_meta")
        R["vgm"].append(vklad_god_mes(h, osn, Pf))
        R["mes"] += [itf.mesyatsy.assign(h=h, osnova=osn, period="full"), itt.mesyatsy[itt.mesyatsy["mesyac"] >= "2019-01"].assign(h=h, osnova=osn, period="T2019")]
        R["ryady"] |= {f"{k}_h{h}": v for k, v in ryady(Pf, Pt, sf).items()}
        if osn == "A2":
            R["ed"].append(edinicy(h, Pf))
        (Rf, dfm), (Rt, dtm) = stroki(h, "m", osn)
        mf, mt = D.schitat(dfm).panel(), D.schitat(dtm).panel()
        R["myag"] += [dict(r, pometka=POM_M) for r in rez_h(h, osn, mf, mt, komp, imena=D.IMENA[1:], suffix="_m")]
    return R


def tablicy(res: list) -> dict:
    cat = lambda k: [x for r in res for x in r[k]]  # noqa: E731
    rez = pd.DataFrame(cat("rez"))
    zn = pd.DataFrame(Z.s_holm(cat("zn")))
    t = {"REZ": rez, "ZNACH": zn, "ZNACH_K_OSNOVE": pd.DataFrame(cat("zo")), "VKLAD_DATY": pd.DataFrame(cat("top")),
         "VKLAD_GOD_MES": pd.concat(cat("vgm"), ignore_index=True), "MYAGKOE": pd.DataFrame(cat("myag")),
         "VKLYUCHENIE_D": pd.concat(cat("mes"), ignore_index=True)[["h", "osnova", "period", "mesyac", "data", "izvestnyh_dat", "vklad_D2", "vklad_D3", "D2_vklyuchen", "D3_vklyuchen"]],
         "STROKI_PO_GODAM": pd.concat([stroki_po_godam(h) for h in GOR], ignore_index=True), "EDINICY": pd.DataFrame(cat("ed")),
         "VKLAD_SLOEV": vklad_sloev(rez)}
    return {k: v.reset_index(drop=True) for k, v in t.items()}


def vklad_sloev(rez: pd.DataFrame) -> pd.DataFrame:
    """ΔМ17 каждого слоя по отдельности: к основе A2 и к D1 (D2 и D3 стоят поверх D1)."""
    p = rez.pivot_table(index=["h", "osnova", "period"], columns="pravilo", values="m17").rename(columns={"osnova": "m17_osn"}).reset_index()
    rows = []
    for r in p.itertuples():
        for s in ("D1", "D2_vmesto", "D2_poverh", "D3", "D_meta"):
            rows.append(dict(h=r.h, osnova=r.osnova, period=r.period, sloj=s, razn_k_osnove=getattr(r, s) - r.m17_osn, razn_k_D1=getattr(r, s) - r.D1))
    return pd.DataFrame(rows)


def popytki(rez: pd.DataFrame, myag: pd.DataFrame) -> pd.DataFrame:
    r = rez[(rez["pravilo"] != "osnova") | (rez["osnova"] == "A2_bs")].copy()
    r["pravilo"] = np.where(r["pravilo"] == "osnova", "A2_bs", np.where(r["osnova"] == "A2_bs", r["pravilo"] + "_bs", r["pravilo"]))
    m = myag.copy()
    m["pravilo"] = np.where(m["osnova"] == "A2_bs", m["pravilo"] + "_bs", m["pravilo"])
    d = pd.concat([r.assign(pometka=POM), m], ignore_index=True)
    d = pd.DataFrame(dict(krug=KRUG, kartochka=KARTOCHKA, pravilo=d["pravilo"], gorizont=d["h"], period=d["period"], m17=d["m17"], pometka=d["pometka"]))
    d.insert(0, "nomer", np.arange(1, len(d) + 1))
    return d


def otkrytiya(pop: pd.DataFrame) -> pd.DataFrame:
    o = K1.otkrytiya(pop.drop(columns="nomer"))
    o["vid"] = np.where(o["pravilo"].str.endswith("_m") | o["pravilo"].str.endswith("_m_bs"), "справочно", np.where(o["pravilo"].str.startswith("D_meta"), "мета", "правило"))
    o.insert(0, "nomer", np.arange(1, len(o) + 1))
    return o


def sverka_s_krugom1(res: list) -> dict:
    """Макс. |Δ| М17 основы A2 (REZ_A.csv) и трёх компонент (KOMPONENTY.csv; по f и по зёрнам) против круга 1."""
    ra, kp = pd.read_csv(K1_DIR / "REZ_A.csv"), pd.read_csv(K1_DIR / "KOMPONENTY.csv")
    dz = dk = 0.0
    for r in res:
        for x in r["rez"]:
            if x["osnova"] == "A2" and x["pravilo"] == "osnova":
                e = ra[(ra["h"] == x["h"]) & (ra["period"] == x["period"]) & (ra["pravilo"] == "A2")]["m17"].iloc[0]
                dz = max(dz, abs(x["m17"] - e))
        for x in r["komp"]:
            e = kp[(kp["h"] == x["h"]) & (kp["period"] == x["period"]) & (kp["komponenta"] == x["komponenta"])].iloc[0]
            dk = max(dk, abs(x["m17"] - e["m17"]), abs(x["m17_po_f"] - e["m17_po_f"]))
    return dict(osnova=dz, komponenty=dk)


def utechka_real() -> dict:
    out = {}
    for h in (5, 22):
        (Pf, df), _ = stroki(h, None, "A2")
        out[h] = D.utechka(df, ["2018-07-02", "2021-03-15"])
    return out


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    res = [schitat_h(h) for h in GOR]
    T = tablicy(res)
    pop = popytki(T["REZ"], T["MYAGKOE"])
    T |= {"POPYTKI_sved": pop, "OTKRYTIYA_sved": otkrytiya(pop)}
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
    s = sverka_s_krugom1(res)
    e = T["EDINICY"]
    print(f"М17 основы A2 против REZ_A.csv: макс. |Δ| = {s['osnova']:.2e}; компонент против KOMPONENTY.csv: {s['komponenty']:.2e}")
    print(f"единицы: медиана rv/g² на строках гэпа h1/h5 = {e['med_rv_na_g2'].iloc[0]:.3f}/{e['med_rv_na_g2'].iloc[1]:.3f}; против K1s (h1): строк гэпа {int(e['strok_gep'].iloc[0])} "
          f"против {int(e['gep_K1s'].iloc[0])}, множества совпали: {int(e['mnozhestva_sovpali'].iloc[0])}, max|Δg²|/g² = {e['max_otn_dg2_K1s'].iloc[0]:.3f}, max|Δrv| = {e['max_drv_K1s'].iloc[0]:.1e}")
    ok &= s["osnova"] < TOL and s["komponenty"] < TOL
    ok &= (not K1S.exists()) or (e["mnozhestva_sovpali"].iloc[0] == 1 and e["max_otn_dg2_K1s"].iloc[0] < TOL_G2 and e["max_drv_K1s"].iloc[0] == 0.0)
    if check:
        u = utechka_real()
        izv = sum(D.proverka_izvestnosti(P, d) for h in GOR for (P, d) in [stroki(h, None, "A2")[0]])
        print(f"утечка (подмена rv с tp > d, h5/h22, 2 даты): макс. |Δ| прогнозов {u[5]:.1e} / {u[22]:.1e}; несовпадений со строгим правилом известности: {izv}")
        ok &= u[5] == 0.0 and u[22] == 0.0 and izv == 0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
