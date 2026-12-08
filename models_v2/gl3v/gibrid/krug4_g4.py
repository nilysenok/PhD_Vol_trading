"""Круг 4 (К07): Г4 = В2(С(Э(Д(пул)))) — кризисный режим (слой С), множители выходных по бумагам (В2); таблицы, ряды, реестры, период по 03.02.2026.

`python3 -m models_v2.gl3v.gibrid.krug4_g4` — считает и пишет `docs/plany/gibrid/krug_4/*.csv` и `data/regen/gl3v_gibrid/krug_4/*.parquet`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г3 сверяет с рядами круга 3 (до 1e-9), проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г4 из записанных таблиц. Слои — `pravila_s` (С, С2), `pravila_v2` (В2), Г3 — `krug3_g3`. Пометка всех чисел: «отбор по full на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug4_tabl as T, metr, pravila_p as PP, pravila_s as SS, pravila_v as V, pravila_v2 as V2, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = puti.REPO / "docs/plany/gibrid/krug_4", puti.REPO / "data/regen/gl3v_gibrid/krug_4"
PANEL_R, G3_D = K3.PANEL_R, K3.OUT_D
EXTRA = K3.EXTRA + ("s_rynok_otkl",)
TOL = 1e-9
TOCHKI_S, KONEC_S = ("2019-08-14", "2020-04-07"), "2020-09-30"  # вторая дата — стресс с w > 0 (апрель 2020); данные до конца сентября 2020
TOCHKI_V2 = K3.TOCHKI_V
VARIANTY = ("A2", "G3", "G3_bez_V", "S_bez_V", "G3_S", "G3_V2", "G4", "G3_S2", "G3_k2")


def dannye(h: int, full: pd.DataFrame, t19: pd.DataFrame, period: str, extra=EXTRA):
    """Строки и пул периода — как `krug3_g3.dannye`, плюс s_rynok_otkl (и `extra`)."""
    cols = PP.sostav(h)
    base = ["ticker", "date", "tp", "rv", *extra] + (K1.ZERNA if h == 5 else [])
    if period == "full":
        P = full[full["v_m17"]]
    else:
        b = t19[t19["v_m17"] & (t19["date"].dt.year == 2019)]
        cols = [c for c in cols if b[c].notna().all()]
        if not set(PP.BAZA) <= set(cols):
            raise ValueError("в T2019 нет базовой компоненты")
        P = pd.concat([full[full["v_m17"] & (full["date"].dt.year <= 2018)][base + cols], b[base + cols]], ignore_index=True)
    return P[base + cols].sort_values(["ticker", "date"]).reset_index(drop=True), cols


def e_c2(df: pd.DataFrame, cols, out: dict, fl) -> np.ndarray:
    """Э с С2: восемь прогнозов правил на исправленных рядах, член P2_Wexp_ur заменён P2 с двумя наборами весов; геометрическое среднее."""
    gap, g2 = df["div_s_gap_tp"].to_numpy(float), df["div_s_g2"].to_numpy(float)
    dd = df.copy()
    if (gap == 1).any():
        dd[list(cols)] = V.sloj_d(df[list(cols)].to_numpy(float), gap, g2)
    Fd = np.column_stack([out[f"{p}_D"] for p in PP.IMENA])
    Fd[:, PP.IMENA.index("P2_Wexp_ur")] = SS.c2_prognoz(PP.Pul(dd, cols), fl)
    return V.ansambl(Fd)


def schitat_h(h: int, df: pd.DataFrame, cols, e1) -> dict:
    """Все варианты К07 на строках `df` одного горизонта (e1 — Э горизонта h1 на тех же строках; для h1 не нужен): прогнозы, w, ячейки, таблицы месяцев."""
    out, _, vm = K3.schitat_ryady(df, cols)
    E, ti = out["G3_bez_V"], pd.Categorical(df["ticker"]).codes
    a = (ti, df["date"], df["tp"], df["rv"])
    fl = SS.flagi(df["date"], df["s_rynok_otkl"])[0]
    flk2 = SS.flagi(df["date"], df["s_rynok_otkl"], SS.SDVIG_K2)[0]
    if h == 1:
        z = np.zeros(len(df))
        s, sk, E2 = dict(F=E, w=z, w_syroj=z, n=z.astype(int), mesyacy=pd.DataFrame()), dict(F=E), E
    else:
        f1 = SS.bystryj_prognoz(df, e1)
        s, sk, E2 = SS.sloj_s(*a, E, f1, fl), SS.sloj_s(*a, E, f1, flk2), e_c2(df, cols, out, fl)
    fv = lambda f: f * V.mnozhiteli(*a, f, vm["yach"])[0]  # noqa: E731
    m2 = lambda f: V2.mnozhiteli_bumag(*a, f, vm["yach"])  # noqa: E731
    m4 = m2(s["F"])
    F = {"A2": out["A2"], "G3": out["G3"], "G3_bez_V": E, "S_bez_V": s["F"], "G3_S": fv(s["F"]), "G3_V2": E * m2(E)[0], "G4": s["F"] * m4[0], "G3_S2": fv(E2), "G3_k2": fv(sk["F"])}
    ekstra = dict(stress=fl, w_s=s["w"], w_syroj=s["w_syroj"], n_s=s["n"], v_yach=vm["yach"], v2_mnozh=m4[0], v2_nb=m4[1], v2_obshch=m4[2])
    return dict(F=F, ekstra=ekstra, mesyacy=s["mesyacy"], cols=cols)


def panel(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки df с прогнозами вариантов `f_<имя>`, состоянием стресса, w и множителем В2."""
    P = df[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in df if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def schitat_period(dfs: dict) -> dict:
    """dfs: h → (df, cols), h = 1 первым; результат h → dict(P=панель, mesyacy, cols)."""
    res, e1 = {}, None
    for h in sorted(dfs):
        df, cols = dfs[h]
        r = schitat_h(h, df, cols, e1)
        res[h] = dict(P=panel(df, r), mesyacy=r["mesyacy"], cols=r["cols"])
        if h == 1:
            e1 = pd.DataFrame(dict(ticker=df["ticker"], date=df["date"], f=r["F"]["G3_bez_V"]))
    return res


def chitat(per: str) -> dict:
    full = {h: pd.read_parquet(PANEL_R / f"PANEL_R_full_h{h}.parquet") for h in GOR}
    t19 = {h: pd.read_parquet(PANEL_R / f"PANEL_R_T2019_h{h}.parquet") for h in GOR}
    return {h: dannye(h, full[h], t19[h], per) for h in GOR}


def myagkoe(per: str) -> dict:
    """Справочно, «мягкое правило» (К07, справочно 1): h22, Д по div_m_* (announce_pit ≤ d), LightGBM без дивидендного сигнала вместо f_lgbm; Д строгое с той же основой — рядом."""
    full = pd.read_parquet(PANEL_R / "PANEL_R_full_h22.parquet")
    t19 = pd.read_parquet(PANEL_R / "PANEL_R_T2019_h22.parquet")
    df, cols = dannye(22, full, t19, per, EXTRA + ("div_m_gap_tp", "div_m_g2"))
    d2 = df.copy()
    d2["f_lgbm"] = d2["f_lgbm_bs"]
    c2 = [c for c in cols if c != "f_lgbm_bs"]
    ob = K3.schitat_ryady(d2, c2)[0]
    d3 = d2.assign(div_s_gap_tp=d2["div_m_gap_tp"], div_s_g2=d2["div_m_g2"])
    om = K3.schitat_ryady(d3, c2)[0]
    P = df[["ticker", "date", "tp", "rv", *PP.BAZA]].assign(f_G3_lgbm_bs=ob["G3"], f_G3_myagkoe=om["G3"], f_G3_bez_V_myagkoe=om["G3_bez_V"])
    return dict(P=P, n_gap_m=int((d3["div_s_gap_tp"] == 1).sum()), n_gap_s=int((df["div_s_gap_tp"] == 1).sum()))


def zadacha(imya: str):
    """Задача процесса-исполнителя: full | T2019 (все горизонты), y2026, myagkoe_full, myagkoe_T2019."""
    if imya in ("full", "T2019"):
        dfs = chitat(imya)
        res = schitat_period(dfs)
        if imya == "T2019":
            res["potolki"] = pd.concat([T.potolki_t2019(h, *dfs[h], res[h]["P"]) for h in GOR], ignore_index=True)
        return res
    if imya == "y2026":
        from . import krug4_y2026 as Y
        return Y.schitat_2026()
    return myagkoe(imya.split("_")[1])


def schitat_vse() -> dict:
    zad = ["full", "T2019", "y2026", "myagkoe_full", "myagkoe_T2019"]
    with ProcessPoolExecutor(max_workers=3) as ex:
        R = dict(zip(zad, ex.map(zadacha, zad)))
    full = {h: pd.read_parquet(PANEL_R / f"PANEL_R_full_h{h}.parquet") for h in GOR}
    t19 = {h: pd.read_parquet(PANEL_R / f"PANEL_R_T2019_h{h}.parquet") for h in GOR}
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    return dict(tab=T.tablicy_vse(R, komp, K1.REG), ryady=T.ryady(R), R=R)


def zapis_ili_sverka(S: dict, check: bool) -> bool:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    ok = True
    for k, v in S["tab"].items():
        f = OUT_T / f"{k}.csv"
        if check:
            same = f.exists() and _ravny(v, pd.read_csv(f))
            ok &= same
            print(f"{k}.csv: {len(v)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        else:
            v.to_csv(f, index=False)
    for k, v in S["ryady"].items():
        f = OUT_D / f"{k}.parquet"
        if check:
            ok &= f.exists() and _ravny(v, pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    return ok


def sverka_g3(R: dict) -> float:
    """Макс. |Δ| Г3 (f) против рядов круга 3 `G3_{full,T2019}_h*.parquet` (full — все строки, T2019 — год 2019)."""
    d = 0.0
    for per in ("full", "T2019"):
        for h in GOR:
            P = R[per][h]["P"]
            P = P[P["date"].dt.year == 2019] if per == "T2019" else P
            old = pd.read_parquet(G3_D / f"G3_{per}_h{h}.parquet")
            if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
                return float("inf")
            d = max(d, float(np.abs(old["f"].to_numpy() - P["f_G3"].to_numpy()).max()))
    return d


def podmena(df: pd.DataFrame, cols, d) -> pd.DataFrame:
    """Копия df: rv со строк tp > d умножен на 3,7; признаки (Д, В, s_rynok_otkl) и ряды пула со строк date > d заменены."""
    d2 = df.copy()
    d2.loc[d2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
    pz = d2["date"].to_numpy("datetime64[ns]") > d
    d2.loc[pz, ["vyh_d", "vyh_tp", "div_s_gap_tp"]] = 1 - d2.loc[pz, ["vyh_d", "vyh_tp", "div_s_gap_tp"]]
    d2.loc[pz, "div_s_g2"] = d2.loc[pz, "div_s_g2"] * 3.7 + 1e-4
    d2.loc[pz, "s_rynok_otkl"] = d2.loc[pz, "s_rynok_otkl"] + 50.0
    d2.loc[pz, list(cols)] = d2.loc[pz, list(cols)] * 1.7
    return d2


def utechka(dfs: dict, daty) -> float:
    """Макс. |Δ| прогнозов всех вариантов на строках с датой ≤ d при подмене rv со строк tp > d и признаков (и рядов пула) со строк date > d: должно быть 0."""
    a, out = schitat_period(dfs), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_period({h: (podmena(df, cols, d), cols) for h, (df, cols) in dfs.items()})
        for h in dfs:
            ok = dfs[h][0]["date"].to_numpy("datetime64[ns]") <= d
            for k in a[h]["P"]:
                if (k.startswith("f_") and k != "f_G3_k2") or k in ("w_s", "v2_mnozh"):  # контроль к2 — не прогноз: циклический сдвиг берёт флаги из конца выборки (первые 250 дат)
                    out = max(out, float(np.abs(a[h]["P"][k].to_numpy(float)[ok] - b[h]["P"][k].to_numpy(float)[ok]).max()))
    return out


def utechka_v2(df: pd.DataFrame, daty) -> float:
    """Множитель В2 (f — геометрическое среднее трёх компонент): макс. |Δ| на строках с датой ≤ d при подмене rv со строк tp > d."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    ti, yach = pd.Categorical(df["ticker"]).codes, V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"])
    f, out = np.exp(np.log(df[list(PP.BAZA)].to_numpy(float)).mean(axis=1)), 0.0
    a = V2.mnozhiteli_bumag(ti, df["date"], df["tp"], df["rv"], f, yach)[0]
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        rv = np.where(df["tp"].to_numpy("datetime64[ns]") > d, df["rv"].to_numpy() * 3.7, df["rv"].to_numpy())
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, float(np.abs(a[ok] - V2.mnozhiteli_bumag(ti, df["date"], df["tp"], rv, f, yach)[0][ok]).max()))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h1 + h5 (все варианты, в том числе w слоя С) до сентября 2020, две даты (вторая — стресс); В2 — на строках выходных сессий 2025 года."""
    dfs = {}
    for h in (1, 5):
        df, cols = dannye(h, pd.read_parquet(PANEL_R / f"PANEL_R_full_h{h}.parquet"), None, "full")
        dfs[h] = (df[df["date"] <= KONEC_S].reset_index(drop=True), cols)
    full = pd.read_parquet(PANEL_R / "PANEL_R_full_h1.parquet")
    base = dannye(1, full, None, "full")[0][["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", *PP.BAZA]]
    return dict(cepochka=utechka(dfs, TOCHKI_S), sloj_v2=utechka_v2(base, TOCHKI_V2))


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(T.shest_chisel(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    S = schitat_vse()
    ok = zapis_ili_sverka(S, check)
    d3 = sverka_g3(S["R"])
    print(f"Г3 против рядов круга 3 (G3_*.parquet, 6 файлов × 3 горизонта): макс. |Δ| f = {d3:.2e}")
    ok &= d3 < TOL
    if check:
        u = utechka_real()
        print(f"утечка (подмена rv с tp > d, признаков и рядов пула с date > d): цепочка h1 + h5 {u['cepochka']:.1e}; слой В2, строки 2025 года {u['sloj_v2']:.1e}")
        ok &= u["cepochka"] == 0.0 and u["sloj_v2"] == 0.0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
