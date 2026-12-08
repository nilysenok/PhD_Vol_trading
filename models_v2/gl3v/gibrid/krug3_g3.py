"""Круг 3, лист Г (К05 — составной гибрид Г3): Г3 = В(Э(Д(пул))); таблицы, ряды основного числа, реестры листа.

`python3 -m models_v2.gl3v.gibrid.krug3_g3` — считает и пишет `docs/plany/gibrid/krug_3/g3/*.csv` и `data/regen/gl3v_gibrid/krug_3/g3/*.parquet`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет), сверяет A2 и три компоненты с кругом 1, D1 поверх A2 с кругом 2 (`sved`), правила пула
без Д с листом П (`pul`), утечку на настоящих рядах; rc 0 — всё совпало. `--tablicy` печатает таблицы шести чисел из записанных файлов.
Слои — `pravila_v` (Д по рядам пула, Э, В); пул и правила П — `pravila_p`; общие реестры не трогаются (свод — `svod_reestrov`).
Пометка всех чисел листа: «отбор по full на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3_tabl as T, metr, pravila_d as D, pravila_p as PP, pravila_v as V, puti, znach as Z
from .krug1 import GOR, _ravny

OUT_T, OUT_D = puti.REPO / "docs/plany/gibrid/krug_3/g3", puti.REPO / "data/regen/gl3v_gibrid/krug_3/g3"
PANEL_R, K1_DIR, K2_DIR = puti.REPO / "data/regen/gl3v_gibrid/panel_r", puti.REPO / "docs/plany/gibrid/krug_1", puti.REPO / "docs/plany/gibrid/krug_2"
EXTRA = ("div_s_gap_tp", "div_s_g2", "vyh_d", "vyh_tp")
TOCHKI_UTECHKI, KONEC_UTECHKI, TOCHKI_V = ("2018-07-02", "2021-03-15"), "2021-06-30", ("2025-05-16", "2025-09-12")  # пятницы перед сессией выходного дня: строки даты d стоят в ячейке, их цель — d + 1
TOL = 1e-9


def dannye(h: int, full: pd.DataFrame, t19: pd.DataFrame, period: str):
    """Строки и пул периода (как лист П круга 2) плюс признаки Д и В и зёрна LightGBM h5; T2019 — история 2017–2018 общего прогона + 2019 год ряда T2019."""
    cols = PP.sostav(h)
    base = ["ticker", "date", "tp", "rv", *EXTRA] + (K1.ZERNA if h == 5 else [])
    if period == "full":
        P = full[full["v_m17"]]
    else:
        b = t19[t19["v_m17"] & (t19["date"].dt.year == 2019)]
        cols = [c for c in cols if b[c].notna().all()]
        if not set(PP.BAZA) <= set(cols):
            raise ValueError("в T2019 нет базовой компоненты")
        P = pd.concat([full[full["v_m17"] & (full["date"].dt.year <= 2018)][base + cols], b[base + cols]], ignore_index=True)
    return P[base + cols].sort_values(["ticker", "date"]).reset_index(drop=True), cols


def schitat_ryady(df: pd.DataFrame, cols) -> tuple:
    """Все варианты листа на строках `df` (отсортирован по бумаге и дате): имя → прогнозы; сырые правила пула; множитель В и ячейки."""
    gap, g2 = df["div_s_gap_tp"].to_numpy(float), df["div_s_g2"].to_numpy(float)
    Fr = PP.Pul(df, cols).schitat().F
    if (gap == 1).any():  # слой Д: к каждому ряду пула (на h22 строк гэпа нет — слой пуст)
        dd = df.copy()
        dd[list(cols)] = V.sloj_d(df[list(cols)].to_numpy(float), gap, g2)
        Fd = PP.Pul(dd, cols).schitat().F
    else:
        Fd = Fr
    E, Ebd = V.ansambl(Fd), V.ansambl(Fr)
    yach, ti = V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"]), pd.Categorical(df["ticker"]).codes
    mn = lambda f: V.mnozhiteli(ti, df["date"], df["tp"], df["rv"], f, yach)  # noqa: E731
    (mE, nE), (mP, _) = mn(E), mn(Fd[:, PP.IMENA.index("P2_Wexp_ur")])
    out = {"A2": Fr[:, 0], "G3": E * mE, "G3_bez_V": E, "E_bez_D": Ebd, "D_posle_smesi": D.d1(Ebd, gap, g2), "G3_P2exp_ur": Fd[:, PP.IMENA.index("P2_Wexp_ur")] * mP}
    out |= {f"{p}_D": Fd[:, q] for q, p in enumerate(PP.IMENA)}
    out["D1_A2"] = D.d1(Fr[:, 0], gap, g2)  # D1 поверх A2 по кругу 2 (справочно и для сверки)
    return out, Fr, dict(m=mE, n=nE, yach=yach)


def panel(df: pd.DataFrame, out: dict, Fr: np.ndarray, vm: dict) -> pd.DataFrame:
    """Строки df с прогнозами вариантов `f_<имя>`, сырых правил пула `f_raw_<правило>` и слоем В (`v_yach`, `v_mnozh`, `v_n`)."""
    P = df[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in df if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp"]].copy()
    P = pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in out.items()}, index=P.index),
                   pd.DataFrame({f"f_raw_{p}": Fr[:, q] for q, p in enumerate(PP.IMENA)}, index=P.index)], axis=1)
    return P.assign(v_yach=vm["yach"], v_mnozh=vm["m"], v_n=vm["n"])


def ryady(Pf, Pt) -> dict:
    out = {}
    for per, P in (("full", Pf), ("T2019", Pt[Pt["date"].dt.year == 2019])):
        d = P[["ticker", "date", "tp"]].assign(f=P["f_G3"].to_numpy(), rv=P["rv"].to_numpy())
        d["loss"] = metr.qlike(d["f"], d["rv"])
        out[f"G3_{per}"] = d.reset_index(drop=True)
    return out


def schitat_gorizont(h: int) -> dict:
    """Всё по одному горизонту (процесс-исполнитель): варианты на full и на окне теста 2019, таблицы."""
    full, t19 = (pd.read_parquet(PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "T2019"))
    komp, res = K1.komponenty(h, full, t19), {}
    for per in ("full", "T2019"):
        df, cols = dannye(h, full, t19, per)
        res[per] = (panel(df, *schitat_ryady(df, cols)), cols)
    (Pf, cf), (Pt, ct) = res["full"], res["T2019"]
    dif = float("nan")
    if cf == ct:
        a, b, fc = Pf[Pf["date"].dt.year <= 2018], Pt[Pt["date"].dt.year <= 2018], [c for c in Pf if c.startswith("f_")]
        dif = float(np.abs(a[fc].to_numpy() - b[fc].to_numpy()).max()) if len(a) == len(b) else float("inf")
    return dict(h=h, komp=komp, rez=T.rez(h, Pf, Pt, komp), znach=T.znach(h, Pf, Pt), sloi=T.sloi(h, Pf, Pt, komp), vyh=T.vyhodnye(h, Pf, Pt),
                vklad=T.vklad_god_mes(h, Pf), vklad_dat=T.vklad_dat_h(h, Pf, komp), bez_dat=T.bez_dat(h, Pf, komp), ryady=ryady(Pf, Pt),
                dif_istorii=dif, pul={p: res[p][1] for p in res}, sverka=T.sverka_m17(h, Pf, Pt))


def schitat_vse() -> dict:
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(schitat_gorizont, GOR))
    cat = lambda k: [x for r in res for x in r[k]]  # noqa: E731
    rez = pd.DataFrame(cat("rez"))
    pop = T.popytki(rez)
    tab = {"REZ": rez, "ZNACH": pd.DataFrame(Z.s_holm(cat("znach"))), "SLOI": pd.DataFrame(cat("sloi")), "VYHODNYE": pd.concat([r["vyh"] for r in res], ignore_index=True),
           "VKLAD_GOD_MES": pd.concat([r["vklad"] for r in res]), "VKLAD_DATY": pd.concat([r["vklad_dat"] for r in res]),
           "BEZ_DAT": pd.DataFrame(cat("bez_dat")), "POPYTKI_g3": pop, "OTKRYTIYA_g3": T.otkrytiya(pop, K1_DIR.parent)}
    return dict(tab={k: v.reset_index(drop=True) for k, v in tab.items()}, ryady={f"{k}_h{r['h']}": v for r in res for k, v in r["ryady"].items()}, res=res)


def sverki(res) -> dict:
    """Макс. |Δ| М17 против прежних кругов: A2 и три компоненты (круг 1), D1 поверх A2 (круг 2, sved), правила пула без Д (круг 2, pul)."""
    a, k1 = pd.read_csv(K1_DIR / "REZ_A.csv"), pd.read_csv(K1_DIR / "KOMPONENTY.csv")
    sv, pul = pd.read_csv(K2_DIR / "sved/REZ.csv"), pd.read_csv(K2_DIR / "pul/REZ.csv")
    d = dict(osnova=0.0, komponenty=0.0, d1=0.0, pul=0.0)
    for r in res:
        for x in r["komp"]:
            y = k1[(k1["h"] == x["h"]) & (k1["period"] == x["period"]) & (k1["komponenta"] == x["komponenta"])].iloc[0]
            d["komponenty"] = max(d["komponenty"], abs(x["m17"] - y["m17"]), abs(x["m17_po_f"] - y["m17_po_f"]))
        for s in r["sverka"]:
            if s["rjad"] == "A2":
                e = a[(a["h"] == s["h"]) & (a["period"] == s["period"]) & (a["pravilo"] == "A2")]["m17"].iloc[0]
                d["osnova"] = max(d["osnova"], abs(s["m17"] - e))
            elif s["rjad"] == "D1_A2":
                e = sv[(sv["h"] == s["h"]) & (sv["osnova"] == "A2") & (sv["period"] == s["period"]) & (sv["pravilo"] == "D1")]["m17"].iloc[0]
                d["d1"] = max(d["d1"], abs(s["m17"] - e))
            else:
                e = pul[(pul["h"] == s["h"]) & (pul["period"] == s["period"]) & (pul["pravilo"] == s["rjad"])]["m17"].iloc[0]
                d["pul"] = max(d["pul"], abs(s["m17"] - e))
    return d


def utechka_real() -> dict:
    """Подмена rv (tp > d) и признаков (date > d): все варианты цепочки (h1, до июня 2021) и множитель слоя В на строках выходных сессий 2025 года."""
    full = pd.read_parquet(PANEL_R / "PANEL_R_full_h1.parquet")
    df, cols = dannye(1, full, None, "full")
    u = utechka(df[df["date"] <= KONEC_UTECHKI].reset_index(drop=True), cols, TOCHKI_UTECHKI)
    base = df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", *PP.BAZA]]
    return dict(cepochka=u, sloj_v=utechka_v(base, TOCHKI_V))


def utechka(df: pd.DataFrame, cols, daty) -> float:
    """Макс. |Δ| прогнозов всех вариантов на строках с датой ≤ d при подмене rv со строк tp > d и признаков (Д, В) со строк date > d: должно быть 0."""
    a, out = schitat_ryady(df, cols)[0], 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2 = df.copy()
        d2.loc[d2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
        pozzhe = d2["date"].to_numpy("datetime64[ns]") > d
        d2.loc[pozzhe, ["vyh_d", "vyh_tp", "div_s_gap_tp"]] = 1 - d2.loc[pozzhe, ["vyh_d", "vyh_tp", "div_s_gap_tp"]]
        d2.loc[pozzhe, "div_s_g2"] = d2.loc[pozzhe, "div_s_g2"] * 3.7 + 1e-4
        b = schitat_ryady(d2, cols)[0]
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, max(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a))
    return out


def utechka_v(df: pd.DataFrame, daty) -> float:
    """Множитель слоя В (f — геометрическое среднее трёх компонент): макс. |Δ| на строках с датой ≤ d при подмене rv со строк tp > d."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    ti, yach, f = pd.Categorical(df["ticker"]).codes, V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"]), np.exp(np.log(df[list(PP.BAZA)].to_numpy(float)).mean(axis=1))
    a = V.mnozhiteli(ti, df["date"], df["tp"], df["rv"], f, yach)[0]
    out = 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        rv = np.where(df["tp"].to_numpy("datetime64[ns]") > d, df["rv"].to_numpy() * 3.7, df["rv"].to_numpy())
        b = V.mnozhiteli(ti, df["date"], df["tp"], rv, f, yach)[0]
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, float(np.abs(a[ok] - b[ok]).max()))
    return out


def zapis_ili_sverka(R: dict, check: bool) -> bool:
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
        print(T.tablicy(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    R = schitat_vse()
    ok = zapis_ili_sverka(R, check)
    s, dif = sverki(R["res"]), [r["dif_istorii"] for r in R["res"]]
    print(f"A2: макс. |Δ| М17 против круга 1 = {s['osnova']:.2e}; три компоненты против круга 1 = {s['komponenty']:.2e}")
    print(f"D1 поверх A2 против круга 2 (sved): {s['d1']:.2e}; правила пула без Д против круга 2 (pul): {s['pul']:.2e}")
    print(f"история 2017–2018 теста 2019 против full (h1, h5, h22; NaN — пул другой): {dif}")
    ok &= all(v < TOL for v in s.values()) and all(x == 0.0 or np.isnan(x) for x in dif)
    if check:
        u = utechka_real()
        print(f"утечка (подмена rv с tp > d, признаков с date > d): цепочка h1 {u['cepochka']:.1e}; слой В, строки 2025 года {u['sloj_v']:.1e}")
        ok &= u["cepochka"] == 0.0 and u["sloj_v"] == 0.0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
