"""Круг 5 (К08): Г5 = К(В2(У(Э+(Д(пул))))) — расширенный ансамбль Э+ (P3, P2с), общий уровень У, календарный слой К; лестница, контроль к2, чувствительность D1 к задержке.

`python3 -m models_v2.gl3v.gibrid.krug5_g5` — считает и пишет `docs/plany/gibrid/krug_5/*.csv` и `data/regen/gl3v_gibrid/krug_5/*.parquet`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г3В2 сверяет с `krug_4/REZ.csv` (до 1e-9), D1 без задержки с Г3В2, проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г5 и Г5п из записанных таблиц. Слои — `pravila_p3` (P3, P2с), `pravila_u` (У), `pravila_v2` (В2), `pravila_k` (К); Д и ансамбль правил — `pravila_v`, `pravila_p`.
Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств». Все варианты — подмножества слоёв {Э+, У, К} поверх Г3В2 = В2(Э(Д(пул))).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import chtenie as C, krug1 as K1, krug3_g3 as K3, krug5_tabl as T, pravila_k as KK, pravila_p as PP, pravila_p3 as P3, pravila_u as U, pravila_v as V, pravila_v2 as V2, puti
from . import rasshir_kalendar as KL, rasshir_sbor as B, rasshir_sostoyanie as SS
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_5"
PANEL_R, K4_REZ = K3.PANEL_R, puti.REPO / "docs/plany/gibrid/krug_4/REZ.csv"
TOL = 1e-9
ZAD = 1, 2, 3  # задержки известности дивидендного решения, торговых дней
TOCHKI_UTECHKI, KONEC_UTECHKI, TOCHKI_SLOI = ("2018-07-02", "2021-03-15"), "2021-06-30", ("2025-05-16", "2025-09-12")


def dd_df(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Строки с рядами пула после слоя Д (F + g² на строках гэпа дня цели); гэпов нет — те же строки."""
    gap, g2 = df["div_s_gap_tp"].to_numpy(float), df["div_s_g2"].to_numpy(float)
    dd = df.copy()
    if (gap == 1).any():
        dd[list(cols)] = V.sloj_d(df[list(cols)].to_numpy(float), gap, g2)
    return dd


def pravila(dd: pd.DataFrame, cols) -> dict:
    """Десять прогнозов пула на строках `dd`: восемь правил К02 (`PP.IMENA`), P3 и P2с; Э (8) и Э+ (10); веса P3 по месяцам."""
    pul = PP.Pul(dd, cols)
    F8 = pul.schitat().F
    v3 = P3.vesa_p3(pul)
    f3, f2s = P3.prognoz_p3(pul, v3), P3.prognoz_p2s(pul, P3.vesa_p2s(pul))
    ves = pd.DataFrame([dict(mesyac=str(pul.R.D[j])[:7], izvestnyh_dat=int(pul.R.nk[j]), summa=float(w.sum()), w_max=float(w.max()), n_nenulevyh=int((w > 1e-6).sum())) for j, w in sorted(v3.items())])
    return dict(E=V.ansambl(F8), Eplus=V.ansambl(np.column_stack([F8, f3, f2s])), P3=f3, P2s=f2s, vesa_p3=ves)


def cepochka(E, a, yach, ex, kal, u: bool = False, k: bool = False, sdvig: int = 0, v2: bool = True):
    """Слои поверх ансамбля E в порядке К(В2(У(E))): (прогноз, составляющие). `a` = (ti, date, tp, rv); ex — строки вне слоя К (выходные сессии)."""
    f, ekstra = np.asarray(E, float), {}
    if u:
        m, n = U.mnozhitel_u(*a, f)
        f, ekstra = f * m, dict(u_m=m, u_n=n)
    if v2:
        f = f * V2.mnozhiteli_bumag(*a, f, yach)[0]
    if k:
        r = KK.sloj_k(*a, f, ex, kal, sdvig)
        f, ekstra = r["F"], ekstra | {f"k_{x}": r[x] for x in ("m1", "m2", "n1", "n2", "g_dow", "g_sob")}
    return f, ekstra


def v2_na_komponentah(dd: pd.DataFrame, cols, a, yach) -> pd.DataFrame:
    """Вариант порядка: В2 на уровне компонент — каждый ряд пула (после Д) умножен на свой множитель бумаги до оценки весов правил."""
    X = dd[list(cols)].to_numpy(float)
    m = np.column_stack([V2.mnozhiteli_bumag(*a, X[:, j], yach)[0] for j in range(X.shape[1])])
    d2 = dd.copy()
    d2[list(cols)] = X * m
    return d2


def schitat_h(h: int, df: pd.DataFrame, cols) -> dict:
    """Все варианты К08 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, составляющие слоёв, веса P3."""
    dd = dd_df(df, cols)
    r = pravila(dd, cols)
    a = (pd.Categorical(df["ticker"]).codes, df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]"), df["rv"].to_numpy(float))
    yach = V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"])
    ex = (df["vyh_d"].to_numpy() == 1) | (df["vyh_tp"].to_numpy() == 1)
    kal = KK.kalendar_dat(a[1], a[2])
    F, ekstra = {}, {}
    for imya, (e, u, k) in T.SOSTAVY.items():
        F[imya], ex_ = cepochka(r["Eplus" if e else "E"], a, yach, ex, kal, bool(u), bool(k))
        ekstra |= ex_ if imya == "G5" else {}
    F["G3_V2_k2"] = cepochka(r["E"], a, yach, ex, kal, False, True, KK.SDVIG_K2)[0]
    F["G5_k2"] = cepochka(r["Eplus"], a, yach, ex, kal, True, True, KK.SDVIG_K2)[0]
    r2 = pravila(v2_na_komponentah(dd, cols, a, yach), cols)
    F["G5_V2k"] = cepochka(r2["Eplus"], a, yach, ex, kal, True, True, 0, False)[0]
    F["E"], F["Eplus"], F["P3"], F["P2s"] = r["E"], r["Eplus"], r["P3"], r["P2s"]
    return dict(F=F, ekstra=ekstra, vesa=r["vesa_p3"], cols=list(cols))


def panel(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки df с прогнозами вариантов `f_<имя>` и составляющими цепочки Г5 (`u_*`, `k_*`)."""
    P = df[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in df if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def otlozhit(izvestno: pd.Series, kal, s: int) -> pd.Series:
    """Дата, с которой решение известно при задержке на s торговых дней: первая торговая дата ≥ даты известности, плюс s по календарю торговых дат `kal`."""
    kal = np.asarray(kal, "datetime64[ns]")
    j = np.searchsorted(kal, izvestno.to_numpy("datetime64[ns]")) + s
    return pd.Series(np.where(j < len(kal), kal[np.minimum(j, len(kal) - 1)], np.datetime64("2100-01-01")), index=izvestno.index)


def d1_zaderzhka(h: int, s: int) -> dict:
    """Г3В2 (full) при известности дивидендного решения, сдвинутой на s торговых дней (s = 0 — как в панели): М17, число строк гэпа, расхождение признаков панели при s = 0."""
    full, t19 = (pd.read_parquet(PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "T2019"))
    df, cols = K3.dannye(h, full, t19, "full")
    hist = SS.istoriya()
    ev, _ = B.sobytiya(hist)
    ev = ev[(ev["announce_pit"] <= C.GRANICA) & (ev["gap"] <= C.GRANICA)]  # позже 27.02.2026 событий в расчёт не берём
    kal = np.sort(hist["date"].unique())
    dv = KL.dividendy(df[["ticker", "date", "tp"]], ev, hist[["ticker", "date", "close"]], lambda e: otlozhit(e["announce_pit"], kal, s))
    d2 = df.assign(div_s_gap_tp=dv["gap_tp"].to_numpy(), div_s_g2=dv["g2"].to_numpy())
    pul = PP.Pul(dd_df(d2, cols), cols)
    E = V.ansambl(pul.schitat().F)
    a = (pd.Categorical(df["ticker"]).codes, df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]"), df["rv"].to_numpy(float))
    f = E * V2.mnozhiteli_bumag(*a, E, V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"]))[0]
    return dict(h=h, zaderzhka=s, m17=K1.m17_per(df[["ticker", "date", "tp", "rv"]].assign(f_x=f), "f_x", "full"), n_gap_strok=int((d2["div_s_gap_tp"] == 1).sum()),
                rash_gap=float(np.abs(d2["div_s_gap_tp"] - df["div_s_gap_tp"]).max()), rash_g2=float(np.abs(d2["div_s_g2"] - df["div_s_g2"]).max()))


def sverka_d1(R: dict) -> float:
    """Макс. отклонение D1 без задержки от панели: признаки гэпа (должно быть 0) и М17 против Г3В2 основного прогона."""
    d, out = R["d1"], 0.0
    for r in d[d["zaderzhka"] == 0].itertuples():
        out = max(out, r.rash_gap, r.rash_g2, abs(r.m17 - K1.m17_per(R["full"][r.h]["P"], "f_G3_V2", "full")))
    return out


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('d1', h, s) — Г3В2 при задержке известности дивидендного решения на s торговых дней."""
    if zad[0] == "p":
        _, h, per = zad
        full, t19 = (pd.read_parquet(PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "T2019"))
        df, cols = K3.dannye(h, full, t19, per)
        r = schitat_h(h, df, cols)
        return dict(P=panel(df, r), vesa=r["vesa"], cols=r["cols"])
    return d1_zaderzhka(zad[1], zad[2])


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("d1", h, s) for h in (5, 1) for s in (0, *ZAD)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(zadacha, zad))
    R = {z[1:]: r for z, r in zip(zad, res) if z[0] == "p"}
    R = {"full": {h: R[(h, "full")] for h in GOR}, "T2019": {h: R[(h, "T2019")] for h in GOR}, "d1": pd.DataFrame([r for z, r in zip(zad, res) if z[0] == "d1"])}
    full = {h: pd.read_parquet(PANEL_R / f"PANEL_R_full_h{h}.parquet") for h in GOR}
    t19 = {h: pd.read_parquet(PANEL_R / f"PANEL_R_T2019_h{h}.parquet") for h in GOR}
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady = T.tablicy_vse(R, komp, K1.REG)
    return dict(tab=tab, ryady=ryady, R=R)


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


def sverka_g3v2(rez: pd.DataFrame) -> float:
    """Макс. |Δ| М17 Г3В2 (строки REZ круга 5) против `krug_4/REZ.csv` (`G3_V2`): три горизонта × full, full без 2022, т2019."""
    k4 = pd.read_csv(K4_REZ)
    k4 = k4[k4["pravilo"] == "G3_V2"].set_index(["h", "period"])["m17"]
    mine = rez[rez["pravilo"] == "G3_V2"].set_index(["h", "period"])["m17"]
    if len(mine) != len(k4) or set(mine.index) != set(k4.index):
        return float("inf")
    return float(np.abs(mine.sort_index() - k4.sort_index()).max())


def podmena(df: pd.DataFrame, cols, d) -> pd.DataFrame:
    """Копия df: rv со строк tp > d умножен на 3,7; признаки (Д, выходные) и ряды пула со строк date > d заменены."""
    d2 = df.copy()
    d2.loc[d2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
    pz = d2["date"].to_numpy("datetime64[ns]") > d
    d2.loc[pz, ["vyh_d", "vyh_tp", "div_s_gap_tp"]] = 1 - d2.loc[pz, ["vyh_d", "vyh_tp", "div_s_gap_tp"]]
    d2.loc[pz, "div_s_g2"] = d2.loc[pz, "div_s_g2"] * 3.7 + 1e-4
    d2.loc[pz, list(cols)] = d2.loc[pz, list(cols)] * 1.7
    return d2


def utechka(df: pd.DataFrame, cols, daty) -> float:
    """Макс. |Δ| прогнозов всех вариантов (и P3, P2с) на строках с датой ≤ d при подмене rv со строк tp > d и признаков, рядов пула со строк date > d: должно быть 0."""
    a, out = schitat_h(1, df, cols)["F"], 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_h(1, podmena(df, cols, d), cols)["F"]
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, max(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a))
    return out


def utechka_sloi(df: pd.DataFrame, daty) -> float:
    """Слои У, В2 и К (f — геометрическое среднее трёх компонент) на всей истории, строки выходных сессий 2025 года: макс. |Δ| на строках с датой ≤ d при подмене rv со строк tp > d."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    f = np.exp(np.log(df[list(PP.BAZA)].to_numpy(float)).mean(axis=1))
    yach, ex = V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"]), (df["vyh_d"].to_numpy() == 1) | (df["vyh_tp"].to_numpy() == 1)

    def seria(rv):
        a = (pd.Categorical(df["ticker"]).codes, df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]"), rv)
        return cepochka(f, a, yach, ex, KK.kalendar_dat(a[1], a[2]), True, True)[0]

    base, out = seria(df["rv"].to_numpy(float)), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        rv = np.where(df["tp"].to_numpy("datetime64[ns]") > d, df["rv"].to_numpy() * 3.7, df["rv"].to_numpy())
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, float(np.abs(base[ok] - seria(rv)[ok]).max()))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h1 (все варианты) до июня 2021, две даты; слои У, В2, К — на всей истории h1, две даты 2025 года (строки выходных сессий)."""
    full = pd.read_parquet(PANEL_R / "PANEL_R_full_h1.parquet")
    df, cols = K3.dannye(1, full, None, "full")
    base = df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", *PP.BAZA]]
    return dict(cepochka=utechka(df[df["date"] <= KONEC_UTECHKI].reset_index(drop=True), cols, TOCHKI_UTECHKI), sloi=utechka_sloi(base, TOCHKI_SLOI + TOCHKI_UTECHKI))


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
    d4 = sverka_g3v2(S["tab"]["REZ"])
    d0 = sverka_d1(S["R"])
    print(f"Г3В2 против krug_4/REZ.csv (G3_V2, 9 срезов): макс. |Δ| М17 = {d4:.2e}; D1 без задержки против Г3В2 круга 5: {d0:.2e}")
    ok &= d4 < TOL and d0 < TOL
    if check:
        u = utechka_real()
        print(f"утечка (подмена rv с tp > d, признаков и рядов пула с date > d): цепочка h1 {u['cepochka']:.1e}; слои У, В2, К, строки 2025 года {u['sloi']:.1e}")
        ok &= u["cepochka"] == 0.0 and u["sloi"] == 0.0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
