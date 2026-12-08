"""Круг 11 (К14): Г11 = Г7п с Кр, Рс и Лч — односторонняя подтяжка к короткому горизонту (Кр), расхождение компонент как признак режима (Рс), поправка на разброс ошибок с полураспадом по горизонту (Лч); лестница, контроль, Г11п — цепочка принятых слоёв.

`python3 -m models_v2.gl3v.gibrid.krug11_g11` — считает и пишет `docs/plany/gibrid/krug_11/*.csv` и `data/regen/gl3v_gibrid/krug_11/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7п сверяет с рядами и REZ круга 7, Лч на h1 и h5 — с рядами Лп круга 9 (до 1e-9), проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г11, Г11п, Г7п и планки из записанных таблиц. Порядок: пул → ансамбль → Кр → Рс → слои выходных сессий и дивидендное слагаемое (`krug7_g7.cepochka7`: ДК, В4) → Лч последним.
Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug8_g8 as G8, krug9_g9 as G9, krug11_tabl as T, pravila_ea as EA, pravila_kr as PK, pravila_l as PL, pravila_lch as PLCH, pravila_p as PP, pravila_rs as PS, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_11"
K9_D = puti.REPO / "data/regen/gl3v_gibrid/krug_9"
TOL = 1e-9
OKNA_UTECHKI = {"2022-01-14": ("2021-04-01", "2022-03-31"), "2019-09-13": ("2018-01-02", "2019-12-31")}
TOCHKI_SLOI = ("2022-01-14", "2019-09-13", "2020-03-13", "2018-07-02")


def schitat_h(h: int, df: pd.DataFrame, cols) -> dict:
    """Все варианты К14 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, κ, γ и множитель Лч по строкам (`kappa_*`, `gamma_*`, `mlch_*`). Г7п — `cepochka7` (ДК, В4) поверх Э без Кр, Рс, Лч."""
    c = G6.kontekst(df)
    r0 = EA.pravila(G5.dd_df(df, cols), df, cols, bool((c["gap"] == 1).any()))
    E, E0 = EA.ansambli(r0, 0, 0)
    tid, date, tp, rv = c["a"]
    lnS, s2 = PK.ln_s(df, cols, h), PS.s2_ryada(df)
    cep = lambda E_, E0_: G7.cepochka7(E_, E0_, c, 1, 1)[0]  # noqa: E731
    K, R = PK.sloj_kr(date, tp, rv, tid, E, E0, lnS), PS.sloj_rs(date, tp, rv, tid, E, E0, s2)
    KR = PS.sloj_rs(date, tp, rv, tid, K["E"], K["E0"], s2)
    vhod = {(0, 0): (E, E0), (1, 0): (K["E"], K["E0"]), (0, 1): (R["E"], R["E0"]), (1, 1): (KR["E"], KR["E0"])}
    F, ex = {}, {}
    for imya, (kr, rs, lch) in T.SOSTAVY.items():
        f = cep(*vhod[(kr, rs)])
        if kr:
            ex[f"kappa_{imya}"] = K["kappa_row"]
        if rs:
            ex[f"gamma_{imya}"] = (KR if kr else R)["gamma_row"]
        if lch:
            L = PLCH.mnozhiteli_lch(date, tp, rv, f, h)
            f, ex[f"mlch_{imya}"] = f * L["m"], L["m"]
        F[imya] = f
    Kk, Rk = PK.sloj_kr(date, tp, rv, tid, E, E0, lnS, PK.SDVIG_KONTROL, K["kappa"]), PS.sloj_rs(date, tp, rv, tid, E, E0, s2, PS.SDVIG_KONTROL, R["gamma"])
    F["G11_Kr_k"], F["G11_Rs_k"] = cep(Kk["E"], Kk["E0"]), cep(Rk["E"], Rk["E0"])
    F["G11_Lch_k"] = F["G7p"] * PLCH.mnozhiteli_lch(date, tp, rv, F["G7p"], h, PL.SDVIG_KONTROL)["m"]
    return dict(F=F, ekstra=ex, cols=list(cols), s_cols=PK.stolbcy_s(cols, h))


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug11_y2026 as Y
        return Y.schitat_h(zad[1])
    _, h, per = zad
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    r = schitat_h(h, df, cols)
    return dict(P=G8.panel(df, r), cols=cols, s_cols=r["s_cols"])


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("y", h) for h in (22, 5, 1)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[("p", h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[("y", h)] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG)
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, y, itog["g11p"])
    tab["POPYTKI_k11"], tab["OTKRYTIYA_k11"] = T.popytki_otkrytiya(tab, K1.REG, itog["g11p"])
    ryady |= T.ryady_2026(y, itog["g11p"])
    return dict(tab=tab, ryady=ryady, R=R, y=y, itog=itog)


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


def sverka_lch_lp(S: dict) -> dict:
    """Лч (`f_G11_Lch`) против рядов Лп круга 9 (`G9_*.parquet`) на full, T2019 и Y2026: макс. относительное |Δ| f на h1 и h5 (должно быть 0) и на h22 (должно быть > 1e-6: полураспад 66 меняет ряд); несовпадение строк — бесконечность."""
    d, d22 = 0.0, 0.0
    for per in ("full", "T2019", "Y2026"):
        for h in GOR:
            P = S["y"][h]["P"] if per == "Y2026" else S["R"][per][h]["P"]
            P = P[P["date"].dt.year == {"T2019": 2019, "Y2026": 2026}[per]] if per != "full" else P
            old = pd.read_parquet(K9_D / f"G9_{per}_h{h}.parquet")
            if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
                return dict(f=float("inf"), f22=0.0)
            x = float(np.abs(P["f_G11_Lch"].to_numpy() / old["f"].to_numpy() - 1).max())
            if h == 22:
                d22 = max(d22, x)
            else:
                d = max(d, x)
    return dict(f=d, f22=d22)


def podmena11(df: pd.DataFrame, cols, d) -> pd.DataFrame:
    """`krug5_g5.podmena` (rv со строк tp > d ×3,7; признаки и ряды пула со строк date > d заменены), плюс каждая ячейка рядов пула со строк date > d умножена на свой случайный множитель (exp N(0; 0,3)):
    общий множитель строки не меняет ни ln S − ln F, ни s² (дисперсия ln компонент), и утечка через b и s̄² не была бы видна."""
    d2 = G5.podmena(df, cols, d)
    pz = d2["date"].to_numpy("datetime64[ns]") > d
    d2.loc[pz, list(cols)] = d2.loc[pz, list(cols)].to_numpy(float) * np.exp(np.random.default_rng(7).normal(0.0, 0.3, (int(pz.sum()), len(cols))))
    return d2


def razlichie(a: dict, b: dict, ok) -> float:
    """Макс. |Δ| по общим ключам словарей рядов на строках `ok` (контроль — по замыслу циклический — не сравнивается)."""
    return max([float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a if not k.endswith("_k")] or [0.0])


def utechka(df: pd.DataFrame, cols, daty, h: int) -> float:
    """Макс. |Δ| прогнозов всех вариантов (кроме контроля), κ, γ и множителя Лч на строках с датой ≤ d при подмене rv со строк tp > d и прогнозов, признаков, рядов пула со строк date > d: должно быть 0."""
    a, out = schitat_h(h, df, cols), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_h(h, podmena11(df, cols, d), cols)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, razlichie(a["F"], b["F"], ok), razlichie(a["ekstra"], b["ekstra"], ok))
    return out


def seria_kr_rs(x: pd.DataFrame, cols, h: int, kappa=None, gamma=None) -> dict:
    """Кр и Рс на всей истории по отдельности: Э⁰ — геометрическое среднее трёх компонент, Э = Э⁰ + g² на строках гэпа; оценка κ, γ (или заданные); ряды Э⁰*, Э* и параметры по строкам."""
    c = G6.kontekst(x)
    tid, date, tp, rv = c["a"]
    E0 = np.exp(np.log(x[list(PP.BAZA)].to_numpy(float)).mean(axis=1))
    E = E0 + c["g2"] * (c["gap"] == 1)
    T_ = len(np.unique(date))
    K = PK.sloj_kr(date, tp, rv, tid, E, E0, PK.ln_s(x, cols, h), kappa=None if kappa is None else np.full(T_, kappa))
    R = PS.sloj_rs(date, tp, rv, tid, E, E0, PS.s2_ryada(x), gamma=None if gamma is None else np.full(T_, gamma))
    return dict(K0=K["E0"], K=K["E"], kappa=K["kappa_row"], R0=R["E0"], R=R["E"], gamma=R["gamma_row"], E0=E0)


def utechka_kr_rs(df: pd.DataFrame, cols, h: int, daty) -> dict:
    """Кр и Рс (оценка κ, γ и принудительные κ = 0,5, γ = 1) на всей истории горизонта h: макс. |Δ| рядов на строках с датой ≤ d при подмене будущего; `aktiven` — принудительные ряды отличаются от Э⁰ больше 1e-6."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    var = dict(ocenka=dict(), prinud=dict(kappa=0.5, gamma=1.0))
    base = {k: seria_kr_rs(df, cols, h, **kw) for k, kw in var.items()}
    out = dict(ocenka=0.0, prinud=0.0, aktiven=float(max(np.abs(base["prinud"][k] / base["prinud"]["E0"] - 1).max() for k in ("K0", "R0")) > 1e-6))
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        pod = podmena11(df, cols, d)
        for k, kw in var.items():
            b = seria_kr_rs(pod, cols, h, **kw)
            out[k] = max(out[k], *(float(np.abs(base[k][s][ok] - b[s][ok]).max()) for s in ("K0", "K", "kappa", "R0", "R", "gamma")))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h5 и h22 (все варианты) в окнах вокруг 14.01.2022 и 13.09.2019; Кр и Рс на всей истории h5 и h22 (четыре даты: 14.01.2022, 13.09.2019, 13.03.2020, 02.07.2018); активность принудительных рядов."""
    out = {}
    for h in (5, 22):
        df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
        for d, (a, b) in OKNA_UTECHKI.items():
            sl = df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
            out[f"cepochka_h{h}_{d[:4]}"] = utechka(sl, cols, (d,), h)
        u = utechka_kr_rs(df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *cols]], cols, h, TOCHKI_SLOI)
        out |= {f"kr_rs_ocenka_h{h}": u["ocenka"], f"kr_rs_prinud_h{h}": u["prinud"], f"aktiven_h{h}": u["aktiven"]}
    return out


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
    d7 = G9.sverka_g7p(S)
    print(f"Г7п против рядов и REZ круга 7 (G7p_*.parquet, 9 срезов; М17 — 6): макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    dl = sverka_lch_lp(S)
    print(f"Лч против рядов Лп круга 9 (G9_*.parquet, full, т2019, 2026): h1 и h5 макс. отн. |Δ| f = {dl['f']:.2e}; h22 (полураспад 66) отличается на {dl['f22']:.2e}")
    ok &= dl["f"] < TOL and dl["f22"] > 1e-6
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, прогнозов, признаков и рядов пула с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
