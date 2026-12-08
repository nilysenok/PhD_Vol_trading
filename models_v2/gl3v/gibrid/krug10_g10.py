"""Круг 10 (К13): Г10 = Г7п с Р, М и Т — длинные горизонты как вход (Р), стягивание между бумагами (М), сглаживание во времени (Т); лестница, контроль М и Т, Г10п — цепочка принятых слоёв.

`python3 -m models_v2.gl3v.gibrid.krug10_g10` — считает и пишет `docs/plany/gibrid/krug_10/*.csv` и `data/regen/gl3v_gibrid/krug_10/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7п сверяет с рядами и REZ круга 7 (до 1e-9), проверяет утечку и сдвиг Р на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г10, Г10п, Г7п и планки из записанных таблиц. Порядок: пул (с Р) → ансамбль → М → Т → слои выходных сессий и дивидендное слагаемое (`krug7_g7.cepochka7`: ДК, В4).
Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug8_g8 as G8, krug9_g9 as G9, krug10_tabl as T, pravila_ea as EA, pravila_m as PM, pravila_p as PP, pravila_r as PR, pravila_t as PT, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_10"
TOL = 1e-9
OKNA_UTECHKI = {"2022-01-14": ("2021-04-01", "2022-03-31"), "2025-09-13": ("2025-01-01", "2025-09-30")}
TOCHKI_MT = ("2022-01-14", "2025-09-13", "2020-03-13", "2018-07-02")


def dobavit_r(h: int, df: pd.DataFrame, cols, period: str, pan=G7.pan7) -> tuple:
    """(df с Р, пул без Р, пул с Р, info): info — отброшенные столбцы Р и число заполненных одиночных пропусков. full — пропуск в Р длиннее одной строки отказ; T2019 и Y2026 — такой столбец вне пула."""
    if not PR.DRUGIE[h]:
        return df, list(cols), list(cols), dict(otbroshennye=[], zapolneno=0)
    d2 = PR.sobrat(h, df, {g: PR.istochnik(g, period, pan) for g in PR.DRUGIE[h]})
    if len(d2) != len(df):
        raise ValueError("строки пула изменились при сборе рядов Р")
    d2, nz = PR.zapolnit(h, d2)
    ok, bad = PR.otobrat(h, d2, period == "full")
    return d2, list(cols), list(cols) + ok, dict(otbroshennye=bad, zapolneno=nz)


def dannye10(h: int, period: str) -> tuple:
    """Строки и пулы периода full или T2019: (df, пул без Р, пул с Р, отброшенные столбцы Р)."""
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), period)
    return dobavit_r(h, df, cols, period)


def schitat_h(h: int, df: pd.DataFrame, cols, cols_r) -> dict:
    """Все варианты К13 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, λ и μ по строкам (`lam_*`, `mu_*`). Г7п — `cepochka7` (ДК, В4) поверх Э без М и Т (как в круге 9)."""
    c = G6.kontekst(df)
    nuzhen = bool((c["gap"] == 1).any())
    r0 = EA.pravila(G5.dd_df(df, cols), df, cols, nuzhen)
    rr = r0 if list(cols_r) == list(cols) else EA.pravila(G5.dd_df(df, cols_r), df, cols_r, nuzhen)
    tid, date, tp, rv = c["a"]
    cep = lambda E, E0: G7.cepochka7(E, E0, c, 1, 1)[0]  # noqa: E731
    F, ex, real = {}, {}, {}
    for imya, (r_, m, t) in T.SOSTAVY.items():
        E, E0 = EA.ansambli(rr if r_ else r0, 0, 0)
        if m:
            real[imya + "_m"] = M = PM.sloj_m(date, tp, rv, tid, E, E0)
            E, E0, ex[f"lam_{imya}"] = M["E"], M["E0"], M["lam_row"]
        if t:
            real[imya + "_t"] = Tm = PT.sloj_t(date, tp, rv, tid, E, E0)
            E, E0, ex[f"mu_{imya}"] = Tm["E"], Tm["E0"], Tm["mu_row"]
        F[imya] = cep(E, E0)
    E, E0 = EA.ansambli(r0, 0, 0)
    Mk = PM.sloj_m(date, tp, rv, tid, E, E0, PM.SDVIG_KONTROL, real["G10_M_m"]["lam"])
    nt = int(tid.max()) + 1
    Tk = PT.sloj_t(date, tp, rv, tid, E, E0, perm=(np.arange(nt) + 1) % nt, mu=real["G10_T_t"]["mu"])
    F["G10_M_k"], F["G10_T_k"] = cep(Mk["E"], Mk["E0"]), cep(Tk["E"], Tk["E0"])
    return dict(F=F, ekstra=ex, cols=list(cols_r))


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug10_y2026 as Y
        return Y.schitat_h(zad[1])
    _, h, per = zad
    df, cols, cols_r, info = dannye10(h, per)
    return dict(P=G8.panel(df, schitat_h(h, df, cols, cols_r)), cols=cols_r, **info)


def sdvig_tabl() -> pd.DataFrame:
    """Проверка сдвига (Д1) столбцов Р на full: h1 и h5 (в h22 Р пуст)."""
    p1 = G7.pan7("full", 1)[["ticker", "tp", "rv"]]
    out = []
    for h in (1, 5):
        df, _, _, _ = dannye10(h, "full")
        out.append(PR.proverka_sdviga(df, PR.imena(h), p1).assign(h=h))
    return pd.concat(out, ignore_index=True)


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("y", h) for h in (22, 5, 1)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[("p", h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[("y", h)] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG)
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, y, itog["g10p"])
    tab["POPYTKI_k10"], tab["OTKRYTIYA_k10"] = T.popytki_otkrytiya(tab, K1.REG, itog["g10p"])
    tab["SDVIG_R10"] = sdvig_tabl()
    ryady |= T.ryady_2026(y, itog["g10p"])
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


def razlichie(a: dict, b: dict, ok) -> float:
    """Макс. |Δ| по общим ключам словарей рядов на строках `ok` (контроль — по замыслу циклический — не сравнивается)."""
    return max([float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a if not k.endswith("_k")] or [0.0])


def podmena10(df: pd.DataFrame, cols, d) -> pd.DataFrame:
    """`krug5_g5.podmena` (rv со строк tp > d ×3,7; признаки и ряды пула со строк date > d заменены), плюс ряды пула строк date > d умножены на свой случайный множитель строки (0,6…1,6): при общем множителе
    отклонения бумаг от рыночного среднего не меняются, и утечка через рыночное среднее и a_i в слое М не видна."""
    d2 = G5.podmena(df, cols, d)
    pz = d2["date"].to_numpy("datetime64[ns]") > d
    d2.loc[pz, list(cols)] = d2.loc[pz, list(cols)].to_numpy(float) * np.random.default_rng(7).uniform(0.6, 1.6, (int(pz.sum()), 1))
    return d2


def utechka(df: pd.DataFrame, cols, cols_r, daty, h: int = 1) -> float:
    """Макс. |Δ| прогнозов всех вариантов (кроме контроля) и λ, μ на строках с датой ≤ d при подмене rv со строк tp > d и признаков, рядов пула (в том числе Р) со строк date > d: должно быть 0."""
    a, out = schitat_h(h, df, cols, cols_r), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_h(h, podmena10(df, cols_r, d), cols, cols_r)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, razlichie(a["F"], b["F"], ok), razlichie(a["ekstra"], b["ekstra"], ok))
    return out


def seria_mt(x: pd.DataFrame, lam=None, mu=None) -> dict:
    """М и Т на всей истории: Э⁰ — геометрическое среднее трёх компонент, Э = Э⁰ + g² на строках гэпа; оценка λ, μ (или заданные: 0,5 — принудительно активны); ряды Э⁰* и Э*."""
    c = G6.kontekst(x)
    tid, date, tp, rv = c["a"]
    E0 = np.exp(np.log(x[list(PP.BAZA)].to_numpy(float)).mean(axis=1))
    E = E0 + c["g2"] * (c["gap"] == 1)
    T_ = len(np.unique(date))
    M = PM.sloj_m(date, tp, rv, tid, E, E0, lam=None if lam is None else np.full(T_, lam))
    Tm = PT.sloj_t(date, tp, rv, tid, E, E0, mu=None if mu is None else np.full(T_, mu))
    return dict(M0=M["E0"], M=M["E"], T0=Tm["E0"], T=Tm["E"], lam=M["lam_row"], mu=Tm["mu_row"], E0=E0)


def utechka_mt(df: pd.DataFrame, daty) -> dict:
    """М и Т (оценка λ, μ и принудительные 0,5) на всей истории: макс. |Δ| рядов на строках с датой ≤ d при подмене будущего; `aktiven` — принудительные ряды отличаются от Э⁰ больше 1e-6."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    var = dict(ocenka=dict(), prinud=dict(lam=0.5, mu=0.5))
    base = {k: seria_mt(df, **kw) for k, kw in var.items()}
    out = dict(ocenka=0.0, prinud=0.0, aktiven=float(max(np.abs(base["prinud"][k] / base["prinud"]["E0"] - 1).max() for k in ("M0", "T0")) > 1e-6))
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        pod = podmena10(df, list(PP.BAZA), d)
        for k, kw in var.items():
            b = seria_mt(pod, **kw)
            out[k] = max(out[k], *(float(np.abs(base[k][s][ok] - b[s][ok]).max()) for s in ("M0", "M", "T0", "T", "lam", "mu")))
    return out


def utechka_r(df: pd.DataFrame, daty, h: int = 1) -> float:
    """Р: столбцы на строках с датой ≤ d не меняются при подмене прогнозов источников со строк date > d (×1,7); `df` — строки с ключом (ticker, date)."""
    src = {g: PR.istochnik(g, "full", G7.pan7) for g in PR.DRUGIE[h]}
    base, out = PR.sobrat(h, df, src), 0.0
    for d in daty:
        d = pd.Timestamp(d)
        s2 = {g: s.assign(**{c: np.where(s["date"] > d, s[c] * 1.7, s[c]) for c in s if c.startswith("f_")}) for g, s in src.items()}
        b = PR.sobrat(h, df, s2)
        ok = (df["date"] <= d).to_numpy()
        out = max(out, float(np.abs(base.loc[ok, PR.imena(h)].to_numpy() - b.loc[ok, PR.imena(h)].to_numpy()).max()))
    return out


def sverka_r() -> float:
    """Р против готовых столбцов панели h22 (`f_h5_*`): макс. |Δ| источника h5 и столбцов панели на общем ключе (должно быть 0 — ключ даты тот же)."""
    p22 = G7.pan7("full", 22)
    p22 = p22[p22["v_m17"]]
    s = PR.istochnik(5, "full", G7.pan7).rename(columns={f"f_{m}": f"f_h5_{m}" for m in PR.MODELI})
    m = p22[["ticker", "date", *[f"f_h5_{x}" for x in PR.MODELI]]].merge(s, on=["ticker", "date"], suffixes=("", "_s"), validate="one_to_one")
    return float(max(np.nanmax(np.abs(m[f"f_h5_{x}"] - m[f"f_h5_{x}_s"])) for x in PR.MODELI))


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h1 и h22 (все варианты) в окнах вокруг января 2022 и сентября 2025 (в h1 — с Р); М и Т на всей истории h1 (четыре даты); Р на настоящих источниках; Р против панели h22."""
    out = {}
    for h in (1, 22):
        df, cols, cols_r, _ = dannye10(h, "full")
        for d, (a, b) in OKNA_UTECHKI.items():
            sl = df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
            out[f"cepochka_h{h}_{d[:4]}"] = utechka(sl, cols, cols_r, (d,), h)
        if h == 1:
            u = utechka_mt(df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]], TOCHKI_MT)
            out |= {"mt_ocenka": u["ocenka"], "mt_prinud": u["prinud"], "aktiven_mt": u["aktiven"]}
            out["r_istochniki"] = utechka_r(df[["ticker", "date"]], TOCHKI_MT, 1)
    out["r_protiv_paneli_h22"] = sverka_r()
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
    sd = S["tab"]["SDVIG_R10"]
    print("сдвиг Р:", "; ".join(f"h{r.h} {r.stolbec} s{r.smax:+.0f} {r.verdikt}" for r in sd.itertuples()))
    ok &= bool((sd["smax"] != 1).all() and (sd["n"] > 0).all())  # максимум при s = +1 — утечка (`rasshir_sdvig.vyvod`)
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула и Р с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if k != "aktiven_mt") and u["aktiven_mt"] == 1.0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
