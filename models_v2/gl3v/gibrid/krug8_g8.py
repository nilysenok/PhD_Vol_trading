"""Круг 8 (К11): Г8 = Л(+Ар(Эа(Г7п))) — арифметический ансамбль (Эа), два правила в уровнях (+Ар), поправка на разброс ошибок (Л) поверх Г7п = В4(ДК(Э+(Д(пул)))); лестница, Л2, контроль Л.

`python3 -m models_v2.gl3v.gibrid.krug8_g8` — считает и пишет `docs/plany/gibrid/krug_8/*.csv` и `data/regen/gl3v_gibrid/krug_8/*.parquet`; панели — `panel_r7` (`rasshir7`).
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7п сверяет с рядами и REZ круга 7 (до 1e-9), проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г8, Г8п, Г7п и планки из записанных таблиц. Слои — `pravila_ea` (Эа, A1, P1а), `pravila_l` (Л, Л2); основа — `krug7_g7.cepochka7` (ДК, В4), `pravila_dv` (Э⁰, ДВ).
Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств». Все варианты — подмножества слоёв {Эа, +Ар, Л} поверх Г7п = `G7_DK_V4` круга 7 (без О).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug8_tabl as T, pravila_ea as EA, pravila_l as PL, pravila_p as PP, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_8"
PANEL_R7, K7_T, K7_D = G7.PANEL_R7, G7.OUT_T, G7.OUT_D
TOL = 1e-9
TOCHKI_UTECHKI = ("2021-10-15", "2022-01-14")  # пятница осени 2021 (Л уже действует) и январь 2022
TOCHKI_SLOI = TOCHKI_UTECHKI + ("2020-03-13", "2018-07-02")
OKNO_UTECHKI = ("2021-04-01", "2022-03-31")


def pan7(period: str, h: int) -> pd.DataFrame:
    return G7.pan7(period, h)


def dannye8(h: int, full: pd.DataFrame, t19: pd.DataFrame, period: str):
    """Строки и пул периода (как круг 7 без О) плюс `s_rynok_otkl` (состояние рынка на дату прогноза, для Л2)."""
    df, cols = K3.dannye(h, full, t19, period)
    a = full[full["v_m17"]]
    s = a if period == "full" else pd.concat([a[a["date"].dt.year <= 2018], t19[t19["v_m17"] & (t19["date"].dt.year == 2019)]], ignore_index=True)
    return df.merge(s[["ticker", "date", "s_rynok_otkl"]], on=["ticker", "date"], how="left", validate="one_to_one"), cols


def schitat_h(h: int, df: pd.DataFrame, cols) -> dict:
    """Все варианты К11 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы; множитель Л (G8_L, G8) и σ², σ̄² для таблиц."""
    c = G6.kontekst(df)
    r = EA.pravila(G5.dd_df(df, cols), df, cols, bool((c["gap"] == 1).any()))
    _, date, tp, rv = c["a"]
    F, ex = {}, {}

    def chain(E, E0, m=None):
        return G7.cepochka7(E if m is None else E * m, E0 if m is None else E0 * m, c, 1, 1)[0]

    for imya, (ea, ar, l) in T.SOSTAVY.items():
        E, E0 = EA.ansambli(r, ea, ar)
        L = PL.mnozhiteli_l(date, tp, rv, E) if l else None
        F[imya] = chain(E, E0, None if L is None else L["m"])
        if L is not None:
            ex[f"m_{imya}"] = L["m"]
            if imya == "G8_L":
                ex |= dict(l_s2=L["s2"][L["dj"]], l_sb2=L["sb2"][L["dj"]], l_nk=L["nk"][L["dj"]])
    E, E0 = EA.ansambli(r, 0, 0)
    F["G8_L2"] = chain(E, E0, PL.mnozhiteli_l2(date, tp, rv, E, df["s_rynok_otkl"].to_numpy(float))["m"])
    F["G8_L_k"] = chain(E, E0, PL.mnozhiteli_l(date, tp, rv, E, PL.SDVIG_KONTROL)["m"])
    return dict(F=F, ekstra=ex, cols=list(cols))


def panel(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки df с прогнозами вариантов `f_<имя>`, признаками выходных сессий и гэпа, множителями Л (`m_*`) и σ² (`l_*`)."""
    P = df[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in df if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug8_y2026 as Y
        return Y.schitat_h(zad[1])
    _, h, per = zad
    df, cols = dannye8(h, pan7("full", h), pan7("T2019", h), per)
    return dict(P=panel(df, schitat_h(h, df, cols)))


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("y", h) for h in (22, 5, 1)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[("p", h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[("y", h)] for h in GOR}
    full, t19 = ({h: pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG)
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, y, itog["g8p"], full)
    tab["POPYTKI_k8"], tab["OTKRYTIYA_k8"] = T.popytki_otkrytiya(tab, K1.REG, itog["g8p"])
    ryady |= T.ryady_2026(y, itog["g8p"])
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


def sverka_g7p(S: dict) -> dict:
    """Г7п (`f_G7p` без новых слоёв) против рядов `G7p_*.parquet` и REZ круга 7: макс. относительное |Δ| f и макс. |Δ| М17 — шесть срезов full и T2019, плюс 2026 год (ряды Y2026); число пропавших строк."""
    d, dm, k7 = 0.0, 0.0, pd.read_csv(K7_T / "REZ.csv")
    for per in ("full", "T2019", "Y2026"):
        for h in GOR:
            P = S["y"][h]["P"] if per == "Y2026" else S["R"][per][h]["P"]
            P = P[P["date"].dt.year == {"T2019": 2019, "Y2026": 2026}[per]] if per != "full" else P
            old = pd.read_parquet(K7_D / f"G7p_{per}_h{h}.parquet")
            if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
                return dict(f=float("inf"), m17=float("inf"))
            d = max(d, float(np.abs(P["f_G7p"].to_numpy() / old["f"].to_numpy() - 1).max()))
            if per != "Y2026":
                e = k7[(k7["pravilo"] == "G7p") & (k7["h"] == h) & (k7["period"] == per)]["m17"].iloc[0]
                dm = max(dm, abs(K1.m17_per(S["R"][per][h]["P"], "f_G7p", per) - e))
    return dict(f=d, m17=dm)


def podmena(df: pd.DataFrame, cols, d) -> pd.DataFrame:
    """Копия df для проверки утечки: rv со строк tp > d ×3,7; признаки (Д, выходные), ряды пула и `s_rynok_otkl` со строк date > d заменены (`krug5_g5.podmena`, s + 50)."""
    d2 = G5.podmena(df, cols, d)
    d2.loc[d2["date"].to_numpy("datetime64[ns]") > d, "s_rynok_otkl"] += 50.0
    return d2


def utechka(df: pd.DataFrame, cols, daty, h: int = 1) -> float:
    """Макс. |Δ| прогнозов всех вариантов (кроме контроля — его множитель по замыслу циклический) на строках с датой ≤ d при подмене rv со строк tp > d и признаков, рядов пула, s со строк date > d: должно быть 0."""
    a, out = schitat_h(h, df, cols)["F"], 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_h(h, podmena(df, cols, d), cols)["F"]
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, max(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a if k != "G8_L_k"))
    return out


def utechka_l(df: pd.DataFrame, daty) -> float:
    """Л и Л2 на всей истории (Э — геометрическое среднее трёх компонент): макс. |Δ| множителя на строках с датой ≤ d при подмене будущего."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    def seria(x):
        E = np.exp(np.log(x[list(PP.BAZA)].to_numpy(float)).mean(axis=1))
        a = (x["date"].to_numpy("datetime64[ns]"), x["tp"].to_numpy("datetime64[ns]"), x["rv"].to_numpy(float), E)
        return PL.mnozhiteli_l(*a)["m"], PL.mnozhiteli_l2(*a, x["s_rynok_otkl"].to_numpy(float))["m"]

    base, out = seria(df), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = seria(podmena(df, list(PP.BAZA), d))
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, *(float(np.abs(x[ok] - y[ok]).max()) for x, y in zip(base, b)))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h1 и h22 (все варианты) на окне 2021-04 – 2022-03, две даты (октябрь 2021, январь 2022); Л и Л2 — на всей истории h1 (четыре даты, среди них январь 2022 и март 2020); активность Л на проверяемых датах."""
    out = {}
    for h in (1, 22):
        df, cols = dannye8(h, pan7("full", h), pan7("T2019", h), "full")
        sl = df[(df["date"] >= OKNO_UTECHKI[0]) & (df["date"] <= OKNO_UTECHKI[1])].reset_index(drop=True)
        out[f"cepochka_h{h}"] = utechka(sl, cols, TOCHKI_UTECHKI, h)
        if h == 1:
            out["l_l2"] = utechka_l(df[["ticker", "date", "tp", "rv", "s_rynok_otkl", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]], TOCHKI_SLOI)
            F = schitat_h(1, sl, cols)["F"]
            ok = sl["date"].isin(pd.to_datetime(TOCHKI_UTECHKI)).to_numpy()
            out["aktiven_L"] = float(np.abs(F["G8_L"][ok] / F["G7p"][ok] - 1).max() > 1e-6)  # 1.0 — множитель Л на проверяемых датах не единица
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
    d7 = sverka_g7p(S)
    print(f"Г7п против рядов и REZ круга 7 (G7p_*.parquet, 9 срезов; М17 — 6): макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула и s с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if k != "aktiven_L") and u["aktiven_L"] == 1.0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
