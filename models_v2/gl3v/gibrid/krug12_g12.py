"""Круг 12 (К15): Г12 = Г7п с Пс, Сб и Ин — состояние «после скачка бумаги» (Пс), годовщина скачка (Сб), дни пересмотра индекса МосБиржи (Ин); лестница, контроль, Г12п — цепочка принятых слоёв; справочная таблица «по горизонтам».

`python3 -m models_v2.gl3v.gibrid.krug12_g12` — считает и пишет `docs/plany/gibrid/krug_12/*.csv` и `data/regen/gl3v_gibrid/krug_12/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7п сверяет с рядами и REZ круга 7, Лп справки — с рядами круга 9 и Рс — с SLOI круга 11 (до 1e-9), проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г12, Г12п, Г7п и планки из записанных таблиц. Порядок: пул → ансамбль → Пс → Сб → Ин → слои выходных сессий и дивидендное слагаемое (`krug7_g7.cepochka7`: ДК, В4).
Скачки — ряд h1 Г7п (`pravila_ps`), события — `data/events.csv` (`pravila_in`, не позже 03.02.2026). Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug8_g8 as G8, krug9_g9 as G9, krug12_tabl as T, pravila_ea as EA, pravila_in as PIN, pravila_lp as LP, pravila_ps as PPS, pravila_rs as PRS, pravila_sb as PSB, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_12"
K7_D, K9_D, K10_D = G7.OUT_D, G9.OUT_D, puti.REPO / "data/regen/gl3v_gibrid/krug_10"
TOL = 1e-9
SLOI_IM = ("ps", "sb", "in")
DATY_UTECHKI = {"2019-09-13": ("2018-01-02", "2019-12-31"), "2023-03-16": ("2022-04-01", "2023-12-29")}
TOCHKI_SLOI = ("2019-09-13", "2023-03-16", "2020-03-13", "2018-07-02")


def istochnik_h1(per: str) -> pd.DataFrame:
    """Ряд h1 Г7п — источник скачков: full — `krug_7/G7p_full_h1`; T2019 — общий прогон до 2018 года и ряд T2019 за 2019 год; Y2026 — Г7п пула 2026 года (`krug_10/G7p_pul2026_2017_2025_h1` и `krug_7/G7p_Y2026_h1`)."""
    full, rd = pd.read_parquet(K7_D / "G7p_full_h1.parquet"), pd.read_parquet
    if per == "full":
        H = full
    elif per == "T2019":
        t = rd(K7_D / "G7p_T2019_h1.parquet")
        H = pd.concat([full[full["date"].dt.year <= 2018], t[t["date"].dt.year == 2019]], ignore_index=True)
    else:
        H = pd.concat([rd(K10_D / "G7p_pul2026_2017_2025_h1.parquet"), rd(K7_D / "G7p_Y2026_h1.parquet")], ignore_index=True)
    if (H["tp"] > pd.Timestamp("2026-02-27")).any():
        raise ValueError("в ряде h1 есть даты цели позже 27.02.2026")
    return H.sort_values(["ticker", "date"]).reset_index(drop=True)


def sostoyaniya(df: pd.DataFrame, H: pd.DataFrame, sob: pd.DataFrame) -> tuple:
    """Ячейки трёх слоёв по строкам df (по бумаге и дате): настоящие и контрольные (Пс: даты скачков +250; Сб: флаг +125 строк; Ин: события +30 торговых дат)."""
    tick, date, tp = df["ticker"].to_numpy(), df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]")
    sk, cb, cal = PPS.skachki(H), PPS.kalendari(H), PPS.kalendar_obshchij(H)
    Y = dict(ps=PPS.yach_ps(PPS.chislo_dat(tick, date, sk, cb)), sb=PSB.yach_sb(PSB.flag(tick, tp, sk)), **{"in": PIN.yach_in(tick, date, tp, sob, cal)})
    Yk = dict(ps=PPS.yach_ps(PPS.chislo_dat(tick, date, sk, cb, PPS.SDVIG_KONTROL)), sb=PSB.yach_sb(PSB.flag(tick, tp, sk, PSB.SDVIG_KONTROL)), **{"in": PIN.yach_in(tick, date, tp, sob, cal, PIN.SDVIG_KONTROL)})
    return Y, Yk


def cepochka12(E, E0, c: dict, Yc: dict, sost, imya: str = "") -> tuple:
    """Слои Пс → Сб → Ин (включённые в `sost`) поверх Э и Э⁰, затем ДК и В4 (`cepochka7`): (прогноз, составляющие `m_*`, `n_*`)."""
    _, date, tp, rv = c["a"]
    tid = c["a"][0]
    ex = {}
    for sl, on in zip(SLOI_IM, sost):
        if on:
            L = PPS.sloj_yacheek(date, tp, rv, tid, E, E0, Yc[sl], c["gap"], c["ex"])
            E, E0, ex[f"m_{sl}_{imya}"], ex[f"n_{sl}_{imya}"] = L["E"], L["E0"], L["m"], L["n"]
    return G7.cepochka7(E, E0, c, 1, 1)[0], ex


def schitat_h(h: int, df: pd.DataFrame, cols, H: pd.DataFrame, sob: pd.DataFrame, spr: bool = False) -> dict:
    """Все варианты К15 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, множители и число известных строк (`m_*`, `n_*`), ячейки (`c_*`). `spr` — справочный ряд `SPR` (Лп на h1 и h5, Рс на h22)."""
    c = G6.kontekst(df)
    r0 = EA.pravila(G5.dd_df(df, cols), df, cols, bool((c["gap"] == 1).any()))
    E, E0 = EA.ansambli(r0, 0, 0)
    Y, Yk = sostoyaniya(df, H, sob)
    F, ex = {}, {}
    for imya, s in T.SOSTAVY.items():
        F[imya], e = cepochka12(E, E0, c, Y, s, imya)
        ex |= e
    for sl, k in zip(SLOI_IM, T.KONTROLI):
        F[k] = cepochka12(E, E0, c, Yk, tuple(int(s == sl) for s in SLOI_IM))[0]
    mk = PPS.maska_primeneniya(c["gap"], c["ex"])
    ex |= {f"c_{sl}": np.where(mk, Y[sl], 0) for sl in SLOI_IM}
    if spr:
        _, date, tp, rv = c["a"]
        F["SPR"] = F["G7p"] * LP.mnozhiteli_lp(date, tp, rv, F["G7p"])["m"] if h < 22 else G7.cepochka7(*(lambda R: (R["E"], R["E0"]))(PRS.sloj_rs(date, tp, rv, c["a"][0], E, E0, PRS.s2_ryada(df))), c, 1, 1)[0]
    return dict(F=F, ekstra=ex, cols=list(cols))


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug12_y2026 as Y
        return Y.schitat_h(zad[1])
    _, h, per = zad
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    return dict(P=G8.panel(df, schitat_h(h, df, cols, istochnik_h1(per), PIN.zagruzit(), spr=True)), cols=cols)


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("y", h) for h in (22, 5, 1)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[("p", h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[("y", h)] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG)
    tab["SKACHKI_OPRED"] = T.skachki_opred({"G7p_h1_full": istochnik_h1("full"), "G7p_h1_pul2026": istochnik_h1("Y2026")})
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, y, itog["g12p"])
    tab["POPYTKI_k12"], tab["OTKRYTIYA_k12"] = T.popytki_otkrytiya(tab, K1.REG, itog["g12p"])
    ryady |= T.ryady_2026(y, itog["g12p"])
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


def sverka_sprav(S: dict) -> dict:
    """Лп справки (`f_SPR`, h1 и h5) против рядов круга 9 `G9_{full,T2019}_h*.parquet` (макс. относительное |Δ| f); Рс справки (h22) против М17 `G11_Rs` в `krug_11/SLOI.csv` (макс. |Δ| М17 full и т2019)."""
    d, dm = 0.0, 0.0
    for per in ("full", "T2019"):
        for h in (1, 5):
            P = S["R"][per][h]["P"]
            P = P[P["date"].dt.year == 2019] if per == "T2019" else P
            old = pd.read_parquet(K9_D / f"G9_{per}_h{h}.parquet")
            if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
                return dict(f=float("inf"), m17=float("inf"))
            d = max(d, float(np.abs(P["f_SPR"].to_numpy() / old["f"].to_numpy() - 1).max()))
    k11 = pd.read_csv(puti.REPO / "docs/plany/gibrid/krug_11/SLOI.csv").query("h == 22 and ryad == 'G11_Rs' and razdel == 'otdelno'").set_index("period")["m17"]
    for per in ("full", "T2019"):
        dm = max(dm, abs(K1.m17_per(S["R"][per][22]["P"], "f_SPR", per) - float(k11[per])))
    return dict(f=d, m17=dm)


def podmena12(df: pd.DataFrame, cols, H: pd.DataFrame, sob: pd.DataFrame, d) -> tuple:
    """Копия входов для проверки утечки: df — `krug5_g5.podmena` (rv со строк tp > d ×3,7; признаки и ряды пула со строк date > d заменены); ряд h1 — rv со строк tp > d ×3,7, f со строк date > d ×1,7;
    события с `data_obyavleniya` > d — даты события сдвинуты на +3 суток, плюс по событию «своё» каждой бумаге с объявлением d + 1 сутки и датой d + 5 суток."""
    d2, H2, s2 = G5.podmena(df, cols, d), H.copy(), sob.copy()
    H2.loc[H2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
    H2.loc[H2["date"].to_numpy("datetime64[ns]") > d, "f"] *= 1.7
    s2.loc[s2["data_obyavleniya"].to_numpy("datetime64[ns]") > d, "data_sobytiya"] += pd.Timedelta(days=3)
    fake = pd.DataFrame(dict(ticker=sorted(df["ticker"].unique()), tip="imoex_free_float", data_obyavleniya=pd.Timestamp(d) + pd.Timedelta(days=1), data_sobytiya=pd.Timestamp(d) + pd.Timedelta(days=5)))
    return d2, H2, pd.concat([s2, fake], ignore_index=True)


def razlichie(a: dict, b: dict, ok) -> float:
    """Макс. |Δ| по общим ключам словарей рядов на строках `ok` (контроль — по замыслу циклический — не сравнивается)."""
    return max([float(np.abs(np.asarray(a[k])[ok] - np.asarray(b[k])[ok]).max()) for k in a if not k.endswith("_k")] or [0.0])


def utechka(df: pd.DataFrame, cols, H, sob, daty, h: int) -> dict:
    """Макс. |Δ| прогнозов всех вариантов (кроме контроля), множителей и ячеек на строках с датой ≤ d при подмене rv со строк tp > d, признаков, рядов пула и ряда h1 со строк date > d, событий, объявленных после d: должно быть 0;
    `aktiven` — слой действует на проверяемых строках (G12 ≠ Г7п) и подмена меняет набор скачков."""
    a, out = schitat_h(h, df, cols, H, sob), dict(utechka=0.0, aktiven=1.0)
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2, H2, s2 = podmena12(df, cols, H, sob, d)
        b = schitat_h(h, d2, cols, H2, s2)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out["utechka"] = max(out["utechka"], razlichie(a["F"], b["F"], ok), razlichie(a["ekstra"], b["ekstra"], ok))
        out["aktiven"] = min(out["aktiven"], float(np.abs(a["F"]["G12"][ok] / a["F"]["G7p"][ok] - 1).max() > 1e-6 and len(PPS.skachki(H)) != len(PPS.skachki(H2))))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h5 и h22 (все варианты) в окнах вокруг 13.09.2019 и 16.03.2023 (день перед пересмотром индекса); активность слоёв и подмены на проверяемых датах."""
    out, sob = {}, PIN.zagruzit()
    for h in (5, 22):
        df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
        H = istochnik_h1("full")
        for d, (a, b) in DATY_UTECHKI.items():
            sl = df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
            r = utechka(sl, cols, H, sob, (d,), h)
            out |= {f"cepochka_h{h}_{d[:4]}": r["utechka"], f"aktiven_h{h}_{d[:4]}": r["aktiven"]}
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
    ds = sverka_sprav(S)
    print(f"Лп справки против рядов круга 9 (h1, h5; full, т2019): макс. отн. |Δ| f = {ds['f']:.2e}; Рс справки против SLOI круга 11 (h22): макс. |Δ| М17 = {ds['m17']:.2e}")
    ok &= ds["f"] < TOL and ds["m17"] < TOL
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула и ряда h1 с date > d, событий после d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
