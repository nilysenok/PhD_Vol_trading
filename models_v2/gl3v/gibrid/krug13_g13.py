"""Круг 13 (К16): Г13 = Г7д с Уст и Ср — Г7д: цепочка Г7п на дивидендных столбцах набора «строгий набор + два события дополнения» (`div_dop`); Уст — устойчивые веса ансамбля (`pravila_ust`); Ср — окно ожидаемой рекомендации (`pravila_sr`).

`python3 -m models_v2.gl3v.gibrid.krug13_g13` — считает и пишет `docs/plany/gibrid/krug_13/*.csv` и `data/regen/gl3v_gibrid/krug_13/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7п сверяет с рядами и REZ круга 7 (до 1e-9), без дополнения цепочка воспроизводит Г7п (до 1e-9), режим `net` пула совпадает с общим кодом, проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г7д, Г13, Г13п, Г7п и планки из записанных таблиц. Порядок цепочки: пул → правила (с Уст или без) → ансамбль → Ср → ДК → В4 (`krug7_g7.cepochka7`). Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import div_dop as DD, krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug9_g9 as G9, krug13_tabl as T, pravila_ea as EA, pravila_p as PP, pravila_sr as SR, pravila_ust as PU, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_13"
TOL = 1e-9
DATY_UTECHKI = {"2018-09-14": ("2018-01-02", "2019-12-31"), "2023-03-16": ("2022-04-01", "2023-12-29")}  # 2018 — после 09.07 (гэп OGKB), 2023


def ansambl(df: pd.DataFrame, cols, c: dict, rezhim=None, kapt=None) -> tuple:
    """(Э, Э⁰) десяти правил на строках `df`: общий код `pravila_ea.pravila`; `rezhim` — Уст (`net`, `skachki`, `sluchaj`), пулы дописываются в `kapt`."""
    nuzhen, dd = bool((c["gap"] == 1).any()), G5.dd_df(df, cols)
    if rezhim is None:
        return EA.ansambli(EA.pravila(dd, df, cols, nuzhen), 0, 0)
    with PU.ust(rezhim, kapt=kapt):
        return EA.ansambli(EA.pravila(dd, df, cols, nuzhen), 0, 0)


def cepochka13(E, E0, c: dict, fl=None) -> tuple:
    """Ср (если задан флаг `fl`) поверх Э и Э⁰, затем ДК и В4: (прогноз, составляющие `m_sr`, `n_sr`, `dk_c`, `v_*`)."""
    ex = {}
    if fl is not None:
        _, date, tp, rv = c["a"]
        L = SR.sloj_sr(date, tp, rv, c["a"][0], E, E0, fl, c["gap"], c["ex"])
        E, E0, ex = L["E"], L["E0"], dict(m_sr=L["m"], n_sr=L["n"])
    f, e = G7.cepochka7(E, E0, c, 1, 1)
    return f, ex | e


def vesa_tabl(pd_, pu) -> pd.DataFrame:
    """Веса правил (P2 ×4, P4 ×2, P3; общие) по месяцам до (`pd_`, режим net) и после (`pu`, Уст): pravilo, mesyac, ryad, w_do, w_posle."""
    rows = []
    for imya in [*(i for i in pd_.vesa_zapis), "P3"]:
        a, b = (pd_.v3, pu.v3) if imya == "P3" else (pd_.vesa_zapis[imya], pu.vesa_zapis[imya])
        for j0 in sorted(a):
            rows += [dict(pravilo=imya, mesyac=str(pd_.R.D[j0])[:7], ryad=r[2:], w_do=float(x), w_posle=float(y)) for r, x, y in zip(pd_.cols, a[j0], b[j0])]
    return pd.DataFrame(rows)


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict) -> dict:
    """Все варианты К16 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, множители Ср, отмеченные Уст строки, веса, коэффициент ДК."""
    c0, F, ex = G6.kontekst(df), {}, {}
    F["G7p"], e0 = G7.cepochka7(*ansambl(df, cols, c0), c0, 1, 1)
    d = DD.zamenit(df, ktx["raw"], ktx["cal"], ktx["close"])
    c = G6.kontekst(d)
    k0, k1, k2 = [], [], []
    (Ed, E0d), (Eu, E0u), (Ek, E0k) = (ansambl(d, cols, c, r, k) for r, k in (("net", k0), ("skachki", k1), ("sluchaj", k2)))
    _, date, tp, _ = c["a"]
    sob, kal = ktx["raw"][["ticker", "announce_pit"]], np.unique(np.r_[date, tp])
    fl, flk = SR.flag(d["ticker"], date, tp, sob), SR.flag(d["ticker"], date, tp, sob, kal, SR.SDVIG_KONTROL)
    for imya, (u, s) in T.SOSTAVY.items():
        F[imya], e = cepochka13(*((Eu, E0u) if u else (Ed, E0d)), c, fl if s else None)
        ex |= dict(dk_c_G7d=e["dk_c"]) if imya == "G7d" else (dict(m_sr=e["m_sr"], n_sr=e["n_sr"]) if imya == "G13_Sr" else {})
    F["G13_Sr_k"], F["G13_Ust_k"] = cepochka13(Ed, E0d, c, flk)[0], cepochka13(Ek, E0k, c)[0]
    ok = PU.maska_itoga(len(df), k1[0].otmecheno)
    F = {k: np.where(ok, v, np.nan) for k, v in F.items()}
    ex |= dict(dk_c_G7p=e0["dk_c"], c_sr=fl.astype(int), ust_otm=k1[0].otmecheno.astype(int))
    return dict(F=F, ekstra=ex, cols=list(cols), d=d, n_otm=int(k1[0].otmecheno.sum()), vesa=vesa_tabl(k0[0], k1[0]))


def panel(d: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки ленты с прогнозами вариантов `f_<имя>`, столбцами гэпа дополненного набора и составляющими (`m_sr`, `n_sr`, `c_sr`, `ust_otm`, `dk_c_*`)."""
    P = d[["ticker", "date", "tp", "rv", *PP.BAZA,*[c for c in d if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def schitat_panel(h: int, df: pd.DataFrame, cols, ktx: dict) -> dict:
    r = schitat_h(h, df, cols, ktx)
    return dict(P=panel(r["d"], r), cols=r["cols"], vesa=r["vesa"], n_otm=r["n_otm"])


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug13_y2026 as Y
        return Y.schitat_h(zad[1])
    _, h, per = zad
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    return schitat_panel(h, df, cols, DD.kontekst())


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("y", h) for h in (22, 5, 1)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[("p", h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[("y", h)] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG)
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, y, itog["g13p"])
    tab["POPYTKI_k13"], tab["OTKRYTIYA_k13"] = T.popytki_otkrytiya(tab, K1.REG, itog["g13p"])
    ryady |= T.ryady_2026(y, itog["g13p"])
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


def bez_dopolneniya(h: int, per: str) -> float:
    """Макс. отн. |Δ| прогноза Г7д при выключенном дополнении (набор без двух событий) против Г7п (панель) на строках периода."""
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    r = schitat_h(h, df, cols, DD.kontekst(dop=False))
    return float(np.abs(r["F"]["G7d"] / r["F"]["G7p"] - 1).max())


def rezhim_net(h: int, per: str = "T2019") -> float:
    """Режим `net` пула (ничего не исключено) против общего кода `pravila_ea.pravila`: макс. отн. |Δ| Э и Э⁰."""
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    c = G6.kontekst(df)
    (E, E0), (A, A0) = ansambl(df, cols, c), ansambl(df, cols, c, "net")
    return float(max(np.abs(A / E - 1).max(), np.abs(A0 / E0 - 1).max()))


def podmena13(df: pd.DataFrame, cols, ktx: dict, d) -> tuple:
    """Копии входов для проверки утечки: df — `krug5_g5.podmena` (rv со строк tp > d ×3,7; признаки, ряды пула со строк date > d заменены); закрытия со строк date > d ×1,9;
    события с известностью после d (дата рекомендации > d или реестр − 10 дней > d) — сумма ×3; плюс по событию на каждую бумагу с рекомендацией d + 1 сутки и реестром d + 40 суток."""
    k, raw = dict(ktx), ktx["raw"].copy()
    c = ktx["close"].copy()
    c.loc[c["date"].to_numpy("datetime64[ns]") > d, "close"] *= 1.9
    pozzhe = np.maximum(raw["announce_pit"], raw["record_date"] - pd.Timedelta(days=10)).to_numpy("datetime64[ns]") > d
    raw.loc[pozzhe, "dps"] *= 3.0
    fake = pd.DataFrame(dict(ticker=sorted(df["ticker"].unique()), record_date=pd.Timestamp(d) + pd.Timedelta(days=40), dps=0.05, announce_pit=pd.Timestamp(d) + pd.Timedelta(days=1)))
    return G5.podmena(df, cols, d), dict(k, raw=pd.concat([raw, fake], ignore_index=True), close=c)


def razlichie(a: dict, b: dict, ok) -> float:
    """Макс. |Δ| по общим ключам рядов на строках `ok` (контроль Уст — по замыслу зависит от числа скачков всей ленты — и NaN-строки не сравниваются)."""
    return max([float(np.nanmax(np.abs(np.asarray(a[k])[ok] - np.asarray(b[k])[ok]))) for k in a if k != "G13_Ust_k"] or [0.0])


def utechka(df: pd.DataFrame, cols, ktx: dict, daty, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (кроме контроля Уст) и множителей Ср на строках с датой ≤ d при подмене rv со строк tp > d, признаков, закрытий, событий и рядов пула со строк date > d: должно быть 0;
    `aktiven` — слои действуют на проверяемых строках (G13 ≠ Г7д) и подмена меняет набор отмеченных строк."""
    a, out = schitat_h(h, df, cols, ktx), dict(utechka=0.0, aktiven=1.0)
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2, k2 = podmena13(df, cols, ktx, d)
        b = schitat_h(h, d2, cols, k2)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out["utechka"] = max(out["utechka"], razlichie(a["F"], b["F"], ok), razlichie({"m": a["ekstra"]["m_sr"]}, {"m": b["ekstra"]["m_sr"]}, ok))
        out["aktiven"] = min(out["aktiven"], float(np.abs(a["F"]["G13"][ok] / a["F"]["G7d"][ok] - 1).max() > 1e-6 and a["n_otm"] != b["n_otm"]))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h5 и h22 (все варианты) в окнах вокруг 14.09.2018 (после гэпа OGKB 09.07.2018) и 16.03.2023."""
    out, ktx = {}, DD.kontekst()
    for h in (5, 22):
        df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
        for d, (a, b) in DATY_UTECHKI.items():
            r = utechka(df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols, ktx, (d,), h)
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
    if check:
        bd = {f"h{h}_{per}": bez_dopolneniya(h, per) for h in GOR for per in ("full", "T2019")}
        rn = {f"h{h}": rezhim_net(h) for h in GOR}
        print("без дополнения Г7д против Г7п: " + "; ".join(f"{k} {v:.1e}" for k, v in bd.items()) + " | режим net против общего кода: " + "; ".join(f"{k} {v:.1e}" for k, v in rn.items()))
        ok &= all(v < TOL for v in (*bd.values(), *rn.values()))
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий и событий с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
