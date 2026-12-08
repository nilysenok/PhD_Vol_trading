"""Круг 14 (К17): Г14 = Г7д с Ог, Ос и Лх — хвостовая огибающая короткого горизонта (Ог, `pravila_og`), состояние после общего скачка рынка (Ос, `pravila_os`), хвостовая поправка на разброс ошибок (Лх, `pravila_lh`); хвостовой порог — `hvost`.

`python3 -m models_v2.gl3v.gibrid.krug14_g14` — считает и пишет `docs/plany/gibrid/krug_14/*.csv` и `data/regen/gl3v_gibrid/krug_14/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7д сверяет с рядами и REZ круга 13 (до 1e-9), проверяет утечку на настоящих рядах (2019 год, 24.01.2022, 2025 год); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г14, Г14п, Г7д и планки из записанных таблиц. Порядок цепочки: ансамбль → Ог → Ос → слои выходных сессий и дивидендное слагаемое (`krug7_g7.cepochka7`: ДК, В4) → Лх.
Скачки Ос — ряд h1 Г7д круга 13 (`krug_13/G7d_*_h1`). Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import div_dop as DD, krug1 as K1, krug3_g3 as K3, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G13, krug14_tabl as T, pravila_kr as PK, pravila_l as PL, pravila_lh as LH, pravila_og as OG, pravila_os as OS, pravila_p as PP, pravila_ps as PPS, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_14"
K13_D, K13_T = puti.REPO / "data/regen/gl3v_gibrid/krug_13", puti.REPO / "docs/plany/gibrid/krug_13"
TOL = 1e-9
GRANICA = pd.Timestamp("2026-02-27")
DATY_UTECHKI = {"2019-09-13": ("2017-01-03", "2019-12-31"), "2022-01-24": ("2020-01-02", "2022-06-30"), "2025-04-15": ("2023-01-02", "2025-09-30")}


def istochnik_h1(per: str) -> pd.DataFrame:
    """Ряд h1 Г7д — источник общих скачков: full — `krug_13/G7d_full_h1`; T2019 — общий прогон до 2018 года и ряд T2019 за 2019 год; Y2026 — Г7д пула 2026 года (`G7d_pul2026_2017_2025_h1` и `G7d_Y2026_h1`)."""
    rd = pd.read_parquet
    full = rd(K13_D / "G7d_full_h1.parquet")
    if per == "full":
        H = full
    elif per == "T2019":
        t = rd(K13_D / "G7d_T2019_h1.parquet")
        H = pd.concat([full[full["date"].dt.year <= 2018], t[t["date"].dt.year == 2019]], ignore_index=True)
    else:
        H = pd.concat([rd(K13_D / "G7d_pul2026_2017_2025_h1.parquet"), rd(K13_D / "G7d_Y2026_h1.parquet")], ignore_index=True)
    if (H["tp"] > GRANICA).any():
        raise ValueError("в ряде h1 есть даты цели позже 27.02.2026")
    return H.sort_values(["ticker", "date"]).reset_index(drop=True)


def cepochka14(E, E0, c: dict, nk, og=None, yach=None, lh: int = 0) -> tuple:
    """Слои Ог → Ос (если заданы `og` и `yach`) поверх Э и Э⁰, затем ДК и В4 (`cepochka7`), затем Лх (`lh`: 1 — настоящий, 2 — контроль): (прогноз, составляющие `os_*`, `lh_*`)."""
    tid, date, tp, rv = c["a"]
    ex = {}
    if og is not None:
        E, E0 = og["E"], og["E0"]
    if yach is not None:
        L = OS.sloj_os(date, tp, rv, tid, E, E0, yach, c["gap"], c["ex"], nk)
        E, E0, ex = L["E"], L["E0"], dict(os_m=L["m"], os_n=L["n"], os_yach=L["yach"])
    f = G7.cepochka7(E, E0, c, 1, 1)[0]
    if lh:
        L = LH.sloj_lh(date, tp, rv, f, 0 if lh == 1 else LH.SDVIG_KONTROL)
        f, ex = f * L["m"], ex | dict(lh_v=L["v"], lh_tau=L["tau"], lh_m=L["m"])
    return f, ex


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame) -> dict:
    """Все варианты К17 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, составляющие слоёв отдельно (`og_*`, `os_*`, `lh_*`), число известных дат строки. `H` — ряд h1 Г7д."""
    d = DD.zamenit(df, ktx["raw"], ktx["cal"], ktx["close"])
    c = G6.kontekst(d)
    E, E0 = G13.ansambl(d, cols, c)
    tid, date, tp, rv = c["a"]
    _, dj, nk = PL.kalendar(date, tp)
    nk = nk[dj]
    lnS = PK.ln_s(d, cols, h)
    og, og_k = (OG.sloj_og(date, tp, rv, tid, E, E0, lnS, s) for s in (0, OG.SDVIG_KONTROL))
    obsch, cal = OS.obshchie_skachki(PPS.skachki(H)), PPS.kalendar_obshchij(H)
    y, yk = (OS.yach_os(OS.sostoyanie(date, obsch, cal, s)) for s in (0, OS.SDVIG_KONTROL))
    F, ex = {}, dict(nk_izv=nk, og_x=og["x"], og_tau=og["tau"], og_srab=og["srab"].astype(int))
    for imya, (a, b, lh) in T.SOSTAVY.items():
        F[imya], e = cepochka14(E, E0, c, nk, og if a else None, y if b else None, lh)
        if imya in ("G14_Os", "G14_Lh"):
            ex |= e
    F["G14_Og_k"], F["G14_Os_k"], F["G14_Lh_k"] = (cepochka14(E, E0, c, nk, *a)[0] for a in ((og_k, None, 0), (None, yk, 0), (None, None, 2)))
    return dict(F=F, ekstra=ex, cols=list(cols), d=d, obsch=obsch)


def panel(d: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки ленты с прогнозами вариантов `f_<имя>`, столбцами гэпа дополненного набора и составляющими слоёв (`og_*`, `os_*`, `lh_*`, `nk_izv`)."""
    P = d[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in d if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def schitat_panel(h: int, df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame) -> dict:
    r = schitat_h(h, df, cols, ktx, H)
    return dict(P=panel(r["d"], r), cols=r["cols"])


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug14_y2026 as Y
        return Y.schitat_h(zad[1])
    _, h, per = zad
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    return schitat_panel(h, df, cols, DD.kontekst(), istochnik_h1(per))


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("y", h) for h in (22, 5, 1)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[("p", h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[("y", h)] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG, {p: istochnik_h1(p) for p in ("full", "T2019", "Y2026")})
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, y, itog["g14p"])
    tab["POPYTKI_k14"], tab["OTKRYTIYA_k14"] = T.popytki_otkrytiya(tab, K1.REG, itog["g14p"])
    ryady |= T.ryady_2026(y, itog["g14p"])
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


def sverka_g7d(S: dict) -> dict:
    """Г7д (`f_G7d`) против рядов круга 13 `G7d_*.parquet` (full, T2019 — год 2019, Y2026 — 2026 год и 2017–2025 на пуле 2026 года): макс. отн. |Δ| f; шесть чисел и без 2022 против `krug_13/REZ.csv`: макс. |Δ| М17; несовпадение строк — бесконечность."""
    d, dm = 0.0, 0.0
    sr = [(per, h, S["R"][per][h]["P"], per) for per in ("full", "T2019") for h in GOR] + [("pul2026_2017_2025", h, S["y"][h]["P"], "u") for h in GOR] + [("Y2026", h, S["y"][h]["P"], "y") for h in GOR]
    for imya, h, P, tip in sr:
        P = P[P["date"].dt.year == 2019] if tip == "T2019" else (P[P["date"].dt.year <= 2025] if tip == "u" else (P[P["date"].dt.year == 2026] if tip == "y" else P))
        old = pd.read_parquet(K13_D / f"G7d_{imya}_h{h}.parquet")
        if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
            return dict(f=float("inf"), m17=float("inf"))
        d = max(d, float(np.abs(P["f_G7d"].to_numpy() / old["f"].to_numpy() - 1).max()))
    r13 = pd.read_csv(K13_T / "REZ.csv").query("pravilo == 'G7d'").set_index(["h", "period"])["m17"]
    r14 = S["tab"]["REZ"].query("pravilo == 'G7d'").set_index(["h", "period"])["m17"]
    dm = float(np.abs(r14.reindex(r13.index).to_numpy() - r13.to_numpy()).max())
    return dict(f=d, m17=dm)


def podmena14(df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, d) -> tuple:
    """Копии входов для проверки утечки: df и события — `krug13_g13.podmena13` (rv со строк tp > d ×3,7; признаки, ряды пула, закрытия, события после d заменены); ряд h1 — rv со строк tp > d ×3,7, f со строк date > d ×1,7."""
    d2, k2 = G13.podmena13(df, cols, ktx, d)
    H2 = H.copy()
    H2.loc[H2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
    H2.loc[H2["date"].to_numpy("datetime64[ns]") > d, "f"] *= 1.7
    return d2, k2, H2


def _dmax(a, b) -> float:
    """Макс. |Δ|; пара NaN — равны, NaN против числа — бесконечность."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.where(np.isnan(a) & np.isnan(b), 0.0, np.nan_to_num(np.abs(a - b), nan=np.inf)))) if a.size else 0.0


def razlichie(a: dict, b: dict, ok) -> float:
    """Макс. |Δ| по общим ключам рядов на строках `ok` (контроль — по замыслу циклический, зависит от всей выборки — не сравнивается)."""
    return max([_dmax(np.asarray(a[k])[ok], np.asarray(b[k])[ok]) for k in a if not k.endswith("_k")] or [0.0])


def utechka(df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, daty, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (кроме контроля) и составляющих слоёв на строках с датой ≤ d при подмене rv со строк tp > d, признаков, рядов пула, закрытий, событий и ряда h1 после d: должно быть 0;
    `aktiven_*` — слой действует на проверяемых строках (ряд слоя ≠ Г7д), `aktiven_podmena` — подмена меняет набор общих скачков."""
    a = schitat_h(h, df, cols, ktx, H)
    out = dict(utechka=0.0, aktiven_og=1.0, aktiven_os=1.0, aktiven_lh=1.0, aktiven_podmena=1.0)
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2, k2, H2 = podmena14(df, cols, ktx, H, d)
        b = schitat_h(h, d2, cols, k2, H2)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out["utechka"] = max(out["utechka"], razlichie(a["F"], b["F"], ok), razlichie(a["ekstra"], b["ekstra"], ok))
        for k, v in (("og", "G14_Og"), ("os", "G14_Os"), ("lh", "G14_Lh")):
            out[f"aktiven_{k}"] = min(out[f"aktiven_{k}"], float(np.abs(a["F"][v][ok] / a["F"]["G7d"][ok] - 1).max() > 1e-6))
        out["aktiven_podmena"] = min(out["aktiven_podmena"], float(len(a["obsch"]) != len(b["obsch"])))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h5 и h22 (все варианты) в окнах вокруг 13.09.2019, 24.01.2022 и 15.04.2025; активность слоёв и подмены на проверяемых датах."""
    out, ktx = {}, DD.kontekst()
    H = istochnik_h1("full")
    for h in (5, 22):
        df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
        for d, (a, b) in DATY_UTECHKI.items():
            r = utechka(df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols, ktx, H, (d,), h)
            out |= {f"cepochka_h{h}_{d[:4]}": r["utechka"]} | {f"{k}_h{h}_{d[:4]}": v for k, v in r.items() if k.startswith("aktiven")}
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
    d7 = sverka_g7d(S)
    print(f"Г7д против рядов и REZ круга 13 (G7d_*.parquet, 12 срезов; М17 — 9): макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий и ряда h1 с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
