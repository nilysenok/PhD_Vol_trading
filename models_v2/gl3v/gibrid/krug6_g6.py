"""Круг 6 (К09): Г6 = Ку(В3(ДВ(Э+(Д(пул))))) — гэп в выходную сессию (ДВ), ячейки выходных по дню цели (В3), устойчивый множитель дня недели (Ку); лестница, контроль Ку, справочная таблица.

`python3 -m models_v2.gl3v.gibrid.krug6_g6` — считает и пишет `docs/plany/gibrid/krug_6/*.csv` и `data/regen/gl3v_gibrid/krug_6/*.parquet`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г5п сверяет с рядами круга 5 (до 1e-9), проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г6 и Г6п из записанных таблиц. Слои — `pravila_dv` (ДВ, Э⁰), `pravila_v3` (В3, В2 с исключением строк гэпа), `pravila_ku` (Ку); Д, Э+ и В2 — `krug5_g5`, `pravila_p3`, `pravila_v2`.
Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств». Все варианты — подмножества слоёв {ДВ, В3, Ку} поверх Г5п = В2(Э+(Д(пул))).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_tabl as T, pravila_dv as DV, pravila_ku as KU, pravila_p as PP, pravila_v as V, pravila_v3 as V3, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_6"
PANEL_R, K5_D = K3.PANEL_R, G5.OUT_D
TOL = 1e-9
TOCHKI_UTECHKI = ("2025-07-05", "2025-09-12")  # суббота (сессия выходного дня, строка ДВ MTSS) и пятница перед сессией выходного дня
OKNO_CEP = ("2025-01-01", "2025-09-30")


def kontekst(df: pd.DataFrame) -> dict:
    """Массивы строк для слоёв: ключ (ti, date, tp, rv), признаки выходных сессий и гэпа Д."""
    vd, vt = df["vyh_d"].to_numpy(float), df["vyh_tp"].to_numpy(float)
    a = (pd.Categorical(df["ticker"]).codes, df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]"), df["rv"].to_numpy(float))
    return dict(a=a, vyh_d=vd, vyh_tp=vt, gap=df["div_s_gap_tp"].to_numpy(float), g2=df["div_s_g2"].to_numpy(float), ex=(vd == 1) | (vt == 1), yach=V.nomer_yacheyki(vd, vt))


def cepochka6(E, E0, c: dict, dv: bool = False, v3: bool = False, ku: int = 0):
    """Слои поверх Э+ в порядке Ку(В3(ДВ(Э+))): (прогноз, составляющие). `ku`: 0 — нет слоя, 1 — Ку, 2 — контроль (метки дня недели переставлены). Без слоёв — Г5п."""
    E = np.asarray(E, float)
    dvm = DV.maska(c["gap"], c["yach"]) if dv else np.zeros(len(E), bool)
    r = V3.mnozhiteli_v3(*c["a"], E, c["vyh_d"], c["vyh_tp"], dvm if dv else None, podyach=v3)
    f, ekstra = DV.primenit(r["m"], E, E0, c["g2"], dvm), dict(v_m=r["m"], v_kod=r["kod"], v_m_ob=r["m_ob"], v_dv=dvm.astype(int))
    if ku:
        k = KU.sloj_ku(c["a"][1], c["a"][2], c["a"][3], f, c["ex"], kontrol=ku == 2)
        f, ekstra = k["F"], ekstra | dict(ku_m=k["m"], ku_n=k["n"], ku_g=k["grp"])
    return f, ekstra


def schitat_h(h: int, df: pd.DataFrame, cols) -> dict:
    """Все варианты К09 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, составляющие цепочки Г6."""
    c = kontekst(df)
    nuzhen = bool(DV.maska(c["gap"], c["yach"]).any())
    r = DV.pravila(G5.dd_df(df, cols), df, cols, nuzhen)
    F, ekstra = {}, {}
    for imya, (dv, v3, ku) in T.SOSTAVY.items():
        F[imya], e = cepochka6(r["Eplus"], r["Eplus0"], c, bool(dv), bool(v3), ku)
        ekstra = e if imya == "G6" else ekstra
    F["G5p_KU_k"] = cepochka6(r["Eplus"], r["Eplus0"], c, False, False, 2)[0]
    F["G6_k"] = cepochka6(r["Eplus"], r["Eplus0"], c, True, True, 2)[0]
    F["Eplus"], F["Eplus0"] = r["Eplus"], r["Eplus0"]
    return dict(F=F, ekstra=ekstra, cols=list(cols))


def panel(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки df с прогнозами вариантов `f_<имя>`, признаками выходных сессий и гэпа, составляющими цепочки Г6 (`v_*`, `ku_*`)."""
    P = df[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in df if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты."""
    _, h, per = zad
    full, t19 = (pd.read_parquet(PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "T2019"))
    df, cols = K3.dannye(h, full, t19, per)
    return dict(P=panel(df, schitat_h(h, df, cols)))


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip([z[1:] for z in zad], ex.map(zadacha, zad)))
    R = {"full": {h: res[(h, "full")] for h in GOR}, "T2019": {h: res[(h, "T2019")] for h in GOR}}
    full = {h: pd.read_parquet(PANEL_R / f"PANEL_R_full_h{h}.parquet") for h in GOR}
    t19 = {h: pd.read_parquet(PANEL_R / f"PANEL_R_T2019_h{h}.parquet") for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}, K1.REG)
    return dict(tab=tab, ryady=ryady, R=R, itog=itog)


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


def sverka_g5p(R: dict) -> dict:
    """Г5п (f_G5p) против рядов круга 5 `G5p_{full,T2019}_h*.parquet`: макс. относительное |Δ| f и макс. |Δ| М17 против `krug_5/REZ.csv` (Г5п = `G5_E`), шесть срезов."""
    d, dm = 0.0, 0.0
    k5 = pd.read_csv(G5.OUT_T / "REZ.csv")
    for per in ("full", "T2019"):
        for h in GOR:
            P = R[per][h]["P"]
            P = P[P["date"].dt.year == 2019] if per == "T2019" else P
            old = pd.read_parquet(K5_D / f"G5p_{per}_h{h}.parquet")
            if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
                return dict(f=float("inf"), m17=float("inf"))
            d = max(d, float(np.abs(P["f_G5p"].to_numpy() / old["f"].to_numpy() - 1).max()))
            e = k5[(k5["pravilo"] == "G5_E") & (k5["h"] == h) & (k5["period"] == per)]["m17"].iloc[0]
            dm = max(dm, abs(K1.m17_per(R[per][h]["P"], "f_G5p", per) - e))
    return dict(f=d, m17=dm)


def utechka(df: pd.DataFrame, cols, daty) -> float:
    """Макс. |Δ| прогнозов всех вариантов на строках с датой ≤ d при подмене rv со строк tp > d и признаков (Д, выходные) и рядов пула со строк date > d: должно быть 0."""
    a, out = schitat_h(1, df, cols)["F"], 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_h(1, G5.podmena(df, cols, d), cols)["F"]
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, max(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a))
    return out


def utechka_sloi(df: pd.DataFrame, daty, v3: bool = True) -> float:
    """Слои ДВ, В3, Ку на всей истории (Э — геометрическое среднее трёх компонент с g², Э⁰ — без g²): макс. |Δ| на строках с датой ≤ d при подмене rv со строк tp > d."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    B, g = df[list(PP.BAZA)].to_numpy(float), (df["div_s_g2"] * (df["div_s_gap_tp"] == 1)).to_numpy(float)
    E, E0 = np.exp(np.log(B + g[:, None]).mean(axis=1)), np.exp(np.log(B).mean(axis=1))

    def seria(rv):
        return cepochka6(E, E0, kontekst(df.assign(rv=rv)), True, v3, 1)[0]

    base, out = seria(df["rv"].to_numpy(float)), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        rv = np.where(df["tp"].to_numpy("datetime64[ns]") > d, df["rv"].to_numpy() * 3.7, df["rv"].to_numpy())
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, float(np.abs(base[ok] - seria(rv)[ok]).max()))
    return out


def utechka_real() -> dict:
    """Настоящие ряды h1: цепочка (все варианты, веса P2, P3 и P2с, Э⁰) на 2025 году (янв–сен), две даты; слои ДВ, В3, Ку — на всей истории."""
    df, cols = K3.dannye(1, pd.read_parquet(PANEL_R / "PANEL_R_full_h1.parquet"), None, "full")
    sl = df[(df["date"] >= OKNO_CEP[0]) & (df["date"] <= OKNO_CEP[1])].reset_index(drop=True)
    base = df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]]
    return dict(cepochka=utechka(sl, cols, TOCHKI_UTECHKI), sloi=utechka_sloi(base, TOCHKI_UTECHKI + ("2018-07-02",)))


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
    d5 = sverka_g5p(S["R"])
    print(f"Г5п против рядов и REZ круга 5 (G5p_*.parquet, G5_E, 6 срезов): макс. отн. |Δ| f = {d5['f']:.2e}; макс. |Δ| М17 = {d5['m17']:.2e}")
    ok &= d5["f"] < TOL and d5["m17"] < TOL
    if check:
        u = utechka_real()
        print(f"утечка (подмена rv с tp > d, признаков и рядов пула с date > d): цепочка h1, 2025 год {u['cepochka']:.1e}; слои ДВ, В3, Ку на всей истории {u['sloi']:.1e}")
        ok &= u["cepochka"] == 0.0 and u["sloi"] == 0.0
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
