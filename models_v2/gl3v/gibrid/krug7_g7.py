"""Круг 7 (К10): Г7 = В4(ДК(Э+(Д(пул + О)))) со слоями В2 и ДВ, как в Г6п — О (опора XGBoost `f_dev` в пуле h22), ДК (коэффициент c слагаемого g²), В4 (априор множителя выходных сессий из рабочих суббот).

`python3 -m models_v2.gl3v.gibrid.krug7_g7` — считает и пишет `docs/plany/gibrid/krug_7/*.csv` и `data/regen/gl3v_gibrid/krug_7/*.parquet`; панели — `panel_r7` (`rasshir7`).
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г6п сверяет с рядами круга 6 (до 1e-9), проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г7 и Г7п и планки из записанных таблиц. Слои — `pravila_dk` (ДК), `pravila_v4` (В4); Э⁺, Э⁰ и ДВ — `pravila_dv`, `krug5_g5`, `pravila_p3`; В2 — `pravila_v2`.
Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств». Все варианты — подмножества слоёв {О, ДК, В4} поверх Г6п = ДВ(В2(Э+(Д(пул)))).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_tabl as T, pravila_dk as DK, pravila_dv as DV, pravila_p as PP, pravila_v3 as V3, pravila_v4 as V4, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_7"
PANEL_R7, K6_D = puti.REPO / "data/regen/gl3v_gibrid/panel_r7", G6.OUT_D
TOL = 1e-9
OPORA = "f_xgb_opora_dev"
TOCHKI_UTECHKI = ("2025-03-07", "2025-09-12")  # пятница перед первой сессией выходного дня (март 2025) и пятница сентября
OKNO_CEP = ("2025-01-01", "2025-09-30")


def pan7(period: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(PANEL_R7 / f"PANEL_R7_{period}_h{h}.parquet")


def dannye7(h: int, full: pd.DataFrame, t19: pd.DataFrame, period: str):
    """Строки и пулы периода: (df, cols — пул Г6п, cols_o — пул с О). О — ряд `f_xgb_opora_dev` (h22), если он есть во всех строках периода (full; T2019 — год 2019 и история 2018)."""
    df, cols = K3.dannye(h, full, t19, period)
    if h != 22:
        return df, cols, list(cols)
    if period == "full":
        o = full[full["v_m17"]][["ticker", "date", OPORA]]
    else:
        b = t19[t19["v_m17"] & (t19["date"].dt.year == 2019)][["ticker", "date", OPORA]]
        o = pd.concat([full[full["v_m17"] & (full["date"].dt.year <= 2018)][["ticker", "date", OPORA]], b], ignore_index=True)
    if o[OPORA].isna().any():
        return df, cols, list(cols)
    df = df.merge(o, on=["ticker", "date"], how="left", validate="one_to_one")
    return df, cols, list(cols) + [OPORA]


def cepochka7(E, E0, c: dict, dk: int = 0, v4: int = 0) -> tuple:
    """Слои поверх Э+ (ДВ и В2 внутри): (прогноз, составляющие). `dk`: 0 — слоя нет (ДВ: m·Э⁰ + g² на строках ДВ), 1 — ДК (m·Э⁰ + c·g² на строках гэпа), 2 — справочно c ≡ 1 (форма ДК без коэффициента).
    `v4`: 0 — множитель В2, 1 — В4 (априор вместо единицы в стягиваниях), 2 — справочно В4 «смесь» (буквальное чтение карточки)."""
    E, gap = np.asarray(E, float), c["gap"]
    dvm = DV.maska(gap, c["yach"])
    if v4:
        r = V4.mnozhiteli_v4(*c["a"], E, c["vyh_d"], c["vyh_tp"], dvm, smes=v4 == 2)
        m, ekstra = r["m"], dict(v_m=r["m"], v_a=r["a"], v_nsub=r["n_subbot"], v_nyach=r["n_yach"], v_mv2=r["m_v2"], v_yach=r["yach"])
    else:
        r = V3.mnozhiteli_v3(*c["a"], E, c["vyh_d"], c["vyh_tp"], dvm, podyach=False)
        m, ekstra = r["m"], dict(v_m=r["m"], v_a=np.ones(len(E)), v_nsub=np.zeros(len(E), int), v_nyach=r["nb"], v_mv2=r["m"], v_yach=c["yach"])
    if dk == 0:
        return DV.primenit(m, E, E0, c["g2"], dvm), ekstra
    if dk == 1:
        k = DK.koefficienty(c["a"][1], c["a"][2], m * E0, c["g2"], c["a"][3], gap == 1)
        cc, ekstra = k["c"], ekstra | dict(dk_c=k["c"])
    else:
        cc = np.ones(len(E))
    return DK.primenit(m, E, E0, c["g2"], gap, cc), ekstra


def kontrol_dk(df: pd.DataFrame, c: dict, E, E0) -> pd.DataFrame:
    """Контроль ДК: ĉ и c по строкам, сдвинутым на 3 торговых дня цели от гэпа (g² гэпа приписано сдвинутой строке); F⁰ — m·Э строки (m — множитель Г6п)."""
    gk, mk = DK.kontrol_stroki(df["ticker"].to_numpy(), c["a"][2], c["gap"], c["g2"])
    dvm = DV.maska(c["gap"], c["yach"])
    m = V3.mnozhiteli_v3(*c["a"], E, c["vyh_d"], c["vyh_tp"], dvm, podyach=False)["m"]
    t = DK.koefficienty(c["a"][1], c["a"][2], m * np.asarray(E), gk, c["a"][3], mk)["mesyacy"]
    return t.assign(n_strok_kontrol=int(mk.sum()))


def schitat_h(h: int, df: pd.DataFrame, cols, cols_o) -> dict:
    """Все варианты К10 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, составляющие В4 и ДК, таблицы месяцев ДК (настоящие и контроль)."""
    c = G6.kontekst(df)
    nuzhen = bool((c["gap"] == 1).any())  # Э⁰ нужен на всех строках гэпа (ДК), не только на строках ДВ
    r = DV.pravila(G5.dd_df(df, cols), df, cols, nuzhen)
    ro = DV.pravila(G5.dd_df(df, cols_o), df, cols_o, nuzhen) if list(cols_o) != list(cols) else r
    F, ex = {}, {}
    for imya, (o, dk, v4) in T.SOSTAVY.items():
        q = ro if o else r
        F[imya], ex[imya] = cepochka7(q["Eplus"], q["Eplus0"], c, int(dk), int(v4))
    F["G7_DKc1"] = cepochka7(r["Eplus"], r["Eplus0"], c, 2, 0)[0]
    F["G7_V4smes"] = cepochka7(r["Eplus"], r["Eplus0"], c, 0, 2)[0]
    F["Eplus"], F["Eplus0"], F["Eplus_o"] = r["Eplus"], r["Eplus0"], ro["Eplus"]
    dk = DK.koefficienty(c["a"][1], c["a"][2], ex["G6p"]["v_m"] * r["Eplus0"], c["g2"], c["a"][3], c["gap"] == 1)["mesyacy"]
    return dict(F=F, ekstra=ex["G7"], dk=dk, dk_k=kontrol_dk(df, c, r["Eplus"], r["Eplus0"]), cols=list(cols_o))


def panel(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки df с прогнозами вариантов `f_<имя>`, признаками выходных сессий и гэпа, составляющими цепочки Г7 (`v_*`, `dk_c`)."""
    P = df[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in df if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h, имя Г7п) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug7_y2026 as Y
        return Y.schitat_h(zad[1], zad[2])
    _, h, per = zad
    full, t19 = pan7("full", h), pan7("T2019", h)
    df, cols, cols_o = dannye7(h, full, t19, per)
    r = schitat_h(h, df, cols, cols_o)
    return dict(P=panel(df, r), dk=r["dk"], dk_k=r["dk_k"], cols=r["cols"])


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip([z[1:] for z in zad], ex.map(zadacha, zad)))
        R = {"full": {h: res[(h, "full")] for h in GOR}, "T2019": {h: res[(h, "T2019")] for h in GOR}}
        full, t19 = ({h: pan7(p, h) for h in GOR} for p in ("full", "T2019"))
        komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
        tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG)
        y = list(ex.map(zadacha, [("y", h, itog["g7p"]) for h in GOR]))
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, dict(zip(GOR, y)), itog["g7p"], full)
    tab["POPYTKI_k7"], tab["OTKRYTIYA_k7"] = T.popytki_otkrytiya(tab, K1.REG)
    ryady |= T.ryady_2026(dict(zip(GOR, y)), itog["g7p"])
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


def sverka_g6p(R: dict) -> dict:
    """Г6п (f_G6p) против рядов круга 6 `G6p_{full,T2019}_h*.parquet`: макс. относительное |Δ| f и макс. |Δ| М17 против `krug_6/REZ.csv` (Г6п = `G6p`), шесть срезов."""
    d, dm = 0.0, 0.0
    k6 = pd.read_csv(G6.OUT_T / "REZ.csv")
    for per in ("full", "T2019"):
        for h in GOR:
            P = R[per][h]["P"]
            P = P[P["date"].dt.year == 2019] if per == "T2019" else P
            old = pd.read_parquet(K6_D / f"G6p_{per}_h{h}.parquet")
            if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
                return dict(f=float("inf"), m17=float("inf"))
            d = max(d, float(np.abs(P["f_G6p"].to_numpy() / old["f"].to_numpy() - 1).max()))
            e = k6[(k6["pravilo"] == "G6p") & (k6["h"] == h) & (k6["period"] == per)]["m17"].iloc[0]
            dm = max(dm, abs(K1.m17_per(R[per][h]["P"], "f_G6p", per) - e))
    return dict(f=d, m17=dm)


def podmena(df: pd.DataFrame, cols, d) -> pd.DataFrame:
    """Копия df для проверки утечки: rv со строк tp > d ×3,7; признаки (Д, выходные) и ряды пула со строк date > d заменены (`krug5_g5.podmena`)."""
    return G5.podmena(df, cols, d)


def utechka(df: pd.DataFrame, cols, cols_o, daty, h: int = 1) -> float:
    """Макс. |Δ| прогнозов всех вариантов на строках с датой ≤ d при подмене rv со строк tp > d и признаков, рядов пула со строк date > d: должно быть 0."""
    a, out = schitat_h(h, df, cols, cols_o)["F"], 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_h(h, podmena(df, cols_o, d), cols, cols_o)["F"]
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, max(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a))
    return out


def utechka_sloi(df: pd.DataFrame, daty) -> float:
    """Слои ДВ, ДК, В4 на всей истории (Э — геометрическое среднее трёх компонент с g², Э⁰ — без g²): макс. |Δ| на строках с датой ≤ d при подмене rv со строк tp > d и признаков (выходные, гэп) со строк date > d."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    def seria(x):
        B, g = x[list(PP.BAZA)].to_numpy(float), (x["div_s_g2"] * (x["div_s_gap_tp"] == 1)).to_numpy(float)
        E, E0 = np.exp(np.log(B + g[:, None]).mean(axis=1)), np.exp(np.log(B).mean(axis=1))
        return cepochka7(E, E0, G6.kontekst(x), 1, 1)[0]

    base, out = seria(df), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = seria(podmena(df, list(PP.BAZA), d))
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, float(np.abs(base[ok] - b[ok]).max()))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h1 и h22 (все варианты, в том числе О) на 2025 году (янв–сен), две даты (март 2025 и сентябрь); слои ДВ, ДК, В4 — на всей истории h1 (c по 186 строкам гэпа, рабочие субботы 2018–2024)."""
    out = {}
    for h in (1, 22):
        df, cols, cols_o = dannye7(h, pan7("full", h), pan7("T2019", h), "full")
        sl = df[(df["date"] >= OKNO_CEP[0]) & (df["date"] <= OKNO_CEP[1])].reset_index(drop=True)
        out[f"cepochka_h{h}"] = utechka(sl, cols, cols_o, TOCHKI_UTECHKI, h)
        if h == 1:
            out["sloi"] = utechka_sloi(df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]], TOCHKI_UTECHKI + ("2018-07-02", "2021-03-15"))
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
    d6 = sverka_g6p(S["R"])
    print(f"Г6п против рядов и REZ круга 6 (G6p_*.parquet, G6p, 6 срезов): макс. отн. |Δ| f = {d6['f']:.2e}; макс. |Δ| М17 = {d6['m17']:.2e}")
    ok &= d6["f"] < TOL and d6["m17"] < TOL
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков и рядов пула с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for v in u.values())
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
