"""Круг 15 (К18): страховочная цепочка С по горизонтам (кандидат; не принятая цепочка), ДКб (коэффициент дивидендного слагаемого по бумагам), Рх (хвостовое расхождение компонент); основа — Г7д, основная цепочка — Г15п (Г7д с принятыми слоями части Б).

`python3 -m models_v2.gl3v.gibrid.krug15_g15` — считает и пишет `docs/plany/gibrid/krug_15/*.csv` и `data/regen/gl3v_gibrid/krug_15/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7д сверяет с рядами и REZ круга 13 (до 1e-9), Ог отдельно — с REZ круга 14 (до 1e-9), проверяет утечку на настоящих рядах (2019 год, 24.01.2022, 2025 год); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел цепочки С, Г15п, Г7д и планки из записанных таблиц. Слои и правило С — `cepochka_s`, `pravila_dkb`, `pravila_rh`; таблицы — `krug15_tabl`. Статус цепочки С: «кандидат С: отступление от правила принятия (по горизонтам), состав — отбор по full и тесту 2019; ждёт владельца».
Порядок счёта: (1) все варианты части А и Б поверх Г7д (full, T2019), (2) решения по full и т2019 (принятие частей Б, правило С), (3) Г15п и цепочка С поверх Г15п (если слой принят) и период по 03.02.2026.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import cepochka_s as CS, div_dop as DD, krug1 as K1, krug3_g3 as K3, krug7_g7 as G7, krug13_g13 as G13, krug14_g14 as G14, krug15_tabl as T, pravila_p as PP, pravila_l as PL, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_15"
TOL = 1e-9
DATY_UTECHKI = {"2019-09-13": ("2017-01-03", "2019-12-31"), "2022-01-24": ("2020-01-02", "2022-06-30"), "2025-04-15": ("2023-01-02", "2025-09-30")}
EKSTRA = {"lp_m": "G15_Lp", "rs_g": "G15_Rs", "rh_g": "G15_Rh", "rh_u": "G15_Rh", "rh_tau": "G15_Rh", "rh_s2": "G15_Rh", "og_x": "G15_Og", "og_tau": "G15_Og", "dkb_c": "G15_DKb", "dk_c": "G15_DKb"}


def spec_p2(baza: tuple, sost: tuple) -> dict:
    """Варианты второго прохода (full, T2019): Г15п и цепочка С поверх базы Г15п."""
    return {"G15p": ((), baza, None), "S": (sost, baza, None)}


def spec_y(h: int, baza: tuple, sost: tuple) -> dict:
    """Варианты периода по 03.02.2026: Г7д, сочетания К18, Г15п, цепочка С поверх Г15п и те же сочетания поверх Г7д (`S_g7d`)."""
    V = {"G7d": ((), (0, 0), None)} | {CS.imya(s): (s, (0, 0), None) for s in CS.KOMBINACII[h]}
    return V | {"G15p": ((), baza, None), "S": (sost, baza, None), "S_g7d": (sost, (0, 0), None)}


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, spec: dict | None = None, prinud=None) -> dict:
    """Варианты `spec` (имя → (состав, база, контроль); по умолчанию — все варианты К18 горизонта) на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, составляющие слоёв, таблицы ДКб. `prinud` — γ принудительно (проверка утечки)."""
    x = CS.podgotovka(h, df, cols, ktx)
    x["prinud"] = prinud
    F, EX, TAB = {}, {}, {}
    for imya, (sost, baza, kon) in (spec or CS.spisok_variantov(h)).items():
        F[imya], EX[imya], tab = CS.cepochka15(x, sost, baza, kon)
        if tab is not None:
            TAB[imya] = tab
    ex = {k: EX[v][k] for k, v in EKSTRA.items() if v in EX and k in EX[v]}
    _, dj, nk = PL.kalendar(x["c"]["a"][1], x["c"]["a"][2])
    return dict(F=F, ekstra=ex | dict(nk_izv=nk[dj]), cols=list(cols), d=x["d"], tab=TAB)


def panel(d: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки ленты с прогнозами вариантов `f_<имя>`, столбцами гэпа дополненного набора и составляющими слоёв."""
    P = d[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in d if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def schitat_panel(h: int, df: pd.DataFrame, cols, ktx: dict, spec: dict | None = None) -> dict:
    r = schitat_h(h, df, cols, ktx, spec)
    return dict(P=panel(r["d"], r), cols=r["cols"], tab=r["tab"])


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p1', h, период) — все варианты поверх Г7д; ('p2', h, период, база, состав) — Г15п и цепочка С; ('y', h, база, состав) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug15_y2026 as Y
        return Y.schitat_h(*zad[1:])
    h, per = zad[1], zad[2]
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    return schitat_panel(h, df, cols, DD.kontekst(), CS.spisok_variantov(h) if zad[0] == "p1" else spec_p2(zad[3], zad[4]))


def aliasy(P: pd.DataFrame, sost: tuple, P2: pd.DataFrame | None) -> pd.DataFrame:
    """Столбцы `f_S_g7d` (выбранное сочетание поверх Г7д; нет сочетания — Г7д), `f_G15p` и `f_S`: из второго прохода `P2` (если слой части Б принят) или копии Г7д и `f_S_g7d`."""
    P = P.copy()
    P["f_S_g7d"] = P[f"f_{CS.imya(sost)}"].to_numpy()
    if P2 is None:
        P["f_G15p"], P["f_S"] = P["f_G7d"].to_numpy(), P["f_S_g7d"].to_numpy()
    else:
        if len(P2) != len(P) or not (P["ticker"].to_numpy() == P2["ticker"].to_numpy()).all() or not (P["date"].to_numpy() == P2["date"].to_numpy()).all():
            raise ValueError("строки второго прохода не совпали с первым")
        P["f_G15p"], P["f_S"] = P2["f_G15p"].to_numpy(), P2["f_S"].to_numpy()
    return P


def schitat_vse() -> dict:
    zad1 = [("p1", h, per) for h in (22, 5, 1) for per in ("full", "T2019")]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res1 = dict(zip(zad1, ex.map(zadacha, zad1)))
        R = {per: {h: res1[("p1", h, per)] for h in GOR} for per in ("full", "T2019")}
        full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
        komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
        dec = T.reshenie({h: R["full"][h]["P"] for h in GOR}, {h: R["T2019"][h]["P"] for h in GOR}, komp)
        baza, sost = dec["baza"], dec["sost"]
        zad2 = ([("p2", h, per, baza, sost[h]) for h in (22, 5, 1) for per in ("full", "T2019")] if any(baza) else []) + [("y", h, baza, sost[h]) for h in (22, 5, 1)]
        res2 = dict(zip(zad2, ex.map(zadacha, zad2)))
    for per in R:
        for h in GOR:
            R[per][h]["P"] = aliasy(R[per][h]["P"], sost[h], res2[("p2", h, per, baza, sost[h])]["P"] if any(baza) else None)
    y = {h: res2[("y", h, baza, sost[h])] for h in GOR}
    tab, ryady = T.tablicy_vse(R, y, komp, K1.REG, dec)
    return dict(tab=tab, ryady=ryady, R=R, y=y, dec=dec)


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


def sverka_og(S: dict) -> float:
    """Ог отдельно поверх Г7д (круг 15) против `G14_Og` круга 14 (REZ, h5 и h22; три среза): макс. |Δ| М17 — основа и код одни, должно быть 0."""
    sv = S["tab"]["SVERKA_KRUGOV"]
    return float(sv[sv["sloj"] == "Ог"]["raznost"].abs().max())


def podmena15(df: pd.DataFrame, cols, ktx: dict, d) -> tuple:
    """Копии входов для проверки утечки: `krug13_g13.podmena13` (rv со строк tp > d ×3,7; признаки, ряды пула, закрытия, события после d заменены) и каждая ячейка рядов пула со строк date > d — на свой случайный множитель exp N(0; 0,3):
    общий множитель строки не меняет ни ln S − ln F, ни s², и утечка через s² и τ не была бы видна."""
    d2, k2 = G13.podmena13(df, cols, ktx, d)
    pz = d2["date"].to_numpy("datetime64[ns]") > d
    d2.loc[pz, list(cols)] = d2.loc[pz, list(cols)].to_numpy(float) * np.exp(np.random.default_rng(7).normal(0.0, 0.3, (int(pz.sum()), len(cols))))
    return d2, k2


def _prinud_spec(spec: dict) -> dict:
    """Варианты со слоями Рс и Рх — для проверки утечки с принудительной γ (оценка γ может дать 0, и слой был бы пуст)."""
    return {k: v for k, v in spec.items() if ("Rs" in v[0] or v[1][1] or v[2] == "Rh") and not k.endswith("_k")} | {"G15_Rh_Rs": (("Rs",), (0, 1), None)}


def utechka(df: pd.DataFrame, cols, ktx: dict, daty, h: int) -> dict:
    """Макс. |Δ| прогнозов всех вариантов (кроме контроля) и составляющих слоёв на строках с датой ≤ d при подмене rv со строк tp > d, признаков, рядов пула, закрытий и событий после d: должно быть 0 (оценка γ и принудительная γ = 1 для Рс и Рх);
    `aktiven_*` — слой действует на проверяемых строках (ряд слоя ≠ Г7д больше 1e-6; Рс и Рх — при принудительной γ; ДКб — на горизонтах слоя)."""
    spec = CS.spisok_variantov(h)
    runs = {"o": (spec, None), "p": (_prinud_spec(spec), 1.0)}
    a = {k: schitat_h(h, df, cols, ktx, s, pr) for k, (s, pr) in runs.items()}
    out = dict(utechka=0.0, aktiven_og=1.0, aktiven_rs=1.0, aktiven_rh=1.0, aktiven_lp=1.0, aktiven_dkb=1.0)
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2, k2 = podmena15(df, cols, ktx, d)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        for k, (s, pr) in runs.items():
            b = schitat_h(h, d2, cols, k2, s, pr)
            out["utechka"] = max(out["utechka"], G14.razlichie(a[k]["F"], b["F"], ok), G14.razlichie(a[k]["ekstra"], b["ekstra"], ok))
        for kl, (k, v) in {"og": ("o", "G15_Og"), "rs": ("p", "G15_Rs"), "rh": ("p", "G15_Rh"), "lp": ("o", "G15_Lp"), "dkb": ("o", "G15_DKb")}.items():
            if v in a[k]["F"] and not (kl == "dkb" and h not in (1, 5)):
                out[f"aktiven_{kl}"] = min(out[f"aktiven_{kl}"], float(np.abs(a[k]["F"][v][ok] / a["o"]["F"]["G7d"][ok] - 1).max() > 1e-6))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: все варианты на h5 и h22 в окнах вокруг 13.09.2019, 24.01.2022 и 15.04.2025; активность слоёв на проверяемых строках."""
    out, ktx = {}, DD.kontekst()
    for h in (5, 22):
        df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
        for d, (a, b) in DATY_UTECHKI.items():
            r = utechka(df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols, ktx, (d,), h)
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
    d7 = G14.sverka_g7d(S)
    print(f"Г7д против рядов и REZ круга 13 (G7d_*.parquet, 12 срезов; М17 — 9): макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    og = sverka_og(S)
    print(f"Ог отдельно против REZ круга 14 (G14_Og, h5 и h22, три среза): макс. |Δ| М17 = {og:.2e}")
    ok &= og < TOL
    dec = S["dec"]
    print("Г15п:", dec["g15p"], "| принятие части Б:", {L: dec["pr"][L]["prinyat"] for L in dec["pr"]}, "| выбрано по горизонтам:", {h: CS.podpis(dec["sost"][h]) for h in GOR})
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий и событий с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
