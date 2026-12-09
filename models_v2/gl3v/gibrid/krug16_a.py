"""Круг 16, часть А (К19, Z29): Дс — дата решения собрания (уточнение входных дат, `pravila_ds`) и Др — рекомендация совета директоров (кандидат Р, `pravila_dr`); факты — `div_fakty`.

`python3 -m models_v2.gl3v.gibrid.krug16_a` — считает и пишет `docs/plany/gibrid/krug_16/*_A.csv`, `POPYTKI_k16a.csv`, `OTKRYTIYA_k16a.csv` и `data/regen/gl3v_gibrid/krug_16/*.parquet` (пять цепочек); панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7д сверяет с рядами и REZ круга 13 (до 1e-9), при пустом наборе фактов Г16д побитно равен Г7д, цепочка С сверяется с `cepochka_s.cepochka15`, проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел пяти цепочек и планки из записанных таблиц. Выбранные чтения — `GATES_Z29.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
Цепочки: Г7д; Г16д = Г7д с Дс; Г16р = Г16д + Др; С16д, С16р — цепочка С круга 15 (h1 {Лп}, h5 {Лп}, h22 {Рс + Лп}, без нового отбора) на основе Г16д и Г16р (слагаемое Др — до Лп). Справочно: Др поверх Г7д (`G7d_dr`), контроли `G16d_k`, `G16r_k`.
Порядок счёта: h5 (коэффициент ДК c по месяцам) → h1 и h22 с этим c. Ряды — `G7d`, `G16d`, `G16r`, `S16d`, `S16r` × full, T2019, Y2026, pul2026_2017_2025 × три горизонта.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import cepochka_s as CS, div_dop as DD, div_fakty as DF, krug1 as K1, krug3_g3 as K3, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G13, krug14_g14 as G14, krug16_a_tabl as T
from . import pravila_dr as DR, pravila_ds as DS, pravila_l as PL, pravila_lp as LP, pravila_p as PP, pravila_rs as PS, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_16"
TOL = 1e-9
SOSTAV_S = {1: ("Lp",), 5: ("Lp",), 22: ("Rs", "Lp")}  # состав цепочки С круга 15 по горизонтам (`CS.KOMBINACII` — сочетания, выбранные в круге 15)
PERIODY_ZADACH = ("full", "T2019", "Y2026")
DATY_UTECHKI = {"2019-04-24": ("2017-01-03", "2019-12-31"), "2022-11-30": ("2020-01-02", "2023-03-31"), "2025-12-29": ("2023-01-02", "2025-12-30")}  # 2025: накануне публикации решения собрания ЛУКОЙЛа (30.12.2025 12:31)


def kontekst16(papka=DF.PAPKA) -> dict:
    """Набор, календарь, закрытия (`div_dop.kontekst`) и сведённые факты `S`."""
    k = DD.kontekst()
    return k | dict(S=DF.zagruzit(k["raw"], k["cal"], papka))


def baza(df: pd.DataFrame, cols, ktx: dict, sposob: str, kesh: dict) -> dict:
    """Цепочка Г7д на дивидендных столбцах: `a` — набор «строгий + два события» (Г7д), `b` — с Дс (Г16д), `k` — контроль Дс (гэп событий Дс на сессию позже). Одинаковые столбцы (`div_s_gap_tp`, `div_s_g2`) — один расчёт (`kesh`)."""
    raw, cal, close, S = ktx["raw"], ktx["cal"], ktx["close"], ktx["S"]
    d = DD.zamenit(df, raw, cal, close) if sposob == "a" else DS.zamenit_ds(df, raw, cal, close, S, sdvig=sposob == "k")
    key = (d["div_s_gap_tp"].to_numpy().tobytes(), d["div_s_g2"].to_numpy().tobytes())
    if key not in kesh:
        c = G6.kontekst(d)
        E, E0 = G13.ansambl(d, cols, c)
        f, e = G7.cepochka7(E, E0, c, 1, 1)
        kesh[key] = dict(c=c, E=E, E0=E0, f=f, dk_c=e["dk_c"])
    return dict(kesh[key], d=d)


def lp(x: dict, f: np.ndarray) -> np.ndarray:
    """Лп (круг 9) по ошибкам прогноза `f` цепочки (с дивидендным слагаемым): f·m."""
    tid, date, tp, rv = x["c"]["a"]
    return f * LP.mnozhiteli_lp(date, tp, rv, CS.oshibki_lp(f, x), 0)["m"]


def cepochka_s16(h: int, b: dict, term: np.ndarray | None = None) -> np.ndarray:
    """Цепочка С круга 15 поверх Г16д (`b`): слои до Лп (Рс на h22) → дивидендное слагаемое Др (`term`, если задано) → Лп."""
    x = dict(c=b["c"], E=b["E"], E0=b["E0"], s2=PS.s2_ryada(b["d"]), h=h)
    sl = tuple(s for s in SOSTAV_S[h] if s != "Lp")
    pre = CS.cepochka15(x, sl)[0] if sl else b["f"]  # без слоёв до Лп цепочка — Г16д
    return lp(x, pre if term is None else pre + term)


def dr_slagaemye(a: dict, b: dict, ktx: dict, ctab: dict) -> dict:
    """Слагаемые Др: `a` — по прежним датам решения (справочно, поверх Г7д), `b` — по датам Дс (поверх Г16д) и контроль (день гэпа рекомендации на сессию позже)."""
    raw, cal, close, S = ktx["raw"], ktx["cal"], ktx["close"], ktx["S"]
    Xa, Xb = DD.izvestnost(raw)["announce_pit"].to_numpy(), DS.izvestnost_ds(raw, S)["announce_pit"].to_numpy()
    ea, eb = DR.sobytiya_dr(S, Xa, cal), DR.sobytiya_dr(S, Xb, cal)
    d = b["d"]
    ca, cb = DR.c_stroki(d["date"], ctab["a"]), DR.c_stroki(d["date"], ctab["b"])
    return dict(a=DR.slagaemoe(a["d"], ea, close, ca), b=DR.slagaemoe(d, eb, close, cb), k=DR.slagaemoe(d, DR.sdvinut(eb, cal), close, cb))


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, ctab: dict | None = None) -> dict:
    """Пять цепочек, справочные варианты и контроли на строках `df` одного горизонта (отсортирован по бумаге и дате). `ctab` — c слоя ДК горизонта h5 по месяцам (`a`, `b`); для h5 считается здесь же."""
    kesh = {}
    a, b, k = (baza(df, cols, ktx, s, kesh) for s in "abk")
    ctab = ctab or dict(a=DR.c_po_mesyacam(a["d"]["date"], a["dk_c"]), b=DR.c_po_mesyacam(b["d"]["date"], b["dk_c"]))
    t = dr_slagaemye(a, b, ktx, ctab)
    F = {"G7d": a["f"], "G7d_dr": a["f"] + t["a"]["term"], "G16d": b["f"], "G16d_k": k["f"], "G16r": b["f"] + t["b"]["term"], "G16r_k": b["f"] + t["k"]["term"],
         "S16d": cepochka_s16(h, b), "S16r": cepochka_s16(h, b, t["b"]["term"])}
    ex = dict(div_o_gap_tp=a["d"]["div_s_gap_tp"].to_numpy(), div_o_g2=a["d"]["div_s_g2"].to_numpy(), dk_c_a=a["dk_c"], dk_c_b=b["dk_c"],
              **{f"dr_{n}": t["b"][n] for n in ("term", "g2", "phat", "n_ev")}, dr_term_a=t["a"]["term"], dr_term_k=t["k"]["term"])
    return dict(F=F, ekstra=ex, cols=list(cols), d=b["d"], ctab=ctab)


def panel(r: dict) -> pd.DataFrame:
    """Строки ленты с прогнозами вариантов `f_<имя>`, дивидендными столбцами Г16д (`div_s_*`) и Г7д (`div_o_*`) и составляющими Др (`dr_*`)."""
    d = r["d"]
    P = d[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in d if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def dannye(h: int, per: str):
    """Лента и пул периода: full, T2019 (`krug3_g3.dannye`) или Y2026 (`krug8_y2026.dannye_2026`, пул 2026 года)."""
    if per == "Y2026":
        from . import krug8_y2026 as Y8
        return Y8.dannye_2026(h, G7.pan7("full", h), G7.pan7("Y2026", h))
    return K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период, ctab) — все варианты на ленте периода."""
    h, per, ctab = zad
    df, cols = dannye(h, per)
    r = schitat_h(h, df, cols, kontekst16(), ctab)
    return dict(P=panel(r), cols=r["cols"], ctab=r["ctab"])


def schitat_vse() -> dict:
    with ProcessPoolExecutor(max_workers=3) as ex:
        r5 = dict(zip(PERIODY_ZADACH, ex.map(zadacha, [(5, p, None) for p in PERIODY_ZADACH])))
        zad = [(h, p, r5[p]["ctab"]) for h in (22, 1) for p in PERIODY_ZADACH]
        res = dict(zip([(z[0], z[1]) for z in zad], ex.map(zadacha, zad))) | {(5, p): r5[p] for p in PERIODY_ZADACH}
    R = {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[(h, "Y2026")] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    ktx = kontekst16()
    tab, ryady = T.tablicy_vse(R, y, komp, K1.REG, ktx)
    return dict(tab=tab, ryady=ryady, R=R, y=y, ktx=ktx)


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


def pustoj_nabor(h: int = 5, per: str = "T2019") -> float:
    """Макс. |Δ| прогноза Г16д и Г16д против Г7д при пустом наборе фактов (без файлов): должно быть 0 (побитно)."""
    df, cols = dannye(h, per)
    k = DD.kontekst()
    r = schitat_h(h, df, cols, k | dict(S=DF.svesti(DF.chitat(puti.REPO / "docs/plany/gibrid/fakty/net_takoj_papki"), k["raw"], k["cal"])))
    return float(max(np.abs(r["F"]["G16d"] - r["F"]["G7d"]).max(), np.abs(r["F"]["G16r"] - r["F"]["G7d"]).max(), np.abs(r["F"]["S16r"] - r["F"]["S16d"]).max()))


def sverka_s(h: int = 22, per: str = "T2019") -> float:
    """С16д по сборке модуля против `cepochka_s.cepochka15` с составом круга 15 на тех же входах: макс. |Δ| (должно быть 0)."""
    df, cols = dannye(h, per)
    ktx = kontekst16()
    b = baza(df, cols, ktx, "b", {})
    x = dict(c=b["c"], E=b["E"], E0=b["E0"], s2=PS.s2_ryada(b["d"]), h=h)
    return float(np.abs(cepochka_s16(h, b) - CS.cepochka15(x, SOSTAV_S[h])[0]).max())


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
    d7 = G14.sverka_g7d(S | dict(tab={"REZ": S["tab"]["REZ_A"]}))
    print(f"Г7д против рядов и REZ круга 13 (G7d_*.parquet, 12 срезов; М17 — 9): макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    if check:
        from . import krug16_a_utechka as U
        pn, ss = pustoj_nabor(), sverka_s()
        print(f"пустой набор фактов: Г16д, Г16р, С16р против Г7д / С16д (h5, T2019): макс. |Δ| = {pn:.1e}; С16д против cepochka15 (h22, T2019): {ss:.1e}")
        ok &= pn == 0.0 and ss == 0.0
        u = U.utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий и фактов, не известных на d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
