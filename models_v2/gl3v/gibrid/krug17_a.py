"""Круг 17, часть А (К20, Z33): дополнение фактов о дивидендах — три прохода, сведённые `div_fakty3`; Г17д — Г7д с Дс на всех подтверждённых фактах, Г17р = Г17д + Др (кандидат Р), С17д, С17р — цепочка С круга 15 на Г17д и Г17р.

`python3 -m models_v2.gl3v.gibrid.krug17_a` — считает часть А и пишет `docs/plany/gibrid/krug_17/{SOBYTIYA,STROKI,POKRYTIE,PVER,PROHODY}_A.csv` и ряды четырёх цепочек в `data/regen/gl3v_gibrid/krug_17/`; `--check` — пересчитывает и сверяет (ничего не пишет):
Г7д — с кругом 13 (до 1e-9); на фактах ОДНОГО первого прохода Г16д, Г16р, С16д, С16р побитно равны рядам круга 16 (h5 и h22, тест 2019); при пустом наборе Г17д = Г7д, Г17р = Г7д, С17р = С17д; С17д — с `cepochka_s.cepochka15`; утечка на трёх настоящих датах. rc 0 — всё совпало.
Слои, коэффициент c (ДК h5 того же среза), правила Дс и Др — как в круге 16 (`pravila_ds`, `pravila_dr`, `krug16_a`); `schitat_h` — тот же расчёт на сведённых фактах, плюс слой Мс части Б (`krug17_b`) и пересборка Г17р, С17д, С17р на Г17п (режим «p»).
Имена вариантов: `G7d`; `G17d`, `G17d_k` (контроль Дс), `G17r`, `G17r_k` (контроль Др), `S17d`, `S17r`; режим «ab»: `G17m` (слой Мс поверх Г17д), `G17m_k` (контроль); режим «p»: `G17p` (Г17д с Мс в Э и Э⁰), `G17p_r`, `G17p_r_k`, `S17p_d`, `S17p_r`.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import cepochka_s as CS, div_dop as DD, div_fakty3 as DF3, krug1 as K1, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G13, krug14_g14 as G14, krug16_a as G, krug16_a_utechka as U, krug17_ab_tabl as T
from . import pravila_dr as DR, pravila_ds as DS, pravila_ms as PM, pravila_rs as PS, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_17"
K16_D = puti.REPO / "data/regen/gl3v_gibrid/krug_16"
TOL = 1e-9
PERIODY_ZADACH = G.PERIODY_ZADACH
DATY_UTECHKI = {"2019-05-27": ("2017-01-03", "2019-12-31"), "2022-12-19": ("2020-01-02", "2023-03-31"), "2025-12-29": ("2023-01-02", "2025-12-30")}  # последняя сессия перед 28.05.2019 (вступление пересмотра MSCI) и перед 20.12.2022 (гэп LKOH); декабрь 2025


def kontekst17(papki=DF3.PAPKI) -> dict:
    """Набор, календарь, закрытия (`div_dop.kontekst`) и сведённые факты трёх проходов `S`."""
    k = DD.kontekst()
    return k | dict(S=DF3.zagruzit3(k["raw"], k["cal"], papki))


def ms_funkciya(sob: pd.DataFrame, cal):
    """Слой Мс на Э и Э⁰ для `baza17` (пересборка на Г17п): (лента, контекст, Э, Э⁰) → (Э, Э⁰)."""
    def f(d, c, E, E0):
        tid, date, tp, rv = c["a"]
        L = PM.sloj_ms(date, tp, rv, tid, E, E0, PM.yach_ms(date, tp, sob, cal), c["gap"], c["ex"])
        return L["E"], L["E0"]
    return f


def baza17(df: pd.DataFrame, cols, ktx: dict, sposob: str, kesh: dict, ms=None) -> dict:
    """Цепочка Г7д на дивидендных столбцах: `a` — Г7д, `b` — с Дс (Г17д), `k` — контроль Дс; `ms` — слой Мс к Э и Э⁰ перед ДК и В4 (None — без слоя). Одинаковые столбцы — один расчёт."""
    raw, cal, close, S = ktx["raw"], ktx["cal"], ktx["close"], ktx["S"]
    d = DD.zamenit(df, raw, cal, close) if sposob == "a" else DS.zamenit_ds(df, raw, cal, close, S, sdvig=sposob == "k")
    key = (d["div_s_gap_tp"].to_numpy().tobytes(), d["div_s_g2"].to_numpy().tobytes())
    if key not in kesh:
        c = G6.kontekst(d)
        E, E0 = G13.ansambl(d, cols, c)
        E, E0 = ms(d, c, E, E0) if ms is not None else (E, E0)
        f, e = G7.cepochka7(E, E0, c, 1, 1)
        kesh[key] = dict(c=c, E=E, E0=E0, f=f, dk_c=e["dk_c"])
    return dict(kesh[key], d=d)


def dr17(b: dict, ktx: dict, ctab_b) -> dict:
    """Слагаемое Др по датам Дс (`b` — Г17д) и контроль (день гэпа рекомендации на сессию позже)."""
    raw, cal, close, S = ktx["raw"], ktx["cal"], ktx["close"], ktx["S"]
    eb = DR.sobytiya_dr(S, DS.izvestnost_ds(raw, S)["announce_pit"].to_numpy(), cal)
    cb = DR.c_stroki(b["d"]["date"], ctab_b)
    return dict(b=DR.slagaemoe(b["d"], eb, close, cb), k=DR.slagaemoe(b["d"], DR.sdvinut(eb, cal), close, cb))


def sloj_ms_h(b: dict, sob: pd.DataFrame, cal) -> tuple:
    """Слой Мс и его контроль поверх Г17д (`b`): ({`G17m`, `G17m_k`}, составляющие `ms_*`)."""
    c = b["c"]
    tid, date, tp, rv = c["a"]
    F, ex = {}, {}
    for imya, sd in (("G17m", 0), ("G17m_k", PM.SDVIG_KONTROL)):
        L = PM.sloj_ms(date, tp, rv, tid, b["E"], b["E0"], PM.yach_ms(date, tp, sob, cal, sd), c["gap"], c["ex"])
        F[imya] = G7.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
        ex |= dict(ms_yach=L["yach"], ms_m=L["m"], ms_n=L["n"]) if sd == 0 else dict(ms_yach_k=L["yach"])
    return F, ex


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, ctab=None, sob=None, rezhim: str = "a") -> dict:
    """Варианты одного горизонта на строках `df` (отсортирован по бумаге и дате). Режим «a» — часть А; «ab» — плюс слой Мс (`sob` — пересмотры) и контроль; «p» — пересборка на Г17п (Мс в Э и Э⁰).
    `ctab` — c слоя ДК горизонта h5 по месяцам для Др (для h5 считается здесь же)."""
    kesh, p = {}, rezhim == "p"
    b = baza17(df, cols, ktx, "b", kesh, ms_funkciya(sob, ktx["cal"]) if p else None)
    ctab = DR.c_po_mesyacam(b["d"]["date"], b["dk_c"]) if ctab is None else ctab
    t = dr17(b, ktx, ctab)
    sd, sr = G.cepochka_s16(h, b), G.cepochka_s16(h, b, t["b"]["term"])
    ex = {f"dr_{n}": t["b"][n] for n in ("term", "g2", "phat", "n_ev")} | dict(dk_c_b=b["dk_c"], dr_term_k=t["k"]["term"])
    if p:
        F = {"G17p": b["f"], "G17p_r": b["f"] + t["b"]["term"], "G17p_r_k": b["f"] + t["k"]["term"], "S17p_d": sd, "S17p_r": sr}
    else:
        a, k = baza17(df, cols, ktx, "a", kesh), baza17(df, cols, ktx, "k", kesh)
        F = {"G7d": a["f"], "G17d": b["f"], "G17d_k": k["f"], "G17r": b["f"] + t["b"]["term"], "G17r_k": b["f"] + t["k"]["term"], "S17d": sd, "S17r": sr}
        ex |= dict(div_o_gap_tp=a["d"]["div_s_gap_tp"].to_numpy(), div_o_g2=a["d"]["div_s_g2"].to_numpy(), dk_c_a=a["dk_c"])
    if rezhim == "ab":
        Fm, em = sloj_ms_h(b, sob, ktx["cal"])
        F, ex = F | Fm, ex | em
    return dict(F=F, ekstra=ex, cols=list(cols), d=b["d"], ctab=ctab)


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (режим, h, период, ctab) — все варианты на ленте периода."""
    rezhim, h, per, ctab = zad
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, kontekst17(), ctab, PM.zagruzit() if rezhim != "a" else None, rezhim)
    return dict(P=G.panel(r), cols=r["cols"], ctab=r["ctab"])


def schitat_vse(rezhim: str = "a") -> tuple:
    """Панели (R: full, T2019 × h; y: Y2026 × h) режима: h5 первым (c слоя ДК), затем h22 и h1."""
    with ProcessPoolExecutor(max_workers=3) as ex:
        r5 = dict(zip(PERIODY_ZADACH, ex.map(zadacha, [(rezhim, 5, p, None) for p in PERIODY_ZADACH])))
        zad = [(rezhim, h, p, r5[p]["ctab"]) for h in (22, 1) for p in PERIODY_ZADACH]
        res = dict(zip([(z[1], z[2]) for z in zad], ex.map(zadacha, zad))) | {(5, p): r5[p] for p in PERIODY_ZADACH}
    return {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}, {h: res[(h, "Y2026")] for h in GOR}


def zapis_ili_sverka(tab: dict, ryady: dict, check: bool, out_t=OUT_T, out_d=OUT_D) -> bool:
    out_t.mkdir(parents=True, exist_ok=True)
    out_d.mkdir(parents=True, exist_ok=True)
    ok = True
    for k, v in tab.items():
        f = out_t / f"{k}.csv"
        if check:
            same = f.exists() and _ravny(v, pd.read_csv(f))
            ok &= same
            print(f"{k}.csv: {len(v)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        else:
            v.to_csv(f, index=False)
    for k, v in ryady.items():
        f = out_d / f"{k}.parquet"
        if check:
            ok &= f.exists() and _ravny(v, pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    return ok


def pervyj_prohod(h: int = 5, per: str = "T2019") -> dict:
    """На фактах одного первого прохода: макс. |Δ| прогнозов Г17д, Г17р, С17д, С17р против рядов круга 16 (`G16d`, `G16r`, `S16d`, `S16r`, период `per`; для T2019 — строки 2019 года); побитное совпадение — 0."""
    ktx = kontekst17(DF3.PAPKI[:1])
    ctab = None if h == 5 else schitat_h(5, *G.dannye(5, per), ktx)["ctab"]  # c слоя ДК h5 того же среза (как в `schitat_vse`)
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, ktx, ctab)
    P = G.panel(r)
    P = P[P["date"].dt.year == 2019] if per == "T2019" else P
    out = {}
    for a, b in (("G17d", "G16d"), ("G17r", "G16r"), ("S17d", "S16d"), ("S17r", "S16r")):
        old = pd.read_parquet(K16_D / f"{b}_{per}_h{h}.parquet")
        if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
            return {f"{b}_h{h}": float("inf")}
        out[f"{b}_h{h}"] = float(np.abs(P[f"f_{a}"].to_numpy() - old["f"].to_numpy()).max())
    return out


def pustoj_nabor(h: int = 5, per: str = "T2019") -> float:
    """Макс. |Δ| прогноза Г17д, Г17р против Г7д и С17р против С17д при пустом наборе фактов (нет папок): 0 (побитно)."""
    df, cols = G.dannye(h, per)
    F = schitat_h(h, df, cols, kontekst17(()))["F"]
    return float(max(np.abs(F["G17d"] - F["G7d"]).max(), np.abs(F["G17r"] - F["G7d"]).max(), np.abs(F["S17r"] - F["S17d"]).max()))


def sverka_s(h: int = 22, per: str = "T2019") -> float:
    """С17д по сборке модуля против `cepochka_s.cepochka15` с составом круга 15 на тех же входах: макс. |Δ| (0)."""
    df, cols = G.dannye(h, per)
    b = baza17(df, cols, kontekst17(), "b", {})
    x = dict(c=b["c"], E=b["E"], E0=b["E0"], s2=PS.s2_ryada(b["d"]), h=h)
    return float(np.abs(G.cepochka_s16(h, b) - CS.cepochka15(x, G.SOSTAV_S[h])[0]).max())


def prognozy(dfs: dict, cols: dict, ktx: dict, sob=None) -> dict:
    """Варианты h5, затем h22 с c слоя ДК h5 (режим «ab» при `sob`)."""
    rezh = "a" if sob is None else "ab"
    r5 = schitat_h(5, dfs[5], cols[5], ktx, None, sob, rezh)
    return {5: r5, 22: schitat_h(22, dfs[22], cols[22], ktx, r5["ctab"], sob, rezh)}


def podmena_ms(sob: pd.DataFrame, d) -> pd.DataFrame:
    """Пересмотры с объявлением ≥ d — день вступления +3 суток; плюс фиктивный пересмотр: объявление d, вступление d + 15 суток."""
    d, s = pd.Timestamp(d), sob.copy()
    s.loc[s["data_obyavleniya"] >= d, "data_vstupleniya"] += pd.Timedelta(days=3)
    return pd.concat([s, pd.DataFrame(dict(peresmotr="fejk", data_obyavleniya=[d], data_vstupleniya=[d + pd.Timedelta(days=15)]))], ignore_index=True)


def utechka(dfs: dict, cols: dict, ktx: dict, d, sob=None) -> dict:
    """Макс. |Δ| прогнозов вариантов и составляющих на строках date ≤ d при подмене rv со строк tp > d, признаков, рядов пула, закрытий, событий, фактов (`krug16_a_utechka.podmena16`) и дат пересмотров с объявлением ≥ d: 0;
    `aktiven_*` — слои действуют на проверяемых строках (Дс: Г17д ≠ Г7д на h5; Др: слагаемое > 0 на h22; Мс: слой ≠ Г17д на проверяемых строках), `aktiven_podmena` — подмена меняет прогноз Г17р, `aktiven_podmena_ms` — подмена пересмотров меняет слой после d."""
    d = np.datetime64(pd.Timestamp(d))
    a = prognozy(dfs, cols, ktx, sob)
    pert = {h: U.podmena16(dfs[h], cols[h], ktx, d) for h in dfs}
    b = prognozy({h: pert[h][0] for h in dfs}, cols, pert[5][1], None if sob is None else podmena_ms(sob, d))
    out = dict(utechka=0.0, aktiven_ds=0.0, aktiven_dr=0.0, aktiven_podmena=0.0)
    for h in dfs:
        ok = dfs[h]["date"].to_numpy("datetime64[ns]") <= d
        out["utechka"] = max(out["utechka"], G13.razlichie(a[h]["F"], b[h]["F"], ok), G13.razlichie(a[h]["ekstra"], b[h]["ekstra"], ok))
        out["aktiven_podmena"] = max(out["aktiven_podmena"], float(np.abs(a[h]["F"]["G17r"][~ok] - b[h]["F"]["G17r"][~ok]).max() > 0))
    ok5, ok22 = (dfs[h]["date"].to_numpy("datetime64[ns]") <= d for h in (5, 22))
    F5 = a[5]["F"]
    out["aktiven_ds"] = float(np.abs(F5["G17d"] / F5["G7d"] - 1).max() > 1e-6)
    out["aktiven_dr"] = float(a[22]["ekstra"]["dr_term"][ok22].max() > 0)
    if sob is not None:
        ef = lambda r, h: r[h]["F"]["G17m"] / r[h]["F"]["G17d"] - 1  # действие слоя Мс на прогноз
        out["aktiven_ms"] = float(max(np.abs(ef(a, h)[ok]).max() for h, ok in ((5, ok5), (22, ok22))) > 1e-6)
        out["aktiven_podmena_ms"] = float(max(np.abs(ef(a, h)[~ok] - ef(b, h)[~ok]).max() for h, ok in ((5, ok5), (22, ok22))) > 1e-6)
    return out


def okno(d: str) -> tuple:
    """Ленты и пулы h5 и h22 окна даты проверки `d` (`DATY_UTECHKI`): ({h: лента}, {h: пул})."""
    a, b = DATY_UTECHKI[d]
    s = {h: U.srez(h, a, b) for h in (5, 22)}
    return {h: s[h][0] for h in s}, {h: s[h][1] for h in s}


def utechka_data(d: str, sob=None, ktx=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`{utechka, aktiven_*}` с суффиксом года)."""
    r = utechka(*okno(d), ktx or kontekst17(), d, sob)
    return {f"{k}_{d[:4]}": v for k, v in r.items()}


def utechka_real(sob=None) -> dict:
    out, ktx = {}, kontekst17()
    for d in DATY_UTECHKI:
        out |= utechka_data(d, sob, ktx)
    return out


def sverka_g7d(R: dict, y: dict) -> dict:
    """Г7д этого прогона против рядов и таблицы REZ круга 13 (`krug14_g14.sverka_g7d`): макс. отн. |Δ| f и макс. |Δ| М17."""
    rows = [dict(h=h, period=per, pravilo="G7d", m17=K1.m17_per(R[per][h]["P"], "f_G7d", per)) for per in ("full", "T2019") for h in GOR]
    rows += [dict(h=h, period="full_bez2022", pravilo="G7d", m17=K1.m17_per(R["full"][h]["P"], "f_G7d", "full_bez2022")) for h in GOR]
    return G14.sverka_g7d(dict(R=R, y=y, tab={"REZ": pd.DataFrame(rows)}))


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    R, y = schitat_vse("a")
    ktx = kontekst17()
    tab, ryady = T.tablicy_a(R, y, ktx)
    ok = zapis_ili_sverka(tab, ryady, check)
    d7 = sverka_g7d(R, y)
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    if check:
        p1 = {k: v for h in (5, 22) for k, v in pervyj_prohod(h).items()}
        print("первый проход против круга 16 (макс. |Δ| f, т2019): " + "; ".join(f"{k} {v:.1e}" for k, v in p1.items()))
        pn, ss = pustoj_nabor(), sverka_s()
        print(f"пустой набор: Г17д, Г17р против Г7д, С17р против С17д (h5, т2019): {pn:.1e}; С17д против cepochka15 (h22, т2019): {ss:.1e}")
        ok &= all(v == 0.0 for v in p1.values()) and pn == 0.0 and ss == 0.0
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий и фактов, не известных на d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
