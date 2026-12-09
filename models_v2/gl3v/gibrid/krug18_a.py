"""Круг 18, часть А (К21, Z36): четвёртый проход фактов о дивидендах (`div_fakty4`) с уточнениями У-25, У-26 и нечисловым размером; Г18д — Г7д с Дс на фактах четырёх проходов, Г18р = Г18д + Др (кандидат Р), С18д, С18р — цепочка С круга 15 на Г18д и Г18р.

`python3 -m models_v2.gl3v.gibrid.krug18_a` — считает лестницу «было / стало» (ступени 1–5) и пишет `docs/plany/gibrid/krug_18/*_A.csv`, `POPYTKI_k18a.csv`, `OTKRYTIYA_k18a.csv` и ряды четырёх цепочек в `data/regen/gl3v_gibrid/krug_18/a/`;
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г7д с кругом 13 (до 1e-9); ступень 1 лестницы (три прохода, прежние правила) побитно равна рядам Г17д, Г17р, С17д, С17р круга 17 (48 рядов); при пустом наборе фактов Г18д = Г7д, Г18р = Г7д, С18р = С18д;
С18д = `cepochka_s.cepochka15`; утечка на трёх настоящих датах; `--tablicy` печатает шесть чисел и планки из записанных таблиц. Выбранные чтения — `GATES_Z36.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
Ступени: 1 — три прохода, прежние правила; 2 — + У-25; 3 — + У-26; 4 — + нечисловой размер; 5 — + четвёртый проход (итог). Ступени с одинаковыми входами Дс и Др считаются один раз. Слои, коэффициент c, правила Дс и Др — как в круге 17 (`krug17_a.schitat_h`).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import cepochka_s as CS, div_dop as DD, div_fakty4 as D4, krug1 as K1, krug16_a as G, krug16_a_utechka as U, krug17_a as A, krug18_a_tabl as T, krug7_g7 as G7, pravila_rs as PS, puti
from .div_fakty4 import Utochneniya
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_18/a"
K17_D = puti.REPO / "data/regen/gl3v_gibrid/krug_17"
TOL = 1e-9
PERIODY_ZADACH = G.PERIODY_ZADACH
STUPENI = ((1, "три прохода, прежние правила (Г17д, Г17р)", 3, D4.NET), (2, "+ У-25", 3, Utochneniya(True, False, False)), (3, "+ У-26", 3, Utochneniya(True, True, False)),
           (4, "+ нечисловой размер", 3, D4.VSE), (5, "+ четвёртый проход (Г18д, Г18р)", 4, D4.VSE))
IMENA = {"G17d": "G18d", "G17d_k": "G18d_k", "G17r": "G18r", "G17r_k": "G18r_k", "S17d": "S18d", "S17r": "S18r"}
KLYUCH_S = ["raw_i", "sobr_ok", "sobr_izv", "rek_ok", "rek_izv", "rek_dps", "rek_reestr", "rek_utv"]
DATY_UTECHKI = {"2019-05-10": ("2017-01-03", "2019-12-31"), "2022-12-19": ("2020-01-02", "2023-03-31"), "2025-12-29": ("2023-01-02", "2025-12-30")}  # последняя сессия перед 13.05.2019 (гэп MOEX) и перед 20.12.2022 (гэп LKOH); декабрь 2025


def kontekst18(n_prohodov: int = 4, u: Utochneniya = D4.VSE) -> dict:
    """Набор, календарь, закрытия (`div_dop.kontekst`) и сведённые факты первых `n_prohodov` проходов с уточнениями `u` (S)."""
    k = DD.kontekst()
    return k | dict(S=D4.zagruzit4(k["raw"], k["cal"], D4.PAPKI4[:n_prohodov], u))


def kluch(S: pd.DataFrame) -> bytes:
    """Ключ входов Дс и Др: хэш столбцов событий, по которым считается прогноз; одинаковые ключи — одинаковые ряды."""
    return pd.util.hash_pandas_object(S[KLYUCH_S].astype(str), index=False).to_numpy().tobytes()


def zadacha18(zad: tuple):
    """Задача процесса-исполнителя: (число проходов, уточнения, h, период, ctab) — все варианты на ленте периода; имена вариантов — итоговые (G18d …)."""
    n, u, h, per, ctab = zad
    df, cols = G.dannye(h, per)
    r = A.schitat_h(h, df, cols, kontekst18(n, u), ctab)
    r["F"] = {IMENA.get(k, k): v for k, v in r["F"].items()}
    return dict(P=G.panel(r), cols=r["cols"], ctab=r["ctab"])


def schitat_vse18(n: int, u: Utochneniya, periody=PERIODY_ZADACH) -> tuple:
    """Панели (R: full, T2019 × h; y: Y2026 × h — только если Y2026 в `periody`): h5 первым (c слоя ДК), затем h22 и h1."""
    with ProcessPoolExecutor(max_workers=3) as ex:
        r5 = dict(zip(periody, ex.map(zadacha18, [(n, u, 5, p, None) for p in periody])))
        zad = [(n, u, h, p, r5[p]["ctab"]) for h in (22, 1) for p in periody]
        res = dict(zip([(z[2], z[3]) for z in zad], ex.map(zadacha18, zad))) | {(5, p): r5[p] for p in periody}
    R = {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}
    return R, ({h: res[(h, "Y2026")] for h in GOR} if "Y2026" in periody else None)


def dobavit_stupen1(R: dict, y, imena: dict) -> None:
    """Столбцы `f_<имя ступени 1>` (`G17d` …) в панелях R и y — копии `f_<итоговое имя>` (ступень 1 считается кодом итога)."""
    for h in GOR:
        for P in [R[k][h]["P"] for k in R] + ([y[h]["P"]] if y else []):
            for a, b in imena.items():
                P[f"f_{a}"] = P[f"f_{b}"].to_numpy()


def perenesti_stupen1(R5: dict, y5: dict, R1: dict, y1: dict) -> None:
    """Столбцы `f_G17d`, `f_G17r` ступени 1 в панелях итога (строки одинаковы: ключ бумага, дата — проверяется)."""
    for h in GOR:
        for P5, P1 in [(R5[k][h]["P"], R1[k][h]["P"]) for k in R5] + [(y5[h]["P"], y1[h]["P"])]:
            if not ((P5["ticker"].to_numpy() == P1["ticker"].to_numpy()).all() and (P5["date"].to_numpy() == P1["date"].to_numpy()).all()):
                raise ValueError(f"h{h}: строки ступени 1 и итога не совпали")
            P5["f_G17d"], P5["f_G17r"] = P1["f_G18d"].to_numpy(), P1["f_G18r"].to_numpy()


def lestnica() -> dict:
    """Ступени 1–5: ступень 1 и итог — все срезы (full, T2019, Y2026), ступени 2–4 — full и T2019; ступени с одинаковыми входами считаются один раз. Возвращает {steps, R1, y1, R5, y5, Ss, ktx}."""
    steps, Ss, kesh, k1 = [], [], {}, None
    for nomer, opis, n, u in STUPENI:
        ktx = kontekst18(n, u)
        key, polnyj = kluch(ktx["S"]), nomer in (1, 5)
        k1 = key if nomer == 1 else k1
        if key not in kesh or (polnyj and kesh[key]["y"] is None):
            R, y = schitat_vse18(n, u, PERIODY_ZADACH if polnyj else PERIODY_ZADACH[:2])
            kesh[key] = dict(R=R, y=y, ktx=ktx)
        S = ktx["S"]
        steps.append(dict(nomer=nomer, opisanie=opis, prohodov=n, u=u, n_ds=int(S["sobr_ok"].sum()), n_dr=int(S["rek_ok"].sum()), chisla=T.lestnica_chisla(kesh[key]["R"])))
        Ss.append(S)
        kesh = {k: v for k, v in kesh.items() if k in (k1, key)}  # панели промежуточных ступеней не хранятся
    R1, y1, R5, y5 = kesh[k1]["R"], kesh[k1]["y"], kesh[key]["R"], kesh[key]["y"]
    dobavit_stupen1(R1, y1, {a: b for a, b in (("G17d", "G18d"), ("G17r", "G18r"), ("S17d", "S18d"), ("S17r", "S18r"))})
    perenesti_stupen1(R5, y5, R1, y1)
    return dict(steps=steps, R1=R1, y1=y1, R5=R5, y5=y5, Ss=Ss, ktx=kesh[key]["ktx"])


def sverka_k17(R1: dict, y1: dict) -> dict:
    """Ступень 1 против рядов круга 17: макс. |Δ| f по 48 рядам (`G17d`, `G17r`, `S17d`, `S17r` × full, T2019, Y2026, пул 2026 × h); несовпадение ключей — inf; побитное совпадение — 0."""
    out = {}
    for k, v in T.T17.ryady(R1, y1, T.K17).items():
        old = pd.read_parquet(K17_D / f"{k}.parquet")
        ok = len(old) == len(v) and (old["ticker"].to_numpy() == v["ticker"].to_numpy()).all() and (old["date"].to_numpy() == v["date"].to_numpy()).all() and (old["rv"].to_numpy() == v["rv"].to_numpy()).all()
        out[k] = float(np.abs(v["f"].to_numpy() - old["f"].to_numpy()).max()) if ok else float("inf")
    return out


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


def pustoj_nabor(h: int = 5, per: str = "T2019") -> float:
    """Макс. |Δ| прогноза Г18д, Г18р против Г7д и С18р против С18д при пустом наборе фактов (нет папок): 0 (побитно)."""
    df, cols = G.dannye(h, per)
    F = A.schitat_h(h, df, cols, kontekst18(0))["F"]
    return float(max(np.abs(F["G17d"] - F["G7d"]).max(), np.abs(F["G17r"] - F["G7d"]).max(), np.abs(F["S17r"] - F["S17d"]).max()))


def sverka_s(h: int = 22, per: str = "T2019") -> float:
    """С18д по сборке модуля против `cepochka_s.cepochka15` с составом круга 15 на тех же входах: макс. |Δ| (0)."""
    df, cols = G.dannye(h, per)
    b = A.baza17(df, cols, kontekst18(), "b", {})
    x = dict(c=b["c"], E=b["E"], E0=b["E0"], s2=PS.s2_ryada(b["d"]), h=h)
    return float(np.abs(G.cepochka_s16(h, b) - CS.cepochka15(x, G.SOSTAV_S[h])[0]).max())


def okno(d: str) -> tuple:
    """Ленты и пулы h5 и h22 окна даты проверки `d` (`DATY_UTECHKI`): ({h: лента}, {h: пул})."""
    a, b = DATY_UTECHKI[d]
    s = {h: U.srez(h, a, b) for h in (5, 22)}
    return {h: s[h][0] for h in s}, {h: s[h][1] for h in s}


def utechka_data(d: str, ktx: dict | None = None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d`: макс. |Δ| прогнозов вариантов и составляющих на строках date ≤ d при подмене rv со строк tp > d, признаков, рядов пула, закрытий, событий и фактов, не известных на d (`krug17_a.utechka`); `aktiven_*` — слои действуют."""
    r = A.utechka(*okno(d), ktx or kontekst18(), d)
    return {f"{k}_{d[:4]}": v for k, v in r.items()}


def utechka_real() -> dict:
    out, ktx = {}, kontekst18()
    for d in DATY_UTECHKI:
        out |= utechka_data(d, ktx)
    return out


def komponenty() -> dict:
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    return {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(T.shest_chisel(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    L = lestnica()
    tab, ryady = T.tablicy_a(L["R5"], L["y5"], komponenty(), L["ktx"], L["R1"], L["steps"], L["Ss"], K1.REG)
    ok = zapis_ili_sverka(tab, ryady, check)
    d7 = A.sverka_g7d(L["R5"], L["y5"])
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    s1 = sverka_k17(L["R1"], L["y1"])
    print(f"ступень 1 против рядов круга 17 ({len(s1)} рядов): макс. |Δ| f = {max(s1.values()):.1e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL and len(s1) == 48 and all(v == 0.0 for v in s1.values())
    if check:
        pn, ss = pustoj_nabor(), sverka_s()
        print(f"пустой набор: Г18д, Г18р против Г7д, С18р против С18д (h5, т2019): {pn:.1e}; С18д против cepochka15 (h22, т2019): {ss:.1e}")
        ok &= pn == 0.0 and ss == 0.0
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий и фактов, не известных на d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
