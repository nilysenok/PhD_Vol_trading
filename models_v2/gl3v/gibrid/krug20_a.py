"""Круг 20, часть А (К23, Z45): сезонное слагаемое дивидендного гэпа — слой Сг (`pravila_sg`) поверх Г19д ступени «второй проход» (`krug19_ab`: факты шести проходов); Г20а — Г19д с принятым слоем (не принят — Г20а = Г19д).

`python3 -m models_v2.gl3v.gibrid.krug20_a` — считает и пишет `docs/plany/gibrid/krug_20/*_A.csv`, `POPYTKI_k20a.csv`, `OTKRYTIYA_k20a.csv` и ряды в `data/regen/gl3v_gibrid/krug_20/a/` (Г19д, Сг, контроль, Г20а × full, T2019, Y2026, пул 2026 × три горизонта).
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г19д — с рядами круга 19 `ab/vtoroj` (до 1e-9), Г7д — с кругом 13, без событий слой = Г19д побитно, утечка на настоящих рядах (10.05.2019, 15.06.2022, 15.05.2025); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г19д, Сг, контроля и Г20а из записанных таблиц. Контроль — годовщина, сдвинутая на 60 сессий вперёд. Выбранные чтения — `GATES_Z45.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from . import div_dop as DD, div_fakty4 as D4, div_fakty5 as F5, krug1 as K1, krug7_g7 as G7, krug14_g14 as G14, krug16_a as G, krug16_a_utechka as U, krug17_a as A, krug20_a_tabl as T, pravila_ds as DS, pravila_sg as SG, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_20/a"
K19_D = puti.REPO / "data/regen/gl3v_gibrid/krug_19/ab/vtoroj"
TOL, PERIODY_ZADACH = 1e-9, G.PERIODY_ZADACH
DATY_UTECHKI = {"2019-05-10": ("2017-01-03", "2019-12-31"), "2022-06-15": ("2020-01-02", "2023-03-31"), "2025-05-15": ("2023-01-02", "2025-12-30")}
DNEJ_SDVIG = pd.Timedelta(days=21)
DIAGNOSTIKA = ("sg_popal", "sg_gap_tp", "sg_gap_neob")  # метки строк для таблицы METKI_A: «tp — день гэпа» (на строках tp > d — будущее); в прогноз не входят (q берёт строки tp < начала месяца)


@lru_cache(maxsize=1)
def kontekst20() -> dict:
    """Набор, календарь, закрытия и факты `S` шести проходов (ступень `vtoroj` круга 19) — вход `krug17_a.baza17`; читается один раз на процесс, потребители его не меняют (подмена — копии)."""
    k = DD.kontekst()
    return k | dict(S=D4.zagruzit4(k["raw"], k["cal"], F5.papki("vtoroj")))


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict) -> dict:
    """Варианты одного горизонта на строках `df` (отсортирован по бумаге и дате): `G7d`, `G19d`, `G20a_sg` (Г19д + Сг), `G20a_sg_k` (контроль); составляющие слоя (`sg_*`) и метаданные (`meta`)."""
    kesh = {}
    a, b = A.baza17(df, cols, ktx, "a", kesh), A.baza17(df, cols, ktx, "b", kesh)
    d, ev = b["d"], SG.sobytiya_sg(ktx["raw"], ktx["cal"], ktx["S"])
    s, k = (SG.sloj(d, ev, ktx["cal"], b["dk_c"], sd) for sd in (0, SG.SDVIG_KONTROL))
    F = {"G7d": a["f"], "G19d": b["f"], "G20a_sg": b["f"] + s["term"], "G20a_sg_k": b["f"] + k["term"]}
    ex = {f"sg_{n}": np.asarray(s[n], float) for n in ("metka", "g2", "q", "n", "a", "term", "popal", "gap_tp")} | {f"sg_k_{n}": np.asarray(k[n], float) for n in ("metka", "q", "term")}
    ex |= dict(sg_gap_neob=(s["gap_tp"] & (s["izv_gap"] > d["date"].to_numpy("datetime64[ns]"))).astype(float), dk_c=np.asarray(b["dk_c"], float))
    return dict(F=F, ekstra=ex, cols=list(cols), d=d, meta=dict(sg_G=s["G"], sg_izv_gap=s["izv_gap"]))


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период) — все варианты на ленте периода."""
    h, per = zad
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, kontekst20())
    P = G.panel(r)
    return dict(P=P.assign(**{k: v for k, v in r["meta"].items()}), cols=r["cols"])


def schitat_vse() -> dict:
    zad = [(h, p) for h in (22, 5, 1) for p in PERIODY_ZADACH]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[(h, "Y2026")] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    dec = T.reshenie({h: R["full"][h]["P"] for h in GOR}, {h: R["T2019"][h]["P"] for h in GOR}, komp)
    for Q in [R[per][h] for per in R for h in GOR] + list(y.values()):
        Q["P"]["f_G20a"] = Q["P"]["f_G20a_sg" if dec["pr"]["prinyat"] else "f_G19d"].to_numpy()
    tab, ryady = T.tablicy_vse(R, y, komp, dec, kontekst20())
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


def sverka_g19d(S: dict) -> float:
    """Г19д этого прогона против рядов круга 19 `ab/vtoroj/G19d_*` (12 рядов): макс. отн. |Δ| f; несовпадение строк — бесконечность."""
    d = 0.0
    for k, v in S["ryady"].items():
        if not k.startswith("G19d_"):
            continue
        old = pd.read_parquet(K19_D / f"{k}.parquet")
        if len(old) != len(v) or not (old["ticker"].to_numpy() == v["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == v["date"].to_numpy()).all():
            return float("inf")
        d = max(d, float(np.abs(v["f"].to_numpy() / old["f"].to_numpy() - 1).max()))
    return d


def bez_sobytij(h: int = 5, per: str = "T2019") -> float:
    """Макс. |слагаемое| Сг и контроля при пустом наборе событий (нет гэпов — нет меток): 0 (побитно)."""
    df, cols = G.dannye(h, per)
    ktx = kontekst20()
    b = A.baza17(df, cols, ktx, "b", {})
    ev = SG.sobytiya_sg(ktx["raw"], ktx["cal"], ktx["S"]).iloc[0:0]
    return float(max(np.abs(SG.sloj(b["d"], ev, ktx["cal"], b["dk_c"], sd)["term"]).max() for sd in (0, SG.SDVIG_KONTROL)))


# ---- утечка ------------------------------------------------------------------------------------------------------------------------------------------
def podmena20(df: pd.DataFrame, cols, ktx: dict, d) -> tuple:
    """Копии входов для проверки утечки: `krug16_a_utechka.podmena16` (rv со строк tp > d, признаки, ряды пула, закрытия, события и факты, не известные на d) плюс события набора, не известные на d, — реестр сдвинут на 21 сутки (день гэпа уходит);
    по каждому гэпу бумаги, прошлогоднему на d, — фиктивное событие на его годовщине с датой известности d + 1 сутки (факт, что в этом году гэп был, и когда, на d не известен)."""
    d2, k2 = U.podmena16(df, cols, ktx, d)
    raw0, S, d = ktx["raw"], ktx["S"], pd.Timestamp(d)
    unk = (DD.izvestnost(raw0)["announce_pit"].to_numpy("datetime64[ns]") > np.datetime64(d)) & (DS.izvestnost_ds(raw0, S)["announce_pit"].to_numpy("datetime64[ns]") > np.datetime64(d))
    raw = k2["raw"].copy()
    raw.loc[raw.index[:len(raw0)][unk], "record_date"] += DNEJ_SDVIG
    ev = SG.sobytiya_sg(raw0, ktx["cal"], S)
    pr = ev[(ev["gap"] <= d) & (ev["gap"] + pd.DateOffset(years=1) > d)].drop_duplicates(["ticker", "gap"])
    dec = pd.DataFrame(dict(ticker=pr["ticker"], record_date=pr["gap"] + pd.DateOffset(years=1), dps=0.05, announce_pit=d + pd.Timedelta(days=1)))
    return d2, k2 | dict(raw=pd.concat([raw, dec], ignore_index=True))


def razlichie(a: dict, b: dict, ok) -> float:
    """Макс. |Δ| по всем ключам (контроли тоже) на строках `ok`."""
    return max([float(np.nanmax(np.abs(np.asarray(a[k])[ok] - np.asarray(b[k])[ok]))) for k in a] or [0.0])


def utechka(df: pd.DataFrame, cols, ktx: dict, d, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (контроль тоже) и составляющих слоя на строках date ≤ d при подмене входов после d (`podmena20`): 0; `aktiven_sg` — слой действует на проверяемых строках (слагаемое > 0)."""
    d = np.datetime64(pd.Timestamp(d))
    a = schitat_h(h, df, cols, ktx)
    d2, k2 = podmena20(df, cols, ktx, d)
    b = schitat_h(h, d2, cols, k2)
    ok = df["date"].to_numpy("datetime64[ns]") <= d
    okt = ok & (df["tp"].to_numpy("datetime64[ns]") <= d)  # диагностика METKI_A (день гэпа на tp) в прогноз не входит; до tp > d сравнивается только известное
    ex = lambda x, keep: {k: v for k, v in x["ekstra"].items() if (k in DIAGNOSTIKA) == keep}
    u = max(razlichie(a["F"], b["F"], ok), razlichie(ex(a, False), ex(b, False), ok), razlichie(ex(a, True), ex(b, True), okt))
    return dict(utechka=u, aktiven_sg=float(a["ekstra"]["sg_term"][ok].max() > 0), aktiven_kontrol=float(a["ekstra"]["sg_k_term"][ok].max() > 0))


def utechka_data(d: str, gor=(1, 5, 22), ktx=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`DATY_UTECHKI`) на горизонтах `gor`: `{utechka_h*_год, aktiven_*_h*_год}`."""
    ktx, out = ktx or kontekst20(), {}
    for h in gor:
        df, cols = U.srez(h, *DATY_UTECHKI[d])
        out |= {f"{k}_h{h}_{d[:4]}": v for k, v in utechka(df, cols, ktx, d, h).items()}
    return out


def utechka_real() -> dict:
    ktx, out = kontekst20(), {}
    for d in DATY_UTECHKI:
        out |= utechka_data(d, ktx=ktx)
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
    if not check:
        T.obnovit_otchet(OUT_T)
    d7, d19 = A.sverka_g7d(S["R"], S["y"]), sverka_g19d(S)
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}; Г19д против рядов круга 19 ab/vtoroj (12 рядов): макс. отн. |Δ| f = {d19:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL and d19 < TOL
    print("принятие Сг:", "ПРИНЯТ" if S["dec"]["pr"]["prinyat"] else "НЕ ПРИНЯТ", "—", S["dec"]["pr"]["prichina"])
    print("Г20а:", S["dec"]["g20a"])
    if check:
        z, u = bez_sobytij(), utechka_real()
        print(f"слой без событий: макс. |слагаемое| = {z:.1e}")
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий, фактов, сдвиг дня гэпа и фиктивные события на годовщинах после d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= z == 0.0 and all(v == 0.0 for k, v in u.items() if k.startswith("utechka")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven_sg") and "_h22_" not in k)  # на h22 записанное g² прошлого гэпа часто 0 (гэп не был известен за 22 сессии), слой там может быть пуст в окне: показывается, не требуется
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
