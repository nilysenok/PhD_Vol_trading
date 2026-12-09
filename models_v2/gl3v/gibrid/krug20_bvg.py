"""Круг 20, части Б, В, Г (К23, Z46): слои Цб (дни плановых заседаний Банка России, `pravila_cb`), Эк (дни квартальной экспирации, `pravila_ek`) и Сг2 (сезонное слагаемое с g² события, `pravila_sg2`) — каждый отдельно поверх Г19д ступени «второй проход»
на h1, h5, h22; принятие по правилу К23 (У-15) → Г20 (основа плюс принятые слои; ничего не принято — Г20 = Г19д); сборка нескольких принятых слоёв — `krug20_bvg_tabl.sborka`.

`python3 -m models_v2.gl3v.gibrid.krug20_bvg` — считает и пишет `docs/plany/gibrid/krug_20/*_BVG.csv`, `POPYTKI_k20bvg.csv`, `OTKRYTIYA_k20bvg.csv` и ряды в `data/regen/gl3v_gibrid/krug_20/bvg/` (Г19д, слои, контроли, Г20 × full, T2019, Y2026, пул 2026 × три горизонта).
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г19д — с рядами круга 19 `ab/vtoroj` (до 1e-9), Г7д — с кругом 13, без событий слои = Г19д побитно, Сг2 на h1 = Сг побитно, утечка на настоящих рядах (10.05.2019, 15.06.2022, 15.05.2025 и даты мутаций); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел из записанных таблиц. Контроли: Цб и Эк — дни, сдвинутые на 5 сессий вперёд; Сг2 — годовщина на 60 сессий вперёд. Выбранные чтения — `GATES_Z46.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств»; Сг2 — «после просмотра части А».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from . import krug1 as K1, krug7_g7 as G7, krug16_a as G, krug16_a_utechka as U, krug17_a as A, krug20_a as K, krug20_bvg_tabl as T, pravila_cb as PC, pravila_ds as DS, pravila_ek as PE, pravila_sg as SG, pravila_sg2 as SG2, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_20/bvg"
TOL, PERIODY_ZADACH = 1e-9, G.PERIODY_ZADACH
YACH = {"cb": "yach_cb", "ek": "yach_ek"}
KOMBY = (("cb", "ek"), ("cb", "sg2"), ("ek", "sg2"), ("cb", "ek", "sg2"))
DATY_UTECHKI = K.DATY_UTECHKI
DIAGNOSTIKA = ("sg2_popal",)  # попадание «tp — день гэпа известного к tp события» на строках tp > d зависит от неизвестных на d событий, в прогноз не входит (q берёт строки tp < начала месяца); сравнивается на строках tp ≤ d.
# День гэпа любого события (`gap_tp`, в том числе объявленного после дня гэпа) в проверку не входит: подмена сдвигает день гэпа неизвестных на d событий, и флаг строки tp ≤ d меняется без влияния на прогноз (10.06.2019, PHOR, tp = d)
SDVIG_FEJK = (10, 30)  # фиктивные события на 10-ю и 30-ю сессию после d: ячейку строк h1, h5 и h22 после d меняют разные


@lru_cache(maxsize=1)
def kalendari() -> dict:
    """События Цб и Эк (`pravila_cb.zagruzit`, `pravila_ek.zagruzit`): читаются один раз на процесс."""
    return dict(cb=PC.zagruzit(), ek=PE.zagruzit())


def yach_sloya(l: str, date, tp, t: pd.DataFrame, cal, sdvig: int = 0) -> np.ndarray:
    """Код ячейки слоя `l` (cb — `pravila_cb.yach_cb`, ek — `pravila_ek.yach_ek`) по таблице событий `t`."""
    return getattr({"cb": PC, "ek": PE}[l], YACH[l])(date, tp, t, cal, sdvig)


def mnozhitel(b: dict, l: str, kal: dict, cal, E, E0, sdvig: int = 0) -> dict:
    """Множитель слоя `l` (cb, ek) поверх Э и Э⁰ цепочки `b` (`pravila_cb.sloj_cb`); ячейка — `yach_sloya` (контроль — `sdvig` сессий)."""
    c = b["c"]
    tid, date, tp, rv = c["a"]
    return PC.sloj_cb(date, tp, rv, tid, E, E0, yach_sloya(l, date, tp, kal[l], cal, sdvig), c["gap"], c["ex"])


def posledovatelno(b: dict, kal: dict, cal, imena) -> tuple:
    """Э и Э⁰ после множителей слоёв из `imena` по порядку Цб, Эк (Э⁰ после предыдущего слоя)."""
    E, E0 = b["E"], b["E0"]
    for l in ("cb", "ek"):
        if l in imena:
            L = mnozhitel(b, l, kal, cal, E, E0)
            E, E0 = L["E"], L["E0"]
    return E, E0


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, df1: pd.DataFrame, kal: dict, komby: bool = True) -> dict:
    """Варианты одного горизонта на строках `df` (бумага, дата): `G7d`, `G19d`, слои `G20b_cb|ek|sg2`, контроли `*_k`, сочетания `K_*` (`komby`); составляющие слоёв и метаданные (`meta`). `df1` — лента h1 того же периода (g² для Сг2)."""
    kesh = {}
    a, b = (A.baza17(df, cols, ktx, s, kesh) for s in "ab")
    cal, c, d = ktx["cal"], b["c"], b["d"]
    F, ex = {"G7d": a["f"], "G19d": b["f"]}, dict(dk_c=np.asarray(b["dk_c"], float))
    for l in ("cb", "ek"):
        for sd, suf in ((0, ""), (PC.SDVIG_KONTROL, "_k")):
            L = mnozhitel(b, l, kal, cal, b["E"], b["E0"], sd)
            F[f"G20b_{l}{suf}"] = G7.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
            ex |= {f"{l}_yach{suf}": L["yach"]} | ({f"{l}_m": L["m"], f"{l}_n": L["n"]} if sd == 0 else {})
    ev = SG.sobytiya_sg(ktx["raw"], cal, ktx["S"])
    H1 = d if h == 1 else DS.zamenit_ds(df1, ktx["raw"], cal, ktx["close"], ktx["S"], sdvig=False)
    s, k = (SG2.sloj(d, H1, ev, cal, b["dk_c"], sd) for sd in (0, SG.SDVIG_KONTROL))
    F |= {"G20b_sg2": b["f"] + s["term"], "G20b_sg2_k": b["f"] + k["term"]}
    ex |= {f"sg2_{n}": np.asarray(s[n], float) for n in ("metka", "g2", "q", "n", "a", "term", "popal")} | {f"sg2_k_{n}": np.asarray(k[n], float) for n in ("metka", "q", "term")}
    for prin in KOMBY if komby else ():
        f, e = G7.cepochka7(*posledovatelno(b, kal, cal, [l for l in prin if l != "sg2"]), c, 1, 1)
        F[T.kombi_imya(prin)] = f + (SG2.slagaemoe(s, e["dk_c"]) if "sg2" in prin else 0.0)
    return dict(F=F, ekstra=ex, cols=list(cols), d=d, meta=dict(sg2_G=s["G"]))


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период) — все варианты на ленте периода."""
    h, per = zad
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, K.kontekst20(), df if h == 1 else G.dannye(1, per)[0], kalendari())
    return dict(P=G.panel(r).assign(**r["meta"]), cols=r["cols"])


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
        P = Q["P"]
        P["f_G20"] = P[f"f_{dec['sb']['imya']}"].to_numpy()
        P.drop(columns=[c for c in P if c.startswith("f_K_")], inplace=True)
    tab, ryady = T.tablicy_vse(R, y, komp, dec)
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


def bez_sobytij(h: int = 5, per: str = "T2019") -> float:
    """Макс. |ряд слоя − Г19д| для Цб и Эк при пустых таблицах событий (и их контролей), макс. |слагаемое| Сг2 и контроля при пустом наборе событий: 0 (побитно)."""
    df, cols = G.dannye(h, per)
    ktx, kal = K.kontekst20(), {l: t.iloc[0:0] for l, t in kalendari().items()}
    r = schitat_h(h, df, cols, ktx, df, kal, komby=False)
    z = max(float(np.abs(r["F"][n] - r["F"]["G19d"]).max()) for n in ("G20b_cb", "G20b_cb_k", "G20b_ek", "G20b_ek_k"))
    b = A.baza17(df, cols, ktx, "b", {})
    ev = SG.sobytiya_sg(ktx["raw"], ktx["cal"], ktx["S"]).iloc[0:0]
    return max(z, *(float(np.abs(SG2.sloj(b["d"], b["d"], ev, ktx["cal"], b["dk_c"], sd)["term"]).max()) for sd in (0, SG.SDVIG_KONTROL)))


def sg2_na_h1_ravno_sg(per: str = "T2019") -> float:
    """Макс. |слагаемое Сг2 − слагаемое Сг| на h1 (g² строки h1 с tp = день гэпа — то же, что `div_s_g2` строки той же ленты): 0 (побитно)."""
    df, cols = G.dannye(1, per)
    ktx = K.kontekst20()
    b = A.baza17(df, cols, ktx, "b", {})
    ev = SG.sobytiya_sg(ktx["raw"], ktx["cal"], ktx["S"])
    return max(float(np.abs(SG2.sloj(b["d"], b["d"], ev, ktx["cal"], b["dk_c"], sd)["term"] - SG.sloj(b["d"], ev, ktx["cal"], b["dk_c"], sd)["term"]).max()) for sd in (0, SG.SDVIG_KONTROL))


# ---- утечка ------------------------------------------------------------------------------------------------------------------------------------------
def podmena_kal(kal: dict, d, cal) -> dict:
    """Таблицы событий Цб и Эк с подменой всего, чего на d знать нельзя: события, не известные на d (публикация или объявление переноса ≥ d; внеплановые), с днём позже d — на 7 суток вперёд; дата снятия прежней даты при переносе ≥ d — на d;
    фиктивные события на сессии `SDVIG_FEJK` после d с публикацией d."""
    d, out = pd.Timestamp(d), {}
    i = int(np.searchsorted(cal, np.datetime64(d)))
    fejk = [pd.Timestamp(cal[min(i + k, len(cal) - 1)]) for k in SDVIG_FEJK]
    for l, t in kal.items():
        s = t.copy()
        ne = ((s["izv_s"] >= d) | ~s["vid"].isin(["planovoe", PE.VID])) & (s["data"] > d)
        s.loc[ne, "data"] += pd.Timedelta(days=7)
        s.loc[s["izv_do"] >= d, "izv_do"] = d
        out[l] = pd.concat([s, pd.DataFrame([dict(data=f, vid=PE.VID if l == "ek" else "planovoe", izv_s=d, izv_do=pd.NaT) for f in fejk])], ignore_index=True)
    return out


def utechka(df, cols, df1, cols1, ktx: dict, kal: dict, d, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (слои, контроли, сочетания) и составляющих слоёв на строках date ≤ d при подмене входов после d (`krug20_a.podmena20` и `podmena_kal`): 0; `aktiven_*` — слой действует на проверяемых строках (≠ Г19д),
    `aktiven_podmena_*` — подмена событий меняет ячейку (метки) после d."""
    d = np.datetime64(pd.Timestamp(d))
    a = schitat_h(h, df, cols, ktx, df1, kal)
    d2, k2 = K.podmena20(df, cols, ktx, d)
    kal2 = podmena_kal(kal, d, ktx["cal"])
    b = schitat_h(h, d2, cols, k2, d2 if h == 1 else K.podmena20(df1, cols1, ktx, d)[0], kal2)
    ok = df["date"].to_numpy("datetime64[ns]") <= d
    okt = ok & (df["tp"].to_numpy("datetime64[ns]") <= d)
    ex = lambda x, diag: {k: v for k, v in x["ekstra"].items() if (k in DIAGNOSTIKA) == diag}
    out = dict(utechka=max(K.razlichie(a["F"], b["F"], ok), K.razlichie(ex(a, False), ex(b, False), ok), K.razlichie(ex(a, True), ex(b, True), okt)))
    for l in T.SLOI:
        out[f"aktiven_{l}"] = float(np.abs(a["F"][T.IMYA[l]][ok] / a["F"]["G19d"][ok] - 1).max() > 0)
    for l in ("cb", "ek"):  # подмена меняет ячейку (до исключения гэпа и выходных сессий) после d
        y = [yach_sloya(l, df["date"], df["tp"], t[l], ktx["cal"]) > 0 for t in (kal, kal2)]
        out[f"aktiven_podmena_{l}"] = float((y[0][~ok] != y[1][~ok]).any())
    out["aktiven_podmena_sg2"] = float(np.abs(a["ekstra"]["sg2_metka"][~ok] - b["ekstra"]["sg2_metka"][~ok]).max() > 0)
    return out


def utechka_data(d: str, gor=(1, 5, 22), ktx=None, kal=None, okno=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`DATY_UTECHKI` или `DATY_MUTACIJ`) на горизонтах `gor`: `{utechka_h*_год, aktiven_*_h*_год}`."""
    ktx, kal, out = ktx or K.kontekst20(), kal or kalendari(), {}
    a, b = okno or DATY_UTECHKI[d]
    for h in gor:
        (df, cols), (df1, cols1) = U.srez(h, a, b), U.srez(1, a, b)
        out |= {f"{k}_h{h}_{d[:4]}": v for k, v in utechka(df, cols, df1, cols1, ktx, kal, d, h).items()}
    return out


def utechka_real() -> dict:
    ktx, kal, out = K.kontekst20(), kalendari(), {}
    for d in DATY_UTECHKI:
        out |= utechka_data(d, ktx=ktx, kal=kal)
    return out


def utechka_ok(u: dict) -> bool:
    """Утечка 0 везде; Цб и Эк действуют на проверяемых строках и подмена событий меняет ячейку после d всех дат и горизонтов; Сг2 действует на h1 и h5 (на h22 g² прошлого события часто 0 — показывается, не требуется)."""
    return all(v == 0.0 for k, v in u.items() if k.startswith("utechka")) and all(v == 1.0 for k, v in u.items() if k.startswith(("aktiven_cb", "aktiven_ek", "aktiven_podmena_cb", "aktiven_podmena_ek")) or (k.startswith("aktiven_sg2") and "_h22_" not in k))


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
    d7, d19 = A.sverka_g7d(S["R"], S["y"]), K.sverka_g19d(S)
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}; Г19д против рядов круга 19 ab/vtoroj (12 рядов): макс. отн. |Δ| f = {d19:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL and d19 < TOL
    for l, p in S["dec"]["pr"].items():
        print(f"принятие слоя {T.NAZV[l]}:", "ПРИНЯТ" if p["prinyat"] else "НЕ ПРИНЯТ", "—", p["prichina"])
    print("Г20:", S["dec"]["sb"]["slovami"])
    if check:
        z, s1, u = bez_sobytij(), sg2_na_h1_ravno_sg(), utechka_real()
        print(f"слои без событий: макс. |ряд слоя − Г19д| и |слагаемое Сг2| = {z:.1e}; Сг2 на h1 против Сг: макс. |Δ слагаемого| = {s1:.1e}")
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий, фактов, дат заседаний и экспираций, не известных на d, фиктивных событий): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= z == 0.0 and s1 == 0.0 and utechka_ok(u)
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
