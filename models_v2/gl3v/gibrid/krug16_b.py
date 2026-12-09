"""Круг 16, часть Б (К19, Z28): Пу и Осу — слои Пс и Ос с усечённой оценкой множителя ячейки (`pravila_use`), ДКм — ДКб со стягиванием n/(n + 5) (`pravila_dkm`); каждый слой отдельно поверх Г7д, контроли как у исходных слоёв; Г16б — Г7д с принятыми слоями.

`python3 -m models_v2.gl3v.gibrid.krug16_b` — считает и пишет `docs/plany/gibrid/krug_16/*_B.csv`, `POPYTKI_k16b.csv`, `OTKRYTIYA_k16b.csv` и `data/regen/gl3v_gibrid/krug_16/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7д сверяет с рядами и REZ круга 13 (до 1e-9), проверяет утечку на настоящих рядах (2019 год, 24.01.2022, 2025 год); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г16б, слоёв и Г7д и планки из записанных таблиц. Выбранные чтения — `GATES_Z28.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств» (Пу, Осу — «отбор по full»).
Порядок счёта: (1) слои отдельно поверх Г7д (full, T2019), (2) принятие, (3) Г16б (если принят слой) и период по 03.02.2026.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import div_dop as DD, krug1 as K1, krug3_g3 as K3, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G13, krug14_g14 as G14, krug16_b_tabl as T, pravila_dkb as DKB, pravila_dkm as DKM, pravila_l as PL
from . import pravila_os as OS, pravila_p as PP, pravila_ps as PPS, pravila_use as U, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_16"
TOL, PORYADOK = 1e-9, T.PORYADOK
DATY_UTECHKI = G14.DATY_UTECHKI


def podgotovka(h: int, df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame) -> dict:
    """Общие для вариантов горизонта: лента с дивидендным набором, контекст, Э и Э⁰, состояния Пу и Осу (настоящие и контрольные: сдвиг номеров дат на 250), число известных дат строки."""
    d = DD.zamenit(df, ktx["raw"], ktx["cal"], ktx["close"])
    c = G6.kontekst(d)
    E, E0 = G13.ansambl(d, cols, c)
    tid, date, tp, rv = c["a"]
    if not (d["date"].to_numpy("datetime64[ns]") == date).all():
        raise ValueError("строки ленты и контекста не совпали")
    tick, sk, cb, cal = d["ticker"].to_numpy(), PPS.skachki(H), PPS.kalendari(H), PPS.kalendar_obshchij(H)
    obsch = OS.obshchie_skachki(sk)
    st = {s: (PPS.yach_ps(PPS.chislo_dat(tick, date, sk, cb, k)), OS.yach_os(OS.sostoyanie(date, obsch, cal, k))) for s, k in (("", 0), ("_k", PPS.SDVIG_KONTROL))}
    _, dj, nk = PL.kalendar(date, tp)
    return dict(d=d, c=c, E=E, E0=E0, h=h, nk=nk[dj], y_pu=st[""][0], y_pu_k=st["_k"][0], y_osu=st[""][1], y_osu_k=st["_k"][1], n_sk=(len(sk), len(obsch)))


def cepochka16(x: dict, sostav=(), kontrol=None) -> tuple:
    """Прогноз цепочки: `sostav` ⊆ (Пу, Осу, ДКм) в порядке цепочки (ансамбль → Пу → Осу → слои выходных сессий и дивидендное слагаемое с ДКм или ДК); `kontrol` — слой, чей контроль подставлен вместо настоящего.
    Возвращает (прогноз, составляющие по строкам: `pu_*`, `osu_*` (m, m0, n, q, ячейка), `dk_c`, `dkm_c`; таблица ДКм или None). ДКм на горизонте вне h1 и h5 не действует."""
    tid, date, tp, rv = x["c"]["a"]
    c, E, E0, ex, tab = x["c"], x["E"], x["E0"], {}, None
    for L, fn in (("Pu", U.sloj_pu), ("Osu", U.sloj_osu)):
        if L in sostav:
            y = x[f"y_{L.lower()}" + ("_k" if kontrol == L else "")]
            r = fn(date, tp, rv, tid, E, E0, y, c["gap"], c["ex"], *((x["nk"],) if L == "Osu" else ()))
            E, E0, ex = r["E"], r["E0"], ex | {f"{L.lower()}_{k}": r[k] for k in ("m", "m0", "n", "q", "yach")}
    if "DKm" in sostav and x["h"] in DKB.gorizonty_dkb():
        f, e, tab = DKM.cepochka_dkm(E, E0, c, int(kontrol == "DKm"))
    else:
        f, e = G7.cepochka7(E, E0, c, 1, 1)
    return f, ex | dict(dk_c=e["dk_c"], dkm_c=e.get("dkm_c", e["dk_c"])), tab


def spisok(h: int) -> dict:
    """Варианты поверх Г7д на горизонте h: имя → (состав, контроль). `G7d` — основа; ДКм на h22 пуст (ряд равен Г7д, контроля нет)."""
    V = {"G7d": ((), None)}
    for L in PORYADOK:
        pust = L == "DKm" and h not in DKB.gorizonty_dkb()
        V[f"G16b_{L}"] = ((), None) if pust else ((L,), None)
        if not pust:
            V[f"G16b_{L}_k"] = ((L,), L)
    return V


def spec_y(h: int, sost: tuple) -> dict:
    """Варианты периода по 03.02.2026: Г7д, слои отдельно и Г16б (принятые слои; нет принятых — Г16б равен Г7д, алиас)."""
    V = {k: v for k, v in spisok(h).items() if not k.endswith("_k")}
    return V | ({"G16b": (sost, None)} if sost else {})


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, spec: dict | None = None) -> dict:
    """Варианты `spec` (имя → (состав, контроль); по умолчанию — `spisok`) на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, составляющие слоёв отдельно, таблицы ДКм."""
    x = podgotovka(h, df, cols, ktx, H)
    F, ex, tab = {}, {}, {}
    for imya, (sost, kon) in (spec or spisok(h)).items():
        F[imya], e, t = cepochka16(x, sost, kon)
        if imya in ("G16b_Pu", "G16b_Osu", "G16b_DKm"):
            ex |= {k: v for k, v in e.items() if k.startswith(imya[5:].lower() + "_") or k in ("dk_c", "dkm_c")}
        if t is not None:
            tab[imya] = t
    return dict(F=F, ekstra=ex | dict(nk_izv=x["nk"]), cols=list(cols), d=x["d"], tab=tab, n_sk=x["n_sk"])


def panel(d: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Строки ленты с прогнозами вариантов `f_<имя>`, столбцами гэпа дополненного набора и составляющими слоёв."""
    P = d[["ticker", "date", "tp", "rv", *PP.BAZA, *[c for c in d if c.startswith("f_lgbm_z")], "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2"]].copy()
    return pd.concat([P, pd.DataFrame({f"f_{k}": v for k, v in r["F"].items()}, index=P.index), pd.DataFrame(r["ekstra"], index=P.index)], axis=1)


def schitat_panel(h: int, df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, spec: dict | None = None) -> dict:
    r = schitat_h(h, df, cols, ktx, H, spec)
    return dict(P=panel(r["d"], r), cols=r["cols"], tab=r["tab"])


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p1', h, период) — слои отдельно поверх Г7д; ('p2', h, период, состав) — Г16б; ('y', h, состав) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug8_y2026 as Y8
        h, sost = zad[1], zad[2]
        df, cols = Y8.dannye_2026(h, G7.pan7("full", h), G7.pan7("Y2026", h))
        return schitat_panel(h, df, cols, DD.kontekst(), G14.istochnik_h1("Y2026"), spec_y(h, sost))
    h, per = zad[1], zad[2]
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    return schitat_panel(h, df, cols, DD.kontekst(), G14.istochnik_h1(per), spisok(h) if zad[0] == "p1" else {"G16b": (zad[3], None)})


def aliasy(P: pd.DataFrame, sost: tuple, P2: pd.DataFrame | None) -> pd.DataFrame:
    """Столбец `f_G16b`: из второго прохода `P2` (принят слой) или копия Г7д."""
    P = P.copy()
    if P2 is None:
        P["f_G16b"] = P["f_G7d"].to_numpy()
    else:
        if len(P2) != len(P) or not (P["ticker"].to_numpy() == P2["ticker"].to_numpy()).all() or not (P["date"].to_numpy() == P2["date"].to_numpy()).all():
            raise ValueError("строки второго прохода не совпали с первым")
        P["f_G16b"] = P2["f_G16b"].to_numpy()
    return P


def schitat_vse() -> dict:
    zad1 = [("p1", h, per) for h in (22, 5, 1) for per in ("full", "T2019")]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res1 = dict(zip(zad1, ex.map(zadacha, zad1)))
        R = {per: {h: res1[("p1", h, per)] for h in GOR} for per in ("full", "T2019")}
        full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
        komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
        dec = T.reshenie({h: R["full"][h]["P"] for h in GOR}, {h: R["T2019"][h]["P"] for h in GOR}, komp)
        sost = dec["sost"]
        zad2 = ([("p2", h, per, sost) for h in (22, 5, 1) for per in ("full", "T2019")] if sost else []) + [("y", h, sost) for h in (22, 5, 1)]
        res2 = dict(zip(zad2, ex.map(zadacha, zad2)))
    for per in R:
        for h in GOR:
            R[per][h]["P"] = aliasy(R[per][h]["P"], sost, res2[("p2", h, per, sost)]["P"] if sost else None)
    y = {h: res2[("y", h, sost)] for h in GOR}
    if not sost:
        for h in GOR:
            y[h]["P"] = aliasy(y[h]["P"], sost, None)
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


def utechka(df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, daty, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (кроме контроля; плюс цепочка из трёх слоёв `G16b_vse`) и составляющих слоёв на строках с датой ≤ d при подмене rv со строк tp > d, признаков, рядов пула, закрытий, событий и ряда h1 после d: должно быть 0;
    `aktiven_*` — слой действует на проверяемых строках (ряд слоя ≠ Г7д; ДКм — на h1 и h5), `aktiven_usech_*` — усечение меняет множитель (m ≠ m0), `aktiven_podmena` — подмена меняет набор скачков бумаг и общих скачков."""
    spec = spisok(h) | {"G16b_vse": (PORYADOK, None)}
    a = schitat_h(h, df, cols, ktx, H, spec)
    out = dict(utechka=0.0, aktiven_pu=1.0, aktiven_osu=1.0, aktiven_dkm=1.0, aktiven_usech_pu=1.0, aktiven_usech_osu=1.0, aktiven_podmena=1.0)
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2, k2, H2 = G14.podmena14(df, cols, ktx, H, d)
        b = schitat_h(h, d2, cols, k2, H2, spec)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out["utechka"] = max(out["utechka"], G14.razlichie(a["F"], b["F"], ok), G14.razlichie(a["ekstra"], b["ekstra"], ok))
        for L in PORYADOK:
            if L != "DKm" or h in DKB.gorizonty_dkb():
                out[f"aktiven_{L.lower()}"] = min(out[f"aktiven_{L.lower()}"], float(np.abs(a["F"][f"G16b_{L}"][ok] / a["F"]["G7d"][ok] - 1).max() > 1e-6))
        for L in ("pu", "osu"):
            e = a["ekstra"]
            out[f"aktiven_usech_{L}"] = min(out[f"aktiven_usech_{L}"], float(np.abs(e[f"{L}_m"][ok] / e[f"{L}_m0"][ok] - 1).max() > 1e-9))
        out["aktiven_podmena"] = min(out["aktiven_podmena"], float(a["n_sk"][0] != b["n_sk"][0] and a["n_sk"][1] != b["n_sk"][1]))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: все варианты на h5 и h22 в окнах вокруг 13.09.2019, 24.01.2022 и 15.04.2025; активность слоёв, усечения и подмены на проверяемых датах."""
    out, ktx, H = {}, DD.kontekst(), G14.istochnik_h1("full")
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
    d7 = G14.sverka_g7d(S | dict(tab={"REZ": S["tab"]["REZ_B"]}))  # в `sverka_g7d` таблица REZ круга называется REZ
    print(f"Г7д против рядов и REZ круга 13 (G7d_*.parquet, 12 срезов; М17 — 9): макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    dec = S["dec"]
    print("Г16б:", dec["g16b"], "| принятие:", {L: dec["pr"][L]["prinyat"] for L in dec["pr"]})
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий и ряда h1 с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
