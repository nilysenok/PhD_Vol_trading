"""Круг 17, часть В (К20, Z32): Г17в — Г16д со слоем Об («всплеск объёма торгов», `pravila_ob`, `obem`), если слой принят по правилу К20; иначе Г17в = Г16д.

`python3 -m models_v2.gl3v.gibrid.krug17_v` — считает и пишет `docs/plany/gibrid/krug_17/*_V.csv`, `POPYTKI_k17v.csv`, `OTKRYTIYA_k17v.csv`, `data/regen/gl3v_gibrid/krug_17/*.parquet` (Г16д, слой, Г17в × четыре среза × три горизонта) и `data/regen/gl3v_gibrid/obem/*`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г16д — с рядами и `REZ_A` круга 16 и Г7д с кругом 13 (до 1e-9), признак объёма — с записанным, утечка на настоящих рядах (13.09.2019, 24.01.2022, 15.04.2025); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел из записанных таблиц. Цепочка: ансамбль → Об (множитель ячейки на Э и Э⁰) → ДК и В4 (`krug7_g7.cepochka7`), как Ос в Г14. Выбранные чтения — `GATES_Z32.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
Ряды: `G16d`, `G17v_sloj`, `G17v` × full, T2019, Y2026, pul2026_2017_2025 × h1, h5, h22 (ticker, date, tp, f, rv, loss).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug7_g7 as G7, krug13_g13 as G13, krug14_g14 as G14, krug16_a as G, krug17_v_tabl as T, obem as OB, pravila_ob as PB, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_17"
K16_T, K16_D = puti.REPO / "docs/plany/gibrid/krug_16", puti.REPO / "data/regen/gl3v_gibrid/krug_16"
TOL = 1e-9
DATY_UTECHKI = {"2019-09-13": ("2017-01-03", "2019-12-31"), "2022-01-24": ("2020-01-02", "2022-06-30"), "2025-04-15": ("2023-01-02", "2025-09-30")}


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, P: pd.DataFrame) -> dict:
    """Г7д, Г16д, слой Об и его контроль на строках `df` одного горизонта (отсортирован по бумаге и дате); `P` — признак объёма (`obem.priznak`). Слой — к Э и Э⁰ Г16д, далее ДК и В4."""
    kesh = {}
    a, b = (G.baza(df, cols, ktx, s, kesh) for s in "ab")
    c = b["c"]
    tid, date, tp, rv = c["a"]
    F, ex = {"G7d": a["f"], "G16d": b["f"]}, {}
    for imya, kon in (("G17v_sloj", False), ("G17v_k", True)):
        y = PB.yacheiki(b["d"]["ticker"].to_numpy(), date, P, kon)
        L = PB.sloj_ob(date, tp, rv, tid, b["E"], b["E0"], y, c["gap"], c["ex"])
        F[imya] = G7.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
        if not kon:
            ex = dict(ob_vsplesk=(y > 0).astype(int), ob_m=L["m"], ob_n=L["n"], ob_yach=L["yach"])
    return dict(F=F, ekstra=ex, cols=list(cols), d=b["d"])


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период, признак объёма) — все варианты на ленте периода."""
    h, per, P = zad
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, G.kontekst16(), P)
    return dict(P=G.panel(r), cols=r["cols"])


def schitat_vse() -> dict:
    P = OB.priznak(OB.dnevnoj_obem())
    zad = [(h, p, P) for h in (22, 5, 1) for p in G.PERIODY_ZADACH]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip([(z[0], z[1]) for z in zad], ex.map(zadacha, zad)))
    R = {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[(h, "Y2026")] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, pr = T.tablicy_vse(R, y, komp, K1.REG)
    return dict(tab=tab, ryady=ryady, R=R, y=y, pr=pr, priznak=P)


def zapis_ili_sverka(S: dict, check: bool) -> bool:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    OB.OUT_D.mkdir(parents=True, exist_ok=True)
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
    f = OB.OUT_D / "PRIZNAK_OB.parquet"
    if check:
        same = f.exists() and _ravny(S["priznak"], pd.read_parquet(f))
        print(f"PRIZNAK_OB.parquet: {len(S['priznak'])} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        ok &= same
    else:
        S["priznak"].to_parquet(f, index=False)
    return ok


def sverka_g16d(S: dict) -> dict:
    """Г16д этого прогона против `krug_16`: макс. |Δ| М17 по строкам `G16d` таблицы `REZ_A` (три горизонта × три среза) и макс. отн. |Δ| f рядов `G16d_*.parquet` (12 рядов); несовпадение строк — бесконечность."""
    a = pd.read_csv(K16_T / "REZ_A.csv").query("pravilo == 'G16d'").set_index(["h", "period"])["m17"]
    b = S["tab"]["REZ_V"].query("pravilo == 'G16d'").set_index(["h", "period"])["m17"]
    dm, df_ = float(np.abs(b.reindex(a.index).to_numpy() - a.to_numpy()).max()), 0.0
    for k, v in S["ryady"].items():
        if not k.startswith("G16d_"):
            continue
        old = pd.read_parquet(K16_D / f"{k}.parquet")
        if len(old) != len(v) or not (old["ticker"].to_numpy() == v["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == v["date"].to_numpy()).all():
            return dict(f=float("inf"), m17=float("inf"))
        df_ = max(df_, float(np.abs(v["f"].to_numpy() / old["f"].to_numpy() - 1).max()))
    return dict(f=df_, m17=dm)


def podmena17(df: pd.DataFrame, cols, ktx: dict, V: pd.DataFrame, d) -> tuple:
    """Копии входов для проверки утечки: лента и контекст — `krug13_g13.podmena13` (rv со строк tp > d ×3,7; признаки и ряды пула date > d; закрытия > d ×1,9; события после d); объём с датой > d ×3,7."""
    d2, k2 = G13.podmena13(df, cols, ktx, d)
    return d2, k2, OB.podmenit_posle(V, d)


def utechka(df: pd.DataFrame, cols, ktx: dict, V: pd.DataFrame, d, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (кроме контроля) и составляющих слоя на строках date ≤ d при подмене входов после d: должно быть 0; `aktiven_ob` — слой действует на проверяемых строках (ряд слоя ≠ Г16д),
    `aktiven_podmena` — подмена меняет прогноз слоя после d и признак объёма после d."""
    d = np.datetime64(pd.Timestamp(d))
    Pa = OB.priznak(V)
    a = schitat_h(h, df, cols, ktx, Pa)
    d2, k2, V2 = podmena17(df, cols, ktx, V, d)
    Pb = OB.priznak(V2)
    b = schitat_h(h, d2, cols, k2, Pb)
    ok = df["date"].to_numpy("datetime64[ns]") <= d
    fa, fb = a["F"]["G17v_sloj"], b["F"]["G17v_sloj"]
    return dict(utechka=max(G14.razlichie(a["F"], b["F"], ok), G14.razlichie(a["ekstra"], b["ekstra"], ok)),
                aktiven_ob=float(np.abs(fa[ok] / a["F"]["G16d"][ok] - 1).max() > 1e-6), aktiven_podmena=float(np.abs(fa[~ok] - fb[~ok]).max() > 0 and (Pa["vsplesk"].to_numpy() != Pb["vsplesk"].to_numpy()).any()))


def srez(h: int, a: str, b: str) -> tuple:
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


def utechka_data(d: str, gor=(1, 5, 22), V=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`DATY_UTECHKI`) на горизонтах `gor`: `{utechka_h*, aktiven_*_h*}`."""
    a, b = DATY_UTECHKI[d]
    V, ktx, out = OB.dnevnoj_obem() if V is None else V, G.kontekst16(), {}
    for h in gor:
        df, cols = srez(h, a, b)
        r = utechka(df, cols, ktx, V, d, h)
        out |= {f"{k}_h{h}_{d[:4]}": v for k, v in r.items()}
    return out


def utechka_real() -> dict:
    out, V = {}, OB.dnevnoj_obem()
    for d in DATY_UTECHKI:
        out |= utechka_data(d, V=V)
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
    d16 = sverka_g16d(S)
    print(f"Г16д против `krug_16` (12 рядов `G16d_*`; М17 — 9 чисел `REZ_A`): макс. отн. |Δ| f = {d16['f']:.2e}; макс. |Δ| М17 = {d16['m17']:.2e}")
    d7 = G14.sverka_g7d(S | dict(tab={"REZ": S["tab"]["REZ_V"]}))
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d16["f"] < TOL and d16["m17"] < TOL and d7["f"] < TOL and d7["m17"] < TOL
    print("принятие слоя Об:", "ПРИНЯТ" if S["pr"]["prinyat"] else "НЕ ПРИНЯТ", "—", S["pr"]["prichina"])
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий и объёма с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if k.startswith("utechka")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
