"""Круг 17, часть Б (К20, Z33): слой Мс — дни вступления в силу пересмотров международного индекса MSCI (`pravila_ms`) поверх Г17д на h1, h5, h22 (где непусто); принятие по правилу К20 (У-15) → Г17п; принят — Г17р, С17д, С17р пересобираются на Г17п тем же составом.

`python3 -m models_v2.gl3v.gibrid.krug17_b` — считает части А и Б (режим «ab» `krug17_a.schitat_h`) и пишет `docs/plany/gibrid/krug_17/{REZ,SLOI,KONTROL,ZNACH,PO_GODAM,PERIOD_2026,SOSTAV_2026}_AB.csv`, `YACHEJKI_B.csv`, `POPYTKI_k17ab.csv`, `OTKRYTIYA_k17ab.csv` и ряды цепочек `data/regen/gl3v_gibrid/krug_17/*.parquet`;
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г7д с кругом 13 (до 1e-9), Г16д, Г16р, С16д, С16р (прежние ряды) — только как справка; утечка на трёх настоящих датах (подмена rv с tp > d, фактов с публикацией > d, дат пересмотров с объявлением ≥ d). rc 0 — всё совпало.
`--tablicy` печатает шесть чисел и планки из записанных таблиц. Принятый слой — режим «p» (пересборка): Г17п = Г17д с Мс в Э и Э⁰; слагаемое Др и цепочка С — на нём. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys

import pandas as pd

from . import krug1 as K1, krug7_g7 as G7, krug17_a as A, krug17_ab_tabl as T, pravila_ms as PM
from .krug1 import GOR

OUT_T, OUT_D = T.OUT_T, A.OUT_D
TOL = A.TOL


def dobavit_p(R: dict, y: dict, prinyat: bool) -> float:
    """Столбец `f_G17p` во всех панелях: Г17д, если слой Мс не принят; принят — пересборка в режиме «p» (Мс в Э и Э⁰ до ДК и В4): `G17p`, `G17p_r`, `G17p_r_k`, `S17p_d`, `S17p_r`.
    Возвращает макс. |Δ| ряда `G17p` пересборки против слоя `G17m` («ab»): 0 по построению (проверка кода), 0, если слой не принят."""
    if not prinyat:
        for P in [*(R[k][h]["P"] for k in R for h in GOR), *(y[h]["P"] for h in GOR)]:
            P["f_G17p"] = P["f_G17d"]
        return 0.0
    R2, y2 = A.schitat_vse("p")
    d = 0.0
    for P, Q in [(R[k][h]["P"], R2[k][h]["P"]) for k in R for h in GOR] + [(y[h]["P"], y2[h]["P"]) for h in GOR]:
        if not (P[["ticker", "date", "tp"]].to_numpy() == Q[["ticker", "date", "tp"]].to_numpy()).all():
            raise ValueError("строки пересборки не совпали с панелью")
        for n in ("G17p", "G17p_r", "G17p_r_k", "S17p_d", "S17p_r"):
            P[f"f_{n}"] = Q[f"f_{n}"].to_numpy()
        d = max(d, float(abs(P["f_G17m"].to_numpy() - P["f_G17p"].to_numpy()).max()))
    return d


def schitat_vse() -> dict:
    R, y = A.schitat_vse("ab")
    komp = {h: K1.komponenty(h, *(G7.pan7(p, h) for p in ("full", "T2019"))) for h in GOR}
    T.dobavit_k16(R, y)
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    for P in [*Pf.values(), *Pt.values(), *(y[h]["P"] for h in GOR)]:
        P["f_G17p"] = P["f_G17d"]
    pr = T.prinyatie(T.rez_vse(Pf, Pt, komp, T.varianty(False)), T.izmenil(Pf))
    dp = dobavit_p(R, y, pr["Ms"]["prinyat"])
    tab, ryady = T.tablicy_ab(R, y, komp, K1.REG, pr)
    return dict(tab=tab, ryady=ryady, R=R, y=y, pr=pr, dp=dp)


def utechka_ok(u: dict) -> bool:
    """Утечка 0 на всех датах; слои и подмена действуют. Слой Мс действует в окнах 2019 и 2022 годов (пересмотры до 09.03.2022), в окне 2025 года пуст; подмена дат пересмотров меняет слой только в 2019 году:
    в 2022 и 2025 годах объявления ≥ d и фиктивный пересмотр (d + 15 суток) лежат за границей действия слоя 09.03.2022 и в ячейку не входят (0 — правило, не дефект)."""
    ok = True
    for k, v in u.items():
        god = k[-4:]
        if k.startswith("utechka"):
            ok &= v == 0.0
        elif "_podmena_ms_" in k:
            ok &= v == (1.0 if god == "2019" else 0.0)
        elif "_ms_" in k:
            ok &= v == (1.0 if god != "2025" else 0.0)
        else:
            ok &= v == 1.0
    return bool(ok)


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(T.shest_chisel(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    S = schitat_vse()
    ok = A.zapis_ili_sverka(S["tab"], S["ryady"], check)
    d7 = A.sverka_g7d(S["R"], S["y"])
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    print(f"Г17п (слой Мс) против пересборки в режиме «p»: макс. |Δ| = {S['dp']:.1e}")
    ok &= S["dp"] == 0.0
    for L, p in S["pr"].items():
        print(f"принятие слоя {T.SLOI[L][0]}:", "ПРИНЯТ" if p["prinyat"] else "НЕ ПРИНЯТ", "—", p["prichina"])
    if check:
        u = A.utechka_real(PM.zagruzit())
        print("утечка (подмена rv с tp > d, фактов с публикацией > d, дат пересмотров с объявлением ≥ d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= utechka_ok(u)
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
