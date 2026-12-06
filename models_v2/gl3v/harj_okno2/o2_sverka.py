"""HARJ-OKNO2: сверка с пятью ожиданиями карточки (`docs/plany/harj/OKNO2/KARTOCHKA.md`). Правила записаны в `GATES.md` до счёта (период А): «сбылось» только если выполнены все части ожидания. Числа — из таблиц `o2_metriki` и `o2_dm`."""
from __future__ import annotations

import numpy as np

from . import o2_spec as S
from .o2_tablicy import HS, equal_years, fmt, num

SHORT = S.SHORT


def _m(M, wid, h, col, period="A") -> float:
    return float(M[(M["okno"] == wid) & (M["h"] == h) & (M["period"] == period)][col].iloc[0])


def _dm(DM, wid, h, var, period="A") -> dict:
    return DM[(DM["okno"] == wid) & (DM["h"] == h) & (DM["period"] == period) & (DM["variant"] == var)].iloc[0]


def e1(M, DM) -> tuple:
    gaps = {w: [_m(M, w, h, "otkl_ot_bazy_pct") for h in HS] for w in SHORT}
    out = [f"{S.label(w)}: {' / '.join(fmt(g) for g in gs)} % (h1 / h5 / h22)" for w, gs in gaps.items()]
    in_range = all(10.0 <= g <= 40.0 for gs in gaps.values() for g in gs)
    sig = {(w, v): _dm(DM, w, 5, v)["znachimo"] for w in SHORT for v in ("карточка", "проект")}
    out += [f"h5, {S.label(w)}: p карточка {num(_dm(DM, w, 5, 'карточка')['p2'], 4)} ({sig[(w, 'карточка')]}), p проект {num(_dm(DM, w, 5, 'проект')['p2'], 4)} ({sig[(w, 'проект')]})" for w in SHORT]
    out_cells = [f"{S.label(w)} h{h}: {fmt(g)} %" for w, gs in gaps.items() for h, g in zip(HS, gs) if not 10.0 <= g <= 40.0]
    bad = [n for n, ok in ((f"разрыв вне 10–40 % в {len(out_cells)} из 9 клеток ({'; '.join(out_cells)})", in_range), ("h5: не значимо хуже в обоих вариантах у всех трёх окон", all(v == "хуже" for v in sig.values()))) if not ok]
    return not bad, bad, out


def e2(T) -> tuple:
    dev = {w: [float(T[(T["okno"] == w) & (T["h"] == h)]["otkl_ot_bazy_pct"].iloc[0]) for h in HS] for w in SHORT}
    out = [f"{S.label(w)}: {' / '.join(fmt(x) for x in v)} % к базовой (h1 / h5 / h22)" for w, v in dev.items()]
    bad = [f"{S.label(w)} h{h}: {fmt(x)} % вне −9…−2" for w, v in dev.items() for h, x in zip(HS, v) if not -9.0 <= x <= -2.0]
    return not bad, bad, out


def e3(M, DM) -> tuple:
    dev = {h: _m(M, S.RAS, h, "otkl_ot_bazy_pct") for h in HS}
    out = ["расширяющееся к базовой: " + " / ".join(fmt(dev[h]) for h in HS) + " % (h1 / h5 / h22; на h1 знак не предсказывался)"]
    verd = {h: (_dm(DM, S.RAS, h, "карточка")["znachimo"], _dm(DM, S.RAS, h, "проект")["znachimo"]) for h in HS}
    out += [f"h{h}: вердикт «карточка» — {a}, «проект» — {b}" for h, (a, b) in verd.items()]
    bad = [f"h{h}: {fmt(dev[h])} % вне −8…−3" for h in (5, 22) if not -8.0 <= dev[h] <= -3.0]
    if not any(verd[h][0] != verd[h][1] for h in (5, 22)):
        bad.append("на h5 и h22 варианты теста дают одинаковый вердикт")
    return not bad, bad, out


def e4(RS) -> tuple:
    eq, diff, _ = equal_years(RS)
    first = min([y for y in diff if y <= 2025], default=None)
    out = [f"годы совпадения: {eq}; первый год различия среди 2017–2025: {first}"]
    bad = []
    if any(y <= 2020 for y in diff):
        bad.append(f"различие раньше 2021: {[y for y in diff if y <= 2020]}")
    if first not in (2021, 2022):
        bad.append(f"первый год различия {first}, ожидался 2022 (допускалось 2021)")
    return not bad, bad, out


def e5(M) -> tuple:
    r = {h: (_m(M, "O2.W12", h, "dolya_zamen_pct"), _m(M, S.BASE, h, "dolya_zamen_pct")) for h in HS}
    ratio = {h: (a / b if b > 0 else float("inf")) for h, (a, b) in r.items()}
    out = [f"h{h}: доля замен O2.W12 {fmt(a, 2, False)} % против {fmt(b, 2, False)} % у базовой, в " + (fmt(ratio[h], 1, False) if np.isfinite(ratio[h]) else "∞") + " (во сколько раз)" for h, (a, b) in r.items()]
    return all(v >= 2.0 for v in ratio.values()), [] if all(v >= 2.0 for v in ratio.values()) else ["отношение долей меньше 2 хотя бы на одном h"], out


def sverka(M, DM, T, RS) -> list:
    """[(номер, «сбылось» | «нет», причины невыполнения, подробности)] — пять ожиданий."""
    return [(i, "сбылось" if ok else "нет", bad, det) for i, (ok, bad, det) in enumerate((e1(M, DM), e2(T), e3(M, DM), e4(RS), e5(M)), 1)]


def short_verdict(M, T) -> tuple:
    """(k из 9 клеток периода до 2025, где окна 1; 1,5; 2 года точнее базового; m из 9 в тесте 2019, фраза-вывод)."""
    k = sum(_m(M, w, h, "otkl_ot_bazy_pct") < 0 for w in SHORT for h in HS)
    m = sum(float(T[(T["okno"] == w) & (T["h"] == h)]["otkl_ot_bazy_pct"].iloc[0]) < 0 for w in SHORT for h in HS)
    word = "нет" if k == 0 else ("да" if k == 9 else "только в части клеток")
    return k, m, (f"Точнее ли короткие окна (1; 1,5; 2 года), чем 62 месяца: {word} — точнее в {k} из 9 клеток «окно × горизонт» за 2017–2025 и в {m} из 9 клеток теста 2019.")
