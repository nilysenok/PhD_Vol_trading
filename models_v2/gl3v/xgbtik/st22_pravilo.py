"""Правило круга 7 (карточка ступеней, запись «блок X-021 … до счёта круга 7», абзац «Правило круга 7 и далее»), кодом. Только h5 и h22; h1 не пересчитывается.

Мера горизонта — отношение М17 QLIKE на full (строгое окно) к HAR-J K11.Jl15: h5 0,7258; h22 0,8848. Планки (числа карточки, не пересчитываются): 1 % — ≤ 0,7185 / ≤ 0,8760;
3 % — ≤ 0,7040 / ≤ 0,8583; 4 % — ≤ 0,6968 / ≤ 0,8494; цели владельца 0,700 и 0,855 — справка. Допуск пары (ступень, форма): 2019 не хуже нынешнего (h5 ≤ 0,3741; h22 ≤ 0,4555)
И прежние цели (full — TSELI.csv: h5 ≤ 0,930, h22 ≤ 1,100; 2019 — h5 ≤ 0,385, h22 ≤ 0,459). Выбор по горизонту отдельно: среди допущенных пар не-справочных ступеней — лучшая по М17 dev
(цель не позже 31.12.2021); ничья по dev — по имени ступени, затем формы. Справочные строки без деревьев (имена на «_0») и общая модель в выбор не входят. Функции чистые.
"""
from __future__ import annotations

HS = (5, 22)
HARJ = {5: 0.7258, 22: 0.8848}  # М17 full HAR-J K11.Jl15, строгое окно
PLANKI = {5: ((0.6968, "4 %"), (0.7040, "3 %"), (0.7185, "1 %")), 22: ((0.8494, "4 %"), (0.8583, "3 %"), (0.8760, "1 %"))}  # от строгой к мягкой
CELI_VLADELTSA = {5: 0.700, 22: 0.855}
T19_MAX = {5: 0.3741, 22: 0.4555}  # 2019 не хуже нынешнего


def le(x: float, bound: float) -> bool:
    """x ≤ bound с округлением до 12 знаков (гасит шум float на границе)."""
    return round(x, 12) <= round(bound, 12)


def otnoshenie_pct(h: int, full: float) -> float:
    """М17 full / HAR-J, в процентах (100 = как HAR-J; меньше — лучше)."""
    return 100.0 * full / HARJ[h]


def planka(h: int, full: float) -> str:
    """Самая строгая из планок 4 % / 3 % / 1 %, которую взяла пара, иначе «нет»."""
    return next((name for bound, name in PLANKI[h] if le(full, bound)), "нет")


def dopusk(h: int, full: float, t19: float, goals: dict) -> tuple:
    """(допущена, причина отказа или ''): 2019 ≤ нынешнего; full и 2019 в прежних целях `goals` {(окно, h): цель}."""
    why = []
    if not le(t19, T19_MAX[h]):
        why.append(f"2019 {t19:.4f} > {T19_MAX[h]:.4f}")
    if not le(full, goals[("full", h)]):
        why.append(f"full {full:.4f} > цель {goals[('full', h)]:.3f}")
    if not le(t19, goals[("test2019", h)]):
        why.append(f"2019 {t19:.4f} > цель {goals[('test2019', h)]:.3f}")
    return not why, "; ".join(why)


def choose(rows: list) -> dict:
    """{h: строка | None}: среди допущенных не-справочных пар — наименьший М17 dev. Строка — словарь с ключами stupen, forma, h, dev, dopusk (bool), spravka (bool)."""
    out = {}
    for h in HS:
        ok = [r for r in rows if r["h"] == h and r["dopusk"] and not r["spravka"]]
        out[h] = min(ok, key=lambda r: (r["dev"], r["stupen"], r["forma"])) if ok else None
    return out
