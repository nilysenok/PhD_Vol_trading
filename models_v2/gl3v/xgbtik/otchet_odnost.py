"""Одностороннее правило близости (X-012, 04.12.2026; карточка ступеней, запись «уточнение владельца X-012»).

Отклонение d = факт / цель − 1; вклад числа = max(0, d); мера версии B = наибольший вклад среди шести чисел (М17 full и М17 2019
на h1, h5, h22); «в воротах» — B ≤ 5 %; планка — «5 %», «3 %», «2 %» или «нет» по B. Отклонения вниз в меру не входят.
Картина А — одна пара (ступень, форма) на три горизонта: наименьшая B; картина Б — своя пара на горизонт: наименьшая мера горизонта
b_h = max вкладов двух его чисел, B_Б = max b_h. При разнице меры меньше 0,1 п. п. (в том числе при нуле) — лучшая по М17 dev
(для А — по среднему рангу трёх горизонтов, для Б — по М17 dev этого горизонта); дальше — меньше входов, имя. Справка Т0 (общая модель) не кандидат;
ступени T13_0, T15_0, T15j_0 (опора без деревьев, не XGBoost) — справочные строки: в полных таблицах остаётся, в выбор картин А и Б не входит (решение дирижёра, класс B).
"""
from __future__ import annotations

from .otchet_metrika import WINDOWS
from .otchet_vybor import HS, mean_rank

BAND = 0.05
SPRAVKA = ("T13_0",) + ("T15_0", "T15j_0") + ("T16q_0", "T16s_0", "T16r_0") + ("T17l_0", "T17p_0", "T17o_0") + ("T18g_0", "T18gp_0") + ("T12_17o_d", "T12_17o_d5")  # ступени-справки (опора без деревьев): остаются в полных таблицах, в выбор картин не входят
STEP = 0.001  # 0,1 п. п.: меры ближе этого считаются равными, выбор — по dev
PLANKI = ((0.02, "2 %"), (0.03, "3 %"), (BAND, "5 %"))  # от строгой к мягкой


def note(stage: str) -> str:
    """Пометка строки полной таблицы: ступень-справка в выбор не входит."""
    return "справка: опора без деревьев" if stage in SPRAVKA else ""


def r12(x: float) -> float:
    """Округление гасит шум float на границах (1,05 / 1,0 − 1 = 0,05000000000000004)."""
    return round(x, 12)


def vklad(fact: float, target: float) -> float:
    """Вклад числа в меру: только хуже цели; точнее цели — 0."""
    return max(0.0, fact / target - 1.0)


def vklady(fact: dict, T: dict) -> dict:
    """{(окно, h): вклад} по шести числам; ключи fact и T — (окно, h)."""
    return {k: vklad(fact[k], T[k]) for k in fact}


def mera(v: dict, hs=HS) -> float:
    """Наибольший вклад среди чисел горизонтов `hs` (по умолчанию — мера версии B)."""
    return max(v[(w, h)] for h in hs for w in WINDOWS)


def planka(b: float) -> str:
    for lim, name in PLANKI:
        if r12(b) <= lim:
            return name
    return "нет"


def v_vorotah(b: float) -> bool:
    return r12(b) <= BAND


def huzhe(v: dict, hs=HS) -> list:
    """[(h, окно, вклад)] — числа горизонтов `hs` хуже цели больше чем на 5 % (строго больше)."""
    return [(h, w, v[(w, h)]) for h in hs for w in WINDOWS if r12(v[(w, h)]) > BAND]


def _group(pool: list, m: dict) -> list:
    lo = min(m[c.key] for c in pool)
    return [c for c in pool if r12(m[c.key] - lo) < STEP]


def pick_a(cands: list, T: dict):
    """Картина А: пара с наименьшей B; в пределах 0,1 п. п. — лучшая по среднему рангу М17 dev; None, если кандидатов нет."""
    cands = [c for c in cands if c.key[0] not in SPRAVKA]
    pool = [c for c in cands if not c.pooled]
    if not pool:
        return None
    g = _group(pool, {c.key: mera(vklady(c.fact, T)) for c in pool})
    return min(g, key=lambda c: (mean_rank(c, g), c.n_inputs, c.key))


def pick_b(cands: list, T: dict) -> dict:
    """Картина Б: {h: пара с наименьшей мерой горизонта; в пределах 0,1 п. п. — лучшая по М17 dev этого h}."""
    cands = [c for c in cands if c.key[0] not in SPRAVKA]
    pool = [c for c in cands if not c.pooled]
    out = {}
    for h in HS if pool else ():
        g = _group(pool, {c.key: mera(vklady(c.fact, T), (h,)) for c in pool})
        out[h] = min(g, key=lambda c: (c.dev[h], c.n_inputs, c.key))
    return out


def mera_b(sel: dict, T: dict) -> float:
    """B_Б = наибольшая мера горизонта среди выбранных пар."""
    return max(mera(vklady(c.fact, T), (h,)) for h, c in sel.items())
