"""Правило допуска и выбора кругов на новой опоре — чистые функции, параметризованные кругом (`RULES`).

Круг 8 — `krug_8/KARTOCHKA_K8.md` п. 5; круг 9 — `krug_9/KARTOCHKA_K9.md` п. 5. Строка пары — словарь: stupen, forma, h, rol (`vybor` / `ryadom` / `spravka`), gruppa (опора x у круга 8,
сочетание «опора·связь» у круга 9), konstr (`12` — свои деревья, `v100` — общие), dev (М17 dev), full_a (М17 full, чтение А), full_b (чтение Б — в правиле не участвует), t19 (тест 2019).
Допуск — ТОЛЬКО по чтению А: full и 2019 не выше целей своего горизонта и, на h5 и h22, full не выше дополнительной цели (`full_plus`). Выбор — по dev среди допущенных.
Ничья в пределах `tie` (0,1 %) решается карточкой: у круга 8 — в пользу опоры k (п. 7), у круга 9 на h1 — в пользу сочетания, выбранного на h5 и h22 (п. 4).
Функции `full_of`, `dev_of`, `checks`, `choose_g` вызываются через модуль: тесты подменяют их мутантами.
"""
from __future__ import annotations

HS_G = (5, 22)  # горизонты одной конструкции
RULES = {
    8: {"g_konstr": "v100", "h1_konstr": ("12",), "h1_tie_to_g": False, "prefer": "k", "tie": 0.001},
    9: {"g_konstr": "v100", "h1_konstr": ("12", "v100"), "h1_tie_to_g": True, "prefer": None, "tie": 0.001},
    # круг 10 (карточка п. 4): ОДНА опора o* на три горизонта (`fixed_opora`; её имя задаёт файл `OPORY_K10_dev.csv`, `st` и справки не выбираются); h1 — лучшая по dev из `12` и `v100`, ничья 0,1 % — `v100`
    10: {"g_konstr": "v100", "h1_konstr": ("12", "v100"), "h1_tie_to_g": True, "prefer": None, "tie": 0.001, "fixed_opora": True},
    # круг 11 (карточка п. 4): опора из шести по среднему отношению dev к K14, доля и форма свои на горизонт — `st36_pravilo.choose_k11`
    11: {"tie": 0.001, "k11": True},
}
TAKEN, NOT_TAKEN = "допущена", "цель не взята"


def le(x: float, bound: float) -> bool:
    """x ≤ bound с округлением до 12 знаков (гасит шум float на границе)."""
    return round(x, 12) <= round(bound, 12)


def full_of(r: dict) -> float:
    """М17 full для допуска и статуса — чтение А (каноническое); чтение Б в правиле не участвует."""
    return r["full_a"]


def dev_of(r: dict) -> float:
    """Мера отбора — М17 dev."""
    return r["dev"]


def checks(h: int, goals: dict) -> list:
    """[(название, поле строки, граница)]: full и 2019 против целей горизонта; на h5 и h22 — ещё дополнительная цель full."""
    out = [("full", "full", goals[("full", h)]), ("2019", "t19", goals[("test2019", h)])]
    if ("full_plus", h) in goals:
        out.append(("full+", "full", goals[("full_plus", h)]))
    return out


def dopusk(r: dict, goals: dict) -> tuple:
    """(допущена, причина отказа): все проверки `checks` по чтению А."""
    why = []
    for name, field, bound in checks(r["h"], goals):
        v = full_of(r) if field == "full" else r["t19"]
        if not le(v, bound):
            why.append(f"{name} {v:.4f} > цель {bound:.3f}")
    return not why, "; ".join(why)


def mark(rows: list, goals: dict) -> list:
    """Копии строк с полями dop (bool) и why."""
    out = []
    for r in rows:
        ok, why = dopusk(r, goals)
        out.append({**r, "dop": ok, "why": why})
    return out


def best(rows: list):
    """Наименьший dev; ничья — по имени ступени, затем формы."""
    return min(rows, key=lambda r: (dev_of(r), r["stupen"], r["forma"])) if rows else None


def _within(r: dict, top: dict, tie: float) -> bool:
    return dev_of(r) <= dev_of(top) * (1.0 + tie)


def group_ratio(per_h: dict, dev_ref: dict) -> float:
    """Среднее по h5 и h22 отношения dev пары группы к dev самой HAR-J K14."""
    return sum(dev_of(per_h[h]) / dev_ref[h] for h in HS_G) / len(HS_G)


def pick_group(ratios: dict, prefer) -> str:
    """Группа с меньшим средним отношением; в пределах 0,1 % предпочтительная (`prefer`), иначе по имени."""
    lo = min(ratios.values())
    near = [g for g, v in ratios.items() if v <= lo * 1.001]
    return prefer if prefer in near else min(near, key=lambda g: (ratios[g], g))


def choose_g(rows: list, rule: dict, dev_ref: dict) -> tuple:
    """(группа | None, {h: строка | None}): одна группа (опора и связь) на h5 и h22.

    Группа допущена, если на обоих горизонтах есть допущенная пара ступени `g_konstr`; из допущенных групп — меньшее среднее отношение к K14 (`pick_group`); лучшая по dev допущенная
    пара — на каждом горизонте своя (форма своя). Допущенных групп нет — берётся группа с меньшим средним отношением среди ВСЕХ пар (статус каждой пары — по её допуску)."""
    pool = [r for r in rows if r["konstr"] == rule["g_konstr"] and r["h"] in HS_G]
    groups = sorted({r["gruppa"] for r in pool})

    def per_h(g, only_ok):
        sel = {h: best([r for r in pool if r["gruppa"] == g and r["h"] == h and (r["dop"] or not only_ok)]) for h in HS_G}
        return sel if all(sel.values()) else None

    for only_ok in (True, False):
        have = {g: per_h(g, only_ok) for g in groups}
        have = {g: v for g, v in have.items() if v}
        if have:
            g = pick_group({k: group_ratio(v, dev_ref) for k, v in have.items()}, rule["prefer"])
            return g, have[g]
    return None, {h: None for h in HS_G}


def choose_h1(rows: list, rule: dict, g, g_rows: dict) -> tuple:
    """(строка | None, взята ли цель) для h1: лучшая по dev допущенная из `h1_konstr`; ничья 0,1 % — по карточке круга."""
    pool = [r for r in rows if r["h"] == 1 and r["konstr"] in rule["h1_konstr"]]
    adm = [r for r in pool if r["dop"]]
    top = best(adm)
    if top is None:
        return best(pool), False
    near = [r for r in adm if _within(r, top, rule["tie"])]
    for keep in ((lambda r: rule["h1_tie_to_g"] and g is not None and r["konstr"] == rule["g_konstr"] and r["gruppa"] == g),
                 (lambda r: rule["prefer"] is not None and r["gruppa"] == rule["prefer"])):
        pick = best([r for r in near if keep(r)])
        if pick is not None:
            return pick, True
    return top, True


def only_opora(rows: list, opora: str) -> list:
    """Круг 10: в выбор идут только пары опоры o* на всех трёх горизонтах (`st`, другие опоры и справки — «рядом»). Вызывается через модуль: тест подменяет мутантом."""
    return [r for r in rows if r["gruppa"] == opora]


def choose(rows: list, krug: int, goals: dict, dev_ref: dict, opora=None) -> dict:
    """{h: {"row": строка | None, "status": «допущена» | «цель не взята», "gruppa": …}} по строкам пар ролей `vybor` (прочие роли в выбор не входят).

    `dev_ref` — {h: М17 dev самой HAR-J K14}; `opora` — имя опоры o* (обязательно у круга с `fixed_opora`, иначе ValueError до записи; прочим кругам не нужна). Круг без правила — KeyError до всякой записи."""
    rule = RULES[krug]
    cand = [r for r in rows if r["rol"] == "vybor"]
    if rule.get("fixed_opora"):
        if not opora:
            raise ValueError(f"круг {krug}: опора o* не названа")
        cand = only_opora(cand, opora)
    cand = mark(cand, goals)
    if rule.get("k11"):
        from . import st36_pravilo  # лениво: st36_pravilo импортирует этот модуль
        return st36_pravilo.choose_k11(cand, goals, dev_ref)
    g, g_rows = choose_g(cand, rule, dev_ref)
    h1, h1_ok = choose_h1(cand, rule, g, g_rows)
    out = {1: {"row": h1, "status": TAKEN if h1_ok else NOT_TAKEN}}
    for h in HS_G:
        out[h] = {"row": g_rows[h], "status": TAKEN if g_rows[h] and g_rows[h]["dop"] else NOT_TAKEN}
    for h, v in out.items():
        v["gruppa"] = v["row"]["gruppa"] if v["row"] else None
    return out
