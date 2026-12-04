"""Формулировки, зависящие от чисел: выводятся кодом из чисел, не пишутся руками (№ 125, № 140)."""
from __future__ import annotations

from .itog_base import dec, pct

ALPHA = 0.05


def dev_pct(fact: float, goal: float) -> float:
    """Отклонение от цели, % = 100·(факт / цель − 1); QLIKE: меньше — лучше, отрицательное — ниже цели."""
    return 100.0 * (fact / goal - 1.0)


def reach(fact: float, goal: float) -> str:
    return "достигнута" if fact <= goal else "не достигнута"


def vs_word(delta_pct: float) -> str:
    """Разница XGBoost к базе, % = 100·(М17 XGBoost / М17 базы − 1): отрицательная — XGBoost лучше."""
    if delta_pct < 0:
        return "лучше"
    return "хуже" if delta_pct > 0 else "без разницы"


def flag_word(ok: bool) -> str:
    return "выполнено" if ok else "не выполнено"


def yes_no(ok: bool) -> str:
    return "да" if ok else "нет"


def truthy(s) -> bool:
    return str(s).strip().lower() in ("true", "1", "да")


def sign_of(x: float) -> int:
    return (x > 0) - (x < 0)


def reach_both(by_tickers: float, by_years: float, goal: float) -> str:
    """Цель по двум усреднениям: по бумагам — М17, по годам — D1 (слова владельца X-001)."""
    return f"цель по бумагам (М17) {reach(by_tickers, goal)}, по годам (D1) {reach(by_years, goal)}"


def diff_word(p: float) -> str:
    """Различие подтверждено только при p < ALPHA (граница включена в «не подтверждено»)."""
    return "подтверждено" if p < ALPHA else "не подтверждено"


def p_mark(p: float) -> str:
    return ("< " if p < ALPHA else "≥ ") + dec(ALPHA, 2)


def remain_phrase(rel: float, raw: float) -> str:
    """Что остаётся от разницы без калибровки: доля = rel / raw при одном знаке; знак разный — доля не определена."""
    if sign_of(rel) != sign_of(raw) or raw == 0:
        return "знак разницы меняется"
    return f"остаётся {pct(100.0 * rel / raw, 1)} разницы без калибровки"


def sign_keep(a: float, b: float) -> str:
    return "знак сохраняется" if sign_of(a) == sign_of(b) else "знак меняется"


def goal_rel(x: float) -> str:
    """Положение относительно цели: x — процент (отрицательный — ниже цели)."""
    return f"{'ниже' if x < 0 else 'выше'} цели на {pct(abs(x), 2)}"


def count_phrase(k: int, n: int, what: str) -> str:
    return f"{what}: во всех {n}" if k == n else f"{what}: в {k} из {n}"


def sign_dependence(items: list[tuple[str, float]]) -> str:
    """Нейтральная строка: зависит ли знак разницы от выбора HAR-J. items — (подпись базы, разница, %)."""
    pos = [n for n, v in items if sign_of(v) > 0]
    neg = [n for n, v in items if sign_of(v) < 0]
    if pos and neg:
        return "знак зависит от базы: положительная против " + ", ".join(pos) + "; отрицательная против " + ", ".join(neg)
    return "знак один при всех базах: " + ("положительная" if pos else "отрицательная")
