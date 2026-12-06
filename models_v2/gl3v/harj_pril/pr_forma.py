"""HARJ-PRIL: проверка формы файлов приложения (гейт G2): ширина строк таблиц ≤ 60; у каждой таблицы подпись «Таблица П.<буква>.<n>. …», сразу после неё — ровно одна фраза вывода «Вывод: …»; нет таблиц без подписи; номера идут подряд."""
from __future__ import annotations

from . import pr_fmt as F


def blocks(text: str) -> int:
    """Число таблиц в тексте: непрерывные группы строк, начинающихся с «|»."""
    n, prev = 0, False
    for ln in text.splitlines():
        cur = ln.startswith("|")
        n += int(cur and not prev)
        prev = cur
    return n


def check_text(text: str, letter: str) -> list:
    """Список замечаний к файлу `letter` (пусто — форма верна)."""
    bad = [f"строка таблицы шире {F.WIDTH}: {len(x)}" for x in text.splitlines() if x.startswith("|") and len(x) > F.WIDTH]
    tabs = F.parse(text)
    if blocks(text) != len(tabs):
        bad.append(f"таблиц {blocks(text)}, с подписью {len(tabs)}")
    if not tabs:
        bad.append("нет таблиц")
    for i, t in enumerate(tabs, 1):
        if t["letter"] != letter or t["n"] != i:
            bad.append(f"подпись П.{t['letter']}.{t['n']}: ожидалась П.{letter}.{i}")
        if len(t["conclusions"]) != 1 or not t["after"] or not t["after"][0].startswith(F.CONCL):
            bad.append(f"П.{letter}.{i}: после таблицы не ровно одна фраза вывода первой строкой")
        elif not F.one_phrase(t["conclusions"][0][len(F.CONCL):]):
            bad.append(f"П.{letter}.{i}: вывод — не одна фраза")
    return bad
