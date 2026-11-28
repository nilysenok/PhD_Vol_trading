"""Статус GJR-GARCH, LSTM, GRU по толкованию (69): «завершена без циклов, заморожена» — только если выполнены семь пунктов закрытия Ж-313 п. 5 и исправлено «совпало».

Пункты 1–5 и 7 — по таблице `M7/ZAKRYTIE.md` (ячейка «нет» — не выполнен; «да» и «с оговоркой» — выполнен, оговорка идёт в основание).
Пункт 6 (согласование кода с манифестом заморозки) — по живой проверке: манифест с коммитом и `m7z.<gjr|nn>_close --check` rc 0 (как в SVOD, `svod/m7t.py`);
таблица ZAKRYTIE снята до перезаморозки и по пункту 6 устарела. «Совпало» у LSTM и GRU — исправлено, если `M7/NN_CLOSE.md` называет число строк (3 910 против 4 284), SVOD пишет «не воспроизведено».
Независимая проверка (пункт 5) дополнительно требует «воспроизведено» в `SVOD/STATUSY.csv`. Нет файла или таблицы — отказ.
"""

from __future__ import annotations

import re

from . import src

ZAK = f"{src.OT}/M7/ZAKRYTIE.md"
NN_CLOSE = f"{src.OT}/M7/NN_CLOSE.md"
FREEZE = {"GJR-GARCH": f"{src.OT}/M7/GJR_FREEZE_R3.json", "LSTM": f"{src.OT}/M7/NN_FREEZE_R3.json", "GRU": f"{src.OT}/M7/NN_FREEZE_R3.json"}
POINTS = ("прогнозы на h = 1, 5, 22", "сопоставимость выборок", "проверка упрощения", "статистические контроли", "независимая проверка",
          "согласование кода с манифестами заморозки", "таблицы и графики")
COL = {"GJR-GARCH": 2, "LSTM": 3, "GRU": 4}
DONE = "завершена без циклов, заморожена"
ROW = re.compile(r"^\|\s*([1-7])\s*\|")
_CACHE: dict = {}


def table(root) -> dict:
    """Пункт 1–7 → (текст ячейки GJR, LSTM, GRU) из ZAKRYTIE.md; не семь строк по шесть ячеек — отказ."""
    out = {}
    head = src.text(root, ZAK).split("\n## 2.")[0]  # дальше — другие нумерованные таблицы (калибровка, одиннадцать условий)
    for ln in head.splitlines():
        m = ROW.match(ln)
        if m:
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if len(c) != 6:
                raise SystemExit(f"ОТКАЗ: {ZAK}: строка пункта {m.group(1)} — {len(c)} ячеек, нужно 6")
            out[int(m.group(1))] = c
    if sorted(out) != list(range(1, 8)):
        raise SystemExit(f"ОТКАЗ: {ZAK}: нужна таблица из семи пунктов, найдено {sorted(out)}")
    return out


def live(root, check=None) -> dict:
    """(манифест → зелёный ли `--check` и коммит) — те же условия, что у «зафиксирован» в SVOD."""
    from ..svod import m7t
    key = str(root)
    if check is None and key in _CACHE:  # `--check` обоих `*_close` — 22 с; за один запуск достаточно одного раза
        return _CACHE[key]
    s, _ = m7t.read(root) if check is None else m7t.read(root, check)
    out = {"ok": s["ok"], "commit": s["freeze"]}
    if check is None:
        _CACHE[key] = out
    return out


def state(model: str, tab: dict, lv: dict, indep: str, nn_ok: bool) -> tuple:
    """(статус, основание) модели; `tab` — table(), `lv` — live(), `indep` — статус проверки SVOD, `nn_ok` — число строк NN_CLOSE названо."""
    name = FREEZE[model].rsplit("/", 1)[-1][:-5]
    undone = []
    for n in range(1, 8):
        cell = tab[n][COL[model]]
        ok = not cell.startswith("нет")
        if n == 6:
            ok = bool(lv["commit"].get(name)) and lv["ok"].get(name, False)
        if n == 5 and ("воспроизведено" not in indep or "не воспроизведено" in indep):
            ok = False
        if not ok:
            undone.append(n)
    if model != "GJR-GARCH" and not nn_ok:
        undone.append(0)
    if undone:
        what = [("«совпало» не исправлено (нет числа строк в NN_CLOSE.md)" if n == 0 else f"пункт {n} ({POINTS[n - 1]})") for n in undone]
        return "проводится проверка", "проводится проверка: " + "; ".join(what)
    res = [f"{n} ({POINTS[n - 1]})" for n in range(1, 8) if tab[n][COL[model]].startswith("с оговоркой") and n != 6]
    fix = f"заморозка {name}, коммит {lv['commit'][name][:8]}, `--check` зелёный (пункт 6)"
    sov = "; «совпало» у LSTM и GRU заменено на «не воспроизведено: исходный запуск не найден» (NN_CLOSE.md)" if model != "GJR-GARCH" else ""
    return DONE, f"семь пунктов Ж-313 п. 5 выполнены ({ZAK.split('/')[-1]}); оговорки по пунктам: {', '.join(res) or 'нет'}; {fix}{sov}; независимая проверка: {indep[:70]}"


def nn_rows_named(root) -> bool:
    """`M7/NN_CLOSE.md` называет для LSTM и GRU число строк эталонного окна и ряда сетей (3 910 против 4 284) — основание исправленного «совпало»."""
    from ..svod import povtor
    nn, probs, _ = povtor.read_nn(root)
    return not probs and all(m in nn for m in ("LSTM", "GRU"))
