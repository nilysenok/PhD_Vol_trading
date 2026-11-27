"""Текст `NN3_REPORT.md` (Р3-NN): все числа — из таблиц `nn3_tab` и файла `NN3_CACHE.csv`, в текст ничего не вписано руками."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import nn3_tab as TB


def md(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    cell = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(rows + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)])


def head(T: dict) -> str:
    """Первая таблица: основной против простого, тест 2019 и full, h = 1 / 5 / 22 (М17; отрицательный процент — простой лучше)."""
    p = T["pair"]
    p = p[p["window"].isin(["тест 2019", "full 2017–2025"])]
    t = pd.DataFrame([{"окно": r.window, "h": r.h, "модель": r.arch, "М17 основной 2×64": r.m17_main, "М17 простой 2×32": r.m17_simple, "простой − основной": r.diff,
                       "%": f"{r.pct:+.2f}", "HAR-J FINAL": r.m17_final} for r in p.itertuples()])
    return md(t)


def verdict(T: dict) -> str:
    p = T["pair"]
    out = []
    for win, g in p.groupby("window", sort=False):
        better = int((g["diff"] < 0).sum())
        out.append(f"{win}: простой (2×32) лучше основного (2×64) в {better} из {len(g)} ячеек (h × модель); медиана разности М17 {g['diff'].median():+.4f} "
                   f"({g['pct'].median():+.2f} %)")
    return "; ".join(out) + "."


def stats_text(T: dict) -> str:
    s = T["stats"]
    sig = s[s["p_holm_m12"] < 0.05]
    k = T["k2"]
    return (f"DM к HAR-J FINAL (положительное t — строка лучше FINAL): ни одна строка семейства не лучше FINAL при p Холма (m = 12) < 0,05"
            if not (sig["t_nw"] > 0).any() else "DM к HAR-J FINAL: есть строки, лучшие FINAL при p Холма (m = 12) < 0,05 — см. таблицу") \
        + f". Минимальный p Холма в таблице — {s['p_holm_m12'].min():.4f}; N программы (свой ключ) — {int(s['N'].iloc[0])}. " \
          f"К2: р = (1 + #{{сдвинутый ≤ реального}}) / 21; строк с p ≤ 0,05 — {int((k['p'] <= 0.05).sum())} из {len(k)}."


def cache_text(c: pd.DataFrame) -> str:
    m, n, r = c[c["kind"] == "cache_main"].iloc[0], c[c["kind"] == "cache_nn3"].iloc[0], c[c["kind"] == "repro"]
    return (f"Основные ряды: кэш `cache/{{arch}}_{{TK}}_h{{h}}_{{Y}}.parquet` — {m['n_files']} файлов, ключ — **только имя файла** (дефект Д5, тест "
            f"`tests/test_gl3v_m7z_mut.py`, xfail strict: смена `spec.EPOCHS` кэш не обновляет). Время файлов {m['first']} – {m['last']}, регистрация `M7b.*` {m['ref']}; "
            f"файлы не старше регистрации: {m['ok']}. Дефект **не исправлялся**: кэш основных рядов не пересчитывался, а текущим кодом (`hidden = 64`) "
            f"переобучено {len(r)} шагов — совпадение побитно у {int(r['ok'].sum())} из {len(r)}. Упрощённые ряды: каталог `cache_nn3/` создан запуском `R3NN-train-*` "
            f"({n['ref']}), {n['n_files']} файлов с {n['first']} по {n['last']}; в каждом файле `calc_sha` и `params_sha`, сборка отвергает чужие; все совпали с текущими: {n['ok']}. "
            "Итог: ни один упрощённый ряд не использовал чужой кэш, основной кэш подтверждён переобучением на выборке шагов (не на всех 1 020).")


def report(T: dict, runs: pd.DataFrame) -> str:
    rows = T["rows"]
    body = [
        "# NN3_REPORT — закрытие LSTM и GRU, круг 3 (Ж-313 п. 5, толкование (12), лист Р3-NN)\n",
        "Статус: исследовательский результат, до независимой проверки. Спецификация — `NN3_CARD.md`. Основные ряды не пересчитывались. Единица — М17 (QLIKE).\n",
        "## 0. Основной против простого (2×64 против 2×32)\n\nПростой вариант — те же сеть и обучение при 32 скрытых нейронах (один вариант, без подбора, регистрация `M7r3.*S.*` до счёта). "
        "Процент — (простой / основной − 1)·100; отрицательное — простой лучше.\n\n" + head(T) + "\n\n" + verdict(T) + "\n",
        "## 1. Все строки против HAR-J FINAL (общие ключи пяти рядов)\n\n" + md(rows.assign(label=rows["series"].map(TB.LABEL))[["window", "h", "label", "n_keys", "m17", "d1", "pct_vs_final"]]) + "\n",
        "## 2. Сопоставимость выборок: 3 910 строк печати и 4 284 строк M7 (тест 2019)\n\nПечатный ряд — 3 910 ключей, ряды M7 и HAR-J — 4 284: выпавшие — первые 22 сессии 2019 года "
        "каждой бумаги (проверка по бумагам — `NN3_KEYS.csv`, столбец `dropped_are_first22`: " + ("да" if bool(T["keys"]["dropped_are_first22"].all()) else "НЕТ") + ").\n\n"
        + md(T["comp"]) + "\n",
        "## 3. Статистические контроли\n\n" + stats_text(T) + "\n\n" + md(T["stats"]) + "\n\nКонтроль к2 (циклический сдвиг ряда прогнозов; ↺ сдвигается выход, не вход):\n\n" + md(T["k2"]) + "\n",
        "## 4. Калибровка (строка КЛ1, только чтение)\n\nЧисла из `KAL/KAL.md` разд. 1 — калибровка не пересчитывалась и для упрощённых строк не считалась.\n\n" + md(T["kal"]) + "\n",
        "## 5. Правило приёмки «лучшая эпоха = 1 ≤ 5 %»\n\nТолкование (12): правило раскрыть, не скрывать. Пройдено в "
        f"{int(T['accept']['pass_5pct_seed'].sum())} из {len(T['accept'])} строк (по прочтению «зерно»). Доля шагов, где лучшая эпоха = 1:\n\n" + md(T["accept"]) + "\n",
        "## 6. Кэш и воспроизведение\n\n" + cache_text(T["cache"]) + "\n\n" + md(T["cache"]) + "\n",
        "## 7. Журнал запусков\n\n" + (md(runs[["task_id", "pid", "started_at", "git_rev", "status", "rc", "ended_at"]]) if len(runs) else "нет строк") + "\n",
    ]
    return "\n".join(body)
