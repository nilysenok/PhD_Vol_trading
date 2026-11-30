"""FINAL.md — итоговый документ статистики главы 3 (Р4-DMF): таблицы Ж1–Ж6 из тех же строк, что CSV; чисел вписанных в текст нет, всё берётся из строк и снимка входов."""
from __future__ import annotations

from . import final_hyp as FH
from . import final_stat as FS


def md_table(rows: list, cols: list, heads: list | None = None) -> str:
    def c(x):
        return "—" if x is None or x == "" or (isinstance(x, float) and x != x) else (f"{x:.4g}" if isinstance(x, float) else str(x))
    out = ["| " + " | ".join(heads or cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(c(r.get(k)) for k in cols) + " |" for r in rows]
    return "\n".join(out)


def matrix(rows: list, window: str) -> str:
    """Матрица 6 моделей × 3 горизонта: «Δ % / p Холма» (Δ > 0 — гибрид лучше)."""
    cell = {(r["model"], r["h"]): r for r in rows if r["window"] == window and r["family"] in ("main", "extended")}
    lab = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "gjr": "GJR-GARCH", "lstm": "LSTM", "gru": "GRU"}
    body = []
    for k, name in lab.items():
        cs = []
        for h in (1, 5, 22):
            r = cell.get((k, h))
            cs.append("нет ряда" if not r or r["data"] != "да" else f"{r['delta_pct']:.2f} % / p Холма {FH.pfmt(r['p_holm'])}")
        body.append(f"| {name} | " + " | ".join(cs) + " |")
    return "| Модель | h1 | h5 | h22 |\n|---|---|---|---|\n" + "\n".join(body)


def pairs(rows: list, window: str = "full") -> str:
    """(98): гибрид против точной и против рекомендованной версии рядом — по модели и горизонту; Δ > 0 — гибрид лучше."""
    pick = lambda fam: {(r["model"], r["h"]): r for r in rows if r["family"] == fam and r["window"] == window}  # noqa: E731
    a, b = pick("main"), pick("recommended")
    cell = lambda r: ("—", "—", "—") if r is None or r["data"] != "да" else (f"{r['base_id']} ({r['base_kl']})", f"{r['delta_pct']:.2f}", FH.pfmt(r["p_holm"]))  # noqa: E731
    body = []
    for (m, h), r in sorted(a.items(), key=lambda kv: (BASE_ORDER.index(kv[0][0]), kv[0][1])):
        e, c = cell(r), cell(b.get((m, h)))
        body.append(f"| {m} | {h} | {e[0]} | {e[1]} | {e[2]} | {c[0]} | {c[1]} | {c[2]} | {'та же версия' if e[0] == c[0] else 'разные версии'} |")
    head = "| Модель | h | Точная (59), (92) | Δ, % | p Холма | Рекомендованная | Δ, % | p Холма | Версии |\n|---|---|---|---|---|---|---|---|---|"
    return head + "\n" + "\n".join(body)


BASE_ORDER = ["HAR-J", "XGBoost", "LightGBM"]


def hyb_line(meta: dict) -> str:
    """Каналы гибрида по h: id, ступень, файл, sha (из блока `hybrid` манифеста через снимок)."""
    return "; ".join(f"h{h}: {b['id']} ({b['stage']}, `{b['file'].rsplit('/', 1)[-1]}`, sha {b['sha']})" for h, b in sorted(meta["hybrid"].items(), key=lambda kv: int(kv[0])))  # порядок по h: снимок JSON сортирует ключи как строки ("1", "22", "5")


def render(rows: list, zh5: list, h18rows: list, hist: list, meta: dict) -> str:
    main = [r for r in rows if r["family"] == "main" and r["window"] == "full"]
    cols1 = ["h", "hyp", "base", "T", "m17_new", "m17_base", "delta_pct", "dm_hln", "p1", "p_holm", "p_boot", "p_boot_holm", "status"]
    heads1 = ["h", "Гипотеза", "Эталон (59)", "T", "QLIKE гибрида", "QLIKE эталона", "Δ, %", "DM (HLN)", "p", "p Холма", "p бутстрапа", "p бутстр. Холма", "Статус"]
    sc = max(abs(r["sum_check"]) for r in rows if r.get("data") == "да")
    parts = [
        "# FINAL — итоговая статистика главы 3 (лист Р4-DMF, Ж-314, 28.11.2026)",
        f"Статус: **итоговая сводка по сохранённым рядам, окно full 2017–2025 (основное)**; карточка критериев — `DMF_CARD.md` (объявлена до счёта). Генератор `models_v2/gl3v/stat/final.py` (`--write` / `--check`). "
        f"Входы: манифесты FIX (коммит заморозки {meta['commit']}), ряды гибрида (блок `hybrid` манифеста): {hyb_line(meta)}; N испытаний реестра {meta['n_registry']} (справочно, в p не входит). "
        "Достижение числовой цели статусов не определяет; техническая проверка реализации не считается независимым статистическим подтверждением.",
        "Гибрид на всех трёх горизонтах — ступень цикла 8, **принята на dev** (114): пул без параметров ½ ln a + ½ ln b; h1 и h22 — «исследовательская, после просмотра» (точки известны до счёта); число full показывается как есть, "
        "выбор по full не делался (Ж-315 п. 17). База B0 гибрида: h1 — D1 над L (цикл 4), h5 — C7 ANC (цикл 7), h22 — резерв LightGBM `T3c3.F3`. На h5 рядом справочная строка против резерва HAR-C (Ж7, «не достижение гибрида» (47)).",
        "## Сверка\n" + f"Σ D_t − (М17_базы − М17_новой): максимум по {sum(1 for r in rows if r.get('data') == 'да')} парам = {sc:.2e} (допуск 1e-12).",
        "## Ж1. Девять основных DM-сравнений (full; Холм m = 9)\n" + md_table(sorted(main, key=lambda r: (r["hyp"], r["h"])), cols1, heads1),
        "## Ж1р. Гибрид против точных и рекомендованных версий рядом (full; (98); отдельное семейство «recommended», Холм m = 9)\n" + pairs(rows)
        + "\n\nСтроки с рекомендованными версиями — `FINAL_ZH1R.csv` (гипотезы H1.4r–H1.6r); в Ж5 и в расчёт статуса H1 они не входят. Δ > 0 — гибрид лучше.",
        "## Ж2. Расширенная матрица, full: Δ, % / p Холма (основное семейство m = 9 и расширенное m = 9 — отдельные Холмы)\n" + matrix(rows, "full"),
        "## Ж3. Доверительные интервалы\nВ таблице Ж5 (столбец «Доверительный интервал») и в `FINAL_ZH3.csv`: 95 % двусторонний процентильный интервал бутстрапа для Δ, % (B = 9999, seed 2811, блок max(22, 2h) сессий).",
        "## Ж4. Поправки на множественные сравнения\nХолм по семействам и окнам с объявленным m (основное 9, расширенное 9, «новая против первоначальной» 12, с рекомендованными версиями 9): `FINAL_ZH4.csv`.",
        "## Ж5. Проверка всех гипотез\n" + md_table(zh5, FH.COLS5[:10]),
        "## H1.8. Критерии устойчивости (по трём эталонам; основной — HAR-J)\n" + md_table(
            h18rows, ["h", "base", "delta_pct", "years_win", "tickers_win", "delta_high", "delta_low", "u0", "u1", "u2", "u3", "verdict"]),
        "## Ж6. История исследовательского поиска\n" + md_table(hist, ["item", "value", "note"]),
        "## Ж7. Резерв HAR-C рядом с гибридом h = 5 (справочно, (109), (47))\nОдна строка на окно, статуса гипотезы нет, в Холм основного семейства не входит; число full показывается как есть, выбор по full не делался. Δ < 0 — гибрид хуже резерва.\n\n"
        + md_table([r for r in rows if r["family"] == "reserve"], ["window", "h", "base", "T", "m17_new", "m17_base", "delta_pct", "dm_hln", "p1", "p_boot", "status"],
                   ["Окно", "h", "Резерв", "T", "QLIKE гибрида (P5½)", "QLIKE резерва", "Δ, %", "DM (HLN)", "p", "p бутстрапа", "Статус"]),
    ]
    return "\n\n".join(parts) + "\n"
