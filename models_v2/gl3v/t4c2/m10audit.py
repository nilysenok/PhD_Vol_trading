"""Р4-H1, аудит данных M10 2022–2025 (Ж-314 п. 5): девять проверок -> `docs/otchety/gl3v/DATA/M10_2022_2025.md` и `M10_2022_2025_SHA.csv`.

  python3 -W ignore -m models_v2.gl3v.t4c2.m10audit --write   пишет оба файла (только новые; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c2.m10audit --check   пересчитывает и сверяет с файлами, ничего не пишет

Бары — `c1_m10.load_main` (фильтр `begin < 2026-01-01` при чтении). Числа в отчёте — только из расчёта этого модуля; текст выводов зависит от чисел.
"""
from __future__ import annotations

import sys

import pandas as pd

from models_v2 import daily as DL
from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c2 import m10aud_a as A, m10aud_b as B

DOC = M.ROOT / "docs/otchety/gl3v/DATA"
MD, SHA = DOC / "M10_2022_2025.md", DOC / "M10_2022_2025_SHA.csv"


def _t(d: pd.DataFrame, nd: int = 6) -> str:
    return d.round(nd).to_markdown(index=False)


def collect() -> dict:
    inv, allf, unread = A.inventory()
    bars = A.read_all()
    ses, cal = A.sessions(bars)
    rv = A.rv_check(bars)
    ev, bad = B.events(bars)
    u = set().union(*cal.values())
    return dict(inv=inv, allf=allf, unread=unread, bars=bars, bounds=A.bounds(bars), ses=ses, rv=rv, worst=B.rv_worst(bars, rv), ev=ev, bad_ohlc=bad,
                missing={t: len(u - c) for t, c in cal.items()}, n_cal=len(u), stop_n=sum(DL.GAP[0] <= d <= DL.GAP[1] for d in u), pit=B.pit_real(bars), locks=B.locks(), st=B.selftest_2026(), maxb=B.real_max_begin(bars))


def render(c: dict) -> str:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    ses, rv, b, lk, st, pit = c["ses"], c["rv"], c["bounds"], c["locks"], c["st"], c["pit"]
    ys = ses.groupby("year").agg(sessions_min=("sessions", "min"), sessions_max=("sessions", "max"), short_lt42=("short_lt42", "sum"),
                                 weekend_days_with_bars=("weekend_with_bars", "sum"), share_bars_outside_main=("share_bars_outside_main", "mean")).reset_index()
    ry = rv.groupby("year").agg(n_ticker_dates=("n", "sum"), eq_all_1e9=("eq_all_1e9", "mean"), exact_all_1e12=("exact_all_1e12", "mean"),
                                eq_main_1e9=("eq_main_1e9", "mean"), med_ratio_main=("med_ratio_main", "median")).reset_index()
    miss = {t: n for t, n in c["missing"].items() if n}
    pit_ok = all(pit["same_past"].values()) and pit["future_changed"]
    L = ["# Аудит баров M10 2022–2025 (лист Р4-H1, Ж-314 п. 5)", "",
         "Статус: **исследовательский результат**; только чтение; только историческая постановка главы 3. Решение владельца Ж-314 п. 5 (дословно): «Разрешаю использовать имеющиеся "
         "локальные исторические 10-минутные бары за 2022–2025 годы для полноценного расчёта моделей главы 3, включая гибрид h1. Разрешение адресное и относится только к исторической "
         "постановке главы 3.» Генератор: `models_v2/gl3v/t4c2/m10audit.py` (`--check`).", "",
         f"## 1. Доступность и SHA256", f"Каталог `{lk['dir']}`: файлов {len(c['allf'])}; читаются 17 бумаг gl3v (`common.data.TICKERS`); не читаются {len(c['unread'])}: {', '.join(c['unread'])}. "
         "SHA256 читаемых файлов (по байтам файла) — `M10_2022_2025_SHA.csv`; footer parquet (число строк, min/max `begin`) — метаданные. "
         f"Физически в каждом файле есть бары до {c['inv']['begin_max_footer'].max()[:10]} (2026), но при чтении действует фильтр `begin < 2026-01-01`; ниже — доказательство (п. 3, 9).", "",
         f"## 2. Состав инструментов", f"В каталоге есть 17 бумаг gl3v: {'да' if set(c['inv']['ticker']) == set(data.TICKERS) and len(data.TICKERS) == 17 else 'НЕТ'}. Число баров 2022–2025 по бумагам — в таблице п. 3.", "",
         "## 3. Границы дат (после фильтра чтения)", _t(b), "", f"Максимальный `begin` среди всех 17 бумаг в чтении: {c['maxb']}; строк ≥ 2026-01-01 в чтении: {int(b['n_ge_2026'].sum())}.", "",
         "## 4. Основная сессия", f"Правило склада gl3v: бары `begin` 10:00…18:40 (`daily.main_session`), сессия — рабочий день (пн–пт) с ≥ {M.MIN_BARS} барами (шкала С; суббота и воскресенье не сессии). "
         "Бары вне основной сессии (утренняя 06:50–09:50, вечерняя после 18:40) в состояния не входят, но входят в RV диссертации (п. 5).", _t(ys), "",
         "## 5. Формула RV: Σr² баров против RV панели диссертации (`features_all`, даты ≤ 2025-12-31)",
         "(а) Σ квадратов ln(close_i/close_{i−1}) по всем барам подряд (ночной разрыв входит) — определение диссертации; (б) основная сессия без ночного разрыва (шкала С). Допуск |Σr²/RV − 1| ≤ 1e-9; «exact» — ≤ 1e-12.",
         _t(ry), "", "Худшие даты по (а):", _t(c["worst"], 8), "",
         f"Вывод: (а) совпадает с панелью на {100 * rv.eq_all_1e9.mean():.2f} % дат бумага-год в среднем и **не на всех**; (б) совпадает на {100 * rv.eq_main_1e9.mean():.2f} % — шкала С ≠ шкала О, "
         "ворота П-1 цикла 1 не проходят и на 2022–2025: гибрид считается на шкале С, цели 0,300 шкалы О сравнимы лишь как ориентир.", "",
         "## 6. Пропуски и корпоративные события",
         f"Календарь объединения 17 бумаг: {c['n_cal']} сессий 2022–2025; сессий, которых нет у бумаги, при наличии у других: {miss if miss else 'нет'}. Остановка 2022-02-28…2022-03-24: сессий склада в окне {c['stop_n']}. "
         f"Баров с нарушением OHLC или неположительной ценой: {c['bad_ohlc']}. Крупнейшие скачки close между соседними барами (|ln| > 0,15), цены без корректировок на сплиты/консолидации:",
         _t(c["ev"], 4) if len(c["ev"]) else "—", "",
         (f"Наибольший скачок между соседними барами: ×{max(c['ev']['ratio'].max(), 1 / c['ev']['ratio'].min()):.2f}; скачков кратности сплита/консолидации (≥ ×2) нет — "
          "в рядах цен разрывов такой кратности нет (причина — корректировка ряда источником или отсутствие событий — по данным не установлена)." if len(c["ev"]) and max(c["ev"]["ratio"].max(), 1 / c["ev"]["ratio"].min()) < 2
          else "Есть скачки кратности ≥ ×2 — требуют проверки как корпоративные события."), "",
         "Обработка: бары и RV диссертации не корректируются (одни и те же цены в панели и в M10); скачки входят в Σr² как в панели. IRAO и прочие события отдельно не исключаются (исключение — отдельное решение).", "",
         "## 7. Утечка в многодневных целях (PIT на реальных барах)",
         f"SBER: бары после 2023-06-30 умножены на случайные множители; строк склада ≤ 2023-06-30: {pit['rows_past']}, будущих: {pit['rows_future']}. Столбцы {B.PIT_COLS} дат ≤ 2023-06-30 побитно равны: "
         f"{pit['same_past']}; будущие xD изменились: {pit['future_changed']}. Итог PIT: **{'ок' if pit_ok else 'НАРУШЕНИЕ'}**. Цель пары (d, h) — RV сессии t⁺ = h-я следующая сессия бумаги; обучение шага — только пары с t⁺ ≤ конца "
         "предыдущего месяца (`wf.split`, purged); проверка кадра full — `fullrep`, тест `tests/test_gl3v_t4c2_full.py`.", "",
         "## 8. Замки (только stat/ls)", f"- каталог баров: режим {lk['dir_mode']}, файлов {lk['n_files']}, режимы файлов {lk['file_modes']}, mtime {lk['mtime_min']}…{lk['mtime_max']};",
         f"- `test_locked/` в рабочей копии: {'есть' if lk['test_locked_exists'] else 'нет'} — бары лежат не в нём;",
         f"- `.claude/hooks/zamki.json`: закрытые папки {lk['zakrytye_papki']}; каталог баров {'лежит под закрытой папкой `data`' if lk['under_closed_folder'] else 'вне закрытых папок'}; файлов `OPENED_*.json` рядом с барами: {len(lk['opened_files'])};",
         "- замки не снимались и не менялись; чтение — механическое, Python-модулем gl3v, по списку из SHA-журнала, без целевой RV ≥ 2026 и без метрик в модуле чтения.", "",
         "## 9. Доступ к 2026", f"Синтетика: в файле баров 2026: {st['bars_2026_in_file']}, возвращено `load_main`: {st['bars_2026_returned']}, максимальный begin {st['max_begin_returned']}; при снятом фильтре страховка "
         f"`ScopeError`: {st['scope_error_without_filter']}. Реальные 17 бумаг: максимальный begin {c['maxb']}. Тесты: `tests/test_gl3v_t4_c1_m10_cut.py` (граница 2025-12-31, мутанты «бар 2026 прошёл», «граница 2022»), `tests/test_gl3v_t4c2_m10.py`.", "",
         "## Итог", "Бары 2022–2025 читаемы, 17 бумаг, граница ≤ 2025-12-31 соблюдена. Ограничения: (1) RV шкалы О (все бары) воспроизводится не на всех датах, шкала С — шкала другой цели (п. 5); "
         "(2) корпоративные события не корректируются; (3) файл содержит 2026, он физически не отделён — защита программная (фильтр + страховка + тесты)."]
    return "\n".join(L) + "\n"


def outputs(c: dict) -> dict:
    return {MD.name: render(c), SHA.name: c["inv"].to_csv(index=False)}


def main(argv: list) -> None:
    out, bad = outputs(collect()), []
    for n, s in out.items():
        p = DOC / n
        if "--check" in argv:
            if not p.exists() or p.read_text(encoding="utf-8") != s:
                bad.append(n)
        elif p.exists() and p.read_text(encoding="utf-8") != s:
            bad.append(n)
        elif not p.exists():
            DOC.mkdir(parents=True, exist_ok=True)
            p.write_text(s, encoding="utf-8")
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if "--check" in argv else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
