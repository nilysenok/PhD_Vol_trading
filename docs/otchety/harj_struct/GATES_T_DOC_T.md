# GATES — S-T-DOC, тесты (тестировщик), 12.11.2026

Основа: `docs/zadaniya/2026-11-12_t_doc_testy.md`, `S_T_SPEC.md` разд. 9.4–9.6, 11.5. Тесты: `tests/test_s18_t_doc.py` (прямые мутации отчёта и таблиц), `tests/test_s18_t_doc_mut.py` (самосогласованные мутации генератора: отчёт пересобран мутантом, sha таблиц в tmp-копии ключа обновлён). API генератора как у `b10_doc`: `check(rep, ckpt) -> list`, `current`, `REPORT`, `SELF`, `sources_clean`. Мутанты — в памяти/tmp (monkeypatch, runpy), код автора не правится. Файлы прежнего этапа (`S_T_TABLE.csv` и др.) не читаются.

## T1 — тесты проходят на коде автора
CHECK: python3 -m pytest tests/test_s18_t_doc*.py -q
EXPECT: passed, 0 failed (xfail strict — только перечисленные в T4)
EVIDENCE: «27 passed, 3 xfailed» (код 0); `python3 -W ignore -m models_v2.s18.t_doc --check` → «S-T doc --check: ok», код 0

## T2 — подменённое число в отчёте / в S_TL_*.csv ловится (№ 125, 138)
CHECK: pytest -k "substituted_number"
EXPECT: passed
EVIDENCE: passed (отчёт: qlike, n, N Холма; csv: qlike, Δ к S-RCK, delta_pct STATS)

## T3 — «лучше/хуже», знак Δ в отчёте (№ 125, 140)
CHECK: pytest -k flipped_better_worse
EXPECT: passed
EVIDENCE: passed. Оговорка: ловит расхождение с пересборкой; мутация verdict в таблице самосогласованно — см. T4

## T4 — «подтверждено» при p Холма ≥ 0,05 (№ 158)
CHECK: pytest -k "confirmed or verdict_inconsistent"
EXPECT: passed
EVIDENCE: ЗАКРЫТ после правки автора: xfail сняты, «30 passed» (код 0), `t_doc --check` → «S-T doc --check: ok», код 0. Ниже — история: прямая подмена отчёта — passed. Найденный дефект (исправлен автором): при самосогласованной мутации таблицы `S_TL_STATS.csv` (verdict «лучше …; подтверждено» при p Холма 1; «лучше» при Δ ≥ 0; sha в ключе обновлён) `t_doc.check` возвращает [] — формулировка не сверяется с Δ и p независимо от sha. Тест `test_mut_verdict_inconsistent_with_p_holm_or_delta_sign_caught` — был xfail(strict) ×3, метки сняты

## T5 — число вписано в текст генератора (№ 138)
CHECK: pytest -k "hand_typed or typed_into"
EXPECT: passed
EVIDENCE: passed (сканер исходников `sources_clean` ловит дробную константу и число в строке; настоящие t_doc*.py чисты)

## T6 — раскрытие W.G6 и отрицание (№ 180, Ж-261)
CHECK: pytest -k "wg6 or claims or claim"
EXPECT: passed
EVIDENCE: passed (раскрытие раньше таблиц и выводов; снято/перенесено — ловится; «восстановлен / надёжно / идентифицирован» без отрицания — ловится check; мутант-генератор без раскрытия и с утверждением — ловится)

## T7 — первая строка разд. 9.6
CHECK: pytest -k "first_line"
EXPECT: passed
EVIDENCE: passed (удалена; изменена в отчёте; изменена в генераторе)

## T8 — `--check` только читает (№ 123)
CHECK: pytest -k "read_only or writes_report or missing_report"
EXPECT: passed на коде автора; мутант (check пишет отчёт, runpy `__main__` на копии) → код 1, «изменил отчёт»
EVIDENCE: passed; sha256 S_TL_*.csv, отчёта, CHECKPOINT, S_T_C0 до и после настоящего `--check` равны

## Отступление
`tests/test_s18_t_doc.py` — 225 строк (> 200): не разрезан; разрезать при правке автором дефекта T4.
