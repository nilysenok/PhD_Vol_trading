# S-T-FIX, тесты до правки — kodir в роли тестировщика (не автор), 12.11.2026 22:37 по date

Блок владельца: Ж-262, Ж-263 (квитанции выданы: да, 21:29, 21:36)

## Цель
Тесты, которые **падают на текущем коде** (пометить `@pytest.mark.xfail(strict=True, reason=...)`) по находкам независимой проверки (вердикт «годен с оговорками»):
1. `tests/test_s18_t_walk_cli.py`: CLI-проверка `python3 -W ignore -m models_v2.s18.t_walk --check-pit` (функция `t_walk_chk.check_pit` или как она называется) должна ловить мутацию «закрыто + 1» **внутри `t_walk.walk_variant`** (пара с t⁺ = D + 1 в пуле/блоках, класс № 164, T-M5) и мутацию «T_b включает V_b» (T-M15) — сейчас проверка вызывает `fit_month` напрямую, минуя `walk_variant` (`t_walk_chk.py:~150`), и эти мутации не видит. Мутации — через `monkeypatch` подмены в копии функции `walk_variant`/`blocks`, без записи в `data/`. Тест должен вызывать проверку так же, как CLI (через ту же функцию), и ожидать её отказ на мутанте; на честном коде — проход.
2. `tests/test_s18_t_eval_name.py`: в `models_v2/s18/t_eval.py` константа `REPORT` (и docstring) указывает на `S_T_REPORT.md` — файл этапа Ж-256; тест требует, чтобы ни один модуль `models_v2/s18/t_eval*.py`, `t_doc*.py`, `t_walk*.py`, `t_reg.py`, `t_run.py`, `t_data*.py`, `t_model.py` не ссылался на имена `S_T_TABLE.csv`, `S_T_YEARS.csv`, `S_T_SLICES.csv`, `S_T_TRIMSETS.csv`, `S_T_REPORT.md` (поиск по тексту исходников; файлы `t_table.py`, `t_slices.py`, `t_report.py`, `t_chk.py`, `t_spec_chk.py` исключить — это прежний этап и спецификация).
3. `tests/test_s18_t_doc_fix.py`: отчёт `S_TL_REPORT.md` (через генератор, на копии) в разд. 0 называет обе причины W.G6 (б) — калибровку m **и** сжатие сеткой λ (λ ≥ 10⁻³) — и в выводе содержит формулировку «компонент практически не сдвигает прогноз» с числом max |ln(C_T/C_R)| из таблицы PARAMS/DEC (или где оно есть); знак Δ не подаётся как содержательное улучшение.
Все три — xfail strict на текущем коде; прогон показывает 3+ xfailed.

## Владение
- `tests/test_s18_t_walk_cli.py`, `tests/test_s18_t_eval_name.py`, `tests/test_s18_t_doc_fix.py`, `docs/otchety/harj_struct/GATES_T_FIX_T.md`

## Правила
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `testy.md`, `mutations.md`. Код в `models_v2/` не правишь. Тест не пишет в `data/`, `docs/` (№ 145). Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл; файлы — только Write/Edit. Блоки владельца — только в main (Ж-115).

## Отчёт
≤ 300 слов, «закрыто N из M», команды.
