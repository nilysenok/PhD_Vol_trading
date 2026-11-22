# RG — гейты листа T3 (тесты оценки: `drg_eval_t.py`, `drg_eval.py`, `drg_doc.py`) — 22.11.2026

Тестировщик T3 (не автор). Код автора не правился. Реальных рядов RG нет: известные ответы — синтетика (`tests/s18_drg_eval_helpers.py`: мир `tw()` с точными Q у W9/K2/K3, малый согласованный мир, руками посчитанный мир 0,9/0,8/0,95/1,5/1,2/1,1·b) и временный корень с подставными рядами RG (своя реализация метки). Мутанты — копии исходников в `scratchpad/rgt3/`. Боевые CHECKPOINT / ALL_TRIALS / выходы RG не создавались (сторож-сверка со снимком, № 204 г).
Общий прогон: `python3 -W ignore -m pytest tests/test_s18_drg_eval_t.py tests/test_s18_drg_eval_io.py tests/test_s18_drg_eval_real.py tests/test_s18_drg_doc.py -q` → 108 passed, 1 xfailed (22.11).

| № | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | известный ответ Δ % и знака 8 строк (рукой), база процента — Q_b, интервалы = независимый бутстрап | `pytest tests/test_s18_drg_eval_t.py -k "delta or interval or eight"` | passed | закрыт (проход 108 passed) |
| G2 | Холм внутри 8 строк (ручной вектор, независимая реализация) и p_N = min(1, 1098·p); мутанты: Холм по N / 7 / 1, N = числу строк | `pytest tests/test_s18_drg_eval_t.py -k "holm or pN"` | passed | закрыт |
| G3 | N только из `S.RG.registered`; мутанты: N = строки, максимум по ключам (7000), N ключа DR (1091); отказы регистрации (7 вариантов) и мутанты `registered` | `pytest tests/test_s18_drg_eval_io.py -k "N_ or registered"` | passed | закрыт |
| G4 | вердикт R1: 9 исходов, 3 уровня α, фраза о просмотре всегда, «подтвержд» вне фразы нет; 6 мутантов; обратная строка (знак Δ) | `pytest tests/test_s18_drg_eval_t.py -k "verdict or reversed"` | passed | закрыт |
| G5 | A_b (знаменатель Q_b), A^sw прямо из потерь (не разность округлённых), 2197, c_N с N = 1098; мутанты: знаменатель Q_W9, округлённая разность, знак, N = строки | `pytest tests/test_s18_drg_eval_t.py -k bound` | passed | закрыт |
| G6 | таблица «режим × знак»: 25 клеток против независимой разметки, Σ клеток = Δ % (RG-e, DRe, RG-e к DRe) и Q, вне «верх» c_RGe = 0; мутанты: знак по RG-e, квинтиль по повышениям, выброшенный класс (даты), снятое тождество; отказы | `pytest tests/test_s18_drg_eval_t.py -k regime` | passed | закрыт |
| G7 | годы: Σ c_p = Δ по всем базам; вклад 24.02.2022 (value, c_pp, без дня 2197); без 22 лучших для RG-e (мир с плантованными лучшими и худшими); мутанты: худшие, по \|g\|, день не выброшен | `pytest tests/test_s18_drg_eval_t.py -k years` | passed | закрыт |
| G8 | ключ `S.RG.eval` раньше любой таблицы с p, остальные ключи побитно, sha выходов/кода/рядов, повторная запись без изменений; мутант: ключ после таблиц | `pytest tests/test_s18_drg_eval_io.py -k "write or key"` | passed | закрыт |
| G9 | `--check` ничего не пишет (снимок корня), подмена числа в CSV / отчёте / YEARS и подгонка sha ключа (согласованная подмена) ловятся; мутанты: check пишет, check без сравнения | `pytest tests/test_s18_drg_eval_io.py -k check` | passed | закрыт |
| G10 | отказ до записи (иной файл, не канонический CHECKPOINT); сверки DX_T4 / ADMIT / ряд ≠ источнику; мутант: нет отказа | `pytest tests/test_s18_drg_eval_io.py -k "refuses or compute_refusals"` | passed | закрыт |
| G11 | сверки с опубликованным: вклады групп = `DX_T4.csv` (12 знач. цифр), 528 / 384 / 60 / 2, Δ % R2 = −1,257090, R1 = −0,375723, A_K2/K3 = 1,2145 / 1,2106 (RG-e), 0,8547 / 0,8520 (DRe) | `pytest tests/test_s18_drg_eval_real.py` | passed | закрыт |
| G12 | слово «подтверждено» и прочие запреты (13 текстов, без учёта регистра); мутанты сканера | `pytest tests/test_s18_drg_doc.py -k "scan or banned"` | passed | закрыт |
| G13 | раскрытие просмотра (Ж-304, восемь признаков, 2022–2026, N 1098) есть; мутанты: раздел / предложения убраны | `pytest tests/test_s18_drg_doc.py -k disclosure` | passed | закрыт |
| G14 | отчёт — чистая функция таблиц; подмена числа, отсутствие фразы, запрет — ловятся `check`; мутанты `check` (3); числа, вписанные в генератор (`typed_numbers`) | `pytest tests/test_s18_drg_doc.py -k "report or check or typed or selfcheck"` | passed | закрыт |
| G15 | охранная проверка «численно лучше W9-U1n» работает в обе стороны | `pytest tests/test_s18_drg_doc.py -k numerically_better` | xfail strict (дефект) | **ДЕФЕКТ D1**, см. ниже; не закрыт |
| G16 | боевые артефакты не тронуты | автоиспользуемая сторож-фикстура `guard_real_artifacts` (снимок до/после) | passed | закрыт |

## Дефект D1 (автору, не исправлялся)
`drg_doc.check`: `q = res["ties"].set_index("series")["value"]`; у RG-e в `ties` две строки (item qlike и n_differ), поэтому `q[T.RGE]` — Series, и `not q[T.RGE] < q[T.W9]` даёт `ValueError` при любом тексте с «численно лучше W9-U1n». Охранная проверка (STAT_PLAN разд. 5: фраза только при Q < 0,211397999293) не работает; генератор сегодня этой фразы не пишет, поэтому отчёт не ломается. Тест — xfail strict `test_check_numerically_better_than_w9_guard_works_both_ways`. Исправление: фильтр `item == "qlike"` до `set_index`.

## EVIDENCE после исправления D1 (22.11)
G15 закрыт: xfail снят; `test_check_numerically_better_than_w9_guard_works_both_ways` проходит на исправленном коде; добавлен `test_check_guard_mutant_disabled_is_caught` (мутант `and not q[T.RGE] < q[T.W9]:` -> `and False:` ловится).
`python3 -m pytest -q -p no:cacheprovider tests/test_s18_drg_doc.py tests/test_s18_drg_eval_*.py` -> 110 passed, 0 failed, 0 xfailed.

## Не покрыто / оговорки
- «p как 1 − p обратной строки» (№ 193) не различим на DM Ньюи–Уэста: p_одн(h,b) + p_одн(b,h) = 1 тождественно; тест фиксирует направление «h лучше b» (R7: RG-e хуже RG-r → p DM > 0,5), мутант-замена не строился.
- Сверки с реальными рядами RG не было (их нет); подставные ряды совпали с `DX_T4.csv` по счётам и вкладам (G11) — независимо от кода автора.
- Файлы тестов длиннее 200 строк (`test_s18_drg_eval_t.py` 436, `…_io.py` 258) — не резались.
