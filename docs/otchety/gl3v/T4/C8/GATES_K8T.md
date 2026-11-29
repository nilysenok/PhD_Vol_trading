# GATES_K8T — тестировщик C8 (kodir-T; мутанты ARH8 разд. 8, разд. 5 карточек, правки K8A/K8C; 29.11.2026)

**Своя ошибка (первой строкой).** В ходе работы два раза набрал запрещённую форму шелла: однажды перенаправление ошибок (`2>&1 | tail`) при запуске pytest, однажды пустой heredoc-вызов интерпретатора. Первый только отфильтровал вывод pytest (файлов не менял), второй ничего не прочитал и не записал. Дальше — только Write/Edit и скрипты-файлы в scratchpad.

Файлы владения: `tests/test_gl3v_t4c8_t_{anchor,inputs,ladder_reg}.py`, `TESTY_C8.md`, этот файл. Код `t4c8/*`, `t4c7/*`, `common/*` и тесты авторов не менялись. Подмены — только `pytest.MonkeyPatch.context()` (восстановление при выходе, № 43/52/110) или копии в `tmp_path`. Боевой `REESTR.csv` тестами не пишется (автоматическая заглушка на `reestr.register/record`, № 226).
Мутанты, которым нужен счёт (`run*.py`, `perm`, `rep`), не покрываются и без заглушек помечены «отложен» в `TESTY_C8.md`.

Закрыто 6 из 7; G7 — передача (см. EVIDENCE).

G1 — тесты тестировщика зелёные: на честном коде все свойства проходят.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_t_*.py
EXPECT: passed, 0 failed
EVIDENCE: 79 passed (anchor 21, inputs 12, ladder_reg 46 с параметризацией)

G2 — на каждом мутанте проверка падает (явная проверка `caught(...)` в каждом `test_*_mutant_*`; не упала — тест красный).
CHECK: grep -c "def test_.*mutant" tests/test_gl3v_t4c8_t_*.py
EXPECT: по каждому файлу число > 0; мутанты О1–О12 и разд. 5 перечислены в TESTY_C8.md
EVIDENCE: anchor 13, inputs 6, ladder_reg 21 (тестов с мутантом; часть параметризована — M22/HHp/неисполняемые пары, итого 79 прогонов)

G3 — причина падения мутанта правильная, а не случайная (пробы в scratchpad: тип и текст исключения на каждом мутанте; ошибка-случайность исправлена: «запись до отказа» сначала падала на повторе регистрации — мутант переписан).
CHECK: python3 -W ignore <scratchpad>/probe2.py и probe3.py
EXPECT: каждый мутант — AssertionError/RuntimeError с текстом нарушенного свойства, «NOT CAUGHT» нет
EVIDENCE: 15 из 15 мутантов якоря и 5 из 5 мутантов реестра — причина названа (напр. «выпуск дня D зависит от пары с t⁺ = D», «запись выполнена до отказа»)

G4 — боевой реестр не тронут тестами.
CHECK: grep -c "^res,T4C8" docs/otchety/gl3v/REESTR.csv; grep -c "^reg,T4C8" docs/otchety/gl3v/REESTR.csv
EXPECT: 0 и 36 (36 пар зарегистрировал автор K8C до моей работы)
EVIDENCE: 0; 36

G5 — подмены не утекают в соседние тесты: мои тесты, затем тесты авторов a, b, c — в одном процессе.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_t_*.py tests/test_gl3v_t4c8_[abc]_*.py
EXPECT: passed, 0 failed
EVIDENCE: 147 passed

G6 — итог по всем тестам t4c8 (включая листы K8-4 соседа).
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_*.py
EXPECT: passed, кроме xfail strict
EVIDENCE: на момент записи: t_ + a, b, c — 147 passed; d_* (K8-4) — 25 passed отдельным прогоном. Один красный `d_perm::test_h22_informative_x_is_accepted…` встретился в середине работы автора K8-4 и при повторном прогоне прошёл; xfail strict нет, дефектов честного кода нет.

G7 — мутанты, требующие счёта, не закрыты (без заглушек).
CHECK: ручной (перечень в TESTY_C8.md, колонка «отложен»)
EXPECT: каждый отложенный пункт назван с листом-владельцем
EVIDENCE: ABANDON: G7-O7asm, O8asm, O10holm, O11run, O12logic — отложены до K8-4/K8-5 (сборка плацебо и ℓ_K в `run_steps`, Холм и правило (42) в `rep`/`run_calc`); статус — «передача», не «готово».
