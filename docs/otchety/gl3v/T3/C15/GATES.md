# GATES — Р8-L15, LightGBM h1 и h22, цикл C15: точность (kodir, 01.12.2026)

Правило: `.claude/rules/polnota.md` п. 1, 10. Один гейт — один результат. Карточка — `CARD.md`. Рабочая копия — `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`; команды из её корня, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`.
Отступление: файл гейтов написан после первого прогона генератора разбора (только чтение сохранённых рядов dev, без обучения) — `CARD.md`, разд. 6, п. 1.

## G1 — разбор dev: где LightGBM h1/h22 проигрывает HAR-J / XGBoost / GRU, уровень против формы; генератор, отчёт совпал с пересборкой
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c15.razbor --check`
EXPECT: rc 0, «ОК: отчёт совпал с пересборкой»; в `RAZBOR.md` разделы: М17 и разность, по годам, по бумагам, по терцилям σ, год × терциль, зёрна, общая часть ошибки, цель-путь (h22), уровень против формы, смещение
EVIDENCE: rc 0, «ОК: отчёт совпал с пересборкой». Разделы присутствуют. Закрыт.

## G2 — карточка C15 до счёта: правило регистрации, кандидаты, MDE и ожидание до счёта
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c15.report --check dev`
EXPECT: rc 0; `C15_DEV.md` содержит строку правила, 7 кандидатов (H1-A…C, H22-A…D), наименьший и типичный MDE(0,5) из `T4/MOSHCHNOST.csv` (h1 1,04 / 1,31; h22 4,31 / 10,62), решение по каждому
EVIDENCE: rc 0, «ОК: отчёт совпал с пересборкой»; таблица — 7 строк, 6 «ниже MDE — не регистрируется», 1 «повтор (131)». Закрыт.

## G3 — регистрация новых ступеней в реестре до счёта (2–3 ступени с ожиданием выше MDE)
ABANDON: G3 ни один кандидат не набирает ожидания выше MDE своего горизонта; правило задания — «не регистрировать перебор»
CHECK: `python3 -W ignore -m pytest -q -p no:cacheprovider -o addopts="" tests/test_gl3v_t3c15_report.py -k "own_rows or real_verdict"`
EXPECT: в реестре строк `T3c15.*` нет; вердикт «направление исчерпано»
EVIDENCE: `2 passed`; ABANDON — в отчёт первой строкой. Не закрыт (ABANDON по правилу задания).

## G4 — счёт ступеней: три зерна, правило R2 против точной, КЛ по (24) на своём ряде, мутации обучающего кода (№ 99, 102, 228, 221 а, вспомогательная цель с t⁺)
ABANDON: G4 ступеней нет (следствие G3); обучающего кода нет — мутации для него не пишутся
CHECK: нет (счёта нет)
EXPECT: —
EVIDENCE: не выполнялся. Не закрыт (ABANDON).

## G5 — full принятых и значимость full и 2022–2025 строками
ABANDON: G5 принятых ступеней нет (следствие G3); full не читался
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c15.report --check full`
EXPECT: rc 0; `C15_FULL.md` — «принятых нет»
EVIDENCE: rc 0, «ОК: отчёт совпал с пересборкой»; значимость 2022–2025 в `C15_DEV.md` — строка «не оценивалась — ступеней нет». Отчёт закрыт, значимость — ABANDON.

## G6 — отчёты C15_DEV и C15_FULL генератором, `--check` не пишет, неизвестный флаг — rc 2
CHECK: `python3 -W ignore -m pytest -q -p no:cacheprovider -o addopts="" tests/test_gl3v_t3c15_report.py -k "unknown_flag or committed"`
EXPECT: тесты пройдены (подменённое число ловится, `--check` не меняет mtime)
EVIDENCE: `2 passed`; прямой запуск `--chek dev` → rc 2 («usage»), файлов не записано. Закрыт.

## G7 — тесты (синтетика, известные ответы)
CHECK: `python3 -W ignore -m pytest -q -p no:cacheprovider -o addopts="" tests/test_gl3v_t3c15_razbor.py tests/test_gl3v_t3c15_report.py`
EXPECT: 0 failed, 0 error
EVIDENCE: `21 passed in 5.14s`. Закрыт.

## G8 — мутации диагностического кода ловятся: геом. вместо арифм. множителя уровня; знак в оракуле (a, b); первое зерно вместо геом. среднего трёх (№ 221 а); без строгого dev; общая часть по бумаге; full-путь; порог `>=`; верхняя граница вместо середины; MDE без фильтра семейства / горизонта; «0 строк» вместо реестра; «исчерпано» при кандидате выше MDE
CHECK: `python3 -W ignore -m pytest -q -p no:cacheprovider -o addopts="" tests/test_gl3v_t3c15_razbor.py tests/test_gl3v_t3c15_report.py -k "mutation or caught or flag or known"`
EXPECT: все отобранные пройдены (мутант пойман, честный путь не ловится)
EVIDENCE: `15 passed, 6 deselected in 2.34s`. Закрыт.

## G9 — запреты: full и ≥ 2026-03-02 не читаются разбором, боевые реестр и решения не пишутся
CHECK: `python3 -W ignore -m pytest -q -p no:cacheprovider -o addopts="" tests/test_gl3v_t3c15_razbor.py -k "no_path_reads_full or real_prepare"`
EXPECT: пути разбора без full; окно dev до 2021-12-31, 17 бумаг, 21454 / 21097 строк
EVIDENCE: `2 passed`; `grep -c T3c15 docs/otchety/gl3v/REESTR.csv` → 0. Оговорка: XGBoost h1 КЛ1 берёт t⁺ из панели full (≤ 2026-02-27) через общий код `stat.series` (`CARD.md`, разд. 6, п. 4). Закрыт.

## G10 — размер файлов ≤ 300 строк
CHECK: `wc -l models_v2/gl3v/t3c15/*.py tests/test_gl3v_t3c15_*.py tests/gl3v_t3c15_helpers.py`
EXPECT: ни один файл не длиннее 300 строк
EVIDENCE: максимум 293 (`razbor.py`); report 95, тесты 137 / 132, помощники 53. Закрыт.

## Реестр гейтов: закрыто 7 из 10; ABANDON — 3 (G3, G4, G5 в части значимости)
