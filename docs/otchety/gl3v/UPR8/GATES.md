# GATES — Р8-UPR (Ж-324 п. 11), лист упрощения самостоятельных моделей

Команды запускаются из корня копии `PhD_Vol_trading_gl3v` с `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Реестр гейтов: закрыто 9 из 9 (01.12.2026, вывод команд ниже).

G1. Базы воспроизводятся движком UPR8 побитно (HAR-J h1/h5/h22, XGBoost h1/h5/h22 по трём зёрнам, LightGBM h5 по трём зёрнам).
CHECK: `python3 -m pytest tests/test_gl3v_upr8_nest.py -q`
EXPECT: все тесты passed, rc 0
EVIDENCE: часть общего прогона `pytest tests/test_gl3v_upr8_*.py -q`: «50 passed in 19.96s», rc 0 (nest: 8 тестов, побитное равенство 3 рядов HAR-J и 12 рядов бустингов; nest + jump вместе: «15 passed»)

G2. Карточка `UPR8_CARD.md` записана до регистрации и до счёта; её sha указан в примечании каждой регистрации.
CHECK: `python3 -m models_v2.gl3v.upr8.run --card-check`
EXPECT: «карточка раньше регистрации: ok», rc 0
EVIDENCE: «карточка раньше регистрации: ok», rc 0

G3. Все ступени и места под сочетания зарегистрированы до счёта (реестр только дополняется).
CHECK: `python3 -m models_v2.gl3v.upr8.run --reg-check`
EXPECT: «зарегистрировано до счёта: ok», rc 0
EVIDENCE: «зарегистрировано до счёта: ok», rc 0; в `REESTR.csv` 45 строк `reg,UPR8.*`

G4. Решение по каждой из 7 клеток записано один раз (`decisions_<CELL>.json`), лестница идёт до первого не прошедшего, ряды не перезаписаны.
CHECK: `python3 -m models_v2.gl3v.upr8.run --dec-check`
EXPECT: «решений 7 из 7: ok», rc 0
EVIDENCE: «решений 7 из 7: ok», rc 0

G5. full и 2022–2025 посчитаны только для принятых (просмотр, 71); выбор — только dev.
CHECK: `python3 -m models_v2.gl3v.upr8.run --full-check`
EXPECT: «full только у принятых: ok», rc 0
EVIDENCE: «full только у принятых: ok», rc 0

G6. Отчёт `UPR8.md` совпадает с пересборкой из решений (sha входов и кода из записи).
CHECK: `python3 -m models_v2.gl3v.upr8.report --check`
EXPECT: «UPR8.md совпадает с пересборкой», rc 0
EVIDENCE: «UPR8.md совпадает с пересборкой», rc 0

G7. Тесты и мутации: № 99 (блок ES в обучении), № 221 а (одно зерно вместо среднего), № 228 (обучение по году даты вместо t⁺), HAR-J без скачков (Ж-323), отбор признаков по всей выборке; правила решения, лестница, запись один раз, отчёт.
CHECK: `python3 -m pytest tests/test_gl3v_upr8_*.py -q`
EXPECT: все тесты passed, rc 0 (мутанты пойманы)
EVIDENCE: «50 passed in 19.96s», rc 0

G8. HAR-J без компоненты скачков не может быть кандидатом (Ж-323).
CHECK: `python3 -m pytest tests/test_gl3v_upr8_jump.py -q`
EXPECT: passed, rc 0
EVIDENCE: 7 тестов jump.py passed (в прогоне nest + jump «15 passed»), rc 0

G9. Команды независимого воспроизведения записаны в отчёте и исполнимы.
CHECK: `python3 -m models_v2.gl3v.upr8.report --repro-check`
EXPECT: «команды воспроизведения: ok», rc 0
EVIDENCE: «команды воспроизведения: ok», rc 0
