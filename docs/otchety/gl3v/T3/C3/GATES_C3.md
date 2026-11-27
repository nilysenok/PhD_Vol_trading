# GATES — лист Р2-C3 (T3, цикл 3, h = 22, LightGBM без ранней остановки), 27.11.2026

Каталог: `docs/otchety/gl3v/T3/C3/`. Код: `models_v2/gl3v/t3c3/`. Ряды: `data/regen/gl3v/T3/T3c3.*`. Закрыто 6 из 6 (14:07).

G1 карточка и регистрация до счёта
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c3.run --check-reg`
EXPECT: время `reg` раньше mtime рядов; ряд без регистрации — отказ
EVIDENCE: «регистраций T3c3: 7; рядов раньше регистрации или без неё: 0» (rc 0); reg dev 13:56:20, ряды dev с 13:57, reg full 13:59:28, ряды full с 13:59:30. ↺ 1 в `C3_CARD_ADD1.md` (первый запуск упал до записи рядов)

G2 ряды dev: 3 зерна, деревьев ≤ n_json на каждом из 5 шагов, ES-блок не участвует, fit = fit T3c2.M1
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c3.run --check-dev`
EXPECT: 15 шагов без отклонений (n_fit, max_tp_fit, n_test равны T3c2.M1; спецификация в JSON = ожидаемая)
EVIDENCE: «dev: шагов проверено 15, n_json 1471; отклонений: 0»; полное n_json только на 2017 (насыщение на остальных шагах: `C3_DEV.md`, таблица деревьев)

G3 решение по R2 (а)–(д) на dev, затем AV, сравнение с F2 и S0
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c3.report --check dev`
EXPECT: пересборка совпадает; решение с числами
EVIDENCE: «C3_DEV.md: совпадает с пересборкой»; решение ПРИНЯТА: +5,68 %, 5 из 5 лет, худший +0,38 %, 12 из 17 бумаг, p1 0,093, 3 из 3 зёрен

G4 full — при accept; регистрация до счёта; базовый ряд F2 на full тем же кодом
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c3.report --check full` и `run --check-full`
EXPECT: пересборка совпадает; 30 шагов без отклонений
EVIDENCE: «C3_FULL.md: совпадает с пересборкой»; «full: шагов проверено 30, n_json 1471; отклонений: 0»

G5 закрытые t3/* не менять
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c3.run --check-frozen`
EXPECT: sha 22 файлов `t3/*.py` = записанным в JSON рядов при расчёте
EVIDENCE: «закрытых файлов t3: 22; изменено после расчёта: 0» (git не показывает: каталог `models_v2/gl3v/` вне git)

G6 `--check` ничего не пишет; неизвестный флаг — отказ без записи
CHECK: `python3 -W ignore -m models_v2.gl3v.t3c3.report --chek`; `run bogus`; md5 отчётов до и после
EXPECT: rc ≠ 0, md5 те же
EVIDENCE: rc 2 и rc 2; md5 C3_DEV.md 21832e39…, C3_FULL.md ea66d9b6… до и после
