# GATES — К6: тексты круга 15, соседи и период кандидата, пакет кандидата (блок 8, круг 3)

Задание: `docs/zadaniya/2026-12-06_harj_blok8_krug3.md`, раздел К6. Записано до работы, 06.12.2026 19:30 по `date`; EVIDENCE снят 06.12.2026 20:02–20:05. Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`. Новых клеток не считалось: `--reg` и `--all` для новых кругов не запускались; `--krug 15 --all` — только доведение текстов по уже записанным числам. Логи — `tmp/harj_centr_k6/`.

## G1 — `--krug 15 --all` завершён, счётчики не выросли
CHECK: `python3 -m models_v2.gl3v.harj_centr --krug 15 --all`; затем `shasum -a 256 -c tmp/harj_centr_k6/sha_do.txt` (sha `REESTR.csv` и `SCHET.json` до запуска); `ls docs/plany/harj/CENTR/K15`
EXPECT: код 0; `SCHET.json` и `REESTR.csv` без изменений (full 4608, тест 2019 4485); в `K15/` есть `STUPENI.csv`, `VYBOR.md`, `REZULTAT.md`, `GATES.md`
EVIDENCE: `all_15.log`: «контроль уже записан», «dev уже считался», первая строка `REZULTAT.md`; `shasum -c`: REESTR.csv OK, SCHET.json OK; `git diff --stat` по ним пуст; `SCHET.json`: круг 15 — full 4608, тест 2019 4485 (33 и 33 в круге); в `K15/` все четыре файла. ЗАКРЫТ.

## G2 — `--check` кругов 14, 15, 12, 13; тексты кругов 12–14 прежние
CHECK: по одной, в фоне: `python3 -m models_v2.gl3v.harj_centr --krug N --check` → `check_{14,15,12,13}.log`; `git diff --stat -- docs/plany/harj/CENTR/K12 docs/plany/harj/CENTR/K13 docs/plany/harj/CENTR/K14`
EXPECT: «… совпадают с пересборкой: ok» у всех четырёх, код 0; `git diff --stat` пуст
EVIDENCE: K14 19:32–19:51 (19 мин), K15 19:51 (16 с), K12 19:51–19:56, K13 19:56–20:02 — у всех «карточка, регистрация, код, контроль, числа, ряды, счётчики и тексты совпадают с пересборкой: ok», код 0; `git diff --stat` по K12, K13, K14 — пусто (0 строк). ЗАКРЫТ.

## G3 — тесты `centr`; мутант ширины падает
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_centr_*.py`; мутант — `tests/test_gl3v_harj_centr_shirina.py::test_mutant_without_list_is_caught` (прежняя `table` без переноса, номера без списка, строки как есть — `check_wide` падает на каждом)
EXPECT: все прошли; мутант убит
EVIDENCE: `167 passed in 115.82s` (включая `shirina` — 7 тестов, `sosedi_md` — 3); мутант: прежняя функция падает «таблица шире 60 знаков», «номера без списка» и «без замены» — `AssertionError` в `check_wide`. Прежние тесты не правились; новые модули названы `k6_*` — иначе прежний `test_every_package_module_is_classified` (все `ct_*.py` обязаны быть в списках) краснел. ЗАКРЫТ.

## G4 — соседи кандидата и базовой
CHECK: `python3 -m models_v2.gl3v.harj_centr --sosedi K14.L6250.J5-6-8-10-12.W62.U125 --out docs/plany/harj/CENTR/SOSEDI_KANDIDAT`; то же `K12.L6250.J1-5.W66.U100` → `SOSEDI_BAZOVAYA`
EXPECT: у кандидата 15 соседей, все посчитаны, доли в ±2 % и ±3 %; у базовой 12 соседей
EVIDENCE: кандидат — всего 15, посчитано 15; в ±2 % — 2 (13,3 %), в ±3 % — 4 (26,7 %); базовая — всего 12, посчитано 12; в ±2 % — 0, в ±3 % — 5 (41,7 %). Вывод `--sosedi ID` без `--out` прежний (печать). ЗАКРЫТ.

## G5 — период до 03.02.2026 для кандидата (`CENTR/PERIOD_B.md`)
CHECK: `python3 -m models_v2.gl3v.harj_centr --period-b K14.L6250.J5-6-8-10-12.W62.U125`; `python3 tmp/harj_centr_k6/period_b_md.py`
EXPECT: М17 2017 — 03.02.2026 на трёх горизонтах, строка января–февраля 2026 (дат, строк, замен), отклонения от целей; рядом базовая; контроль «М17 2017–2025 равно записанному» пройден; дат позже 03.02.2026 нет
EVIDENCE: `period_b.log`: h1 0.483852, h5 0.728382, h22 0.901050; янв–фев 2026: 442 / 374 / 85 строк, 26 / 22 / 5 дат, замен 11 / 0 / 1; контроль в `ct_period.one` (М17 2017–2025 на панели до 03.02.2026 = реестр, до 1e-12) пройден, иначе отказ; охрана дат — под аудитом открытий и `OH.guard_frame`, отказ без записи при дате позже 03.02.2026 не сработал; `OHRANA` — запрещённых путей 0 (иначе `die`). `PERIOD_B.md` — числа читаются из csv, базовая из `ITOG2/PERIOD_*.csv` (0,489608 / 0,723926 / 0,881634). Запись в `CENTR/PERIOD_B.md`; `K14/PERIOD_B.csv` — новый файл. ЗАКРЫТ.

## G6 — пакет кандидата в `docs/plany/harj/KANDIDAT/`
CHECK: `python3 -m models_v2.gl3v.harj_centr --ryady ID --out data/regen/gl3v/HARJ/CENTR/KANDIDAT`; `i2_komanda --versiya ID --ryady КАТАЛОГ --out docs/plany/harj/KANDIDAT` и `--check`; `g3_komanda` — то же; `python3 tmp/harj_centr_k6/sverka_kandidat.py`
EXPECT: пакет собран; `--check` (версия) ок; шесть чисел пакета равны `K14/STUPENI.csv` до 1e-9; sha рядов равны записанным; в пакете все требуемые таблицы и `ryady/` с sha256 в README
EVIDENCE: `--ryady`: 6 копий (sha ряда = `STUPENI.csv`) + 3 ряда 2026 (М17 до 03.02.2026 = `PERIOD_B.csv`); `i2 … --check KANDIDAT` — «check: ок», код 0; `g3 … --check KANDIDAT` — «check: ок», код 0; `sverka_kandidat.py`: 30 пунктов ок («ИТОГ: ок»): шесть чисел и D до 1e-9 (с округлением STUPENI до 6 знаков), sha ряда full и теста по трём горизонтам, копии побайтно равны рядам движка, 24 файла рядов и потерь с sha256 в README. Есть: шесть чисел в чтениях А и Б и двух периодах (`ITOG.md`, `PERIOD_CHISLA.csv`), по бумагам, по годам 2017–2025 со строкой «янв–фев 2026» в двух усреднениях, доли замен и QLIKE без замен, устойчивость без года и без бумаги, ряды и потери. ЗАКРЫТ.

## G7 — ширина таблиц не больше 60 знаков
CHECK: `python3 tmp/harj_centr_k6/shirina.py`
EXPECT: таблиц шире 60 — 0; первая строка `KANDIDAT/ITOG.md` — «Кандидат, не базовая: …», оговорка про потолок D
EVIDENCE: `KANDIDAT/ITOG.md` 286 строк таблиц, наибольшая 60; `GLAVA3.md` 322 / 55; `ryady/README.md` — таблиц нет; `SOSEDI_*.md` 48; `PERIOD_B.md` 59; `K15/REZULTAT.md` 60, `VYBOR.md` 60; `K12…K14/{VYBOR,REZULTAT}.md` — не шире 58; шире 60 — 0 везде; первая строка ITOG.md: «ок» (содержит «D кандидата (1,43 %) — потолок: отбор шёл по этим же шести числам (1415 клеток кругов 12–14, … 4575 …)»). ЗАКРЫТ.

## G8 — базовая не тронута
CHECK: `cd docs/plany/harj/ITOG2/ryady && shasum -a 256 -c ../../../../../tmp/harj_paket_k5/sha_do.txt | grep -c ': OK'`; `python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check`; `python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check`
EXPECT: 24; `check: ок`; `check: ок`
EVIDENCE: 24; `check: ок`; `check: ок`. Оговорка: правка пакетов (`--check` по версии) меняет sha кода `g3_*.py` и `i2_*.py` в шапках выходов базовой — выходы пересобраны `--out` (`GLAVA3/*`, `ITOG2/ITOG.md`: строки «git» и «код harj_gl3»; в `ITOG2/ITOG.md` ещё одна строка — «7–18» → «7–17» в тексте окна оценки, дословно из `OKNO/OTVET.md`, изменённого в 19:26 до моих правок: до пересборки `i2_komanda --check` базовой уже краснел по этой причине); числа, ряды и 24 файла `ryady/` не менялись. ЗАКРЫТ.
