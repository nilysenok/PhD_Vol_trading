# GATES — лист В18-STAC (H22-61, H22-62, H22-63), kodir, 05.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Файл записан до карточек, до регистрации и до первого обучения кандидата. Время записи: см. `REGISTR.md` (`date`, МСК).

## G1 — классификация 211 внешних столбцов и правило преобразования записаны (KLASSIFIKACIYA.csv) до первого обучения кандидата
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22s --classify --check
EXPECT: classify: OK (211 столбцов, уровень / стационарный, число входов по ступеням; sha файла = REGISTR.md)
EVIDENCE: classify: OK (столбцов 211: стационарных 140, уровней 71; входов: H22-61 271, H22-62 256, H22-63 23; sha в REGISTR.md: True) — 13:45; регистрация 13:35:53

## G2 — карточки H22-61…63 и PORYADOK зарегистрированы до первого обучения кандидата
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22s --check-cards
EXPECT: cards: OK (sha = REGISTR.md; ни один ряд кандидата старше регистрации)
EVIDENCE: cards: OK (до обучений 13:36 и после 90 обучений 13:45); регистрация 13:35:53, первое обучение кандидата 13:37:43 (известные ответы — раньше, 13:36–13:37, не кандидаты)

## G3 — известные ответы (первая строка счёта): ENS.K 0,434424; H22-60.BAG 0,459742; матрица «без преобразования» = матрица действующих членов побитно; шаг 2017 зерно 42 F3 и MON побитно
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R --base ; затем --known
EXPECT: base: OK (ENS.K 0,434424 ±5e-7; BAG 0,459742 ±5e-7); known: DONE
EVIDENCE: base: М17 ENS.K = 0.434424; H22-60.BAG из сохранённого ряда = 0.459742; max |Δ ln F| слоёв 0.0; base: OK. known: тождественная матрица (234 × 32052) = матрица действующих членов побитно: True; F3 s42 шаг 2017 (4284 строки, 1471 дерево) и MON — max |Δ ln F| = 0.0, побитно True; known: DONE

## G4 — 810 обучений готово (3 ступени × 2 члена × 5 шагов × 3 зерна × 9: полный набор строк b = 0 и b = 1…8)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R --status
EXPECT: models_done 810 / 810
EVIDENCE: pending

## G5 — таблицы и вердикты (а)–(ж) по трём ступеням; сравнение с BAG на общих b = 1…8 и с полными 16; строка K1 для принятой
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R --table ; затем --check
EXPECT: write …; check: OK
EVIDENCE: pending

## G6 — тесты синтетики и мутантов (окно с будущим ловится; прореживание по дате; классификация полна; правило приёма (а)–(ж))
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22s.py
EXPECT: все passed, 0 failed
EVIDENCE: 16 passed (14:04): полнота классификации, известные ответы преобразований, усечение по d на синтетике и на реальных рядах dev, мутанты (окно вперёд, центрированное окно, среднее по всему ряду, подмена кода модуля, разные значения у бумаг одной даты, другая матрица при том же ключе, (е) только против 0,0315) — каждый ловится

## G7 — существующие пакеты, их тесты и VOROTA.csv не тронуты
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_vorota_sha.py; git status --short (только свои пути)
EXPECT: passed; в статусе из моих путей только lgbm_h22s/, tests/test_gl3v_lgbm_h22s.py, gipotezy_h22_r11/, data/regen/gl3v_lgbm/h22s/
EVIDENCE: пакеты ворот, их тесты и VOROTA.csv мною не правились (git status: из моих путей — только models_v2/gl3v/lgbm_h22s/, tests/test_gl3v_lgbm_h22s.py, docs/plany/lgbm/gipotezy_h22_r11/; данные h22s — вне git). tests/test_gl3v_lgbm_vorota_sha.py: 16 passed в 13:44; в 14:04 — 5 failed из-за ЧУЖОЙ правки этого файла листом В18-BAGF (охрана ждёт строк H22-60.BAG / BAGK1 в VOROTA.csv, красный до них по заданию того листа) — не чинил; пакет lgbm_h22s не импортируется пакетами ворот

## G8 — запреты: только dev (t⁺ ≤ 2021-12-31), окно после 2021 не читалось, `--gate` не запускался
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R --status (max_tp_fit, max_date_test)
EXPECT: max t⁺ ≤ 2021-12-31
EVIDENCE: pending

## G9 — отчёт OTCHET_V18_STAC.md с числами из таблиц
CHECK: РУЧНОЙ — числа отчёта сверяются с таблицами `STAC_*.csv` (--table)
EXPECT: каждое число отчёта — из таблицы или команды
EVIDENCE: pending

## ABANDON
нет

## Реестр
закрыто 4 из 9 на 14:05 (G1, G2, G3, G6); G7 — не закрыт по букве EXPECT (чужой красный в `test_gl3v_lgbm_vorota_sha.py` от листа В18-BAGF, мои пути чисты); G4, G5, G8, G9 ждут окончания обучений; ABANDON: 0
