# Гейты круга 4 (HAR-J по тикерам, корневая форма × окно × окна компонент × скачки)

Карточка: `docs/plany/harj/LESTNICA_KRUG4.md` (закоммичена в `4dbee3ed0` до счёта). Время — по `date` Мака, 04.12.2026. Закрыто 11 из 11; ABANDON нет. Красных своих нет; хук при остановке может не уложиться в 60 с на `test_gl3v_harj_k4_poryadok.py` (61 с) — это таймаут хука, не падение теста.

## G1 — регистрация 42 пар до счёта
CHECK: `grep -c '^reg,K4\.' docs/otchety/gl3v/REESTR.csv; grep -c '^res,K4\.' docs/otchety/gl3v/REESTR.csv`
EXPECT: 42; 42 (регистрация раньше любого ряда)
EVIDENCE: `42`; `42`. Регистрация K4.k5-W2 h1 — 15:14:24, результат dev — 15:15:34; ряд dev записан 15:15:34. Тест `test_registration_before_every_series_and_dev_before_full` — passed.

## G2 — решётка полная: 16 клеток, 14 новых по таблице карточки
CHECK: `python3 -m pytest tests/test_gl3v_harj_k4_dvizhok.py -q -k "grid"`
EXPECT: все passed, мутанты «клетка пропущена» (окно 4; один скачок) и «оси слиты» убиты
EVIDENCE: passed (в составе 22 passed файла `test_gl3v_harj_k4_dvizhok.py`).

## G3 — известный ответ: корень × скользящее окно × непересекающиеся окна
CHECK: `python3 -m pytest tests/test_gl3v_harj_k4_dvizhok.py -q -k "known"`
EXPECT: коэффициенты каждой из 17 бумаг восстановлены до 1e-6; мутанты «непересекающиеся окна как корень от пересекающихся», сдвиг недельного/месячного окна, пул вместо тикеров падают на AssertionError
EVIDENCE: passed (8 тестов), мутанты убиты по существу (`by_assert`).

## G4 — PIT и окна клеток круга 4; дефектные пары
CHECK: `python3 -m pytest tests/test_gl3v_harj_k4_dvizhok.py -q -k "pit or defect"`
EXPECT: «закрыто + 1», «окно захватывает лишний год», «окно от 31.12.(Y−1)», «дефектные пары в обучении», «окно 22 у пятискачковых» убиты; 24 / 23 пары
EVIDENCE: passed; в рядах `n_min` 330 (наименьшее число обучающих пар ≥ 250), исключённых пар 24 (пять скачков) и 23 (один), среди строк оценки 0.

## G5 — dev записан и закоммитабелен до первого full
CHECK: `shasum -a 256 docs/plany/harj/K4/DEV.csv | cut -c1-16; cut -c1-16 docs/plany/harj/K4/DEV.sha256; stat -f "%Sm %N" -t "%H:%M:%S" docs/plany/harj/K4/DEV.csv data/regen/gl3v/HARJ/K4/K4.k5-W2.h1.full.parquet`
EXPECT: суммы совпадают; DEV.csv раньше первого full-ряда
EVIDENCE: `182f98d033761…` = `182f98d033761…`; DEV.csv 15:15:35, первый full-ряд 15:15:46. Не закоммичено (коммиты в копии запрещены заданием).

## G6 — контроль воспроизведения K3.S3k и K3.S3k1 ≤ 1e-9
CHECK: `python3 -c "import json; [print(n, all(v['ok'] for c in json.load(open('docs/plany/harj/K4/'+n)).values() for v in c.values()), max(v['max_rel_f'] for c in json.load(open('docs/plany/harj/K4/'+n)).values() for v in c.values())) for n in ('KONTROL.json','KONTROL_FULL.json')]"`
EXPECT: `True` и расхождение ≤ 1e-9 на dev и на full (3 горизонта × 2 клетки)
EVIDENCE: dev: все ok, 0.0; full: все ok, 0.0 (ключи, rv и t⁺ совпали); конструктор `build_cell` даёт те же поля, что объекты круга 3.

## G7 — просмотров full 42, накопленно 111, 2026 не открывался
CHECK: `python3 -c "import pandas as pd; f=pd.read_csv('docs/plany/harj/K4/FULL.csv',comment='#'); k=f[f['источник']=='круг 4']; print(len(k), k.m17_full.notna().sum(), k.adm.all())"; python3 -m pytest tests/test_gl3v_harj_k4_real.py -q -k "2025"`
EXPECT: `42 42 True`; в рядах нет дат позже 31.12.2025
EVIDENCE: `42 42 True`; passed. Просмотров full в круге 42; накопленно 69 + 42 = 111.

## G8 — правило выбора и результат
CHECK: `python3 -m pytest tests/test_gl3v_harj_k4_vybor.py -q; head -1 docs/plany/harj/K4/REZULTAT.md`
EXPECT: 10 passed (мутанты «выбор по full среди попавших», граница, «коридор вниз», «картины только по решётке», «A без допуска» убиты); первая строка REZULTAT.md называет исход
EVIDENCE: 10 passed; первая строка: клетки, попавшей в коридор на всех трёх, нет (A пусто); h1 — K3.S3k; h5 и h22 — K4.k1-N-W4; картина 2 — K4.k1-N-W4, в коридоре на 2 из 3.

## G9 — порядок: расчёт до регистрации и full до DEV.csv невозможны; `--check` не пишет
CHECK: `python3 -m pytest tests/test_gl3v_harj_k4_poryadok.py -q; python3 -m models_v2.gl3v.harj_k4.k4_komanda --check`
EXPECT: 13 passed (мутанты «расчёт до регистрации», «full до DEV.csv», «пул вместо тикеров» убиты; числа выходов = пересчёту из рядов); `--check`: ok
EVIDENCE: 13 passed за 61 с; `HARJ K4: регистрация, ряды, выбор и таблицы совпадают с пересборкой: ok`.

## G10 — список пар пятискачковых ступеней
CHECK: `python3 -m pytest tests/test_gl3v_harj_k4_real.py -q -k pary`
EXPECT: 24 пары на горизонт = 23 пары `DEFEKT/PARY.csv` (те же причины и даты целей) + пара IRAO 2015-02-19 (лаг скачка 22); существующие файлы `DEFEKT/` не изменены
EVIDENCE: passed; `git status` — только новый файл `PARY_5SKACHKOV.csv` (72 строки), `PARY.csv` и остальное не тронуты.

## G11 — чужое не тронуто
CHECK: `git status --short models_v2/gl3v/harj_k3 docs/plany/harj/K3 docs/plany/harj/LESTNICA_KRUG3.md docs/plany/harj/LESTNICA_KRUG4.md; git diff --stat -- models_v2/gl3v/harj_k3 docs/plany/harj/K3 | tail -1`
EXPECT: пусто
EVIDENCE: пусто. Из изменённых общих файлов — только реестр `docs/otchety/gl3v/REESTR.csv` (через `common/reestr.py`, 84 строки: 42 reg + 42 res).

## Реестр
закрыто 11 из 11; ABANDON: 0; pending: 0
