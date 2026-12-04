# Гейты круга 3 (HAR-J по каждому тикеру, 13 ступеней × h = 1, 5, 22)

Карточка: `docs/plany/harj/LESTNICA_KRUG3.md` (sha256 286e40c35f85e857…). Время — по `date` Мака, 04.12.2026. Закрыто 12 из 12; ABANDON нет.

## G1 — регистрация 42 пар до счёта
CHECK: `grep -c '^reg,K3\.' docs/otchety/gl3v/REESTR.csv; grep -c '^res,K3\.' docs/otchety/gl3v/REESTR.csv`
EXPECT: 42; 42 (39 пар кандидатов + 3 пары K3.K0; регистрация раньше любого ряда)
EVIDENCE: `42`; `42`. Регистрация K3.S1 h1 — 14:49:26, результат dev — 14:50:23; ряд dev записан 14:50:23, full — с 14:50:32.

## G2 — скан дефектов до обучения
CHECK: `grep '^день' docs/plany/harj/K3/SKAN.csv; grep -c '^пары' docs/plany/harj/K3/SKAN.csv`
EXPECT: одна строка IRAO 2015-01-20 (×107); 42 строки пар (14 ступеней × 3 горизонта)
EVIDENCE: `день,IRAO,2015-01-20,0.0071,0.7615,107.253521,21.892281`; `42`. Пар: пятискачковые 24, односкачковые и K0 — 23, L1 — 24 / 28 / 45 (h1 / h5 / h22); среди строк оценки 0.

## G3 — минимум наблюдений и допуск
CHECK: `python3 -c "import pandas as pd; d=pd.read_csv('docs/plany/harj/K3/DEV.csv',comment='#'); print(d.n_min.min(), d.adm.all(), d.excl_in_eval.max())"`
EXPECT: наименьшее число обучающих пар ≥ 250; все 42 пары допущены; дефектных пар среди строк оценки 0
EVIDENCE: `309 True 0` (n_train у каждой бумаги и якоря — собственное, подмены пулом нет; в FULL.csv все 39 допущены).

## G4 — таблица dev записана до первого full
CHECK: `shasum -a 256 docs/plany/harj/K3/DEV.csv | cut -c1-16; cut -c1-16 docs/plany/harj/K3/DEV.sha256; stat -f "%Sm %N" -t "%H:%M:%S" docs/plany/harj/K3/DEV.csv data/regen/gl3v/HARJ/K3/K3.S1.h1.full.parquet`
EXPECT: суммы совпадают; время DEV.csv раньше первого ряда full
EVIDENCE: `8824c1db431b30fb` = `8824c1db431b30fb`; DEV.csv 14:50:24, первый full-ряд 14:50:32. Не закоммичено (коммиты в копии запрещены заданием) — отступление в REZULTAT.md.

## G5 — контроль воспроизведения готовых рядов
CHECK: `python3 -c "import json; k=json.load(open('docs/plany/harj/K3/KONTROL.json')); print(all(v['ok'] for c in k.values() for v in c.values()), max(v['max_rel_f'] for c in k.values() for v in c.values()))"`
EXPECT: `True` и расхождение ≤ 1e-9: движок «пул, k = 2, исключение круга 2» = ряды `LS2.h{1,5}.1b` (S3k1) и `.1a` (S3u1), dev и full
EVIDENCE: `True 0.0` (8 сравнений, 39 492 / 21 454 / 21 386 строк, ключи, rv и t⁺ совпали).

## G6 — просмотров full 39, 2026 не открывался
CHECK: `python3 -W ignore -c "import pandas as pd,glob; print(pd.read_csv('docs/plany/harj/K3/FULL.csv',comment='#').m17_full.notna().sum(), max(pd.read_parquet(f).date.max() for f in glob.glob('data/regen/gl3v/HARJ/K3/*.full.parquet')).date())"`
EXPECT: `39` и последняя дата прогноза ≤ 2025-12-31
EVIDENCE: `39 2025-12-30`. K3.K0 full не считался.

## G7 — выбор по правилу 4.1 записан раньше таблиц
CHECK: `head -1 docs/plany/harj/K3/REZULTAT.md; stat -f "%Sm %N" -t "%H:%M:%S" docs/plany/harj/K3/VYBOR.md docs/plany/harj/K3/FULL.csv`
EXPECT: первой строкой — есть ли ступень в коридоре на всех трёх и какая выбрана; VYBOR.md не раньше FULL.csv
EVIDENCE: «Единой ступени, попавшей в коридор на всех трёх горизонтах, нет. Выбор по горизонтам: h1 — K3.S3k; h5 — K3.S2; h22 — K3.S2. Картина 2: K3.S2, в коридоре на 2 из 3»; FULL.csv 14:51:12, VYBOR.md 14:51:25.

## G8 — выходы совпадают с пересборкой из рядов, `--check` не пишет
CHECK: `python3 -W ignore -m models_v2.gl3v.harj_k3.k3_komanda --check; echo rc=$?`
EXPECT: `ok`, rc=0 (регистрация, ряды, STUPENI/TIKERY/GODA/KOEF/REZULTAT/VYBOR = пересборка)
EVIDENCE: «HARJ K3: регистрация, ряды, выбор и таблицы совпадают с пересборкой: ok», rc=0.

## G9 — тесты и мутанты
CHECK: `OMP_NUM_THREADS=2 python3 -m pytest tests/test_gl3v_harj_k3_dvizhok.py tests/test_gl3v_harj_k3_vybor.py tests/test_gl3v_harj_k3_poryadok.py tests/test_gl3v_harj_k3_real.py -q -p no:cacheprovider`
EXPECT: все зелёные; каждый мутант раздела 6 карточки роняет проверку
EVIDENCE: `53 passed` (запуск до регистрации; счётный код после неё не менялся). Мутанты: T1 пул вместо тикеров; T2 закрыто + 1 (diss) и t⁺ ≤ 31.12.Y (L2); T3 окно k + 1 и отсчёт от 31.12.(Y−1); T4 пересекающиеся окна и сдвиг окон; T5 дефектные пары в обучении, окно 22 при пяти скачках, цель не проверена, исключение из строк оценки; T6 закрыто + 1 и снятый фильтр на рядах круга 2; T7 выбор по full, граница исключается, коридор только вниз, картина 1 по full, допуск; T8 расчёт до регистрации и full до dev; T9 снятый n_min и подмена пулом; T10 границы по всем бумагам и по строкам оценки; T11 отсечка 2025 снята; T12 цель — средняя и сдвиг лага 21.

## G10 — числа выходов равны пересчёту из рядов
CHECK: `OMP_NUM_THREADS=2 python3 -m pytest tests/test_gl3v_harj_k3_poryadok.py -q -p no:cacheprovider -k "pipeline_outputs"`
EXPECT: `1 passed` (М17 dev и full по таблице = независимый пересчёт из parquet ≤ 5e-7; 39 просмотров; исключено 24 / 23)
EVIDENCE: тест входит в G9 (`53 passed`), результат — на синтетической панели; на боевых рядах то же даёт G8.

## G11 — запрещённое не тронуто
CHECK: `git status --short | grep -v '^??'; git diff --stat | tail -1`
EXPECT: изменён только `docs/otchety/gl3v/REESTR.csv` (+84 строки: 42 reg + 42 res); карточка, манифесты, чужие пакеты и тесты не менялись; ветка и коммит прежние
EVIDENCE: ` docs/otchety/gl3v/REESTR.csv | 84 +++`; новые файлы — `models_v2/gl3v/harj_k3/`, `tests/test_gl3v_harj_k3_*.py`, `docs/plany/harj/K3/`, `data/regen/gl3v/HARJ/K3/`.

## G12 — размеры файлов
CHECK: `wc -l models_v2/gl3v/harj_k3/*.py tests/test_gl3v_harj_k3_*.py | sort -n | tail -2`
EXPECT: каждый файл ≤ 500 строк
EVIDENCE: наибольшие — `k3_dvizhok.py` 193, тест `test_gl3v_harj_k3_dvizhok.py` 287.
