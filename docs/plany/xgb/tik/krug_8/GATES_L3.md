# GATES — лист К8-Л3: ступени с деревьями на новой опоре (st27_*), счёт ячеек, оценка dev; агент kodir, 07.12.2026

Файлы: `models_v2/gl3v/xgbtik/st27_*.py`, `tests/test_gl3v_xgbtik_st27_*.py`, `krug_8/{GATES_L3,ZHURNAL_L3,OCENKA_dev_L3.csv,HOD_L3}.*`, ячейки `data/regen/gl3v/XGBTIK/{cells,ostatki}/T25*`, `T12_25*`.
Запуск: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb && OMP_NUM_THREADS=1 python3 …`. После 2021 по новым ступеням ничего не считается и не печатается (метрики — только dev); POPYTKI.csv не меняется.
Ступени: x ∈ {k, kp}: `T25x_0`, `T25x12_5` → `T12_25x12`, `T25xv100_5` → `T12_25xv100`, `T25xu25`.
Итог реестра: закрыто 10 из 13; не закрыты G6 (красных 5, а не 3 — не из st27), G9 и G10 (h22: стоп по ячейке IRAO, MTSS, якорь 2017, вопрос дирижёру).

## G1 — опора строки = ряд `load_opora` (мутант «регрессия на своих же строках обучения» пойман)
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st27_opora.py
EXPECT: passed, включая мутант «base_margin обучения из регрессии ячейки» и «опора валидации/прогноза сдвинута на день»
EVIDENCE: 9 passed in 1.19s (включая два мутанта и контроль непустоты)

## G2 — строки без опоры не входят в обучение и валидацию; лаг скачка во входах не в будущем; в обучении нет цели прогнозного года
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st27_okna.py
EXPECT: passed, три мутанта пойманы
EVIDENCE: 11 passed in 1.12s (мутанты: строки без опоры в обучении, лаг скачка вперёд, цель года прогноза в обучении итога)

## G3 — T25x_0: прогноз равен ряду опоры побитно (синтетика) и на боевых данных (годы до 2021 включительно)
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st27_nol.py; python3 -m models_v2.gl3v.xgbtik.st27_sverka --nol
EXPECT: passed; «yhat == opora побитно: да» по h1, h5, h22 для k (даты прогноза 2017–2021); M17 dev формы exp T25k_0 = dev ряда HAR-J K14 (отн. ≤ 1e-9)
EVIDENCE: 8 passed; T25k_0 h1/h5/h22: строк 21454/21386/21097, побитно да; М17 dev 0.292789/0.383401/0.521648 = HAR-J K14 dev, отн. расхождение 0.00e+00; код 0

## G4 — ключ ячейки: подмена ряда опоры при том же ключе даёт промах (Д5); доля 0,25 → 0,5 даёт другой результат и тест ловит
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st27_kljuch.py
EXPECT: passed (мутанты: ключ без sha опоры; w = 0,5)
EVIDENCE: 4 passed (ключ: sha опоры своего варианта и h; мутант «ключ без sha опоры» не различает ряды — пойман); мутант w = 0,5 — в test_gl3v_xgbtik_st27_yachejki.py (7 passed)

## G5 — известный ответ на синтетике: деревья на постоянной поправке находят её; общая модель и u25 собираются; кадр строк содержит строки без цели в прогнозном году
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st27_yachejki.py
EXPECT: passed
EVIDENCE: 7 passed (поправка 0,7 найдена с точностью 0,03 у своих и общих деревьев; u25 = опора + 0,25·(деревья − опора); пустое окно настройки: своя ячейка — ValueError, T25x_0 и общие деревья считаются)

## G6 — совместный прогон всех тестов пакета: красные только три st22_reshenie_run (до работы красные)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > krug_8/pytest_L3.txt 2>&1; tail -3 krug_8/pytest_L3.txt
EXPECT: failed = 3, все из test_gl3v_xgbtik_st22_reshenie_run.py
EVIDENCE: NOT CLOSED: 5 failed, 1268 passed in 773.42s; красные: sravn_k7_version ×3, tabl_k7_real ×1, tabl_real ×1 (читают версию h22 из krug_7/VYBOR.csv: T12_20v100·T2a, ждут T19u25·T2a); три st22_reshenie_run — зелёные; к st27 красные отношения не имеют, tracked-файлы не менялись

## G7 — время одной ячейки измерено, оценка всего счёта записана до запуска
CHECK: grep -c "Оценка" docs/plany/xgb/tik/krug_8/HOD_L3.md
EXPECT: ≥ 1
EVIDENCE: 1 (замер: T25k12_5 15,4 с / 29,1 с; оценка ≈ 3,6 ч процессорного на вариант; факт 1 ч 12 мин на оба при 8 процессах)

## G8 — число обучающих строк по якорям (особенно 2017) и поведение на ранних годах — в журнале
CHECK: grep -n "Якорь 2017" docs/plany/xgb/tik/krug_8/ZHURNAL_L3.md
EXPECT: таблица обучающих строк по якорям 2017…2021 для h1, h5, h22
EVIDENCE: таблица в ZHURNAL_L3.md (2017: 4223/8507, 4155/8439, 3420/7200 при 15 бумагах); раздел про IRAO, MTSS h22

## G9 — счёт варианта k: все цепочки готовы (T25k_0, T25k12_5, T12_25k12, T25kv100_5, T12_25kv100, T25ku25)
CHECK: python3 -m models_v2.gl3v.xgbtik.st27_run --proverka --cep k12,kv,ku
EXPECT: «готово N из N» по каждой ступени
EVIDENCE: NOT CLOSED (стоп по ячейке, вопрос дирижёру): T25k_0 459/459; T25k12_5 457/459; T12_25k12 306/459; T25kv100_5 306/306; T12_25kv100 306/306; T25ku25 153/306. Недостающее — h22 (IRAO, MTSS, якорь 2017 не строятся; T12 и u25 на h22 от них зависят)

## G10 — счёт варианта kp: то же для kp
CHECK: python3 -m models_v2.gl3v.xgbtik.st27_run --proverka --cep kp12,kpv,kpu
EXPECT: «готово N из N» по каждой ступени
EVIDENCE: NOT CLOSED (то же): T25kp_0 459/459; T25kp12_5 457/459; T12_25kp12 306/459; T25kpv100_5 306/306; T12_25kpv100 306/306; T25kpu25 153/306

## G11 — ячейки якоря 2025 содержат строки конца декабря 2025 без цели (17 / 85 / 374 на h1 / h5 / h22)
CHECK: python3 -m models_v2.gl3v.xgbtik.st27_sverka --dekabr
EXPECT: число строк 2025 года с пустой целью = 17 / 85 / 374 на ступень и h; yhat конечен
EVIDENCE: для всех готовых ступеней (k и kp) «без цели 17 / 85 / 374, ŷ конечен: да», 5383 строки года на ступень и h; код 0

## G12 — оценка dev: OCENKA_dev_L3.csv по готовым ступеням и формам, рядом HAR-J K14 и прообразы
CHECK: python3 -m models_v2.gl3v.xgbtik.st27_ocenka
EXPECT: файл записан; в нём только окно dev (цель ≤ 31.12.2021)
EVIDENCE: «окно dev: записано 344 строки» (18:03); ступени T12_25x12 и T25xu25 на h22 — «ячейки не готовы, пропуск» (G9/G10)

## G13 — границы: POPYTKI.csv не изменён, копия HAR-J не тронута, файлы ≤ 500 строк, изменённых прежних файлов нет
CHECK: shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv; git status --short | grep -v '^??' | wc -l; wc -l models_v2/gl3v/xgbtik/st27_*.py
EXPECT: sha 7a49348a07c5bdf8…; 0 изменённых отслеживаемых; ≤ 500
EVIDENCE: sha 7a49348a07c5bdf8…; 0; наибольший st27_cell.py 218 строк (всего 663 в пяти файлах). Копия HAR-J: только чтение ряда K14 parquet, код не импортировался
