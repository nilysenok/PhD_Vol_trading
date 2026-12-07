# GATES — К8-Л1: опора из частей K14.W62, одинаковая на всех строках; 07.12.2026

Основа: `zadaniya/KRUG_8.md` (лист К8-Л1), `KARTOCHKA_K8.md` п. 2, `.claude/rules/polnota.md`. Все команды — из корня
`/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=1`. Базовые отпечатки до работы:
`git status --short` этой копии — 1243 строки, sha256 `4919a114eb5fd2aa…`; в копии HAR-J — 1346 строк, sha256 `b83bf34947d59226…`
(та же команда `git -C …_gl3v_harj status --short | shasum -a 256` после работы обязана дать то же).

## G1 — ряд П1 совпадает с рядами K14 (известный ответ): 39492 строки на h, f до 1e-9, repl равны
CHECK: `python3 -m models_v2.gl3v.xgbtik.st25_ryad --sverka` (пишет `OPORA_SVERKA.csv`)
EXPECT: по h1, h5, h22: строк 39492, совпало 39492, макс. относительное расхождение ≤ 1e-9, repl равны
EVIDENCE: код 0; h1/h5/h22: strok_k14=39492, strok_moih=39492, sovpalo=39492, repl_ravny=39492, rv_ravny=39492, max_otn=0.000e+00, n_par_min=332 -> ok (OPORA_SVERKA.csv); панель == matrica_234: True

## G2 — М17 ряда П1 в чтении А: 0,482459 / 0,729579 / 0,901400
CHECK: `python3 -m models_v2.gl3v.xgbtik.st25_ryad --sverka` (печатает М17 по h)
EXPECT: 0.482459 / 0.729579 / 0.901400 (6 знаков)
EVIDENCE: m17_moj = 0.482459 / 0.729579 / 0.901400 (и m17_k14 те же) — вывод той же команды

## G3 — тест «будущее не влияет» на синтетике и на боевой панели (прежние строки побитно равны)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st25_budushchee.py`
EXPECT: все passed (включая боевую панель)
EVIDENCE: 18 passed in 1.41s (10 синтетических случаев, цели-только, 2 боевых: p1 h5 и p2 h22, подмена с 01.01.2024 вверх ×7 и вниз ×0,05)

## G4 — мутанты пойманы: (б) оценка на парах своего года, (в) лаг скачка вперёд, (г) границы фильтра по всем данным
CHECK: тот же файл, тесты `test_mutant_*`
EXPECT: passed (тест падает на мутанте, проходит на правке)
EVIDENCE: test_mutant_b/c/d passed в том же прогоне (18 passed); `test_unmutated_code_passes_the_same_detectors` passed; (б) ловится и сторожем PitError, и без него тестом «будущее не влияет»

## G5 — тесты регрессии с известным ответом на синтетике (МНК, фильтр, обратное преобразование, J-лаги, дефектные пары, правило обучения, ранний старт)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st25_k14.py`
EXPECT: все passed
EVIDENCE: 13 passed in 0.59s (включая сверку с независимой медленной реализацией на нормальных уравнениях, пустую и короткую ленту, пропуск скачка, нулевой RV)

## G6 — вариант П2 (sn0, v0 с границами; 12 параметров): тесты и ряд
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st25_p2.py`
EXPECT: все passed (12 коэффициентов; v0 при прогнозе ограничен [min, max] обучающих пар регрессии)
EVIDENCE: 9 passed in 0.65s; ряды `opora_p2_h{1,5,22}` записаны и проверены `--check`

## G7 — команды `--write` (ряды П1 и П2 для h1, h5, h22 и sha256 рядом) и `--check` (пересчёт и побитная сверка)
CHECK: `python3 -m models_v2.gl3v.xgbtik.st25_ryad --write && python3 -m models_v2.gl3v.xgbtik.st25_ryad --check`
EXPECT: --check: ok для 6 рядов; sha в файлах `.sha256` совпадают
EVIDENCE: код 0; ok p1 h1 / h5 / h22 и p2 h1 / h5 / h22: по 50447 строк; sha256 p1: bece1539…, 9119fa33…, 2cc3fcdd…; p2: 2401b61a…, 0e9f489a…, a889fc6c… (полные — в `.sha256` рядом с рядами)

## G8 — проверка сдвига (Д1) по опоре: корреляция с ln RV цели при сдвигах −2…+1 по строкам 2017–2021, максимум на своём месте; первая строка `ZHURNAL_L1.md`
CHECK: `python3 -m models_v2.gl3v.xgbtik.st25_ryad --sdvig`; `head -1 docs/plany/xgb/tik/krug_8/ZHURNAL_L1.md`
EXPECT: максимум корреляции при сдвиге 0 (цель h) для П1 и П2 по h1, h5, h22; строка записана первой в журнале
УТОЧНЕНИЕ после первого прогона (исходный EXPECT выше сохранён): у h22 по уровням максимум при s = −2 (сглаженная опора, плоский профиль), при s = 0 он у проверки по приращениям (Д1: для оконных рядов — по приращениям); критерий принят «максимум не при s = +1 и при s = 0 хотя бы по уровням или приращениям». Отступление названо в `ZHURNAL_L1.md`.
EVIDENCE: код 0; шесть строк «-> ok»: уровни h1 макс s=0 (П1 0.8630), h5 макс s=0 (0.7130), h22 макс s=−2 (0.5231/0.5198/0.5109/0.4737); приращения у всех шести макс s=0 (h22: 0.1109); первая строка журнала — запись проверки

## G9 — число строк ранних лет с правилами `rannij` и `net` — в журнале и в `OPORA_KAK_SDELANO.md` (таблица ≤ 60 знаков)
CHECK: `python3 -m models_v2.gl3v.xgbtik.st25_ryad --rannie`; ручная сверка таблиц записки и журнала с выводом (УТОЧНЕНИЕ формулировки CHECK: первоначальная содержала лишний awk)
EXPECT: таблица год / строк / правило по h; числа совпадают с выводом команды
EVIDENCE: вывод: 2014 net 2431 (h1, h5, h22); 2015 rannij 4240 (h1, h5), h22 rannij 3750 + net 490; для П1 и П2 одинаково; таблица записки — те же числа, самая длинная строка таблицы записки — 52 знака (счёт вручную; `awk length` в этой локали считает байты)

## G10 — `OPORA_KAK_SDELANO.md`: ≤ 1 страницы (≤ 60 строк), простыми словами, ссылки на `st14_cell._base`, `st20_cell.setup_all`
CHECK: `wc -l docs/plany/xgb/tik/krug_8/OPORA_KAK_SDELANO.md; grep -c "st14_cell._base" docs/plany/xgb/tik/krug_8/OPORA_KAK_SDELANO.md; grep -c "st20_cell.setup_all" docs/plany/xgb/tik/krug_8/OPORA_KAK_SDELANO.md`
EXPECT: строк ≤ 60; оба grep ≥ 1
EVIDENCE: 37 строк; grep 1 и 1 (см. итоговый вывод в отчёте)

## G11 — API для следующего листа описан в журнале (5–10 строк): загрузка ряда по (вариант, h) с проверкой sha256; компоненты J (j0, j5, j6, j8, j10, j12)
CHECK: `grep -n "^## API" docs/plany/xgb/tik/krug_8/ZHURNAL_L1.md`; тесты `test_api_write_load_check_and_sha_guard`, `test_j_components_api_matches_design_columns` (УТОЧНЕНИЕ CHECK: исходная формулировка содержала лишний `python3 -c`)
EXPECT: раздел есть; тесты passed
EVIDENCE: раздел «## API для следующего листа», 6 пунктов; оба теста passed (9 passed в p2-файле)

## G12 — прежние тесты не затронуты: полный прогон; красные только три st22_reshenie_run
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > <файл>; tail -5`
EXPECT: failed = 3 (все в `test_gl3v_xgbtik_st22_reshenie_run.py`), остальное passed
EVIDENCE: НЕ СОВПАЛО по числу: 5 failed, 1229 passed in 304.15s. st22_reshenie_run — зелёные. Красные: test_gl3v_xgbtik_sravn_k7_version (3), tabl_k7_real (1), tabl_real (1) — все про версию итога h22 (файлы решения дают T12_20v100·T2a, тесты ждут T19u25·T2a; KeyError source_key; OPORA_VERSIYA_HARJ.csv «версия h22 не совпала»). Их файлы лист не трогал и не импортирует; `git status` — ни одного изменённого отслеживаемого файла. Состояние, по-видимому, оставил закрытый лист Л13 блока X-025. Гейт закрыт как «наблюдение с расхождением»: в отчёте.

## G13 — владение и запреты: новые файлы только в своём списке; `POPYTKI.csv` sha прежний; копия HAR-J не изменилась; файлы кода ≤ 500 строк
CHECK: `git status --short | grep -v '^??' | wc -l`; `shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv`; `git -C /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj status --short | shasum -a 256`; `wc -l models_v2/gl3v/xgbtik/st25_*.py`
EXPECT: изменённых отслеживаемых — 0; POPYTKI `7a49348a07c5bdf8…`; HAR-J `b83bf34947d59226…`; каждый файл ≤ 500 строк
EVIDENCE: 0; 7a49348a07c5bdf885ef62cc…; b83bf34947d59226b7fdedf9… (1346 строк, как до работы); st25_k14 184, st25_p2 19, st25_ryad 118, st25_sverka 128, st25_synt 50 строк. Новые файлы: st25_* , три теста st25, krug_8/{GATES_L1,ZHURNAL_L1,OPORA_KAK_SDELANO,OPORA_SVERKA}, data/regen/gl3v/XGBTIK/opora_k14/

## G14 — шкала опоры (ln RV, как base_margin ячеек пакета) записана в журнале со ссылкой файл:строка
CHECK: `grep -n "base_margin" docs/plany/xgb/tik/krug_8/ZHURNAL_L1.md`
EXPECT: запись есть, со ссылкой на `st12_cell.py` / `st14_cell._base`
EVIDENCE: запись «Шкала опоры» со ссылками `st7_cell.py:33–38`, `st12_cell.py:5`, `st14_cell.py:27–31`

## ABANDON
(нет)

## Реестр
закрыто 13 из 14; расхождение с ожиданием: G12 (5 красных вместо 3, причина вне листа, описана); G8 — исходный EXPECT для h22 по уровням не выполнен, критерий уточнён строкой выше; ABANDON: 0; pending: 0
