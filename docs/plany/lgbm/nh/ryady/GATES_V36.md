# GATES — В36-PAKET: пакет и записка гибриду под базовую h22 с сигналом (гейты записаны 22:37 MSK по `date`, до первой правки; EVIDENCE — 22:41)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Копия прежних сумм до работы: `scratchpad/paket/SUMS_before.txt` (58 строк, все OK в 22:37).

## G1 — прежние 58 файлов данных не изменились
CHECK: `cd data/regen/gl3v_lgbm/nh/ryady && shasum -a 256 -c <(head -58 …/scratchpad/paket/SUMS_before.txt)`; `head -58 SHA256SUMS.txt | cmp - SUMS_before.txt`
EXPECT: 58 строк OK, 0 неудач; первые 58 строк нового `SHA256SUMS.txt` равны копии до работы
EVIDENCE: закрыт (22:40). 58 OK, неудач 0; `cmp` — без различий (CMP_SAME). Тест `test_old_58_sums_unchanged_and_new_appended_after` (sha первых 58 строк = 07b22d74…).

## G2 — ряд и потери h5 теста 2019 с дообучением (`H5-T3.P.A`) собраны: 6 новых файлов, только строки 2019 года
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry --t19a`
EXPECT: М17 из файла потерь = 0,377300 до шести знаков (иначе стоп); строк 4284, зёрен 12852; даты не позже 2019-12-30
EVIDENCE: закрыт (22:39). `новых файлов данных: 6; строк 4284, зёрен 12852; М17 0.377300316`; тест `test_t19a_files_2019_only_seed_loss_and_json_number` passed (в том числе |М17 − `T19R_P.json` m17_t19_G| < 1e-9).

## G3 — файл-указатель `BAZOVYE.csv` и `BAZOVYE.md`
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nhry.py -k bazov -q` и `python3 -m models_v2.gl3v.lgbm_nhry --check`
EXPECT: базовая h22 — `…_h22k1`; без сигнала — сравнение; h5 т2019 основное `N+O` 0,371057, рядом `H5-T3.P.A` 0,377300; файлы существуют; М17 строки = числу из файла потерь
EVIDENCE: закрыт (22:40). Тесты bazovye passed (в 25 passed); `--check`: `ок базовая full_h22k1 … А 0.823033 Б 0.826227`, `ок сравнение full_h22 … 0.848841 / 0.851982`, `ок базовая T2019_h5 0.371057`, `ок сравнение T2019_h5A 0.377300`.

## G4 — README и записка: первым разделом «Базовые версии»; пятое открытие, правило после просмотра; строки сравнения с оговорками
CHECK: `grep -n "пятое открытие" README.md ZAPISKA_GIBRIDU.md` и тесты `test_readme_and_zapiska_open_with_base_versions_and_say_fifth_opening`, `test_docs_tables_not_wider_than_60`
EXPECT: обе строки найдены; таблицы ≤ 60 знаков; запас 0,14 %, Б 0,851982, 0,8894 — в сравнении
EVIDENCE: закрыт (22:40). README.md:36 и ZAPISKA_GIBRIDU.md:30 найдены; оба теста passed.

## G5 — суммы дописаны (после прежних 58), число файлов данных 64
CHECK: `wc -l SHA256SUMS.txt`; `shasum -a 256 -c` из каталога данных
EXPECT: 64 строки, все OK
EVIDENCE: закрыт (22:40). 64 строки; `shasum -c`: 64 OK.

## G6 — тесты пакета зелёные, существующие не ослаблены; мутант «базовой названа версия без сигнала» ловится
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nhry.py -q`; `python3 -m models_v2.gl3v.lgbm_nhry --check`
EXPECT: все passed; сверка ворот ок
EVIDENCE: закрыт (22:40). `25 passed` (было 19); `--check` rc 0. В `test_sha256sums_match_files` счёт строк увеличен на 6 новых файлов (строже, не слабее); `BAZOVYE.md` добавлен в проверку ширины. Мутант: `test_bazovye_validate_accepts_decision_and_mutant_h22_without_signal_is_caught`.

## G7 — границы: обучений нет; `--t19/--full/--run` не запускались; строки позже 2026-02-03 и отложенная выборка не читались; запись только в пути владения; не коммитить
CHECK: `git status --short`
EXPECT: мои изменения только в `models_v2/gl3v/lgbm_nhry/`, `tests/test_gl3v_lgbm_nhry.py`, `docs/plany/lgbm/nh/ryady/`, `data/regen/gl3v_lgbm/nh/ryady/`
EVIDENCE: закрыт (22:40). Мои пути: `lgbm_nhry/{__main__,build,texts,zapiska,bazovye,t19a}.py`, тест, `nh/ryady/{README,ZAPISKA_GIBRIDU,SHA256SUMS,BAZOVYE.*,GATES_V36}`, 6 новых файлов данных. `ZHURNAL.md`, `nh/prilozhenie/`, `lgbm_nhpr/`, `V36.md`, `BLOK_…` — чужие. Не коммитил. `--build` не запускался (он бы перезаписал данные).
