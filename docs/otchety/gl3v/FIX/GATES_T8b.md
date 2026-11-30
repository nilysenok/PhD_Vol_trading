# GATES — Р7-T8b: тесты после заморозки FIX R8 (30.11.2026)

Владение: `tests/` (правка), этот файл, `docs/otchety/gl3v/FIX/RED_R8.md`. Код `models_v2/` не менялся. Параллельно автор Р7-W8 переводит потребителей на канал R8 и пишет `--write`.
Потоки `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Запреты листа учтены (нет `.env`, `test_locked/`, `data/fwd*`, данных ≥ 2026-03-02). Не коммитить.
Исходные красные (прогон 30.11, 10 failed): `test_gl3v_fix_r8.py` 7, `test_gl3v_fix_h_r4.py::test_every_version_has_decision_reference`, `test_gl3v_fixt_manifest.py::test_every_version_has_decision_reference_and_honest_status[1]`, `…::test_new_versions_of_release_are_not_marked_reproduced`.

Итог: закрыто 6 из 7 гейтов (G1–G5, G7); G6 закрыт как перепроверка (статус каждого красного записан), но два красных потребителя ждут Р7-W8 → отчёт «передача».

## Гейты

### G1 — каждый из 10 красных разобран: причина с цитатой, класс (а) тест / (б) код
- CHECK: раздел «Разбор исходных 10 красных» в `docs/otchety/gl3v/FIX/RED_R8.md`
- EXPECT: 10 из 10 с классом
- EVIDENCE: 10 из 10, класс (а) у всех (таблица № 1–10 с цитатами pytest); код-дефектов среди исходных нет

### G2 — маркеры «до заморозки R8» сняты: `NEEDS_R8`, `R8 = xfail(...)`, `@R8`, `@L8.NEEDS_R8`, `marks=L8.NEEDS_R8`
- CHECK: `grep -rn "NEEDS_R8\|@R8\|^R8 = " tests/`
- EXPECT: пусто
- EVIDENCE: вывод пуст (30.11 ~14:50)

### G3 — ожидания (а) читаются из манифеста R8, архива `6311809e` и реестра вердиктов; синтетический R8 строится от архива R7, а не от живого манифеста
- CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_fix_r8*.py tests/test_gl3v_fix_h*.py tests/test_gl3v_fixt*.py`
- EXPECT: 0 failed
- EVIDENCE: `128 passed` (30.11, после правок); повторный прогон тех же файлов вместе с `otd_real`, `def7_texts`: `2 failed, 122 passed` — два красных не из этих файлов (G6)

### G4 — новые мутанты: «статус по реестру вердиктов» — ссылка на реестр без строки с id; последняя строка «не воспроизведено» побеждает; объект в ссылке не тот; отображение «подтверждена» → «воспроизведено» (read_registry / registry_status) и мутанты отображения
- CHECK: тесты `test_gl3v_fix_r8.py` (имена с `registry`)
- EXPECT: passed, мутанты пойманы
- EVIDENCE: passed в составе G3 (`128 passed`); мутанты перечислены в `RED_R8.md`

### G5 — полный прогон `tests/test_gl3v_*.py` четырьмя частями (как `scripts/gl3v_check.sh`, без `-o`), красные разобраны
- CHECK: `python3 -m pytest -q -p no:cacheprovider <часть i из 4>` (`scratchpad/t8b/run_parts.py f3`, 517 с)
- EXPECT: перечень красных, у каждого класс (а) исправлено / (б) в `RED_R8.md` / «ждёт Р7-W8»
- EVIDENCE: части: `3 failed, 998 passed` / `1117 passed` / `3 failed, 1164 passed` / `1 failed, 1167 passed` — всего 4 446 passed, 7 failed. До правок — 91 красный. Красные 7: (б) № 1 — `t1s4_roles` ×2 + `fixv5b_cov101` ×1; (б) № 2 — `t4c4_h1k` ×2; «ждёт Р7-W8» № 3 — `otd_real::test_t2_cells_equal_sources`, `def7_texts::test_t2019_h5_hybrid_row…`. Остальные 84 исправлены в тестах (а)

### G6 — красные потребителей, которые чинит Р7-W8, перепроверены в конце
- CHECK: повторный прогон красных узлов (`otd_real`, `def7_texts`, `tab3_res`, `cov_*`, `pres_*`, `stat_*`, `svod_*`, `dx5_gen`)
- EXPECT: статус каждого в `RED_R8.md`
- EVIDENCE: на 15:00 красные `otd_real::test_t2_cells_equal_sources` (`SLOZHNOST_V2.csv` без `T1S5.h1.Z.K1E1`) и `def7_texts::…t2019_h5…` (`T2019`/`TAB_ITOG_3.5` ещё с «C7 ANC»); остальные потребители зелёные. Статусы — раздел № 3 `RED_R8.md`

### G7 — тесты не пишут в боевые каталоги и реестр
- CHECK: `shasum -a 256 -c scratchpad/t8b/sha_before.txt` (31 файл `FIX/*.json`, `FIX/*.csv`, `FIX/arhiv/*`, `VERIFY_STATUS_ITOG.csv`, `REESTR.csv`)
- EXPECT: равны (изменения чужих листов — отдельно названы)
- EVIDENCE: 31 из 32 `OK`; расходится только `REESTR.csv` — запись чужого листа C9 (`T4C9*`, последняя строка 14:00:13, до прогонов листа); автоиспользуемая проверка в `test_gl3v_fix_r8.py` зелёная
