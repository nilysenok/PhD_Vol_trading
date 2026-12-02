# Лист Л3 — отчёт тестировщика (записан дирижёром из ответа агента: инструмент записи агента отклонил файл), 02.12.2026

Закрыто 7 из 7 (`GATES_L3.md`). Не коммитил.

## Сделано
- `tests/test_gl3v_r13k_harj.py::test_h22_untouched_and_overlay_known_answer` — simple/rec HAR-J по `SIMPLE` (R9 h1, S1 h5); добавлено утверждение Ж-332: C1 h5 — `extra:минимальная…`, rec «нет».
- `tests/test_gl3v_r13_otd.py` — тест источников рядов: R9 h1 и S1 h5; мутант «версия не найдена» снимает S1, ждёт отказ с именем S1.
- Обход № 152: `import models_v2.s14  # noqa: F401  № 152 …` выше прочих импортов в 11 файлах: m7_nn, m7t_daily, m7t_defects, m7t_frz, m7t_n_a5, m7t_nn, m7z_mut, nn3_fit, nn3_report, proc_r_sber, r3t_cli_zapusk.
- Новый `tests/test_gl3v_omp152.py`: дочерний процесс (lightgbm / xgboost / оба → тестовый модуль с обходом → `m7.nn.train_one`); мутант «без обхода»; сканер всех `tests/test_gl3v_*.py`; мутант «строка удалена / ниже импорта».

## Проверено
- G1: `3 passed in 2.25s`. G2: `56 passed`. G3 (воспроизведение A после правки): rc 0, `6 passed, 1529 deselected`. G4/G5: `6 passed, 1 skipped`. G6: `git diff --stat e22f95fd3 -- models_v2 scripts` пуст. G7: 11 файлов зелёные по отдельности (m7z_mut — 7 passed + 1 xfailed).
- Перепроверка дирижёром 02.12 13:5x: G1 `3 passed`, G3 rc 0 `6 passed, 1529 deselected`, G4 `6 passed, 1 skipped`, G6 пуст.

## Отступления и оговорки
- Мутант «без обхода» в одиночном дочернем процессе на этой машине не падает (rc 0) → `skip` «наблюдение» (как `tests/test_v2_v7_fin2_omp.py`). Падение воспроизводится только при сборе файлов части 2; там обход доказан G3.
- Обход не поставлен в m7_report, m7_gjr, m7z_gjrd, gjr3_sym, m7_sha_iso (не доходят до torch), m7z_freeze, m7t_real, svod_fixstatus (torch только в дочерних процессах).
- Сканер текстовый: ищет `from models_v2.gl3v.m7[z] import …nn…` и `torch`; иной способ импорта torch-модуля он не увидит.

## Требует решения
- `models_v2/gl3v/otd/harj.build` выдаёт для UPR11 две строки (R9 h1, S1 h5); строки C1 h5 (extra «минимальная, коэффициенты фиксированы», Ж-332) в таблице отчёта нет, хотя в `FIX_R4_SPEC.csv` она есть.
