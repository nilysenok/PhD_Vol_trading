# GATES — лист Р4-TAB3 (таблицы главы 3, RMSE/MAE, блоки В и Е; 28.11.2026)

Написаны до первой правки кода (до `models_v2/gl3v/tab3/`). `EVIDENCE` — вывод команд 28.11.2026, 12:2x по часам Мака.

## G1. Спецификация RMSE/MAE до счёта
CHECK: `ls docs/otchety/gl3v/TAB/MET_SPEC.md`; файл создан раньше `models_v2/gl3v/tab3/`.
EXPECT: формулы, единицы (RV, ×10⁴, не ln RV), порядок агрегации (пул строк и по бумагам), правило зёрен — со ссылками на первоисточник.
EVIDENCE: файл есть; формула установлена по пересчёту A1 и сверена на сохранённых рядах (HAR-J h1 57,0205 / 3,9909 против печати 57,02 / 3,99). ЗАКРЫТ.

## G2. Известный ответ RMSE/MAE и мутанты
CHECK: `python3 -W ignore -m pytest tests/test_gl3v_tab3_metr.py tests/test_gl3v_tab3_snap.py -q`
EXPECT: синтетика с ручным ответом (RMSE, MAE; зёрна — среднее потерь); мутанты «RMSE по ln RV», «разные ключи у моделей», «число вписано в генератор» ловятся.
EVIDENCE: «14 passed». Мутанты: `test_mutation_rmse_on_ln_rv_is_caught`, `test_common_keys_and_mutation_different_keys`, `test_one_version_for_all_metrics_is_checked`, `test_mutation_number_typed_into_generator_is_caught`, `test_mutation_different_value_key_mismatch_in_rv_is_refused`. ЗАКРЫТ.

## G3. 63 значения на общих ключах, одна версия на все метрики
CHECK: `python3 -W ignore -m models_v2.gl3v.tab3 --check`; `TAB/TAB_ITOG_3.8_63.csv` — 63 строки; тест `test_63_values_one_version_per_model_h`.
EXPECT: 63 строки, число ключей одно на h, версия не зависит от метрики.
EVIDENCE: «OK: выходы совпали с пересборкой по снимку»; 63 строки данных (64 с шапкой), общих ключей 39 236 на каждом h; **60 посчитано, 3 «ждёт»** (гибрид h = 1, метрики QLIKE/RMSE/MAE — нет ряда Р4-T4C4a). ЗАКРЫТ ЧАСТИЧНО (60 из 63).

## G4. Таблицы 3.1–3.9
CHECK: `ls docs/otchety/gl3v/TAB/TAB_ITOG_3.*.md`; столбцы оригинал / воспроизведённый / исправленный / итоговый / источник / агрегация / n / статус / объяснение.
EXPECT: 9 пар файлов; тест 2019 и М17 full подписаны раздельно; шапка теста 2019 содержит толкование (58).
EVIDENCE: 9 пар `.md`/`.csv` созданы (3.9 = таблица docx 3.3, «девятая» по аудиту A1; нумерация блока → docx — в шапке каждой). Гибридные ячейки теста 2019 — «ждёт цикл 4». ЗАКРЫТ ЧАСТИЧНО (гибрид).

## G5. Снимок FIX и `--check` по снимку (класс № 178)
CHECK: `--write` сохраняет `TAB/TAB3_SNAPSHOT.json`; тест `test_check_does_not_read_live_fix_manifests`.
EXPECT: `--check` не читает живой FIX; красный только при изменении входного файла (сообщение называет файл).
EVIDENCE: тест проходит (перехват `Path.read_text/read_bytes`: `FIX_h*.json` не читаются, `snap.build` не вызывается); `test_verify_names_changed_input` проходит. ЗАКРЫТ. Оговорка: изменение любого входа-таблицы (T2019.csv, DM_TEKUSHCHIE.csv и др.) после `--write` краснит `--check` — это сигнал «перезапусти --write».

## G6. Блоки В (В1–В12) и Е (Е1–Е10)
CHECK: `TAB/TAB_ITOG_BLOCKS.md`.
EXPECT: 22 блока: таблица или строка «нет ряда / нужен расчёт» с причиной.
EVIDENCE: файл создан; посчитаны В1 (ссылка на 3.5), В2–В8, В11, В12, Е1–Е9; **не сделаны: В9 (режимы волатильности — определение не объявлено), В10 (циклы), Е10 (окно обучения — нет рядов)** — помечены. Е6–Е8 — «диагностика». ЗАКРЫТ ЧАСТИЧНО (19 из 22).

## G7. Гибрид (47), (60)
CHECK: `grep -c "ждёт" TAB/TAB_ITOG_3.8_63.csv`; `ls docs/otchety/gl3v/T4/C4/H1_FIX_KEYS.md`.
EXPECT: h1 — «ждёт» либо ряд Р4-T4C4a; h5, h22 — «резерв = …».
EVIDENCE: файла `H1_FIX_KEYS.md` нет → h = 1 «ждёт»; h5 — резерв = HAR-C T1-C3B-HARC-F (KL1), h22 — резерв = HAR-J T1-FULL-FINAL (KL0). После готовности ряда — `--write`. ОТКРЫТ ПО ЗАВИСИМОСТИ (Р4-T4C4a).

## G8. Границы и запреты
CHECK: тест `test_reader_refuses_rows_after_2025`; `grep -n "2026" models_v2/gl3v/tab3/*.py`.
EXPECT: ни одной строки с датой прогноза ≥ 2026 в расчёте; `.env`, `test_locked/`, `data/fwd*` не читаются.
EVIDENCE: тест проходит; в коде «2026» — только комментарии и подпись строки «2026*». Чтение — фильтр `date ≤ 2025-12-31` при чтении parquet. ЗАКРЫТ.
