# Карта входов для четырёх работ по XGBoost (разведка, 04.12.2026)

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, ветка `gl3-v-xgb`. Только чтение; ничего не считалось и не обучалось. Данные после 31.12.2025, `data/fwd*`, `data/fwd2`, `data/dre_fwd`, `.env`, `test_locked/` не открывались. «Найдено» — видел сам, путь указан; «не найдено» — не видел.

## 0. Главная оговорка: рядов нет в этой копии

`.parquet` исключены через `.git/info/exclude`; в рабочем дереве `data/regen/gl3v/` отсутствует (проверено: `ls data/regen/gl3v/LEST` — «No such file or directory»). Значит: любые команды, читающие ряды (`stat.series.read_frame`, `lest_xg5.run --dev/--full/--check`, тесты на реальных рядах), в этой копии не дадут результата. Ряды лежат только в основной копии (туда по запрету не смотрел). Что потребуется от дирижёра: либо связать/скопировать `data/regen/gl3v/` в эту копию, либо читать числа только из манифестов и отчётов (они в git). Не найдено: способ получить ряды в этой копии, разрешённый заданием.

Печатный ряд диссертации `moex_volatility/results/final/data/predictions_walkforward/xgboost_h{1,5,22}_annual.parquet` — тоже parquet; в этой копии его существование как файла не подтверждено, подтверждена лишь ссылка из `common/m17_series.py` (WF-путь).

## A. Ряды версий XGBoost (манифест FIX R14, коммит заморозки `9010324d…`)

Манифесты: `docs/otchety/gl3v/FIX/FIX_h1.json`, `FIX_h5.json`, `FIX_h22.json`. Верхние ключи: `code, commit, h, hybrid, release, v, versions`. Поля версии: `series_id, role, kl, team, model, code_sha, code_group, hp, n_inputs, series (sha рядов), files_by_window (dev/full: список по зёрнам, внутри — файлы), m17_dev, m17_full_raw, m17_full_cal, d1_dev, d1_full, numbers_source, problems, recommended, r4 (decision), verify`.

| h | версия | роль | КЛ | М17 dev | М17 full | файлы рядов (все в `data/regen/gl3v/`) |
|---|---|---|---|---|---|---|
| 1 | `T2S5.S1` | exact | KL1 | 0,2792 | 0,3695 | `T2/T2S5.S1_h1_dev_s42.parquet` + `T2/T2S5.S1_h1_add_s42.parquet` (зерно 42 одно) |
| 1 | `UPR8.XG1.I120` | simple | KL1 | 0,2794 | 0,3686 | `UPR8/UPR8.XG1.I120_{dev,add}_s{42,43,44}.parquet` |
| 5 | `T2S2.D1` | exact | KL1 | 0,3774 | 0,6239 | `U/T2S2/D1_h5_s{42,43,44}.parquet` (ключ `series` манифеста: один файл на зерно; `files_by_window` у этой версии не найдено) |
| 5 | `UPR8.XG5.I5` | simple | KL1 | 0,3791 | 0,6230 | `UPR8/UPR8.XG5.I5_{dev,add}_s{42,43,44}.parquet` |
| 5 | `T2S5.K2` | extra (прежняя простая) | KL1 | 0,3789 | 0,6258 | `T2/T2S5.K2_h5_{dev,add}_s{42,43,44}.parquet` |
| 5 | `T2U.Kv.r2` | extra (прежняя точная) | KL1 | 0,3802 | 0,6321 | не выводил |
| 22 | `T2S4.Kc` | exact | KL0 | 0,5349 | 1,0532 | `U/T2S4/Kc_h22_s42.parquet` (зерно 42 одно, `series` манифеста) |
| 22 | `UPR8.XG22.L6` | simple | KL0 | 0,5366 | 1,0550 | `UPR8/UPR8.XG22.L6_{dev,add}_s{42,43,44}.parquet` |
| 22 | `T2S2.K3`, `T2U.Kv` | extra | KL0 | 0,5358 / 0,5522 | 1,0494 / 1,0750 | не выводил |

- Схема файла ряда (по `lest_xg5/series.py:51–52`, `t2/store`): колонки `date, ticker, step, y, F0, F, trees, seed, rv_m0` (ряды листов T2/LEST). Схема рядов UPR8 — не читал, не найдено.
- Окно: `dev` — файл `*_dev_*`; `full` — dev + `*_add_*` (2022–2025). Манифест связывает версию с окном через `files_by_window[window]` = список по зёрнам, каждый элемент — список файлов окна.
- LAD.XG5.XL6.К1 / К0 — в манифесте FIX не найдено (не выпущена); пути рядов по `lest_xg5/spec.py:19,89`: `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_{dev,add}_s{42,43,44}.parquet`; К0 и К1 — один и тот же файл ряда, различаются только КЛ (`KL_OF = {К0: KL0, К1: KL1}`, `spec.py:25`).
- Как собирается итоговый ряд: потери зёрен усредняются, а не прогнозы и не первое зерно (толкование (61), классы № 221/222; `stat/series.py` — функции `version_frames(v, window)`, `calibrate_raw`). КЛ1 применяется `stat/series.calibrate_raw` через `kal.calc.calibrate` по закрытым парам (t⁺ ≤ d); у версий с КЛ0 калибровки нет. Для LAD: `lest_xg5/frames.py::final(step, variant, window)` = `t2s4.sel.raw_frames(files, h)` → `t2s4.sel.final_frames(raw, KL_OF[variant], id, h)`.
- Функции чтения (`models_v2/gl3v/stat/series.py`, 167 строк): `read_frame`, `read_frames`, `fix_versions`, `find_version(h, series_id, kl)`, `version_files`, `calibrate_raw`, `version_frames(v, window)`, `current(key, h)`; `LAST = 2025`; строки позже 2025 не материализуются.
- Окно: dev = по дате цели t⁺ ≤ 31.12.2021 (`common/m17_extra.strict`); full = даты прогноза 2017–2025, в окно входят 85 пар (последние 5 дат 2025 × 17) с целью в январе–феврале 2026 (толкование (60), `TAB_ITOG_3.6.md` шапка).

## B. HAR-J точная и простая; функция DM

- Точная/простая HAR-J, R14 (`OTCHET_R14.md` стр. 341–375; `TAB_ITOG_3.6.md`): h1 точная `T1-FULL-FINAL` (KL1, М17 full 0,3747), простая `UPR11.HJ1.R9` (KL0, 0,3714); h5 точная `T1c10.E1` (KL1, 0,6360), простая `UPR11.HJ5.S1` (KL0, 0,6357), минимальная `UPR11.HJ5.C1` (не рекомендованная); h22 — HAR-J 0,8989 (точная = версия по манифесту FIX_h22). Ряды простых: `data/regen/gl3v/UPR11/UPR11.<клетка>.<шаг>.{dev,full}.parquet` (один файл на окно; `common/fix_h_s14.py`, `fix_h_s15.py`).
- DM: `models_v2/gl3v/stat/core.py` — `pair_losses(series_a, series_b, h, window)`, `require_years`, `d_series`, `nw_lrv`, `hln_factor`, `dm_from_d`, `dm_m17(series_a, series_b, h, window, L)`. Определение (толкование (45)): D_t = Σ_i (b − a)/(17·n_i), Ньюи–Уэст, ядро Бартлетта, `lag = h − 1 + ceil(4(T/100)^(2/9))`, поправка HLN, односторонний p, Стьюдент с T−1 степенью свободы. Бутстрап: `stat/boot.py` — `SEED = 2811`, `B_MAIN = 9999`, `B_NI = 2000`, стационарный (Политис–Романо), средний блок max(22, 2h); `boot_m17`, `ni_upper`.
- Образец вызова пары: `models_v2/gl3v/upr8/evalr.py` стр. 60–140 (`compare_full`: `pair_losses` → `require_years` → `dm_m17`); вызов против HAR-J — `stat/final_rows.py` (не читал целиком).
- Критерий «(42)»: потеря ≤ 0,5 %, верхняя граница 90 % ≤ 1,0 %.

## C. Исходная спецификация диссертации и печатный ряд

- Таблица гиперпараметров: в проекте «таблица 2.8» = docx-таблица 2.6 (нумерация — `DISS/ISHODNYE.md`). CSV: `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv` (165 строк; `h, model, series_id, role, recommended, parameter, original_range, search_range, actual, actual_source, docx_number`), текст — `TAB/CH2/CH2_TABLES.md` стр. 189; диапазоны docx — `DISS/ISHODNYE.csv/.md`. Построитель: `models_v2/gl3v/t2tab/build.py`, `GL2/scripts/lib.py`; тесты `tests/test_gl3v_r14i_tab28.py`. Значения ячеек «в таблицу не перенесено; см. метаданные ряда» у восьми версий (толкование (148) а) — перенос чисел отложен.
- Исходные точки гиперпараметров: `moex_volatility/models/xgboost/params_h{1,5,22}.json`. 234 входа: `config.json` (`split234` в `t2s5/calc.py:44`, 4 группы OWN 23, IDX 99, GLOBAL 80, MACRO 32). Спецификация X0 (234 входа, расширяющееся окно, ранняя остановка patience 50, без калибровки): `T2/C1_CARD.md` §1.1; ворота X0 — `models_v2/gl3v/t2/run_x0.py`.
- Печать 0,400 / 0,956 / 1,127 воспроизводится рядом `xgb_pr` (печатный `xgboost_h*_annual.parquet`): D1 = 0,4002 / 0,9555 / 1,1274 (`TAB_ITOG_3.6.md` стр. 16–18; `M17/M17.md` §2.1). Это D1 (среднее годовых пул-QLIKE), не М17; М17 того же ряда — 0,3699–0,3695 для h1 и т. д. (`TAB_ITOG_3.6.md`, столбец «исправленный/итоговый»). Совпадение гиперпараметров печатного ряда с таблицей 2.8 — не проверял (нужны `params_h*.json`, их значения читал, сверку «ячейка за ячейкой» не делал): не найдено.
- `T2-FULL` — спецификация цикла 1 T2 (`T2/C1/C1_FULL.md`, `models_v2/gl3v/t2/full.py`), не исходная.
- Готовые ряды full 2017–2025: у версий из §A есть (файлы `*_add_*`), у печатного — есть (в exclude). Считать заново нужно только то, чего нет в манифесте (например, что-то помимо XL6 — не нужно).

## D. Источники утверждений по h22

Цитаты дословно (проверено по файлам):
- «XGBoost h22: `Kc` остаётся, запас 4,3 % держится на 2022 (бутстрап: в 38 % выборок ≥ 1,100). ES-потолок 80 — только новой регистрацией…» — `docs/resheniya/tolkovaniya.md:1446` (контекст: «Самостоятельные», строка 1445 — LightGBM C12).
- «XGBoost T2, h = 22: 1,0755 ≤ 1,100. Без HYDR — 1,1031, то есть выше цели. Зерно 43 само по себе — 1,1063 … Без выходных — 1,0959» — `docs/cikly/k2_n1.md:80–82` (и :151). Скрипты: `$S/target_robust.py`, `loto_who.py`, `weekend.py` (путь `$S` не найден).
- Метод бутстрапа: `docs/otchety/gl3v/T2/S6/S6_DX.md` (DX6), `models_v2/gl3v/t2s6/dx.py` (`boot_m17`, `B_BOOT = 2000`); общий — `stat/boot.py` (seed 2811). Прочее: `T2/S7/S7_CARD.md:8`, `docs/plany/chasti/XGB/CHAST.md:91,111,125`, `T2/HYDR/HYDR.md`, `T2/USTOJCH/USTOJCH.md(+csv)`, `COVERAGE/TSELI_12.md:24`, `docs/plany/2026-12-03_plan_9_konfiguracij.md:241`.
- Важно: «38 %» и «1,0755 / 1,103» относятся к `T2S4.Kc` / T2-FULL / `T2U.Kv` (h22), а не к `UPR8.XG22.L6`. Готового анализа устойчивости для `UPR8.XG22.L6` не найдено. Для L6 есть: `UPR8/decisions_XG22.json` (ключи `base, full, steps, winner…`; full: М17 кандидат 1,0550 против опоры 1,0533, потеря +0,156 %, `dm_p1` 0,9993; кризисы 2020-02…04 +0,103 %, 2022-02…03 +0,172 %; add-часть +0,106 %, `dm_p1` 0,946), `UPR8/UPR8.md` стр. 87–96.
- Шаблон карточки устойчивости: `docs/plany/ustojchivost_HJ22/KARTOCHKA.md`.

## E. Посчитанные промежуточные версии XGBoost h5

Лестница LAD.XG5 (`docs/plany/lestnicy/XG5/rezultat/STUPENI.csv`, `REZULTAT.md`, `RESHENIE.csv`, `ITOG_V2.md`). Критерий В2 (≥14 из 17 бумаг, ≥4 из 5 лет, кризис ≤ 1,0 %, ворота full ≤ 0,97 × цель), решение — `RESHENIE.csv`: выбрана `LAD.XG5.XL6.К1` (М17 dev 0,3793, full 0,6228, запас к цели 33,0 %).

| id | входов | потолок L | E (оценок dev) | переоб., лет | зёрен | М17 dev | М17 full |
|---|---|---|---|---|---|---|---|
| XL1.К0 / К1 (контроль, 1 вход) | 1 | 400 | 3 | 2 | 1 | 0,3987 / 0,3904 | нет |
| XL2.К0 / К1 (контроль, 3 входа) | 3 | 400 | 3 | 2 | 1 | 0,3957 / 0,3788 | нет |
| XL3.К0 / К1 | 4 | 200 | 3 | 2 | 1 | 0,4037 / 0,3835 | 0,7600 / 0,6364 |
| XL4.К0 / К1 | 4 | 400 | 3 | 2 | 1 | 0,3982 / 0,3795 | 0,7340 / 0,6177 |
| XL5.К0 / К1 | 4 | 400 | 9 | 2 | 3 | 0,3981 / 0,3803 | 0,7337 / 0,6177 |
| XL6.К0 / К1 | 4 | 400 | 15 | 1 | 3 | 0,4047 / 0,3793 | 0,7430 / 0,6228 |
| I4.К0 (LAD) / К1 (UPR8.XG5.I4) | 4 | 400 | 30 | 1 | 3 | 0,4059 / 0,3793 | нет |
| I5.К0 (LAD) / К1 (UPR8.XG5.I5) | 5 | 400 | 30 | 1 | 3 | 0,4078 / 0,3791 | 0,7450 / 0,6230 |

Отличия: входы `rv_d0, rv_w0, rv_m0, jump` (F4); XL3 — 100 деревьев без ES, XL4 — ES потолок 200, XL5 — +3 зерна, XL6 — переобучение раз в год (`lest_xg5/spec.py:STEPS`, `Cfg(h=5, cols, depth=1, cap, fixed, refit, hp="h0", seeds)`). B1 (справочно) — XL3.К0, B3 (справочно) — XL4.К1 (`RESHENIE.csv`). Full-ряды есть у XL3–XL6, I5; у XL1, XL2 нет (контроль); у I4 add — «наш» (`compute_i4_add`, `frames.files`).

Цепочка T2 (`T2/C1/C1_DEV.md`, h5): X0b 0,4929 → X1a 0,4993 → X2a 0,4980 → X4a(r2) 0,4364 → X6b(r2) 0,3931 (шкала О, D1 dev; не М17). Ряды T2S2.D1 0,3774 и T2S5.K2 0,3789 — М17 dev из манифеста (§A).

## F. Инструменты

- М17: `models_v2/gl3v/common/m17.py` (180 строк; отказ при < 17 бумаг), `common/evalq.py` (`qlike`, `align`, `by_year`, `d1`, `d2`, `y2026`, `by_ticker`), `common/m17_table.py` (`WINDOWS`, `TOL_EQ = 1e-9`), `common/m17_series.py` (список рядов, пути `data/regen/gl3v`, WF), `common/m17_extra.py` (`strict_keys`, `strict`), `kal/evalu.py::window`. Окно dev — по дате цели t⁺ (`strict`); full — по году даты прогноза.
- Реестр: `common/reestr.py`; `docs/otchety/gl3v/REESTR.csv`; поля `kind, id, team, cycle, scope, h, code_sha, params_sha, time, qlike_dev, note`; `kind` = `reg` (до счёта) / `res`; запись под `fcntl`-замком, только добавление, поиск по id. Журнал запусков: `common/zapusk.py` → `docs/otchety/gl3v/ZAPUSKI.csv` (поля `task_id, pid, started_at, git_rev, dirty, model, h, resources, status, out_path, rc, ended_at, cmd`; команды `start`, `status`, `--check`), запуск: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task ID --model M --h H --threads N --out PATH -- <команда>`.
- `models_v2/gl3v/lest_xg5/` (`spec.py, series.py, frames.py, decide.py, report.py, run.py`, 866 строк): CLI `python3 -W ignore -m models_v2.gl3v.lest_xg5.run --control | --register | --dev | --full | --table | --check` (потоки задаёт вызывающий: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`). 14 id регистрации `LAD.XG5.<шаг>.<вариант>`.
- Тесты: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_xg5_decide.py tests/test_gl3v_lest_xg5_popravka.py tests/test_gl3v_lest_xg5_report.py tests/test_gl3v_lest_xg5_series.py tests/test_gl3v_lest_xg5_spec.py` — 55 тестов собираются за 1,76 с (`--collect-only`, видел сам); прогон не запускал. Прежняя запись `GATES_R.md`: 46 passed за 3,46 с. Важно: маску `tests/test_gl3v_lest_xg5_*.py` хук v23 отклоняет, потому что pytest «соберёт `fastbt/tests/test_core.py`» (читает 2022+) — файлы указывать явно или `--ignore=fastbt/tests/test_core.py`. Часть тестов читает реальные ряды и в этой копии упадёт (§0).
- Окружение: `/Library/Developer/CommandLineTools/usr/bin/python3` (Python 3.9.6, `python` не найден — только `python3`); `python3 env/check_env.py` — все 11 пакетов OK (xgboost 2.1.4, pandas 2.3.3, numpy 2.0.2, lightgbm 4.6.0 и др.); `python3 -c "import xgboost, pandas"` — работает.

## G. Что нужно, чтобы «заморозить» версию (по коду, выпуск не делался)

Источник: `common/fix_h.py` (docstring, функции `plan`, `freeze(h, rev)`, `check(h)`), `common/fix_h_src.py`, `fix_h_ver.py`, `fix_h_num.py`, `fix_h_r4`, наложения `fix_h_s12…s15`, `docs/otchety/gl3v/FIX/FIX_R14_PLAN.md`.

Поля манифеста версии (`FIX_h<h>.json`, `versions[]`): `series_id`, `role` (exact / simple / extra:…), `recommended`, `kl` (KL0/KL1), `team`, `model`, `h`, `code_sha` и `code_group` (sha замыкания импортов, как `m7z/frz.py`), `series` {путь: sha256} и `files_by_window` (по файлу/зерну на окно, № 223 а), числа `m17_dev, m17_full_raw, m17_full_cal (или m17_full), d1_dev, d1_full` и `numbers_source`, `hp` (из служебного файла ряда), `n_inputs`, `r4.decision` (формулировка решения), `verify` (ссылки на независимые проверки), `problems`.

Шаги для XL6·К1 (подготовка без выпуска):
1. Ряды `LEST.XG5.XL6_{dev,add}_s{42,43,44}.parquet` посчитаны, регистрации `LAD.XG5.XL6.К0/К1` в `REESTR.csv` (`reg` до `res`) — по `RESHENIE.csv` сделано; в этой копии проверить нельзя (§0).
2. Строка в `FIX/FIX_R4_SPEC.csv` (`h, team, model, role, series_id, kl, rec, source, decision`) — через наложение по образцу `fix_h_s15.py`: `FIX/FIX_R<N>_SPEC.csv` (`patch` — сменить роль/рекомендацию найденной строки, `new` — добавить версию) и функция `overlay`/`merge` (`fix_h_s12.apply_overlay, merge_overlay`). Сейчас у h5 XGBoost: exact `T2S2.D1`, simple (рекомендованная) `UPR8.XG5.I5` (`FIX_R4_SPEC.csv:40`). Какую роль дать XL6·К1 — решение дирижёра/владельца; не найдено.
3. Числа версии: в `KAL/KAL_OSN.csv` (строка с КЛ) либо `FIX_READY.md` команды (`T2/FIX/FIX_READY.md`) — `fix_h.numbers` берёт из KAL_OSN, иначе из FIX_READY со сверкой пересчётом из рядов (`fix_h_num.mismatches`). Нужна строка XL6·К1 с М17 dev 0,3793 / full 0,6228 и D1.
4. Независимая проверка: строка с id версии в `docs/otchety/gl3v/VERIFY_STATUS_ITOG.csv` (колонки `объект, вердикт, sha256, время, примечание`; для версий — «воспроизведено» или «воспроизведено с замечаниями», последняя строка по id главнее, `fix_h_ver.registry_status`) и файл `VERIFY_*.md`; без этого `fix_h` отказывает («у рекомендованной нет проверки»).
5. Метаданные/критерий принятия (42) и ворота full: карточка и `decisions`-файл (для UPR11 — `decisions_<клетка>.json` + `S1_FULL.md`; для LAD — `rezultat/RESHENIE.csv`, `REZULTAT.md`, `MANIFEST.json`, `lest_xg5.run --check`).
6. Проверки до выпуска: `python3 -W ignore -m models_v2.gl3v.common.fix_h --plan 5` (должно быть «Готово к заморозке: да»), затем `--freeze 5 REV` пишет дирижёр (манифест не перезаписывается; прежний — в `FIX/arhiv/`), `--check 5`, полный `zsh scripts/gl3v_check.sh` (R14: 6 701 passed, 177 проверок). Тесты, зависящие от живого FIX, и закрытые отчёты — класс № 178/215/222: заранее проверить, что они читают архивный снимок.
- Не найдено: готовый скрипт «FIX_R15» и `FIX_READY.md` для лестниц LAD (в `docs/otchety/gl3v/T2/FIX/` не смотрел); как именно в манифест попадёт блок `hp` версий LAD (по `fix_h_hp`, `hp из служебного файла ряда`) — не проверял.

## Что не найдено / открыто

1. Рядов `data/regen/gl3v/**` в этой копии нет (§0).
2. Роль и id XL6·К1 в FIX, `FIX_READY` для LAD, схема рядов UPR8 — не найдено.
3. Анализ устойчивости `UPR8.XG22.L6` — не найдено (есть только для `T2S4.Kc`/T2-FULL).
4. Сверка гиперпараметров печатного ряда с таблицей 2.8 по ячейкам — не делалась.
5. `docs/plany/lestnicy/XG5/LESTNICA.md` (307 строк) целиком не читал.
