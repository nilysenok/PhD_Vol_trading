# GATES — лист E3 (узлы Z1–Z7: K1, K2/K3, склад, X_w5, e_d, z 2026, cfg8, X1), kodir-1, 20.11.2026

Спецификация: `DRE/SPEC_E2_E4.md` разд. 2–7 (лист E3, контракт К4, `"v": "dre2-nodes-1"`). Владение: `models_v2/s19/dre2_nodes.py`, `dre2_nodes_chk.py`, этот файл. Скрипты проверки — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/e3/` (`python3 -W ignore <скрипт>`); код — `python3 -W ignore -m models_v2.s19.dre2_nodes --check-arx`. Цены дней > 2026-11-10 не читаются (замок r3 не стоит); боевые `data/dre_fwd/nodes/*` не создаются, пробы записи — во временном каталоге.
Метки: [ARX] сверка продления с сохранёнными рядами; [PIT] обрезка по d 18:40; [OTK] отказ до записи; [CHK] `--check` только читает.
Сохранённые ряды: `data/fwd/models/{k1,k23,cfg8}.parquet` + `new/*`, `data/regen/harj_deep/E1/x1.parquet` + `new/x1.parquet`, `store.npz`, `X_w5.npz`, `state_es.parquet`, `z_tcn2026_s*.npz` (архив ≤ 2026-02-27).
Отступления от спецификации — в конце файла.

## G1 [ARX] K1
CHECK: `--check-arx` (строка «k1»)
EXPECT: `nodes_at(2026-11-10).k1` на строках target_date ≤ 2026-11-10 = `k1.parquet` + `new/k1.parquet` побитно (все колонки и dtype); строка выпуска (d = 2026-11-10, rv NaN) последняя
EVIDENCE: rc 0; «k1: строк 2452; побитно True; макс. отн. расхождение 0»; строка выпуска d = 2026-11-10, target_date 2026-11-11, rv NaN (g7)

## G2 [ARX] склад, X_w5, state_es, z 2026
CHECK: `--check-arx` (строки store/X_w5/state_es/z)
EXPECT: на днях ≤ 2026-02-27 `store_arrays`, `X_w5`, `state_es` (кроме t_plus и delta последнего архивного дня, зависящих от t⁺ — в сохранённом файле NaT/NaN) и `z_tcn2026_s0…4` = сохранённым файлам побитно
EVIDENCE: rc 0; store.npz (raw, present, days, channels), X_w5.npz (X, mask, day_ok, norm_ok, days, channels) на 2944 днях — побитно; state_es все 9 колонок; z_tcn2026_s0…s4 — по 2272 дня побитно. Первый прогон: `state_es.delta` последнего архивного дня = 2.0 против NaN (t⁺ 2026-03-02 тогда неизвестен) — исправлена моя сверка, не код узла

## G3 [ARX] K2/K3: правило rv, пересчёт строк d = cut
CHECK: `--check-arx` (строки «k23 d=…» и «правило rv и t⁺»)
EXPECT: rv и t⁺ всех сохранённых строк k23 (2451) и cfg8 (2198) = значениям пары по k1 побитно (правило для строк `nodes/*`, где rv не хранится); пересчёт `build_k23` на d = 2026-11-05, 11-06, 11-09 (cut = d) = сохранённым строкам ≤ 1e-12 отн.
EVIDENCE: rc 0; правило rv: k23 2451 строк, cfg8 2198 строк — побитно; пересчёт k23 d = 11-05, 11-06, 11-09: «побитно True; макс. отн. расхождение 0»; g_month: k23 на d = 11-02, 10-01, 09-01 — побитно

## G4 [ARX] cfg8: блок месяца = полный ход, последовательно = сохранённому
CHECK: `--check-arx` (строки «cfg8 d=…», «cfg8 (t⁺ ≤ …)»); `g_month.py`
EXPECT: строки d = 11-05, 11-06, 11-09 из `build_cfg8` блочного режима (cut = d, строки прежних дней — из временного `nodes/`, `arch_end_d = 2026-11-04`) = строкам полного хода (сохранённым) ≤ 1e-12 отн. (E3-ARX2, E3-PIT4); те же на первом торговом дне месяца (11-02, 10-01, 09-01)
EVIDENCE: rc 0; d = 11-05, 11-06, 11-09: побитно True, 0; весь cfg8 (2198 строк, три из последовательного пути) = сохранённому побитно; g_month (блок из одной строки, переоценка на этом d): макс. отн. расхождение 2.6e-17, 4.55e-17, 1.35e-17 (≤ 1e-12), g_month ok

## G5 [ARX] X1
CHECK: `--check-arx` (строка «x1»)
EXPECT: `nodes_at(2026-11-10).x1` на строках t⁺ ≤ 2026-11-10 = `E1/x1.parquet` + `new/x1.parquet` ≤ 1e-12 (compare Ж-248), при cfg8, собранном из последовательных строк
EVIDENCE: rc 0; «x1: строк 2198; побитно True; макс. отн. расхождение 0»

## G6 [PIT] порча баров после d 18:40
CHECK: `python3 -W ignore g6_pit.py`
EXPECT: источник (`fwd_src.Src` с порчей всех баров 18 инструментов begin > 2026-06-30 18:40), cut 2026-07-10: строки ≤ 2026-06-30 у k1, σ̂² k1, склада, X_w5, state_es, z, x1 равны чистому побитно; мутант «порча с 2026-06-20» обнаруживается
EVIDENCE: rc 0; все 19 сравнений True; мутант отказан «X1: нет e_d или K2/K3 на датах cfg8» (строки после d несовместимы с сохранённым rv — громкий отказ, не молчаливая подмена); `g6 ok`. Ограничение: k23 и cfg8 строки ≤ d — из сохранённых файлов, пересчёт их PIT — G3/G4 (cut = d, строка выпуска) и тесты тестировщика

## G7 [PIT] rv строки выпуска не входит
CHECK: `python3 -W ignore g7_rv.py`
EXPECT: rv строки выпуска у k23, cfg8, x1, tab, k1 = NaN; подмена tab.rv_next[-1] = 7,0 и cfg8.rv[-1] = 7,0 не меняет побитно строку выпуска cfg8 (блок) и X1 (все колонки)
EVIDENCE: rc 0; NaN у всех пяти; cfg8 — True; x1 по колонкам M, C, s, pi, F, pi0, pi1, a0, a1 — True; `g7 ok`

## G8 [OTK] год 2027, версии пакетов, дыры
CHECK: `python3 -W ignore g8_otk.py`
EXPECT: t⁺_ожид в 2027 г. → `Refusal` до любого счёта (вызовов `build_daily_sber/store/k23/cfg8` = 0); версии пакетов ≠ `FREEZE_v2.json` → отказ до счёта; дыра в `nodes/k23.parquet` → отказ до `build_k23`; дыра в `nodes/cfg8.parquet` → отказ до `build_cfg8`; t⁺ = 2026-12-31 проходит
EVIDENCE: rc 0; «нет И2 2027 для K2/K3 (последний 2026)… вызовы build_*: []» (t⁺ 2027-01-04 и 2027-01-11); версии: «numpy: (9.9.9, 2.0.2)» отказ, вызовов 0; дыра k23 (нет 11-06): вызовы только daily/store, `build_k23` не вызван; дыра cfg8: `build_cfg8` не вызван; `g8 ok`. Подстановок И2 2026 / NaN-z нет

## G9 [OTK] nodes_at ничего не пишет
CHECK: `--check-arx` (снимок); `g11_ast.py`
EXPECT: снимок sha `data/dre_fwd`, `data/fwd`, `data/fwd2`, `DRE/` до и после равен; в `dre2_nodes.py` вызовов записи нет (AST); запись `nodes/*` — только бегуном (шаг 16)
EVIDENCE: rc 0; снимок равен (в выводе нет «FAIL снимок»); AST: вызовов записи в `dre2_nodes.py` нет; в `dre2_nodes_chk.py` один — `append_rows` во временный каталог; `data/dre_fwd` не создан

## G10 [CHK] `--check-arx` и сквозная сборка
CHECK: `python3 -W ignore -m models_v2.s19.dre2_nodes --check-arx`; `python3 -W ignore -m models_v2.s19.dre2_run --check-arx`
EXPECT: rc 0, «ok»; сквозная цепочка E2–E4b на срезе 2026-11-10 — «полная цепочка: ok»
EVIDENCE: оба rc 0. `dre2_nodes --check-arx`: «ok», 37 сверок (k23, cfg8, k1, x1, правило rv, store, X_w5, state_es, z). `dre2_run --check-arx`: «check-arx E4b: w8/w9/dre/drr exact; check-arx полная цепочка: ok; ok», 85 с; run_log (в scratchpad): 4_nodes 32,1 с, 7_cm 26,5 с, 10_wa1 8,65 с, 8_rck 6,4 с

## G11 размер и запреты
CHECK: `python3 -W ignore g11_ast.py`
EXPECT: каждый файл ≤ 500 строк; `LAST_SESSION` не используется как имя в `models_v2/s19/`
EVIDENCE: rc 0; `dre2_nodes.py` 207 строк, `dre2_nodes_chk.py` 119; `LAST_SESSION` в s19 нет; `g11 ok`. Записи в `data/regen`, `data/fwd`, `CHECKPOINT.json`, `ALL_TRIALS.csv` нет (снимок G9)

## G12 время на один d
CHECK: `--check-arx` печатает секунды по узлам `nodes_at`
EXPECT: замер на cut 2026-11-10 записан
EVIDENCE: `nodes_at(2026-11-10)`: daily 1,84 с; склад + X_w5 + e_d/s_d 3,59 с; k23 (строка d, 5 моделей K2/K3 × переобучение) 22,24 с; tab + z (5 seeds) 1,70 с; cfg8 (блок месяца, 5 seeds) 0,99 с; x1 0,24 с; итого ≈ 30 с (в `dre2_run` шаг 4: 32,1 с). Три последовательных cut — те же 30–32 с каждый

## Отступления и стыки
- ↺ Спецификация: `nodes_at(cut, src, pit)`; добавлены необязательные аргументы `nodes_dir` (по умолчанию `data/dre_fwd/nodes`), `arch_end_d` (по умолчанию последняя d `new/k23.parquet` = 2026-11-09), `sec` (секунды). Причина: проверка последовательного пути (E3-PIT4) на архиве с временным каталогом. Дополнительное поле `Nodes.zmap` (z по seeds и годам) — для PIT-тестов z.
- ↺ Дыры: сохранённые k23 не содержат 2022-02-25 (остановка), поэтому проверка дыр — только для d > `arch_end_d` (строки, которые обязан был дописать бегун).
- Стык с E4b (не правил): `dre2_run.chain` вызывает `deps.nodes_at(cut, src, pit)` без `nodes_dir`; бегун с иным `RunPaths.nodes` читал бы дописанные строки не из своего каталога — нужно `nodes_at(cut, src, pit, nodes_dir=paths.nodes)`. Шаг 16 бегуна (`tail(1).drop(rv)` + `append_rows(key=…)`) совместим со схемой `nodes/*` (проверено в `dre2_nodes_chk`).
