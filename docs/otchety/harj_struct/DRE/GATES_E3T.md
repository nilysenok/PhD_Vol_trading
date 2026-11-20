# GATES — тесты листа E3 (узлы Z1–Z7), тестировщик (не автор), 20.11.2026

Тесты: `tests/test_dre2_nodes.py`, `_otk.py`, `_pit.py`, `_mut.py`, `_slow.py` (`DRE2_SLOW=1`); помощники `tests/dre2_nodes_helpers.py`. Код E3 не правится. Мутанты — копии модуля в scratchpad `…/scratchpad/e3t/` (`DRE2_MUT_DIR`). Цены дней > 2026-11-10 не читаются; боевые `data/dre_fwd/*` не создаются (проба записи — tmp). Тяжёлый `build_k23` в тестах мемоизируется (ключ: cut, источник, даты, t⁺), результат — копия того же вызова.
Быстрый прогон: `python3 -W ignore -m pytest tests/test_dre2_nodes*.py -q` (≈ 9 мин: каждый новый cut = 30 с); медленный: `DRE2_SLOW=1 ... tests/test_dre2_nodes_slow.py` (+2 мин).
Хук «проверка после правки» снимает тесты через 60 с — тесты листа в него не укладываются (прогон вручную).

## T1 [ARX] K1 побитно, cut 10-15, 11-02, 11-06, 11-10
CHECK: `pytest tests/test_dre2_nodes.py -k k1`
EXPECT: passed
EVIDENCE: полный прогон (DRE2_SLOW=1) — 60 passed, 1 xfailed до правок мутантов; тест k1 passed на 4 cut (значения побитно, разрешение datetime не сравнивается — см. D1)

## T2 [ARX] K2/K3 и cfg8: строка d = cut = сохранённой ≤ 1e-12 (cut 10-15, 11-02, 11-06); правило rv/t⁺
CHECK: `pytest tests/test_dre2_nodes.py -k "row_cut or rv_rule or node_rows"`
EXPECT: passed
EVIDENCE: passed (2 × 3 пересчитанные строки; префиксы побитно; правило rv на 2451 и 2198 строках)

## T3 [ARX] X1 ≤ 1e-12; склад, X_w5, state_es, z 2026
CHECK: `pytest tests/test_dre2_nodes.py -k "x1 or store or states or z2026"`
EXPECT: passed
EVIDENCE: passed (x1 на 4 cut и строка d = cut без rv на 3 cut; store/X_w5/state_es на 4 cut; z 5 seeds на 2 cut)

## T4 [PIT] порча баров после d 18:40 не меняет Nodes; чувствительность
CHECK: `pytest tests/test_dre2_nodes_pit.py -k "corruption or rows_of_nodes"`
EXPECT: passed
EVIDENCE: passed (порча с 18:40 — все поля Nodes побитно равны чистым; порча с 18:30 — громкий отказ X1 (не молчаливая подмена))

## T5 rv строки выпуска
CHECK: `pytest tests/test_dre2_nodes_pit.py -k "rv"`
EXPECT: passed
EVIDENCE: passed (NaN в k1, k23, cfg8, x1, tab; rv 7,0 не меняет строки выпуска cfg8/X1; мусорный rv в k23/cfg8 — Refusal)

## T6 [OTK] 2027, версии, дыры
CHECK: `pytest tests/test_dre2_nodes_otk.py`
EXPECT: passed
EVIDENCE: passed (вызовов build_* до отказа 0; дыра k23 — до build_k23, дыра cfg8 — до build_cfg8; пустой nodes/ при отстающем arch_end — отказ; полный nodes/ проходит)

## T7 [CHK] `nodes_at` ничего не пишет
CHECK: `pytest tests/test_dre2_nodes_otk.py -k "writes or ast"`
EXPECT: passed
EVIDENCE: passed (снимок tmp nodes_dir, data/dre_fwd, data/fwd/models; AST без вызовов записи)

## T8 мутанты
CHECK: `pytest tests/test_dre2_nodes_mut.py`
EXPECT: каждый мутант пойман
EVIDENCE: 14 из 14 пойманы (первый прогон: 10; 4 «непойманных» — дефект моего `caught`: `IO.Refusal` наследует SystemExit; исправлено в тесте, повторный прогон 4 passed). Оговорка: мутант «закрыто + 1 в cfg8» ловится охранной проверкой строки выпуска (t⁺ ≠ t⁺_ожид), а не чувствительностью пула — пул замороженного build_cfg8 тестом узла не проверяется. ES-блок K2/K3 недостижим на уровне узла (обучение внутри замороженного `build_k23`): закрыт сверкой ≤ 1e-12 пересчитанных строк (T2)

## T9 `--check-arx`
CHECK: `python3 -W ignore -m models_v2.s19.dre2_nodes --check-arx`; `DRE2_SLOW=1 pytest tests/test_dre2_nodes_slow.py`
EXPECT: rc 0, «ok»
EVIDENCE: вывод в scratchpad `e3t/check_arx.txt` заканчивается «ok» (3 последовательных cut по ≈ 30 с); медленный тест passed (128 с)

## T10 изоляция (№ 43/52/204 г)
CHECK: autouse `guard` во всех прогонах
EXPECT: passed
EVIDENCE: passed

## Раунд 2 (20.11.2026 23:00 MSK): повторный прогон после правок E2/E4b
Код E3 (`dre2_nodes.py`) и тесты E3 не менялись; E4b теперь вызывает `nodes_at(..., nodes_dir=paths.nodes)` — фейк `tests/dre2_fakes.py` обновлён (E5T), сам `nodes_at` на реальных данных проверен медленным набором.
- T11 после переноса мутантов под SLOW (`pytestmark = SLOW` в `test_dre2_nodes_mut.py`) — перезапуск. CHECK: `DRE2_SLOW=1 DRE2_MUT_DIR=<scratchpad>/e5t python3 -m pytest -q -p no:cacheprovider tests/test_dre2_nodes_mut.py tests/test_dre2_nodes_pit.py tests/test_dre2_nodes_slow.py`. EXPECT: passed. EVIDENCE: 23 passed за 427 с (14 мутантов из 14 пойманы; PIT полный на 4 cut; реальный `--check-arx` подпроцессом).
- T12 полный набор E3 при `DRE2_SLOW=1` (4 cut): `tests/test_dre2_nodes.py tests/test_dre2_nodes_otk.py` — 41 passed, 1 xfailed (D1 ниже, без изменений) за 161 с.
- T13 быстрый набор (без SLOW): `tests/test_dre2_nodes*.py` внутри `tests/test_dre2_*.py` — 336 passed, 25 skipped, 3 xfailed (E3T-D1; E5T-D2, E5T-D3 — вне E3) за 241 с.
- Реестр раунда 2: закрыто 13 из 13 (T1–T10 + T11–T13), ABANDON нет; мутантов E3 14 из 14.

## Дефекты
- D1 (минор, xfail strict `test_dtypes_equal_saved_files_exactly`): G1 автора «побитно, все колонки и dtype» неверно — разрешение datetime (ns / ms) у k1/x1 отличается от сохранённых файлов; Ж-248 `compare` этого не видит; значения равны.
