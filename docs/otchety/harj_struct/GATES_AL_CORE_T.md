# GATES_AL_CORE_T — тестировщик листа AL-CORE-T (14.11.2026; `S_AL_SPEC.md` разд. 2–4, 5.1–5.3, 8; `GATES_AL.md` C.G1–C.G4)

Схема: тесты — `tests/test_s18_al_{h,rule,rule_mut,rule_mut2,rule_nest,rule_pit,world,world_seeds,world_mut}.py` (каждый ≤ 200 строк). Известные ответы выписаны независимо (разд. 3 п. 1–4, формулы разд. 5.1, `cm_model.forward`); эталон правила — `al_spec_chk.decide_ref`; старая процедура — `r_walk.decide` / `fit_month` / `walk_variant` / `assemble`.
Мутант — копия исходника модуля автора в tmp_path с точечной заменой (число вхождений проверяется), подключена вместо боевого (`test_s18_al_h.mutant`); на ней честные тесты вызываются как функции и обязаны упасть. Проверочный набор Z не генерируется (шпион на `iv_syn.noise`). Реальная RV t⁺ не читается, в `data/`, `docs/`, реестр, CHECKPOINT тесты не пишут.

## T1 — тесты проходят на коде автора, в обоих порядках с AMD
CHECK: AL_SLOW=1 python3 -W ignore -m pytest tests/test_s18_al_rule.py tests/test_s18_al_rule_mut.py tests/test_s18_al_rule_nest.py tests/test_s18_al_rule_pit.py tests/test_s18_al_rule_mut2.py tests/test_s18_al_world.py tests/test_s18_al_world_seeds.py tests/test_s18_al_world_mut.py -q -p no:warnings
EXPECT: все прошли (84)
EVIDENCE: 84 passed in 154.68s. Порядок «al, затем amd» — `pytest tests/test_s18_al_*.py tests/test_s18_amd_*.py`: красные только чужие `test_s18_al_tune_out.py` (3 теста: модуль al_tune в работе у другого листа), мои и AMD зелёные. Порядок «amd, затем al» (17 файлов): 193 passed, 4 skipped (AL_SLOW-тест).

## T2 — AL-M1: новая процедура при `tie="large"` ≠ старой
CHECK: python3 -W ignore -m pytest tests/test_s18_al_rule_mut.py -q -p no:warnings -k "al_m1 or honest"
EXPECT: на мутанте падает `test_large_equals_old_decide_bitwise_on_10000_random_g` (10 000 случайных G, ничьих 4985 по CLI-счёту автора); `test_without_tie_new_equals_old_bitwise` на нём проходит
EVIDENCE: passed (входит в T1)

## T3 — AL-M11: argmin Ḡ по всем допущенным, а не по ничьей T
CHECK: python3 -W ignore -m pytest tests/test_s18_al_rule_mut.py -q -p no:warnings -k "al_m11"
EXPECT: падают `test_without_tie_new_equals_old_bitwise` и `test_known_modification_acts_only_inside_tie`
EVIDENCE: passed (входит в T1)

## T4 — AL-M12: argmax Ḡ; равенство Ḡ → меньший λ; Ḡ по первым двум / последним двум блокам; Ḡ по чужому λ
CHECK: python3 -W ignore -m pytest tests/test_s18_al_rule_mut.py -q -p no:warnings -k "al_m12"
EXPECT: каждый из пяти вариантов ловится своим известным ответом (`known_tie…`, `known_exact_equal…`, `known_gbar_is_mean_over_all_three_blocks` — три случая: первые два, последние два, три блока) и сверкой с `decide_ref`
EVIDENCE: 5 passed (входит в T1). Первый вариант «последние два блока» не ловился одним случаем — добавлен третий случай (`[-9,-1,1]` против `[0.5,-0.3,-0.3]`), после чего пойман (№ 184: тест, неразличимый на своих данных, дополнен).

## T5 — AL-M2: старая процедура в `walk2` ≠ `r_walk.fit_month` / `walk_variant`
CHECK: python3 -W ignore -m pytest tests/test_s18_al_rule_mut2.py -q -p no:warnings -k "al_m2"
EXPECT: пойманы c×(1+1e-9), режим потери plain вместо R, λ = 0,01/0,001 не подгоняется (λ > 0,05), C при θ = 0 домножен на 1+1e-9, старая собрана из «новой»
EVIDENCE: 5 passed (входит в T1). Мутант «theta = th[0] вместо среднего» не был пойман (θ побитно совпала на этих данных: вероятно, `fit_r` отдаёт один старт — причина не разбиралась) — как неразличимый заменён на другие.

## T6 — AL-M3: признаки чужого вида; π не заморожен; m := 1; c = ∞; слой X1 вместо F
CHECK: python3 -W ignore -m pytest tests/test_s18_al_rule_mut2.py tests/test_s18_al_world_mut.py -q -p no:warnings -k "m3 or foreign or pi_not"
EXPECT: пойманы (мир) AM-признаки для AMT/AMP (`features_are_own_file_bitwise`, `three_kinds_differ`), π, зависящий от Y (`lnf0_independent_bitwise…does_not_depend_on_y`); (проход) m := 1, c = ∞, F := X1_R (сверка старой с `assemble(walk_variant)` побитно)
EVIDENCE: passed (входит в T1). Не покрыто: «`act.parquet` иной» — файл вне листа CORE (sha проверяет `al_spec_chk --sha`).

## T7 — AL-M6: «закрыто + 1» в пуле, блоках / G, c и m, финальной подгонке
CHECK: python3 -W ignore -m pytest tests/test_s18_al_rule_mut2.py -q -p no:warnings -k "al_m6"
EXPECT: 8 из 8 (4 мутанта × месяцы {средний, последний}) падают на `test_corrupting_pairs_with_t_plus_after_D_changes_nothing_in_the_month` (порча Y ×5 на парах t⁺ > D месяца через `walk2`); контроль силы — порча с первого активного месяца меняет G и C последнего
EVIDENCE: 8 passed (входит в T1)

## T8 — AL-M7: сторож снят; rv не заменён до слоёв; `am_walk.ctx` в синтетике
CHECK: python3 -W ignore -m pytest tests/test_s18_al_world_mut.py -q -p no:warnings -k "m3_m7"
EXPECT: сторож снят — падает `importing_world_installs_guard_first…` (повторное исполнение модуля, а не ручной `install()`); rv := 1 — `features_are_own_file`/`layers_receive_synthetic_y`; `am_walk.ctx` — бомба на `am_walk.ctx/inputs`, `x1_w3_core.load`, `cm_layers.inputs` и AST-сканер текущего исходника
EVIDENCE: 5 passed (входит в T1)

## T9 — AL-M14: CLI-проверка в обход `walk2`
CHECK: AL_SLOW=1 python3 -W ignore -m pytest tests/test_s18_al_rule_mut2.py -q -p no:warnings -k m14
EXPECT: честный `--check-pit` ок (rc 0); на мутанте «a + 1 только в цикле walk2» (month2 честный) `--check-pit` и `--check-nest` дают FAIL, rc 1 (подпроцесс, `AL_MUT_DIR`, только чтение)
EVIDENCE: 1 passed in 20.86s. PIT-тест в наборе тоже идёт через `walk2`, поэтому ловит тот же мутант (T7, `pool_a_plus_1_in_walk2`).

## T10 — изоляция (№ 185) и честные CLI автора
CHECK: python3 -W ignore -m pytest tests/test_s18_amd_h.py … tests/test_s18_al_rule_mut2.py -q -p no:warnings (17 файлов, AMD перед AL) и обратный порядок (T1)
EXPECT: зелёно в обоих порядках; мутанты возвращают `sys.modules`, атрибуты пакета, сторож `amd_guard` и `pandas.read_parquet` (`test_mutant_does_not_leak…`)
EVIDENCE: 193 passed, 4 skipped (AMD → AL); T1 (AL → AMD). CLI автора: `--check-rule: ok`, `--check-nest: ok`, `--check-world: ok`, `--check-pit: ok` (C.G1–C.G4).

Закрыто 10 из 10. Отступления: мутанты подключаются контекстом `mutant()` из tmp_path pytest (не из scratchpad); `AL_MUT_DIR` используется только в T9. Не проверено: `act.parquet` иной (вне листа), проверочный набор seeds не запускался (по заданию).
