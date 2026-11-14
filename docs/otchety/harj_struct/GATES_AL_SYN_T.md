# GATES_AL_SYN_T — тесты листа AL-SYN (тестировщик, 14.11.2026)

Файлы: `tests/test_s18_al_syn_{h,seed,rules,one,state,iso}.py`. Код автора (`al_syn.py`, `al_syn_chk.py`) не правился; мутанты — копии модулей в tmp pytest (`H.mutant`), подмены `SEEDS`/путей через monkeypatch; боевые CSV/CHECKPOINT не пишутся (пути заменены на tmp, проверено в фикстуре).

## T1 — все тесты листа проходят на коде автора
CHECK: `python3 -W ignore -m pytest tests/test_s18_al_syn_*.py -q -p no:cacheprovider`
EXPECT: 0 упавших
EVIDENCE: 154 passed (7 с). Общий прогон в обоих порядках (№ 185): `tests/test_s18_amd_*.py tests/test_s18_al_*.py` — 437 passed, 5 skipped; обратный порядок — зелёный, кроме одного теста до правки автора (см. T9).

## T2 — AL-M4 (сид проверочного = настроечному / 268 / 269): пойман
CHECK: `pytest tests/test_s18_al_syn_seed.py tests/test_s18_al_syn_state.py -k "m4 or valid_set or forbidden" -q`
EXPECT: независимый детектор по значениям шума и `check_pre` падают на мутантах `SEEDS["valid"]`, `S.SEED`
EVIDENCE: seed 7 passed (3 мутанта + контроль, что детектор видит настроечный набор); state: 4 мутанта `check_pre` пойманы

## T3 — AL-M20 (запуск без S.AL.TUNE, без Н.1/Н.2, R ≠ R настройки): пойман, вычислений до отказа нет
CHECK: `pytest tests/test_s18_al_syn_state.py -k "m20 or gate or refusal" -q`
EXPECT: `pre`/`run`/`write`/`check_pre` отказывают; `one` и пул не вызваны; ни CSV, ни изменения CHECKPOINT (снимок байтов, № 174, по указанию дирижёра); контроль: честный CHECKPOINT доходит до пула
EVIDENCE: passed; мутант «CSV пишется до отказа» ловится `refuses_without_writing`; отказ при неверном формате CHECKPOINT — тест красный на коде до правки автора (запись CSV шла раньше), зелёный после

## T4 — Y.G2: правила (а), (а′), (в), admitted на построенных числах
CHECK: `pytest tests/test_s18_al_syn_rules.py -q`
EXPECT: `derive` = независимый эталон `parts_ref` (t_{0,95;R−1}, ddof = 1) при R = 16, 32, 64, 96; границы 0,10 / 0 / −0,15; таблица истинности 8 комбинаций
EVIDENCE: 78 passed; 20 мутантов (z = 1,645, t от R = 16, ddof = 0, среднее вместо нижней границы, hi по среднему, старая процедура, F_fr, знаки ΔQ, Q старой, пороги, «или») — все пойманы

## T5 — AL-M17 (мера e против Y / чужого F* / F_fr / без маски), AL-M14 (проход мимо walk2), AL-M5 (сид/R)
CHECK: `pytest tests/test_s18_al_syn_one.py tests/test_s18_al_syn_state.py -q`
EXPECT: e, efr, q, qfr = независимая формула на 4 сценариях; walk2 по разу на ряд; мутанты падают
EVIDENCE: one 21 passed; M14 — три мутанта `walk_kind` + `check_all` на заглушённом состоянии ловят проход мимо walk2; M5 — `write` берёт R из `S.AL.TUNE.R`, мутант R = 32 расходится

## T6 — AL-M7 (синтетика над реальной RV)
CHECK: `pytest tests/test_s18_al_syn_iso.py -q`
EXPECT: AST-сканер пуст на честных модулях и ловит 4 мутанта; растяжка на `am_walk.ctx`, `x1_w3_core.load`, `cm_layers.inputs`; rv окна = Y под сторожем; `check_iso` ловит сторож снят / rv не заменён / набор подменён
EVIDENCE: 17 passed

## T7 — AL-M9 (`--check` пишет)
CHECK: `pytest tests/test_s18_al_syn_state.py -k "writes_nothing or m9"`
EXPECT: шпион записи (open w/a/x, write_text, replace, to_csv…) и sha до/после — пусто для `--check-pre`, `--check-report`, `--check` (заглушённый проход); `run` возвращает 1 на пишущем мутанте (CSV и CHECKPOINT)
EVIDENCE: passed; контроль силы — шпион видит запись

## T8 — медленные (`AL_SLOW=1`)
Не добавлены: пересчёт реального `one` ≈ 7–8 с на ряд × 4 сценария; полный допуск (R = 64) не повторяется. Покрыто боевым `al_syn_chk.check_all` в быстром режиме (r = 0) при запуске автором. ABANDON: T8 не выполнен (нет теста под AL_SLOW).
**T8 закрыт дополнением 14.11** (ABANDON выше не удалён).
CHECK: `AL_SLOW=1 python3 -W ignore -m pytest tests/test_s18_al_syn_slow.py -q -p no:cacheprovider`
EXPECT: `al_syn.one(("mem", 0))` боевым путём через `al_rule.walk2` (шпион): e, efr, q, qfr = независимая формула на тех же F*, F, Y; сторож активен, `leaked() == []`; sha боевых CSV/CHECKPOINT/ALL_TRIALS до и после равны; строки повтора = `S_AL_SYN.csv`, если он есть
EVIDENCE: 1 passed in 26.28 с; без `AL_SLOW` — 1 skipped. Боевой `S_AL_SYN.csv` ещё нет — сверка с ним включится после `--write`.

## T9 — замечания для автора
1. `python3 -m models_v2.s18.al_syn --check-pre` до `--write` падает FileNotFoundError (`_load()` требует `S_AL_SYN.csv` и ключ `S.AL.SYN`), хотя Y.G1 — предпосылка запуска. Тест `check_pre` работает на tmp-состоянии после записи.
2. «ΔQ в % Q(ALT)»: код берёт отношение средних по повторам; эталон — среднее отношений; построение с Q(ALT) постоянным их не различает (неразличимо на моих данных, № 184).
3. Дефект № 174 в `write` (CSV до проверки формата) закрыт автором в ходе работы.
