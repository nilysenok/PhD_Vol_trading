# GATES_AM_REG_T — тестировщик листа AM-REG/RUN (13.11.2026)

Код автора (`am_reg.py`, `am_run.py`, `am_run_chk.py`) не правился. Тесты: `tests/test_s18_am_reg*.py` (6 файлов, 144 теста); мутанты — копии исходника модуля с одной правкой (`test_s18_am_reg_h.mutant`, в pytest tmp_path; детектор на честном модуле пуст, на мутанте непуст). Боевые ALL_TRIALS.csv (334b817d…), CHECKPOINT.json (d818c1a2…), rck.parquet и `AM/` фикстурой `untouched` сверяются до и после каждого теста. Реальная RV не читается (`run_one` подменён).

## T1 — все тесты листа проходят на коде автора
CHECK: python3 -m pytest tests/test_s18_am_reg*.py -q
EXPECT: все прошли
EVIDENCE: 144 passed (13.45 s); sha боевых ALL_TRIALS и CHECKPOINT после прогона те же; в `AM/` по-прежнему только act/feat_*.parquet

## T2 — AM-M12: реестр после прогноза / без S.AM.SYN / запись до отказа (№ 30, 174)
CHECK: python3 -m pytest tests/test_s18_am_reg_mut.py -q -k "m12 or class_174 or glob"
EXPECT: мутанты пойманы: сторож не смотрит `if pq` / на каждый из am, amt, amx, amp (4); нет проверки dup id / key exists / SYN / формата; запись реестра до отказа (4 случая); `base_n` после записи; glob вместо четырёх имён (блокирует входы act/feat)
EVIDENCE: пройдены (в составе 144); честный `register` отказывает до первой записи (дерево побайтно то же) во всех 9 случаях `test_refusal_before_any_write`

## T3 — проверка реестра по id, не по позиции (№ 164)
CHECK: python3 -m pytest tests/test_s18_am_reg_mut.py -q -k "check_is_caught"
EXPECT: мутант `rows = cur.tail(4)` даёт ложную тревогу при чужой строке после наших; мутанты без проверок: SYN-времени, mtime parquet, времени `S.AM.eval`, prior_sha256, spec_sha256, статуса по допуску, id (пропажа/дубль), n, одной метки
EVIDENCE: пройдены (10 + 1 параметров)

## T4 — AM-M5: rck.parquet и вложение S-AMT
CHECK: python3 -m pytest tests/test_s18_am_reg_run_mut.py -q
EXPECT: пойманы: REL = 1e-6; w не сверен; λ/w по allclose; C, π, F не сверены; до включения F не побитно; active/rv/refit_R не сверены; перезапись rck во время прогона не замечена; sha rck не проверен в gate; S-AMT пишется до сверки; ряды am/amx/amp пишутся без amt.parquet или с порченым (λ·(1+1e-12)); перезапись выхода; порядок (первым S-AMT); лимит 120 с; gate не вызван
EVIDENCE: пройдены (25 тестов)

## T5 — AM-M8: проверки только читают; CLI
CHECK: python3 -m pytest tests/test_s18_am_reg_chk.py -q
EXPECT: дерево tmp до/после то же для `--check`, `--check-nest`; мутанты: нет контроля слепоты, нет сверки хэшей, нет F > 0, нет сверки F до включения у am/amx/amp, отсутствие amt.parquet и красный реестр не дают код 1; CLI register → check → повтор отказан; без SYN — отказ без записи; parquet старше регистрации → FAIL
EVIDENCE: пройдены (20 тестов)

## T6 — N, одна метка, слияние ключа (№ 145)
CHECK: python3 -m pytest tests/test_s18_am_reg_mut.py -q -k "register_output or newline"
EXPECT: N не растёт при непройденном допуске и растёт на +4/+8 при пройденном; ADD=1, ADD_WIDE=5, база min вместо max; статус строк по допуску; 4 строки не одной меткой; чужие ключи CHECKPOINT потеряны; syn всегда True; spec_sha-заглушка; нет перевода строки перед дописью
EVIDENCE: пройдены (11 параметров)

## Обновление (после правок автора по замечаниям 1 и 2)
EVIDENCE: `python3 -m pytest tests/test_s18_am_reg*.py -q` — 146 passed (14.16 s). Мутации перепривязаны: проверка слепоты отключена (`for rel in (1e-7, 1e-6)` → `()`); sha rck не проверен перед записью (`if rck_sha() != before or before != RCK_SHA16` → `False`; детектор теперь требует и отсутствия файлов в `AM/`). Новая: `REL = 1e-6` вместо 1e-8 — ловится самой `am_run_chk` (код 1, сценарий `rel_1e6`) и `nest_bad`-тестами.

## Замечания автору (1 и 2 исправлены автором; код не правился)
3. Хэш-охват `am_reg --check` / `am_run_chk`: CHECKPOINT, реестр, rck, `*.parquet` каталога AM; прочие файлы в AM не хэшируются.
