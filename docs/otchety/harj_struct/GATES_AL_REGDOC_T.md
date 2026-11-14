# GATES_AL_REGDOC_T — тесты листов AL-REG/RUN, AL-EVAL (DEC-0д/0н), AL-DOC (тестировщик, 14.11.2026)

Файлы: `tests/test_s18_al_reg{_h,,_mut,_run}.py`, `test_s18_al_eval_dec0.py`, `test_s18_al_doc{_h,,_mut,_src}.py`. Код автора не правился; мутанты — копии модулей в tmp pytest; боевые файлы не пишутся (фикстуры `untouched` / sha до и после).

## T1 — все тесты проходят на коде автора
CHECK: `python3 -W ignore -m pytest tests/test_s18_al_reg*.py tests/test_s18_al_eval*.py tests/test_s18_al_doc*.py -q -p no:cacheprovider`
EXPECT: 0 упавших
EVIDENCE: 111 passed + 1 xfailed (строгий, дефект имён AM/AL ниже); каждый файл ≤ 200 строк

## T2 — AL-M13 (№ 30, 174): отказ до первой записи; мутанты пойманы
CHECK: `pytest tests/test_s18_al_reg_mut.py -q`
EXPECT: 11 отказов (нет S.AL.SYN/TUNE, 5 parquet, дубль id, ключ есть, формат, нет базы) — реестр, CHECKPOINT, дерево побайтно те же; 7 мутантов «условие снято» и «запись до отказа» падают в детекторе
EVIDENCE: 41 passed (с `test_s18_al_reg.py`)

## T3 — N/N_wide не растут при непройденном допуске; база — `S.TA.registered`; префикс реестра; проверка по id (№ 164)
CHECK: `pytest tests/test_s18_al_reg.py tests/test_s18_al_reg_mut.py`
EXPECT: ветки syn/tune: n = n_base (877/3459), статус «не запускалось: … не пройден (Ж-270)»; ok: 882/3469; мутанты «N растёт», «база = min», «проверка по позиции», «префикс не проверяется» пойманы
EVIDENCE: passed

## T4 — al_run: отказ без admitted / Н.1,Н.2 / регистрации / при красном check / чужом sha rck (AL-M10); ALOT первым, вложение до записи; rck не перезаписан
CHECK: `pytest tests/test_s18_al_reg_run.py`
EVIDENCE: 21 passed (5 мутантов гейта + «вложение не проверяется» + «rck перезаписан»)

## T5 — AL-DEC-0д / 0н: «да» ловится, числа из ключа, `--check` не пишет (AL-M9)
CHECK: `pytest tests/test_s18_al_eval_dec0.py`
EVIDENCE: 18 passed; мутанты: ответ «да», числа не из ключа (значение отличается от фикстуры — № 184), код 0н вместо 0д, таблица раньше ключа, N из чужого ключа, таблица не сверяется, `--check` пишет, допущенный исход не отвергается

## T6 — AL-DOC: три строки Ж-270, раздельные выводы, числа из CSV, AL-M15 при согласованном sha, № 151
CHECK: `pytest tests/test_s18_al_doc*.py`
EVIDENCE: подмена числа в отчёте/таблице, кода DEC (0н), «да», запрещённых слов («лучше», «полезен», «эквивалентно», «подтверждено»), статуса части, <3 выводов, первых строк — пойманы; мутанты al_doc (5) пойманы; `--check` пишет — пойман; сканер вписанных чисел ловит инъекции

## T7 — изоляция в обоих порядках (№ 185)
CHECK: `pytest tests/test_s18_amd_*.py tests/test_s18_al_*.py` и `pytest tests/test_s18_al_*.py tests/test_s18_amd_*.py`
EVIDENCE: 547 passed, 6 skipped, 1 xfailed (amd первым, 13:2x) / 548 passed, 6 skipped (al первым, 14:0x; до добавления последнего xfail); боевые CHECKPOINT/реестр/rck не менялись тестами

## T8 — подписи рядов и `--amend-labels` (14.11, после правки автора)
CHECK: `pytest tests/test_s18_al_doc_src.py tests/test_s18_al_eval_amend.py`
EXPECT: в генераторе и отчёте нет «Δ(AM−…)»; мутант со старой подписью ловится; amend на копиях: числа побитно те же, ключ amended_at/text_before/outputs, второй вызов и «не только подписи» — отказ без записи
EVIDENCE: passed (xfail снят); все al_reg/eval/doc: 117 passed

## T7 (обновлено) — оба порядка
EVIDENCE: `pytest tests/test_s18_al_*.py tests/test_s18_amd_*.py` — 554 passed, 6 skipped; `pytest tests/test_s18_amd_*.py tests/test_s18_al_*.py` — 554 passed, 6 skipped

## Дефекты автора — все исправлены автором, тесты зелёные
1. `al_doc.check` без отчёта — теперь замечание (тест принимает список).
2. Подписи AM/AMP → AL/ALT/ALP (в коде, `S.AL.eval`, `S_AL_DEC.csv`).
3. «R = 64» в тексте → «R = %d» из ключа.
