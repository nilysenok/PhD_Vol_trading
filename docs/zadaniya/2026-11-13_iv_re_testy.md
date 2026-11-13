# S-IV-REG/RUN и S-IV-EVAL, тесты — kodir в роли тестировщика (не автор), 13.11.2026 02:57 по date

Блок владельца: Ж-266, Ж-267.

## Цель
1. `tests/test_s18_iv_reg*.py` к `iv_reg.py`, `iv_run.py` (пишет параллельно другой кодер) по `S_IV_SPEC.md` разд. 10, 11 и `GATES_IV.md` R.G1–R.G4: отказ до первой записи (есть выходы IV; id есть; ключ есть; нет `S.IV.SYN`); допуск не пройден ⇒ «не запускалось», N не растёт; проверка по id; prior_sha256; слияние ключа не трогает чужие; `iv_run` отказывает без регистрации / без допуска / при красном `iv_reg --check`; выпуск: до включения F = F0 побитно, λ* = 0 ⇒ IV = IVC. Мутации IV-M14 (реестр после прогноза или без `S.IV.SYN`), IV-M9 (`--check` пишет).
2. `tests/test_s18_iv_eval*.py` к `iv_eval*.py` (пишет параллельно другой кодер) по разд. 7: известные ответы QLIKE и Δ (знак, база процентов); Σ вкладов лет = Δ; множество дат = `rck.parquet`; Холм — N из `S.IV.registered`, m = 10 (IV-M8: № 103, № 178); формулировки («подтверждено» только при p Холма < 0,05 и p SPA < 0,05; знак/«лучше–хуже»; IV-M15); IV-DEC выведен из таблиц (подмена условия ловится); ключ `S.IV.eval` раньше таблиц с p; подменённое число в CSV ловится `--check`; `--check` только читает.
Все тесты — на копиях реестра и CHECKPOINT во временном каталоге; боевые `ALL_TRIALS.csv` и `CHECKPOINT.json` не трогать ни при каких условиях.

## Владение
`tests/test_s18_iv_reg*.py`, `tests/test_s18_iv_eval*.py`, `docs/otchety/harj_struct/GATES_IV_RE_T.md`, scratchpad `<scratchpad>/iv_mut_re/`.

## Гейты
T1 — `python3 -m pytest tests/test_s18_iv_reg*.py -q`; T2 — `python3 -m pytest tests/test_s18_iv_eval*.py -q`; далее по мутации.

## Правила
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `mutations.md`, `testy.md`. Код авторов не правишь. Без `or True`. Блоки владельца — только в main (Ж-115). Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл, без `sed -i`; файлы — только Write/Edit.

## Отчёт
≤ 400 слов, «закрыто N из M», команды.
