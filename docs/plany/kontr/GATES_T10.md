# GATES T10 — шаблоны файлов вариантов: одна буква + две цифры

Причина: варианты круга 23 с префиксом `AA` (`AA01…AA12`) попали под `VAR.glob("A*.json")` в тесте круга 1. Правка: во всех тестах карточек круга 1–22 шаблон `X*.json` заменён на `X[0-9][0-9].json`.

## G1
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider 2>&1 | tail -1`
EXPECT: все тесты зелёные
EVIDENCE: `2729 passed, 13 warnings in 210.89s (0:03:30)` (код возврата 0)

## G2
CHECK: `git diff -- tests | grep "^-" | grep -v "^---" | grep -c assert`
EXPECT: каждая удалённая строка с assert заменена строкой с тем же assert и точным шаблоном; удалённых без замены 0
EVIDENCE: 32 по всей ветке. Из них 21 — мои: в каждом из 21 файлов (`test_kontr_pr_k14_karta.py`, `krug2…krug9, krug10…krug18, krug20, krug21, krug22_karta.py`) строка `assert … sorted(p.stem for p in VAR.glob("X*.json")) == …` заменена той же строкой с `glob("X[0-9][0-9].json")`; условие, сравниваемое значение и сообщения не менялись, замен 21 из 21. Остальные 11 — чужие правки рабочей копии до T10 в `test_kontr_pr_k25_oshibki.py`, `test_kontr_pr_k31_paket.py`, `test_kontr_pr_k31_svod.py` (проверено: `git diff` этих трёх файлов даёт 11, без моих строк); я их не трогал.

## G3
CHECK: `python3 -I /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/t10/proverka.py`
EXPECT: `AA01.json`, `BC07.json`, `AZ12.json` не подходят ни под один шаблон; `A01.json`, `A34.json`, `B42.json`, `Z12.json` подходят; на настоящих файлах `A[0-9][0-9].json` даёт 34
EVIDENCE: `шаблонов: 21 …`, `остались старые шаблоны: []`, `A: 34 (ожидаем 34); A*: 46`, `OK` (код 0). Пробные файлы в репозиторий не клались.

## G4
CHECK: `git status --short -- tests docs/plany/kontr/GATES_T10.md`
EXPECT: от T10 изменены только тесты карточек (21 файл) и этот файл гейтов; движок, варианты и карточки не тронуты
EVIDENCE: правки T10 — 21 файл `tests/test_kontr_pr_*_karta.py` + `docs/plany/kontr/GATES_T10.md`; прочие `M` в рабочей копии (движок, `docs/plany/kontr/pravila/*`, три теста k25/k31) — не мои.

## Места, найденные и не тронутые
- `test_kontr_pr_krug10…18_karta.py` (`prezhnie = [… VAR.glob("*.json") if not p.stem.startswith(SVOI) …]`): сознательно берут «все прочие»; в зелёном прогоне проходят, не правлены.
- `krug21/22/23_karta.py` (`VAR.glob("*.json")` минус свои и `pozdnie`): так же, сознательно.
- `krug7_karta.py:123 vid.startswith("G")` — по параметру `vid` из `SPISOK`, не по каталогу.
- `k25_oshibki.py:114 glob("*.json")` — все файлы, без буквы.
