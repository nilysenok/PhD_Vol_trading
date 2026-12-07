# GATES K30 — `razryv_otkr.sila = polosa_razryva` и таблица «без лучших дней» (07.12.2026)

Примечание: файл гейтов записан после первых правок кода (`razryv_otkr.py`, `bez_luchshih.py` написаны раньше) — нарушение порядка A.1, отмечено в отчёте.

Тесты: `tests/test_kontr_pr_k30_polosa.py`, `_chestnost.py`, `_bez_luchshih.py`, `_vorota.py`; помощник `tests/kontr_pr_k30.py`.

## G1 — полоса по разрывам: оценка независимой формулой, сигнал, известный ответ руками, оба исполнения, мутанты
CHECK: `python3 -m pytest tests/test_kontr_pr_k30_polosa.py -q -p no:cacheprovider`
EXPECT: все passed
EVIDENCE: 16 passed (в составе общего прогона k30: 71 passed in 12.25s)

## G2 — ошибки загрузки (`polosa_razryva` у S1; `z` у S2 ошибка; неверный ключ `bez_luchshih_dnej`)
CHECK: `python3 -m pytest tests/test_kontr_pr_k30_polosa.py tests/test_kontr_pr_k30_bez_luchshih.py -q -p no:cacheprovider -k oshibk`
EXPECT: passed
EVIDENCE: 7 passed, 22 deselected

## G3 — честность: порча баров дня D после открытия и будущих дней не меняет сигнала дня D, с контролем значимости
CHECK: `python3 -m pytest tests/test_kontr_pr_k30_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: 35 passed (2 теста порчи × исполнения + порча будущих дней, контроли значимости внутри)

## G4 — кэш: общий источник в двух порядках = свежий
CHECK: `python3 -m pytest tests/test_kontr_pr_k30_chestnost.py -q -p no:cacheprovider -k kesh`
EXPECT: passed
EVIDENCE: 31 passed, 4 deselected (30 упорядоченных пар шести вариантов + мутант кэша по тикеру)

## G5 — таблица «без лучших дней»: известный ответ руками (7 дней), мутанты, круг
CHECK: `python3 -m pytest tests/test_kontr_pr_k30_bez_luchshih.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: 13 passed

## G6 — ворота на синтетике: значение `polosa_razryva` и файл `_bez_luchshih`
CHECK: `python3 -m pytest tests/test_kontr_pr_k30_vorota.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: 7 passed

## G7 — регресс кругов 1–19 побайтно; хэши прежних вариантов
CHECK: `krug --karta N` (N = 1…19) во временный каталог, `cmp` каждого `KRUG_<N>*.csv` с `docs/plany/kontr/pravila/`; `pytest tests/test_kontr_pr_k28_oshibki.py -k hesh`
EXPECT: расхождений 0
EVIDENCE: карты 1–19: 136 файлов, расхождений 0 (скрипт в сессии); хэши: 2 passed

## G8 — прежние тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -k "not k31"`
EXPECT: passed (было 2173), 0 failed
EVIDENCE: 2244 passed, 31 deselected, 12 warnings in 164.18s (2173 + 71 новых)

## G9 — только файлы владения
CHECK: `git status --short`
EXPECT: мои изменения — только файлы владения
EVIDENCE: M krug.py, razryv_otkr.py, vorota.py, DVIZHOK.md; новые bez_luchshih.py, GATES_K30.md, tests/kontr_pr_k30.py и test_kontr_pr_k30_*.py (остальное — файлы параллельных агентов и прежние изменения ветки)

## G10 — `DVIZHOK.md`: «Дополнение K30»
CHECK: `grep -n "Дополнение K30" docs/plany/kontr/pravila/DVIZHOK.md`
EXPECT: одна строка заголовка
EVIDENCE: заголовок «## Дополнение K30 (07.12.2026, блок К-032)…» добавлен в конец файла

## Реестр
Закрыто 10 из 10
