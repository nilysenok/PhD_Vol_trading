# GATES_K40b — условие (б) сдвигов пакета AC01 по стратегиям, на следующем баре (07.12.2026 по `date`)

Задание: `docs/plany/kontr/zadaniya/K15_26_K40b.md`, раздел K40b. Не коммитить. Режим — по признаку варианта (`tf_signala` не `1d`/`1w`), не по имени.

G1 — тест на синтетике (условие по каждой стратегии отдельно, следующий бар, сделок ≥ 50, (е) без трёх лучших дней) и мутант (по обеим сразу — падает).
CHECK: `python3 -m pytest tests/test_kontr_pr_k40_b.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: 6 passed; мутанты `test_mutant_uslovie_po_obeim_strategiyam`, `test_mutant_zakrytie_vmesto_sleduyushchego_bara` падают на подмене (pytest.raises)

G2 — `PAKET_I06*` не изменились.
CHECK: `git diff --stat -- 'docs/plany/kontr/pravila/PAKET_I06*' 'docs/plany/kontr/pravila/USTOJCHIVOST_I06*'`; тест `test_paket_i06_ne_izmenilsya`
EXPECT: пусто; passed
EVIDENCE: `git diff --stat` пуст; пересборка `paket --variant I06` в scratchpad — `cmp` всех файлов пуст; тест passed (в составе G3)

G3 — `python3 -m pytest tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k40_*.py -q -p no:cacheprovider`
EXPECT: зелёный
EVIDENCE: 728 passed, 1 warning (прежний RuntimeWarning obem_z), rc=0, 63 с. Тест `test_ustoj_razrabotki_format_kak_u_i06` (мой, K40) обновлён: у внутридневного варианта в конце файла сдвигов 6 новых столбцов

G4 — только владение; `PAKET_AC01*`, `USTOJCHIVOST_AC01_*` пересобраны на данных разработки, повтор побайтно, ширина ≤ 60.
CHECK: `git status --short`; `paket_ustoj_razr --variant AC01` дважды + `cmp`; `paket --variant AC01` дважды + `cmp`
EXPECT: только владение; `cmp` пуст
EVIDENCE: изменены: `paket_ustoj.py`, `paket_ustoj_razr.py`, `tests/test_kontr_pr_k40_ustoj.py`, `DVIZHOK.md`, `PAKET_AC01.md`, `PAKET_AC01_5b_sdvig.csv`, `USTOJCHIVOST_AC01_sdvig.csv`; новые `tests/test_kontr_pr_k40_b.py`, этот файл; `cmp` пуст (USTOJCHIVOST ×3, PAKET_AC01 ×15); ширина — `paket.proverit_shirinu`; файлы ≤ 382 строк
