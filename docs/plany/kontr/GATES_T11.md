# GATES T11 (07.12.2026)

Правка: `hesh_do_k25` исключает null-ключи вне состава до K25 в любом блоке (`KLYUCHI_BLOKOV_DO_K25`, `PODBLOKI_DO_K25` — состав по коммиту 691ffa985) через `ubrat_novye_null`; не-null остаётся.

- G1 CHECK: pytest tests/test_kontr_pr_k25_oshibki.py -q. EVIDENCE: 36 passed.
- G2 удалённых assert без замены: 0. EVIDENCE: заменён только цикл очистки dop.
- G3 мутанты (scratchpad/t11/mut.py): (а) null otbor.oborot входит в хэш; (б) подмена vhod.okno; (в) otbor.oborot не-null у прежней карточки. EVIDENCE: все три ловятся (a, b, v = True).
- G4 pytest tests/test_kontr_pr_*.py. EVIDENCE: 3020 passed.
- G5 правлен один файл теста: tests/test_kontr_pr_k25_oshibki.py (+ этот файл гейтов).
