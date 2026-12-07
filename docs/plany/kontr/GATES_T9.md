# GATES T9 (07.12.2026)

Правка: `hesh_do_k25` исключает из `dop` любой ключ вне `DOP_V_HESHE_DO_K25` ({rezhim_vol_max, serija}) при значении null; не-null остаётся в хэше. Список имён (`obem_z` и др.) убран.

- G1 CHECK: pytest tests/test_kontr_pr_k25_oshibki.py -q. EXPECT: зелёный. EVIDENCE: 36 passed.
- G2 удалённых assert без замены: 0. EVIDENCE: diff — заменён только цикл очистки dop.
- G3 мутанты (scratchpad/t9/mut.py): (а) null-ключ входит в хэш; (б) подмена vhod.okno. EVIDENCE: оба — 1 failed.
- G4 pytest tests/test_kontr_pr_*.py. EVIDENCE: 2727 passed, 2 failed — оба в tests/test_kontr_pr_krug23_karta.py (лист K15-23a, в работе, не T9).
- G5 правлен один файл: tests/test_kontr_pr_k25_oshibki.py. EVIDENCE: git status.
