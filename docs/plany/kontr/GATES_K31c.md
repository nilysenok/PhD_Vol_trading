# GATES K31c — 07.12.2026

- G1 CHECK: `python3 -m pytest tests/test_kontr_pr_k31_svod.py -q -p no:cacheprovider -k "summy_728 or spisok_variantov or po_44"` · EXPECT: 3 passed · EVIDENCE: прошли (весь файл — 41 passed вместе с остальными K31)
- G2 CHECK: тест `test_pozdnij_krug_ne_menyaet_svod_za_N` и мутант `test_mutant_krugi_ne_obrezayutsya` · EXPECT: passed · EVIDENCE: passed
- G3 CHECK: `git diff --stat -- docs/plany/kontr/pravila/SVOD_SEMEJSTV.md SVOD_SEMEJSTV.csv SEMEJSTVA_VSEH.csv` + тест `test_komanda_za_19_kruzhkov_...` (побайтно с каталогом) · EXPECT: пусто / passed · EVIDENCE: пусто / passed
- G4 CHECK: `python3 -m pytest tests/test_kontr_pr_k31_*.py -q -p no:cacheprovider` · EXPECT: зелёный · EVIDENCE: 41 passed
- G5 CHECK: `git status --short` · EXPECT: свои файлы: svod_semejstv.py, test_kontr_pr_k31_svod.py, GATES_K31c.md · EVIDENCE: так (test_kontr_pr_krug20_karta.py правит тестировщик)

Решение: `--do-kruga` с умолчанием 19; выходы при N ≠ 19 — с суффиксом `_N`, при N = 19 имена прежние.
