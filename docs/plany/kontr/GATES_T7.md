# GATES T7 — 07.12.2026

G1 тест круга 20 зелёный
CHECK: python3 -m pytest tests/test_kontr_pr_krug20_karta.py -q -p no:cacheprovider
EXPECT: все passed
EVIDENCE: 32 passed

G2 удалённых строк с assert — 0
CHECK: git diff -U0 tests/test_kontr_pr_krug20_karta.py | grep -c '^-.*assert'
EXPECT: 0
EVIDENCE: 0

G3 все тесты карточек зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: все passed
EVIDENCE: 747 passed

G4 правлен один тестовый файл
CHECK: git diff --stat tests/
EXPECT: только test_kontr_pr_krug20_karta.py
EVIDENCE: tests/test_kontr_pr_krug20_karta.py | 10 +++++++++-
