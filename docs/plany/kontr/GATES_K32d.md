# GATES K32d — счётчики пакета в тесте (07.12.2026)

G1. Тест зелёный без пересборки пакета.
CHECK: `python3 -m pytest tests/test_kontr_pr_k31_paket.py -q`
EXPECT: 27 passed
EVIDENCE: 27 passed in 1.01s

G2. Удалённых `assert` без замены — 0. Убран один `assert len(VOROTA_REESTR) == 47`; заменён `test_schetchiki_paketa_ravny_faylam` (реестр >= 47 без повторов; попытки, открытия, просмотры, N поправки = расчёт по файлам) и константой 47 для состояния круга 22. 728 / 44 / 18 в `test_schetchiki_728_44` остались точными.
EVIDENCE: см. diff теста.

G3. Мутант (пакет берёт открытия константой 47) падает.
CHECK: `python3 -m pytest <scratchpad>/k32d/test_mutant.py -q`
EXPECT: 1 failed
EVIDENCE: 1 failed (AssertionError, test_kontr_pr_k31_paket.py:319)

G4. Правлен один файл теста.
EVIDENCE: `tests/test_kontr_pr_k31_paket.py` (+ этот файл гейтов).
