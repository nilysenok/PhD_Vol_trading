# GATES K15-56 — JSON круга 56 (BH01–BH12, двенадцать сборок), толкования, тест карточки (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K15_56.md`. Карточка: `pravila/KARTOCHKA_56.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Сборки BH01–BH12: состав, веса, исполнения (разрыв BF02 `otkrytie_t1`, дневные J22/AY06/AZ01 `zakrytie_t`) и семейства — как в таблице карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug56_karta.py -q -p no:cacheprovider -k "sborka or tablica"
EXPECT: зелёные
EVIDENCE: полный файл — 41 passed (test_tablica_karty, test_sborka_ravna_tablice × 12) — ЗАКРЫТ

G2. Список `KARTOCHKA_56.json` (popytka_nachalo 1509, 12 вариантов); загрузчик читает все двенадцать
CHECK: python3 -m pytest tests/test_kontr_pr_krug56_karta.py -q -p no:cacheprovider -k "spisok or zagruzchik"
EXPECT: зелёные
EVIDENCE: 41 passed (test_spisok_karty_dvenadcat, test_zagruzchik_chitaet_sborku × 12) — ЗАКРЫТ

G3. Хэши различны (сборок и файлов)
CHECK: python3 -m pytest tests/test_kontr_pr_krug56_karta.py -q -p no:cacheprovider -k heshi
EXPECT: зелёные
EVIDENCE: 41 passed (test_heshi_razlichny: 12 хэшей сборок и 12 хэшей файлов различны) — ЗАКРЫТ

G4. Мутанты сверки ловятся; толкования названы все двенадцать
CHECK: python3 -m pytest tests/test_kontr_pr_krug56_karta.py -q -p no:cacheprovider
EXPECT: все зелёные
EVIDENCE: 41 passed (13 мутантов, test_tolkovaniya_nazyvayut_vse) — ЗАКРЫТ

G5. Прежние тесты круга (krug5*) не затронуты; владение
CHECK: python3 -m pytest tests/test_kontr_pr_krug5*.py -q -p no:cacheprovider; git status --short
EXPECT: зелёные; новые файлы только из списка владения
EVIDENCE: krug5* — 276 passed (включая новый файл); новые файлы — только из списка владения; код и прежние тесты не менялись — ЗАКРЫТ
