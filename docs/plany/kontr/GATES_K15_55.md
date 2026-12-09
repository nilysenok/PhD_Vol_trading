# GATES K15-55 — JSON круга 55 (BG01–BG12, двенадцать сборок), толкования, тест карточки (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K15_55.md`. Карточка: `pravila/KARTOCHKA_55.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Сборки BG01–BG12: состав, веса, исполнения (разрыв `otkrytie_t1`, дневные `zakrytie_t`) и семейства — как в таблице карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug55_karta.py -q -p no:cacheprovider -k "sborka or tablica"
EXPECT: зелёные
EVIDENCE: полный файл — 41 passed (test_tablica_karty, test_sborka_ravna_tablice × 12) — ЗАКРЫТ

G2. Список `KARTOCHKA_55.json` (popytka_nachalo 1485, 12 вариантов); загрузчик читает все двенадцать
CHECK: python3 -m pytest tests/test_kontr_pr_krug55_karta.py -q -p no:cacheprovider -k "spisok or zagruzchik"
EXPECT: зелёные
EVIDENCE: 41 passed (test_spisok_karty_dvenadcat, test_zagruzchik_chitaet_sborku × 12) — ЗАКРЫТ

G3. Хэши различны (сборок и файлов)
CHECK: python3 -m pytest tests/test_kontr_pr_krug55_karta.py -q -p no:cacheprovider -k heshi
EXPECT: зелёные
EVIDENCE: 41 passed (test_heshi_razlichny: 12 хэшей сборок и 12 хэшей файлов различны) — ЗАКРЫТ

G4. Мутанты сверки ловятся; толкования названы все двенадцать
CHECK: python3 -m pytest tests/test_kontr_pr_krug55_karta.py -q -p no:cacheprovider
EXPECT: все зелёные
EVIDENCE: 41 passed (13 мутантов; первый прогон хука — красное, толкования названы не все id; исправлено в толкованиях) — ЗАКРЫТ

G5. Прежние тесты круга (krug5*) не затронуты; владение
CHECK: python3 -m pytest tests/test_kontr_pr_krug5*.py -q -p no:cacheprovider; git status --short
EXPECT: зелёные; новые файлы только из списка владения
EVIDENCE: krug5* — 235 passed; новые файлы — только из списка владения (`moex_volatility/kontr/out/` в статусе уже был, не трогался); код и прежние тесты не менялись — ЗАКРЫТ
