# GATES K15-54 — JSON круга 54 (BF01–BF12), толкования, тест карточки (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K15_54.md`. Карточка: `pravila/KARTOCHKA_54.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Члены BF01, BF02 = BE03 с единственным отличием `razryv_otkr.vyhod_vremya` (13:00; 14:00) у S1 и S2
CHECK: python3 -m pytest tests/test_kontr_pr_krug54_karta.py -q -p no:cacheprovider -k chlen
EXPECT: зелёные
EVIDENCE: прогон полного файла — 46 passed (в т. ч. test_chlen_raven_be03_plyus_vremya, test_zagruzchik_chitaet_chlen, 6 мутантов члена) — ЗАКРЫТ

G2. Сборки BF03–BF12: состав, веса, исполнения (разрыв `otkrytie_t1`, дневные `zakrytie_t`) и семейства — как в таблице карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug54_karta.py -q -p no:cacheprovider -k sborka
EXPECT: зелёные
EVIDENCE: 46 passed (test_sborka_ravna_tablice × 10, 11 мутантов сборки) — ЗАКРЫТ

G3. Список `KARTOCHKA_54.json` (popytka_nachalo 1461, 12 вариантов); загрузчик читает все двенадцать
CHECK: python3 -m pytest tests/test_kontr_pr_krug54_karta.py -q -p no:cacheprovider -k "spisok or zagruzchik"
EXPECT: зелёные
EVIDENCE: 46 passed (test_spisok_karty_dvenadcat, test_zagruzchik_chitaet_chlen × 2, test_zagruzchik_chitaet_sborku × 10) — ЗАКРЫТ

G4. Хэши различны (в том числе BF10 и BE08: одинаковый состав, разный замок)
CHECK: python3 -m pytest tests/test_kontr_pr_krug54_karta.py -q -p no:cacheprovider -k heshi
EXPECT: зелёные
EVIDENCE: 46 passed (test_heshi_razlichny: 10 хэшей сборок, 12 хэшей файлов различны; BF10 ≠ BE08) — ЗАКРЫТ

G5. Мутанты сверки ловятся; толкования Р502–Р505 названы
CHECK: python3 -m pytest tests/test_kontr_pr_krug54_karta.py -q -p no:cacheprovider
EXPECT: все зелёные
EVIDENCE: 46 passed (первый прогон: красное из-за индексов столбцов таблицы и BF11/BF12, не названных в толкованиях; исправлено в тесте и толкованиях) — ЗАКРЫТ

G6. Прежние тесты круга (krug5*) не затронуты; владение
CHECK: python3 -m pytest tests/test_kontr_pr_krug5*.py -q -p no:cacheprovider; git status --short
EXPECT: зелёные; новые файлы только из списка владения
EVIDENCE: 194 passed; новые — GATES_K15_54.md, KRUG_54_opredeleniya.md, BF01–BF12.json, KARTOCHKA_54.json, test_kontr_pr_krug54_karta.py; код и прежние тесты не менялись — ЗАКРЫТ
