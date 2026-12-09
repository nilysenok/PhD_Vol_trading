# GATES K15-57 — JSON круга 57 (BI01, BI02 — члены; BI03–BI10 — сборки), толкования, тест карточки (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K15_57.md`. Карточка: `pravila/KARTOCHKA_57.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Члены BI01, BI02: копии BF02, отличие ровно в блоке `ves.posle` (BI01 — dnej 1, ubytok, koef 0,5; BI02 — ключа нет); `ves.mnozhitel` не менялся; загрузчик варианта принимает оба
CHECK: python3 -m pytest tests/test_kontr_pr_krug57_karta.py -q -p no:cacheprovider -k "chlen"
EXPECT: зелёные
EVIDENCE: полный файл — 42 passed (test_chlen_raven_bf02_plyus_posle, test_zagruzchik_chitaet_chlen × 2, мутанты членов) — ЗАКРЫТ

G2. Сборки BI03–BI10: состав, веса, исполнения (разрыв BF02/BE03/BI01/BI02 `otkrytie_t1`, AY06 `zakrytie_t`) и семейства — как в таблице карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug57_karta.py -q -p no:cacheprovider -k "sborka or tablica"
EXPECT: зелёные
EVIDENCE: 42 passed (test_tablica_karty, test_sborka_ravna_tablice × 8) — ЗАКРЫТ

G3. Список `KARTOCHKA_57.json` (popytka_nachalo 1533, 10 вариантов); загрузчик читает все десять
CHECK: python3 -m pytest tests/test_kontr_pr_krug57_karta.py -q -p no:cacheprovider -k "spisok or zagruzchik"
EXPECT: зелёные
EVIDENCE: 42 passed (test_spisok_karty_desyat; загрузчик сборок × 8, членов × 2) — ЗАКРЫТ

G4. Хэши различны (сборок/членов и файлов)
CHECK: python3 -m pytest tests/test_kontr_pr_krug57_karta.py -q -p no:cacheprovider -k heshi
EXPECT: зелёные
EVIDENCE: 42 passed (test_heshi_razlichny: 8 хэшей сборок, 10 хэшей файлов, 3 хэша BF02/BI01/BI02 различны) — ЗАКРЫТ

G5. Мутанты сверки ловятся; толкования названы все десять
CHECK: python3 -m pytest tests/test_kontr_pr_krug57_karta.py -q -p no:cacheprovider
EXPECT: все зелёные
EVIDENCE: 42 passed (8 мутантов членов, 10 мутантов сборок, test_tolkovaniya_nazyvayut_vse) — ЗАКРЫТ

G6. Прежние тесты круга (krug5*) не затронуты; владение
CHECK: python3 -m pytest tests/test_kontr_pr_krug5*.py -q -p no:cacheprovider; git status --short
EXPECT: зелёные; новые файлы только из списка владения
EVIDENCE: krug5* — 318 passed (включая новый файл); новые файлы — только из списка владения (`moex_volatility/kontr/out/` untracked до работы, не мной); код и прежние тесты не менялись — ЗАКРЫТ
