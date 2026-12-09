# GATES K15-49 — варианты круга 49 (члены BA01–BA03, сборки BA04–BA09), толкования Р473…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_49.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Члены BA01–BA03 = AY06 ровно с одним изменением из таблицы карточки (BA01 `vyhod.max_bar` 8; BA02 без `dop`; BA03 `rynok.okno` 100), S1 и S2
CHECK: python3 -m pytest tests/test_kontr_pr_krug49_karta.py -q -p no:cacheprovider
EXPECT: зелёные (ожидание строится из таблицы карточки, не из JSON)
EVIDENCE: 21 passed (test_chlen_raven_ay06_plyus_izmenenie ×3, test_ba02_bez_bloka_dop) — ЗАКРЫТ

G2. Сборки BA04–BA09: состав, веса и исполнения против таблицы карточки (AR01 `otkrytie_t1` вес 1,0; члены `zakrytie_t`); S1 = S2; семейства
CHECK: тот же прогон
EXPECT: зелёные
EVIDENCE: прошли (test_sborka_ravna_tablice ×6) — ЗАКРЫТ

G3. `KARTOCHKA_49.json`: 9 вариантов, `popytka_nachalo` 1355; загрузчик читает все девять; хэши различны
CHECK: тот же прогон
EXPECT: зелёные; 9 различных хэшей; BA02 (без `dop`) читается загрузчиком
EVIDENCE: прошли (test_spisok_karty_devyat, test_heshi_razlichny, test_zagruzchik_chitaet_i_chlen ×6; BA06/BA07 с членом BA02 читаются) — ЗАКРЫТ

G4. Толкования `KRUG_49_opredeleniya.md` (Р473…), включая трактовку «без фильтра режима»
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р473–Р478; Р474 — «нет фильтра» = блок `dop` убран) — ЗАКРЫТ

G5. Мутанты ловятся; прежние тесты карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 308 passed (test_myutanty_pojmany: 5 подмен членов и 14 подмен сборок пойманы) — ЗАКРЫТ

G6. Владение; счёт круга 49 не запускался; данные ≥ 2022 и `vorota/` не читались
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: новые — BA01–BA09.json, KARTOCHKA_49.json, KRUG_49_opredeleniya.md, тест, этот файл (`moex_volatility/kontr/out/` untracked существовал до работы); `krug --karta 49` не запускался — ЗАКРЫТ

Реестр: закрыто 6 из 6.
