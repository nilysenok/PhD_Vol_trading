# GATES K15-48 — варианты круга 48 (AZ01 и сборки AZ02–AZ10), толкования Р467…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_48.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. AZ01 = J22 с одним изменением: `vhod.porog` 2,25 у S1 и S2
CHECK: python3 -m pytest tests/test_kontr_pr_krug48_karta.py -q -p no:cacheprovider
EXPECT: зелёные (ожидание строится из текста карточки, не из JSON)
EVIDENCE: 24 passed (test_azo1_raven_j22_plus_porog) — ЗАКРЫТ

G2. Сборки AZ02–AZ10: состав, веса и исполнения против таблицы карточки (AR01 `otkrytie_t1` вес k; члены индекса `zakrytie_t`); S1 = S2; семейства
CHECK: тот же прогон
EXPECT: зелёные
EVIDENCE: прошли (test_sborka_ravna_tablice ×9) — ЗАКРЫТ

G3. `KARTOCHKA_48.json`: 10 вариантов, `popytka_nachalo` 1335; загрузчик читает все десять; хэши различны
CHECK: тот же прогон
EXPECT: зелёные; 10 различных хэшей; сборка с членом AZ01 (AZ07) читается
EVIDENCE: прошли (test_spisok_karty_desyat, test_heshi_razlichny, test_zagruzchik_chitaet_i_chlen ×9) — ЗАКРЫТ

G4. Толкования `KRUG_48_opredeleniya.md` (Р467…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р467–Р472) — ЗАКРЫТ

G5. Мутанты ловятся; прежние тесты карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 287 passed (test_myutanty_pojmany: 17 подмен пойманы) — ЗАКРЫТ

G6. Владение; счёт круга 48 не запускался; данные ≥ 2022 и `vorota/` не читались
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: новые — AZ01–AZ10.json, KARTOCHKA_48.json, KRUG_48_opredeleniya.md, тест, этот файл; `krug --karta 48` не запускался — ЗАКРЫТ

Реестр: закрыто 6 из 6.
