# GATES K15-51 — варианты круга 51 (члены BC01–BC04, сборки BC05–BC10), толкования Р485…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_51.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Члены BC01, BC02 = AR01 с `razryv_otkr.okno` 15 / 30 (S1 и S2); BC03 = AY06 с `vhod.okno` 100; BC04 = AY06 с `trend.rezhim` `net`
CHECK: python3 -m pytest tests/test_kontr_pr_krug51_karta.py -q -p no:cacheprovider
EXPECT: зелёные (ожидание из таблицы карточки)
EVIDENCE: 27 passed (test_chlen_raven_obrazcu_plyus_pole ×4, test_zagruzchik_chitaet_chlen ×4, test_ili_u_bc01_bc02_kak_ar01) — ЗАКРЫТ

G2. Сборки BC05–BC10: состав, веса (R3 — 1/3 ×3 `float`), исполнения (разрыв `otkrytie_t1`, дневные `zakrytie_t`), S1 = S2, семейства
CHECK: тот же прогон
EXPECT: зелёные
EVIDENCE: прошли (test_sborka_ravna_tablice ×6, test_ves_tretx_polnaya_tochnost, test_zagruzchik_chitaet_sborku ×6) — ЗАКРЫТ

G3. `KARTOCHKA_51.json`: 10 вариантов, `popytka_nachalo` 1391; загрузчик читает все десять; хэши различны
CHECK: тот же прогон
EXPECT: зелёные; 10 различных хэшей
EVIDENCE: прошли (test_spisok_karty_desyat, test_heshi_razlichny: 6 хэшей сборок и 10 хэшей файлов различны) — ЗАКРЫТ

G4. Сборка принимает три члена разрыва одновременно; пробный счёт BC05 на временной карточке (номер 9051) во временный каталог (число сделок в отчёт)
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 9051 --varianty <врем. каталог> --out <врем. каталог>
EXPECT: загрузка без ошибок, rc=0
EVIDENCE: rc=0, «BC05: 4.0 с», 11 файлов KRUG_9051*.csv в scratchpad; сделок всего (с весами) S1 122,23, S2 113,57; члены считаются независимо (DVIZHOK K29, `barnye_ryady` по каждому члену) — ЗАКРЫТ

G5. Толкования `KRUG_51_opredeleniya.md` (Р485…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р485–Р491) — ЗАКРЫТ

G6. Мутанты ловятся; прежние тесты карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py tests/test_kontr_pr_krug50_karta.py tests/test_kontr_pr_krug51_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 358 passed (test_myutanty_pojmany: 9 подмен членов и 16 подмен сборок пойманы) — ЗАКРЫТ

G7. Владение; счёт круга 51 не запускался; данные ≥ 2022 и `vorota/` не читались
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: новые — BC01–BC10.json, KARTOCHKA_51.json, KRUG_51_opredeleniya.md, тест, этот файл (`moex_volatility/kontr/out/` untracked существовал до работы); `krug --karta 51` не запускался — ЗАКРЫТ

Реестр: закрыто 7 из 7.
