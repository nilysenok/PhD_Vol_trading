# GATES K15-52 — варианты круга 52 (члены BD03, BD04; сборки BD09–BD12), толкования Р492…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_52.md`. Гейты записаны до работы; EVIDENCE — после прогона.

**ПЕРЕДАЧА: G0 не прошёл — ABANDON G0: стоп несовместим с AR01 (BD01, BD02, BD05–BD08 не сделаны; код не менять).**

G0. `razryv_otkr.stop` совместим с AR01 (`ili` у S1, `porog_storon`, `zapret_korotkih`, `zapas_do_celi`)
CHECK: загрузчик `variant.zagruzit` на копии AR01 с `stop` 1,0 (скрипт в scratchpad)
EXPECT: загрузка проходит; иначе стоп по BD01, BD02, BD05–BD08 (код не менять)
EVIDENCE: VariantOshibka «S1.razryv_otkr.ili: при podtverzhdenie, stop, otn_10, obem_otkr не определено»; без `ili` — то же по `zapret_korotkih`, `porog_storon`; DVIZHOK K36/K44/K48 говорят то же. ABANDON G0 (причина — Р492)

G1. Члены BD03, BD04 = AR01 с `razryv_otkr.cel` 0,4 / 0,6 (S1 и S2); BD01, BD02 — по G0
CHECK: python3 -m pytest tests/test_kontr_pr_krug52_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 21 passed (test_chlen_raven_obrazcu_plyus_pole ×2, test_zagruzchik_chitaet_chlen ×2, test_stop_chleny_ne_sdelany_i_stop_nesovmestim) — ЗАКРЫТ (BD03, BD04)

G2. Сборки BD09–BD12: состав, веса (ансамбль 1/3 `float`), исполнения, семейства; перекрёстные — члены чужой стратегии; сборки BD05–BD08 — по G0
CHECK: тот же прогон
EXPECT: зелёные
EVIDENCE: прошли (test_sborka_ravna_tablice ×4, test_ves_tretx_polnaya_tochnost, test_perekrestnaya_chuzhaya_strategiya ×2, test_zagruzchik_chitaet_sborku ×4) — ЗАКРЫТ (BD09–BD12)

G3. Перекрёстная сборка принимается загрузчиком; пробный счёт BD09 на временной карточке (номер 9052) во временный каталог
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 9052 --varianty <врем. каталог> --out <врем. каталог>
EXPECT: загрузка без ошибок, rc=0
EVIDENCE: «BD09: 3.0 с», файлы KRUG_9052*.csv в scratchpad; сделок всего S1 116,65, S2 116,45 — ЗАКРЫТ (BD09, BD10 не останавливаются)

G4. `KARTOCHKA_52.json`: только сделанные варианты (шесть), `popytka_nachalo` 1411; загрузчик читает все; хэши различны
CHECK: тот же прогон
EXPECT: зелёные
EVIDENCE: прошли (test_spisok_karty_shest, test_heshi_razlichny: 4 хэша сборок и 6 хэшей файлов различны) — ЗАКРЫТ

G5. Толкования `KRUG_52_opredeleniya.md` (Р492–Р496)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл — ЗАКРЫТ

G6. Мутанты ловятся; прежние тесты карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py tests/test_kontr_pr_krug5*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 397 passed (test_myutanty_pojmany: 6 подмен членов и 16 подмен сборок пойманы) — ЗАКРЫТ

G7. Владение; счёт круга 52 не запускался; данные ≥ 2022 и `vorota/` не читались
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: новые — BD03, BD04, BD09–BD12.json, KARTOCHKA_52.json, KRUG_52_opredeleniya.md, тест, этот файл (`moex_volatility/kontr/out/` untracked существовал до работы); `krug --karta 52` не запускался — ЗАКРЫТ

Реестр: закрыто 6 из 7; G0 — ABANDON (стоп несовместим), передача.
