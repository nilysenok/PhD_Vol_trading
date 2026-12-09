# GATES K15-50 — варианты круга 50 (члены BB01–BB03 с другой базой входа, сборки BB04–BB09), толкования Р479…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_50.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Члены BB01–BB03 = AY06 ровно с заменой базы входа (BB01 `otnositelno_gruppy`/`otrasli`; BB02 `otnositelno_gruppy`/`vse`; BB03 `cena`), S1 и S2; окно 50, порог 2,5, тренд, рынок, `dop.rezhim_vol_max`, выход как у AY06
CHECK: python3 -m pytest tests/test_kontr_pr_krug50_karta.py -q -p no:cacheprovider
EXPECT: зелёные (ожидание строится из таблицы карточки, не из JSON)
EVIDENCE: 23 passed (test_chlen_raven_ay06_plyus_baza ×3, test_zagruzchik_chitaet_chlen ×3) — ЗАКРЫТ

G2. Сборки BB04–BB09: состав, веса и исполнения против таблицы карточки (AR01 `otkrytie_t1` вес 1,0; члены `zakrytie_t`); S1 = S2; семейства
CHECK: тот же прогон
EXPECT: зелёные
EVIDENCE: прошли (test_sborka_ravna_tablice ×6) — ЗАКРЫТ

G3. `KARTOCHKA_50.json`: 9 вариантов, `popytka_nachalo` 1373; загрузчик читает все девять; хэши различны
CHECK: тот же прогон
EXPECT: зелёные; 9 различных хэшей
EVIDENCE: прошли (test_spisok_karty_devyat, test_heshi_razlichny, test_zagruzchik_chitaet_i_chlen ×6) — ЗАКРЫТ

G4. Движок принимает «база группы / цена + фильтр рынка + фильтр режима»: загрузка и пробный счёт BB01 на временной карточке во временный каталог (не круг 50)
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 9050 --varianty <врем. каталог с BB01 и KARTOCHKA_9050.json> --out <врем. каталог>
EXPECT: код возврата 0, таблицы записаны; не принимает — стоп по BB01, BB04, BB05, причина в отчёт
EVIDENCE: rc=0, «BB01: 0.9 с», записано 10 файлов KRUG_9050*.csv в scratchpad (числа не записаны в репозиторий); BB03 (`cena` + те же фильтры, как C08) и BB02 (`vse`, как M12) пробного счёта не потребовали — ЗАКРЫТ

G5. Толкования `KRUG_50_opredeleniya.md` (Р479…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р479–Р484) — ЗАКРЫТ

G6. Мутанты ловятся; прежние тесты карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py tests/test_kontr_pr_krug50_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 23 passed (krug50, test_myutanty_pojmany: 8 подмен членов и 14 подмен сборок пойманы); 308 passed (krug4*) — ЗАКРЫТ

G7. Владение; счёт круга 50 не запускался; данные ≥ 2022 и `vorota/` не читались
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: новые — BB01–BB09.json, KARTOCHKA_50.json, KRUG_50_opredeleniya.md, тест, этот файл (`moex_volatility/kontr/out/` untracked существовал до работы); `krug --karta 50` не запускался — ЗАКРЫТ

Реестр: закрыто 7 из 7.
