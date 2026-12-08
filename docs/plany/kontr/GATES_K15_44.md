# GATES K15-44 — варианты круга 44 в JSON (AV01–AV09), толкования Р441…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K61_K15_44.md`, раздел K15-44. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки (AV01–AV03 — `dobor`; AV04–AV06 — `tolpa`; AV07–AV09 — `sborka`)
CHECK: python3 -m pytest tests/test_kontr_pr_krug44_karta.py -q -p no:cacheprovider
EXPECT: все зелёные
EVIDENCE: 29 passed in 0.64s — ЗАКРЫТ

G2. Список и ключи `KARTOCHKA_44.json` (1257, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_44
EXPECT: зелёный
EVIDENCE: прошёл в составе 29 passed — ЗАКРЫТ

G3. База AV01–AV06 = всё содержимое AR01 + одно поле, у обеих стратегий
CHECK: тест test_baza_ar01_vse_polya
EXPECT: зелёный
EVIDENCE: прошёл (6 параметров) — ЗАКРЫТ

G4. AV07–AV09: члены AR01 (вес 1, `otkrytie_t1`) и I06 (вес w, `zakrytie_t`) по стратегии; поля сборки по образцу W02; грузятся `sborka_zagruzka`
CHECK: тесты test_sborka_chleny, test_av_ravny_tablice_karty
EXPECT: зелёные
EVIDENCE: прошли в составе 29 passed — ЗАКРЫТ

G5. Толкования записаны (нумерация с Р441)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р441–Р447; первый прогон упал — не было «следующий бар», текст толкований исправлен) — ЗАКРЫТ

G6. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (9 различных хэшей; 48 мутантов ловятся) — ЗАКРЫТ

G7. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1584 passed in 25.75s — ЗАКРЫТ

G8. Владение, счёт круга не запускался
CHECK: git status --short
EXPECT: мои новые файлы — AV01–AV09.json, KARTOCHKA_44.json, KRUG_44_opredeleniya.md, тест, этот файл
EVIDENCE: мои — перечисленные; `krug --karta 44` не запускался, данные ≥ 2022 не читались — ЗАКРЫТ

Реестр: закрыто 8 из 8.
