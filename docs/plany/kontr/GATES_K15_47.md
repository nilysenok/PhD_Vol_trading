# GATES K15-47 — варианты круга 47 (AY01–AY04, AY07–AY10; зеркало AY05, AY06, AY11, AY12 — СТОП), толкования Р460…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_47.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Зеркало выражается имеющимися полями? (`napravleniya = korotkie` без блока `razryv_otkr`)
CHECK: загрузить копию J22 с `napravleniya = korotkie`, `rynok.rezhim = nizhe` через `variant.iz_slovarya`
EXPECT: загрузка проходит — иначе СТОП по AY05, AY06, AY11, AY12
EVIDENCE: `VariantOshibka: S1.napravleniya: korotkie только при блоке razryv_otkr` — СТОП (зеркало не выражается; тест test_zerkalo_ne_vyrazhaetsya) — ЗАКРЫТ как остановка

G2. Члены AY01–AY04 отличаются от J22 ровно полем карточки (S1 и S2)
CHECK: python3 -m pytest tests/test_kontr_pr_krug47_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 17 passed (в прогоне вместе с карточками 4x: 256 passed) — ЗАКРЫТ

G3. Сборки AY07–AY10: AR01 вес 1 `otkrytie_t1` + 0,35 · член `zakrytie_t`; S1 = S2; хэши различны; загрузчик читает; сборка принимает членом вариант того же круга
CHECK: тот же прогон
EXPECT: зелёный
EVIDENCE: прошёл (восемь различных хэшей, члены AY01–AY04 читаются; мутанты ловятся) — ЗАКРЫТ

G4. Толкования `KRUG_47_opredeleniya.md` (Р460…), причина остановки названа
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р460–Р463) — ЗАКРЫТ

G5. Прежние тесты карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 256 passed — ЗАКРЫТ

G6. Пробный счёт AY05 и AY11 — невозможен (нет JSON, G1); числа сделок не получены
CHECK: см. G1
EXPECT: ABANDON при красном G1
EVIDENCE: ABANDON: G6 зеркало не выражается движком (G1); числа сделок AY05, AY11 не получены

G7. Владение; счёт круга 47 не запускался
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: новые — AY01–AY04, AY07–AY10, KRUG_47_opredeleniya.md, тест, этот файл; `KARTOCHKA_47.json` не создан (список из 12 при 8 файлах уронил бы счёт); `krug --karta 47` не запускался — ЗАКРЫТ

Реестр до дополнения: закрыто 6 из 7; ABANDON: G6. KARTOCHKA_47.json на тот момент не создан (Р460).

## Дополнение K15-47b (09.12.2026): порог входа вместо зеркала — AY05, AY06, AY11, AY12; список из двенадцати
Задание: `docs/plany/kontr/zadaniya/K15_47b.md`. G1 и G6 остаются как записаны (G6 — `ABANDON` для зеркала в прежнем определении, не переписывается); G7 о `KARTOCHKA_47.json` относился к состоянию до дополнения.

G8. AY05, AY06 — J22 с одним полем `vhod.porog` (1,5 / 2,5) у S1 и S2; AY11, AY12 — AR01 (1,0, `otkrytie_t1`) + 0,35 · AY05 / AY06 (`zakrytie_t`)
CHECK: python3 -m pytest tests/test_kontr_pr_krug47_karta.py -q -p no:cacheprovider
EXPECT: зелёные (ожидание строится из «Дополнения до счёта» карточки, мутанты по порогу, составу, весу, семейству ловятся)
EVIDENCE: 24 passed — ЗАКРЫТ

G9. `KARTOCHKA_47.json`: 12 вариантов, `popytka_nachalo` 1311; загрузчик читает все двенадцать, хэши различны
CHECK: тот же прогон (`test_spisok_karty_dvenadcat`, `test_chleny_chitayutsya_i_heshi_razlichny`)
EXPECT: зелёные; 12 различных хэшей
EVIDENCE: прошли; `sz.zagruzit` читает шесть сборок, `hesh_json` — все двенадцать — ЗАКРЫТ

G10. Толкования Р464–Р466 записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл — ЗАКРЫТ

G11. Прежние карточки 4x не падают; счёт круга 47 не запускался; данные ≥ 2022 не читались
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 263 passed; `krug --karta 47` не запускался; пробный счёт не проводился (не требовался) — ЗАКРЫТ

Реестр итоговый: закрыто 10 из 11 гейтов (G1–G5, G7–G11); ABANDON: G6 (зеркало, прежнее определение; семейство отложено — плата за заём, К-043).
