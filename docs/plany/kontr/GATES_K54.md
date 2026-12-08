# GATES K54 — движок круга 37: `razryv_otkr.porog_likvid`, блоки `polosa_chas` и `polosa_den` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K54_K15_37.md` (форма — K53/K51/K50/K49; блок `shok` K46 — образец внутридневного блока). Контракт: `KARTOCHKA_37.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k54_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `273 passed` (`_likvid` 17, `_chas` 37, `_den` 54, `_chestnost` 33, `_oshibki` 88, `_hesh` 21, `_mutanty` 23) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле, ≥ 4 на блок; обязательные: `porog_likvid` — пороги ликвидных всем, день D в окне оборота; `polosa_chas` — текущий бар в окне, вход по закрытию сигнального бара при «следующем баре», неполный час даёт сигнал; `polosa_den` — день D в окне, средняя выхода включает текущий день, выход на день раньше срока)
CHECK: `python3 -m pytest tests/test_kontr_pr_k54_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `23 passed` = `porog_likvid` 4 (пороги ликвидных — всем; день D в окне оборота; `dlinnye` / `korotkie` перепутаны; `hudshie` вместо `luchshie`), `polosa_chas` 9 (текущий бар в окне; вход по закрытию сигнального бара при «следующем баре»; неполный час даёт сигнал; база первого часа — закрытие вчера; `maks_signalov` нестрого; цель с бара входа при «закрытии t»; пороги сторон перепутаны у `polosa` и у `z`; запрет коротких не применяется), `polosa_den` 10 (день D в окне; средняя выхода с текущим днём; выход на день раньше срока; вход «следующий бар» по закрытию D; запрет по дню D вместо дня входа; `maks_signalov` нестрого; σ без √3; σ с днями после D−3; цель без модуля R3; сделка на последнем дне ряда). Каждый мутант отличается от настоящего кода на сценарии с известным ответом (настоящий код на нём верен) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 5374 passed; тесты `k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка прогона
EVIDENCE: `5640 passed, 7 deselected in 278.74s (0:04:38)` (= 5374 − 7 тестов `k52`, входивших в прежнюю цифру, + 273 новых `k54`); прежние тесты не правились — ЗАКРЫТ

## G4 регресс кругов 1–36 побайтно (`regress.sh`, три части параллельно)
CHECK: `sh docs/plany/kontr/instrumenty/regress.sh 1 12 <tmp>`; `… 13 24 <tmp>`; `… 25 36 <tmp>`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–12: `sravneno fajlov: 72; plohih priznak: 0`; 13–24: `114; 0`; 25–36: `120; 0` (всего 306 файлов, расхождений 0); выполнено после последней правки кода (`variant_proverki.py`, `razryv_otkr.py` правились до прогона, позже — только тесты и `DVIZHOK.md`) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей и блоков в хэш не входит; значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k54_hesh.py tests/test_kontr_pr_k54_oshibki.py tests/test_kontr_pr_k53_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `142 passed`; хэш каждого варианта кругов 1–36 (≥ 520) равен записанному в таблицах (`test_hesh_variantov_kartochek_1_36_raven_zapisannomu_v_tablicah`); `null` `porog_likvid` не входит, четыре поля и все поля блоков входят и различны; хэш файла запрета коротких — только при `zapret_korotkih = true` в блоке; ошибки загрузки — `_oshibki` (88) — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет сигнал (для `polosa_den` — порча дня D+1 не меняет решение дня D); контроли меняют
CHECK: `python3 -m pytest tests/test_kontr_pr_k54_*.py -q -p no:cacheprovider -k chestnost`
EXPECT: passed
EVIDENCE: `35 passed`: `polosa_chas` — 6 зёрен порчи всех баров после последнего бара часа сигнала и дня 2 (сигнал, база цели, бар и цена входа «закрытие t» те же), 6 зёрен после бара входа при «следующем баре»; контроли: порча баров окна и бара сигнала меняют; `polosa_den` — 6 зёрен × 2 силы порчи дней после D (сигнал, R3, бар и цена входа те же); контроли: порча дня D и дней окна (для `z` — D−3 и D) меняют; `porog_likvid` — порча объёмов дня D не меняет отбор (контроль: день D−1 меняет) — ЗАКРЫТ

## G7 пробный прогон на данных разработки (временные словари; числа сделок S1 / S2, длинных / коротких; для новых блоков — число сигналов до одиночности), AO01–AO09
CHECK: `PYTHONPATH=. python3 <scratchpad>/k54/probe_schet.py`
EXPECT: числа сделок по каждому варианту
EVIDENCE: (27.03.2015–30.12.2021, с дивидендами; S1 / S2: всего (длинных / коротких); оба исполнения дают одно число, кроме AO07 S2 и AO08 S1 — +1 при «следующем баре») AO01 84 (31 / 53) / 78 (25 / 53); AO02 106 (31 / 75) / 93 (25 / 68); AO03 143 (68 / 75) / 123 (55 / 68); AO04 3969 (1781 / 2188) / 3599 (1498 / 2101), сигналов 7212 / 15647; AO05 2849 (1217 / 1632) / 2524 (1007 / 1517), сигналов 4224 / 7138; AO06 1907 (775 / 1132) / 1611 (605 / 1006), сигналов 2559 / 3397; AO07 691 (240 / 451) / 617 (260 / 357), «следующий бар» S2 618 (261 / 357), сигналов 2289 / 4913; AO08 470 (156 / 314) / 661 (256 / 405), «следующий бар» S1 471 (157 / 314), сигналов 1271 / 2411; AO09 613 (148 / 465) / 657 (215 / 442), сигналов 1905 / 3830. Блоки вызваны напрямую (`polosa_chas.baru`, `polosa_den.baru`): `pokazateli_schet._baru` их не вызывает (G10). Числа сделок AO04–AO06 выше 2000 при AO04–AO05 (оговорка карточки: разбор, пороги не менялись) — ЗАКРЫТ

## G8 `DVIZHOK.md`, «Дополнение K54»; описание полей полно
CHECK: `grep -n "Дополнение K54" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; `test_opisanie_polej_polnoe_i_v_dokumente` passed (в G3 и G5) — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K54; каждый ≤ 500 строк
EVIDENCE: изменены `variant.py` (500; освобождены две строки: пустая строка docstring и `pass` у `VariantOshibka` в одну строку), `razryv_otkr.py` (326), `variant_proverki.py` (63), `storony.py` (87), `vnutridnevnye.py` (166), `oborot_rang.py` (89), `DVIZHOK.md`; новые `porog_likvid.py` (79), `polosa_chas.py` (132), `polosa_den.py` (122), `obshchee_k54.py` (72), `tests/kontr_pr_k54.py`, `tests/test_kontr_pr_k54_*.py` (7 файлов), `GATES_K54.md`. Все ≤ 500. Дневной модуль вариантов — не потребовался (расчёт многодневной позиции — `vnutridnevnye.raschet`, как у K49) — ЗАКРЫТ

## G10 места вне владения (стоп и строка в отчёт)
CHECK: `grep -c "polosa_chas" moex_volatility/kontr/pravila/pokazateli_schet.py moex_volatility/kontr/pravila/svod_semejstv.py moex_volatility/kontr/pravila/ves.py`
EXPECT: перечень мест, не подключённых из-за владения
EVIDENCE: 0 / 0 / 0. Не подключено, нужен лист автору этих файлов: `pokazateli_schet.py` (импорт и кортеж блоков в `_baru`: добавить `polosa_chas`, `polosa_den` — без этого счёт вариантов с блоками невозможен), `svod_semejstv.py` (`BLOKI`, подписи семейств), `maks_pozicij.py` (список блоков), `ves.py` (`maks_signalov(p)`; обход — `obshchee_k54.proverit_ves`), `oborot.py` (проверка `otbor.oborot` не знает блоков; блоки K54 запрещены на стороне блока). Стоп по этим местам — ЗАКРЫТ как передача
