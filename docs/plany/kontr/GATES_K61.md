# GATES K61 — движок круга 44: `razryv_otkr.dobor`, `razryv_otkr.tolpa`; проверка сборки с членом AR01 (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K61_K15_44.md` (форма — K60/K59/K56/K50; `cel2` — образец сделки из двух частей). Контракт: `KARTOCHKA_44.md`, «Определение новых полей (контракт до счёта)». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.
Совместимость обязательна: каждое поле — вместе с `ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov` (база AR01).

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `203 passed in 14.06s` (`_dobor` 17, `_tolpa` 26, `_chestnost` 23, `_schet` 7, `_sovmestimost` 11, `_sborka` 8, `_mutanty` 18, `_oshibki` 86, `_hesh` 7) — ЗАКРЫТ

## G2 мутанты падают (≥ 3 на поле): `dobor` — добор в баре входа, добор позже бара 16:00, два добора, L и цель в одном баре, без комиссии добавленной части, уровень от цены открытия вместо E; `tolpa` — во все дни, слабейшие вместо сильнейших, запас до выбора, ранг не по |z| (по разрыву в цене)
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `18 passed` = известные ответы настоящего кода (2) + мутанты `dobor` 6 (в баре входа, позже 16:00, два добора, L и цель в одном баре, уровень от открытия дня, всегда по уровню) + 5 в `raschet` добавленной части (без комиссии входа, без комиссии выхода, позиция затирает, часть — отдельная сделка, бар входа сделки заменён баром добора) + мутанты `tolpa` 5 (во все дни, слабейшие, ранг по разрыву, ничья по обратному алфавиту, запас до выбора) — ЗАКРЫТ

## G3 `dobor`: экспозиция, оборот, комиссия, исход дня `ves.posle`, число сделок
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_dobor.py tests/test_kontr_pr_k61_schet.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `24 passed` (17 + 7): уровень от E (e = 1 отличает E от открытия дня), G в цене, не в баре входа, не позже 16:00 (бары 37 / 38), один добор, L и цель в одном баре, короткая зеркально; позиция 1,0 → 1,3, комиссия 2 · (1 + 0,3) · comm, доход 0,3 · ln(выход / L), строка сделки одна с баром основного входа; исход дня `posle` с добором; вес `posle` умножает обе записи; число сделок не меняется — ЗАКРЫТ

## G4 `tolpa`: ранг по |z| (окно 20) у S1 и S2, дни n > `maks_signalov`, прочие отборы после выбора
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_tolpa.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `26 passed` (оба исполнения, S1 и S2, brat 1/2/3/5; n = 5 и 3 — прежнее поведение; n = 6 и граница `maks_signalov` 6; ничья по алфавиту; ранг по z, не по разрыву в цене; запас до цели после выбора, выбывший не заменяется; `bez_bumag`; z равен z сигнала `sila = z`) — ЗАКРЫТ

## G5 весь набор `test_kontr_pr_*` (`k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка (до K61 было 7611 passed, из них 7 тестов `k52`)
EVIDENCE: `7807 passed, 7 deselected in 367.95s (0:06:07)` (= 7604 прежних + 203 новых; прежние тесты не правились) — ЗАКРЫТ

## G6 регресс кругов 1–43 побайтно (`sh docs/plany/kontr/instrumenty/regress.sh A B <tmp>`, три части параллельно)
CHECK: `regress.sh 1 14`; `15 28`; `29 43`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–14: `sravneno fajlov: 90; plohih priznak: 0`; 15–28: `136; 0`; 29–43: `150; 0` (всего 376 файлов, расхождений 0); прогон начат после последней правки движка, кроме проверки `tolpa.proverit` на `otbor_po_itogu` (добавлена во время прогона; при `tolpa = null` возврат до проверки — на круги 1–43 не действует) — ЗАКРЫТ

## G7 хэши прежних вариантов не изменились; `null` новых полей не входит в хэш, значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_hesh.py tests/test_kontr_pr_k61_oshibki.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `93 passed` (входят в G1): хэш каждого варианта кругов 1–43 (≥ 500) равен записанному; `null` каждого поля и обоих не входит; 12 значений (6 записей × 2 стратегии) входят и различны; ошибки загрузки: значения, ключи, `brat` > `maks_signalov`, проверка загрузки `mnozhitel · (1 + dolya) · maks_signalov ≤ 17` (граница 17 включена), несовместимости — ЗАКРЫТ

## G8 честность: порча баров после решения не меняет добор и выбор людных дней
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `23 passed`: добор — порча баров после бара добора и трёх будущих дней × 2 исполнения × 5 зёрен; выбор людных дней — порча баров 2…11 дня D и трёх будущих дней × 2 исполнения × 5 зёрен; контроли: порча решающего бара и открытия первого бара решение меняет — ЗАКРЫТ

## G9 общий счёт = прямой вызов блока; совместимость с базой AR01
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_schet.py tests/test_kontr_pr_k61_sovmestimost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `18 passed` (входят в G1): `pokazateli_schet.barnye_ryady` = `razryv_otkr.baru` × `mnozhitel` (1 и 1,8) для `dobor` и `tolpa`; база AR01 с каждым полем (`porog_storon`, `zapret_korotkih`, `zapas_do_celi`, `ili`, `ves.posle`, `maks_signalov`); n по порогам сторон; `pokazateli_schet.py` не менялся — ЗАКРЫТ

## G10 сборка: блок `sborka` принимает членом AR01 (`ves`, `ves.posle`, `zapas_do_celi`, `zapret_korotkih`) рядом с I06; ряд суммы = ряд AR01 + w · ряд I06
CHECK: `python3 -m pytest tests/test_kontr_pr_k61_sborka.py -q -p no:cacheprovider`; на разработке — `PYTHONPATH=. python3 <scratchpad>/k61/probe_sborka.py <scratchpad>/k61/karta`
EXPECT: passed; сверка суммы рядов на разработке — расхождение ≤ 1e-12; число сделок сборки названо
EVIDENCE: `8 passed` (синтетика: w 0,25 и 1,0 × {AR01, +`dobor`, +`tolpa`}, net / комиссия / доход / позиция по бумагам и дням = Σ ves · член, портфель суммы = AR01 + w · дневной, число сделок = Σ ves · n); разработка (AR01 + 0,5 · I06): макс. расхождение портфеля 1,7 · 10⁻¹⁸ (1709 дней, S1 / S2, оба исполнения); сделок сборки S1 / S2: 176,5 / 171,5 (закрытие t) · 168,5 / 163,5 (следующий бар) = AR01 (68 / 63 · 60 / 55) + 0,5 · 217. ОГРАНИЧЕНИЕ (вне владения): сборка считает членов при одном `e`; «разрыв — следующий бар, I06 — закрытие t» требует правки `sborka_zagruzka.py` / `sborka_schet.py` — строка в отчёт и в `DVIZHOK.md` — ЗАКРЫТ (с ограничением)

## G11 `krug --karta` на временной карточке с каждым новым полем и со сборкой (временные JSON вне репозитория)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 9999 --out <scratchpad>/k61/out9999 --varianty <scratchpad>/k61/karta` (`TDB` — `dobor` (AV02), `TTL` — `tolpa` (AV05), `TSB` — сборка AR01 (вес 1) + I06 (вес 0,5))
EXPECT: код возврата 0; файлы `KRUG_9999*.csv` созданы
EVIDENCE: вывод `TDB: 1.6 с`, `TTL: 1.0 с`, `TSB: 2.3 с`; 11 файлов `KRUG_9999*.csv` (в том числе `_sborka.csv`); сделок S1 / S2 («закрытие t» · «следующий бар»): `TDB` 68 / 63 · 60 / 55, `TTL` 70 / 65 · 62 / 57, `TSB` 176,5 / 171,5 · 168,5 / 163,5 — как у пробного прогона G12 и G10 — ЗАКРЫТ

## G12 пробный прогон на данных разработки (временные словари; только числа): сделок S1 / S2 по AV01–AV06, оба исполнения; с добором (AV01–AV03); людные дни и добавленные сделки (AV04–AV06)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k61/probe_schet.py`
EXPECT: числа по каждому варианту; AR01 совпадает с карточкой (60 · 55); число сделок `dobor` равно AR01
EVIDENCE: AR01 68 · 60 / 63 · 55; AV01–AV03 — те же; с добором (S1 «закрытие t» · «следующий бар» / S2): AV01 23 · 19 / 21 · 17, AV02 16 · 11 / 14 · 10, AV03 5 · 4 / 5 · 4; людный день на разработке один (n = 16); добавлено сделок AV04 +1, AV05 +2, AV06 +3 у обеих стратегий (S1 69 · 61 / 70 · 62 / 71 · 63; S2 64 · 56 / 65 · 57 / 66 · 58) — ЗАКРЫТ

## G13 `DVIZHOK.md`, «Дополнение K61»; описание полей полно
CHECK: `grep -n "Дополнение K61" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente_k61`; `test_opisanie_polej_polnoe_i_v_dokumente` (прежний)
EXPECT: раздел есть; тесты passed
EVIDENCE: раздел есть (в конце файла); тесты passed (в G1 и G5): три пути полей описаны и есть в документе — ЗАКРЫТ

## G14 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K61; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (386), `vnutridnevnye.py` (189; одна строка `raschet`), `variant_proverki.py` (63), `DVIZHOK.md`; новые `dobor.py` (65), `tolpa.py` (76), `tests/kontr_pr_k61.py`, `tests/test_kontr_pr_k61_*.py` (9 файлов ≤ 146 строк), `GATES_K61.md`; `variant.py`, `ves*.py`, `pokazateli_schet.py`, `sborka*.py` не менялись; в статусе также неотслеживаемый `moex_volatility/kontr/out/` (вне владения, не трогался) — см. итог команды в отчёте — ЗАКРЫТ
