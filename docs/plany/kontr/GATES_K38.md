# GATES K38 — движок круга 25: `razryv_otkr.otn_10`, `otbor.oborot` (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K38_krug25_dvizhok.md` (форма — `K37_K32c.md`, `K36_krug23_dvizhok.md`, `K35_krug22_dvizhok.md`). Контракт: `KARTOCHKA_25.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k38_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `105 passed` (`_otn10` 18, `_oborot` 19, `_chas` 6, `_hesh` 3, `_oshibki` 35, `_chestnost` 6, `_mutanty` 18) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле: otn_10, oborot)
CHECK: `python3 -m pytest tests/test_kontr_pr_k38_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман: результат известного ответа на мутанте отличается от правильного)
EVIDENCE: `18 passed` = 10 мутантов `otn_10` (вход на первом баре, цель с бара входа, знак g^отн в уровне, уровень от закрытия прежнего дня, g^инд со знаком плюс, закрытие дня D вместо предыдущего у индекса, открытие первого бара бумаги / индекса вместо 10:00, нет бара бумаги / индекса не проверяется) + 8 мутантов `oborot` (verh/niz наоборот, текущий день в окне, граница ранга включена, недопущенные в ранге, нет множителя VTBR, среднее вместо медианы, допуск не применён в `razryv_otkr`, не применён в дневном движке) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 0 failed (было 2876 passed) + новые
EVIDENCE: `1 failed, 2980 passed` (210 с). Красный — прежний тест `tests/test_kontr_pr_k25_oshibki.py::test_hesh_kartochek_bez_rang_raven_prezhnemu` (A01.json): его независимая функция `hesh_do_k25` строит эталон из `asdict(v)` и не знает, что `otbor.oborot = null` в хэш не входит (чистит только `dop` и верхние поля); проверено: с удалением `otbor.oborot` из эталона хэш совпадает с реальным. Реальные хэши не изменились (G4, G5). Тест не правил — чинит его владелец (одна строка: `d[sid]["otbor"].pop("oborot", None)`) — ОТКРЫТ: прежний тест красный, не мой код

## G4 регресс кругов 1–24 побайтно
CHECK: `sh <scratchpad>/regress.sh 1 24 <scratchpad>/reg38` (1–12 и 13–24 двумя запусками)
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–12: `sravneno fajlov: 72; plohih priznak: 0`; 13–24: `sravneno fajlov: 114; plohih priznak: 0` (всего 186) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит
CHECK: `python3 -m pytest tests/test_kontr_pr_k38_hesh.py tests/test_kontr_pr_k37_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `5 passed` (`k38_hesh` 3 — хэш вариантов карточек 1–24 равен записанному в `KRUG_<N>.csv`, `null` не входит, значение меняет; `k37_hesh` 2) — ЗАКРЫТ

## G6 честность: порча будущих баров (индекс после 10:00, оборот текущего дня) не меняет сигнал; порча прошлого — меняет
CHECK: `python3 -m pytest tests/test_kontr_pr_k38_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `6 passed` (бумага / индекс после 10:00 дня D и дни после — сигнал тот же; открытие бара 09:50 индекса не входит; порча бара 10:00 бумаги / индекса и закрытия вчерашнего дня индекса — сигнал меняется; объём дня D в меру не входит, порча объёма истории — допуск меняется) — ЗАКРЫТ

## G7 дневные фильтры на часовых барах (`i06_chas`): варианты допустимы движком; фильтр берёт последнее закрытое дневное значение; порча дневного бара текущего дня сигнал не меняет
CHECK: `python3 -m pytest tests/test_kontr_pr_k38_chas.py -q -p no:cacheprovider` + пробный прогон временного JSON (scratchpad `probe38`)
EXPECT: passed; прогон отрабатывает; иначе — СТОП, строка в отчёт первой
EVIDENCE: `6 passed` (`_chas`); пробный прогон ZZ38E (1h, AC05) / ZZ38F (4h, AC08): сделок S1 / S2 2316 / 2308 и 371 / 371 — движок принимает, дневные фильтры на часовом баре берут последнее закрытое дневное значение (`izvestnyj_den`; порча дневного бара D не меняет фильтры и `sig` баров дня D, бары D + 1 — меняет) — ЗАКРЫТ

## G8 единицы объёма: проверено на данных разработки (< 2022) и записано в `DVIZHOK.md`, «Дополнение K38»
CHECK: сверка `value / (close · volume)` по 5 бумагам за 2018 (скрипт в scratchpad, фильтр `begin < 2019`)
EXPECT: объём в штуках (отношение 1,0), исключение — известное
EVIDENCE: SBER, IRAO, AFLT, MTLR: медиана 1,000 (мин 0,978, макс 1,019) — объём в штуках; VTBR: 0,0002 = 1/5000 (цена ×5000 в данных, объём в акциях) — рублёвый оборот close·volume завышен в 5000 раз; в движке делитель 5000 для VTBR — ЗАКРЫТ

## G9 файлы кода ≤ 500 строк; сборка
CHECK: `wc -l` и `python3 -m py_compile` по изменённым и новым `.py`
EXPECT: каждый ≤ 500, код возврата 0
EVIDENCE: variant.py 500, razryv_otkr.py 194, razryv_indeks.py 68, oborot.py 97, vnutridnevnye.py 150, pokazateli_schet.py 238, variant_proverki.py 41; тесты ≤ 152; `py_compile` по всем — код 0 — ЗАКРЫТ

## G10 пробный прогон на разработке (JSON вне репозитория, scratchpad `probe38`)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 99 --out <scratchpad>/probe38_out --varianty <scratchpad>/probe38` (`otn_10` на S1 и S2; I06 + `otbor.oborot` `verh` и `niz`; X11 + `otbor.oborot`; `i06_chas` 1h и 4h)
EXPECT: сценарий отрабатывает, число сделок > 0 у каждого; числа Шарпа в отчёт не выносить
EVIDENCE: отработал (1,8 / 1,0 / 0,3 / 1,1 / 0,7 / 0,4 с); сделок S1 / S2: ZZ38A (`otn_10`, `maks_signalov` 5) 60 / 1658, ZZ38B (I06 + `oborot` verh 8) 83 / 83, ZZ38C (niz 9) 132 / 132, ZZ38D (X11 + `oborot` verh 8) 33 / 802, ZZ38E 2316 / 2308, ZZ38F 371 / 371 — ЗАКРЫТ

## G11 владение
CHECK: `git status --short`
EXPECT: только файлы из владения K38 + `out/`
EVIDENCE: изменены `razryv_otkr.py`, `razryv_indeks.py`, `vnutridnevnye.py`, `pokazateli_schet.py`, `variant.py`, `variant_proverki.py`, `DVIZHOK.md`; новые `oborot.py`, `tests/kontr_pr_k38.py`, `tests/test_kontr_pr_k38_*.py`, `GATES_K38.md`; прочее — `out/` — ЗАКРЫТ
