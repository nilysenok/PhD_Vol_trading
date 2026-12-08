# GATES K40e — пакет AL01 и готовность точной устойчивости (правила AK02 / AL01)

Задание: `docs/plany/kontr/zadaniya/K40e_paket_AK02.md`. Владение: `paket*.py`, `vorota_ustoj*.py`, `tests/test_kontr_pr_k40e_*.py`, выходы `PAKET_AL01*`, `USTOJCHIVOST_AL01_*` (вход пакета), этот файл.

Решения до работы:
- Сдвиги ворот (карточка 34): 8 — `maks_sig` 3 / 7, `porog_dl` 2,25 / 2,75, `porog_kor` 1,75 / 2,25, `cel` 0,25 / 0,75 (оба блока S1 и S2 сразу; сторона — только своя). 17 + 8 + 1 = 26 просмотров.
- Дополнительные шаги только на разработке (в файл `USTOJCHIVOST_<id>_dop.csv`, в ворота не идут): вес 1,0 / 2,2 / 3,4 (обеим стратегиям), без `ili` (S1).
- Набор сдвигов выбирается по признаку варианта (`razryv_otkr.porog_storon` не null), не по имени.

## G1 Пакет AL01 собран, повтор побайтно, ширина ≤ 60
CHECK: `python3 -m moex_volatility.kontr.pravila.paket_ustoj_razr --variant AL01 --out docs/plany/kontr/pravila && python3 -m moex_volatility.kontr.pravila.paket --variant AL01 --out docs/plany/kontr/pravila` дважды, `shasum PAKET_AL01*`; ширина — в `paket.proverit_shirinu`
EXPECT: файлы есть, хэши двух запусков равны, ошибок нет
EVIDENCE: два запуска paket_ustoj_razr + paket дали одинаковые shasum (PAKET_AL01*, USTOJCHIVOST_AL01*): SAME; proverit_shirinu без ошибки; тест test_paket_al01_povtor_pobajtno_i_shirina зелёный

## G2 Тесты k40e зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k40e_*.py -q -p no:cacheprovider`
EXPECT: passed, мутанты (≥ 3) падают
EVIDENCE: 15 passed; мутанты — сдвиг порога стороны меняет обе, просмотры после чтения, N поправки зашито — падают (тесты test_mutant_*)

## G3 Прежние тесты k3*, k4*
CHECK: `python3 -m pytest tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k4*.py -q -p no:cacheprovider`
EXPECT: passed (красные k51 — не мои, называются)
EVIDENCE: 1964 passed, 3 warnings (красных нет)

## G4 Прежние пакеты побайтно
CHECK: `git status --short docs/plany/kontr/pravila | grep -E "PAKET_(AC01|AF05|I06)"` пусто; `git diff --stat -- docs/plany/kontr/pravila/PAKET_AC01* PAKET_AF05* PAKET_I06*` пусто
EXPECT: пусто
EVIDENCE: пусто; тест test_paket_ustarevshih_ne_izmenilis (I06, AC01, AF05 побайтно) зелёный

## G5 git status — только владение
CHECK: `git status --short`
EXPECT: файлы владения (+ чужие правки K51 не мои)
EVIDENCE: мои: paket_ustoj.py, paket_ustoj_razr.py, vorota_ustoj_schet.py, tests/test_kontr_pr_k40e_ustoj.py, GATES_K40e.md, PAKET_AL01*, USTOJCHIVOST_AL01*; остальные M/?? (razryv_otkr, variant_proverki, ves, ves_storon, obshchee_k51, GATES_K51) — лист K51

## G6 Открытый период не читался
CHECK: ручной — сценарии `vorota`, `vorota_ustoj`, `para_smesh_vorota` на настоящих данных не запускались; `out/pravila/vorota/` не читался; `vorota_ustoj` проверен только на синтетике (`schitat=`-подмена, временный каталог)
EXPECT: строка в отчёте
EVIDENCE: сценарии ворот на настоящих данных не запускались; `out/pravila/vorota/` и данные ≥ 2022 не читались; пакет читает разработку и файлы `VOROTA_AL01*.csv`; `vorota_ustoj` — только синтетика с подменой `schitat`
