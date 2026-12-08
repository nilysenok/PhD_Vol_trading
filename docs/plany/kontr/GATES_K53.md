# GATES K53 — движок круга 36: `razryv_otkr.dolya_oborota`, `sila = atr` | `z_mad` | `polosa_mad`, `za_diapazon`, `ili.porog_storon` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K53_K15_36_K52.md` (форма — K51/K50/K49/K48). Контракт: `KARTOCHKA_36.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k53_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `221 passed` (`_dolya_oborota` 16, `_sily` 45, `_za_diapazon` 31, `_oshibki` 100, `_hesh` 7, `_mutanty` 22) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: `dolya_oborota` — оборот всего дня, m без ограничения сверху, без множителя веса в R; `atr` — день D в окне, только H − L; `z_mad`/`polosa_mad` — обычная σ, день D в окне; `za_diapazon` — сравнение с закрытием D−1, `dlinnye` действует на продажи)
CHECK: `python3 -m pytest tests/test_kontr_pr_k53_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `22 passed` = известные ответы на настоящем коде (3) + 19 мутантов: `dolya_oborota` 4 (оборот всего дня, m без ограничения сверху, R без множителя веса, оборот прошлого дня), `atr` 3 (день D в окне, только H − L, стороны перепутаны), `z_mad` / `polosa_mad` 5 (обычная σ, день D в окне — у каждой, без множителя 1,4826, средняя вместо медианы), `za_diapazon` 3 (сравнение с закрытием D−1, `dlinnye` действует на продажи, нестрогое сравнение), `ili.porog_storon` 2 (`ili` игнорирует свои пороги, пороги сторон перепутаны) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 5105 passed; тесты `k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка прогона
EVIDENCE: `5326 passed, 7 deselected in 282.14s (0:04:42)` (= 5105 + 221 K53; 7 deselected — тесты `k52`). Первый прогон дал 2 падения прежнего `test_kontr_pr_k48_mutanty.py` (мутанты ищут точный текст строк `storony.py`: `i = None if r.ili is None else replace(r.ili, porog=porog)`, `return s(r.porog_storon.dlinnye)[0], s(r.porog_storon.korotkie)[1]`): причина — мой код; поведение для вариантов без `ili.porog_storon` оставлено строками прежним (новая ветка вынесена в `signal_svoi_ili`), прежние тесты не правились; повторный прогон — зелёный — ЗАКРЫТ

## G4 регресс кругов 1–35 побайтно (`krug --karta N --out <tmp>` и `cmp` со всеми `KRUG_N*` в `pravila/`; `docs/plany/kontr/instrumenty/regress.sh` листа K52, три части параллельно)
CHECK: `sh docs/plany/kontr/instrumenty/regress.sh 1 12 <tmp>`; `… 13 24 <tmp>`; `… 25 35 <tmp>`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–12: `sravneno fajlov: 72; plohih priznak: 0`; 13–24: `114; 0`; 25–35: `110; 0` (всего 296 файлов, расхождений 0); выполнено после последней правки кода (`storony.py`) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей (и `ili.porog_storon`) в хэш не входит; значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k53_hesh.py tests/test_kontr_pr_k53_oshibki.py tests/test_kontr_pr_k51_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: хэш каждого варианта кругов 1–35 (≥ 500) равен записанному в таблицах (`test_hesh_variantov_kartochek_1_35_raven_zapisannomu_v_tablicah`); `null` каждого поля и всех сразу не входит; 5 значений × 2 стратегии, `ili.porog_storon` ×2 и 3 силы входят и различны; ошибки загрузки — `_oshibki` (100) — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет отбор и размер (контроли — меняет); порча баров после первого не меняет m
CHECK: `python3 -m pytest tests/test_kontr_pr_k53_*.py -q -p no:cacheprovider -k chestnost`
EXPECT: passed
EVIDENCE: `55 passed`: `atr`, `z_mad`, `polosa_mad` — 3 поля × 2 исполнения × 5 зёрен порчи (бары дня D с номера e + 2 и следующие дни; бар, цена входа, сторона и размер те же); `za_diapazon` — 2 стороны × 2 × 5; `dolya_oborota` — 5 зёрен (цены баров 1…11 дня D и объёмы баров после первого — m прежний), плюс оборот только первого бара (объём бара 1…11 и прошлого дня не меняют m); контроли: открытие дня D, вчерашний размах, размах окна, объём первого бара меняют результат — ЗАКРЫТ

## G7 пробный прогон на данных разработки (временные словари; только числа сделок S1 / S2, длинных / коротких, по AN01–AN11; для AN01–AN03 — средний m и доля сделок с m < 1)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k53/probe_schet.py`
EXPECT: числа сделок по каждому варианту
EVIDENCE: (27.03.2015–30.12.2021, с дивидендами; оба исполнения дают одно и то же; S1 / S2: всего (длинных / коротких)) AN01–AN03: 68 (22 / 46) / 63 (18 / 45); средний m (S1 / S2) 0,565 / 0,562, 0,407 / 0,400, 0,199 / 0,197; доля сделок с m < 1: 0,618 / 0,603, 0,765 / 0,762, 0,926 / 0,921. AN04 66 (18 / 48) / 63; AN05 70 (19 / 51) / 63; AN06 78 (27 / 51) / 63; AN07 145 (50 / 95) / 63; AN08 100 (34 / 66) / 63; AN09 68 (22 / 46) / 184 (46 / 138); AN10 53 (19 / 34) / 48 (15 / 33); AN11 65 (19 / 46) / 60 (15 / 45). AN07 и AN09 S2 — выше 150 (оговорка карточки; пороги не менялись) — ЗАКРЫТ

## G8 `DVIZHOK.md`, «Дополнение K53»; описание полей полно
CHECK: `grep -n "Дополнение K53" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; `test_opisanie_polej_polnoe_i_v_dokumente` passed (в G3 и G5) — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K53; каждый ≤ 500 строк; `variant.py` не менялся (500)
EVIDENCE: изменены `razryv_otkr.py` (322), `vnutridnevnye.py` (163), `variant_proverki.py` (61), `storony.py` (84), `ili.py` (56), `DVIZHOK.md`; `variant.py` не менялся (500); новые `dolya_oborota.py` (78), `sila_atr.py` (40), `sila_mad.py` (42), `za_diapazon.py` (35), `obshchee_k53.py` (17), `tests/kontr_pr_k53.py` (103), `tests/test_kontr_pr_k53_*.py` (6 файлов ≤ 175), `GATES_K53.md`; в статусе чужое (K52 и выходы): `docs/plany/kontr/instrumenty/`, `tests/test_kontr_pr_k52_instrumenty.py`, `GATES_K52.md`, `moex_volatility/kontr/out/` — не мои. Отступление от списка владения: изменены `storony.py` и `ili.py` (в списке есть), новых модулей больше названных (`obshchee_k53.py`) — ЗАКРЫТ
