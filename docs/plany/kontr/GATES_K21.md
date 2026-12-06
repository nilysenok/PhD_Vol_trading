# GATES K21 — новые базы сигнала (06.12.2026)

Тесты: `tests/test_kontr_pr_k21_*.py` (`_baza`, `_chestnost`, `_hesh`, `_vorota`, `_otchet`). Запуск из корня копии `gl3v_kontr`.

## G1 `ostatok_beta`
CHECK: `python3 -m pytest tests/test_kontr_pr_k21_baza.py -q -k "beta"`
EXPECT: passed (известный ответ по МНК на окне до t−1; мутант «β включает бар t» пойман)
EVIDENCE: 5 passed — test_beta_znanyj_otvet_x_z_i_signaly, _tochnyj_ostatok…, _mutant_beta_vklyuchaet_bar_t_pojman, _net_bara_indeksa…; мутант внутри теста: `assert not …` на подмене `novye_bazy.beta`

## G2 `otnositelno_gruppy` (отрасли, пары)
CHECK: `python3 -m pytest tests/test_kontr_pr_k21_baza.py -q -k "gruppy or pary or fajly"`
EXPECT: passed (среднее соседей без самой бумаги; пара: длинная по одной и короткая по другой в один бар; мутант «сама бумага в среднем» пойман; состав файлов = карточке)
EVIDENCE: passed (6 тестов: знанyj ответ, нет бара у соседа, нет соседа/группы, мутант, файлы = карточка, пары); мутант «сосед дня D внутри дня D» — в G5

## G3 `dohodnost`, `dohodnost_otn`
CHECK: `python3 -m pytest tests/test_kontr_pr_k21_baza.py -q -k "dohodnost"`
EXPECT: passed (z доходности; мутант «доходность t+1 в сигнале t»; ошибка загрузки при выходе «к средней»)
EVIDENCE: passed (3 знанных ответа/мутант + 6 параметризованных ошибок загрузки tip∈{z,peresechenie,doliya} × 2 базы)

## G4 `dop.cena_z`
CHECK: `python3 -m pytest tests/test_kontr_pr_k21_baza.py -q -k "cena_z"`
EXPECT: passed (известный ответ; мутант «cena_z не применяется» пойман)
EVIDENCE: passed (3 теста: известный ответ, мутант, вместе с новой базой и n_sil)

## G5 честность (порча баров после t: бумага, индекс, соседи; контроль значимости)
CHECK: `python3 -m pytest tests/test_kontr_pr_k21_chestnost.py -q`
EXPECT: passed
EVIDENCE: passed (16 случаев 1d × S1/S2, мутант «доходность t+1», 28 внутридневных (7 случаев × 4 пары ТФ), мутант «сосед дня D внутри дня D», контроль первого бара дня); в полном прогоне — `678 passed`

## G6 регресс: 27 файлов кругов 1–7 побайтно, хэши прежних вариантов
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta N --out <scratchpad>/k21/reg/N` для N=1…7; `cmp` каждого файла с `docs/plany/kontr/pravila/`; `python3 -m pytest tests/test_kontr_pr_k21_hesh.py -q`
EXPECT: 27 совпадений, 0 расхождений (18 файлов кругов 1–6, 9 файлов `KRUG_7*.csv`); тест хэшей passed
EVIDENCE: `ok=27 bad=0` (по каталогам: круги 1–6 — 18 csv, круг 7 — 9 csv); тест хэшей: 3 passed (168 карточек = хэш по правилу до K21)

## G7 ворота на синтетике с новой базой = прямой расчёт
CHECK: `python3 -m pytest tests/test_kontr_pr_k21_vorota.py -q`
EXPECT: passed
EVIDENCE: 6 passed (5 вариантов: ostatok_beta, otrasli, pary, dohodnost+тренд, otnositelno_indeksa+cena_z — Шарп S1/S2 обоих определений и обоих исполнений = schitat_variant; круг = прямой расчёт)

## G8 отчёт читает `_div_sdvig`
CHECK: `python3 -m pytest tests/test_kontr_pr_k21_otchet.py -q`
EXPECT: passed (мутант «всегда старый файл» пойман)
EVIDENCE: 7 passed (оба файла → div; только div; только старый; мутант; E02/E03/E06/E11 на настоящих csv из docs)

## G9 все тесты `test_kontr_pr_*` зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q`
EXPECT: passed, 0 failed (579 прежних + новые)
EVIDENCE: `678 passed in 54.58s` (579 + 99 новых)

## G10 границы
CHECK: `git status --short`
EXPECT: только файлы владения K21; счёт круга 8 и ворота на настоящих данных не запускались
EVIDENCE: изменены `DVIZHOK.md` (только добавлен раздел «Дополнение K21»), `dannye_tf.py`, `otchet.py`, `signaly.py`, `variant.py`; новые — `novye_bazy.py`, `proverka_k21.py`, `gruppy/*.csv`, 5 тестов, этот файл (`moex_volatility/kontr/out/` — не мой, был untracked до работы). Круг 8 не считался; ворота — только синтетика во временных каталогах; пробные варианты T21a–f вне списка H (разработка ≤ 2021, числа не записаны).
