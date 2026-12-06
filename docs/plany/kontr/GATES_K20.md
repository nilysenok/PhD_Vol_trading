# GATES K20 — три среза результата в воротах, шкала «в год» по календарным годам, отчёт в двух периодах (без счёта на воротах)

Задание: `docs/plany/kontr/zadaniya/K20_periody_shkala.md`. Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить.
Файл записан до первой правки кода. `EVIDENCE` — вывод команд от 06.12.2026 после последней правки `pravila/*.py` (`sha_koda` = `19e2a3746305630e2157902a4444b6acccca5671b2a8f464aff1685b64cda89a`).
Итог: закрыто 7 из 7 по листу K20; в полном `tests/test_kontr_pr_*.py` остаются красными 6 прежних тестов ворот (отдельный исполнитель, см. G6).

## G1 — шкала: известный ответ, мутант
CHECK: `python3 -m pytest tests/test_kontr_pr_k20_shkala.py -q`
EXPECT: зелёные: G(4 полных года) = 4 ровно, G(год) = 1, 2015 с 27.03; доходность, сделки в год, Шарп пересчитаны руками; шкала 252 по умолчанию — прежние числа; мутант «деление на 252 при ключе календарной шкалы» пойман.
EVIDENCE: `9 passed in 4.23s` (закрыт)

## G2 — круг: ключ `shkala`, без ключа побайтно
CHECK: `python3 -m pytest tests/test_kontr_pr_k20_shkala.py -q -k krug`
EXPECT: зелёные: без ключа файлы прежние; с ключом все файлы круга в календарной шкале, `_momenty` со столбцом `let` и `sharpe_dnevnoj` = mean/std; другое значение ключа — ошибка до счёта.
EVIDENCE: `4 passed, 5 deselected in 2.98s` (закрыт; «без ключа побайтно» — G5 и `test_kontr_pr_k19_krug.py`)

## G3 — ворота: три среза одного расчёта, мутант
CHECK: `python3 -m pytest tests/test_kontr_pr_k20_vorota.py -q`
EXPECT: зелёные: сумма net срезов `2022_2025` и `2026_01_02` = `osnovnoj`; сделка относится к срезу по дню входа; позиция через границу года продолжается; формат файлов (столбец `srez`, пустые мера/планка у `2026_01_02`); мутант «срезы — отдельные прогоны» пойман.
EVIDENCE: `8 passed in 4.38s` (закрыт)

## G4 — отчёт: два периода рядом, строка 2026 не для выбора, ширина ≤ 60
CHECK: `python3 -m pytest tests/test_kontr_pr_k20_otchet.py tests/test_kontr_pr_k19_otchet.py -q`
EXPECT: зелёные: два периода рядом, строка «январь–февраль 2026», «лучший» не выбирается по ней (мутант пойман), ширина ≤ 60, пометка «шкала 252», столбец шкалы в `SVOD_OTKRYTIJ.csv`, C08 — «нет среза».
EVIDENCE: `13 passed in 1.09s` (закрыт)

## G5 — регресс 18 файлов побайтно
CHECK: `bash scratchpad/k19/regress_k19.sh 1 2 3`, `... 4 5 6` (`krug --karta N` во временные каталоги, `cmp` с `docs/plany/kontr/pravila/`)
EXPECT: `cmp` молчит по 18 парам.
EVIDENCE: `identichen` × 9 + `ITOG BAD=0` (круги 1–3); `identichen` × 9 + `ITOG BAD=0` (круги 4–6) (закрыт)

## G6 — тесты K19 + K20 зелёные, красные прежние названы
CHECK: `python3 -m pytest tests/test_kontr_pr_k19_*.py tests/test_kontr_pr_k20_*.py -q`; затем `python3 -m pytest tests/test_kontr_pr_*.py -q`
EXPECT: первая — зелёная; во второй красные — только прежние тесты ворот, перечисленные в «Дополнении K19»; любой другой — назван с причиной.
EVIDENCE: `59 passed in 15.24s`; полный: `6 failed, 573 passed` — красные ровно шесть из «Дополнения K19» (`test_kontr_pr_vorota.py` ×3, `test_kontr_pr_k14.py::test_irao_vorota_idut_cherez_tot_zhe_istochnik`, `test_kontr_pr_k17_den.py::test_vorota_schitayut_variant_s_den_osnovnaya_tem_zhe_kodom`, `test_kontr_pr_k18_ansambl.py::test_vorota_schitayut_variant_s_ansamblem_tem_zhe_kodom`), причина у всех: `Otkaz: замок: в VERIFY_<id>.md нет строки «sha_koda: <hex>»`; после исправления фикстур им понадобится и формат K20 (закрыт для листа K20)

## G7 — состав изменений
CHECK: `git status --short`; `wc -l docs/plany/kontr/pravila/VOROTA_REESTR.csv`
EXPECT: только файлы владения; реестр — одна строка C08 (+ заголовок).
EVIDENCE: изменены `metriki.py`, `pravila/{krug,otchet,otchet_tablica,para,pokazateli,pokazateli_schet,vorota}.py`, новый `pravila/srezy.py`, `DVIZHOK.md` (раздел K20), `tests/test_kontr_pr_k19_{otchet,vorota}.py`, новые `tests/test_kontr_pr_k20_*.py`, `GATES_K20.md`; чужие `GATES_K15_7a.md`, `KRUG_7_opredeleniya.md`, `varianty/G*.json`, `KARTOCHKA_7.json`, `test_kontr_pr_krug7_karta.py` не трогались; реестр: `2` строки (заголовок + C08), без изменений (закрыт)
