# GATES K19 — основное определение «с дивидендами» в круге и воротах, замок с хэшами, DSR, сценарий отчёта (без счёта на воротах)

Задание: `docs/plany/kontr/zadaniya/K19_dividendy_vorota_otchet.md`. Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить.
Файл записан до первой правки кода. `EVIDENCE` — вывод команд от 06.12.2026 после последней правки `pravila/*.py` (`sha_koda` = `1b45904ec0e3b572e0e931c348184fe14cce4e80fa865b8611e1c8d363ef7069`).
Итог: закрыто 7 из 8; **G7 не закрыт** (6 прежних тестов утверждают отменённое поведение, не правились) — это «передача», не «готово».

## G1 — парный счёт круга: известный ответ, мутант
CHECK: `python3 -m pytest tests/test_kontr_pr_k19_krug.py -q`
EXPECT: зелёные: без ключа файлы круга прежние (три файла); с ключом основное = прежний расчёт варианта с `dividendy = true`, справочное = с `false` (побайтно), № попыток одинаковы; `_poloviny`, `_bezdiv_poloviny`, `_momenty` — формат и числа по известному ответу; мутант «справочное считается с дивидендами» пойман; неизвестное значение ключа — ошибка.
EVIDENCE: `7 passed in 3.32s` (закрыт)

## G2 — ворота: оба определения, моменты, сверка отсечки (синтетика)
CHECK: `python3 -m pytest tests/test_kontr_pr_k19_vorota.py -q -k "not zamok"`
EXPECT: зелёные: один прогон на синтетике даёт `VOROTA_<id>{,_gody,_tikery,_tikery_gody}`, их `_bezdiv`-двойники, `_momenty`, `_div_sverka`; одна строка реестра; сверка по известному ответу (4 выплаты, медиана 0,75, доля в 0,5–1,5 = 0,5; выплаты до и после ворот не входят), дат выплат в файле нет.
EVIDENCE: `4 passed, 9 deselected in 2.07s` (закрыт)

## G3 — замок сверяет три хэша, мутант
CHECK: `python3 -m pytest tests/test_kontr_pr_k19_vorota.py -q -k zamok`
EXPECT: зелёные: подмена `sha_koda`, `sha_dannyh` или `sha_varianta_json`, отсутствие любой из трёх строк, изменённая после проверки карточка — отказ до выдачи токена и до чтения данных (реестр не создан / не изменён, `zagruzit` не вызывалась); совпадение — открытие; «не подтверждено» — отказ; мутант «хэш не сверяется» пойман.
EVIDENCE: `9 passed, 4 deselected in 2.34s` (закрыт)

## G4 — DSR: пример авторов и границы
CHECK: `python3 -m pytest tests/test_kontr_pr_k19_dsr.py -q`
EXPECT: зелёные: пример Бейли — Лопеса де Прадо → DSR ≈ 0,9004 (допуск 0,001); N = 1 → SR₀ = 0 и DSR = PSR против нуля; рост N снижает DSR; нормальный ряд; моменты ряда по ручному счёту.
EVIDENCE: `9 passed in 0.19s` (закрыт; пример авторов сошёлся без подгонки при годе в 250 дней, как у авторов)

## G5 — отчёт: ширина ≤ 60, три числа, не читает данные ворот
CHECK: `python3 -m pytest tests/test_kontr_pr_k19_otchet.py -q`
EXPECT: зелёные: строки блоков ≤ 60; попытки и открытия нарастающим итогом, 258 попыток К-014 отдельной строкой; DSR при N = все попытки и N = открытиям (независимый счёт); доля знака с числителем и знаменателем; оговорка; `SVOD_OTKRYTIJ.csv`; C08 — нормальное приближение с пометкой; ни один `open`/`read_csv` не трогает `out/pravila/vorota`, прямая попытка — `PermissionError`; мутант «N в поправке = 1» пойман.
EVIDENCE: `8 passed in 0.71s` (закрыт)

## G6 — регресс 18 файлов побайтно и половины круга 5
CHECK: `bash scratchpad/k19/regress_k19.sh 1 2 3`, `... 4 5 6`; затем `krug --karta 5 --out scratchpad/k19/par5 --varianty scratchpad/k19/kart5` (копия карточек с ключом) и `python3 scratchpad/k19/sverka_poloviny.py scratchpad/k19/par5`
EXPECT: `cmp` молчит по 18 парам; `KRUG_5_bezdiv{,_gody,_tikery}.csv` = `KRUG_5{,_gody,_tikery}.csv` побайтно; `_bezdiv_poloviny` = `KRUG_5_poloviny.csv` (E01–E14) ≤ 1e-9.
EVIDENCE: `identichen` × 9 + `ITOG BAD=0` (круги 1–3); `identichen` × 9 + `ITOG BAD=0` (круги 4–6); `KRUG_5_bezdiv.csv == KRUG_5.csv побайтно: True` (и `_gody`, `_tikery`); `строк в старом (E01–E14): 168 в новом: 168 совпало по ключу: 168 только в одном: 0`; `max |Δ Шарп| = 0.0 ; max |Δ дней| = 0`; `ITOG BAD= 0` (закрыт; числа пересчёта с дивидендами в документы не писались, каталог — scratchpad)

## G7 — все тесты `tests/test_kontr_pr_*.py` зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q`
EXPECT: все зелёные, ни один существующий тест не изменён.
EVIDENCE: `6 failed, 501 passed` — **НЕ ЗАКРЫТ**. Падают прежние тесты ворот на синтетике: `test_kontr_pr_vorota.py::{test_uspeshnoe_otkrytie_pishet_reestr_i_tablicy_i_ne_ostavlyaet_token, test_povtornoe_otkrytie_otkazyvaet_i_ne_perezapisyvaet, test_stroka_reestra_pishetsya_do_chteniya_dannyh}`, `test_kontr_pr_k14.py::test_irao_vorota_idut_cherez_tot_zhe_istochnik`, `test_kontr_pr_k17_den.py::test_vorota_schitayut_variant_s_den_osnovnaya_tem_zhe_kodom`, `test_kontr_pr_k18_ansambl.py::test_vorota_schitayut_variant_s_ansamblem_tem_zhe_kodom`. Причины (диагностика с отключённым замком, плагин в scratchpad): (1) `VERIFY_<id>.md` фикстур без строк хэшей — замок по заданию отказывает; (2) основное определение ворот подаёт настоящую `dividendy.csv` на синтетические цены → `ValueError: дивиденд … не меньше цены`. Оба — отменённое блоком поведение; тесты не правились (запрет). Остальные 501 зелёные. Нужно решение дирижёра: поручить автору тестов обновить фикстуры (строки хэшей в `VERIFY`, `sobytiya_tablica=` в `vorota.zapusk`).

## G8 — состав изменений, ворота не запускались
CHECK: `git status --short` и `wc -l docs/plany/kontr/pravila/VOROTA_REESTR.csv`
EXPECT: изменены/новые только `moex_volatility/kontr/pravila/*.py`, `tests/test_kontr_pr_k19_*.py`, `DVIZHOK.md` (раздел «Дополнение K19»), `GATES_K19.md`; `KARTOCHKA_7.md` — дирижёра; `moex_volatility/kontr/out/` — был до начала; в реестре заголовок + одна строка C08.
EVIDENCE: изменены `DVIZHOK.md`, `dannye_tf.py`, `krug.py`, `vorota.py`; новые `GATES_K19.md`, `dsr.py`, `otchet.py`, `otchet_tablica.py`, `para.py`, четыре `tests/test_kontr_pr_k19_*.py`; `KARTOCHKA_7.md`, `moex_volatility/kontr/out/` — не мои; реестр: `2` строки (заголовок + C08); `VOROTA_C08*` без изменений (`git diff --stat` пуст) (закрыт)
