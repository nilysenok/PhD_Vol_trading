# GATES K18 — поле `ansambl` (усреднение по сетке параметров) и карточки круга 6 в JSON (без счёта)

Задание: `docs/plany/kontr/zadaniya/K18_ansambl.md`. Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить.
Файл гейтов записан до первой правки кода; гейты и ожидания составлены до написания тестов и до регресса. `EVIDENCE` — вывод команд от 05.12.2026.

## G1 — поле `ansambl`, известный ответ
CHECK: `python3 -m pytest tests/test_kontr_pr_k18_ansambl.py -q -k "not mutant and not chestn and not vorota"`
EXPECT: зелёные: `ansambl = null` — умолчание, хэш варианта прежний, с `ansambl` другой; ансамбль из одного члена = обычный вариант побайтно (все ряды, сделки, шесть показателей, оба исполнения, S1 и S2, файлы `_gody` и `_tikery`); ансамбль из двух и четырёх членов = среднее отдельных прогонов по net и знаковой позиции (синтетика, оба исполнения, длинные и обе стороны); на разработке для одного пробного варианта вне списка F (3 бумаги) — то же; сделок всего = сумма сделок членов / N без округления; средняя сделка — по сделкам членов; «сделок в год» и экспозиция — по усреднённой дневной позиции; ошибки загрузки (с `parametry.rezhim` ≠ `postoyannye`, с `otbor.n_sil`, с `otbor.pribylnost`, более 50 членов, нечисловое поле, неизвестный путь, пустой список и др.); работает при `den = osnovnaya`, `vhod.baza = otnositelno_indeksa`, `dividendy = true`.
EVIDENCE: `26 passed, 5 deselected in 1.51s` (в файле 31 тест; отобраны: одного члена побайтно, двух членов, четырёх членов + дробное «сделок всего», одинаковые члены, `den = osnovnaya` + база + дивиденды, разработка (пробный ансамбль окно {30, 60} × порог {1,8; 2,2}, 3 бумаги, не пропущен), умолчание/хэш/порядок членов, 18 ошибок загрузки, допустимо и описано, 50 членов)

## G2 — два мутанта пойманы, честность
CHECK: `python3 -m pytest tests/test_kontr_pr_k18_ansambl.py -q -k "mutant or chestn"`
EXPECT: зелёные: мутант «комиссия считается по усреднённой позиции со взаимозачётом» и мутант «один член берёт параметр соседнего» (порог члена 1, окно члена 2) дают непустой список расхождений (на правке — пустой); порча баров после t не меняет net и позицию ансамбля до t включительно (оба исполнения, S1 и S2, обе стороны и тренд), контроль значимости порчи (после t результат меняется).
EVIDENCE: `4 passed, 27 deselected in 1.19s` (мутант комиссии; мутант соседа — две параметризации `porog`/`okno`; честность)

## G3 — регресс кругов 1–5 побайтно
CHECK: скрипт `regress.sh` (scratchpad `k18/`): `krug --karta N --out <tmp>/kN` для N = 1..5, затем `cmp <tmp>/kN/KRUG_N{,_gody,_tikery}.csv docs/plany/kontr/pravila/KRUG_N{,_gody,_tikery}.csv` (15 пар; `KRUG_{4,5}_poloviny.csv` — не выходной файл `krug`, не сверяется)
EXPECT: `cmp` молчит по всем 15 парам.
EVIDENCE: `krug 1…5 exit 0`; 15 строк «identichen KRUG_N{,_gody,_tikery}.csv», `ITOG BAD=0` (вывод — `scratchpad/k18/regress_out.txt`). Запуск после последней правки `pravila/*.py` (после запуска менялись только `DVIZHOK.md`, `KRUG_6_opredeleniya.md`, тесты и этот файл).

## G4 — 8 JSON = таблица карточки, тест
CHECK: `python3 -m pytest tests/test_kontr_pr_krug6_karta.py -q`
EXPECT: зелёные: `varianty/F01.json … F08.json` и `KARTOCHKA_6.json` (`popytka_nachalo` 281, 8 вариантов) загружаются; каждое поле набора правил равно ожиданию из текста `KARTOCHKA_6.md` (таблица «Варианты», раздел «Общие для всех вариантов»); члены ансамбля — число и значения из таблицы (9, 9, 18, 6, 18, 18, 18, 18); семейства `1d_otn_ans`, `1d_otn_ans_obe`, `1d_div`, `1d_cena_ans`; мутанты сверки пойманы; хэши восьми карточек различны.
EVIDENCE: `12 passed in 0.24s` (таблица и общие поля; по тесту на каждый F-файл — 8; точечные проверки и хэши; список `KARTOCHKA_6.json`; мутанты сверки пойманы)

## G5 — сценарий ворот с ансамблем на синтетике
CHECK: `python3 -m pytest tests/test_kontr_pr_k18_ansambl.py -q -k vorota`
EXPECT: зелёные: `vorota.zapusk` во временном каталоге на синтетике (токен, реестр, карточка во временном git, `den = osnovnaya`, ансамбль 6 членов) даёт те же числа, что прямой расчёт `schitat_variant` тем же кодом; `sdelok_vsego_*` в таблице — сумма сделок членов / 6, дробное.
EVIDENCE: `1 passed, 30 deselected in 1.06s`

## G6 — тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q`
EXPECT: 427 прежних + 31 + 12 новых, без падений.
EVIDENCE: `470 passed in 28.60s`

## G7 — владение файлами, счёт круга 6 не запускался
CHECK: `git status --short` и история команд сессии
EXPECT: изменены/добавлены только: `moex_volatility/kontr/pravila/{variant,pokazateli_schet,pokazateli,krug}.py`, новый `moex_volatility/kontr/pravila/ansambl.py`, раздел «Дополнение K18» в конце `DVIZHOK.md`, `varianty/F01.json … F08.json`, `varianty/KARTOCHKA_6.json`, `KRUG_6_opredeleniya.md`, `tests/test_kontr_pr_k18_ansambl.py`, `tests/test_kontr_pr_krug6_karta.py`, `GATES_K18.md` (+ прежнее `?? moex_volatility/kontr/out/`); `KRUG_*.csv`, прежние карточки, `KARTOCHKA_6.md`, `VOROTA_*` не тронуты; `krug --karta 6` не запускался; файлы кода ≤ 500 строк.
EVIDENCE: `git status --short`: изменены `DVIZHOK.md`, `pravila/{krug,pokazateli,pokazateli_schet,variant}.py`; добавлены `GATES_K18.md`, `KRUG_6_opredeleniya.md`, `varianty/F01.json … F08.json` (8), `varianty/KARTOCHKA_6.json`, `pravila/ansambl.py`, `tests/test_kontr_pr_k18_ansambl.py`, `tests/test_kontr_pr_krug6_karta.py`; прежнее `?? moex_volatility/kontr/out/`. `KRUG_*.csv`, `KARTOCHKA_6.md`, прежние карточки, `VOROTA_*` не тронуты. Запускались только `krug --karta 1…5` (регресс, во временные каталоги), пробный ансамбль вне списка F на разработке (замер времени, числа не записаны; скрипт в scratchpad) и сценарий ворот на синтетике во временном каталоге; `krug --karta 6`, ворота на настоящих данных, каталог ворот и `VOROTA_*` не использовались. Наибольший файл кода — `variant.py` (479 строк).

## Отступления
1. Файл гейтов — до первой правки кода (как требовало задание); исключений нет.
2. `ansambl` несовместим также с `otbor.pribylnost` (в задании названы только `parametry.rezhim` и `otbor.n_sil`): отбор по прибыльности делит расчёт по годам, как `parametry.rezhim`, в ансамбле не определён — ошибка загрузки вместо молчаливого игнора (`DVIZHOK.md`, K18). Отменяется в течение суток.
3. Время счёта 18 членов: 0,5 с на вариант (17 бумаг, оба исполнения, S1+S2; `DVIZHOK.md`, K18).
