# GATES K27 — блок `razryv_div` (закрытие дивидендного разрыва), 06.12.2026

Задание: `zadaniya/K27_div_razryv.md`. Контракт: `pravila/KARTOCHKA_15.md`, «Определение нового блока». Все CHECK — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`.
Файлы тестов: `tests/test_kontr_pr_k27_*.py`. EVIDENCE — вывод команд, запущенных 06.12.2026 после завершения кода.

## G1 — событие, x, P0
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_sobytie.py -q -p no:cacheprovider`
EXPECT: все тесты passed (известный ответ: g, D, P0 = закрытие g−1, x; суммы выплат одного дня; выплата без бара отсечки; мутант «P0 — закрытие дня отсечки» пойман)
EVIDENCE: `10 passed in 0.49s`

## G2 — вход (`min_dolya`, `sdvig`, `min_razryv`, фильтры)
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_vhod.py -q -p no:cacheprovider`
EXPECT: passed; мутант «вход в день g при sdvig = 1» пойман
EVIDENCE: `18 passed in 0.54s`

## G3 — выход `uroven`: известный ответ руками, оба исполнения
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_uroven.py -q -p no:cacheprovider`
EXPECT: passed; мутанты «uroven по закрытию вместо high», «уровень в исправленных ценах» пойманы
EVIDENCE: `6 passed in 0.49s`

## G4 — выход `srednyaya`, `max_bar`, новая отсечка и событие в позиции
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_srednyaya.py -q -p no:cacheprovider`
EXPECT: passed; мутант «средняя по исправленным ценам» пойман
EVIDENCE: `7 passed in 0.48s`

## G5 — учёт дивиденда и неисправленные цены (`dividendy` true / false)
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_dohod.py -q -p no:cacheprovider`
EXPECT: passed; мутант «дивиденд начисляется позиции, открытой в день отсечки» пойман
EVIDENCE: `10 passed in 0.49s`

## G6 — честность (порча цен после t не меняет решений до t включительно, контроль значимости)
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_chestnost.py -q -p no:cacheprovider`
EXPECT: passed (в т. ч. мутант «решение смотрит на следующий бар» пойман)
EVIDENCE: `8 passed in 0.52s`

## G7 — кэш (общий источник в двух порядках = свежий)
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_kesh.py -q -p no:cacheprovider`
EXPECT: passed (56 упорядоченных пар из 8 вариантов; мутант «кэш событий по тикеру» пойман)
EVIDENCE: `58 passed in 2.04s`

## G8 — ошибки загрузки, хэш
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_oshibki.py -q -p no:cacheprovider`
EXPECT: passed (все пункты списка контракта; `razryv_div = null` не меняет хэш; хэши карточек кругов 1–14 = записанным)
EVIDENCE: `47 passed in 0.60s`

## G9 — регресс кругов 1–14 побайтно, хэши прежних вариантов
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta N --out <tmp>/krug_N` для N = 1…14 (разработка), затем `cmp` каждого файла с `docs/plany/kontr/pravila/<тот же файл>`; хэши — `test_kontr_pr_k27_oshibki.py::test_hesh_variantov_kartochek_1_14_raven_zapisannomu_v_tablicah`
EXPECT: все 14 запусков rc = 0; cmp без расхождений; хэши равны
EVIDENCE: `karta 1…14 rc=0` (все); `files=90 bad=0` (90 файлов `KRUG_<N>*.csv`, все побайтно равны; `KRUG_4_poloviny.csv`, `KRUG_5_poloviny.csv`, `KRUG_6_poloviny.csv` командой `krug` не создаются — их писали отдельным скриптом до K19, в сверку не входят); тест хэшей входит в `47 passed` G8

## G10 — круг и ворота на синтетике с блоком (= прямой расчёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_k27_vorota.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `4 passed, 4 warnings in 3.17s`

## G11 — все тесты `test_kontr_pr_*`
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 0 failed (было 1548 passed)
EVIDENCE: `1716 passed, 4 warnings in 122.26s (0:02:02)` (1548 прежних + 168 новых)

## G12 — владение файлами; счёт круга 15 и ворота на настоящих данных не запускались
CHECK: `git status --short`
EXPECT: только файлы владения (pravila/*.py, tests/*k27*, DVIZHOK.md, GATES_K27.md); чужое — изменения задания и параллельного проверяющего; `out/pravila/vorota` не читался, варианты Q01…Q14 не считались
EVIDENCE: изменены: `pravila/variant.py` (499 строк), `pravila/pokazateli_schet.py`, `docs/plany/kontr/pravila/DVIZHOK.md`, `tests/test_kontr_pr_k25_oshibki.py` (одна строка, см. отступление в отчёте); новые: `razryv_div.py`, `razryv_div_schet.py`, `tests/kontr_pr_k27.py`, `tests/test_kontr_pr_k27_*.py` (9 файлов), `GATES_K27.md`. Прочее в `git status` — не моё: правки файлов заданий `K27_div_razryv.md`, `V22_krug14_rang.md`, файлы проверяющего `GATES_V22.md`, `VERIFY_KRUG_14.md`, каталог `moex_volatility/kontr/out/` (был до начала работы). Настоящие данные: только разработка (регресс `krug --karta 1…14`, замер пробного варианта `ZZ27` вне Q во временном каталоге, счёт числа событий); ворота и `Q01…Q14` не запускались, `out/pravila/vorota` и `VOROTA_*` не читались.
