# GATES K54b — подключение блоков `polosa_chas`, `polosa_den` к общему счёту (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K54b_podklyuchenie.md`. Не коммитить. Гейты записаны до первой правки; EVIDENCE — после прогона.

## G1 тесты k54b зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k54b_*.py -q -p no:cacheprovider`
EXPECT: все passed
EVIDENCE: `20 passed` (`_schet` 7, `_scenarii` 5, `_mutanty` 8) — ЗАКРЫТ

## G2 мутанты падают (≥ 4: блок не вызван; дневной блок как внутридневной; экспозиция одного дня; исполнения перепутаны)
CHECK: `python3 -m pytest tests/test_kontr_pr_k54b_mutanty.py -q -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `8 passed` = настоящий счёт ×2 + мутантов 6 (блок не вызван ×2; исполнения перепутаны ×2; дневной как внутридневной; экспозиция одного дня) — ЗАКРЫТ

## G3 сверка числа сделок общий счёт = прямой вызов блока
CHECK: `PYTHONPATH=. python3 <scratchpad>/k54b/sverka.py <tmp>` (данные разработки ≤ 2021; печатаются только числа сделок)
EXPECT: числа равны прямому вызову и цифрам K54
EVIDENCE: AO04-подобный S1 / S2: 3969 / 3599 (оба исполнения), прямой вызов — те же; AO07-подобный S1 / S2: 691 / 617 («закрытие t»), 691 / 618 («следующий бар»), прямой вызов — те же; K54 (G7): совпадает — ЗАКРЫТ

## G4 сквозной прогон `krug --karta` на временной карточке из двух временных JSON; `vorota` на синтетике не падает на новом блоке
CHECK: тот же сценарий (разработка, карточка AO04 + AO07 копиями, `opredelenie` s_dividendami, kalendarnaya) + `test_kontr_pr_k54b_scenarii.py`
EXPECT: выход есть, вариант с каждым блоком считан
EVIDENCE: на разработке записаны 9 файлов `KRUG_9937*.csv` (временный каталог); на синтетике: `krug` — 2 варианта × 2 исполнения, числа сделок = прямой счёт; `vorota` — оба блока, числа сделок = прямой счёт (`5 passed`) — ЗАКРЫТ

## G5 регресс кругов 1–36 побайтно
CHECK: `sh docs/plany/kontr/instrumenty/regress.sh 1 18 <tmp>`; `… 19 36 <tmp>` (параллельно)
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–18: `sravneno fajlov: 126; plohih priznak: 0`; 19–36: `sravneno fajlov: 180; plohih priznak: 0` — ЗАКРЫТ

## G6 полный прогон
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed
EVIDENCE: `5693 passed in 303.22s (0:05:03)`; красных нет (тест карточки 37 параллельного листа в этот момент зелёный) — ЗАКРЫТ

## G7 только владение
CHECK: `git status --short`
EXPECT: только файлы владения K54b
EVIDENCE: правки K54b: `pokazateli_schet.py`, `svod_semejstv.py`, `maks_pozicij.py`, `ves.py`, `vorota_ustoj.py` (одна строка перечня), `obshchee_k54.py` (одна точка: `proverit_ves` берёт `ves.maks_signalov`), `DVIZHOK.md`, `tests/kontr_pr_k54b.py`, `tests/test_kontr_pr_k54b_*.py` (3), этот файл. Блоки `polosa_chas.py`, `polosa_den.py`, `porog_likvid.py` и прежние тесты не менялись; `varianty/AO*.json`, `test_kontr_pr_krug37_karta.py` не тронуты — ЗАКРЫТ
