# GATES K39 — движок круга 26: `ves.mnozhitel`, `impuls.maks_signalov` (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K39_K40.md` (форма — `K38_krug25_dvizhok.md`, `K37_K32c.md`). Контракт: `KARTOCHKA_26.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k39_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `42 passed` (`_ves` 6, `_impuls` 9, `_hesh` 4, `_chestnost` 4, `_mutanty` 19) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле: ves.mnozhitel, impuls.maks_signalov)
CHECK: `python3 -m pytest tests/test_kontr_pr_k39_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `19 passed` = 6 мутантов `impuls.maks_signalov` (граница строгая, счёт только длинных, счёт коротких при «только длинные», счёт по первым трём бумагам, короткие / длинные торгуют при переполнении) + 6 мутантов умножения `ves` (комиссия / доход сделки не умножаются, бар входа умножается, позиции не умножаются, комиссия по барам не умножается, m − 1) + 4 мутанта ошибок загрузки (нет границы 17, граница 17 строгая, без `maks_signalov` разрешено, mnozhitel = 1 разрешён) + 3 теста на настоящих модулях — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` зелёный (было 3025 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (чужие красные K40 — назвать)
EVIDENCE: `3100 passed in 222.22s` (в том числе тесты K40, появившиеся к моменту прогона) — ЗАКРЫТ

## G4 регресс кругов 1–25 побайтно
CHECK: `sh <scratchpad>/regress.sh 1 12 …/reg39a` и `13 25 …/reg39b` параллельно
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–12: `sravneno fajlov: 72; plohih priznak: 0`; 13–25: `sravneno fajlov: 124; plohih priznak: 0` (всего 196) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит
CHECK: `python3 -m pytest tests/test_kontr_pr_k39_hesh.py tests/test_kontr_pr_k38_hesh.py tests/test_kontr_pr_k37_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: в полном прогоне G3 все passed; `k39_hesh` — хэш вариантов карточек 1–25 (≥ 410 вариантов) равен записанному в `KRUG_<N>.csv`, `null` не входит, значение меняет — ЗАКРЫТ

## G6 честность: порча будущих баров и чужих бумаг после момента решения не меняет сигнал `impuls` с `maks_signalov`
CHECK: `python3 -m pytest tests/test_kontr_pr_k39_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `4 passed` (бары после B и следующие дни у всех 17 бумаг; только чужие бумаги; контроль — порча бара решения чужой бумаги меняет число сигналов; входы разрыва с `ves` не зависят от баров после входа) — ЗАКРЫТ

## G7 варианты AD01–AD04 допустимы движком и считаются по карточке (сделок > 0)
CHECK: пробный прогон временных JSON из scratchpad `probe39` (`krug --karta 99 --varianty <probe39>`, данные разработки)
EXPECT: прогон отрабатывает, сделок S1 и S2 > 0 у каждого; иначе — правка в рамках листа с тестом
EVIDENCE: ZZ39A–D (AD01–AD04): сделок S1 / S2 = 79 / 2687, 79 / 999, 79 / 3140, 79 / 310; шесть показателей считаются, правок движка не потребовалось. Бонус: ZZ39E (AD05 с `ves` 3,4) — средняя сделка S1 3,637 % против 1,070 % без `ves` (× 3,4), экспозиция 0,337 % против 0,099 % (× 3,4); ZZ39G (AD09, `impuls` с `maks_signalov` 3): сделок 673 / 591 — ЗАКРЫТ

## G8 DVIZHOK.md, «Дополнение K39» (толкования); полнота описания полей
CHECK: `grep -n "Дополнение K39" docs/plany/kontr/pravila/DVIZHOK.md`; `python3 -m pytest tests/test_kontr_pr_variant.py tests/test_kontr_pr_k39_hesh.py -q -p no:cacheprovider`
EXPECT: раздел есть; passed
EVIDENCE: раздел есть; `30 passed` (полнота описания полей и абзац в DVIZHOK.md для `ves.mnozhitel`, `impuls.maks_signalov`) — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K39; каждый ≤ 500 строк
EVIDENCE: изменены `variant.py` (500), `variant_proverki.py` (48), `impuls.py` (129), `pokazateli_schet.py` (238), `DVIZHOK.md`; новые `ves.py` (55), `tests/kontr_pr_k39.py`, `tests/test_kontr_pr_k39_*.py` (5 файлов ≤ 112 строк), `GATES_K39.md`; `paket*.py`, `vorota_ustoj*.py` в статусе — правки K40 — ЗАКРЫТ
