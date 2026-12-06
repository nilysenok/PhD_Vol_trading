# GATES K22 — ключ кэша статистик x (06.12.2026)

Копия `gl3-v-kontr`; задание `zadaniya/K22_klyuch_kesha.md`; расследование `pravila/RASSLEDOVANIE_KRUG_8.md`.

## G1 воспроизводящий тест падает до правки и проходит после
CHECK: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr && python3 -m pytest tests/test_kontr_pr_k22_kesh.py -q`
EXPECT: до правки — failed; после — passed
EVIDENCE: до правки `59 failed, 38 passed`; после правки (signaly.py:149) `97 passed in 7.60s`

## G2 все пары баз в обоих порядках = свежий источник; порядок вариантов в круге не меняет строк; мутант «ключ без базы» пойман
CHECK: `python3 -m pytest tests/test_kontr_pr_k22_kesh.py -q`
EXPECT: все passed
EVIDENCE: `97 passed` (90 упорядоченных пар, 4 последовательности S1/S2 × прямой/обратный порядок, круг abc/cba, мутант `test_mutant_klyuch_bez_bazy_lovitsya`, непустота эталонов)

## G3 ревизия кэшей — список с вердиктом по каждому (раздел «Дополнение K22» в DVIZHOK.md)
CHECK: `grep -c "Дополнение K22" docs/plany/kontr/pravila/DVIZHOK.md`
EXPECT: ≥ 1; в списке каждый ключ: полный/дефект
EVIDENCE: добавлен раздел; 10 строк таблицы, 1 дефект (`sma_x`/`std_x`, исправлен), остальные полные

## G4 регресс: krug --karta 1…7 во временные каталоги = 27 файлов docs/plany/kontr/pravila/ побайтно
CHECK: `krug --karta N --out <tmp>`, `cmp` по каждому файлу
EXPECT: 27 файлов, расхождений 0
EVIDENCE: `files=27 diffs=0`

## G5 все тесты kontr_pr зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q`
EXPECT: 0 failed
EVIDENCE: `1 failed, 836 passed`. Красный: `test_kontr_pr_k21_hesh.py::test_hesh_vseh_prezhnih_kartochek_ne_izmenilsya` (H07.json, хэш по правилу «до K21» отбрасывает поля новых баз; `varianty/*.json` теперь содержит карточки круга 8). Не связан с правкой: `variant.py` не импортирует `signaly` и не менялся. НЕ ЗАКРЫТ — тест существующий, править запрещено; передан дирижёру.

## G6 состав изменений
CHECK: `git status --short`
EXPECT: только файлы владения + чужие KRUG_8*, OTCHET_8.md, RASSLEDOVANIE_KRUG_8.md, zadaniya/*
EVIDENCE: изменены `signaly.py`, `DVIZHOK.md`; новые `GATES_K22.md`, `test_kontr_pr_k22_kesh.py`; прочее — чужое/неотслеживаемое (`moex_volatility/kontr/out/` — было до меня)
