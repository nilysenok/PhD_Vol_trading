# GATES V1 — HJ1, выбор по В1-Ж348 (03.12.2026)

Рабочий каталог — копия `PhD_Vol_trading_gl3v_lest`, ветка `gl3-v-lestnicy` (не коммитилась). Все CHECK — из корня копии, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Реестр: «закрыто 8 из 8».

## G1. Правило и раздел карточки записаны
- CHECK: `grep -n "^## 11" docs/plany/lestnicy/HJ1/LESTNICA.md; git diff -- docs/plany/lestnicy/HJ1/LESTNICA.md | grep -c '^-[^-]'`
- EXPECT: заголовок раздела 11 «Критерий по Ж-348 (отступление от В2, после просмотра результатов)»; удалённых строк 0
- EVIDENCE: `315:## 11. Критерий по Ж-348 (отступление от В2, после просмотра результатов)`; `0` (13 добавленных строк, прежний текст и пороги не менялись)

## G2. Прежние выходы не изменены
- CHECK: `git diff --stat -- docs/plany/lestnicy/HJ1/rezultat/STUPENI.csv docs/plany/lestnicy/HJ1/rezultat/RESHENIE.csv docs/plany/lestnicy/HJ1/rezultat/REZULTAT.md docs/plany/lestnicy/HJ1/rezultat/GODA_BUMAGI.csv docs/plany/lestnicy/HJ1/rezultat/MANIFEST.json docs/plany/lestnicy/HJ1/rezultat/GATES_R.md | wc -l`
- EXPECT: 0
- EVIDENCE: `0`

## G3. Расчётный код ступеней не менялся; изменение `spec.card_sha` объявлено
- CHECK: `git diff --stat -- models_v2/gl3v/lest_hj1/calc.py models_v2/gl3v/lest_hj1/b2.py models_v2/gl3v/lest_hj1/reg.py models_v2/gl3v/lest_hj1/ctl.py models_v2/gl3v/lest_hj1/out.py models_v2/gl3v/lest_hj1/run.py | wc -l`; `python3 -m models_v2.gl3v.lest_hj1.run --reg-check`
- EXPECT: 0; «зарегистрировано до счёта, результаты записаны: ok» (sha карточки регистрации 5159d720eea21f19 сверяется)
- EVIDENCE: `0`; `зарегистрировано до счёта, результаты записаны: ok`. Изменено: `spec.py` — только `card_sha()` (хэш карточки до раздела 11) и `CARD_TAIL`; `code_sha` пакета: было `289ade9d1a2cba57…` (MANIFEST.json), стало `8253e67a3c175761…`. Ряды не пересчитывались.

## G4. Таблица владельцу воспроизводится командой из рядов
- CHECK: `python3 -m models_v2.gl3v.lest_hj1.v1_out --check`
- EXPECT: `V1: таблица воспроизведена из рядов: ok`, код возврата 0
- EVIDENCE: `V1: таблица воспроизведена из рядов: ok` (запись — `--run`, существующие файлы не перезаписываются)

## G5. Прежние проверки листа и окна
- CHECK: `python3 -m models_v2.gl3v.lest_hj1.run --out-check; python3 -m models_v2.gl3v.lest_hj1.run --series-check`
- EXPECT: `решение пересчитывается из STUPENI.csv: ok`; `ряды в окне: ok`
- EVIDENCE: `решение пересчитывается из STUPENI.csv: ok`; `ряды в окне: ok`

## G6. Тесты
- CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj1_*.py`
- EXPECT: без красных; новые: `test_gl3v_lest_hj1_v1.py` (правило, 8 мутантов, sha карточки), `test_gl3v_lest_hj1_v1_real.py` (независимый пересчёт числа таблицы, мутант знака)
- EVIDENCE: `129 passed` (прежние 102 + 27 новых). Мутанты пойманы: недопущенная ступень без m выбрана; выбор по минимуму М17; порог устойчивости отсекает; ворота по dev; одна оценка допущена; переоценка реже 2 лет допущена; порядок по расположению строк; граница строго меньше; знак сравнения с R9 (реальные ряды).

## G7. 2026 не открывалась
- CHECK: `grep -rn "data/fwd\|OTL\|test_locked" models_v2/gl3v/lest_hj1/v1.py models_v2/gl3v/lest_hj1/v1_out.py | wc -l`; максимальная дата всех прочитанных рядов (R9, FINAL, ступени)
- EXPECT: 0; не позже 2025-12-31
- EVIDENCE: `0`; `2025-12-30`. Читались только `data/regen/gl3v/LEST/HJ1/*.parquet` и ряды выпуска из `FIX_h1.json` (R9 — `UPR11`, точная — `KAL.HARJ.KL1.*`).

## G8. Выбор и таблица владельцу
- CHECK: `head -1 docs/plany/lestnicy/HJ1/rezultat/V1/REZULTAT_V1.md`; `cut -d, -f2,8,10,11,12,13,14 docs/plany/lestnicy/HJ1/rezultat/V1/TABLICA_VLADELTSU.csv | tail -5`
- EXPECT: выбрана E2 (первая допущенная ступень с М17 full ≤ 0,4656); строки E2, K1E1, R9, FINAL, DJ
- EVIDENCE: см. `REZULTAT_V1.md`, первая строка: `Выбрана по В1-Ж348: E2 (UPR12.HJ1.E2), М17 full 0.3775 (ворота ≤ 0.4656), М17 dev 0.2847, запас к цели 21.4 %, параметров 4, оценок 12 на dev / 20 на full`.
