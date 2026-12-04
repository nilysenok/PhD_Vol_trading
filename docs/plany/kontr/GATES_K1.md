# GATES K1 — воспроизведение подхода A (S1, S2) кодом c22a4b367

Копия: /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr, ветка gl3-v-kontr. Задание: docs/plany/kontr/zadaniya/K1_A.md. Отчёт: docs/plany/kontr/A/A_OTCHET.md.

## G1 вынесенный код равен git-объектам
CHECK: python3 -m pytest tests/test_kontr_a_vynos.py -q
EXPECT: passed; 4 файла v4_c22a = объектам c22a4b367 (git hash-object и побайтно), SHA256SUMS.txt верен
EVIDENCE: `6 passed in 0.37s` (rc 0). hash-object равен rev-parse c22a4b367:… у всех четырёх: 2048fe69…, 359fbee0…, 98e5eeb5…, 85d51470….

## G2 команда отрабатывает с нуля, rc 0
CHECK: NUMBA_CACHE_DIR=$PWD/moex_volatility/kontr/out/numba_fresh python3 -m moex_volatility.kontr.run_a --out moex_volatility/kontr/out/run3 --docs moex_volatility/kontr/out/docs3 --processy 6 ; echo rc=$?
EXPECT: rc=0, позиции A (S1, S2 × 17 × 2022–2025) записаны
EVIDENCE: rc=0; «позиции: 36042 строк, 11 с»; «клеток всего 136, полностью совпало (позиции и gross) 136»; чистый numba-кэш (каталог numba_fresh создан заново). run1, run2, run3 — кадры positions_A_kod.parquet равны друг другу (`DataFrame.equals` True ×3); A_SVODKA.csv из run3 побайтно равен основному (`cmp`).

## G3 позиции = эталон (число клеток из 136)
CHECK: вывод run_a «полностью совпало»; python3 -m moex_volatility.kontr.pokazat
EXPECT: 136 из 136
EVIDENCE: «клеток (стратегия, бумага, год): 136 полностью совпало: 136»; весь кадр (36 042 строки) равен S1/S2 из wf_positions_A.parquet (`equals` True); max |код − эталон| по шести показателям бумага×год = 0.

## G4 восемь показателей и корреляция = файлу результатов (1e-9) и = напечатанному после округления
CHECK: python3 -m moex_volatility.kontr.pokazat
EXPECT: расхождение ≤ 1e-9; совпадение с напечатанным
EVIDENCE: «G4 max |код − файл результатов|: 7.77e-16; max |код − дневные ряды|: 2.35e-14»; «совпало с напечатанным: 13 из 13» (12 показателей + корреляция 0,67). Оговорка: файлы результатов округлены (1–3 знака), сравнение после того же округления; Шарп избыточный — при ставке «потолок» (G5).

## G5 ставка воспроизводит total − excess
CHECK: python3 -m moex_volatility.kontr.stavka
EXPECT: максимум модуля разности по дням у выбранного кандидата ≤ 1e-9; иначе пометка «потолок»
EVIDENCE: НЕ ВЫПОЛНЕН как «воспроизводит»: fastbt_vladelec 3.699e-04, fig_4_0 3.699e-04, discovery_parquet 3.699e-04; «выбран: proizvedenie_iz_csv; статус: потолок». Использовано произведение из CSV (разрешено заданием, шаг 6), помечено «потолок», вынесено в отчёт. Гейт закрыт по ветке «иначе потолок», не по основному критерию.

## G6 тесты зелёные, мутанты пойманы
CHECK: python3 -m pytest tests/test_kontr_a_*.py -q
EXPECT: все passed
EVIDENCE: `32 passed in 4.31s` (rc 0); мутанты (метрики 8, граница 3, ставка 3, вынос 1, сверка 3 и др.) — каждый ловится `pytest.raises(AssertionError)` / явным assert; перечень — в A_OTCHET.md.

Реестр: закрыто 6 из 6; G5 — по запасной ветке («потолок»).
