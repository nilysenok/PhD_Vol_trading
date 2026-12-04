# GATES K2 (подходы B, C, D и команда пересчёта)

Рабочая копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Время — 04.12.2026.
Уточнение CHECK (не смысла гейтов): команды сверки названы по факту реализации — отдельного модуля `sverka_bcd` нет, сверка встроена в команду пересчёта (`pereschet`) и пишет `sverka_itog.csv`, `BCD_SVODKA.csv`.
Общий прогон для G1–G6: `python3 -m moex_volatility.kontr.pereschet --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --out moex_volatility/kontr/out/bcd3 --docs docs/plany/kontr/BCD` (rc 0, 3 мин 17 с).

## G1 — C: клеток из 136
CHECK: `python3 -c` не нужен — смотреть `moex_volatility/kontr/out/bcd3/sverka_itog.csv`, строка `approach=C` (позиции и доход по клеткам стратегия×бумага×год против `wf_positions_C.parquet`)
EXPECT: kletok 136, polnostyu_sovpalo 136, max разность позиции и дохода 0
EVIDENCE: `C 136 136 strok_kod 36042 strok_etalon 36042 strok_tolko_v_odnom 0 max_abs_raznost_pozicii 0.0 max_abs_raznost_dohoda 0.0` (rc 0). Код — V4.1 `approach_c_v41`, A только в своём тестовом году (отчёт, раздел «C»). Горизонты C против `v4_horizon_selections.csv`: 19 из 46 сравнимых (таблица снята с другим входом: с A целиком — 90 из 90) — объяснено, не подавлено.

## G2 — D: клеток из 136
CHECK: то же, строка `approach=D` (`wf_positions_D.parquet`)
EXPECT: 136 из 136, максимум разности 0
EVIDENCE: `D 136 136 36042 36042 0 0.0 0.0`; горизонты D: 136 из 136 против `v4_horizon_selections.csv`.

## G3 — B как напечатано: строк из 36 042
CHECK: строка `approach=B_pechat` в `sverka_itog.csv` (`wf_positions_B.parquet`, S1, S2)
EXPECT: 36 042 строки, максимум разности 0,0
EVIDENCE: `B_pechat 136 136 36042 36042 0 0.0 0.0`.

## G4 — B из V4 против B_006
CHECK: строка `approach=B_v4` в `sverka_itog.csv` (`wf_positions_B_006.parquet`)
EXPECT: число строк и максимум разности названы
EVIDENCE: `B_v4 136 136 36042 36042 0 0.0 0.0`; горизонты B 136 из 136.

## G5 — шесть Шарпов B, C, D против файла результатов (1e-9) и напечатанного
CHECK: `BCD_SVODKA.csv` (`kod_minus_fajl`, `kod_minus_dnevnye`, `sovpadaet_s_napechatannym`), строки B_pechat, C, D
EXPECT: |kod − файл| ≤ 1e-9, |kod − дневные ряды| ≤ 1e-9, совпадение с напечатанным после округления
EVIDENCE: kod_minus_fajl = 0,0 у всех шести (код округлён до 3 знаков файла); kod_minus_dnevnye ≤ 3,9e-14; напечатанное совпало 6 из 6: B 1,9348 / 1,8830 (1,93 / 1,88); C 2,5716 / 2,7907 (2,57 / 2,79); D 2,4732 / 2,3174 (2,47 / 2,32). Ставка — «потолок» (произведение из CSV), рядом по фактической ставке: B 1,9449 / 1,8936; C 2,5794 / 2,7958; D 2,4826 / 2,3174.

## G6 — команда на исходном файле = эталоны, повтор побитно
CHECK: `shasum -a 256 moex_volatility/kontr/out/bcd1/positions_*.parquet moex_volatility/kontr/out/bcd3/positions_*.parquet | awk '{print $1}' | sort | uniq -c`; `KONTR_SLOW=1 python3 -m pytest tests/test_kontr_bcd_pereschet_slow.py -q`
EXPECT: шесть различных sha, каждый дважды; 4 passed
EVIDENCE: шесть sha, у каждого счётчик 2 (bcd1 = bcd3; bcd2 тоже совпал при первой проверке); таблицы `BCD_SVODKA.csv`, `BCD_PO_BUMAGAM_GODAM.csv`, `dnevnye_ryady_portfelej.csv`, `sverka_itog.csv`, `sverka_kletok.csv` — `cmp` без отличий; slow-тест: `4 passed in 397.31s`.

## G7 — отказы входа (каждый — тестом)
CHECK: `python3 -m pytest tests/test_kontr_bcd_prognozy.py tests/test_kontr_bcd_out.py -q`
EXPECT: отказ: нет колонок, 16 и 18 бумаг, σ = 0, σ < 0, inf, дисперсия, годовая σ, дубли, нечисловая σ, время в date, пустой горизонт, непустой `--out`; граница дат у прогнозов; мутации пойманы
EVIDENCE: `28 passed in 0.97s` (отдельный прогон двух файлов); тот же набор — в общем прогоне G9.

## G8 — конвертер на синтетике и обратное преобразование
CHECK: `python3 -m pytest tests/test_kontr_bcd_konvert.py -q`
EXPECT: известный ответ √f; отказы; σ → f → σ на исходном файле побитно; мутация «без корня» поймана
EVIDENCE: `16 passed in 0.64s` (отдельный прогон после правок); обратное преобразование на `vpred_aligned.parquet` — `np.array_equal` по трём горизонтам, NaN на тех же местах.

## G9 — общий прогон, мутанты пойманы
CHECK: `python3 -m pytest tests/test_kontr_bcd_*.py tests/test_kontr_a_*.py -q`
EXPECT: зелёный
EVIDENCE: `99 passed, 4 skipped in 56.82s` (4 skipped — `KONTR_SLOW`; они же отдельно: `4 passed in 397.31s`); `python3 -m py_compile` для семи новых модулей — без вывода.
