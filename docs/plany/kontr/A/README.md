# K1 — подход A (S1, S2) одной командой

Из корня копии (`/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`), python 3.9.6, pandas 2.3.3, numpy 2.0.2, pyarrow 21.0.0, numba 0.60.0:

```
python3 -m moex_volatility.kontr.run_a --out moex_volatility/kontr/out/run1 [--docs docs/plany/kontr/A] [--processy 6]
```

Что делает (≈ 10–12 с на 6 процессах, numba-кэш в `kontr/out/numba_cache`, переменная `NUMBA_CACHE_DIR` переопределяет):
1. проверяет sha256 `ohlcv_daily_full.parquet` (`5453fb8f…a400`), читает цены, сразу режет `date < 2026-03-02` (`dannye.obrezat_granitsu`);
2. код `v4_c22a/` (коммит `c22a4b367`, без правок) считает позиции A для S1, S2 × 17 бумаг × 2022–2025 → `<out>/positions_A_kod.parquet` (столбцы как в `wf_positions_A.parquet`);
3. сверяет с `walkforward/wf_positions_A.parquet` по клеткам (стратегия, бумага, год) → `<out>/sverka_kletok.csv`;
4. считает метрики своим кодом (`metriki.py`) и пишет `A_PO_BUMAGAM_GODAM.csv`, `A_SVODKA.csv` в `--docs`.

Код возврата 0 — все 136 клеток совпали полностью (позиции и gross).
Проверка ставки отдельно: `python3 -m moex_volatility.kontr.stavka`. Печать итогов: `python3 -m moex_volatility.kontr.pokazat`.
Тесты: `python3 -m pytest tests/test_kontr_a_*.py -q` (в сеть не ходят, пишут только во временные каталоги).
