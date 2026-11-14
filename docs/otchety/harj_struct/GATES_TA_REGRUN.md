# Гейты листа TA-REG/RUN (копия R.G1–R.G3 из GATES_TA.md), 14.11.2026 по date

## R.G1 — регистрация до прогноза
CHECK: python3 -W ignore -m models_v2.s18.ta_reg --check
EXPECT: 4 строки, одна registered_at, N = 877 / N_wide = 3459, метка раньше mtime TA/*.parquet; код 0
EVIDENCE: до прогона и после: `check ok: строк 4; registered_at ['14.11.2026 09:53:58']; прогнозных parquet в TA: 4; N 877 / N_wide 3459`, rc 0. Префикс реестра (46520 байт) sha256 05ed6072…cd9db до и после; файл после — 4c63b193…. Отказы (нет S.TA.SYN; повторная регистрация id) проверены на копиях реестра; отказ при существующих выходах и ключе — в коде, тесты — у тестировщика.

## R.G2 — прогон
CHECK: python3 -W ignore -m models_v2.s18.ta_run --check
EXPECT: S-TA1 = rck.pi, X1_R, F побитно; sha rck 97d6fff21834f09e; 4 выхода = пересчёту побитно; d, t_plus, rv = rck; перезапись отказана; код 0
EVIDENCE: `S-TA1 против rck: строк 2198; расхождений 0`; ta/tac/tax/tap «= пересчёту побитно: True»; `check ok`, rc 0; `--run ta` повторно — «перезапись отказана», rc 1. Контроль чувствительности (порча 1 ulp у π и F) ловится.

## R.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_reg*.py tests/test_s18_ta_run*.py -q
EXPECT: все прошли; мутанты TA-M7, M13 — в копии
EVIDENCE: pending — тесты пишет тестировщик (ABANDON для автора не требуется)
