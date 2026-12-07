# GATES — Ц17г: вес по ATR (`c_ves_atr.py`) и частичный выход (`c_chast.py`), kodir, 07.12.2026

## G1 — тесты веса зелёные
CHECK: cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap && python3 -m pytest tests/diap/test_c_c12_ves.py -q
EXPECT: все passed, 0 failed
EVIDENCE: вместе с G2 — 19 passed (10 веса + 9 частичного выхода), 0 failed

## G2 — тесты частичного выхода зелёные
CHECK: cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap && python3 -m pytest tests/diap/test_c_c12_chast.py -q
EXPECT: все passed, 0 failed
EVIDENCE: см. G1 (19 passed при общем запуске обоих файлов)

## G3 — мутации веса (5) пойманы
CHECK: копии scripts/diap в каталоге сессии с подложенной ошибкой + C_DIAP_SKRIPTY, pytest test_c_c12_ves.py
EXPECT: в каждой копии есть failed
EVIDENCE: ATR с днём входа (searchsorted right) → 3 failed; закрытие дня входа в знаменателе (c.shift(-1)) → 1 failed;
вес по дню выхода (idn[L]) → 2 failed; среднее по 17 при неопределённых → 2 failed; нормировка без /razmer → 1 failed

## G4 — мутации частичного выхода (4) пойманы
CHECK: то же для c_chast.py, pytest test_c_c12_chast.py
EXPECT: в каждой копии есть failed
EVIDENCE: закрытие на баре t → 7 failed; ATR текущего дня → 1 failed; доля как остаток (× dolya) → 6 failed;
повторное срабатывание → 3 failed
## G5 — прежние тесты не затронуты
CHECK: cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap && python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed из-за листа (файлы только новые)
EVIDENCE: 1324 passed, 1088 deselected, 0 failed (160 с)

## G6 — самопроверка модулей и размер (<= 500 строк, функция <= 60)
CHECK: python3 scripts/diap/c_ves_atr.py && python3 scripts/diap/c_chast.py && wc -l scripts/diap/c_ves_atr.py scripts/diap/c_chast.py
EXPECT: ok, ok; < 500 строк
EVIDENCE: ok; ok; 90 и 44 строки

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
