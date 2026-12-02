# GATES Л4 (svod10 на ветке (142), 02.12.2026)

G1. svod10 зелёные.
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_svod10*.py
EXPECT: 0 failed
EVIDENCE: 27 passed in 63.36s (до правки: 3 failed, 22 passed)

G2. Тесты (142) и закреплений R14 зелёные.
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14*.py tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_svod*.py tests/test_gl3v_tab3*.py tests/test_gl3v_pres*.py
EXPECT: 0 failed, 0 error
EVIDENCE: НЕ ЗАКРЫТ. Общий запуск зависает на сборе (import matplotlib в models_v2/gl3v/fig/plot.py:11 через fig4/build.py:14: `python3 -c "import matplotlib.cbook"` не вернулся за 6м40с). Пофайлово: test_gl3v_r14_k1p.py 4 passed, test_gl3v_r14_k1u.py 9 passed; test_gl3v_r14_ch2.py и test_gl3v_r14_hj5.py — таймаут 240 и 400 с (идут, ~15 с на тест); остальные файлы не запущены.

G3. Мутанты переписанных тестов ловятся.
CHECK: см. REPORT_L4.md
EXPECT: тест падает на мутанте, проходит на честном
EVIDENCE: закрыт — 4 passed (честный + 3 мутанта статуса, scratchpad/test_mut_l4.py); два мутанта клеток — внутри самих тестов (27 passed)

G4. Код не тронут.
CHECK: git diff --stat 4676b21a9 -- models_v2 scripts docs/otchety/gl3v/GL2/scripts
EXPECT: пусто
EVIDENCE: пусто (изменены только два тестовых файла и файлы листа)
