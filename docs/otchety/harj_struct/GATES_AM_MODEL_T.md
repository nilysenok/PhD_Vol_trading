# GATES_AM_MODEL_T — тестировщик листа AM-MODEL (13.11.2026)

## T1 — тесты листа проходят на коде автора
CHECK: python3 -W ignore -m pytest tests/test_s18_am_model.py tests/test_s18_am_model_fit.py -q -p no:warnings
EXPECT: все прошли
EVIDENCE: 24 passed (18:3x по date; M.G1b вместо xfail 1e-6)

## T2 — мутации (копии в scratchpad am_mut_model/, `AM_MODEL_PATH`), каждая падает на тесте
CHECK: python3 -W ignore scratchpad/am_mut_model/run_mut.py
EXPECT: 19 из 19 CAUGHT
EVIDENCE: m01 bias θ_q, m02 константа в η_p, m17 exp-форма (вложение AM-M11: nest_bitwise[0..4]); m03/m04/m18/m19 (q только в c/p, на ŝ_u, знак: known_answer); m05 q со сдвигом +1 (known_answer); m06 detach θ_q (градиент); m07/m08 границы; m09 штраф по 6; m10/m11 «последний/первый перезапуск»; m12–m14 старты; m15/m16 потеря не R / без ln m (M.G1b) — все CAUGHT.

Красное: `--check-nest` автора (M.G1 1e-6) — снято решением дирижёра 18:25 (M.G1b, 1e-4); мутант only_c в chk автора не ловится (в тестах ловит known_answer).
