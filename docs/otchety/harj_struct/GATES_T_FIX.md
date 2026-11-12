# GATES_T_FIX — S-T-FIX (Ж-262, Ж-263), kodir, 12.11.2026

## F1
CHECK: `python3 -m pytest tests/test_s18_t_walk_cli.py tests/test_s18_t_eval_name.py tests/test_s18_t_doc_fix.py -q`
EXPECT: 6 XPASS(strict), остальные passed
EVIDENCE: 6 «FAILED» = XPASS(strict) (walk_cli ×2, eval_name ×1, doc_fix ×3), 5 passed, 0 xfailed. Закрыт.

## F2
CHECK: `t_walk --check-pit`, `t_walk --check`, `t_eval --check`, `t_doc --check`; sha256 `T/*.parquet`, `S_TL_*.csv`, CHECKPOINT до и после
EXPECT: rc 0, sha равны
EVIDENCE: все rc 0 (ok); shasum до/после совпал (SHA_EQ). Закрыт.

## F3
CHECK: `python3 -m pytest tests/test_s18_t_*.py -q`
EXPECT: прочее passed
EVIDENCE: 251 passed, 7 failed: 6 XPASS(strict) из F1 и `test_s18_t_eval_chk.py::test_outputs_are_s_tl_and_disjoint_from_zh256` — тест требует `E.REPORT == "S_T_REPORT.md"`, прямо противоречит заданию (находка 4) и `test_s18_t_eval_name`. Тест не мой (tests/ не трогать) — вопрос тестировщику. НЕ закрыт полностью.
