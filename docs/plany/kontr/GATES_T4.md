# GATES T4 — эталон «хэш до листа» (06.12.2026)

G1 CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: все passed
EVIDENCE: 1751 passed (было 1 failed, 1750 passed)

G2 CHECK: `python3 <scratchpad>/t4/count.py` (число карточек в сверке «до K25»: прежний фильтр / новый)
EXPECT: новое >= старого по карточкам без новых блоков
EVIDENCE: filtr_rang: 308 novyj_filtr: 294 (старый фильтр пропускал и 14 карточек Q01–Q14 с заданным razryv_div, на которых тест падал; 294 = все карточки без новых блоков, ни одна не потеряна)

G3 CHECK: `python3 <scratchpad>/t4/probe.py` (фиктивный `novyj_blok = None` в asdict, K25/K21/K24)
EXPECT: passed, без падений
EVIDENCE: 41 passed

G4 CHECK: `git status --short moex_volatility`
EXPECT: пусто (кроме `out/`)
EVIDENCE: `?? moex_volatility/kontr/out/` (только неотслеживаемый out/)
