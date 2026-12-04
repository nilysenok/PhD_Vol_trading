# GATES — В9-RAZV, kodir, 04.12.2026

## G1 — тест sha ворот падает до правки и зелёный после
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: до правки — падает для H1-5.VOL; после — все passed
EVIDENCE: pending

## G2 — sha замыкания lgbm_h1f равен записанному в VOROTA.csv
CHECK: python3 -m models_v2.gl3v.lgbm_h1f --sha | head -1
EXPECT: sha256 замыкания кода: 1635bf3754d93614a2a10ecd6095d2ecf10847549b0a509f87858696fcebfb39
EVIDENCE: pending

## G3 — модули замыкания h1f из lgbm_itog побайтно равны коммиту 9b63e9311
CHECK: git show 9b63e9311:models_v2/gl3v/lgbm_itog/load.py | cmp - models_v2/gl3v/lgbm_itog/load.py; то же для calc.py и __init__.py
EXPECT: cmp молчит, rc 0
EVIDENCE: pending

## G4 — lgbm_h1f --check
CHECK: python3 -m models_v2.gl3v.lgbm_h1f --check --cand H1-5.VOL --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: замечаний 0
EVIDENCE: pending

## G5 — lgbm_itog --check
CHECK: python3 -m models_v2.gl3v.lgbm_itog --check --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v; echo rc=$?
EXPECT: rc=0
EVIDENCE: pending

## G6 — --check пакетов h22f, h22g, h22k
CHECK: lgbm_h22f --check; lgbm_h22g --cand H22-11.ENS --check; lgbm_h22k --cand H22-18.ENSK1 --check
EXPECT: OK у каждого
EVIDENCE: pending

## G7 — pytest itog
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog*.py tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: все passed
EVIDENCE: pending

## G8 — csv каталога itog побитно те же
CHECK: diff -r (копия до правки в scratchpad/itog_do9) и docs/plany/lgbm/itog/*.csv
EXPECT: без вывода
EVIDENCE: pending

## G9 — мутант тест-охраны (правка байта в модуле замыкания) ловится
CHECK: pytest -k mutant в tests/test_gl3v_lgbm_vorota_sha.py
EXPECT: passed (внутри — падение охраны на мутанте)
EVIDENCE: pending

## Итог EVIDENCE (04.12, после правки)
G1: до правки 4 failed (H1-5.VOL: 8e0a69d9… ≠ 1635bf37…); после — passed. G2: sha256 замыкания кода: 1635bf37…fb39. G3: cmp load/calc/__init__ — равны.
G4: «check H1-5.VOL: замечаний 0». G5: rc=0, «сверка ok». G6: check: OK ×3. G7: 41 passed (itog + vorota_sha); h1f тесты 52 passed.
G8: cmp 8 csv — без расхождений. G9: test_mutant_* passed (load.py → только H1-5.VOL; common/m17.py → все четыре).

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
