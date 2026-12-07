# GATES — В28-H1T19 (починка пути `--t19` пакета lgbm_nh1), kodir, 07.12.2026

## G1 — причина названа и воспроизведена тестом, падающим до правки
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh1.py -q -k "t19_real_env or env_contract"`
EXPECT: до правки — failed (AttributeError: EnvT19 … spec); после — passed
EVIDENCE: pending

## G2 — все вызовы env в gate.py есть у настоящих классов (контракт по AST)
CHECK: тот же тест env_contract
EXPECT: passed после правки
EVIDENCE: pending

## G3 — dev не изменился
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_nh1 --dev-equal --vid P --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v`
EXPECT: max|Δ ln F|=0.0
EVIDENCE: pending

## G4 — результат ворот full побайтно прежний
CHECK: `shasum -a 256 docs/plany/lgbm/nh/h1/H1-N.OBA.P/VOROTA_REZULTAT.* data/regen/gl3v_lgbm/nh/h1/H1-N.OBA.P.series.parquet data/regen/gl3v_lgbm/nh/h1/H1-N.OBA.P.json`
EXPECT: до: 708f1d4c…(csv) 3f9e0a08…(md) e7f9283b…(parquet) 437b4fb0…(json)
EVIDENCE: pending

## G5 — замки и результаты T19: что лежит, результата нет
CHECK: `ls data/regen/gl3v_lgbm/nh/h1/ | grep T19; ls data/regen/gl3v_lgbm/nh/h1/OPENINGS.jsonl`
EXPECT: GATE_LOCK + GATE_ABORT для PO и P; OPENINGS.jsonl нет
EVIDENCE: pending

## G6 — сухой прогон до границы оценки 2019 на настоящих данных (без замка, без записи)
CHECK: скрипт сухого прогона в каталоге сессии (окружение, опора, PIT, check_train, make_split, валидация 2018)
EXPECT: проходит без ошибок
EVIDENCE: pending

## G7 — охрана и новый sha
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh1.py tests/test_gl3v_lgbm_vorota_sha.py -q`; `python3 -m models_v2.gl3v.lgbm_nh1 --sha`
EXPECT: passed; новый sha (старый ac47beb6…)
EVIDENCE: pending
