# GATES — Л12, раздел К (кодер), 03.12.2026

## G1 — K1U reg.check() после правки пуст, params_sha = f2de6fbe2caf (до правки — замечание про sha)
CHECK: python3 -W ignore -c "from models_v2.gl3v.t4k1u import reg; print(reg.check(), reg.params_sha()[:12])"
EXPECT: [] f2de6fbe2caf
EVIDENCE: pending

## G2 — тесты K1U
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_t4k1u_*.py tests/test_gl3v_r14_k1u.py
EXPECT: 0 failed
EVIDENCE: pending

## G3 — cov.build --check, CSV целей и статусов не изменены
CHECK: python3 -W ignore -m models_v2.gl3v.cov.build --check; git diff --stat -- docs/otchety/gl3v/COVERAGE
EXPECT: rc 0; TSELI_12.csv, STATUSY.csv не в перечне
EVIDENCE: pending

## G4 — fig4.build --check, изменён только реестр
CHECK: python3 -W ignore -m models_v2.gl3v.fig4.build --check; git diff --stat -- docs/otchety/gl3v/FIG
EXPECT: rc 0; только FIG_ITOG_REESTR.md
EVIDENCE: pending

## G5 — тесты fig4 и cov
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_fig4*.py tests/test_gl3v_cov*.py
EXPECT: 0 failed
EVIDENCE: pending

## G6 — мутант «params_sha читает живой FIX» ловится reg.check()
CHECK: копия под /Users/nilysenok/.claude/jobs/fb9a18aa/tmp/L12K/, reg.check() не пуст
EXPECT: непустой список
EVIDENCE: pending

## G7 — остальные --check
CHECK: python3 -W ignore -m models_v2.gl3v.{tab3,svod.build,pres.build,otd.build,otd.otchet} --check
EXPECT: rc 0 каждого
EVIDENCE: pending

## G8 — владение
CHECK: git status --porcelain --untracked-files=no
EXPECT: только t4k1u, COVERAGE, FIG, GATES_L12K.md (+ ранее изменённое)
EVIDENCE: pending

## Реестр
EVIDENCE (сводно, 03.12):
G1 до правки: ['code_sha или params_sha строк не совпали с текущими'] 237e651bdf69; после: [] f2de6fbe2caf; rep.check() == [].
G2 76 passed. G3 cov --check rc 0 «сверка ок»; diff: TSELI_12.csv, STATUSY.csv не изменены (изменены COV_SNAPSHOT.json, DISSERTATION_COVERAGE.md/.csv, STATUSY.md, TSELI_12.md).
G4 fig4 --check rc 0; diff только FIG_ITOG_REESTR.md (2+/2−). cov --write повторён последним (реестр fig4 — вход cov).
G5 124 passed. G6 мутант (живой FIX): ['code_sha или params_sha…'] 237e651bdf69 — ловится.
G7 tab3, svod.build, pres.build, otd.build, otd.otchet --check: rc 0 каждый.
G8 изменены: t4k1u/reg.py, COVERAGE (5), FIG_ITOG_REESTR.md; docs/resheniya/resheniya.md — не моё (было до начала).

закрыто 8 из 8; ABANDON: 0; pending: 0
