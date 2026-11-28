# GATES — Р4-T4FIX (закрытые отчёты гибрида не зависят от живого FIX), 28.11.2026

Расследование (до правки): живой `FIX/FIX_h*.json` читают `t4c2/rep.py` (`FIX`, `check_fix` → `KeyError 'T3c5.U5'`: в переизданном FIX h5 нет версии `T3c5.U5`) и `t4c2/hchan.py` (`fix_path`, `build_manifest`; через `t4c2/hrun.fixed` — ворота `t4c3/run.gate`). `hrep`, `fullrep`, `m10*`, `t4c3.rep/frep/h1rep` читают манифест `CHANNELS_h*.json`, а не FIX. Из старых тестов живой FIX читает `tests/test_gl3v_t4c2_hh.py::test_manifest_matches_fix_numbers_and_roles` (через `hchan.fix_path`; после правки это архив коммита заморозки).

G1. Дефект воспроизведён тестом xfail strict до правки.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4fix_live.py (до правки, метка DEFECT)
EXPECT: 9 xfailed, 3 passed
EVIDENCE: 3 passed, 9 xfailed; после правки те же 9 дали XPASS(strict) — красный, метка снята

G2. Каналы закрытых циклов — по манифесту `T4/C2/CHANNELS_h*.json` и архиву FIX его коммита (`t4c2/fixarch.py`); живой каталог FIX не читается.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4fix_live.py
EXPECT: passed, без xfail
EVIDENCE: 12 passed (в составе 153 passed)

G3. `--check` всех отчётов t4c2/t4c3 зелёные.
CHECK: for m in t4c2.rep t4c2.hrep t4c2.fullrep t4c2.m10audit t4c2.m10full t4c3.rep t4c3.h1rep: python3 -W ignore -m models_v2.gl3v.$m --check
EXPECT: rc 0 у каждого
EVIDENCE: rc=0 у всех семи

G4. Тесты t4c2, t4c3, t4fix зелёные.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c2_*.py tests/test_gl3v_t4c3_*.py tests/test_gl3v_t4fix_*.py
EXPECT: 0 failed, 0 errors
EVIDENCE: 153 passed

G5. Ряды и числа C1–C3 побитно прежние (`--check` сверяет с файлами; файлы выходов не переписаны, правки только в `t4c2/{fixarch,hchan,rep}.py`).
CHECK: git status --short models_v2/gl3v/t4c2 models_v2/gl3v/t4c3
EXPECT: изменены только fixarch, hchan, rep
EVIDENCE: hchan.py, rep.py изменены, fixarch.py новый; t4c3 не менялся
