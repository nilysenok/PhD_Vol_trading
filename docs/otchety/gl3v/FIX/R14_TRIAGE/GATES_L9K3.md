# GATES Л9-К3: подпись версии HAR-J в строке GJR к HAR-J (слайд 7)

G1. CHECK: `grep -n "версия HAR-J" docs/otchety/gl3v/PRES/SLAJD_7.md`. EXPECT: h1, h5 — «простая версия HAR-J»; h22 — «точная версия HAR-J (простой версии нет)». EVIDENCE: строки 15, 16 — простая; строка 17 — точная (простой версии нет). Закрыт.
G2. CHECK: мутант (генератор с литералом «простая версия HAR-J») в копии `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/l9k3/` → `python3 -W ignore -m models_v2.gl3v.pres.build --check`. EXPECT: rc ≠ 0. EVIDENCE: rc=1, «слайд 7: (144): GJR к HAR-J h22: подпись версии должна быть «точная версия HAR-J (простой версии нет)»». Закрыт.
G3. CHECK: `python3 -W ignore -m models_v2.gl3v.{tab3,svod.build,pres.build,otd.build,otd.otchet} --check`. EXPECT: rc 0 каждый. EVIDENCE: 0, 0, 0, 0, 0. Закрыт.
G4. CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_pres*.py tests/test_gl3v_r14*.py`. EXPECT: красных нет. EVIDENCE: 177 passed. Закрыт.
G5. CHECK: `git status --porcelain --untracked-files=no`. EXPECT: только владение. EVIDENCE: M PRES_SNAPSHOT.json, SLAJD_7.md, pres/s_res.py, pres/simple.py (+ этот файл), плюс чужие `docs/plany/`. Закрыт.
