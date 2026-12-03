# GATES_L11K — кодер, лист Л11 (03.12.2026)

Причина: `harj._fp` (143) читает `dec[6]` (UPR11), а `sloz.build` собирал кортеж `dec` сам, из шести элементов. Два места строили состав `dec`.
Правка: `harj.decisions(src)` — единственный источник состава (7 элементов); `harj.build` и `sloz.build` берут его.

- G1: до правки `otd.otchet --check` — IndexError `dec[6]` (трассировка в отчёте); после — rc 0. EVIDENCE: закрыт.
- G2: `tab3`, `svod.build`, `pres.build`, `otd.build`, `otd.otchet` `--check` rc 0 и `otd.otchet --check-known` rc 0 (после `otd.build --write`, `otd.otchet --write`, `svod.build --write`; `svod.build --check` до этого был красный). EVIDENCE: закрыт.
- G3: строка `UPR11.HJ5.C1` h5: dev 0,3847, full 0,6890, признаков 2, параметров 3 — в `OTD_HARJ.md/.csv`, `OTCHET_R14.md` (строки таблицы HAR-J и сложности); `FIX_h5.json`: m17_dev 0.38474, m17_full_cal 0.68901, n_inputs 3. EVIDENCE: закрыт.
- G4: мутант `harj.decisions(src)[:6]` в `sloz` (копия `tmp/g4k`) — `otd.otchet --check` rc 1, IndexError. EVIDENCE: закрыт.
- G5: 399 passed, 1 failed, 2 errors (см. отчёт): `test_gl3v_svod_fixstatus.py::test_mutant_m7_fixed_without_manifest_is_caught` (m7-мутант, не otd), `test_gl3v_r14_k1p.py` x2 (нет `data/iss_check/bars_10m_full/AFLT.parquet`). EVIDENCE: частично, причины не в otd.
- G6: изменены только `otd/harj.py`, `otd/sloz.py`, `OTD/OTD_{T1,HARJ,HYB}.md`, `OTCHET_R14.md`, `SVOD/SVOD.md`, этот файл. EVIDENCE: закрыт.
