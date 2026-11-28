# GATES_V5 — лист Р5-FIXV (волна 5h), 28.11.2026

Команды — из корня репозитория, `python3 -W ignore -m models_v2.gl3v.<модуль>`. Коммит не делается.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Прежние манифесты и SPEC в архиве | `shasum -a 256 FIX/arhiv/FIX_h{1,5,22}_f9c22c68.json FIX/arhiv/FIX_R4_SPEC_f9c22c68.csv` | sha равны sha до переиздания (ffaf4fa3…, 0cbdf4b2…, e0fb76b1…, cb4e0fe6…) | совпали (выведено перед удалением) |
| G2 | Новые роли заморожены | `common.fix_h --freeze h fa467fc5` и `--check h` для h = 1, 5, 22 | «ряды и числа совпали», rc 0 | rc 0 ×3 |
| G3 | Роли: h1 HAR-J simple T1S2.R1 (рек.); h5 XGB simple/рек. T2S2.D1, exact T2U.Kv.r2 (↺ (92) п. 3); h5 LGB exact/рек. T3S2.R2; h22 XGB exact/рек. T2S2.K3; манифест h22 LGB перечисляет full-файл | `common.fix_h --plan h` | строки плана совпали | см. FIX_R5.md |
| G4 | Отчёты S2 («три версии») | `t2s2.report --check dev/full`, `t3s2.report --check dev/full` | совпадает с пересборкой | 4 из 4 |
| G5 | STAT пересчитан, гибрид против точных и рекомендованных | `stat.{ni_fix,slozhnost,tekushchie,final,slozhnost2} --check` | OK, rc 0 | 5 из 5; FINAL_ZH1R.csv, раздел Ж1р |
| G6 | Цепочка пересобрана | `tab3`, `fig4.build`, `svod.build`, `pres.build`, `cov.build` — `--write`, затем `--check`; `svod/cov --check-known` | rc 0 | rc 0 (pres: у модуля нет `--check-known`) |
| G7 | Закрытые снимки зелёные | `t2019 --check`, `t4c2.rep --check`, `t4c3.rep --check` | rc 0 | rc 0 ×3 |
| G8 | Тесты по маскам | `pytest -q tests/test_gl3v_{stat,tab3,fig4,svod,pres,cov,t4fix,t2s2,t3s2,fix_h}*.py` | красные — только со старыми ожиданиями | 20 красных, перечень в отчёте и FIX_R5.md; не правились |
