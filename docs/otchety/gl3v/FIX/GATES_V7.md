# GATES_V7 — Р5-FIXR7 (выпуск FIX R7, толкование (109))

| № | Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Архив прежних манифестов | `ls docs/otchety/gl3v/FIX/arhiv/FIX_h*_e62e88e7.json` | три файла | три файла, sha совпали с прежними |
| G2 | Манифест h5: канал гибрида C7 ANC | `python3 -m models_v2.gl3v.common.fix_h --check 5` | rc 0 | rc 0, «ряды и числа совпали» |
| G3 | h1, h22 не изменились | `fix_h --check 1`, `--check 22` | rc 0 | rc 0 |
| G4 | stat | `stat.{ni_fix,slozhnost,tekushchie,final,slozhnost2} --check` | rc 0 | rc 0 (5 из 5) |
| G5 | tab3, fig4 | `tab3 --check`, `fig4.build --check` | rc 0 | rc 0 |
| G6 | svod | `svod.build --check`, `--check-known` | rc 0 | rc 0; мутантов 26 из 26 |
| G7 | pres, cov | `pres.build --check`, `cov.build --check`, `--check-known` | rc 0 | rc 0 |
| G8 | t2019, t2ust, закрытые снимки | `t2019 --check`, `t2ust.build --check`, `t4c2.rep`, `t4c3.rep`, `t2s2/t3s2.report --check dev/full` | rc 0 | rc 0 (10 из 10) |
| G9 | Список изменённых итоговых файлов | `FIX/IZMENENO_R7.md` | sha до и после | 21 из 51 изменён |
| G10 | pytest по маскам листа | `pytest -q tests/test_gl3v_{…}*.py` | красные только класс № 224 (г) | 41 красный, перечень в `RED_V7.md` |
| G11 | DM h5 против сильнейших пересчитан | `FINAL_ZH1.csv`, h5 full | Холм m = 9 | HAR-J +2,95 % (p Холма 0,2221), XGBoost +2,45 % (0,2221), LightGBM +3,01 % (0,7344) |

Отступления: HAR-C остаётся рекомендованной exact-версией в `FIX_R4_SPEC.csv` (иначе `_validate` требует рекомендованную на модель), канал гибрида — отдельный блок `hybrid`, справочная пометка в decision; новый производный файл `T4C7H5.ANC.full_h5.parquet`; `t2019.ids.rename` переиспользует существующий суффиксный id прежнего выпуска, если ряд тот же (иначе `.F7` ломал бы регистрацию, (105)).
