# GJR3_GATES — гейты листа Р3-GJR (27.11.2026)

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 Список 17 бумаг × источник, механизм IRAO | `python3 -W ignore -m pytest -q tests/test_gl3v_gjr3_report.py` | 6 passed | 22 passed (весь набор `tests/test_gl3v_gjr3_*.py`, 27.11 ~16:10) |
| G2 Строки: печать / GJRZ / GJRD / GARCH(1,1) | `python3 -W ignore -m models_v2.gl3v.m7z.gjr3_report --check` | OK, rc 0 | «OK: отчёты совпали с пересборкой, ряды заморожены, params_sha реестра совпал» |
| G3 Регистрация до счёта (12 пар), результаты записаны | `grep -c "^reg,M7r3" / "^res,M7r3" docs/otchety/gl3v/REESTR.csv` | 12 и 12 | 12 и 12 |
| G4 Упрощение GARCH(1,1) | `python3 -W ignore -m pytest -q tests/test_gl3v_gjr3_sym.py` | passed | 8 passed |
| G5 Контроль к2 | `python3 -W ignore -m pytest -q tests/test_gl3v_gjr3_k2.py` | passed | 8 passed |
| G6 Известные ответы | `python3 -W ignore -m models_v2.gl3v.m7z.gjr3_report --check-known` | итог: OK | итог: OK |
| G7 Заморозка R3 | `--check` без «ПРЕДУПРЕЖДЕНИЕ: файлы заморозки не равны блобам» | только после коммита дирижёра | ПРЕДУПРЕЖДЕНИЕ о файлах `gjr3_*` — ожидаемо до коммита; закрыт частично (ручной: после коммита перерегистрировать манифест) |
