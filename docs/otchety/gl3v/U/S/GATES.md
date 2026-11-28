# GATES — лист Р4-T23S, часть 1: проверка простоты XGBoost h5 и LightGBM h5 (толкования (37), (42), (43), (50); 28.11.2026)

Цель: минимальная достаточная сложность, не улучшение. Решение владельца (дословно): «Не запускать дополнительную масштабную оптимизацию XGBoost.» и «Если простейшая корректная модель всё равно значительно превосходит таргет, принять её с фактически достигнутым результатом.»

| id | результат | CHECK | EXPECT | EVIDENCE (28.11, 11:3x) |
|---|---|---|---|---|
| G1 | карточка до регистрации и счёта | `python3 -W ignore -m models_v2.gl3v.us.run --check-card` | rc 0 | rc 0: «карточка зарегистрирована 10:57:23; sha совпал: True; строк US.* раньше карточки: 0» |
| G2 | регистрация до счёта, тест не пишет в боевой реестр | `python3 -m pytest tests/test_gl3v_us_reg.py -q` | passed | 3 passed (в сумме 23 passed по пяти файлам us/t3c7) |
| G3 | базы воспроизводят `NI_FIX` | `python3 -W ignore -m models_v2.gl3v.us.run --check-base` | расхождение < 1e-9 | rc 0: U5 КЛ1 0,3765746035 = 0,3765746035; Kv.r2 КЛ1 0,3801950758 = 0,3801950758 |
| G4 | свой шаг XGBoost вложен в `T2U.Kv.r2` побитно (мутант глубины 5 отличается) | `python3 -m pytest tests/test_gl3v_us_xgb.py -q` | passed | 3 passed |
| G5 | мутанты: ES-блок в обучении, сдвиг ряда, калибровка по незакрытым парам, порядок (42), порядок цепочки | `python3 -m pytest tests/test_gl3v_us_sel.py tests/test_gl3v_us_xgb.py -q` | passed | passed (в составе 23) |
| G6 | цепочка: следующий только после принятия предыдущего | `python3 -W ignore -m models_v2.gl3v.us.run --check-chain` | rc 0 | rc 0: «нарушений порядка: 0» (LGB L1–L4 приняты, L5 не принята; XGB X1 не принята, X2–X4 не считались) |
| G7 | калибровка на собственном ряде (37), правило (24) | `python3 -W ignore -m models_v2.gl3v.us.report --check dev` | rc 0 | rc 0: «S_DEV.md: совпадает с пересборкой» |
| G8 | `S_DEV.md`, `S_FULL.md`, сложность (43) | `python3 -W ignore -m models_v2.gl3v.us.report --check full` | rc 0 | rc 0: «S_FULL.md: совпадает с пересборкой» |
| G9 | файлы ≤ 200 строк | `wc -l models_v2/gl3v/us/*.py` | все ≤ 200 | максимум 133 (`report.py`) |
| G10 | закрытые модули не изменены | `git status --short models_v2/gl3v/kal models_v2/gl3v/t3c5 models_v2/gl3v/t3c3 models_v2/gl3v/t3 models_v2/gl3v/t2 models_v2/gl3v/upr` | нет `M` | только прежние `A` из индекса; своих правок нет |

ABANDON: нет. Отступления: кандидат XGBoost «23 признака» не считался (`S_CARD.md` §3); цепочка LightGBM продлена L4, L5 (`S_CARD_ADD1.md`); число листьев U5 в карточке §0 указано неверно (поправка в `S_DEV.md`).
