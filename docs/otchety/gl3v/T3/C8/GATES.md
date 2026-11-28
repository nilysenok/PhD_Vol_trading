# GATES — лист Р5-LGB: LightGBM, цикл 8 (28.11.2026)

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | `ANALIZ.md` собран генератором из рядов (разбор 0,844 → 0,928; h1; GRU) | `python3 -W ignore -m models_v2.gl3v.t3c8.analiz --check` | rc 0 | rc 0: совпадает с пересборкой |
| G2 | карточка до регистрации; закрытое перечислено; ступени объявлены с параметрами | `python3 -W ignore -m models_v2.gl3v.t3c8.run --check-card` | rc 0 | rc 0: sha совпал, строк раньше карточки 0 |
| G3 | регистрация до счёта; full — только принятые; боевой реестр не затронут тестами | `python3 -m pytest tests/test_gl3v_t3c8_reg.py -q` | passed | 5 passed |
| G4 | вложение: слой без изменения даёт базу побитно; признаки долгой памяти — известный ответ и PIT; сглаживание — известный ответ и причинность | `python3 -m pytest tests/test_gl3v_t3c8_*.py -q` | passed | 17 passed |
| G5 | мутанты: окно с будущим, дисперсия с будущими парами, сглаживание вперёд, ошибка единиц слоя | то же | passed | 17 passed |
| G6 | ряды не старше регистрации | `python3 -W ignore -m models_v2.gl3v.t3c8.run --check-reg` | rc 0 | rc 0: регистраций 14, нарушений 0 |
| G7 | `C8_DEV.md`, `C8_FULL.md` генератором | `python3 -W ignore -m models_v2.gl3v.t3c8.report --check dev` и `full` | rc 0 | rc 0 оба (full: принятых нет) |
| G8 | файлы ≤ 200 строк | `wc -l models_v2/gl3v/t3c8/*.py` | все ≤ 200 | максимум 171 (fit.py) |
| G9 | закрытые циклы не изменены | `python3 -W ignore -m models_v2.gl3v.t3c7.report --check dev` | rc 0 | rc 0: совпадает |

ABANDON: нет.
