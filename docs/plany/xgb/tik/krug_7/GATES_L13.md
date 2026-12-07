# GATES_L13 — круг 7, лист Л13 (выбор версии h22 решением владельца X-025; строка «без 2022 года»), 06.12.2026

Рабочая копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, ветка `gl3-v-xgb`; команды из корня, `OMP_NUM_THREADS=1`. До работы: sha256 `POPYTKI.csv` 7a49348a…ad9c3, `PROSMOTRY.csv` 09141d9a…f85aa1, `krug_7/STUPENI.csv` 4a030de0…b21f6.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Файл решения `krug_7/RESHENIE_VLADELTSA.csv`: одна строка `22;T12_20v100;T2a;X-025, 06.12.2026` | `cat` файла | заголовок `h;stupen;forma;blok` и одна строка | pending |
| G2 | `VYBOR.csv`: h22 `vybrana` = пара решения с числами | `grep` строк h22 | `T12_20v100;T2a;0,5174;0,7763;0,4305` | pending |
| G3 | `VYBOR.csv`: h22 `po_pravilu` = `T19u25;T2a`; в строке видно основание | `grep` | строка есть | pending |
| G4 | h5 без изменений | `git diff` строки h5 (кроме нового столбца основания) | числа те же | pending |
| G5 | `sravn_data.version(22)` в свежем процессе | `python3 -c` (только чтение) | `('T12_20v100', 'T2a')` | pending |
| G6 | sha256 `POPYTKI.csv`, `STUPENI.csv` не изменились; `PROSMOTRY.csv` — сколько строк добавилось | `shasum -a 256`, `wc -l` | первые два прежние | pending |
| G7 | Отказы до записи: пара не открыта; не допущена; справочная; повтор горизонта; h не из (5, 22) | `pytest tests/test_gl3v_xgbtik_st22_reshenie*.py` | passed | pending |
| G8 | Известный ответ: решение меняет `vybrana`, правило — второй строкой; мутанты «решение игнорируется», «строка правила теряется» пойманы | то же | passed | pending |
| G9 | Таблица «без 2022 года»: известный ответ; мутант «окно full вместо full_bez2022» пойман | то же | passed | pending |
| G10 | Без файла решения — `VYBOR.csv`/отчёт прежние побайтно (существующие тесты st22 зелёные, не менялись) | `pytest tests/test_gl3v_xgbtik_st22_*.py` | passed | pending |
| G11 | Пересборка и сверки | `st22_otchet --peresobrat --krug 7`; `--check --krug 7`; `--svodka --check` | «3 файлов совпали» ×2 | pending |
| G12 | `OTCHET_KRUG_7.md`: первая таблица ≤ 60 знаков со строкой «по правилу», фраза об основании, таблица «без 2022 года» ≤ 60 знаков | `awk` по ширине, чтение | да | pending |
| G13 | Читатели `VYBOR.csv` (`sravn_data.version_row`, `tabl_opis.vybor_row`, `tabl_vybor`, `st23_gl3`) берут `status == vybrana` без правки | чтение мест + тесты sravn / tabl / st23 | passed или названные красные | pending |
| G14 | Полный прогон тестов пакета | `pytest -q … $(ls tests/test_gl3v_xgbtik_*.py) > файл` | красные — только закрепляющие прежнюю h22 (с цитатой) или из-за Л15 | pending |
