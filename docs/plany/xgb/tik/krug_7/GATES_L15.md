# GATES Л15 — таблица «опора без деревьев / итоговая версия / HAR-J» и фразы в описании модели (X-025)

Файлы во владении: `models_v2/gl3v/xgbtik/st24_*.py`, `tests/test_gl3v_xgbtik_st24_*.py`, `tabl_opis.py` (вставка), `docs/plany/xgb/tik/gl3/OPORA_VERSIYA_HARJ.{md,csv}`, этот файл и `ZHURNAL_L15.md`.
Запуск везде: `OMP_NUM_THREADS=1`, `python3`, корень `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`.

Хэши до работы: POPYTKI.csv 7a49348a07c5bdf885ef62cc4fa2e0919c1d2507998cf10951407857311ad9c3; PROSMOTRY.csv 09141d9a726c0c65b85644a54b24449199e21e877ccd91a3efc7d78f2bf85aa1.

## G1 — таблица собрана и совпадает с STUPENI.csv и svodka
CHECK: `python3 -W ignore -m models_v2.gl3v.xgbtik.st24_opora --write` затем `--check`
EXPECT: «записано 2 файла»; «файлы совпали»; числа: опора h22 0,7557/0,4512, h5 0,6736/0,3820; версия h5 0,6726/0,3726; h22 (T12_20v100 · T2a) 0,7763/0,4305; h1 версия 0,3808/0,2698; HAR-J full h5 0,7258, h22 0,8848; сравнение h22 0,7795/0,4491
EVIDENCE: «записано 2 файла»; «файлы совпали (2)»; `OPORA_VERSIYA_HARJ.csv`: опора h5 0,6736/0,3820, h22 0,7557/0,4512, h1 0,3825/0,2780; версия h1 0,3808/0,2698, h5 0,6726/0,3726; HAR-J full h1 0,4886, h5 0,7258, h22 0,8848 (2019: 0,3005/0,4068/0,4644); сравнение h22 0,7795/0,4491. Версия h22 `T12_20v100 · T2a` (подмена вне боевых файлов, `cross_check` прошёл на 6 парах): 0,7763/0,4305. В боевой таблице h22 пока `T19u25 · T2a` (VYBOR.csv Л13 не обновлён) — закрыто для чисел, пересборка после Л13 нужна.

## G2 — опора версий та же, что у T18gp_0 (по коду)
CHECK: ссылки файл:строка в `ZHURNAL_L15.md`; сверка меты ячеек (har/floor/fallback/v0_bounds/n_fit)
EXPECT: вывод «та же» либо названное отличие
EVIDENCE: «та же»; ссылки в ZHURNAL_L15.md; мета: 459 ячеек T12_18gp12 и 306 ячеек T12_20v100 против T18gp_0 — расхождений 0.

## G3 — описание: фразы и таблица
CHECK: `python3 -W ignore -m models_v2.gl3v.xgbtik.tabl_run --write` затем `--check`; grep фразы в `gl3/OPISANIE_2_2_3.md`
EXPECT: «совпадает»; фраза «основную точность даёт HAR-опора» и таблица есть
EVIDENCE: «записано 6 файлов»; «совпадает (6 файлов)»; фраза и обе таблицы в разделе «### Опора и деревья» (строки 69–93 описания); тест `test_real_description_has_phrase_and_table` passed.

## G4 — тесты листа (известный ответ, отказ при неоткрытой паре, мутанты)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st24_*.py`
EXPECT: все passed
EVIDENCE: «18 passed» (12 в `st24_opora`: известный ответ, окно HAR-J, отказ при неоткрытой паре, сверка, 4 мутанта + контроль; 6 в `st24_opis`: фразы, таблица, версия не совпала, мутант знака).

## G5 — счётчики не изменены
CHECK: `shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv docs/plany/xgb/tik/PROSMOTRY.csv`
EXPECT: POPYTKI — как выше; PROSMOTRY — как выше (или дописан только Л13)
EVIDENCE: POPYTKI 7a49348a…ad9c3 — тот же. PROSMOTRY изменён в 15:45:01: +770 строк «пересборка круга … (--peresobrat)» — команда Л13 (в коде Л15 записи в PROSMOTRY нет: `grep PROSMOTRY st24_*.py` — 0); sha256 теперь b5dd8cca0ba0… Закрыто с оговоркой (не доказано, что именно Л13, но путь Л15 не пишет).

## G6 — полный прогон тестов пакета
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > <scratchpad>/full15.txt 2>&1`
EXPECT: 1131 + новые passed; красные из-за Л13 названы
EVIDENCE: «3 failed, 1174 passed in 314.42s»; красные — `test_gl3v_xgbtik_st22_reshenie_run.py` (3 теста, новый файл Л13).
