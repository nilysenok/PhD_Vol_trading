# GATES L13 — правки круга 4 (ряд ставки владельца, легенда, пробелы тестов), 04.12.2026

Задание: `docs/plany/diap/zadaniya/L13_pravki_krug4.md`. Закрыто 6 из 6.

G1 Таблицы l6 пересобраны, показатели П1 прежние
- CHECK: `python3 scripts/diap/l6_a_tablicy.py && python3 scripts/diap/l6_a_tablicy.py --check`
- EXPECT: код 0, последняя строка `OK`; шесть показателей П1 (S5: 1,2794; 1,8438; 1,0660; 0,7414; −1,8653; 57,8067. S6: 2,0571; 3,7054; 3,0860; 1,9724; −4,6641; 61,3842) не меняются
- EVIDENCE: сборка код 0 (l6_stavka_rashozhdeniya.csv: 6 строк; l6_spravochnye.csv: 154 строк), `--check` → `OK`; `git status`: `l6_svod.csv`, `l6_opredeleniya.csv`, `l6_parametry.csv`, `l6_fig41_sverka.csv`, `l6_po_tikeram.csv` не изменились (побайтно прежние), т.е. шесть показателей прежние; S5 схема печати 1,279370 и S6 2,057072 в `l6_svod`.

G2 Ставка владельца в l6_stavka.csv, отрезки расхождения записаны
- CHECK: `grep -c "нет источника" docs/plany/diap/tables/l6_stavka.csv`; просмотр `tables/l6_stavka_rashozhdeniya.csv`
- EXPECT: 0 пометок; отрезки считаются из данных; осень 2024 — по данным
- EVIDENCE: grep → 0. Отрезки (печать / ключевая / дат): 2024-09-16…2024-10-25 18 / 19 / 30; 2025-06-09…07-27 21 / 20 / 46; 07-28…09-14 21 / 18 / 45; 09-15…10-24 21 / 17 / 38; 10-27…12-21 21 / 16,5 / 50; 12-22…12-30 21 / 16 / 9; всего 218 из 1089. Осень 2024 подтверждена данными (тест `test_l6_klyuch_tablicy_na_diske_soglasovany_i_bez_pometki_net_istochnika`).

G3 Отчёт пересобран; запрещённые записи вне приложения и «Где лежит» отсутствуют
- CHECK: `python3 scripts/diap/l9_otchet.py && python3 scripts/diap/l9_otchet.py --check`; `awk '/^## 10\. Приложение/{exit} {print}' docs/plany/diap/OTCHET_A.md | grep -c -E 'нет источника|\.py:[0-9]|1e-10'`; то же для текста от `## 11.`
- EXPECT: код 0, `OK`; 0 вне разрешённых мест
- EVIDENCE: сборка `записан …OTCHET_A.md`, `--check` → `OK`, код 0; grep до приложения → 0; grep от раздела 11 → 0 (ссылки `файл.py:строки` — только в «Строки исходного кода» приложения).

G4 Тесты и три мутации
- CHECK: `python3 -m pytest tests/diap -q -k "not integr"`; `python3 <scratchpad>/mut_l13.py M0|M2|M3|M5` (подмена в памяти)
- EXPECT: passed; каждая мутация роняет свой тест
- EVIDENCE: `318 passed, 1 deselected`. M0 (контроль) 26 passed; M2 («торгуют» за все годы) → 2 failed в `test_l6_torguyut.py`; M3 (объединение вместо пересечения) → 2 failed в `test_l7_sravnenie.py`; M5 (NaN проходит сверку) → 4 failed в `test_a_proverka.py`.

G5 Сквозная проверка
- CHECK: `python3 scripts/diap/a_proverka.py`
- EXPECT: 7 шагов `OK`, код 0
- EVIDENCE: 7 шагов `OK` (l7 sverka, check, proverka-svoda; l6 --check; сверка l6/l7; l9 --check; pytest 54 с), итог `OK`, код 0.

G6 Владение файлами
- CHECK: `git status --short -uall`
- EXPECT: только файлы владения из задания
- EVIDENCE: изменены: `scripts/diap/{l6_a_tablicy,l6_raschet,l6_stavka,l6_sverka,l9_format,l9_glavnoe,l9_konec,l9_legenda,l9_otchet,l9_razdely_b}.py`, новые `l6_klyuch.py`, `l9_stavka.py`; тесты `test_a_proverka.py`, `test_l9_glavnoe.py`, `test_l9_pravki.py`, новые `test_l6_klyuch.py`, `test_l6_torguyut.py`, `test_l7_sravnenie.py`, `test_l9_stavka.py`; `tables/l6_{po_godam,spravochnye,stavka,vhody}.csv`, новая `l6_stavka_rashozhdeniya.csv`; `OTCHET_A.md`, `L6_OTCHET.md`, `GATES_L13.md`. `l7_ocenka.py`, `l7_raschet.py`, `l7_varianty.py`, `l2_*`, `l3_*`, legacy, `fastbt/`, `manifest.json` — не тронуты. Незнакомые `??` (`krugi/itog_*.md`, `zadaniya/L13_*.md`, `vyhod/ishodnye`, `vyhod/povtor`) были до начала.
