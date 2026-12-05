# ZHURNAL_L10 — круг 7, лист Л10 (материалы главы 3), 05.12.2026

Гейты: `GATES_L10.md`. Новых пар на full не открывалось; `st22_otchet` не запускался; `POPYTKI.csv` не менялся (sha256 `7a49348a…c3` до и после), `PROSMOTRY.csv` не трогался. Читались уже открытые пары версии (через `sravn_data.load_xgb`, только чтение).

## Сделано
1. `sravn_data.py`: `version_row(h)` / `version(h)` — h1 из `svodka/VYBOR.csv` (картина А), h5 и h22 из `krug_7/VYBOR.csv` (строка `vybrana`; нет строки или две — отказ). Версии в коде нет. `sravn_proverka.vybor_numbers` берёт числа из `version_row`. Правка docstring в `sravn_run.py`.
2. `sravn_run --write`, `--check`: «сверка: файлы совпали», 0 РАСХОЖДЕНИЙ. Изменились 7 файлов `sravn_harj/` (h5: T12_20v100 · T2c30, h22: T19u25 · T2a; h1 прежний). На full: h5 0,6726 / 0,7258 (отношение 92,68 %, p 0,05766), h22 0,7795 / 0,8848 (88,10 %, p 0,1522).
3. `st23_tables.py` (расчёты), `st23_gl3.py` (`--write`, `--check`, `--check-otchet`): `gl3/PO_GODAM.{csv,md}`, `gl3/TIKERY.{csv,md}`, `gl3/RYADY.md`, шесть рядов `data/regen/gl3v/XGBTIK/ryady_gl3/xgb_tik_h{1,5,22}_{full,test2019}.parquet`.
4. Тесты: `test_gl3v_xgbtik_st23_tables.py` (известные ответы, 3 мутанта), `test_gl3v_xgbtik_sravn_k7_version.py` (версии, мутант, боевая сверка в свежем процессе).

## Отступления и замечания
- **Тест, закрепляющий «одна версия на все горизонты»**: `tests/test_gl3v_xgbtik_sravn_run.py::test_version_from_vybor` — `monkeypatch.setattr(D, "VYBOR", p)` и `assert D.version(1) == ("S1", "F1") and D.version(5) == ("S2", "F2")`. Теперь h5 читается из `krug_7/VYBOR.csv`, тест красный (`('T12_20v100', 'T2c30') == ('S2', 'F2')`). Не менялся; замена — `test_gl3v_xgbtik_sravn_k7_version.py::test_h1_from_picture_a_h5_h22_from_krug_7`. Решение (поправить старый тест) — за дирижёром.
- Разница в % в `OTCHET_KRUG_7.md` (h5 −7,33) и `SRAVNENIE.csv` (−7,32): правило круга делит на HAR-J 0,7258 (константа, 4 знака), сравнение — на 0,725761. XGBoost, HAR-J (до 4 знаков) и p совпали; допуск проверки разницы — 0,02 п. п. (`st23_gl3 --check-otchet`).
- Строки с rv ≤ 0 (по 4 в каждом full-ряде, 0 в 2019) остались в рядах как есть, в QLIKE не входят (правило окна сравнения); число — в RYADY.md.
- В 2025 году строк больше (5362 при h1 против ≈4300 в других годах): как есть в ячейках, не исследовалось (вне листа).
- Красные в полном прогоне: `sravn_run::test_version_from_vybor` (выше) и два `tabl_skaner` (файлы Л11, `tabl_refs.py:68` — фраза о вечерней сессии); к листу Л10 не относятся.
