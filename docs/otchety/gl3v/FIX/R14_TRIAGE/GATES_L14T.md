# GATES Л14-Т — тесты таблицы 2.8 (R2, GF175), 03.12.2026

Файл тестов: `tests/test_gl3v_r14i_tab28.py`. Оракул — прямое чтение json метаданных и `t3s2/spec.py::spec_of`, не через `t2tab/collect.py`.

ПЕРВАЯ СТРОКА: находка — таблица 2.8, строка XGBoost h22 `UPR8.XG22.L6`: «переобучение раз в год», а в метаданных `UPR8/UPR8.XG22.L6_{dev,add}_s{42,43,44}.json` `cfg.refit = 2` (6 из 6). Причина та же, что у R2: `collect.xgb_hp` ищет `{sid}_h{h}_meta.json` в T2/U. Тест `xfail(strict)`; не исправлено (вне владения тестировщика).

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `pytest tests/test_gl3v_r14i_tab28.py -k "oracle or stale or known"` | семь HP R2 = `hp_by_year["2022"]` Us.L4 (.6g), деревья «среднее 251.778 (мин 131, макс 332)» по `steps[].n_trees` dev+full s42 2017–2025, «переобучение каждые 2 г.» у R2 (`state.retr`) и GF175 (`cfg.refit`), нет «нет в метаданных / нет файла метаданных» | закрыт: passed |
| G2 | `-k "retrain_period or f2f or t400"` | согласие периода с метаданными у всех строк «окна обучения и переобучение»; F2f, F3 — шаги 2017–2026 подряд, «раз в год»; T400 — поля нет, «каждые» не утверждается | закрыт: passed, кроме `UPR8.XG22.L6` (xfail strict, находка) |
| G3 | `-k mutant` | мутанты: retr как 1 (collect), retr как 1 (t_hp), R2 убран из `STATE_SRC`, HP из `params_h5.json` (lr 0,1181) — ловит и оракул на сгенерированных строках, и `build.check` на копии CH2 в tmp_path; подмена строки в CSV — оракул | закрыт: 5 passed |
| G4 | `-k qlike` (`git show 4930f746c`) | `SNAPSHOT.fix`, `slozhnost`, `pins_hard`, все CSV кроме 2_8, строки 2_8 вне R2/GF175 — равны версии коммита | закрыт: passed |
| G5 | `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14i_tab28.py tests/test_gl3v_t2tab*.py` | 0 failed | закрыт: 95 passed, 1 xfailed |

Побочное наблюдение (не тестируется): у XGBoost-рядов с метаданными в T2/UPR8 (`T2S5.S1`, `UPR8.XG1.I120`, `UPR8.XG5.I5`) таблица пишет «нет в метаданных» для HP — та же причина поиска файла; период у них `refit = 1`, совпадает с таблицей.
