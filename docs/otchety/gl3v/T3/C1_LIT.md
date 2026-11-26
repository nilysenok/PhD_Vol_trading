# C1_LIT — литература и первичные источники к карточке цикла 1 команды №3 (LightGBM), 26.11.2026

Правило: источник — первичный (исходник библиотеки, документация, DOI/arXiv издателя). Пересказ — только наводка. У каждой записи указано, что именно проверено `curl` (название, журнал, DOI, текст исходника), и что **не** перечитывалось (содержание статьи). Содержательные утверждения из статей в карточке — «по постановке автора статьи», не мои выводы. Метод проверки: `curl -s -L` к `api.crossref.org/works/<doi>`, `export.arxiv.org`, `raw.githubusercontent.com`, `lightgbm.readthedocs.io`, `papers.nips.cc`, `jmlr.org`; даты проверки — 26.11.2026.

## Первичные источники по библиотеке

**L1. LightGBM, `python-package/lightgbm/callback.py` (ветка master).** URL: https://raw.githubusercontent.com/microsoft/LightGBM/master/python-package/lightgbm/callback.py — проверено 26.11.2026 (получен текст, 21 272 байта). Строки 333–336: `is_dart = any(env.params.get(alias, "") == "dart" ...)`; `self.enabled = False`; `_log_warning("Early stopping is not available in dart mode")`. Докстринг (строки ≈ 488–489): «If using ``boosting_type="dart"``, this callback has no effect and early stopping will not be performed.» Последний релиз по API GitHub: v4.7.0, опубликован 2026-07-18 (проверено 26.11.2026). Версия, которой обучалась диссертация, в репозитории не сохранена; поведение старых версий не проверялось. Используется: механизм аномалии LightGBM h=5 (карточка §1.1 п. 2, H-T3-1).

**L2. LightGBM, документация параметров.** URL: https://lightgbm.readthedocs.io/en/latest/Parameters.html — проверено 26.11.2026. Текст: `bagging_freq` default 0 («0 means disable bagging»), «bagging is only effective when bagging_freq > 0 and bagging_fraction < 1.0»; `deterministic` default false («set force_col_wise=true or force_row_wise=true when setting deterministic=true»); `use_missing` default true. Используется: мёртвый `subsample` при `bagging_freq=0` (карточка §1.1 п. 3, MT3-05), детерминизм прогонов (§0), родные NaN (S2c).

**L3. Rashmi K. V., Gilad-Bachrach R. DART: Dropouts meet Multiple Additive Regression Trees. AISTATS 2015; arXiv:1505.01866.** URL: https://arxiv.org/abs/1505.01866 — проверено 26.11.2026 (название и дата подачи 2015-05-07 по API arXiv). Содержание не перечитывалось; в карточке используется только факт определения метода (dropout деревьев с перенормировкой), из которого следует немонотонность валидационной кривой — это вывод автора карточки, не цитата.

**L4. Ke G. et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NIPS 2017.** URL: https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html — проверено 26.11.2026 (название страницы). Содержание не перечитывалось; используется как ссылка на листовой (leaf-wise) рост и GOSS/EFB для цикла 2.

## Оценка прогнозов волатильности, функция потерь, поправка уровня

**L5. Patton A. J. Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics 160(1), 2011, 246–256.** DOI: 10.1016/j.jeconom.2010.03.034 — проверено 26.11.2026 (название и журнал по Crossref). Содержание не перечитывалось; в карточке — как постановка: ранжирование прогнозов по согласованной функции потерь (в том числе QLIKE) устойчиво к шуму прокси волатильности. Привязка K5 (множитель, оптимальный для QLIKE) — вывод автора карточки.

**L6. Gneiting T. Making and evaluating point forecasts. JASA 106(494), 2011, 746–762.** DOI: 10.1198/jasa.2011.r10138 — проверено 26.11.2026 (название и журнал по Crossref). Содержание не перечитывалось; используется как ссылка на согласованные функции потерь для точечных прогнозов (раздел 9, цель gamma).

**L7. Bollerslev T., Patton A. J., Quaedvlieg R. Exploiting the errors: A simple approach for improved volatility forecasting. Journal of Econometrics 192(1), 2016, 1–18.** DOI: 10.1016/j.jeconom.2015.10.007 — проверено 26.11.2026 (название и журнал по Crossref; аннотации в Crossref нет). Содержание не перечитывалось; утверждение «эффект RQ слабее на длинных горизонтах» в карточке — помета ❓ (проверить при составлении цикла 2).

**L8. Corsi F. A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics 7(2), 2009, 174–196.** DOI: 10.1093/jjfinec/nbp001 — проверено 26.11.2026 (название и журнал по Crossref). Используется как определение регрессоров `rv_d`, `rv_w`, `rv_m` (сырые лаги допустимы в LightGBM; модель HAR-J — нет).

**L9. Christensen K., Siggaard M., Veliyev B. A machine learning approach to volatility forecasting. Journal of Financial Econometrics 21(5), 1680–1727 (онлайн 2022, том 2023).** DOI: 10.1093/jjfinec/nbac020 — проверено 26.11.2026; аннотация прочитана по Crossref: ML (регуляризация, деревья, нейросети) конкурентоспособна и обыгрывает линейку HAR, «даже если единственные предикторы — дневные, недельные и месячные лаги реализованной дисперсии»; выигрыши «более выражены на длинных горизонтах» (авторы объясняют большей персистентностью ML-моделей); ML «минимально настраивалась». Остальной текст не перечитывался. Используется: H-T3-9.

**L10. Duan N. Smearing estimate: a nonparametric retransformation method. JASA 78(383), 1983, 605–610.** DOI: 10.1080/01621459.1983.10478017 — проверено 26.11.2026 (название и журнал по Crossref). Используется: K6 (сглаживание Дуана) как непараметрическая поправка при обратном преобразовании из ln.

**L11. Hansen P. R., Lunde A. A forecast comparison of volatility models: does anything beat a GARCH(1,1)? Journal of Applied Econometrics 20(7), 2005, 873–889.** DOI: 10.1002/jae.800 — проверено 26.11.2026 (название и журнал по Crossref). Используется: MCS (справочно, `stats.mcs`).

**L12. Harvey D., Leybourne S., Newbold P. Testing the equality of prediction mean squared errors. International Journal of Forecasting 13(2), 1997, 281–291.** DOI: 10.1016/S0169-2070(96)00719-4 — проверено 26.11.2026 (название и журнал по Crossref). Используется: ссылка на поправку малых выборок для DM при многошаговых прогнозах (L0 использует Ньюи–Уэст; поправка HLN не реализована — вопрос к L0, не к T3).

## Валидация временных рядов, очистка, поиск гиперпараметров

**L13. Bergmeir C., Hyndman R. J., Koo B. A note on the validity of cross-validation for evaluating autoregressive time series prediction. Computational Statistics & Data Analysis 120, 2018, 70–83.** DOI: 10.1016/j.csda.2017.11.003 — проверено 26.11.2026 (название и журнал по Crossref). Содержание не перечитывалось; используется как ссылка к блокированной проверке и очистке границы (S5a).

**L14. Racine J. Consistent cross-validatory model-selection for dependent data: hv-block cross-validation. Journal of Econometrics 99(1), 2000, 39–61.** DOI: 10.1016/S0304-4076(00)00030-0 — проверено 26.11.2026 (название и журнал по Crossref). Используется: ссылка на h-block очистку при зависимых данных (S5a, внутренние фолды S4).

**L15. Bergstra J., Bengio Y. Random search for hyper-parameter optimization. JMLR 13(10), 2012, 281–305.** URL: https://jmlr.org/papers/v13/bergstra12a.html — проверено 26.11.2026 (название и выходные данные страницы JMLR). Содержание не перечитывалось; используется как обоснование случайного/LHS-поиска вместо сетки (S4).

**L16. Li L., Jamieson K., DeSalvo G., Rostamizadeh A., Talwalkar A. Hyperband: a novel bandit-based approach to hyperparameter optimization. JMLR 18(185), 2018, 1–52; arXiv:1603.06560.** URL: https://jmlr.org/papers/v18/16-558.html и https://arxiv.org/abs/1603.06560 — проверено 26.11.2026 (название и выходные данные страницы JMLR; название и дата подачи 2016-03-21 по API arXiv). Используется: идея последовательного отсечения (successive halving) в S4 (100 → 25 → 6).

## Внутренние источники (проверены чтением 26.11.2026)

`docs/otchety/gl3v/audit/A1.md`, `A3.md`; `docs/otchety/2026-10-25_etap5_lightgbm.md`, `etap5_B.md`, `uroven2.md`, `d13.md`, `d15.md`, `d12.md` (строка 7); `docs/otchety/xgb_lgbm_full_v1/README.md`, `CONCLUSIONS_E.md`, `lightgbm/FINAL_CONFIG.json`, `lightgbm/GATES_C_lgbm.md`, `lightgbm/C_L1_AXES.csv`; `moex_volatility/scripts/walk_forward_full.py` (строки 51–52, 100–250), `models/lightgbm/params_h5.json`; `data/regen/features_pit_v3.config.json`; `docs/otchety/m0/pit_v2_sverka_rv.csv`; `models_v2/gl3v/common/*.py` (интерфейс L0 на 13:4x).

**Не найдено / не подтверждено.** (1) Список замечаний и литература Пересецкого — не входит в карточку T3. (2) Прямого сравнения «старая матрица → PIT» на фиксированных HP и цели шкалы О в прочитанных документах нет. (3) Версия LightGBM при обучении диссертации — не сохранена. (4) Определение знака «bias ln» в таблице диагностики `xgb_lgbm_full_v1` не найдено в прочитанных файлах.
