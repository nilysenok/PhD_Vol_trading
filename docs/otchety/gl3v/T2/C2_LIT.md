# C2_LIT — литература к карточке цикла 2 команды №2 (XGBoost), 26.11.2026

Сеть не использовалась. Все записи — по памяти автора, **метаданные не сверены, текст не читался**; это наводки, не доказательства. Ссылки цикла 1 (L1…L19) — `C1_LIT.md`.

| id | источник | что используется | статус |
|---|---|---|---|
| L20 | XGBoost documentation, «Monotonic Constraints» и параметр `monotone_constraints` (xgboost.readthedocs.io, 2.1) | ограничение неубывания отклика по выбранным признакам; задаётся вектором по порядку столбцов | не проверено |
| L21 | Chen T., Guestrin C. (2016). XGBoost. KDD '16 | регуляризация (λ, α, γ, min_child_weight), глубина | = L7 цикла 1 |
| L22 | Christensen K., Siggaard M., Veliyev B. (2023). A machine learning approach to volatility forecasting. J. Financial Econometrics | деревья/бустинг на RV, отбор по важности | = L6; полный текст не читался |
| L23 | Hastie T., Tibshirani R., Friedman J. (2009). The elements of statistical learning (гл. 3, 7, 14: отбор, главные компоненты) | отбор и сжатие признаков по обучающей части (чтобы отбор не видел валидации) | книга не открывалась |
| L24 | Patton A. J. (2011). Volatility forecast comparison using imperfect volatility proxies | QLIKE-оптимальный масштаб — условное среднее; основание ступеней L и контроля K-m | = L1 |
