# Независимый origin-key gate: PASS; feature clock остаётся закрытым

Подтверждена заранее заданная reference сетка S01 union dates × 17
фиксированных имён за 2015, 2016 и 2018: 12852 ключа. Прочитаны только
S01 date/ticker и девять разрешённых OPORA metadata columns при date<2019.
Никакие текущие RV/J, forecast/target values или fit не открывались.

Собственный dictionary-join независимо от primary pandas merge подтвердил
все 77112 typed key-status строк шести архивов и 72 квартальные сводки.
После начала anchor отсутствующих либо необъяснённых ключей нет.
На 2016 и 2018 вся reference сетка присутствует для всех 17 имён.
На 2015Q4 h22 64 IRAO имеют explicit malo_par, а не missing key.
До октября 2015 действует детерминированный NO_SOURCE_ANCHOR; 10 IRAO
personal-calendar gaps в 2015Q1 сохраняются в общей query сетке.

Это устраняет конкретную гипотезу, что target-conditioned exporter
фактически потерял post-anchor ключи в данном проверенном scope.
Вывод не переносится на другие периоды или первые публикации файлов.
Оригинальное _rows условие finite future raw/nonmissing tp остаётся
особенностью exporter, но на проверенных anchor reference keys оно
не породило пропусков. Metadata availability не означает numeric parity.

Независимо проверенный первичный panel.prepare сохраняет дату raw ряда
и добавляет только y_h/tp_h сдвигом −h. har.regressors включает RV_t,
J_t и rolling average с текущей строкой; feat_shift=0 не делает этот
набор прошлым относительно утреннего origin перед барами t.
Поэтому grid PASS не снимает отдельный feature-clock blocker.

Информационный CONTRACT Г006 допускает same-date closed forecasts при
подтверждении происхождения. Это исключение нельзя автоматически
перенести на K14_QUARTER: его identity с неизменённой closed annual
моделью не установлена. Нельзя также молча перенести дату выдачи на
следующую сессию: тогда нужно заново сопоставить origin и личную цель
s+h; один сдвиг даты без target-clock контракта меняет задачу.

Вердикт ограничен metadata: origin_key_grid_pass=true,
feature_clock_proven=false, exact_closed_early_identity=false,
forecast_values_admitted=false. Следующий отдельный gate должен
предъявить первичный timestamp/export contract, объясняющий готовность
источника, без нового fit или смены горизонта по удобству. Текущие RV
читать для этого нельзя: их численные значения не доказывают, что
они были известны до баров.

CHECK:
`python3 -W error -m docs.plany.gibrid.source_closed_anchor_review.origin_check`
EVIDENCE: origin_validation.json, 12852/77112/72, missing_after_anchor=0.
Старые K14/OPORA файлы и исходные contracts не менялись.
