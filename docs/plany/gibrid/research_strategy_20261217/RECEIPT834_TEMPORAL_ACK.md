# Temporal review: PASS до actual

Проверены только code/PLAN и invented rows. Два actual CSV, статистики и
шесть outer NPZ не декодировались. Нового lock/grant framework нет.

queue834.available_from — следующая origin-дата строго после receipt.
Основной join <=origin при receipt<origin корректен для date-contract
утра09; источник не задаёт отдельный18:00 release. Строгий <origin — явно
отмеченная дополнительная задержка/sensitivity, не исправление clock.
Все branch/start/h сохраняются отдельно. Latest ROW, а не максимум logE,
сохраняет известный terminal; last-valid m/logE отделены как stale.
PENDING/NaT без available_from не становится утренним состоянием.
Archive terminal summary — audit metadata, не operational daily feature.
CENSORED_AUDIT не объявляется исторически известным оперативным правилом.

Независимый date-parser reference сверил primary join на fakes: границы
available date, receipt=current-origin, обе views, отсутствие состояния,
KILLED/CENSORED, stale last-valid, более поздний меньший logE/alarm0 и
отдельные старты. Команда RECEIPT834_TEMPORAL_CHECK прошла с -W error.

Summary gain/linear/cost — исходные totals, не conditional effect по state;
они не должны меняться от выбора start/view. Alarm exposure повторяется
между утрами и не является числом независимых тревог/новым p-value.
Исходный834 group mean отличается от estimand направления841.
Новые пороги, binning, selectors, fit, significance или forecasts не найдены.
Actual допустим только после root commit/GO в согласованном узком scope.

Reviewed bytes:
- receipt834_diagnostic.py: c0d1c27fac9ddc5b2cf55a54f0c66be3ef5ddbf9e969d0438dfaee389a523885
- RECEIPT834_PLAN.md: efe02aa9b9154bd8e8020750b34f4409c5f19a7506e06f196b9cbe937bfe089b
- RECEIPT834_TEMPORAL_CHECK.py: 58ca516e4d3f289fe855000c3c324e753f385a9d6cd50ac8d6cdf4a3afa5b801
