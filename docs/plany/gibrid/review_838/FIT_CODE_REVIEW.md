# Статический допуск fit838 перед freeze

**Freeze-only PASS.** Реальный fit, ответы и коэффициенты 838 не читались.
Проверены исходники, искусственные gate-тесты и основной pure self-test.
После commit требуется отдельное разрешение root на исторический fit.

Preflight начинается с guard(caller): frozen source520/card/core/formulas,
подписанные metadata inputs и независимый verdict54/918 проверяются
до NPZ. Exact54 и все whole-file hashes835/inputs сверяются до ответа.
Potential6/6 обязателен, но не подменяет actual support после fit.

Обучение получает только selected ACTIVE строки. На global m<9 native
response поля не извлекаются, fit не выполняется, сертификаты NaN.
При m>=9 native ratio/LJ/Y_from_B собираются по одному take, h-anchor
явный, maturity v22<cut и origin<v_h сохранены. Design строится на
этом же subset; counts active, unionD и веса сравниваются с metadata.
Inactive Y не входят objective; fixed17 penalty/mass не меняются.

Точная инженерная граница: NPZ извлекает целый именованный массив
перед numpy-индексацией [take]. Поэтому selected-only относится к
сохранённым fit inputs и objective, а не к частичной декомпрессии файла.
Величины inactive не используются в fit и не экспортируются как ответы.

N/A/V имеют отдельные ordinary решения; K использует fitted V. Free
index, X, penalty и beta экспортируются; сертификат учитывает все
свободные координаты, objective_zero и penalty. Query masks сверяются
с подписанными metadata. Common-only inactive, active без private-ready,
NaN private KGE и post-cap соответствуют карточке. Breadth учитывает
только ACTIVE имена и раздельные различия V/A,V/K. Все 54 блоковых,
918 личных и 6 совместных гейтов сохраняют прежние критерии.

fit_synthetic.py PASS: source/preflight STOP до NPZ, native field access
только под global_ready, selected response invariant и exact free index.
Primary --self-test и независимый core_synthetic PASS под Werror.
Текущих Y, scorer или новых quality в fit runner нет.

Подпись SHA256 fit838.py:
`9c1523209aa666723bf93fc89b13599bbe88fa2a5b07dad7a035436372786e83`.

Следующий этап после root freeze/message: независимые raw historical
Y_h/LJ_h на selected строках, все 144 решения и сертификата, 308040
прогнозов, 918 personal и 6 actual support гейтов. До их PASS качество
закрыто; HYBRID_COMPATIBILITY_PENDING не снимается dev результатом.
