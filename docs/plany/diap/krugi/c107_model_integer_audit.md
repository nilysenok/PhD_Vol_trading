# C107 — ограниченный аудит публикации integer моделей

**PASS, 2/2 гейта**, только model publication. Это не новый financial
PASS и не замена выполняющейся root сверки ролей.

Источник дефекта C108 — новый flattened model_trace: nullable integer
gain попал в pandas float64. Frozen OWN107 такой таблицы не строит:
`c107_independent_model_tables.fit_tables` сохраняет весь model/trace
как JSON string в model_trees; target_ticks отдельно как строки.
`canonical_integer_columns` не преобразует model_json.

По отдельному разрешению root прочитаны только24 файла:
model_trees.parquet/model_years.parquet шести candidate/primary views
в author/independent `data/run/diap_c107_*_01/selected`.
Цены, дни, trades, результаты/метрики, input arrays и иные таблицы
не читались; fit/book/full verifier не запускались.

Каждая роль:42annual records,36valid моделей и6nofit2015. Для valid
проверен SHA исходного model_json относительно model_years; для nofit —
JSON null и отсутствие modelSHA, без подстановки фиктивной модели.

Проверены именно объявленные целочисленные f0/n/stages/min_leaf/
feature/boundary/leaf, stage/count/sum/residual_sum, gain numerator/
denominator и membership/train-prediction lists. Допустимые float
metadata не объявлялись ошибкой по общему blanket-правилу.
В словарях author51558 и own59232 integer fields; разные количества
объясняются дополнительным own sum рядом с residual_sum. Все имеют
Python int после JSONparse. В каждой роли1916 значений>=2^63,
максимум82bits; JSON roundtrip точен. Float coercion не обнаружен.

У всех24 таблиц сохранены исходные raw SHA, итоги по каждой модели
и nofit отдельно: `state/c107_model_integer_audit.json`, SHA256
`e8c13ad7fa65c657ca556b9293e898f9ced1d3cd85ea5d5e037892af8f923e5e`.
Все C107 sources/outputs неизменны. Вывод узкий: конкретная новая
C108 pandas-inference ошибка в проверенных C107 JSON-публикациях
не воспроизводится. Правильность splits/денег и полное равенство
двух ролей этим отдельным аудитом не утверждаются.
