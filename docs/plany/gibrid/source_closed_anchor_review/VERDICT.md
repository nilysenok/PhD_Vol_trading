# Узкий K14 source-only кандидат подтверждён; exact-closed admission отсутствует

Независимо проверены шесть OPORA/OPORA_T2019 непрозрачных SHA256,
явная проекция девяти metadata columns при date<2019, три закрытых
HARJ_K14 footer и hashes первичного кода/контракта. Forecast/target
values не десериализовались; никакой fit или replay не импортировался.

## Что доказано

Идентифицирован конкретный исторический артефакт ранней квартальной
K14-опоры, а не только метрика или гипотетически восстанавливаемый ряд.
На существующих строках metadata с n_train>0 даты t_max и tp_max
конечны и строго раньше query date; n_train>=250. Ранний anchor
равен началу квартала, tp_max<anchor. На 2016 есть по 4284 metadata
rows во всех шести файлах и горизонтах. Это проверенный кандидат
для последующего ограниченного исследования собственного имени.

До октября 2015 fit metadata отсутствует. На 2015Q4 h22 у IRAO нет
64 строк с fit metadata; этот недостаток нельзя заполнить нулём или
поздней оценкой. Он также не снимает прежние квартальные критерии.

## Почему это не exact closed ранняя компонента

Первичный anchors.py и KAK_SDELANO.md явно различают раннее quarterly
обучение по целям до quarter cut и закрытый annual clock с 2017 года,
62-месячным окном и лагом origin года Y−2. Целевые tp при annual
clock могут находиться позже границы origins Y−2, но всё равно раньше
anchor: t_max и tp_max нельзя смешивать в одну временную границу.
Закрытые HARJ_K14 exports по footer начинаются 03.01.2017. Совпадение
формулы и текстового имени K14 не делает иной fit-clock неизменённой
закрытой моделью. Numeric parity и ex-ante version identity не проверены.

Это не доказательство отсутствия других ранних exact-closed архивов:
проверены конкретные артефакты и описанный ограниченный поиск.

## Дополнительная граница query universe

В LG build.py::_rows(pr) исходные export rows выбираются по finite
будущему pr.raw и nonmissing pr.tp. Поэтому установленная причинность
fit metadata ВНУТРИ уже экспортированных строк не доказывает ex-ante
query grid или происхождение отсутствующих строк.

Новая audit-маска n_train>0 сама не читает future Y/tp, однако применяет
её к уже target-conditioned архиву. Отсутствие archive row нельзя
перевести в утренний availability feature, смену состава группы или
forecast fallback без отдельного query-universe/missingness доказательства.
Source collector признал это ограничение и уточнил свой REPORT.

## Решение

Разрешён только metadata-level provenance-кандидат: его файлы, hashes,
формула/clock и ограничения можно включить в карту ограниченного пула.
Это не разрешение читать численные прогнозы или использовать их в
модели. Следующая numerical/source проверка потребует отдельного gate:
фиксированная ex-ante сетка, трактовка отсутствия и origin/target clocks,
контракт идентичности и независимая проверка значений. Closed fit не
переобучается и не заменяется квартальной версией под старым именем.

CHECK:
`python3 -W error -m docs.plany.gibrid.source_closed_anchor_review.check`
EVIDENCE: validation.json; metadata_candidate_confirmed=true,
exact_closed_early_identity=false, ex_ante_query_universe_proven=false,
forecast_values_admitted=false. Модельные планки не менялись.
