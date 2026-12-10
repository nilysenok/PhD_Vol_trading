# S5/1734 R_ONLY: независимый вердикт codeleaf

GO для синтетической подготовки: закрыто 4/4 гейта, 82 PASS за 240.18 s. R22/own22 и V этим вердиктом не разрешаются. Настоящие рынки, aliases, CEL, пропуска и замки не создавались/не открывались.

На всех 22 фиксированных описаниях совпали untouched frozen E.poschitat, single-pass CP collector и собственные 20 childpaths: сигналы, прошлый отбор, relative-row, задержка входа, исполнение, рост-выход. Отдельно совпали собственные DPS→paymentbar/entryban, книга/комиссии, все показатели R/R1/R2, годы, weighted-child W5 и RAW IRAO decomposition. Авторские позиции собственная реализация не потребляет. Общие границы: frozen runtime/bootstrap, bounded raw ETL, canonical normalizer/metadata. Остальная legacy платформа не реализовывалась.

В базовом K20 действительно активны 262 исключённых paper-period rows после lookback, 24 периода с различным допуском бумаг, 571 изменённый growth bar, 28662 nonidentity relative points, 818 fractional bars. Взаимозачёт комиссии 0.0003330000000000069 ненулевой. Полная fixture содержит 1273 childtrades; W5 удаляет 7 входящих в окно R. Future-corruption prefixes для отбора/relative/growth сохраняются. Hand-known partial fee/dividend, cross-year/cash-calendar/DD и искусственный RAW IRAO gap проверены; реальные мутации same-bar/fees/relative denominator/aggregate weight обнаруживаются.

Fresh `-I -B` COLD и отдельный WARM повторили одинаковую базу; 17 cache inventory entries сохранили hashes. Проверены фактический fixture digest, compiler/CPU context, 35 source files и namespace. FD identity/predicate/lease/selectedhash и точные native price/index/rate readers проходят. Согласованная модель угроз не расширялась.

До PASS исправлены найденные CSV-header, missing-manifest/inventory/crossbinding, None-fallback, cache-file, bootstrap metadata/OPT и lifecycle evidence дефекты. Плотная исходная fixture не создавала netting: гейт отказал; добавлены synthetic missing late/morning slots, правила и 22 описания сохранены. Собственный перенос test fixture пропустил import copy и физическое разрешение /var; оба отказа устранены без ослабления guard. Все прежние финансовые числа неизменны.

CHECK из рабочего дерева gl3-v-diap:
`python3 -m pytest tests/diap/test_s5_1734_r_only.py -q`

Source/test bundle SHA256: `5fb65a509e71bae3413c9e55821418635556f5885aef5db4475ce12875c604c6`.
Доказательства, test SHA и неизменный native 31 SHA — в `state/s5_1734_r_only_check_GATES.md`.

Не сделано: исторические 22+22, проверка opening на R, будущий own CLI с долговечным RUN и V-stage. Перед R нужны отдельные неизменные stage config/proof и parent GO после личного CHECK. CSV author/own разделены заранее в контракте, физически не созданы. RAW-воспроизводимость не доказывает экономическую корректность unit-gap или денежную потерю капитала.
