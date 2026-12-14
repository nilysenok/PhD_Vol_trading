# C124. Контракт синтетической проверки

Только после FINAL. Код и тесты отдельно от прежних файлов.
Проверяющий пишет krugi/c124_independent_*.py,
tests/diap/test_c124_pipeline.py, state/c124_pipeline_check_GATES.md
и krugi/c124_pipeline_check_verdict.md. Автор остальные новые
модули c124_*.py. До истории два полных generated CHECK,
proof, заморозка, commit и отдельное решение. Только R.

Экспорт обеих ролей c124_pipeline и c124_independent_pipeline
как C118. SourceCache, callbacks(full,standard,original,descriptors),
score_result, central_result(market,name,*,cache=None,years=None,offset=0).
Диагностики как центры, offset только int 0, у центров также ±1.
18 callbacks в порядке карточки, все кроме CTRL только primary.
Все non-CTRL metadata как C118 с текущим policy_id, offset.
На ошибке c124_partial как C118, до повреждения сохранять ход
решений и известные исполнения. source tables crossings, evening,
events ровно C118-1 со старым ID C118:S5-1 либо C118:S6-1 и
offset 0. Автор c118_sides, проверяющий c118_independent_source.
Это кандидаты REF до учёта состояния. Роли независимо пишут новые
сигналы, решения и исполнение. Деньги C104 и c107_independent_book.

## Новые таблицы для всех non-CTRL

Точное имя и порядок колонок даже для пустых. Время pd.Timestamp
без tz, bar int индекс своего raw с нуля, price fee float.
JSON строки sort_keys=True,separators=(',',':'), точные дроби
str(Fraction), ключи-тикеры, отсутствующая численная величина
null. Сравнение после сортировки.

- decisions. ticker decision_time route selected reason
  Для каждого запроса с 2015. route EARLY на первом T, NIGHT
  по каждому положительному событию REF (кроме EARLY-only),
  SWAP для выбранной замены. selected bool, reason selected,
  blocked или replaced. blocked при любом запрете занятости.
  Для замены только selected. Заявки не зависят от будущего fill.
- orders. ticker decision_time route status bar
  Каждой selected соответствует одна строка filled, div,
  expired либо pending, bar=-1 для двух последних.
- ledger. ticker decision_time route bar timestamp x fee price reason
  Одна строка на фактическое изменение. decision_time и route
  исходной заявки на покупку для обеих сторон. timestamp и price
  открытие, x float 1 или 0 после, fee .0005, reason entry,
  target, time, early_exit либо cap. target только при T<17:00,
  time срок 17:00 включая равенство. cap обычный утренний выход.
- probes. ticker timestamp kind reason witness
  С начала 2015 только при доступном моменте решения. По всем
  срезам, включая отказ. witness JSON, правила ниже.
  Срез на границе ошибки damage=(time,is_open) включается
  при is_open, иначе только строго до. Запрещены будущие fills.

## probes

А, EARLY, NOPEER. kind low на каждом qualified минус в окне
до фиксации включительно. timestamp E. reason по первому отказу
anchor (нет своего E−30), level (W не определён или W≤D), peers
(<8), falling, fixed. witness всегда {"D":float.hex,"W":float.hex
либо null,"g":{peer:ratio}}. g пуст у NOPEER, иначе все валидные
прочие даже при отказе. kind rebound на всех своих положительных
по объёму срезах после фиксации до первого принятия включительно
или 13:50. timestamp T. reason price (вне интервала), peers,
lag (не выше медианы), ready. witness {"own":ratio,"g":{...}}
с теми же правилами, g от E к T. На ready решение даже при
занятости. Срок закрытия ранней позиции независимо от новых заявок.

Б и NEUTRAL. Одна строка kind rotation на каждую дату в 17:50
с непустым L. ticker '*' timestamp среза. reason universe (<9),
leaders (<2), retreat, pool (<2), none (нет восстановления),
swap. witness JSON с ключами L,U,H (сортированные списки),
P (словарь тикер → [r_b,r_c]), out и add (пустые строки кроме
swap). H пуст при universe. P пуст до pool. Все списки всегда
лексикографические. Фактическое решение от своей книги.

В и UNCOND. kind protection по одному на вечернюю покупку при
достижении max(F,T), timestamp max(F,T). Если F≥T, reason late,
иначе missing (нет своего среза), peers, keep либо sell.
witness {"own":ratio либо null,"g":{peer:ratio}}. При late
или missing own null, g пуст. При равном F=T и повреждённом
open входа нет. Даже sell не гарантирует fill.

Остальные probes отсутствуют. Все view имеют исходные бары и
состояния уровней как C118 для проверки следа. Синтетика с
реальными fill у трёх механизмов и контрольных альтернатив,
границы, пропуски, ошибки и сохранённые повреждения. Две полные
матрицы 18 вызовов / 24 книги / 408 массивов в каждой роли на
положительном и пустом опыте. Маркеры C124_BOTH_POSITIVE_PASS
и C124_BOTH_CASH_PASS по разу. CHECK через c124_proof.py,
новый каталог на каждый запуск.
