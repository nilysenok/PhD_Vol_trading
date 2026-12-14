# C125. Проверка на generated до R

Только после FINAL и согласования API. Независимый проверяющий
ведёт krugi/c125_independent_*.py и tests/diap/test_c125_pipeline.py,
state/c125_pipeline_check_GATES.md, krugi/c125_pipeline_check_verdict.md.
Автор остальные новые c125_*.py. История только после заморозки,
двух полных proof, git и отдельного GO. Никаких V/OOS.

У обеих ролей API C120 в c125_pipeline и c125_independent_pipeline.
SourceCache, callbacks(full,standard,original,descriptors),
score_result, central_result(market,name,*,cache=None,years=None,offset=0).
У центральных политик offset строгий int −1,0,1. Диагностика
только offset 0. Все ID C125, порядок карточки. У CTRL прежние
четыре представления. Остальные только primary. Metadata policy_id,
offset, policy_years, source_digest, evidence как C120. Частичные
ошибки c125_partial включая доступные решения и исполнения до
повреждения. Исполнение C116 c116_orders / c116_independent_execution.
Книги C104 и c107_independent_book. На реальном вызове защита
независимых архивов, без чтения ответов другой стороны.

## Сохранение свидетельств

У каждого non-CTRL все таблицы C120. У REF118 evening и events
в точности C118-1 со старым ID и offset=0 и дополнительно
crossings. Автор использует c118_sides, проверяющий собственный
c118_independent_source. У остальных никаких crossings.
events схема c114_votes.EVENTS. Только при accepted на дате d
включая прогрев. bar — индекс raw собственного бара 17:40 d,
signal_start 17:40, signal_time 17:50. admission_ready True,
reason ready, Q0 на d, L_star=F_d. source_id ровно
C125|{strategy}|{ticker}|{signal_time.isoformat()}|{name}|{offset}.
Вывод решений, заявок и исполнений на этих событиях как C116.

У новых политик evening в порядке ticker day end_bar reason stats
admitted, как C118. Строка для каждой STANDARD-даты своей бумаги,
включая 2014, end_bar=-1 при отсутствии точного бара.
При damage в T решения до T, включая ровно T только для
ошибки открытия. admitted bool только для accepted.
reason первое по порядку, stats пустая строка до вычисления
механизма. Для всех previous (нет p или разрыв>4), slots
(нет хотя бы одного обязательного бара обеих дат или v0),
warmup (нет готовности любой даты), затем механизм.
stats JSON sort_keys=True,separators=(',',':'), дроби
str(Fraction) без округления, номера баров raw int. При готовности
общие поля p (YYYY-MM-DD), F (float.hex от F_d). Далее

- А. Добавить B (float.hex B_p), W (float.hex Wstd_p),
  hit (список индексов баров ниже C_p в порядке времени),
  sold (точная сумма их объёмов), base (сумма объёмов первых
  k баров p). reason decline (не прошли C_p относительно
  B_p либо O_p), reclaim (не прошли требования C_d),
  touch (нет hit), volume (нет малости), accepted.
  RECLAIM пропускает touch и volume, stats полные.
- Б. Добавить prev (float.hex F_p), hit (список индексов с
  close≤C_p в окне). reason leader (C_p≤F_p), gap (O_d≤C_p),
  growth (C_d≤O_d), touch (пустой hit), accepted.
  GAPUP пропускает touch, stats полные.
- В. Добавить now и prev (точные J_d,J_p), all (список
  доступных peers), down (список peers с O_d<C_p), обе
  сортировки по тикеру. reason level (C_d≤F_d), growth
  (C_d≤O_d), volume (J_d≤J_p), peers (n<8), breadth
  (нарушена доля), accepted. OPENFLOW пропускает breadth.

В свидетельствах передавать полный вклад даже при отказе на
первом шаге механизма. Бары для дополнительных окон проверять
на стадии slots. При одинаковых условиях diagnostics и центра
общий набор информации должен совпадать.

Две полные синтетики positive/cash с реальными 16 callbacks
у каждой роли, 22 книги / 374 массива, два обязательных маркера
C125_BOTH_POSITIVE_PASS и C125_BOTH_CASH_PASS по разу.
Положительная матрица требует настоящих входов каждого центра.
Проверить все соседние условия, отмены, абляции, границы,
правый край, будущие изменения, кеш, частичные ошибки,
стоимость, сохранённый аудит, повреждения с пересчётом SHA.
CHECK c125_proof.py, свой каталог на роль.
