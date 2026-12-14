# C114. Только синтетика для FINAL 0ba20174f

До кода подтвердить API. Проверяющий пишет только c114_independent_*.py,
tests/diap/test_c114_pipeline.py, свои GATES и review. Автор пишет
остальные новые c114_*.py, proof, общие stage и saved, свои GATES.
Никаких реальных данных, запусков R/V, fit и изменения прежних файлов.

c114_pipeline и c114_independent_pipeline экспортируют SourceCache,
central_result(market,name,*,cache=None,years=None,h=30), callbacks
и score_result как C113. C110 prepare каждой роли, B0 simulate своей
роли, контроль как C113. CENTRAL использует полную рамку C110,
включая события прогрева, до 2015 без позиции. metadata как C113
без обучения и owner, с h. Ошибка несёт c114_partial dict таблиц.
Стандартные таблицы money, source_native/common/calendar как C113.
events строго ticker source_id strategy bar signal_start signal_time
signal_date admission_ready Q0 L_star reason. reason ready.
source_id = C114|S5|AFLT|2015-03-02T11:10:00|C114:S5-1|30
с T.isoformat(). L_star равен порогу стратегии. decisions = C110
decisions плюс ticker (для сверки достаточно ticker source_id bar
decision_time action selected reason). triples по каждому наблюдаемому
бару окна §2 включая прогрев и отказы. Точные столбцы
ticker bar i0 i1 a b complete peers n sa sb ready level hit first.
i0/i1 индексы в raw как bar, −1 если нет/вне сессии, v0 сохраняет
индекс. a,b знаки своей тройки, оба 0 при неполной. peers целая
битовая маска по sorted 17 (младший бит первый), без себя, n и
sa,sb суммы даже при неполной своей. ready только индикаторы §3,
level bool проверки цены при ready, hit всё до квоты, first после.
Цены, объёмы и времена доступны по индексам в positions.
c114_independent_fixtures.markets(cash=False) как C113, заполнить
все 6 с входом и выходом и отдельно cash. c114_generated как C113.
Проверяющий ведёт pytest, включая BOTH и маркеры как C113, мутации
§6, C1, partial/error, saved corruptions. Автор повторяет полный
CHECK после freeze. Только отдельное решение после commit даёт R.
