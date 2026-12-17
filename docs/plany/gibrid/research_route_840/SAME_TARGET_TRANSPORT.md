# Same-target transport: математика сохранена, численный путь STOP

Статус STOP_B_PROTOCOL_14 по независимой архитектурной критике. Здесь нет
разрешения вычислять новые quotes, support, fit либо quality.

Нулевая ordinal индексация: F22 из origin u с индексом a имеет target a+22.
F5 из t с индексом a+17 имеет тот же target. На утро t закрыты лишь 16
последующих после u сессий; после receipt бара t известна 17-я. Тогда надо
взять уже выданную версию F5(t), а не текущую F5(t+1), у которой target a+23.
Future target date для доказательства ordinal identity не нужна. Бар t
должен иметь POSITIVE evidence наличия до cut; weekend quote не заменяет
native origin. Все версии и знаменатели immutable. Ускорение feedback —
5 сессий, не 17. Для F5/F1 аналогично 4 перехода и ускорение 1; h1 N/A.

Пусть F — исходный F22, Q — более поздний F5, Y — общий target.
rho=Y/F, q=Q/F, z=(Y-Q)/F. Тождественно E[rho|X]=E[q|X]+E[z|X].
Условный bias b(X), а не marginal mean, необходим. Совершенные conditional
means образуют martingale в LEVEL; log mean имеет Jensen drift. Для
несовершенного Q tower law не действует. Пример Q=cF при уже оптимальном
F: наивный перенос cF ухудшает QLIKE на 1/c+log(c)-1, правильная bias
поправка возвращает F без выигрыша.

При одном linear smoother T на mature L: b_hat=T(rho-q)=T rho-T q.
На pending U corrected response равен mu_rho(X_U)+[q_U-mu_q(X_U)].
Matched content control — mu_rho(X_U) на ТЕХ ЖЕ U, cut и весах. Он отделяет
quote innovation от переноса зрелой калибровки на большее число origins.
Если U=L и bias — unpenalized WLS на [1,x], normal equations дают ровно
тот же direct precision objective/gradient для всех коэффициентов.
Ridge difference сама по себе только penalty/projection, не новый сигнал.

Исходный truth pool сохраняет quarter purge. Pending U нельзя выбирать по
будущему target date, validity Y или eventual availability. Bias из interior
L не идентифицирует bias на boundary U без transport assumption. На законных
завершённых кварталах можно виртуально скрыть поздние Y и после их зрелости
опровергать transfer; это не доказывает перенос на запрещённые boundary Y.
Отрицательный corrected response нельзя просто clip без изменения задачи;
precision formulation с заранее глобально положительным ограниченным
v=1+x*theta может оставаться выпуклой, но это не исправляет protocol blocker.

Г006 §1 допускает заранее заданные различные правила горизонтов: h1 N/A
сам по себе не общий запрет incremental circle. Однако §14 без исключения
требует одной даты происхождения у прогнозов разных горизонтов. F22(u) и
F5(t17) имеют разные origin. Учебная роль Q и зрелость на fitcut не меняют
этот факт; §18 не создаёт явного исключения. Поэтому нет numerical card и
нет подмены forbidden predictor названием pseudo-label. См. независимый
review_840_contingency_b/PRECRITIQUE.md и итоговый protocol verdict.
