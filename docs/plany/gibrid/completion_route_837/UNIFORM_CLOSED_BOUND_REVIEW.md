# Независимая math/scope критика uniform closed-bound proposal

Только текст и символическая алгебра. Данные, forecasts, surrogate
метрики, численные lambda/delta или fit не использовались. Проверены
proposal, Г006§7/18, исходное определение Г001 и аудит продолжений Г005.
**Head proof корректен с уточнением агрегации; final gate не снимается.**

## Верхняя оценка loss

При r=y/F>0 функция ell(b)=r exp(−b)+b−log(r)−1 имеет вторую производную
r exp(−b)>0. Максимум на [−delta,delta] находится на концах. В частности
U=r cosh(delta)−log(r)−1+|delta−r sinh(delta)|; это та же endpoint envelope,
не фактический прогноз. Pointwise bound суммируется с исходными M17
весами, не требуя независимости closed inputs. Для absolute/squared
errors endpoint envelope также корректна на forecast interval.

U>=loss(F), поскольку b=0 разрешён. Поэтому эта конструкция не спасает
непрошедший F относительно тех же known native comparators. Даже
успешный F требует дополнительного запаса для положительной delta.
Уменьшать её после просмотра margins/loss запрещено. Здесь delta
остаётся символической; ни один envelope score не рассчитывался.

Существенное уточнение: mean_i sqrt(mean_i endpoint-max squared error)
ограничивает **dev mean-name RMSE**, а не final pooled RMSE. Для final
paket_metr→tab3.metr нужен sqrt(sum_valid max(error²)/N_valid)×10⁴;
MAE аналогично pooled sum/N×10⁴. При разных личных RMS среднее корней
не является верхней оценкой корня pooled MSE — даже при равных n_i.
Для final и dev должны быть две явно разные агрегации. QLIKE M17
и личная breadth сохраняют исходные1/(17n_i); после исключения периода
n_i пересчитывается. Точный protocol tolerance также нужен на личных
M17-вкладах, а не только на raw per-name mean.

## Action breadth и coupled contrasts

T_a(u)=u+clip(lambda(a−u),±delta) непрерывна; slope поu равен1 либо
1−lambda. При0<lambda<1 интегрирование даёт обе Lipschitz границы и
сохранение знака. Разные cap states не нарушают доказательство.
Общий fallback T(u)=u тоже подходит. Нужен действительно один closed
stream и один availability mask для candidate/control, независимый
от auxiliary. Aux-dependent fallback/разные H/L/X ломают lower bound.

Усиленный action threshold epsilon/(1−lambda) достаточен при заранее
фиксированнойlambda. Это не выборlambda поepsilon, не сохранение
loss ranking и не доказательство пользы closed inputs. Delta0 исключена
как own-only; положительнаяdelta сама по себе не доказывает существенное
экономическое участие опор на реально capped участках.

Сравнение U(candidate)<actual native-control loss корректно. Для
hybridized controls oracle lower bound и предложенный общий-a contrast
необходимы отдельно. Oracle min поinterval верно достигается при
b=clip(log(y/F_control),±delta); это оценочная нижняя граница, не forecast.
MAE/MSE lower bounds — distance доinterval, с соответствующей агрегацией.

Точный finite-sup разбор по четырём breakpoints корректен: обе головы
uncapped дают монотонную функцию exp(−lambda a); candidate-only uncapped
даёт выпуклый contrast, control-only uncapped — вогнутый с возможным
максимумом при G_control=y. Поэтому endpoints, эта внутренняя точка
и constant tails покрывают supremum. Сумма клеточных sup допустима
как консервативная общая оценка, даже если реальные closed streams
связаны между именами/датами. Реализация и численная квалификация такого
оператора здесь отсутствуют. Не подменять им фактическую final оценку.

Произвольная неизвестная closed benchmark могла бы иметь loss0;
строго победить её uniformly нельзя. Envelope не сертифицирует DM,
p-values, фактическое первое место или все целиГ006 без admitted рядов.

## Scope: head или полный pipeline

ПоГ001 прогноз должен быть собран из closed моделей и известных сведений;
Г006§7 сохраняет их как опоры без переобучения. Функция с явным H/L/X
внутри выдачи принципиально отличается от own-only+benchmark и может
быть предметом composition review. В исходных текстах нет заданного
минимального веса каждой опоры каждый день; такой запрет не придумывается.
Но влияние cap, роль компонентов и unknown fallback требуют описания
и последующего отчёта, а не только формальнойlambda>0.

Г006§18 требует честные forecasts компонент, causal clock и допустимый
пул, запрещает замену отсутствующих ранних рядов будущими. Г005 продлевает
работу, не отменяет этот состав/протокол. Универсальное неравенство
не доказывает существование, единицы, h-alignment или доступность
конкретных H/L/X. Поэтому по действующему тексту это **не завершённый
альтернативный early-pipeline certificate** и не разрешение final.

Условно полноценную схему можно было бы зарегистрировать отдельно:
causal producer F с проверенным teacher/state/update графом, fixed head
и common availability, successful universal early loss/action certificate
против достаточных known comparators, forward closed source proof и
явное принятие такого способа квалификации в scope review. Это набор
дополнительных условий, не следствие одного head inequality.

Особенно важно: F/его training rows/teacher bank/selector не зависят
от неизвестных closed inputs. Если G или его ошибки/availability входят
в будущий updateF, producer path уже меняется сclosedstream; bound для
фиксированного F-path не покрывает такой feedback. Нужен отдельный
полный proof или неизменный независимый auxiliary producer.

HYBRID_COMPATIBILITY_PENDING остаётся. Никаких новых данных/численных
surrogate metrics/final/source admissions и выбораlambda/delta нет.
Вердикт разрешает обсуждать математику, но не выдаёт действующую карточку,
реализованный evaluator или выполненную раннюю квалификацию.

## Повтор после текстовой поправки агрегации

Текущий proposal явно разделяет dev mean-name bounds и final pooled
U_R_final/U_A_final с масштабом10⁴ и знаменателем sum_i n_i. Аналогичное
разделение добавлено к oracle lower bounds. Эта поправка достаточна:
замечание об агрегации устранено без данных, surrogate scores или выбора
параметров. Остальные математические и scope выводы выше не меняются;
head proof не снимает HYBRID_COMPATIBILITY_PENDING/§18 source требования.
