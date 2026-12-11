# Узкий ret_k comparator после отдельного root решения

После one-line projectionfix root разрешил дополнительно ONLYret_k token
comparator; остальные сравнения/EPS1e-8/ret252/cash/ownsim без изменений.

Measured adjacent RED:1fail5pass0.02s, actual old audit threshold expression
на isolated AST. Неверный stored18.1948344 вместо18.19483441 был принят,
поскольку binary absdiff9.999997274690031e-9<1e-8. Лог token_red.log.
Все четыре wrong1/2quanta×обаsign и два samecanonicaltoken случая выполнены.

После RED: в saved44.py только helper canonical%.10g equality и вызов
на calendar_income_legacy vs r.ret_k. Global maxerror1e-8 не менялся.
Комплектknown2projectioncases+2wrongvaluethreshold+6tokencases:
10passed0.02s, precision_token_green.log, никакого raw/model/У6.

Перед повтором numericalaudit нужны peer exactdiff и один parent scalar
RED-before/GREEN-after на двух изолированных source snapshots. Run1.log,
PINS/source snapshots и все RED логи сохраняются. Numericalretry пока не GO.
