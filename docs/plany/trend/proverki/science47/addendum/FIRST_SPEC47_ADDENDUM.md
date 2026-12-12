# Отдельные независимые FIRST ожидания дополнения47

Это спецификация до чтения ИЗМЕНЁННОГО API нового partial-unit протокола;
не замена прежних FIRST3daea/4d53. Старый API47 уже прочитан после исходных
FIRST. Все прежние ожидания и тесты остаются, полный24-success golden
behavior не меняется. Новые fixtures получают отдельные SHA/квитанции.
Новые авторы закрепляют собственные source/fixtures SHA отдельной квитанцией.
Никаких финансовых данных, новых запусков или переписывания прежних pins.

1. Совпадающие календари, полностью unit-valid вход: равенство desired u,
одна комиссия/один лаг и fixed17/3 C02; положительный known-answer.
2. Те же календари, необходимый unit-UNKNOWN выход: typed refusal, денег и
native save нет. Старый небезопасный C02 не обязан повторяться.
3. A8 completed, B8 blocked_unit, C8 completed:24 started/24terminal,
реальных рядов/строк16; A/C прежний допуск, B UNKNOWN/NONE, старыйprefix exact.
4. A7 completed+1blocked, B8 completed, C8 completed: A UNKNOWN/NONE;
ни один отсутствующий сосед не исключён из графа, K не0; B/C оцениваются.
5. Семейство dv4completed/raw3completed+1blocked: семейство неполное,
даже если dv полностью известно; запрет выбора только по dv.
6. Все24 blocked: штатно оконченные попытки24, валидных строк0,
все семейства UNKNOWN/NONE; не24 нулевых финансовых серий.
7. Все24completed: прежний настоящий48ledger/save24/rows24/selection
совпадает с исходным успешным протоколом47.
8. Посторонний exception после5started/4completed: stage false, append и
selection не финализированы; фактических новых попыток5, не0/24.
9. typed refusal не должен ловить ValueError/AssertionError/NaN/input pin
или save error как unitblocked; конкретный тип и происхождение проверены. Независимые собственные
состояния и bounded inputs подтверждают фактическую необходимость отказа;
statuslabel не является доказательством. Неподтверждённый отказ — auditFAIL.
10. completed до save, два save одного имени, terminal без started,
смешанный descriptor или потеря refusal reason должны давать RED.
11. UNION24started и16registry =24 попытки, не40; block/unfinished без
registry учтён. Повреждение JSON даёт UNKNOWN+нижнюю границу, не ложный0.
12. Изменение тела239d/сеток/целей/номинала или старых контрольных рядов
для реализации дополнения запрещено; независимая metadata проверка RED.
