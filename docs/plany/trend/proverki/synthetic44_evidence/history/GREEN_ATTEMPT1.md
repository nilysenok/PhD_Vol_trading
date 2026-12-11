# UNIT44.1: первый GREEN после source12 freeze

11.12.2026, около 04:50 MSK. Только синтетика, один CPU последовательно.
Реальных моделей44/рыночных загрузок44: 0. ROOT/source44 не менялись.

FILES05ceaaec90b8e3986d93fe9cc497a764a120c4d21382d4c5199631c5eb10592d,
patch6d9a617eecb4e8b0ebb90381260e9f12c9df75cfad68d5b9a7452671c97a319c.
Все12 файлов проверены по manifest до и после: exact. Снимки source12_before.json
и source12_after_attempt1.json. Оболочка пишет EXIT_CODE результата pytest;
её собственный exit0 не означает, что вложенный pytest прошёл.

Команды выполнялись из trend worktree. Полные stdout/stderr в отдельных логах.

1. UNIT44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
   /tmp/test44/test_trend_cel44_unit_behavior.py -q
   --basetemp=/tmp/test44_green_public_tmp
   pytest exit0: 4 passed,1.82s. Те же четыре semantic RED теперь GREEN.
   green_public.log SHA7a0d6e187f8fbc28d31311f9579912f6fdc5910b90f424a0996680c863598980.

2. UNIT44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
   /tmp/test44/test_trend_cel44_unit_contract.py
   /tmp/test44/test_trend_cel44_unit_ledger.py -q
   --basetemp=/tmp/test44_green_contract_tmp
   pytest exit1:20 passed,6 failed,1.75s.
   green_contract.log SHAd6afd7f10ae1aec8e4a0a7076b2645fd172ed919f76ca17f081cfb2f63917a34.
   Пять случаев: тестовый oracle ожидал boolFalse для недоступных endpoints,
   source fail-closed raisesValueError. Это несовпадение API representation,
   не доказательство допустимости будущих данных. Шестой: object() fixture
   не имеет development mode/bars и отвергнут validate_development44 до модели.

3. TREND44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
   /tmp/trend44_tests/test_trend_cel44_*.py -q
   -k 'not test_fullcopy_open_svod_itog_and_check_without_ROOTwrites'
   --basetemp=/tmp/trend44_unit_original_tmp
   pytest exit1:118 passed,3 failed,1 deselected,19.86s.
   green_original_without_deferred.log сохраняет полный trace.
   Все три failure: controlled_allocator scores44 lambda принимает3 аргумента,
   новый caller передаёт четвёртый level-mask. До assertions не дошло.

Причины переданы root ДО любых изменений тестов. Ожидания/production не менялись.
Предложены только явное разделение available arithmetic и unavailable отказа,
development synthetic context для ledger и optional level arg для stub.
Требуется подтверждение root перед адаптацией. Полный GREEN пока НЕ заявляется.
Один original fullcopy node остаётся deferred до настоящих devrows44; G6 OPEN.
