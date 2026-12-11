# Независимые narrow RED44.1 до реализации unit-guards

Основание: утверждённая amendment294b106fb; независимый design17eeb…
зафиксирован до её кода. Old public signatures известны: scores44,
phase_result,positions25,diagnostics. Новый cel_unit44 не импортировать.

Регистрируются четыре синтетические известные ошибки old11:
1. mixed-level окно IRAO повышает ch-rank вместо unit-invalid exclusion;
2. frozenphase F=.0071 до20.01,postclose.79/.80 не закрывает фазу;
3. actualpositiveholding при переходе разных единиц выходит изpositions25
безUnitPricingError, хотя bar-series денежных legs ещё не должен работать;
4. Cphase rejected поhistory,actualq0,ноremoved=b удержалunitgap:
diagnostics обязана UNKNOWN до M,не посчитатьэкономическуюприбыль.

Fixtures только generated numpy/Pandas OHLC и zero-rate,17ticker names
изстарогокода; OHLCположительны/согласованы, calendarточен. Нетloaders.
Дляcash случая oldbaseline states подаются явно:continuouslongIRAO,
остальные16flat. Предысториясначала2014достаточнадляHH126/abs63/min20,
доDec18,далееmissingdays→Jan20unitjump. Используютсяреальныеoldrank/
WPA/allocator,монкипатчтолько исходного необсуждаемогоbase signal,
неpositions/unitguard/ранга. Попозициямнеформируетсяscienceledger.

REDпричиныдолжныбытьсемантическимиassertions/DidNotRaise,неImportError,
неошибкаfixture/Numba. Полныйчетырёхтестовыйnarrowrunпоследовательно
однимCPU. ПослеREDавторупередатьлогипутиSHA; sourceнечинитьсамому.
ИсторическийREDнепереписыватьбудущимGREEN; newfreeze+GREENждатьroot.
