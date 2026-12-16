# Статическая критика production cadence до outcomes

Прочитаны LJ_PRODUCTION_SCHEDULE.md, G006§18, boundary513 и dev schedule.
Новые panels/forecastvalues/fit/loss не читались. Это оценка проекта,
не production admission и не подтверждение qualification кандидата.

**Whole-year Jan2016→2017 / Jan2018→2019 freeze — новая процедура.**
krug513_515.boundary заменяет cut лишь для Period(VAL+1 Q1); дляQ2
возвращает b.start_time. Он не подтверждает annual freeze коэффициентов.
У screen616 внешний год fit наJanY. Ссылка на513 может пояснять заботу
о validation, но не квалифицирует proposed initial annualfreeze.
Текущее предложение честно признаёт отличие отscreen616, однако фразу
«это согласуется сboundary513» надо сузить до квартального прецедента.

## Рекомендация единого prereg continuation

Самое прямое продолжение квалифицированной dev annual outer процедуры:
каждый внешний год Y, включая full2017 и test2019, имеет cutJanY;
параметры/normalizers/teacher fit заморожены внутри года, state
обновляется причинно. Один schedule вместо special initialfreeze,
годовогоinitialfreeze и последующего другогоannual режима. Это ещё
требует явного production протокола и dev parity, не вывод из качества.

Разделить три вещи в карточке: selection правил по разрешённым годам;
initial training; детерминированная mature adaptation наcutJanY.
Для full правила могут использовать2016 согласно§18. Для test2019
initial training2014–17, validation2018; если2018labels включаются
наJan2019, назвать это конкретным заранее фиксированным adaptation
шагом после фиксации правил, не незаметным расширением initial training.
§18 разрешает mature adaptation, но одного v<cut недостаточно для
произвольной её формы. Root должен утвердить именно включение validation
и одинаковый алгоритм до final, без выбора междуcadences по результату.
Если решено не включатьvalidation, это отдельный новыйfreeze режим,
который нельзя выдавать за прежнюю exact qualified процедуру.

## Неизменные условия точности

Текущая спецификация правильно сохраняет immutable фактические teacher
выдачи и quarter receipts с permanent discard crossquartertargets.
Следует явно добавить replaystate при каждой смене XP parametercut:
fit новыхq/v наdate<cut, затем повтор пути с первых22 наблюдений;
перенос последнегоstate междуcut с заменой параметров не эквивалентен.
Внутриfreeze допускаются только прошлые rawRV updates. Teacher архив
деноминаторов остаётся прежним, даже если XP replay изменил текущий
исторический путь. Не переигрывать2016/2017 teachers новымcut.

Нужны отдельные timestamps model_cut, state_parameter_cut, issue_origin,
receipt_quarter, target_date и archive_admission_cut. Full2018labels2016
могут войти лишь по однажды утверждённому adaptation правилу; неизвестный
source2020+ остаётся отдельным admission blocker. Ни alternativefreeze,
ниannualrefit не разрешают читатьfinal до6/6 и sealedproduction.

Конечное решениеcadence должно предшествовать outcome reads и записываться
одной таблицей. По статическим источникам предпочтителен annualJanY
с явно зарегистрированным validation-adaptation, не новый wholeyearfreeze.
