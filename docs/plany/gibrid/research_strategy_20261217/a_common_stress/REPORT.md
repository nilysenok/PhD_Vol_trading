# Один сильный synthetic common exercise: FAIL сохранён

Predeclared [PLAN](PLAN.json):17 имён,80 civil дней, seed20261217,
phi_common0.96, lambda0.65…1.25, малые private/measurement noises.
Tau2 и все BFGS options заданы только для этого искусственного теста до запуска.
Нет grid/restart/retuning, исторических данных или изменения счётчика trials.
Замороженные core/forward/RTS/optimizer файлы не менялись.

Единственный запуск завершился за2.20s. Diagonal solve:25 итераций,
123 objective calls, SciPy status2 (precision/line-search failure).
Затем сработала ORIGINAL_CERTIFICATE_MISMATCH. Original J=−1429.222616657;
original free-gradient infinity norm215.184761, требование1e−5 не выполнено.
Full solve НЕ запускался. Поэтому способность этой реализации получить
улучшенный FULL point на сильном общем процессе пока НЕ подтверждена.
Это не отрицательный результат о существовании общего сигнала в fake law.

## Что обнаружила диагностика endpoint без нового fit

J RTS и исходного forward отличается лишь на6.82e−13. Но Fisher gradient
имеет infinity norm864947.315 вместо215.184761; max coordinate gap865031.983.
У fitted R eigenvalues примерно6.257e−12…17.238, condition number2.75e12.
У innovation S minimum eigenvalue0.005827 и max condition number2959.4.
Значит наблюдаемая likelihood вычисляется значительно устойчивее, чем
complete-data Fisher score с отдельным R inverse. Это конкретная гипотеза
о cancellation в W−W E[ee′]W; независимая endpoint проверка ещё нужна.
Proper penalty/finite MAP existence не гарантируют хорошую обусловленность
каждого допустимого промежуточного R. Физические hard floors/jitter не вводились.

Одна ad-hoc проверка S использовала matmul и дала известные backend warnings;
этот факт сохранён в DIAGNOSIS. Повтор только диагностики через проверенный
einsum с -W error прошёл. Primary optimizer и frozen equations не менялись.

## Граница вывода и следующий технический вопрос

Прежние хорошо обусловленные synthetic equivalence tests остаются верными
в их scope, но недостаточны как разрешение исторического optimizer.
Нельзя считать маленькое J discrepancy подтверждением градиента или optimum.
Нельзя продолжить FULL, ослабить certificate либо подстроить fixture молча.
Возможное исправление — reverse/adjoint derivative самой innovation recursion,
использующая S solves без опасного отдельного R inverse. Это вычислительное
изменение той же задачи, а не новый источник/модель; пока оно не реализовано.
Повтор optimizer требует явно отделённого technical-recovery решения с теми
же fake данными/options и сохранением нынешнего FAIL.

[RESULT](output/RESULT.json) хранит endpoint/сертификат;
[DIAGNOSIS](output/DIAGNOSIS.json) — conditioning и пять худших координат.
RUN_INTENT и TERMINAL сохранены. Исторический fit/source/model admission отсутствует;
истинные latent параметры не восстанавливались и global optimum не заявлялся.
