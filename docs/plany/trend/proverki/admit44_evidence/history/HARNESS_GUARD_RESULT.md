# Harness-only RED/fix/GREEN, без научного запуска

Root разрешил изолированные AST fragments с fakeIO; own model и production
data loaders не импортировались. Реальных рынков/численного audit44:0.

До изменения driver:7semanticRED0.27s,pytest exit1. Точные отказы:
unsafe ROOT output fake write; existing TMP overwrite; dont_write_bytecode
не установлен перед data import; NaT Arrow bound достиг fake reader;
acceptedstat/duringread/cashdigest не проверялись. Полный harness_guard_red.log,
исходный driver04892ae0… в harness_beforefix/proverka44.py.

После узких guard fixes:тот же test_harness_guards.py,7passed0.24s,exit0,
harness_guard_green.log. Financial own44_core/own44_metrics/saved44 не менялись.
Дополнительно после GREEN: stable acceptedstat всех5 source путей до чтения
и после загрузки; ранее уже covered cash/corporate guard в тех же probes.

Guard changes: output exclusive/under resolvedTMP (preflight до IO, atomic x);
sys.dont_write_bytecode перед ROOT imports; explicit NaT/tz bound rejection
до reader; accepted source stats и independently reconstructed boundedbook
digest/frame сверяются с43precount. Никакого fullfuture CSV hash: sourcebook
streaming record-date cutoff ДО чтения cashvalues; corporate source толькоstat
ссылается на ранее принятый bounded proof, без новой raw metadata нормализации.
ROOT audit write guard + фактический beforeafter pin check, не hardcoded claim.

Будущие outputs result.json и parent_result.json оба exclusive TMP; результат
не содержит UTC/outputpath, comparison должен быть exact на frozen inputs.
Нужны обновлённые4source pins и повторный staticpeer PASS до root numerical GO.
