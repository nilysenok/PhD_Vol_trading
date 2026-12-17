# POLISH2: continuation из всех13 собственных POLISH1 endpoints

Проспективная численная поправка после strict paired forecast FAIL2015Q3:
J relative1.614e−11 при неизменном допуске1e−11; abs3.3e−14. Fixed-θ math54
и все13 собственных independent TRAIN solves уже выполнены; это ещё не
полный strict learned-prediction PASS. Старый FAIL/forecasts сохраняются.
Новых quality/Y/full/test2019/OOS данных не открывать ради этой поправки.

Одна и та же J, τ1, prior, source, θ domains, starts и tail/forecast tolerances.
Новый конечный gtol1e−10 для ВСЕХ13 prefixes, обоихD/FULL, из ИХ СОБСТВЕННЫХ
сохранённых POLISH1 точек. Не повторять original/centered/POLISH1 stages,
не уточнять только проигравший cut, не копировать независимуюθ. Начальный
FULL остаётся исторически тем же, созданным из originalD; здесь начинается
только post-convergence continuation собственного FULL. Никакого fake scipy2.
Remaining total budget2000 на endpoint включает все прежние iterations.

Primary wrapper переиспользует frozen run842_fit_polish.execute/polish и
centered_step.refine. Source preload один раз на каждый из2 endpoints;
global potential54 beforefit и content-prefix reuse13 сохраняются. Original
J/free gradient проверяются, terminal m/P/day берутся из original evaluate
на новой точке. PastJ winner пересчитывается после обоихpolish, exacttieD.
Defaultdenial до IO, отдельные newconfig/version/output, прежние code/outputs
не меняются. Preserve oldfullreceipt41a215e7… и failure26ab2487… поexactSHA.

Более строгий gtol НЕ гарантирует forecast agreement. Полная независимая
реализация тоже продолжает только собственные endpoints с тем же новым
правилом. Старые first-pass/all13 proofs не переименовываются новыми; нужны
newfit/forecast/proof identities и прежняя abs AND rel1e−11 проверка.
Нет требования доказать global optimum и нет нового scientific candidate.
До rootfreeze/review/explicitGO новый caller не читает actual source/θ и
не запускает continuation. Счётчик quality не меняется от численной поправки.

CHECK: python3 -W error -m docs.plany.gibrid.prospective_842.polish2_synthetic
Fake sourcecache2 endpoints, ownD/FULL/strictgtol, totalbudget, terminalstate/day
и defaultdeny; objective/refiner stub для routing, не новая проверка MAP theory.
