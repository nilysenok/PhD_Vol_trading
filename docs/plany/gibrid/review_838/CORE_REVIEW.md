# Статический и pure review core838 до real inputs

Исторические838values/fit/loss не читались. core838 — чистый модуль
без loader/scorer. Формульных блокеров не обнаружено; разрешён freeze
purecore после отдельного input/guard review, не исполнение fit.

active_set считает n/vintage/pairq на общей историческойknown/path маске.
Design использует толькоактивныестроки; D=unionorigins, весаD/(17n_i),
пенальти22/17private,22shared вHessian. N/A/Vширины1/4/6, K fittedV.
Никаких currentY илиinactive labels вpuredesign API нет.

moments использует rho*exp(−eta) при |eta|<650 иэквивалентное
exp(logrho−eta) внеэтого диапазона; overflowtrial возвращаетNone.
Newton analyticHessian/backtracking отвергает overflowtrials; bounded
roundoff clause требуетменьшийgradient, конечнаяприёмка поfreegradient
<=1e−11 неизменна. Postcap отдельно, inactiveprivateкоординатынулевые.
Predict раздельнообрабатывает common-onlyinactive иprivate-readyactive;
NaNz не попадаетвdot. Globalm8cold оставляетL_J инеподделываетfit.

Основной --self-testWerrorPASS. Независимыеordinary/issue.py имеют
свои J/g/H, root/trust-exact иgatheredqueryapplication. core_synthetic
совпалdesignexact, coefficient<=1e−11 ивсемquery/mask приmixedNaN,
sourceunknown иoldprivatefalse. FDgradient/Hessian, curvature,
permutation/neutral, heavyρ1e−6/1e6, unequalcalendarD>maxniPASS.
Основнойheavy1e12singleoutlier/overflowreject такжеPASS. Обновлённый
core дополнительно реальноотвергаетoverflowtrials вдвухстрочной
синтетике; FD обеихпроизводных/Hessianbound инеизменный
independentcore_synthetic повторноPASS послеарифметическойправки.

Остаются отдельные этапы: exactnative/sourcecard/codeguards доreader,
inputprecontrol безfit, independent rawY/h иquerypathreason/masks,
freezeinputs, realfit/сертификаты/выдачи/support, rootповтор, затем
scorerfreeze/currentquality. PurePASS ничегоизнихнеобъявляетготовым.
