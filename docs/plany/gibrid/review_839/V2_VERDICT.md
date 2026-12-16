# Повторная предкритика 839 V2: math-only / card-prep

**PASS для подготовки одной карточки по V2.** Прежние замечания о
масштабе rank и неопределённом fallback устранены. Это не разрешение
читать historical inputs, считать rank на истории, fit или качество.
Нужны root freeze карточки/кода и отдельные последующие этапы.

## Rank и source identity

Один tau=1e−12 sigma_max([sqrt(W)XI,sqrt(W)XD]) фиксируется доprojection.
Тот же абсолютный tau выбирает nuisance subspace и считает residual
rank; относительного к шумовому residual порога больше нет. Spectra,
reference/tau и все три rank экспортируются. Невалидная матрица/SVD —
technicalSTOP, а не повод присвоить rank-fallback. Имена и source
координаты не подбираются по результатам rank.

Основной pure --check PASS. Независимая v2_synthetic.py сравнила direct
U projection с truncated coefficient projection на asynchronous centers:
правильный полный rank, exact-confounding rank0 и constant rank0;
общая положительная перенормировка W сохраняет решение gate. Сохранён
counterexample старого порога: naive rank16 на roundoff, corrected0.
Ни optimizer, ни source/model history эти проверки не использовали.

## Единая политика теперь точная

C всегда immutable V838, включая его support/fallback/masks; rank839
его не меняет. m<9 — всеLJ. Noncold valid-rank failure: Ifit, S=K=I,
Theta0, без unrestricted Sfit, blocksource-supportfalse. Это constrained
policy, не сертификат unrestricted Js minimum. В будущих артефактах
I certificate и fittedS=false/rankfallback должны быть различимы;
нельзя требовать полного Sgradient<=1e−11 от такой fallback записи.

Все54rank/potential рассчитываются до любого нового I/Sfit. Если global
3/4 либо9/12 плюсouter/all6 не проходит, вся проба STOP доfit/quality.
ПриglobalPASS rank-fallback кварталы сохраняются в общей оценке, но
не могут стать выигрышем противI. Послеfit отдельно требуется actual
breadth>=9ACTIVE с>=22eligible ираздельными>=22capped S/I,S/K actions;
повторныйglobalgate обязателен доquality. Common-only не заменяет breadth.

Эта политика не обещает одинаковых моделей во всех контролях, но
сохраняет одинаковую exante query eligibility и все оценочные строки.
Она не портит C=V838 ради нового rankfilter. Независимая синтетика
подтвердила embedding I сTheta0: S=K=I идо/после той жеcap.

## Неизменные условия и границы

Joint s<v1<v5<v22<cut, правильные h-опоры, fixed17D, A/centers иquery
common/private masks остаются838 R1. Никакого расширения maturity,
нового max-age или backfill; stale state ровно last admitted Friday/D+2
с прежним c-age. NO_COLLECTION — технический STOP, providerNA — прежний
fallback. C не является входом S и не переобучается на ranksubset.

Matched private a/calendar вI/S, Helmert constraints иpenalty согласованы.
S/K меняет толькоprivatequeryq, commongammaq остаётсяactual. Structural
zero-sum только дляfullreadyA доcap; arithmetic mass/gain не сохраняется.
Одинаковый полный comparatorlist, исходнаяM17, RMSE/MAE противXP/LJ и
совместныеquality6/6 теперь зафиксированы доистории. S/I — refit comparison,
не causal source effect. Near-collinearity иnonlinear drift остаются
ограничениями даже при rankPASS; novelty толькоNF heterogeneity.

Подпись относится к версиям SHA256:

- MATH_DRAFT `e8623da4871c95898a891ab2f134fd77c2a9f1632522cda2049b992e127ee7b8`
- SUPPORT_V2 `088ed07ab6efa11a4d6eeb92e3fe4b9d62e1d5c5c1aec37e66d4e9963aadc1a2`
- pure.py `3169f5dc4ebcefdbbdadb5b5835e6f6f1a60d769a352dfbd9ae68f55e4918ec5`

Card-prep PASS не является algorithm/input/fit admission. Все реальные
839 значения остаются закрыты; final composition compatibility pending.

## Переподпись после двух запрошенных текстовых уточнений

Точный diff подтверждён восстановлением прежних SHA без изменения файлов:
замена «невзвешенный» обратно на «weighted» в одной фразе MATH даёт
прежний bec533ce…; удаление ровно двух новых строк manifest/certificate
из SUPPORT даёт прежний9b7c9e5a…. Других отличий этих документов нет.
Новые строки явно фиксируют fitted_S=false, parameter_source=I,
certificate=I_ONLY и отдельный сертификат I. Это ранее согласованная
политика, не новая модель. Терминология X_I устраняет двойное взвешивание.
Pure.py byte-unchanged3169f5dc…; формулы/порог/код не менялись.
Подписи выше перевыпущены на текущие bytes. История/fit не запускались.
