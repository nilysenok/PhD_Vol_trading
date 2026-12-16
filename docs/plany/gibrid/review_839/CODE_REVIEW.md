# Freeze-only review К842/core839/ordinary839/codec839/input839

**PASS для фиксации карты и чистого кода.** Исторические839inputs,
rank на истории, ответы, model fit и качество не читались/неисполнялись.
Синтетические optimizer проверки разрешены только на искусственных
матрицах. Следующий исторический caller требует отдельного review,
freeze и rootразрешения.

## Модель, design и policy

Core допускает fit толькоI/S; C явно отвергается как immutableV838.
Common R1 basis, active rows, unionD/fixed17weights иcenters совпадают
V2. Размерности121/153, matchedprivateintercept/calendar, penalty
22/17private и22shared, Helmert constraints иboundedsource/2 корректны.
Свой design дал exactX/weights/penalty на асинхронном synthetic наборе.
Rank использует один исходный augmented scale доprojection; exact
confounding отвергнут. Полные spectra иC archive policy сохранены.

Predict отделяет common-onlyinactive отactiveprivate-ready. Никакого
0×NaN; K меняет толькоprivatequeryq, sharedq остаётсяactual. Source,
path иKGE masks совпадают838; globalm8cold оставляетL_J. Structural
S/Kcontrast проверяется отдельно отcap иsubset. I embedding имеет
Theta0, S/Kfallback равныI; это не certificate unrestrictedSminimum.
Глобальныйpotential gate долюбыхfit должен реализовать будущийcaller;
в этом purecore он сознательно не выдаётся за исполненный.

## Численная процедура и storage

Старыйfloat64 heavy-tailSTOP и отвергнутыйlongdouble вариант сохранены
в STOP_PURE_SOLVER0: на arm64longdouble имеетnmant52. Его не считаем
extendedprecision и не используем как основание этогоPASS.

Финальныйordinary839 фиксирует Decimal Context40 ROUND_HALF_EVEN.
X/r/w/pen иfloat64direction переводятся exactDecimal.from_float.
J, penalty, zero start, Newton/Armijo, limits иfreegradient1e−11 не
изменены. Decimaleta/exp/g иbeta updates устраняют false certificate
после округления; Hessian/direction остаютсяfloat64. Nonfinite tw и
curvature отвергаются до принятияtrial. Overflow не замещаетсяfallback.

Exactbeta хранится canonical Unicode scientific decimal strings с
precision40; object/longdouble bytes не экспортируются. Codec отвергает
wrongprecision, nonfinite илишниеdigits, exactroundtrip подтверждён.
Query использует явнуюfloat64projection этойbeta; она не называется
вторым точным optimum. Ambient rounding/capitals не меняют результат.

## Независимые доказательства на синтетике

Свой optimizer: scipyroot старт и mpmath55 refinement, своя rawJ/g/H
алгебра с точными исходнымиfloat inputs. ПровереныI121/S153 nominal и
singleheavyρ1e6 с остальнымиρ1e−8. Primaryfreegrad, вычисленный заново
mpmath55, максимум5.4062e−12; максимальноерасхождениеbeta2.8055e−13,
forecast2.23e−16. Все сертификаты проходят1e−11 безослабления. Проверены
unpack/nameconstraints, mixedmasks, stateq0, rank и codec roundtrip.

Финальные стабильныеbytes перепроверены полным повтором core_check.py.
Guard_check.py использует только temporaryfakefiles: source lineage,
V2commit a07d742a0, frozen caller иprior838certs. Заменаформул даже
вcurrentHEAD отказывает. Настоящийinput839guard не запускался.
Независимые core_validation.json, codec_check иguard_check — pureonly;
они не устанавливают readiness на исторических данных.

## Подписи версий SHA256

- К842 `829a572a7c9e662fb373acc28046321dd690795fc4bfff141d8c08a14a9047f4`
- core `e354a53b898a3c1465673b4ebdff174e1158c99c0851b42d9e679b09d6656e26`
- ordinary `d299c57a9e1997b90a556690641485f03efec3d5a83dd90b14092a2d8d693bad`
- codec `c96077dbe32665966c4f5bdea2f4ba7c90380bca6ca575a91d7f29e1e149d941`
- guard `6bfba9fdb3727fa75f6e26157f5549f519d7ca9cc91a7e048da0754dce0c07fd`

Metadata/rank, fit/issue, actualsupport иquality остаются отдельными
гейтами. HYBRID_COMPATIBILITY_PENDING/final/source ограничения сохранены.
Новых historical surrogate metrics илипрогнозов этот review не создаёт.
