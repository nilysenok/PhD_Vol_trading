# Независимый input/support verdict 837

После rootsourcecommit4179db3fd и подтверждённого полного primaryexport
выполнен реальный независимый devCHECK. Source-model admission520
проверен до любого reader; scope только DEV2016/2018.

PASS:54native +q0,918личных записей,385050прогнозов всех5голов;
максимальная относительная ошибка2.95000610296574e−15, одновременно
absolute/relative<=1e−11. Проверены mass/mu/cap/ESS/temperature,
unknown/cold/common masks, signedfield shapes/dtypes/SHA и nativeorigin.

Свой CSV parser восстановил requiredFriday, lastobservation сNA без
backfill, strictD+2, q/c иq0. RawS01 восстановил private sessionY_h/v_h,
quality22path/B; проверены s<v1<v5<v22<cut иh-anchor exactcanonical828,
затем второй835ratio. QuerycurrentY в checker не вычисляется.
Причинный KGE использован из прежнего подписанного квалифицированного
835/828basis с точным fieldcompare; новыйKGEfit не выполнялся.
Веса иmu независимо посчитаны NumPy/brentq, неprimarytemperature.

Все6supportгейтов совпали: full3/4+outer, T2019 11/12+outer накаждомh.
Первая попытка полностью прошла54численныхфайла, затем остановилась
на порядке строк h приsupportcompare. Точный trace сохранён в
STOP_KEY_ORDER0.log; исправлен толькоkeyalignment обеих таблиц.
Полный повторPASS, формулы/модельные данные/допуски не менялись.

validation.json и personal/gateCSV являются свидетельствами именно
input/issuance/support. Прогнозные метрики ирешения quality не читались.
Послеrootповтора можно отдельно зафиксироватьscorer доcurrentY;
этот PASS не устанавливаетулучшение и не закрываетцелиГ006.

CHECK: `python3 -W error docs/plany/gibrid/review_837/verify.py --verify-root-authorized`.
Внеявногоrootразрешения verifyбезфлагаSTOP доrealreads.
