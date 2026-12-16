# STOP pure solver 839 до исторических inputs

На синтетике seed8393, m17, 26 строк/имя, асинхронных origins и
единственном rho=10^6 при остальных10^-8, старый float64 solve838
остановился после256 Newton iterations: gradient_inf=2.6012969556177268e-10.
Требование1e-11 не выполнено. Исторические839 inputs/rank/r/Y не читались.

До этого test-helper использовал BLAS matmul в FD Hessian comparison,
вызвав RuntimeWarning divide-by-zero при конечных входах под -W error.
В test-helper заменён только этот способ умножения на optimize=False
einsum, как в838. Предупреждение не подавлялось.

Первоначальная попытка longdouble накопления проходила synthetic, но
последующая обязательная проверка mantissa выявила arm64: np.longdouble
совпадает с float64, nmant52. Поэтому прежний PASS не является проверкой
расширенной точности; вариант longdouble отвергнут до истории. Вариант
mantissa guard честно остановил обе pure-команды, не замолчал подмену.

Финальная численная корректировка до любых исторических839 данных:
ordinary839 сохраняет Newton/Armijo/rounded-decrease логику838 и тот же
objective. beta/r/weights/penalty, eta/exp/gradient — Decimal40; analytic
Hessian и Newton direction — float64, beta обновляется Decimal40.
Сохраняются canonical unicode decimal coefficients и их all-free
сертификат через codec839; float/object/longdouble padding не пишется.
Query использует явную float64 projection beta. Допуск, число iterations,
penalties и модель не менялись. Никакой dependency/install не нужен.

Повтор `python3 -W error -m docs.plany.gibrid.prospective_839.core_synthetic`
прошёл121/153 FD/Hessian/permutation/forward-design/heavy-tail/q0/cold
и literal I-only rank fallback. Это pure проверка, не historical admission.

`python3 -W error -m docs.plany.gibrid.prospective_839.codec_synthetic`
запускает два свежих процесса: их153-параметрические Decimal40 NPZ
byte-identical, SHA256287c1a28b35a3864bbdd01428f05162e7824d472703ead1b485ea7413eb25eed.
Decode возвращает в точности beta, raw/delta и gradient certificate;
переносимость не полагается на platform longdouble.

Финальная канонизация до freeze: Decimal Context40/ROUND_HALF_EVEN
задаётся явно, codec использует scientific format(v,'E') без зависимости
от ambient capitals. Повтор двух fresh processes PASS; final archive
SHA256ded0f1d9aa0cbf0be5b4270bb1551fea800f940d1cf2c37aae17c6b29d876cd4.
Предыдущий hash относится к промежуточному str-codec, не current export.
