# R1 production core: pure numerical checks before fit

17.12.2026. Только синтетика; реальные 838 inputs/r/Y/L_J/fit/loss
не открывались. Формулы R1 по commit f9955b590 не менялись.

core838.py использует actual union D активных origin, fixed 17 веса,
private penalty 22/17 и shared 22 в Hessian. Solver получает только
gathered active rows; inactive private coefficients при unpack ровно 0.
Shared common-only query вычисляется без dot с NaN private входами.
Кап применяется только к query, не к обучающему objective.

Первый pure запуск остановился на finite zero-vector matmul: NumPy
BLAS сообщил divide-by-zero внутри матричного умножения. Прямой разбор
показал конечные аргументы. Для воспроизводимости применён explicit
einsum(optimize=False), как в ordinary836; warning не подавляется.
Это арифметическая реализация тех же gradient/Hessian, не новая модель.

Для обычных |eta|<650 вычисляется исходное rho*exp(-eta), чтобы не
терять точность rho при log/exp roundtrip. Для крайних eta используется
exp(log(rho)-eta). Невмещающийся trial возвращает None и отклоняется
backtracking. Принятый iterate всегда конечен; ошибка сертификата STOP,
не fallback или увеличение допуска. Минимизируется raw ordinary J;
delta относительно beta0 хранится как отдельная описательная величина.

Pure checks PASS:

- active 9 и inactive 0/6/21; active mask не зависит от Y;
- asynchronous dates: D=46 > max n_i=30, правильный суммарный D*m/17;
- m=17/synchronous: 57 coordinates, точные веса 1/17, совпадение R0;
- FD gradient/Hessian, Hessian lower bound 22/17;
- ordinary Newton certificate infinity<=1e-11;
- heavy rho 1e12 и tiny 1e-8;
- отдельная тяжёлая двухстрочная задача вызывает настоящие overflow
  trial rejects и backtracking, затем даёт сертификат<=1e-11;
- neutral response; common-only inactive с NaN private z;
- active unknown KGE и source unknown дают всем четырём L_J;
- m=8 global cold, без fitted сертификата.

CHECK: `python3 -W error -m models_v2.gl3v.gibrid.core838 --self-test`.
Независимые objective/solver/query синтетики reviewer находятся в
review838; их сравнение не читает историю. До source/input/fit нужен
отдельный root freeze К841/core/guard и зарегистрированных стадий.
