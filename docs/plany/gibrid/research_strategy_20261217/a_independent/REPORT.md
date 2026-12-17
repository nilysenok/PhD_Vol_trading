# A: независимая synthetic-only проверка Gaussian core

PASS: 17 имён, 18 latent states; 13 независимых групп и 12 сравнений primary.
Команды (без источников, solver и исторических массивов):

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.check
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.primary_check
```

`reference.py` не импортирует primary. Он строит полную covariance всех
наблюдений конечного joint MVN по stationary cross-day covariance, считает
его density и напрямую условное распределение будущего state. Отдельная
augmented [state, same-day noise] recursion проверяется против этой плотной
формулы. Только `primary_check.py` импортирует primary для сравнения.
`RESULT.json` привязан к фактически проверенным исходникам.

Проверены ordinary RV density с log-Jacobian, original MAP penalty с
искусственным переданным τ=1.37, missing/full/empty masks, пустой гражданский
день и correlated partial same-day batches. Непригодные marks сохраняют key,
не assimilate value; повторный key и обратный clock отвергаются.

λ=0 embedding сохраняет полный R и cross-denoising: это не диагонализация
measurement covariance. Проверены sign gauge, белый common/personal-state
quotient с точной компенсацией α/R и unchanged observable density/mean;
source-unit equivariance сохраняет centered θ/penalty, а RV NLL получает
ровно Jacobian сдвиг. Будущий receipt не меняет сохранённый issued state.

Для fixed civil horizons 1/5/22 mean сверена с direct joint conditional law:
есть posterior P и будущая Q, measurement R сокращается с −R_ii/2.
Тест различает exp(mean log RV), правильный observed RV mean и ошибочный
добавочный measurement Jensen term. Сравнение Float64: rtol/atol 2e−11
на искусственных хорошо обусловленных случаях; это не fit tolerance/HP.

Сохранённые причины первых synthetic STOP:

- Локальный NumPy matmul выдавал RuntimeWarning при конечных правильных
  результатах. Независимый oracle использует явный `einsum(optimize=False)`
  с проверкой finite output, без отключения предупреждений; −W error PASS.
- Первый iid-common comparison имел ошибку моего fixture: φ_g изменён на0,
  но q_g оставлен прежним, вопреки Var(z)=1. Исправлен fixture q_g=1;
  первичный алгоритм и критерий сравнения не менялись.

Это приёмка fixed-parameter core, не fit/gradient/local minimum, clock-tail
integration, observation/receipt adapter или forecasting quality. Таких
реализаций/допусков этот отчёт не создаёт. Численные источники, Y/метрики,
full/test2019/OOS не читались; новый модельный fit не запускался.
