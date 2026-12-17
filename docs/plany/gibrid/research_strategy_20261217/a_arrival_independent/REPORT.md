# Независимая synthetic-only проверка personal arrival

PASS: `python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_arrival_independent.check`.
Две размерности (1 и17 имён), все h=(1,5,22). Фактических source/raw/Y,
исторических forecast arrays, fit или новых HP здесь нет. Weekday π —
явный аргумент искусственного опыта, не оценённый календарь.

`reference.py` не импортирует primary math/model. Он использует полный
перебор 2^D Bernoulli paths, combinatorial negative-binomial/binomial law,
свою прямую Gaussian future mean с posterior cross-covariances и свой
uniform envelope. `check.py` импортирует primary только для сравнения.

Проверено:

- Short weekly Bernoulli paths и exact π=0/1 days: q_h(d) и остаток
  Pr(N_D<h) совпадают с primary log-DP после каждого дня. h>D — tail1.
- Constant-p negative-binomial weights и произвольная Gaussian future mean:
  независимая сумма совпадает с конечным partial для scalar/17/h1,5,22.
- T_h — h-й key строго после origin. Friday→weekday/weekend clocks и
  случай last_day=origin−3 подтверждают, что сегодня не считается, но
  latent state проходит через все неизвестные civil days до future target.
- Детерминированный clock даёт ровно одну future mean, не сумму первых h.
  Constant unit mean даёт partial=1−tail, а не перенормированную единицу.
- Bound error=M_sup·tail и relative bound=error/F_partial совпадают с
  независимыми формулами; более длинная независимая интеграция с остатком
  остаётся внутри исходного интервала. Обе заданные tolerance проверены.
- Нулевой weekly arrival, слишком малый max_days и last_day>=origin
  останавливают выдачу. Resource STOP не возвращает частичный forecast.

Доказательство M_sup: при diagonal A, |φ_j|<1 и diagonal Q,
|H A^n m|≤Σ|H_j m_j|. PSD P даёт |P_jk|≤sqrt(P_jj P_kk), поэтому
H A^n P(A^n)'H'≤(Σ|H_j|sqrt(P_jj))². Innovation variance ограничена
ΣH_j²v_stat,j. После exp получаем заявленный единый envelope для всех n.
Это не доказательство для произвольной nonnormal stable matrix A.

Сертификат — математический truncation bound при объявленном законе,
не directed-rounding сертификат floating arithmetic и не эмпирическое
доказательство exogenous/independent arrival clock. Первый pure запуск
поймал строгий unit partial≤1 при крошечном log-sum roundoff; уточнён
только toy ceiling (1+1e−12), сохранены parity и строго partial_h22<1.
Primary код/порог/tail формулы не менялись; повтор PASS. Все результаты
в RESULT.json относятся исключительно к искусственным массивам.

Проверенные code bytes (без дополнительного lock/framework):

- `models_v2/gl3v/gibrid/dynamic_joint_a/tail.py`: `7e732aa55576db58b5821b4d4ca70f995f49f5fa53a4c77147b2f1a39570bc93`
- `models_v2/gl3v/gibrid/dynamic_joint_a/arrival.py`: `c5a0089ec56abea14591d8efcbb66bbf6afcfa3485c3b1792af61b194a1a0a30`
- `models_v2/gl3v/gibrid/dynamic_joint_a/arrival_synthetic.py`: `8c6de9cbc1e3b5c2098729bb9aa8fd0105b0b4c8b6c0243654536e77aba364c6`
- `docs/plany/gibrid/research_strategy_20261217/a_arrival_independent/reference.py`: `95e26a9177e7a8413baca6e27adc216f5fafe991f5690d499a09a2db36b38019`
- `docs/plany/gibrid/research_strategy_20261217/a_arrival_independent/check.py`: `7804afb2faceb4580956c6a6f21a293681b200152fce0b9cfd996a53ca5e75e5`

Дополнительный вызов primary `arrival_synthetic` дошёл до exclusive записи
и завершился FileExistsError: ARRIVAL_REPORT.json уже существовал.
Его байты не изменены, повтор/удаление не выполнялись; этот запуск не
обозначается отдельным primary PASS. Независимый check повторён и прошёл.
