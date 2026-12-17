# SAME strong17 fake exercise: independent endpoint closure — PASS

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.recovery_check
```

Проверены exact retry RESULT86cbe542…, неизменный original FAIL5f5f60b0…,
общий PLAN/fixture, τ2 и те же optimizer options/wall budget. После
исправления только numerical backend выполнены ровно два model solves.
Сам independent checker optimizer не запускает.

Для обоих сохранённых θ все222 gradient coordinates и J заново вычислены
frozen original forward code, независимо от runtime adjoint certificate:

| Endpoint | Original J | Free gradient ∞ | Iterations / calls |
|---|---:|---:|---:|
| Diagonal | −1786.017252838022 | 9.340125e−6 | 290 /311 |
| Full | −1852.861606925293 | 6.588634e−6 | 241 /271 |

Оба gradient norms проходят исходный explicit gtol1e−5. Original J/gradient
совпали с сохранёнными endpoint certificates по прежним2e−11/2e−9 критериям.
Full выбран корректно: его past J меньше на66.8443540873. Null constraints
diagonal, сохранённый past location и отсутствие local/global minimum
claims проверены. Исходная Fisher/certificate failure осталась FAIL.

Это завершение одного сильного synthetic stress, а не эмпирический выигрыш
QLIKE, parameter recovery, переносимость на годы или достижение целей
гибрида. Исторические source/RV/Y/metrics и trial counter не затрагивались.
Новых seeds, τ/options, restarts или optimizer grid не было.
`RECOVERY_RESULT.json` связывает exact inputs и read-only checker.
