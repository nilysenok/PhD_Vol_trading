# Техническое исправление на том же fake: FULL действительно найден

Один разрешённый повтор использовал тот же PLAN, seed20261217,80дней/17имён,
tau2, BFGS options, threshold1e−5 и180s budget. Fixture SHA совпал точно.
Первый Fisher FAIL и его output не изменены. Новых seeds/restarts/HP/grid нет.
Изменён только вычислительный backend: innovation adjoints с S solves,
без R/Q inverse, вместо неустойчивого complete-data Fisher score.
Замороженные17 PY прежних core/gradient/RTS/optimizer не редактировались.

| Запуск | Status | Iterations / objective calls | Original J | Original gradient infinity norm |
|---|---|---:|---:|---:|
| Diagonal | CONVERGED | 290 /311 | −1786.017252838 | 9.340125e−6 |
| Full | CONVERGED | 241 /271 | −1852.861606925 | 6.588634e−6 |

Оба original-coordinate gradient удовлетворяют НЕИЗМЕННОМУ1e−5.
Full branch выполнена и выбрана по меньшей past J: разница−66.8443540873.
Один paired exercise занял7.386s. Fast/original gradient gaps соответственно
4.07e−12 и1.17e−12. Final state остаётся FILTER, не smoothed issued forecast.
Локальные/глобальные минимумы или восстановление истинных параметров не заявлены.

Градиент нового backend заранее независимо сверяли на469 regular координатах,
всех222 координатах failed80day endpoint и short-prefix direct Gaussian oracle.
Новые wrapper/step сохраняют frozen start,validate,once body,winner/tie алгоритм;
shared globals не подменялись. Поле `rts_gradient_difference` сохранено из старого
body как legacy name: в recovery оно измеряет ADJOINT/original difference,
а не подтверждает прежний Fisher backend. Backend указан в RUN_INTENT.

Это проверка способности алгоритма использовать новый persistent-common
механизм на ОДНОМ информативном working-law fake. Она не устанавливает, что
A оптимальна для51 задач, переносима на реальные2016/2018 или достигла целей
гибрида. Исторических данных/прогнозов/quality не читали и counter не меняли.
Numerical card, observation-domain/source adapter и random-target integration
этим результатом не разрешены.

[Recovery result](output_adjoint1/RESULT.json) SHA
86cbe5423f8f93be2e02bff2decdf88441df243daaa98965e6cc018bf083979b.
[Original FAIL](output/RESULT.json) SHA
5f5f60b0e4e9dd79303b9a269af7cbb0a24ca9a8cb52477a86a3f650a8a413e8.
[Independent backend proof](../a_independent/ADJOINT_RESULT.json) SHA
4faab075f34cc217a49c0a88d62cd0d97a0c2106540e493ff17cbff36b90258c.
Независимая проверка обоих endpoints завершена: [RECOVERY_RESULT](../a_independent/RECOVERY_RESULT.json),
SHAef6e8542e69842c86b45ba9fe895709de6fa0d7dbb8ae0cbb276e3ae5dc5f731.
Подтверждены original J/все222 gradient coordinates, норма, winner,
тождество PLAN/options/fixture и сохранность первого FAIL. Новый optimizer не запускался.
