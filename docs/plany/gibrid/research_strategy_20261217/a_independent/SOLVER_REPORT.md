# A component: bounded synthetic optimizer review — PASS

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.solver_check
```

Проверены4 новых primary optimizer modules. Старые core/forward/RTS и их
proof bindings не менялись. Это вычислительная приёмка одного компонента A,
не утверждение, что единая архитектура должна описывать все51 задачи.

При explicit synthetic τ1.37 и заранее объявленных options один prior-mode
diagonal solve и один spectral full solve завершились для N1/N3. Итерации:
N1 diagonal10/full0; N3 diagonal25/full26. Оба сохранили DIAGONAL по меньшему
original past J. У каждого полученного diagonal/full θ independently
проверены full stacked MVN J и все complex-step gradients с прежними
atol/rtol2e−11 и2e−9. Проверено исходное constraint λ=κ_g=0 для diagonal.
Не выполнялся второй optimizer/grid и не требовалось восстановить latent
параметры, которые могут быть observationally неидентифицируемы.

Независимый `solver_reference.py` сверяет past location и spectral C0/C1,
λ/κ_g start. Полная civil ось с отсутствующим средним днём не превращается
в adjacent observations. Exact ±rho и repeated-eigenspace tie выбирают
больший rho и первую canonical projection с положительным знаком.
Нулевая M не создаёт искусственную common variation.

Literal branch tests подтверждают: full выбирается только при строго
меньшем original J; exact tie сохраняет diagonal. Failed full остаётся
непригодным даже при меньшем конечном J. N17 bounded maxiter1 честно дал
MAXITER/DIAGONAL_FAILED после одного solve; это ожидаемый resource STOP,
не успешный17-name fit. Отдельно maxiter0, injected nonfinite evaluation/
certificate, будущая дата в prefix, NaN τ и boolean iteration cap не
маскируются успехом. Future/outside-domain проверка предшествует optimizer.

Options здесь только искусственные аргументы: gtol1e−6, maxiter500,
xrtol0, c1=1e−4, c2=.9, certificate_atol2e−6, certificate_rtol1e−8;
они не выбирались по истории и не становятся scientific card/HP.
Original certificates пересчитываются frozen forward gradient; runtime
iteration gradient — эквивалентный RTS/Fisher. Малый gradient и convergence
не называются local/global minimum: embedded null может быть saddle.
Parameter recovery/global optimality и стоимость реального fit не доказаны.

Первый independent solver run PASS; скрытых повторов после numerical STOP
не было. Boolean options были отклонены primary до final run по статической
проверке. Тесты не открывали source/RV/Y/metrics и не создавали исторический
fit/card/допуск. `SOLVER_RESULT.json` связывает только новые bytes и прежний
RTS proof; новая approval/lock hierarchy не добавлена.
