# 423 · Остановка при расчёте проекции

По [допуску](ACCESS423.md) выполнена первая роль s423a. [Журнал](journal.jsonl) содержит START и ERROR с 13:12:50,031912 до 13:13:23,501783 UTC 20.12.2026, около 33,47 с. В попытке 147 подписей. В каталоге s423a остался только opportunities.npz размером 848215 байт. SHA-256 по файлу после прерывания `c1d45e4a3cd7de518418bcbcbe5242f0fcfb609f9c2e7c0255bf8e87606b85c3`. Это отдельная проверка подписи, исходный журнал ошибки не содержит подписей результатов. Содержимое после остановки не открывалось. Чтение партией входных значений и построение предварительной книги уже были. Файлов t.json, late.json, folds.json и screen.json нет. Сколько отдельных дней прогноза пройдено до сбоя, исходная попытка не записывает.

На NumPy 2.0.2 получена последовательность вызовов ниже, пути библиотек сокращены.

```text
runpy.py:197 _run_module_as_main
runpy.py:87 _run_code
series10/commodity.py:119 main
series10/commodity.py:110 stable.run(p,output,n)
series10/stable.py:94 report,forecasts,folds,ok=estimate(panels)
series10/stable.py:68 result,count=predict([rows[i] for i in train],current,masks[train],masks[query],penalty=.1)
science/sources/stable_observed.py:98 add(c.QUAD, c.QDELTA, *standard(c._quadratic(x), c._quadratic(xt), polynomial=True))
science/sources/stable_observed.py:82 v, w = innovation(a[old], b[new], z[old], zt[new])
science/sources/stable_observed.py:43 coef = np.linalg.lstsq(d,z,rcond=TOL)[0]
numpy/linalg/_linalg.py:2508 x, resids, rank, s = gufunc(a, b, rcond, signature=signature)
numpy/linalg/_linalg.py:116 raise LinAlgError("SVD did not converge in Linear Least Squares")
numpy.linalg.LinAlgError: SVD did not converge in Linear Least Squares
```

Ошибка в разложении матрицы при оценке проекции по тренировочным строкам с наблюдаемым новым фактом. Пропускать проблемный день нельзя. О причинах самой несходимости и о значимости дополнительной информации вывода нет. Прежние 803 места сохранены. Частичная попытка не засчитывается кругом. Торговый расчёт и проверка не начаты. Допуск к возможному техническому повтору отдельный, с сохранением вопроса и подписей и сверкой уже сформированных возможностей.
