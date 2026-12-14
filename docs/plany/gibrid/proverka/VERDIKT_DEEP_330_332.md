# Независимая сверка DEEP 330–332

PASS после независимой проверки прогнозов каждого круга.
Deep checker читает frozen ряды,авторский модуль
не импортируется. На круг18 SUMMARY и1722 GROUPS;
у332 ещё18 JOINT. Всего42426 скалярных сверок.
Максимумы330/331/332:4.44e-16/4.44e-16/4.00e-15.
REGISTER каждого круга совпал:openings0.

Проверены full/T2019,точные общие ключи с H152,
M17 веса QLIKE и1/N для MSE/MAE,все шесть разрезов,
суммы gain/harm,порог4,RMSE/MAE. Годы/месяцы по date,
шоки базы по tp. Full mean/lrv/dm пересчитаны
и совпали с прежними ZNACH,у T2019 эти поля пусты.
JOINT проверяет any/all,дневные корреляции,
ceiling и oracle с известным исходом. Это не прогноз.

Сохраняется закреплённый численный порядок
loss=w*(r−log(r)−1),dq=loss(new)−loss(base).
Контроль устойчивой разностью дал максимум2.09e-18
на взвешенную строку,ложных нулей и смен знака нет.
DEEP_NUMERICAL_330/331/332.csv сохраняют контроль.
Отдельно проверены54 дисперсии членов JOINT:
каждая неопределённая корреляция требовала бы
точно постоянного ряда. В этой тройке их нет,
все корреляции определены. Малые дисперсии не занулялись.
См.JOINT_VARIANCE_332.csv,CHECK_JOINT_VARIANCE_332.txt.

Пять смысловых тестов базового DEEP checker PASS.
Результаты описательные,новые параметры не выбирались.
Новых прогнозов,источников,отложенной выборки,
сети и коммитов нет.

CHECK:
```
python3 docs/plany/gibrid/proverka/deep_round_audit.py 330 331 332
python3 docs/plany/gibrid/proverka/deep_joint_variance.py 332
python3 -m pytest -q tests/gl3v_gibrid/test_deep_round_audit.py
```

Протоколы:CHECK_DEEP_330_332.txt,
CHECK_JOINT_VARIANCE_332.txt,CHECK_TEST_DEEP_ROUND.txt.
