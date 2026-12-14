# Независимая сверка DEEP 339–341

PASS после независимой проверки прогнозов каждого круга.
По18 SUMMARY,1722 GROUPS;у341 ещё18 JOINT.
Всего42426 скалярных сверок. Максимумы339/340/341:
4.44e-16/6.66e-16/2.89e-15. REGISTER openings0.
Свой deep_round_audit.py не импортирует автора.

Проверены full/T2019,точные общие ключи с H152,
M17 веса QLIKE и1/N для MSE/MAE,все шесть разрезов,
gain/harm,порог4,RMSE/MAE. Годы/месяцы по date,
классы крупных недооценок БАЗЫ по tp. Full mean/lrv/dm
пересчитаны и совпали с прежними ZNACH. У T2019
эти поля пусты. JOINT any/all,дневные корреляции,
ceiling/oracle подтверждены. Это границы с исходом,
не прогноз и не правило выбора.

Сохранён численный порядок loss=w*(r−log(r)−1),
dq=loss(new)−loss(base),использованы frozen ряды
после проверки прежним допуском. Контроль устойчивой
разностью:погрешность<=3.45e-18 на взвешенную строку,
ложных нулей и смен знака нет.
DEEP_NUMERICAL_339/340/341.csv сохраняют контроль.
У всех54 членов JOINT дисперсия ненулевая,
корреляции определены. Малые дисперсии не занулялись.
См.JOINT_VARIANCE_341.csv,CHECK_JOINT_VARIANCE_341.txt.

Пять смысловых тестов базового DEEP checker PASS.
Новых прогнозов,коэффициентов,источников,сети,
отложенной выборки и коммитов нет.

CHECK:
```
python3 docs/plany/gibrid/proverka/deep_round_audit.py 339 340 341
python3 docs/plany/gibrid/proverka/deep_joint_variance.py 341
python3 -m pytest -q tests/gl3v_gibrid/test_deep_round_audit.py
```

Протоколы:CHECK_DEEP_339_341.txt,
CHECK_JOINT_VARIANCE_341.txt,CHECK_TEST_DEEP_ROUND.txt.
