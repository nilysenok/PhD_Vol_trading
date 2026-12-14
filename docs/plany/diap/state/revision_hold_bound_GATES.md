# Д-216. Неосуществимые ориентиры

G1 Предрегистрация, независимая критика, закрытие замечаний.
G2 CHECK root обе роли, независимая синтетика, исчерпание
действий на малой модели и проверка посуточного доминирования.
G3 Freeze и отдельное решение до входов C124 и A.
G4 Четыре START и terminal, SHA, равенство и сверка исходных величин.
G5 Строгий предел на фиксированных покупках либо неопределённость.
Не допускать будущей информации в правило. Не трактовать верхнюю
границу как результат, сигнал, предложение настройки или гейт.
G1 PASS c3e3f547b. Критик потребовал посуточную сверку и строгую
арифметику. Оба уточнения внесены до кода. Исходные четыре
константы выписаны из revision_joint_verify.check() C118:S5-1
и C118:S6-1 перед фиксацией договора.

G2 PASS root прочитаны обе реализации. Одна использует пики
префиксов, вторая рекурсию от предыдущей глубины. Личный CHECK
python3 -B -m pytest -p no:cacheprovider -q tests/diap/test_revision_hold_bound*.py --tb=short
84 passed 2.95s. Дополнительно прямые минимумы всех интервалов
на 32 малых книгах с перебором 8 решений на каждой и отказы
сравнения при нечислах, сдвиге денег и смене типа счётчика.
```
c111871bb965f0da8a98b7fdbf9d12544049cefb81de092528c20c420bab4fef  docs/plany/diap/krugi/revision_hold_bound_author.py
4b34ab74e54c2ddb0a522ae21b3c8fc092d559e68763e6d13403d08607023db5  docs/plany/diap/krugi/revision_hold_bound_check.py
46653a9d965c56dc2e64b9f3122b260ab3753f5b61ddedbacbaedfef9158fc1f  docs/plany/diap/krugi/revision_hold_bound_compare.py
e26e5b08c38bf195e1001c2263a505a73c8c7c2801c2a146e7f2330eb507a3c2  tests/diap/test_revision_hold_bound_author.py
7d354c82864c3d0819c26e70cc2ad8baaab99db28af9afd10f97f20bd88f9f5d  tests/diap/test_revision_hold_bound_check.py
5fbedcf0cd3d7c1b9a130ea78a978a3910b6a6f06e598bf8bcd261d2eac277cb  tests/diap/test_revision_hold_bound_root.py
```
G3 GO после commit этих файлов и решения. По одному запуску
python3 -B docs/plany/diap/krugi/revision_hold_bound_{author,check}.py
последовательно, только c3e3f547b. При двух завершённых публикациях
сверка python3 -B docs/plany/diap/krugi/revision_hold_bound_compare.py.
Не открывать других книг или областей.
