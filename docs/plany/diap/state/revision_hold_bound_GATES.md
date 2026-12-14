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

G3 выполнен по 20fb033a8. G4 PASS. Сверка публикаций через
revision_hold_bound_compare.py. 4 START, 4 SUCCESS, Δ0 по всем
группам, счётчикам и значениям, исходные значения в допуске.
SHA256 result.json author/check
```
102e1ba5e03d3500c006d5b6baeb14e8a0b076c9801279d43ce3167ce730fcff
977c93a724f2c72b7538b1651edb7d53f3f9af0300c1c52305b8f9debdc3e32e
```
G5 закрыт по krugi/revision_hold_bound_report.md. Пределы дней
56.596872965361115 и 55.99961238601002 даже с запасом.
Предел DD S5 −2.934848492696167. На этих покупках прекращаем
HOLD до fit и торгового кода. Это структурное ограничение на R.
