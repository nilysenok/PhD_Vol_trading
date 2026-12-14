# Д-214. Граница числа дат выбора

G1 PASS независимая критика, до данных 8e4d9fa79.
G2 PASS root прочитал обе реализации, разные агрегации, сверил границы
и привязку A. CHECK python3 -m pytest -q tests/diap/test_revision_support*.py
55 passed 0.64s. SHA256 author/check и тестов соответственно
```
dbba5ebe49b9f82590bb092ab88f50ddaf2485498967d9cb3ca49b885fca8512
1470047231aee2e0291b6aeba6193c74672a7a0de60b51d8da6b9a42c55f09b2
f85438df62e07f73a9d1d4c5c6878bd1e493c49ac0649aceb050e34252247a4d
e92f97225dc7b99b6f552aabc61512ee02fe208cd2442924b952a07cea22f461
```
G3 root GO вступает в силу после commit этих четырёх файлов и решения.
По одному python3 -B docs/plany/diap/krugi/revision_support_{author,check}.py
последовательно. Только сохранённая проекция A, без финансового прогона.
G4 ожидает двух журналов, SHA и точной сверки.
