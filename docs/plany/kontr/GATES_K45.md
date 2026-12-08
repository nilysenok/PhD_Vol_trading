# GATES_K45 — лучшая пара из одного варианта (AG11 / AG11), тест файла лучшей пары, пробел теста «сделок ≥ 50»

Причина красного теста (установлена до правок): `test_nastoyashchaya_luchshaya_pomecheny_pary_i_podpis` зашивал пару AD06 + AF05, список «рядом» из восьми пар и Шарп S2 «AC01 (0.12), AD06 (0.13)»; после открытий № 54–55 лучшая пара — AG11 / AG11 (смена лучшей пары, не дефект выпуска). Отдельно: `para_smesh.korr_otkrytogo` искал `PARA_<s1>_<s2>_korr_2226.csv`, для пары из одного варианта его нет, хотя столбец `korrelyaciya` есть в `VOROTA_AG11.csv`.

G1 CHECK: python3 -m pytest tests/test_kontr_pr_k43_para.py -q -p no:cacheprovider — EXPECT: зелёные. EVIDENCE: 5 passed (вместе с k45: 18 passed)
G2 CHECK: python3 -m pytest tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k4*.py -q -p no:cacheprovider — EXPECT: зелёный. EVIDENCE: 1090 passed (до добавления k45; после — k43 + k45: 18 passed)
G3 CHECK: tests/test_kontr_pr_k45_para_ustoj.py: мутанты корреляции (исполнение зашито, срез потерян) и условия «сделок ≥ 50» (обе функции свода) падают. EVIDENCE: 13 passed — каждый мутант ловится через pytest.raises
G4 CHECK: para_smesh --s1 AG11 --s2 AG11 и --luchshaya; EVIDENCE: заголовок AG11 + AG11; корреляция 0.721 / 0.901 / 0.900; ширина ≤ 60 (assert в тесте); повтор побайтно (cmp трёх файлов)
G5 CHECK: paket --variant AF05, AC01, I06 дважды; EVIDENCE: побайтно как до правки и между запусками; N 944/53, 872/50, 728/44 не изменились
G6 CHECK: git status — EVIDENCE: мои файлы: para_smesh.py, test_kontr_pr_k43_para.py, test_kontr_pr_k45_para_ustoj.py, PARA_AG11_AG11.*, PARA_LUCHSHAYA.md, DVIZHOK.md, GATES_K45.md; остальные изменения — прежние (дирижёр)
G7 CHECK: wc -l — EVIDENCE: para_smesh.py 285, тесты 91 и 124 — ≤ 500
