# GATES T3 — фикстура SEMEJSTVA_OTCHETA.csv (06.12.2026)

G1 CHECK: python3 -m pytest tests/test_kontr_pr_k19_otchet.py tests/test_kontr_pr_k20_otchet.py tests/test_kontr_pr_k21_otchet.py tests/test_kontr_pr_k26_otchet.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 27 passed in 1.77s

G2 CHECK: git diff -- tests/test_kontr_pr_k19_otchet.py tests/test_kontr_pr_k20_otchet.py tests/test_kontr_pr_k21_otchet.py
EXPECT: только добавленные строки записи файла
EVIDENCE: по одной добавленной строке pisat(k, "SEMEJSTVA_OTCHETA", ...) в k19 и k20; удалений и assert нет; k21 использует фикстуру k19

G3 CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider
EXPECT: зелёный целиком
EVIDENCE: 1298 passed in 97.58s
