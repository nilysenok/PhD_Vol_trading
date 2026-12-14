# R39 и C118. Учёт всех попыток

Сверены 82 разных START с 6 CSV с совпадением имени, attempt_id,
run_id, provenance_sha256 и порядкового номера. На момент проверки
82 SUCCESS, обе роли завершены. Все START
учтены независимо от исхода. S5 +40, S6 +42.
Проверка python3 scripts/diap/c.py --otchet прошла с прежними
предупреждениями об игнорируемом поле luchshij у C7 и C7r.
Итог разработки S5 9357 и S6 10977. С открытиями 9375 и 10998.
Нового открытия нет. Прежняя пара и правила DSR сохранены, DSR V всех для 1734 теперь 0,33.

Helper scripts/diap/luchshij_saved_counts.py SHA
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
Проверены plan, verify, apply с LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
check --out data/run/diap_luchshij_saved_counts_11. PASS.
Изменены только три предписанные области, 35053 байта за ними
сохранены, исторических расчётов 0.
otchet.md SHA cfe910bf42eb55bdc23950b1e5aff5184eafcb0e27c968b9f1ac178abb1b7700
luchshij.md SHA f22986fd760e78e28fdb9ca6632bee94ccac8a6c7eada1c268d48fb03ec16a28
