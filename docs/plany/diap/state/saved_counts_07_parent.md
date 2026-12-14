# C116. Учёт всех попыток

Сверены 16 разных START с 4 CSV с совпадением имени, attempt_id,
run_id, provenance_sha256 и порядкового номера. На момент проверки
16 SUCCESS, обе роли завершены. Все START
учтены независимо от исхода. Каждая стратегия получила 8 попыток.
Проверка python3 scripts/diap/c.py --otchet прошла с прежними
предупреждениями об игнорируемом поле luchshij у C7 и C7r.
Итог разработки S5 9297 и S6 10919. С открытиями 9315 и 10940.
Нового открытия нет. Прежняя пара и округлённая поправка DSR сохранены.

Helper scripts/diap/luchshij_saved_counts.py SHA
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
Проверены plan, verify, apply с LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
check --out data/run/diap_luchshij_saved_counts_07. PASS.
Изменены только три предписанные области, 35053 байта за ними
сохранены, исторических расчётов 0.
otchet.md SHA 806f1828d5fcef2cdaa1e812d9a6be1a5262bf9e601088dd64b04542a7945ba8
luchshij.md SHA 189e66232bf3e987d772f8c24393d6f4e4498d8ef0fdf7c8b56f4f84820096a8
