# C114. Учёт всех попыток

Сверены 16 разных START с 4 CSV с совпадением имени, attempt_id,
run_id, provenance_sha256 и порядкового номера. На момент проверки
16 SUCCESS, обе роли завершены. Все START
учтены независимо от исхода. Каждая стратегия получила 8 попыток.
Проверка python3 scripts/diap/c.py --otchet прошла с прежними
предупреждениями об игнорируемом поле luchshij у C7 и C7r.
Итог разработки S5 9281 и S6 10903. С открытиями 9299 и 10924.
Нового открытия нет. Прежняя пара и округлённая поправка DSR сохранены.

Helper scripts/diap/luchshij_saved_counts.py SHA
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
Проверены plan, verify, apply с LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
check --out data/run/diap_luchshij_saved_counts_05. PASS.
Изменены только три предписанные области, 35053 байта за ними
сохранены, исторических расчётов 0.
otchet.md SHA ab52bdeb0b2973553c4bff817b3cd9b1638e3305939726a13d9c653841aa32f2
luchshij.md SHA 9857c711034c579abb6996f340eb26bca443e00b91b067403527fb08b1d38795
