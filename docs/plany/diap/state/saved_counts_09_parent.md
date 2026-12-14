# C117. Учёт всех попыток

Сверены 4 дополнительных START с 2 CSV с совпадением имени, attempt_id,
run_id, provenance_sha256 и порядкового номера. На момент проверки
4 SUCCESS, обе роли завершены. Все START
учтены независимо от исхода. Добавлено 4 попытки S5.
Проверка python3 scripts/diap/c.py --otchet прошла с прежними
предупреждениями об игнорируемом поле luchshij у C7 и C7r.
Итог разработки S5 9309 и S6 10927. С открытиями 9327 и 10948.
Нового открытия нет. Прежняя пара и округлённая поправка DSR сохранены.

Helper scripts/diap/luchshij_saved_counts.py SHA
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
Проверены plan, verify, apply с LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
check --out data/run/diap_luchshij_saved_counts_09. PASS.
Изменены только три предписанные области, 35053 байта за ними
сохранены, исторических расчётов 0.
otchet.md SHA 516b057dcc87b2ee3f3ed1d012dcb6a76944d6e361c4bc7466e14ed6e457e5e7
luchshij.md SHA 9cb8971ed85dc97f3074b385ae43c5eb568decae3047130af7a242b3ff9d705d
