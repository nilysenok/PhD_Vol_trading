# C112. Учёт всех попыток

Сверены 16 разных START с 4 CSV с совпадением имени, attempt_id,
run_id, provenance_sha256 и порядкового номера. На момент проверки
15 SUCCESS, последний авторский вызов ещё выполнялся. Все START
учтены независимо от исхода. Каждая стратегия получила 8 попыток.
Проверка python3 scripts/diap/c.py --otchet прошла с прежними
предупреждениями об игнорируемом поле luchshij у C7 и C7r.
Итог разработки S5 9265 и S6 10887. С открытиями 9283 и 10908.
Нового открытия нет. Прежняя пара и округлённая поправка DSR сохранены.

Helper scripts/diap/luchshij_saved_counts.py SHA
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
Проверены plan, verify, apply с LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
check --out data/run/diap_luchshij_saved_counts_03. PASS.
Изменены только три предписанные области, 35053 байта за ними
сохранены, исторических расчётов 0.
otchet.md SHA 1f258afa44ad85211e4cf41aca587c8c2e8222e8c76adce0d42da4468ba99b5d
luchshij.md SHA 0ebe075b22df842daa8a0c806ec37caf44b4532aba6f1a6c60ba1543b64b3ced
