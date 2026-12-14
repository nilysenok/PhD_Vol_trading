# C118. Учёт всех попыток

Сверены 16 разных START с 4 CSV с совпадением имени, attempt_id,
run_id, provenance_sha256 и порядкового номера. На момент проверки
16 SUCCESS, обе роли завершены. Все START
учтены независимо от исхода. Каждая стратегия получила 8 попыток.
Проверка python3 scripts/diap/c.py --otchet прошла с прежними
предупреждениями об игнорируемом поле luchshij у C7 и C7r.
Итог разработки S5 9317 и S6 10935. С открытиями 9335 и 10956.
Нового открытия нет. Прежняя пара и округлённая поправка DSR сохранены.

Helper scripts/diap/luchshij_saved_counts.py SHA
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
Проверены plan, verify, apply с LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
check --out data/run/diap_luchshij_saved_counts_10. PASS.
Изменены только три предписанные области, 35053 байта за ними
сохранены, исторических расчётов 0.
otchet.md SHA e28b461bc448621d029a574b8213216d8d204b5697b7da471b2dae3786ccac8e
luchshij.md SHA 25189282fdeb1260cea62708b7a86966fffb2bdae551dc32457e7bf9c2eb5c4c
