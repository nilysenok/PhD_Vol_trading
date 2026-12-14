# C119. Учёт всех попыток

Сверены 16 разных START с 4 CSV с совпадением имени, attempt_id,
run_id, provenance_sha256 и порядкового номера. На момент проверки
16 SUCCESS, обе роли завершены. Все START
учтены независимо от исхода. Каждая стратегия получила 8 попыток.
Проверка python3 scripts/diap/c.py --otchet прошла с прежними
предупреждениями об игнорируемом поле luchshij у C7 и C7r.
Итог разработки S5 9365 и S6 10985. С открытиями 9383 и 11006.
Нового открытия нет. Прежняя пара и округлённая поправка DSR сохранены.

Helper scripts/diap/luchshij_saved_counts.py SHA
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
Проверены plan, verify, apply с LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
check --out data/run/diap_luchshij_saved_counts_12. PASS.
Изменены только три предписанные области, 35053 байта за ними
сохранены, исторических расчётов 0.
otchet.md SHA 24911c20aadc6af3782969e41b0c670b0b0187f2e92ddf5b64c3d6e64c0f99ff
luchshij.md SHA dd8f640f89f99ffb20a035c54fab308623bd50aafb2902c53311f68f7bc54339
