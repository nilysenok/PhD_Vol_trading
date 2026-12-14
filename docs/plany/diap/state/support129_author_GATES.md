# Необходимый охват до C129

G1 CHECK только две книги по 72de28aee, SHA до чтения.
G2 CHECK generated 2/3 участника, сумма и большинство, память
о времени 18:00, запрет подмены источника.
G3 CHECK один logged saved-only проход C128, никакого расчёта
стратегий, цен или будущих данных.
G4 CHECK независимое совпадение всех перечислений и решение.

G1 PASS 72de28aee, lifecycle и манифесты с binding к C128,
пять таблиц с SHA. Пограничное NaT как E в C129_CLOCK.
B_EDGE внутри неположительных B_YES/B_NO и только для аудита.
G2 PASS python3 -m pytest -q tests/diap/test_support129.py
5 проверок, включая время выхода 18:00 и отсутствие продажи.
G3 PASS python3 docs/plany/diap/krugi/support129_author.py.
Один START, SUCCESS 4ddfc32e333c132834ba8b03b32fd263e536c4a4805cc9170cb0eec4e58e85cd.

G4 PASS python3 docs/plany/diap/krugi/support129_verify.py.
Обе публикации совпали, семь групп. См. c129_direction_review.md.
