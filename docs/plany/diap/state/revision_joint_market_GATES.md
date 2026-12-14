# Печать J,L,P по подтверждённым сводкам A

G1 CHECK только две прошедшие сверку роли A и разрешённые столбцы.
G2 CHECK DD, положительный/отрицательный синхронный вклад вместе,
время, общая экспозиция и пересечение открытых интервалов.
G3 CHECK фиксированная панель корреляций и NA, типы и синтетика.
G4 CHECK реальная печать и интерпретация после отдельного решения.

G1–3 PASS synthetic, G4 PENDING. Используется revision_market_verify
на уже проверенных двух публикациях с хешами manifest, journal,
сверки D,J,L,P и статуса PASS A. Результат только stdout. Срезы
по §4. Для каждой бумаги и даты сохраняется знак из D, совместные
даты потерь по парам книг проверены для net, common, overlap.
Индивидуальные суммы DD разложены на синхронные и прочие.
Матрица совпадающих отрицательных дней по 17 бумагам относится
ко всей истории R. Регистрация общего риска по L отличается
от экспозиции по D. Денежная оценка совместных убытков двух
разных книг за пределами J не добавлена.

    python3 -m pytest -q tests/diap/test_revision_joint_market.py

10 PASS за 0,59 с. Адресная kanon-check чистая.
Реальные публикации не открывались. SHA256

    969f748da2a05be87bab21428604fefc0d63f95c8ea1ff46d7eef427665f56fd  docs/plany/diap/krugi/revision_joint_market.py
    58650864334613da426e4e882250fff72114ac644a44a49507fb77444037fdb3  tests/diap/test_revision_joint_market.py

START 2026-12-14 19:55:40 UTC. Отдельный GO, A после двух
ролей, сравнение a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219.
Код 969f748da2a05be87bab21428604fefc0d63f95c8ea1ff46d7eef427665f56fd.
Команда из docs/plany/diap

    python3 krugi/revision_joint_market.py state/revision_market_author_01 state/revision_market_check_02 state/revision_market_compare_01.json

SUCCESS 2026-12-14 19:57:39 UTC. Один проход без повторного
чтения входов. SHA256 stdout до разбора и SHA256 отчёта

    2f716463c8a1f8dd3d477822cae938bc832b2ce66048f40ba42d7d711d213583  stdout
    556f605d14ced0e419d4320d21ee83da1f1454777dafefc5fafcd06f70396931  krugi/revision_joint_market_report.md

G4 PASS. Сверены все 66 коэффициентов матрицы net и выбранные
пары по компонентам, частям и пересечениям с исходным stdout.
Контрактные пределы интерпретации Sharpe учтены по поправке B2.
Опубликованные J,L,P неизменны. Новых торговых путей нет.
