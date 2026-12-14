# Проверка сводок B и C, версия 02

G1 CHECK нумерация по исходной формуле до любых чтений.
G2 CHECK привязка обеих версий карточки, строгий список,
предыдущий ошибочный список отвергается.
G3 CHECK полный повтор синтетики и фиксация проверок.
G4 CHECK история только после нового GO.

G1 PASS. Отдельный python3 -I без импорта проекта до правки.
[(f'R5-{9+i}',s) for i,s in enumerate(('S5','S6'))]
дал [('R5-9','S5'),('R5-10','S6')]. Уточнение 6042acd83.
G2 PASS. Сохраняются card и card02. Старый список, заполнение
нулями и перестановки стратегий запрещены.
G3 PASS. python3 -m pytest -q tests/diap/test_revision_early_check02.py
36 PASS за 0,18 с. Адресная kanon-check чистая.
Код и тесты 01 совпали с прежними SHA. ERROR 01 сохранены.

    916946cc375563d9325b618a4f8fd6c48e5ab6810aff601ff90d2ac39ac27ea8  docs/plany/diap/krugi/revision_early_check02.py
    68fe407a4abdcf70bd07a44e78c7f50a4373b8ccef8fe65ebdbb7912c249150a  tests/diap/test_revision_early_check02.py

G4 PENDING. Новых проходов по реальным сводкам нет.

G4 PASS root. Оба журнала 02 START SUCCESS, cmp и json.load совпали, SHA 265f0143fc6e. Границы и разбор в krugi/revision_early_report.md.
