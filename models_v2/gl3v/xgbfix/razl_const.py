"""Лист Р, дополнение 04.12 (круг 2): реестр чисел, которым разрешено стоять в тексте генераторов `razl_*.py`, `tabl28_*.py`.

Числа, измеренные или записанные в данных, в текст генератора не вписываются — их читают из csv, json или документов (`razl_src`, `razl_facts`, `tabl28_how`).
Сюда попадают только числа протокола или описания входов, у которых нет столбца данных: токен → путь файла, в тексте которого он есть (тест сверяет: токена в файле нет — красный).
Тест-сканер `tests/test_gl3v_xgbfix_razl_literals.py` ищет в строках текста генераторов числа ≥ 10 вне дат, лет, номеров разделов и таблиц, а также десятичные числа с двумя и более знаками;
такое число допустимо только если оно есть в этом реестре.
"""
from __future__ import annotations

C1 = "docs/otchety/gl3v/T2/C1_CARD.md"
MUT = ".claude/rules/mutations.md"
PREP = "moex_volatility/results/final/code/00_prepare_data.py"
WALK = "moex_volatility/results/final/code/walk_forward_full.py"
TOKENS = {
    "234": C1, "23": C1, "99": C1, "80": C1, "32": C1,  # состав исходной матрицы: 23 собственных + 99 индексов + 80 мировых + 32 макро = 234 (C1_CARD §1.1)
    "221": MUT, "17": MUT,  # номер класса № 221 (потери зёрен усредняются, а не прогнозы); 17 бумаг
    "50": C1, "60": "models_v2/gl3v/kal/pit.py", "1.0": "models_v2/gl3v/kal/pit.py", "2.0": "models_v2/gl3v/kal/pit.py",  # patience ES; MIN_PAIRS КЛ1; фрагменты кода kal/pit.py для проверки ссылок на строки
    "120": "docs/otchety/gl3v/FIX/FIX_h1.json", "200": "docs/otchety/gl3v/T2/S5/S5_CARD.md",  # сноски путей карточек ступеней (числа в названии решения)
    "42": "models_v2/gl3v/xgbfix/razl_data.py", "43": "models_v2/gl3v/xgbfix/razl_data.py", "44": "models_v2/gl3v/xgbfix/razl_data.py",  # зёрна протокола (SEEDS)
    "22": "docs/otchety/gl3v/FIX/FIX_h22.json",  # горизонт h = 22 в тексте о цикле по h = 1, 5, 22
    "85": "docs/plany/xgb/PRAVILA.md",  # 85 пар full с датой цели в январе 2026 (PRAVILA §0 п. 5); равно разности общих строк full и full строгого — проверяет тест
}
# ссылки на номера строк файла в тексте (`C1_CARD.md:93`, `…:51–52`): токен допустим, если в файле не меньше столько строк; сами строки сверяют тесты листа
LINES = {"69": PREP, "78": PREP, "51": WALK, "52": WALK, "110": WALK, "93": C1}
ALLOWED = {**TOKENS, **LINES}
