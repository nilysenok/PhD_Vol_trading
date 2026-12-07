# GATES Ц19п — пакет лучшего варианта для портфеля правил (07.12.2026)

Причина: `luchshij_c_portfel._chasti` разбирал словарное поле участника по ключам; при выключенном у базы `otbor_bumag` ключ `min_mes` (6) и `porog` (0.0) отличались от «нет» и не имели названия — отказ сборки. Плюс у участников второго правила (`vtoroe`, `tf_sobytij`) не было названий; подписи соседей портфеля со вторым правилом — 62–66 знаков.

G1. CHECK: `python3 -m pytest tests/diap/test_c_c14_paket.py -q` · EXPECT: 34 passed (до правки — 16 failed) · EVIDENCE: 34 passed
G2. CHECK: `python3 -m pytest tests/diap -q -k test_c_` · EXPECT: 0 failed · EVIDENCE: 1530 passed, 0 failed
G3. CHECK: `python3 scripts/diap/luchshij_c.py --luchshij` · EXPECT: код 0 · EVIDENCE: 0
G4. CHECK: `python3 scripts/diap/luchshij_c.py --luchshij --check` · EXPECT: код 0 · EVIDENCE: 0
G5. CHECK: длина строк в блоках ``` файла `cel/luchshij.md` (знаки) · EXPECT: ≤ 60 · EVIDENCE: максимум 57 (проза вне блоков переносится по 100 знаков, как прежде)
G6. CHECK: `git diff --stat -- 'scripts/diap/c_*.py'` · EXPECT: пусто · EVIDENCE: пусто
G7. Мутации (копия каталога кода, `C_DIAP_SKRIPTY`): отличие вложенного поля пропущено молча — 3 failed; сокращения подписей убраны (подпись 61–66) — 9 failed. EVIDENCE: пойманы обе.
