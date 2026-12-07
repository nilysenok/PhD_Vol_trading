# Гейты блока К-032 — круг 20, пакет I06, свод семейств (план до первой правки, 07.12.2026 12:26)

Слова владельца — `bloki/K-032_blok.md`. Листы: K30 (движок: полоса по ряду разрывов; таблица «без лучших дней»), K31 (пакет I06 — таблицы; свод семейств), P1 (правила I06 словами), K15-20a (JSON круга 20), V26 (проверка круга 20), V27 (проверка пакета и свода).

G1. Блок принят: дословная запись, квитанция, толкование.
CHECK: `ls docs/plany/kontr/bloki/K-032_blok.md && grep -c "К-032" docs/plany/kontr/ZHURNAL.md`
EXPECT: файл есть; ≥ 1.
EVIDENCE: pending

G2. Круг 20: карточка до счёта, с условием «без трёх лучших дней» и оценкой на следующем баре.
CHECK: `git log --format=%h --diff-filter=A -- docs/plany/kontr/pravila/KARTOCHKA_20.md docs/plany/kontr/pravila/KRUG_20.csv; grep -c "трёх" docs/plany/kontr/pravila/KARTOCHKA_20.md`
EXPECT: коммит карточки раньше коммита счёта; ≥ 1.
EVIDENCE: pending

G3. Круг 20 посчитан на разработке, повтор побайтно, независимая проверка, отчёт; открытие — каждого кандидата (а)+(б)+(е) после проверки.
CHECK: `ls docs/plany/kontr/pravila/OTCHET_20.md docs/plany/kontr/pravila/VERIFY_KRUG_20.md`
EXPECT: файлы есть; вердикт «подтверждено».
EVIDENCE: pending

G4. Пакет I06: правила словами; 17 бумаг; Шарп по годам и январь–февраль 2026 отдельно; устойчивость; с дивидендами и без; закрытие и следующий бар; таблицы ≤ 60 знаков; числа сверены проверяющим с исходными файлами.
CHECK: `ls docs/plany/kontr/pravila/PAKET_I06.md docs/plany/kontr/pravila/PAKET_I06_pravila.md docs/plany/kontr/pravila/VERIFY_PAKET_I06.md; awk 'length($0)>60 && /^[ |]/' docs/plany/kontr/pravila/PAKET_I06.md | wc -l`
EXPECT: файлы есть; вердикт «подтверждено»; 0 широких строк таблиц.
EVIDENCE: pending

G5. Свод по семействам за 19 кругов одной таблицей (семейство, попыток, открыто, знак совпал, лучший Шарп на разработке и на 2022–03.02.2026); суммы сходятся с 728 попытками и 44 открытиями.
CHECK: `ls docs/plany/kontr/pravila/SVOD_SEMEJSTV.md docs/plany/kontr/pravila/SVOD_SEMEJSTV.csv`
EXPECT: файлы есть; сумма попыток 728, открытий 44, совпало 9.
EVIDENCE: pending

G6. Запреты: отложенная выборка не читалась; тесты не ослаблены; `gl3-v` и основная копия не тронуты; B, C, D и прогнозы волатильности не использовались; в текст диссертации ничего не вносилось.
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`; `git diff 9f912266e HEAD -- tests | grep "^-" | grep -v "^---" | grep -c assert`; `git branch --show-current`; `git rev-parse --short gl3-v`
EXPECT: зелёные; 0; `gl3-v-kontr`; `40b89c3c8`.
EVIDENCE: pending

G7. Цель К-017 (планка 6 на 2022–03.02.2026) — гейт `GATES_PR.md` G10.
EVIDENCE: pending
