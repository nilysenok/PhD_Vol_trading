# GATES_LIT — гейты раздела И1 (литература: прямое прогнозирование и окно)

Записано: 06.12.2026 (по `date`). Выход: `docs/plany/harj/OKNO/LITERATURA.md`.
Команды запускаются из корня рабочей копии
`/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`.
Переменная в командах: F=docs/plany/harj/OKNO/LITERATURA.md

## Гейты

G1. У каждого утверждения (источника S1-S7) есть ссылка, место
в источнике, строка «что помогает ответу» и дата обращения.
- CHECK: `F=docs/plany/harj/OKNO/LITERATURA.md; for p in '^### S' '^- Ссылка:' '^- Место:' '^- Утверждение' '^- Помогает ответу:'; do grep -c "$p" $F; done; grep -c 'Дата обращения' $F`
- EXPECT: шесть строк подряд: 7, 7, 7, 7, 7, затем 1 (или больше).
- EVIDENCE: 7, 7, 7, 7, 7, 1 (06.12.2026; код возврата 0). ЗАКРЫТ

G2. Непроверенное перечислено отдельным разделом, включая оба
закрытых источника (Corsi 2009 и Pesaran, Timmermann 2007).
- CHECK: `F=docs/plany/harj/OKNO/LITERATURA.md; grep -c '^## 4. Что не проверено' $F; grep -c 'Corsi (2009), J. Financial Econometrics' $F; grep -c 'Pesaran, Timmermann (2007): прочитана только аннотация' $F`
- EXPECT: три строки: 1, 1, 1.
- EVIDENCE: 1, 1, 1 (06.12.2026; код возврата 0). ЗАКРЫТ

G3. Таблицы в `LITERATURA.md` не шире 60 знаков.
- CHECK: `LC_ALL=ru_RU.UTF-8 grep -cE '^\|.{59,}$' docs/plany/harj/OKNO/LITERATURA.md`
- EXPECT: 0 (ни одной строки таблицы длиной от 60 знаков).
- EVIDENCE: 0 (06.12.2026; grep вернул код 1 — совпадений нет, как
  и ожидалось). ЗАКРЫТ

G4. Цитаты не длиннее 25 слов: ручной гейт (команда не выразима —
число слов в цитате считается по тексту). Проверено чтением: самая
длинная цитата — «the requirement of finite estimation window rules
out the use of a recursive forecasting scheme, which utilizes an
expanding estimation window» — 21 слово.
- CHECK: ручной (чтение раздела 1 и 2 `LITERATURA.md`).
- EXPECT: ни одной цитаты длиннее 25 слов.
- EVIDENCE: самая длинная — 21 слово (06.12.2026). ЗАКРЫТ (ручной)

G5. Отличие нашей цели (RV одного дня t+h) от целей в литературе
записано явно, с источником отличия в журнале проекта.
- CHECK: `grep -c 'RV одного дня t+h' docs/plany/harj/OKNO/LITERATURA.md; grep -c 'ZHURNAL.md' docs/plany/harj/OKNO/LITERATURA.md`
- EXPECT: обе строки не меньше 1.
- EVIDENCE: 2 и 2 (06.12.2026; код возврата 0). ЗАКРЫТ

## Итог

Закрыто 5 из 5 (G4 — ручной, по причине выше). Все команды G1, G2, G3,
G5 выполнены 06.12.2026 после последней правки `LITERATURA.md`;
выводы записаны в EVIDENCE по фактическому запуску.
Непроверенное — раздел 4 `LITERATURA.md` (10 пунктов), это не
незакрытый гейт, а содержание гейта G2.
