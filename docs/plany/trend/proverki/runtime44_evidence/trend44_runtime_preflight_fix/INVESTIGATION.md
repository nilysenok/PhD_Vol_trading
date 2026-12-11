# Runtime44 — отказ preflight, actual models0

Parent сообщил exit1 до input_stats/data/model imports:
Frozen bytes changed: docs/plany/trend/PEREDACHA.md.
Output stage dir ещё не создан. Отдельного stderr log не существовало;
PARENT_FAILURE_TRANSCRIPTION.txt — явно marked transcription из parent
tool result, не actual captured log. Это parent-reported engineering
attempt, не выполненный автором runtime.

Из415 frozen pins414 byte-exact. Только lifecycle PEREDACHA отличается:
old7e52626a101d6fb319cfaade9f3a60c45d29454416e3676a2906f85205d73a05
new77cd4539e4b5b9f570ee59a3a3e37882c04fcae7b24825e5b2b602880daf289e.
Исторический blob3ac892090 совпадает с original frozen pin; новый файл
точно blob3eefa4637. Git commit изменил только PEREDACHA, вставив31строку
после заголовка; прежние строки не удалены/изменены. Полный diff сохранён.

Первый локальный source-only proof ошибочно предположил byte-prefix append
для вставки lifecycle текста и остановился на assert. Это не runtime retry,
не dataread и не модель. Причина проверена gitdiff: вставка внутри документа;
повторный proof использует строгую проверку31insert/no-delete/no-replace.

MANIFEST.original.json и оба исторических doc blobs сохранены. Новый
runtime/MANIFEST.json меняет ровно один OLD pin по этому доказательству,
добавляет explicit amendment и два relocated runner/body pins. Runner/body
копии побайтно исходные. Source12, registry2553, gate122, layout, control
series и все прочие original pins неизменны. Исторический CAP44=122.

Original /tmp/trend44_runtime не править. Новый acceptance лишь после
independent static proof и parent repeat/GO; старый acceptance не переносить.
Controls/full24 NOTGO. Scientific44 pointstarts остаются0.
