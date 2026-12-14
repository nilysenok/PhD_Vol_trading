# C129 necessary support: independent CHECK

GATES записаны до кода и до сохранённого чтения; карточка72de28aee.
Разрешён и выполнен один saved-only проход только independent C128 R.
Авторские архивы/источники, иные архивы, mixed docs, рынки,
новые позиции/торговые вызовы, V/OOS и коммиты не использовались.

1. G1 exact card/archive binding, lifecycle/manifests/SHA allowlist — PASS.
2. G2 synthetic A/B/C signs, dates, source links, open/late exits, corruptions — PASS20.
3. G3 durable START до чтения, единственный проход, no overwrite — PASS.
4. G4 exact sorted groups/coverage halves, SUCCESS+SHA — PASS своей роли.

Код SHA256:46ab1ec7f203de9ef43773ec9a4021d96279de6f97b32d4575172ac7db542ece.
Synthetic SHA256:11086e0f364220550b9712c6b2f8799b2122421314e45e669f2c70029159dde0.
Card SHA256:d63dc2ca0cc14681d4e7febbaaaef2094e3072a93374a2bfbb2d14ea0214e29b.
Result SHA256:2c6eda845f3fd69467d055c7e1ba46501e9c49ac3eedfcb19fe86f38c428618b.
Journal SHA256:2e5f8a66f6ad3b9683994d3692f92239d2f6d0a7bacfc886d216cce8a69a6d92.

8 input SHA: lifecycle, только два нужных manifest, только пять primary таблиц.
Архив не открывался повторно. Result/journal неизменяемы.
A необходимый охват PASS; B и C NO-GO по фиксированному охвату.
Двухрольное сравнение списков выполняет root отдельно; author results не читались.
Открытый NaT трактуется как E по прямому уточнению parent; будущее не утверждается.
B_EDGE только неположительные B-случаи, не входит ни в один критерий допуска.
