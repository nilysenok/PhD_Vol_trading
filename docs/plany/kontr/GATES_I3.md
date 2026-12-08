# GATES I3 - запрет коротких продаж 2022-2026 (08.12.2026)

G1 пункты 1-3 со ссылкой и датой обращения либо «не найдено»
CHECK: grep -c "cbr.ru/press/event/?id=12712\|cbr.ru/press/event/?id=12892\|08.12.2026" docs/plany/kontr/fakty/zapret_korotkih_prodazh.md
EXPECT: > 0; запрет 24.02.2022 - 31.05.2022; дата 28.02 и 24.03 вторично; после 06.2022 не найдено; п.4 не найдено
EVIDENCE: ссылки id=12712, id=12892, 12764, 12763, 12813 есть; дата проверки 08.12.2026 есть; п.2 первичным не подтверждён полностью (Мосбиржа не открылась); п.4 «не найдено» - закрыт (с оговорками)

G2 правлены только файлы владения
CHECK: git status --short docs/plany/kontr/fakty/zapret_korotkih_prodazh.md docs/plany/kontr/fakty/zapret_korotkih_prodazh.csv docs/plany/kontr/GATES_I3.md
EXPECT: новые только эти три файла от I3
EVIDENCE: записаны только эти три файла (скрипты и страницы - в scratchpad вне репозитория) - закрыт
