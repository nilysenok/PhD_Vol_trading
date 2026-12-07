# GATES I2 - консолидация акций ВТБ (07.12.2026)

G1 три даты и коэффициент со ссылками и датой обращения
CHECK: grep -c "https://www.moex.com/n71160\|https://www.moex.com/n71135\|https://www.moex.com/n70136" docs/plany/kontr/fakty/vtb_konsolidaciya.md
EXPECT: > 0; в файле 5000:1, 15.07.2024, 10.07.2024 (расчётно), 11.07/12.07 без торгов, дата проверки 07.12.2026
EVIDENCE: ссылки n71160, n71135, n70136, n71157, n71027, n71114, kommersant doc/6822763 есть; последний день 10.07.2024 помечен «расчётно, фактом не подтверждено» - закрыт (с оговоркой)

G2 правлены только файлы владения
CHECK: git status --short docs/plany/kontr/fakty/vtb_konsolidaciya.md docs/plany/kontr/GATES_I2.md
EXPECT: новые только эти два файла от I2
EVIDENCE: мной записаны только эти два файла (скрипты - в scratchpad вне репозитория) - закрыт
