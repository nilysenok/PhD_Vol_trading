# Независимое дополнение: официальные тела и dense plan

PASS для offline retrospective metadata evidence и точной сетки будущего
source-only сбора. Это отдельное дополнение; прежний pilot verdict и его
hashes не переписаны. Collection не запущена; source-model/predictor false.

## Закрытый конкретный пробел

Независимо проверены четыре attempts, 259035 байт: первый VIX 502 сохранён,
после него два успешных официальных документа и отдельно разрешённый retry
VIX того же URL спустя более 60 секунд. Retry связан с SHA первого отказа.
Проверены requested=final URL, HTTP/type, body bytes/SHA, chronology,
отсутствие cookie headers в public JSON. Три полных тела доступны offline.

Две ALFRED HTML содержат текущую официальную retrospective историю:
VIX Percent по 16 апреля 2014, Index с 17 апреля; Daily Close. VXV Index,
Daily Close, NSA и название 3-Month с 17 апреля 2014. PDF IC14-075 содержит
дату 22 сентября 2014, VIX 30-day expected volatility и effective date
6 октября для SPX Weeklys. Этот узкий documentary gap предыдущего review
закрыт. Проверка не опирается на VVIX sqrt×100 как прямое доказательство
единиц VIX, не доказывает неизменность всех формул VXV или масштабирование.

SHA нынешнего HTML доказывает сохранность полученного официального тела,
не его публикацию в 2014. First historical publication и точные часы
исторической доступности по-прежнему не доказаны. Metadata labels можно
документировать как текущую официальную ретроспективную атрибуцию, но нельзя
создать на этом основании ранний режимный predictor. Snapshot clock остаётся
условным ALFRED civil-day D+2 из ранее принятого отдельного контракта.

## Сетка будущего сбора

Независимо восстановлены только origins из прежнего early520 coverage:
1152 dates 9 июня 2014 — 29 декабря 2018. Проверены origin-source SHA и
оба CSV hashes. Для каждого origin задан D=origin−2 calendar days и ровно
VIXCLS/VXVCLS, окно D−21..D: всего 2304 unique series/vintage keys.
Две записи 3 января 2018 побитно совпадают с verified pilot bodies и
точным query/window; ещё 2302 requests только предложены. Orphan и
quarantined fallback не используются. Российские RV/Y/model arrays
для подготовки и проверки сетки не читались.

План достаточен для подготовки collector и synthetic guard review:
2 workers, timeout 30s, 26-date chunks, 8000 bytes/body, 2 MB общий
бюджет с резервом двух sentinel reads до pair, persistent worker results,
runtime exact URL/header/HTTP/type gates до numeric parse и следующей pair,
STOP без автоматических retry. NO_COLLECTION отделён от provider NA;
latest finite внутри того же verified snapshot хранится только с age.
Ревизии, daily фактическое обновление и units сравниваются после сбора,
без backfill поздней версии в прошлый origin. Частичный chunk не полный admission.

Для запуска нужен проверенный collector, synthetic negative fixtures и
явное решение root по этому точному bounded plan. Эта подпись сама сеть
не запускает и не подтверждает ещё не полученные 2302 responses.
Model admission, ratio/slopes, normalization, fit и scoring сюда не входят.

CHECK: `python3 -W error docs/plany/gibrid/source_alfred_vix_review/method_check.py --check`
Старый pilot CHECK также повторно PASS без изменений его источников.
