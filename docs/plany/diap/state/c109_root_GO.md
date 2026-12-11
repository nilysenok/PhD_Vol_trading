# C109 — ROOT GO независимому R

Выдано root 2026-12-11T07:00:01+03:00 после личного full CHECK.
Implementation commit: d6a9fc873a4b2c89e2d2a587ace46736de703f0e.
Token: ROOT_GO_C109_d6a9fc873a4b2c89e2d2a587ace46736de703f0e.

Root proof: /tmp/diap_c109_root_check_20261211/proof.json.
SHA256: a84654bdcb80afa0ce892e2d517abb1c27ae70e33a69b334e39fc2f5a46d8dbc.
Tracked copy: state/c109_parent_full_proof.json.
Root63PASS777.98s; code140/facts12/env/card совпали с V3,
freeze и live bytes. Минимумы, параметры и тесты не ослаблялись.

## Разрешён единственный independent RUN

Fresh OUT: data/run/diap_c109_independent_01.
Команда: /usr/bin/python3 -u
docs/plany/diap/krugi/c109_independent_run.py run
--out data/run/diap_c109_independent_01
--parent-go ROOT_GO_C109_d6a9fc873a4b2c89e2d2a587ace46736de703f0e
--synthetic-proof /tmp/diap_c109_root_check_20261211/proof.json.
Отдельный fresh log: /tmp/diap_c109_independent_01.log.

Только source2014…2021-12-30; actual2014flat, R2015…2021.
Ровно8callbacks: control_S5/control_S6 и6центров FINAL109.
14fixedmoneyviews; control PRIMARY normalized_cut_fullraw.
CSV prosmotry_c109_independent_S5.csv/S6.csv, по4START.
Каждый START/ошибка сохраняется и входит в учёт. Нового
пробного расчёта до START, соседей или запасных вариантов нет.

После RUN — обе saved-only verify, затем отдельный допуск автору.
До завершения independent author RUN этим документом НЕ разрешён.
V/2022+, отложенная выборка, старые файлы и текст диссертации
не входят в разрешённую область. Goal остаётся активной.

## Граница authority

Runtime проверяет формат token и точные source/facts/card/env/proof,
а не git ancestry/совпадение suffix с HEAD. Полный40hex source leaf
зафиксирован процедурой root здесь; отдельный metadata-only commit
не меняет runtime bindings. Перед RUN root повторно сверяет hashes
и существование implementation commit в истории текущей ветки.
Никакого исправления frozen source или repair существующего OUT.
