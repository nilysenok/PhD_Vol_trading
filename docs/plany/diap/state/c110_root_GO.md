# C110 — ROOT actual R GO, 2026-12-11T07:38:49+03:00

Implementation commit:6de012e8c9773755dd9a81f8d4964500f77bbf1d.
Parent proof:docs/plany/diap/state/c110_parent_full_proof.json.
SHA256:ce36d7e7e73687b4be145e547185644cdd6f568cd4697babcfc224b47319a178.
Root personal159PASS57.28s,subprocess57.458s; original generated
BOTH saved audit PASS. Current135code/12facts/env/card matched.
Validator-only postwave fixes and procedural reading deviation disclosed.

Runtime принимает ТОЛЬКО literal C110_ROOT_GO; suffix40 запрещён.
Он проверяет code/facts/card/env/proof, а не git HEAD/ancestry.
Root отдельно сохраняет implementation40SHA здесь и проверяет
ancestry/live bindings перед КАЖДЫМ разрешённым RUN.

## Два разных actual RUN, по одному на роль

Разрешены независимые8callbacks/14fixedviews и авторские8/14.
Fresh outputs data/run/diap_c110_independent_01 и
data/run/diap_c110_author_01; fresh logs /tmp/diap_c110_independent_01.log
и /tmp/diap_c110_author_01.log. Root запускает сначала independent;
author можно параллельно после освобождения одной saved-check задачи109.
Не более3тяжёлых jobs одновременно; ориентир RAM<=18GiB суммарно.
Нет ожидания author outputs в independent producer/fit.

Команды: /usr/bin/python3 -u
docs/plany/diap/krugi/c110_independent.py run (либо c110_reproduce.py)
--out соответствующий fresh OUT --parent-go C110_ROOT_GO
--synthetic-proof docs/plany/diap/state/c110_parent_full_proof.json.
Буквальные CLI и saved-only verify/compare — в authorGATES/verdict.

Только bounded source2014…2021-12-30; new6 actual2014flat,
primary2015…2021. Ровно2controls+6центров,4view наcontrol.
Отдельные CSV prosmotry_c110_778407cf6_{independent,author}_{S5,S6}.csv,
по4START на strategy/роль, durable до callback/cache/fit.
Error/interrupt сохраняется; старый OUT не чинить и не повторять.
Никаких neighbours/extra ablations или скрытых предварительных N/fit.

Никакого V/2022+, отложенной выборки, чужих правок, B/C/D
или текста диссертации. Все результаты требуют saved checks
и научного cross-role comparison до отчёта. Цель остаётся активной.
