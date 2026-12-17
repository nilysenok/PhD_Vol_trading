# A1 v2: один C_ONLY контракт до process, после shared keys

Root разрешил эту содержательную регистрацию 17.12.2026. Старые HEAD/card
v1 сохранены в git b634 и HEAD_v1_b634.md/CARD_v1_b634.md. Старые numeric
reports/snapshots сохраняются независимым reviewer; не заменять их историю.

Хронология: shared S01 canonical keys уже прочитаны и независимо подписаны:
10955/full и19557/T2019 rows. Это не before-key-projection или полностью
unseen-data amendment. RV, process kernels, π fitting, head fitting и новые
quality для A1 ещё не читались/не считались. Статический review нашёл
неопределённую runtime ветвь: global3/4 и9/12 допускают неподдержанные
кварталы, а v1 описал лишь m<9 cold fallback. Неопределённость не выявлена
по fitted kernels, counts возраста, losses или прогнозам.

Зарегистрирован один cut-causal policy:

- m<9: C=H=S=K=L_J, fit нет, potentialfalse.
- m>=9 и rank_H=rank_S=1: все C/H/S fit, K fitted S с x_S=0.
- m>=9 и (rank_H!=1 ИЛИ rank_S!=1): fit только C; H=S=K=C побитово,
  fitted_H/Sfalse, certificate только C, parameter_source=C_ONLY,
  potentialfalse. Даже rank_H=1/rank_S=0 не создаёт H_ONLY ветвь.
- Nonfinite/zero anchored scale, invalid matrix или SVD failure: технический
  STOP, не C_ONLY. Support/priors/age/π/penalty/objective не меняются.

Это не минимум unrestricted H/S и не «удаление удобного столбца» после
исходов. Нет ранжирования вариантов по текущему качеству. Query contrast
shortage влияет только на qualification, никогда не выбирает runtime policy;
все решения policy зависят лишь от past mature training на cut.
Глобальные3/4,9/12,outer,all6 и полная M17 остаются прежними.

guard дополнительно связывает exact independent actual shared-key receipt,
полнотуAS_STORED, fixed17 и отсутствие quality-drop. Shared metadata admission
не даёт numerical/fit/final permission. Нужен новый independent numeric и
caller seal, новый lock и root process-only grant до actual RV/process.
