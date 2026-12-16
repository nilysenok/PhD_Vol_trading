# Команды: что можно выполнить сейчас и что условно

Все команды подразумевают собственную копию gl3-v-gibrid.
В этом аудите **не запускаются** генераторы, benchmark и пакетные
команды: они читают итоговые панели. `--check` у них тоже читает данные.

## Сейчас: статическая проверка паспорта

```sh
python3 docs/plany/gibrid/completion_route_837/check_route.py
python3 docs/plany/gibrid/completion_route_837/check_route.py --check
```

Она читает только перечисленные документы, код как текст/AST и JSON
разрешения R22. Модельный код не импортируется. Метрики не вычисляются.
PASS означает согласованность паспорта, а не квалификацию кандидата.

До любых следующих команд нужен также PASS состава гибрида по
[HYBRID_COMPOSITION_AUDIT](HYBRID_COMPOSITION_AUDIT.md). Ранние6/6
самостоятельного raw head не разрешают исключить closed inputs.

## После qualified candidate: генератор ещё требуется

Нужно написать candidate-specific entrypoint. Готовой универсальной
команды для произвольного native/absolute алгоритма сейчас нет.
Требуемые режимы нового entrypoint: preflight без чтения панелей;
source/state replay и seal; независимый forecast CHECK; final evaluation;
report CHECK. Имена этих новых команд нельзя выдавать за существующие.

Для старого совместимого формата имеется runner:

```sh
python3 -m models_v2.gl3v.gibrid.round_batch "$candidate_first" --only "$candidate_round"
python3 -m models_v2.gl3v.gibrid.round_batch "$candidate_first" --only "$candidate_round" --check
```

`candidate_first` должен соответствовать реальному модулю
krug{first}_{first+2}, а `candidate_round` — его зарегистрированному
кругу. Наличие числового N без такого модуля не создаёт исполнителя.
Этот runner нельзя вызывать для нового кандидата до semantic gate:
его guard проверяет не все требования раннего допуска.

## После immutable выпуска: существующие финальные проверки

Следующие команды реально существуют. Они применимы только к корректно
зарегистрированному новому output совместимого формата. Для нового
single-policy absolute формата требуется предварительный адаптер/API.
Параметры обозначают будущий зарегистрированный круг, не текущий опыт.

```sh
python3 -m models_v2.gl3v.gibrid.krug36_38_bench "$candidate_round"
python3 -m models_v2.gl3v.gibrid.krug36_38_bench "$candidate_round" --check
python3 docs/plany/gibrid/proverka/krug36_38_bench_audit.py "$candidate_round"
python3 -m models_v2.gl3v.gibrid.krug45_50_comparison "$candidate_round"
python3 -m models_v2.gl3v.gibrid.krug45_50_comparison "$candidate_round" --check
python3 -m models_v2.gl3v.gibrid.g006_dm "$candidate_round"
python3 -m models_v2.gl3v.gibrid.g006_dm "$candidate_round" --check
```

Роли:

- krug36_38_bench: закрытые HAR-J/LGBM/XGB full и без 2022,
  основной двусторонний DM–NW, Холм по 3/9 benchmark-сравнениям;
- отдельный audit: независимая проверка benchmark таблиц;
- krug45_50_comparison: прежняя одинаковая дивидендная добавка,
  не независимая валидация новой архитектуры;
- g006_dm: дневные разности против HAR-J, HLN, круговой bootstrap
  22/9999 с PCG64(6006), вклад дат/имён/годов и концентрация.

Ограничение g006_dm: для нового N он ожидает три имени P5/P22/P63.
Не создавать фиктивные варианты ради этого parser. Нужен честный
single-policy adapter; численные функции bootstrap/dm можно переиспользовать.

## Конечный пакет

`paket_personal --check` подтверждает старые 150–152, а не новую процедуру.
`paket_g005 --check` также работает с жёстко заданными старыми NAMES.
Они не принимают новый N аргументом. Для нового алгоритма нужен отдельный
пакет с соответствующим прогнозу разложением и единственным финальным
именем. Основа вычислений уже имеется в paket_g005.build и
paket_h37_core, но это не готовая команда произвольного candidate.

Пакет должен включать шесть целевых QLIKE, все benchmark-сравнения,
исходные RMSE/MAE с явно названной мерой, full без 2022, Holm 3/9,
HLN, bootstrap, годовые/личные/дневные вклады, coverage, состояние
источника, source hashes и полный реестр открытий/неудач.

В коде есть два разных семейства «Holm 9»: znach.s_holm объединяет
full/T2019/без2022 × три h против HAR-J; benchmark-пакет объединяет
три закрытые компоненты × три h внутри периода. Сохранить названия
семейств и оба вычисления; не заменять одно выгодным другим.

После реального пакета и независимой проверки — стандартная проверка
канона и коммит собственных изменений. Ни одна команда в этом разделе
не снимает запрет отложенных данных или узкий R22-E lock.
