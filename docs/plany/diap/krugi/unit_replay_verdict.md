# Fixed replay18: независимый проверяющий

Полный независимый fixed replay завершён после разрешения parent
на frozen87301a010:20calls,20SUCCESS,0ошибок; первичный допуск
не прошёл ни один из18центров. Все18пересчитаны, не subset8.
Максимальное расхождение метрик с автором2,1316282072803006e−14.
Это NORMALIZED_REAL2015_STANDARD, а не переопределение RAW/OOS.
Разница с RAW включает units И real-start, не изолированный unit-effect.

Последний личный CHECK:
`python3 -m pytest tests/diap/test_unit_replay_adapter.py -q`
105passed in2.41s,exit0.
`python3 docs/plany/diap/krugi/unit_replay_reproduce.py --prepare`
PREPARE PASS:18distinct,35sourceSHA,historical_calls0;
descriptorSHA d9ba07f9f1fd4ac1979202d832289a0b559065c8d2e3e24ac80343d1c942b680.

Собственные входы проверки: OHLCV, фиксированные18ID/параметры,
unitfacts. Собственные18сигналов/позиций используют прежние
независимые C100/C101/C102 определения; новый C102 real-state loop
стартует плоским2015 при полном2014indicator context.
Для C100/101 маска сигнала применяется ДО execute. Раннийvirtual
carry не наследуется; новый2015сигнал начинает новую кампанию.

Синтетика покрывает все18author paths, будущую порчу для18,
unit-prefix/turnover/div-price/экономическийgap, отсутствие
doubleadjustment, partialfees/dividend/net/целую серию, frozen
кампанию и fresh2015, pre-execute маску, weighted childW5,
aggregate netting и causalcut; также START/error/interrupt/fsync,
сохранение прежнего успеха, outputguards/prepare/boundedloader.
Действительные мутации samebar/postmask/W5aggregate/doubleunit/fees
ловятся; подмены frozenID/параметров/source/controls/goals отвергаются.
Два synthetic end-to-end сравнивают сохраняемые author/own артефакты
и ловят фактическую порчу позы. Mocked main подтверждает ровно
20START/20SUCCESS,10строк на стратегию,18distinct+2контроля.

Обнаруженные pre-run проблемы: неточные humanlabels исправлены
автором без изменения формул; отсутствие exactcontrol validation
закрыто accepted_controls+controls_sha256. GoalCSVSHA/values,
actionfacts и acceptedRAW metadataSHA фиксируются до истории.
Свои ранние ошибки fixture ожиданий/схемы mock-журнала исправлены
по исходному контракту; производственных расчётов при них не было.

Граница независимости СОГЛАСОВАНА parent до истории:
shared bounded STANDARD loader/unitadapter/P и frozen legacyE
component signals/positions двух контролей. Полная независимость
legacyE не заявляется. Их causalcut, денежная книга/комиссии,
взвешенные childtrades/W5 и reconciliation реализованы отдельно.
Основной netfees — aggregate; W5 S5 — childtrades с долями.
Взаимозачёт комиссий сверяется явным тождеством, не замалчивается.

Own runner сохранил20отдельныхattempt_id/START/outcomes и
артефакты; read-only авторский ответ открывается после собственных
вычислений. Сравниваются все bar timestamps/poz, C100/101сигналы,
C102ledger/campaign cap/entry, дни/серии, controlcomponent paths,
6метрик/7лет/R1/R2/W5/мера/отставания и rightmarks.
Selected input hashes должны совпасть; исходники/source closure
и own market повторно проверяются после вычислений.

Сохранено1746хэшированных независимых артефактов в
`data/run/diap_unit_replay_independent_01/`; отдельный saved-only
CHECK всех хэшей/20outcomes/20CSVSTART выполнен,exit0.
Дополнительный saved-only учёт подтвердил40разныхattempt_id:
20author+20own, без пересечения и дубликатов; в каждом S5/S6 CSV
ровно20строк:10author+10own. Все40исходов SUCCESS.
ManifestSHA256:
`e0720ed1c655768613b88bdb5fd1d7efa07886b93b0491084e297cdb7a85b258`.
GoalCSV SHA2562894f1c38f34879663a720825b007f9523a9b150dfe0c4df1411608a70fe65e0
совпал. Авторский --verify-artifacts отдельно дал PASS20.

Parent может повторить сверку без новой истории:

```python
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'docs/plany/diap/krugi')
import unit_replay_independent as R
own=Path('data/run/diap_unit_replay_independent_01')
author=Path('data/run/diap_unit_replay_author_01')
data=json.loads((own/'independent.json').read_text())
reference=json.loads((author/'result.json').read_text())
delta=R.compare(data,reference,author)
for path,sha in json.loads((own/'artifact_manifest.json').read_text()).items():
    assert hashlib.sha256((own/path).read_bytes()).hexdigest()==sha
print('PASS saved-only independent comparison',delta)
```

Гейты закрыты4из4. Старые
JSON/OOS/39открытий/движок/C103 не менялись проверяющим.
