import csv
import json
from k12dev import HERE,TEMP,sha
from publish_s2 import HEADER,LABELS,reporting,table


def publish(name, audit, note, folder=HERE, first=58):
    s, v = TEMP/name/'summary.json', TEMP/audit/'audit.json'
    d, verify = json.loads(s.read_text()), json.loads(v.read_text())
    assert verify['summary'] == sha(s) and verify['source'] == name
    journal = [json.loads(x) for x in (folder/'journal.jsonl').read_text().splitlines()]
    for key, file in [(name,s),(audit,v)]:
        start, end = [r for r in journal if r['id']==key]
        assert start['state']=='START' and end['state']=='COMPLETE'
        assert end['output'][file.name]==sha(file)
        assert start['code']['PLAN.csv']==sha(folder/'PLAN.csv')
    n = d['number']
    report = folder / f'REPORT{n}.md'
    proof = folder / f'VERIFY{n}.md'
    index = folder/'RESULTS.csv'
    rows = list(csv.DictReader(index.open())) if index.exists() else []
    assert n == len(rows)+first and note.strip() and not report.exists() and not proof.exists()
    runner=folder.name+'.rebalance_cycle'
    screen=next(r['prior']['screen']['id'] for r in journal if r['state']=='START' and r['id']==name)
    evidence=[f'# С2 · Проверка {n}',
              f"В [журнале](journal.jsonl) расчёт {name} и проверка {audit} завершены. "
              f"До расчёта возможностей проведена попытка {screen}. "
              f"Сверено {verify['comparisons']} показателей, наибольшая абсолютная ошибка "
              f"{verify['max_error']:.3g}. Денежный результат каждой строки совпал до копейки.",
              "Отдельная [проверка](verify.py) восстанавливает цены, деньги и экспозицию, "
              f"[проверка механизма](verify{n}.py) сверяет отбор и добавочные условия. "
              "Код прогноза при пересчёте общий, исходные данные те же.",
              table(['Сценарий', *sorted(d['spec'])], [[LABELS[k], *[f"{a} / {b} / {c}" for key in
                    sorted(d['spec']) for a,b,c in [v0[key]]]] for k,v0 in verify['totals'].items()]),
              'В ячейках назначения / активные бумаго-дни / итого в копейках. Все даты от покупки до продажи включены.',
              f"SHA-256 {name}/summary.json `{sha(s)}` и {audit}/audit.json `{sha(v)}`.",
              f"Из каталога S2 на версии кода из журнала при новом допуске к разработке "
              f"`python3 -B -m {runner} screen {n} pre{n}new`, "
              f"`python3 -B -m {runner} run {n} repeat{n}new`, "
              f"`python3 -B -m {runner} audit {n} repeat{n}new verify{n}new`. "
              f"Требуется исходное состояние до регистрации этого круга. "
              f"Календарь BI03 calendar02a SHA-256 `{d['reference_sha']}`."]
    cuts=[]
    for sc in ('base','b7','late','joint','b12'):
        for k,r,_ in d['pairs']:
            v=d['scenarios'][sc]['extra'][k]
            cuts.append([LABELS[sc],k+'−'+r,*[f'{x:+.2f}' for y in ['cut','delta_cut'] for x in v[y]]])
    evidence.extend(['## После собственных трёх дат и сильнейшей на оставшихся бумаге, ₽',
                     table(['Условия','Пара','Книга до 2019','Книга после','Разность до 2019','Разность после'],cuts)])
    report.write_text(reporting(d,note))
    proof.write_text('\n\n'.join(evidence)+'\n')
    with index.open('a') as f:
        if not rows:
            print(HEADER,file=f)
        print(n-first+1, sha(folder/'PLAN.csv'),d['decision'],report.name,sha(report),proof.name,sha(proof),
              file=f,sep=',')
