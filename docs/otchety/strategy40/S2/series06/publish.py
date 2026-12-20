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
    evidence = [f'# С2 · Проверка {n}',
                f"В [журнале](journal.jsonl) расчёт {name} и проверка {audit} завершены. "
                f"Сверено {verify['comparisons']} показателей, наибольшая абсолютная ошибка "
                f"{verify['max_error']:.3g}. Денежный результат каждой строки совпал до копейки.",
                'Проверены все записанные события и нули по сохранённым признакам. '
                'Отдельный счёт [audit.py](audit.py) применяет рациональные числа вместо Decimal, '
                'собирает очередь выхода по массиву событий, считает метрики через pandas, '
                'проверяет блочные интервалы прямой суммой циклических блоков. Общие допущения '
                'и источник K12 ограничивают независимость. Повторный расчёт не создаёт новой выборки.',
                table(['Сценарий', *sorted(d['spec'])], [[LABELS[k], *[f"{a} / {b} / {c}" for key in
                      sorted(d['spec']) for a,b,c in [v0[key]]]] for k,v0 in verify['totals'].items()]),
                ('В ячейках события / активные бумаго-дни / итого в копейках. Перенос даёт два дня.'
                 if n==76 else 'В ячейках события / исполнения / итого в копейках.')+
                ' Локальные файлы под data/run/strategy40/S2.',
                f"SHA-256 {name}/summary.json `{sha(s)}` и {audit}/audit.json `{sha(v)}`.",
                f"Воспроизведение из S2 на версии кода из журнала с новыми именами каталогов "
                f"`python3 -B experiment.py {n} rerun{n}`, затем `python3 -B audit.py rerun{n} check{n}`. "
                "Перед новым просмотром требуется действующий допуск только к разработке."]
    runner=folder.name+'.runner'
    evidence[2]=evidence[2].replace('[audit.py](audit.py)','[verify.py](verify.py)')
    evidence[4]='В ячейках события / активные бумаго-дни / итого в копейках. Все даты от покупки до продажи включены. Локальные файлы под data/run/strategy40/S2.'
    evidence[-1]=(f"Из каталога S2 на версии кода из журнала с новыми именами каталогов "
                  f"`python3 -B -m {runner} run {n} repeat{n}`, "
                  f"затем `python3 -B -m {runner} audit {n} repeat{n} verify{n}`. "
                  f"Календарь BI03 calendar02a SHA-256 `{d['reference_sha']}`. Допуск только к разработке.")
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


