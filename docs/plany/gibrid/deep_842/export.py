"""Serialization rows and descriptive prose for three fixed contrasts only."""


def tables(key,result,rows):
    branch,block,hs=key.split('_');context=dict(branch=branch,block=block,h=int(hs))
    rows['transport'].extend(result['transport'])
    for contrast,value in result['contrasts'].items():
        for grouping,records in value['profiles'].items():
            rows['profiles'].extend(dict(**context,contrast=contrast,grouping=grouping,**record) for record in records)
        rows['tasks'].extend(dict(**context,contrast=contrast,**record) for record in value['per_name'])
        for grouping,record in value['concentration'].items():
            for removed in record['removed']:
                rows['concentration'].append(dict(**context,contrast=contrast,grouping=grouping,n=record['n'],
                    total_gain=record['total_gain'],**removed))


def narrative(rows):
    outer=[r for r in rows['transport'] if r['annual']]
    lines=['# Круг842: фиксированный разбор после QUALITY','',
        'Контрасты: J/D, J/L_J и D/L_J. Gain положителен при снижении QLIKE; M17 и исходные маски сохранены. ',
        'Профиль и масштаб здесь сгруппированы по утрам выдачи. Группировка по фактической целевой дате сохранена отдельно в profiles.csv. ',
        'Разные разбиения не складываются; повтор одного target по h не считается независимым событием.','',
        '| Ветвь | h | Контраст | Gain QLIKE | Профиль Δ | Масштаб Δ | Имен с gain>0 |',
        '|---|---:|---|---:|---:|---:|---:|']
    for row in sorted(outer,key=lambda r:(r['branch'],r['h'],r['contrast'])):
        names=[r for r in rows['tasks'] if all(r[k]==row[k] for k in ('branch','block','h','contrast'))]
        count=sum(r['gain']>0 for r in names)
        lines.append(f"| {row['branch']} | {row['h']} | {row['contrast']} | {-row['ordinary_delta']:.9g} | "
                     f"{row['profile_origin']:.9g} | {row['scale_origin']:.9g} | {count}/17 |")
    lines+=['','tasks_outer.csv содержит 51 задачу на каждую ветвь и контраст (17 имен × 3 горизонта). ',
        'concentration.csv сохраняет результаты удаления ровно лучших 1 и 5 групп с исходными весами, без переобучения. ',
        'target_episodes.json связывает одно имя и фактическую целевую дату между горизонтами; вклады h сохраняются раздельно. ',
        'Это описательная диагностика уже выпущенных прогнозов. Новых прогнозов, вариантов, испытаний, p-value или допуска модели не создавалось.','']
    return '\n'.join(lines)
