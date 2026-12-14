"""Structural checks complement the scientific novelty review."""
import re


def mechanisms(card):
    fields = re.findall(r'^(\d+)\.\s+([^\n]+)',card.read_text(),re.M)
    if [int(k) for k,_ in fields]!=list(range(1,25)) or any(not v.strip() for _,v in fields):
        raise ValueError(f'24 пункта {card}')
    marker = 'mechanism: '
    if marker not in fields[6][1]:
        raise ValueError('Нет идентификаторов в пункте 7')
    ids = fields[6][1].split(marker)[1].strip().rstrip('.').split(', ')
    if len(set(ids))!=3 or len(ids)!=3 or not all(re.fullmatch('[a-z0-9-]+',s) for s in ids):
        raise ValueError('Три различных механизма')
    return set(ids)


def verify(rule,n):
    ids = mechanisms(rule)
    for i in range(511,n):
        prev = rule.with_name(f'K{i+3}_krug{i}.md')
        if mechanisms(prev)&ids:
            raise ValueError(f'Повтор механизма {prev}')
