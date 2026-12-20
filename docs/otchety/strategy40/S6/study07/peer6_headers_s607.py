"""Render only signed header names. The caller supplies verified event dictionaries."""
import re
from verify_samples import ALL,LABELS,digest
from peer6_totals_s607 import require


def variants(records):
    sources=[r for r in records if r["event"]=="CONFIRMED"]
    require([r["label"] for r in sources]==list(LABELS),"three samples in order")
    by={}
    for record in sources:
        name=record["label"]
        headers=record["headers"]
        require(set(headers)==ALL and record["files"]==len(headers)==51,"header inventory")
        for table,columns in headers.items():
            require(isinstance(columns,list) and (columns or table=="hours") and
                    all(isinstance(s,str) and re.fullmatch(r"\w+",s) for s in columns) and
                    len(set(columns))==len(columns),"header names")
            by.setdefault(table,{}).setdefault(tuple(columns),[]).append(name)
    return by


def render(records,pin):
    require(digest(pin) and records[0]["event"]=="START" and records[0]["calls"]==0 and
            records[-1]["event"]=="PASS" and records[-1]["calls"]==0,"receipt")
    by=variants(records)
    lines=["# С6‑07. Заголовки искусственных сводок","",
           "Основание — три записи CONFIRMED в totals01.jsonl, SHA‑256",pin+".","",
           "В каждой строке таблицы один вариант порядка полей. Совпадающие",
           "варианты объединены. Схема отражает только искусственные примеры.",
           "Имена разделены пробелом. Чтение таблиц требует отдельного решения.","",
           "[Единицы](UNITS.md) · [Проверка](SAMPLES.md)","","| Таблица | Наборы | Поля в порядке записи |",
           "|---|---|---|"]
    for table in sorted(by):
        for fields,labels in by[table].items():
            lines.append(f"| {table} | {', '.join(labels)} | {' '.join(fields) or '∅'} |")
    return ("\n".join(lines)+"\n").encode()
