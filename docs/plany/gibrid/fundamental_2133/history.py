"""Index only cards, documentary archives, and published DEV54 metadata through round 2133."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import subprocess
import csv
import io
import json
import re

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CODE = "../../../models_v2/gl3v/gibrid"
GIT = "7bb97c2370d3d00e6b27d9e3d8898bcb862dfdd9"
ARCH = GIT[:9]+":"
FIRST = "26a2d256dd7e929f58f648a3104cf7a091c0be82"
REPO = BASE.parents[2]
PATHS = {}
REG = "revision_883/rounds.csv"
KNOW = "g006/knowledge/MECHANISMS.csv"
RESERVE = "g006/reserve/inventory.csv"
DEV = "waves_1634/selection/inventory.csv"
H = (1, 5, 22)
COLUMNS = ("round family mechanism variant mechanism_id status limitation card line specification "
           "implementation document verification catalogue dev54 local_pass evidence_sha256").split()
PRE = {
    1:"Сочетание компонент и калибровка", 4:"Календарь, дивиденды и состав смеси",
    8:"Разброс, сглаживание и горизонты", 12:"Скачки, раскрытия и хвостовой риск",
    16:"Подтверждения и даты событий", 21:"Рыночная широта и хвост",
    23:"Калибровка, общее движение и состояния", 36:"Контрольная смесь и даты подтверждений",
    45:"Перенос между горизонтами", 51:"Календарные состояния", 54:"Пределы и оценка весов",
    60:"Личные веса и подтверждения", 66:"Состояния, аналоги и валидация",
    81:"Календарные разрывы", 90:"Масштаб общей ошибки", 99:"Время и состояние сессии",
    123:"Внутридневное измерение и валидация", 132:"Стресс, расхождение, активность и уведомления",
    150:"Индивидуализация, состояния и перенос", 186:"Надёжность, окна и ликвидность",
    219:"Ранги, ошибки и ближайшие бумаги", 255:"События, раскрытия и торговый календарь",
    300:"Переходы, скачки и память", 336:"Состав риска и внутридневная активность",
    369:"Объявления, даты и масштабы риска", 405:"Соседние периоды и сеть рисков",
    429:"Перенос между бумагами, секторами и рынками", 462:"Смеси, RVI и расхождения",
    501:"Ограничения смеси", 502:"Состав и перенос риска", 531:"Индивидуальные источники и оценивание",
    561:"Время, взаимодействия и совместное обучение", 591:"Ранние отклики и состояния",
    621:"Память, поддержка и перенос", 651:"Доступность, устойчивость и идентификация",
    681:"События, дрейф и календарь", 711:"Согласие, пропуски и масштаб",
    741:"Время, пары и зависимость", 771:"Разложение, устойчивость и адресат",
    801:"Границы и совместное движение", 821:"Личные профили и источники",
    831:"Условный закон, внешние источники и физический процесс",
}
OVERRIDE = {
    1:"Сочетание трёх закрытых прогнозов, последовательные веса после получения целей",
    2:"Калибровка, расширение пула и сведение прогнозов по карточкам К02–К04",
    3:"Составной гибрид и второй уровень объединения",
    59:"Идеальные веса отдельно по каждой бумаге", 81:"ALL, WORK и ROOT для риска дополнительного времени",
    126:"Квадраты доходностей внутри баров, исправлены границы валидации 123",
    127:"Диапазон с поправкой, исправлены границы валидации 124",
    128:"Отклонения от синхронной медианы, исправлены границы валидации 125",
    129:"Устойчивое преобразование ряда 126", 130:"Устойчивое преобразование ряда 127",
    131:"Устойчивое преобразование ряда 128", 144:"Доля оборота из 141", 145:"Направленное движение из 142",
    822:"Распределение общей поправки между бумагами", 823:"Соседство по календарным условиям",
    829:"Предложение проверить операционные ансамбли погоды",
    842:"Динамическое совместное оценивание, альтернативы DYN842_D и DYN842_J",
}
STOP = {630,638,665,671,675,690,704,707,715,720,724,761}
BOUND = {54,57,58,59,90,91,92,501}
ALT = {600,681,712,717,743,744,745,754}
LATE = [
    "Адресат, личные веса и стягивание", "Внутридневные измерения и календарь торгов",
    "Обратная связь по созревшим ответам", "Три выпуска для одной личной цели",
    "Ошибка смеси и вклад каждого эксперта", "Прямое уточнение физической модели по QLIKE",
    "Личный профиль и его перенос", "Общий масштаб и отклонение от него",
    "Уже созревшая ошибка и общий уровень", "Переоценка будущей сессии",
    "Синхронность внутри последнего дня", "Выход за границы девяти источников",
    "Расхождение остальных 24 источников", "Личные уровни и совместная оценка",
    "Отделение личного уровня от пересмотра",
]


def need(ok, *msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(None)
def lines(path):
    return (BASE/path).read_text().splitlines()


@lru_cache(None)
def digest(path):
    return sha256((BASE/path).read_bytes()).hexdigest()


def read(path):
    with (BASE/path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def json_file(path):
    return json.loads((BASE/path).read_text())

def clean(s):
    return re.sub(r"\s+", " ", s.strip()).replace(";", ",").replace(" — — ", " — ")

def title(s):
    v = re.sub(r"^#+\s*", "", s)
    v = re.sub(r"^(?:(?:Карточк[аи] )?[КK]\d+(?:[–,-]\d+)?[. ]+)?(?:— )?[Кк]руг(?:и)?\s*\d+(?:[–-]\d+)?[. :—·]*(.*)$", r"\1", v)
    v = re.sub(r"^[КK]?\d+(?:[–-]\d+)?\.\s*", "", v)
    return clean(v.strip("() ."))

def cards():
    out = defaultdict(list)
    for f in sorted((BASE/"kartochki").glob("K*.md")):
        m = re.search(r"krugi?(\d+)(?:_(\d+))?(?:_A1|_DYN)?\.md$", f.name)
        if not m or int(m[1]) > 842:
            continue
        for n in range(int(m[1]), int(m[2] or m[1])+1):
            out[n].append((0 if "B_krug" in f.name else 1 if not m[2] else 2, "kartochki/"+f.name))
    out[1] = [(0,"kartochki/K01_osnova.md")]
    out[829] = [(0,"source_next_829.md")]
    need(set(out) == set(range(1,843)), "card coverage")
    return {i:min(v)[1] for i,v in out.items()}


def card_detail(path, n):
    body = lines(path)
    if "krugi" in path:
        for i, line in enumerate(body):
            m = re.match(rf"^(?:[-#* ]+)?(?:(?:[КK]\d+, )?[Кк]руг\s*)?{n}(?:[.): ]+)(.*)", line)
            if m:
                chunk = [m[1]]
                for nxt in body[i+1:i+5]:
                    if not nxt.strip() or re.match(r"^(?:[КKк]|\d+\.|#|[-*] )", nxt):
                        break
                    chunk.append(nxt)
                return i+1, clean(" ".join(chunk))
    return 1, title(body[0])


def historical_status(n, dev, meta):
    if n in BOUND:
        return "Граница", "Диагностика со знанием исходов"
    if n in (123,124,125):
        return "Ошибка валидации", f"Исправление в {n+3}"
    if n <= 590:
        return "Прежний протокол", "Нет единой сопоставимой сетки DEV54"
    if n == 829:
        return "Проект источника", "Предложение до проверки доступности"
    if n == 830:
        return "Технический отказ", "Перепутан горизонт L_J, исправление в 832"
    if dev:
        text = {749:"Отказ А, численно проверена Б", 764:"После коллизии XP учтена Б",
                824:"Только описательная трактовка, без итогового вердикта",
                832:"Исправляет горизонт L_J после 830"}.get(n, "Собственные условия, включая контроли")
        return "Архив DEV54", text
    if n in STOP:
        return "Ограничение поддержки", meta or "Не подтверждён выпуск прогноза RV"
    if n in ALT:
        return "Иная задача", "Другая метка или мера, нет общей ведомости DEV54"
    return "Диагностика", "Нет сопоставимой ведомости DEV54"


def archived_modules():
    # The cleanup removed hundreds of modules. Read only their Python blobs from the pre-cleanup tree.
    names = subprocess.check_output(["git","ls-tree","-r","--name-only",GIT,"--","models_v2/gl3v/gibrid"],
                                    cwd=REPO,text=True).splitlines()
    chosen = [f for f in names if re.search(r"/(?:krug\d+_\d+|[a-z_]+[5-8]\d{2}b?)\.py$",f)
              and 150 <= int(re.search(r"([0-9]+)b?\.py$",f)[1]) <= 821]
    keys = "".join(GIT+":"+v+"\n" for v in chosen).encode()
    data = io.BytesIO(subprocess.check_output(["git","cat-file","--batch"],input=keys,cwd=REPO))
    for f in chosen:
        _,kind,size = data.readline().split()
        need(kind == b"blob",f)
        PATHS[f] = sha256(data.read(int(size))).hexdigest()
        need(data.read(1) == b"\n",f)


def old_code(n, reserve):
    if n in reserve:
        paths = {v["module"] for v in reserve[n]}
        need(len(paths)==1, n)
        mod = paths.pop()
        if 327 <= n <= 332:
            key = FIRST[:9]+":"+mod
            PATHS[key] = sha256(subprocess.check_output(["git","show",FIRST+":"+mod],cwd=REPO)).hexdigest()
            need(all(PATHS[key] == v["module_sha256"] for v in reserve[n]), n)
            return key
        need(all(PATHS[mod] == v["module_sha256"] for v in reserve[n]), n)
        return ARCH+mod
    if 501 <= n <= 821:
        if n == 501:
            return CODE+"/krug501.py"
        if n <= 590:
            a = n-n%3
            return ARCH+f"models_v2/gl3v/gibrid/krug{a}_{a+2}.py"
        suffix = str(n)+("b" if n in (749,764) else "")
        mods = [p for p in PATHS if re.search(r"/[a-z_]+"+suffix+r"\.py$",p)]
        return " · ".join(ARCH+p for p in sorted(mods))
    if n == 829:
        return ""
    if n == 825:
        return "proverka/scale825.py"
    if n >= 822:
        mods = {840:"a1_fit840.py",841:"options_fit841.py",842:"dynamic_joint_a/run842_evaluate.py"}
        if n in mods:
            return CODE+"/"+mods[n]
        return " · ".join(CODE+"/"+p.name for p in sorted((BASE/CODE).glob(f"*{n}.py"))
                          if not re.match("audit|report|analysis|narrative",p.name))
    if n in (69,70,71):
        return CODE+"/krug66_68.py · "+CODE+"/select69.py"
    if 126 <= n <= 131:
        return CODE+"/krug123_125.py"
    found = [p for p in (BASE/CODE).glob(f"krug{n}*.py")
             if re.match(rf"krug{n}(?:_|\.)", p.name) and not re.search("tabl|otchet|2026|utechka",p.name)]
    if not found and n >= 39:
        found = [p for p in (BASE/CODE).glob("krug[0-9]*_[0-9]*.py")
                 if (m:=re.fullmatch(r"krug(\d+)_(\d+)\.py",p.name)) and int(m[1]) <= n <= int(m[2])]
    return " · ".join(CODE+"/"+p.name for p in sorted(found))


def historical():
    archived_modules()
    catalog = cards()
    archive = {int(r["round"]):r for r in read(DEV) if int(r["round"]) <= 842}
    knowledge, reserve = defaultdict(list), defaultdict(list)
    for row in read(KNOW):
        m = re.fullmatch(r"(\d{3})(?: [RA]1)?",row["rounds"])
        if m and 501 <= int(m[1]) <= 842:
            knowledge[int(m[1])].append(row)
    for r in read(RESERVE):
        reserve[int(r["n"])].append(r)
    need(set(reserve) == set(range(150,501)) and all(len(v) == 3 for v in reserve.values()), "reserve")
    reg = read(REG)
    need([int(r["round"]) for r in reg] == list(range(1,884)), REG)
    for n,r in enumerate(reg[:842],1):
        card = catalog[n]
        line, detail = card_detail(card,n)
        theme = clean(re.split(r",? (?:идея )?после full", r["note"])[0])
        if n < 141:
            theme = title(lines(card)[0]).split(", период по ")[0]
            detail = detail.split(", период по ")[0]
        if n >= 591:
            theme = title(r["note"])
        base = knowledge[n][0] if knowledge[n] else {}
        if base:
            theme = base["mechanism"]
        if 836 <= n <= 841:
            theme = {836:"Разреженный VVIX и последовательно растущая предыстория",
                     837:"Исторические публикации NFCI и ANFCI, еженедельное ядро",
                     838:"Общий недельный отклик и личная поправка",
                     839:"Личный отклик NFCI сверх уровня и календаря",
                     840:"Зависимость переходов и будущей награды от возраста состояния",
                     841:"Парные сроки VIX и VIX3M, общий уровень и остаточная форма кривой"}[n]
        if n in OVERRIDE:
            detail = OVERRIDE[n]
        if n <= 3 or n in (829,842):
            theme = detail
        if n in reserve:
            detail += " · " + ", ".join(sorted(v["pravilo"] for v in reserve[n]))
        item = archive[n]
        dev = int(item["rules"]) if item["scope"] == "legacy" else 0
        status, limit = historical_status(n,dev,base.get("result",""))
        verified = f"proverka/VERDIKT_{n}.md"
        if not (BASE/verified).is_file():
            verified = f"proverka/VERDIKT{n}.md"
        if n == 749:
            verified = "proverka/VERDIKT_749B.md"
        if n in reserve:
            verified = reserve[n][0]["verdict_link"].removeprefix("docs/plany/gibrid/")
        if not (BASE/verified).is_file() or not verified:
            verified = ""
        if n in (840,841,842):
            verified = item["directory"]+"/QUALITY_RECEIPT.json"
        if n == 824:
            verified = ""
        source = r["source"]
        if dev:
            ledger = item["directory"]+"/ledger.csv"
            z = read(ledger)
            pairs = {(v["rule"], v["branch"], v["block"], v["h"]) for v in z}
            need(len(pairs) == len(z) == dev*54 and len({v["rule"] for v in z}) == dev, ledger)
            source += " · "+ledger
        family = PRE[max(i for i in PRE if i <= n)]
        extra = base.get("family","")
        yield dict(round=n, family=family, mechanism=theme, variant=detail if detail != theme else "",
                   mechanism_id=r["mechanism"], status=status, limitation=limit, card=card, line=line,
                   specification=card, implementation=old_code(n,reserve), document=source,
                   verification=verified, catalogue=extra, dev54=dev)
    yield dict(round=843, family="Вне обзора", mechanism="Исключено владельцем", status="Исключён")

# These coordinates are read against each BOUND document. Slash separates h1, h5, h22.
VARIANTS = {
 1:"m(d)+u / v / v|m(d)−u / v / v|m(v)+c(d) / u / v|d / v / u|m(d) / v / v",
 2:"t+u / p+u/2 / p+u|t−u / p+v/2 / p+v/2|d+u/2 / p−v/2 / p−v/2|t+v/2 / p+m/2 / p+m|d+m/2 / p+u·sign(v)/2 / p+u/2",
 3:"Z и sign(p)e|U и L·abs(p)|D−tanh(1) и p+sign(p)e/2|B и p+L·abs(p)/2|C₄ и p+Le/2",
 4:"D−tanh(1) / u / c(p)|D−tanh(0.5) / u·sign(vp) / u|D−tanh(1.5) / v / v−p|D−R / m(v) / pu|−B / v−d / vp",
 5:"T₀|T₁|T₂|T₀−T₁|T₀−T₂",
 6:"D−tanh(1) / u / B|T / p / D−tanh(1)|B / kp / S|Z / T / T|S / Z / ZT",
 7:"E|F|F−E|c(F)|FE",
 8:"просадка D−tanh(1)|Z|B|T|S",
 9:"общая выгода 5|личное отклонение 5|общая выгода 22|личное отклонение 22|ускорение общей выгоды",
 11:"общая ошибка 5|личное отклонение 5|общая ошибка 22|личное отклонение 22|ускорение общей ошибки",
 12:"b|e|b−e|b+a|b−a",
 13:"баланс знаков|баланс хвостов|4E−M|двойной баланс минус хвостовой|сумма двух балансов",
 16:"ранг сигнала|личный ранг|полусумма рангов|минимум рангов|максимум рангов",
 17:"2 соседа|4 соседа|8 соседей|12 соседей|16 соседей",
}
VARIANTS[14] = VARIANTS[15] = VARIANTS[13]

def table(path):
    return {int(cols[0]): (i,cols[1:]) for i,s in enumerate(lines(path),1)
            if re.match(r"^\|\s*\d+\s*\|",s)
            for cols in [[v.strip() for v in s.strip("|").split("|")]]}

def description(folder, w, start, ids):
    if start==844:
        card = folder+"/PLAN.md"
        family = "Контрасты выдач и перенос компетентности"
        spec, code = card, folder+"/model.py"
    elif start<1134:
        card = f"{folder}/CARDS{w}.md"
        family = LATE[w-1]
        spec, code = f"{folder}/SPEC{w}.md", f"{folder}/model{w}.py"
    elif start<1634:
        card = f"{folder}/CARDS{w if w!=1 else ''}.md"
        family = LATE[w+4]
        filename = {1:"ESTIMATE",9:"PLAN1534"}.get(w,f"SPEC{w}")
        unit = "issue next third fourth fifth sixth seventh eighth ninth tenth".split()[w-1]
        spec, code = f"{folder}/{filename}.md", f"{folder}/{unit}.py"
    else:
        card = f"{folder}/CARDS{w}.md"
        indexed = {int(r["round"]):r for r in read(f"{folder}/cards{w}.csv")}
        need(set(indexed) == set(ids), card)
    entries = table(card)
    need(set(entries) == set(ids), card, set(ids)-set(entries))
    for n in ids:
        line, values = entries[n]
        anchor = ""
        if n<884:
            variant, mechanism = values
        elif n<1634:
            *ref, mechanism, variant = values
            anchor = " ".join(ref)
        else:
            c = indexed[n]
            g,j,f = map(int,(c["group"],c["j"],c["f"]))
            spec = f"{folder}/BOUND{g}.md"
            family = re.sub(r"^# .*?\. ", "", lines(spec)[0])
            file = "first" if g==1 else f"wave{g}"
            code = f"{folder}/{file}.py"
            need(values[0] == f"[{g}.{f}](BOUND{g}.md)", n)
            anchor = values[1]
            mechanism = f"{family} · {anchor}"
            variant = f"g={g}, j={j}, f={f} · "+VARIANTS[g].split("|")[f]
        yield dict(round=n, family=family, mechanism=mechanism, variant=variant, mechanism_id=anchor,
                   card=card, line=line, specification=spec, implementation=code)

def released():
    seen, labels, before = set(), {}, 229949
    for start in [844]+list(range(884,2134,50)):
        first = max(n for n in (844,884,1134,1634) if n<=start)
        folder = "series_844_883" if start==844 else f"waves_{first}"
        w = (start-first)//50+1
        path = folder+"/results"+("" if start==844 else str(w))
        ids = range(start,start+(40 if start==844 else 50))
        receipt = path+"/RECEIPT.json"
        r = json_file(receipt)
        name = "FORECAST_LOCK.json" if start==844 else "LOCK.json"
        for f in (name,"ledger.csv","decision.csv"):
            need(digest(path+"/"+f)==r["outputs"][f], path,f)
        need(r["completed"] and r["counter_before"]==before and not r["final_admission"],path)
        before += len(ids)*54 + (192 if start==884 else 0)
        need(r["counter_after"]==before, "counter",path)
        book = json_file(path+"/"+name)
        wanted = {f"{tag}_{b}_{h}" for tag,y in (("full",2016),("T2019",2018))
                  for b in [str(y)]+[f"{i}Q{j}" for i in range(2015,y) for j in range(1,5)] for h in H}
        need(set(book)==wanted,path)
        for k,t in book.items():
            need(labels.setdefault(k,t["labels"])==t["labels"] and set(map(int,t["forecasts"]))==set(ids),k)
        decisions = defaultdict(list)
        for x in read(path+"/decision.csv"):
            ok = int(x["outer"]) and int(x["breadth"])>=9 and 4*int(x["quarters"])>=3*int(x["total"])
            need(int(x["passed"])==int(ok), x)
            decisions[int(x["round"])].append(x)
        need(set(decisions)==set(ids) and sum(int(x["passed"]) for t in decisions.values() for x in t)==r["passed"],path)
        for row in description(folder,w,start,ids):
            n = row["round"]
            sig = tuple(book[k]["forecasts"][str(n)] for k in sorted(wanted))
            need(sig not in seen and all(re.fullmatch("[a-f0-9]{64}",v) for v in sig), n)
            seen.add(sig)
            cells = decisions[n]
            need(len(cells)==6 and {(x["branch"],int(x["h"])) for x in cells}==
                 {(b,h) for b in ["full","T2019"] for h in H}, n)
            wins = [("2016" if x["branch"]=="full" else "2018")+"/h"+x["h"] for x in cells if x["passed"]=="1"]
            row.update(status="Частичное прохождение" if wins else "Без прохождения",
                       limitation="Проверка DEV по двум годам и трём h", document=path+"/decision.csv",
                       verification=receipt,dev54=1,local_pass=" · ".join(wins) or "0/6")
            yield row
    need(len(seen)==1290 and before==299801,"DEV54")

def build():
    rows = [*historical(),*released()]
    need([r["round"] for r in rows]==list(range(1,2134)),"rounds")
    for r in rows:
        n = r["round"]
        if n == 843:
            continue
        need(r["mechanism"] and r["card"] and r["document"] and (r["implementation"] or n==829), n)
        need(1 <= r["line"] <= len(lines(r["card"])), n)
        proof = []
        for field in ("card","specification","implementation","document","verification"):
            for p in r.get(field,"").split(" · "):
                if not p:
                    continue
                proof.append(PATHS[p.removeprefix(ARCH)] if ":" in p else digest(p))
        r["evidence_sha256"] = sha256("".join(proof).encode()).hexdigest()
    need(len({(v["mechanism"],v.get("variant"),v.get("mechanism_id")) for v in rows})==2133,"duplicate description")
    return rows

def ranges(numbers):
    chunks = []
    for n in numbers:
        if not chunks or chunks[-1][1]+1 != n:
            chunks.append([n,n])
        chunks[-1][1] = n
    return ", ".join(str(a) if a==b else f"{a}–{b}" for a,b in chunks)

def report(rows):
    index = defaultdict(list)
    for r in rows:
        index[r["family"]].append(r)
    passed = [r for r in rows if r.get("local_pass") not in (None,"0/6")]
    need([(r["round"],r["local_pass"]) for r in passed]==[(n,"2016/h22") for n in (1445,1495,1520)],"local pass")
    need(sum(bool(r.get("dev54")) for r in rows)==1441 and sum(r.get("dev54",0) for r in rows)==4610,"books")
    header = """# Карта механизмов 1–2133

[Построчный реестр](history.csv) · [Математический разбор близких прецедентов](PRECEDENTS.md) · [Протокол](GATES.md)

**Ни один из 1 290 номеров 844–2133 не прошёл все шесть проверок DEV.** Единственные три частичных прохождения приходятся на h22 в 2016, это 1445, 1495 и 1520. Во всех трёх используется V838, сначала как добавка к 1281, затем при учёте разброса остальных источников. Это один связанный результат. Ранний архив собран при иных правилах. Принятая основная процедура H152_P22 не меняется.

## Где заканчивается сопоставимость

|Номера|Что подтверждено|
|---|---|
|1–590|579 номеров прежних протоколов, восемь диагностических границ (54, 57–59, 90–92, 501) и 123–125 с ошибкой валидации. Исправление 126–128, устойчивая оценка 129–131. Общая сетка 54 блоков для сравнения этой части не подтверждена.|
|591–842|151 номер с полными ведомостями, всего 3 320 наборов по 54 блока, включая контрольные и повторные. В остальных 101 номере 79 диагностик, 12 ограничений поддержки, восемь иных задач, проект источника 829 и технический отказ 830. Отсутствие общей ведомости не доказывает отсутствия каких-либо расчётов.|
|843|Исключён. Источники проекта не открывались.|
|844–2133|Одна серия из 40 и 25 серий по 50, всего 1 290 разных цепочек по 54 блока. Проверены идентификаторы, хеши выдач и 7 740 решений DEV. 192 дополнительных сравнения на перестановках в 884–933 не являются отдельными кандидатами.|

Отдельно учтены [749Б](../proverka/VERDIKT_749B.md) после численного отказа А и [764Б](../deep_764/ANALIZ.md) после коллизии обозначения XP. В 824 есть описательная ведомость, окончательный вердикт не приписан. После [ошибки 830](../deep_830/TECHNICAL_STOP_HORIZON.md) горизонт исправлен в 832. Всего у 1 441 номера есть полные ведомости DEV54, вместе 4 610 записей о наборах. Число независимых подтверждений из этого счёта не следует.

## Что важно для следующей гипотезы

- Перенос между горизонтами уже проверялся в 45–50, 93–95, 225–227 и 330–332. В 1034–1083 сравнивали выпуски одной цели в разном возрасте. При сопоставлении нового подхода стоит отдельно проверять, какие промежуточные метки входят в обучение и в какой день каждая становится доступна.
- Совместное оценивание 51 задачи в 581, обучение и контроли 764Б, две физические опоры 842 и иерархические реакции 1634–2133 дают разные способы разделять информацию между бумагами. Само объединение задач уже знакомо. Новизну надо показывать относительно этих вариантов на одинаковых входах.
- В 1634–2133 использованы 16 групп формул в десяти выпусках. [Группа 10](../waves_1634/BOUND10.md) не дала допустимых сочетаний по [границам](../waves_1634/ceiling10.csv), отдельного номера у неё нет. Сравнение 16 и 17 отделяет ранг бумаги по её прошлому от соседства на одном утре. Ни одно не подтверждает, что можно заранее распознать режим.

## Как искать

Одна строка соответствует номеру. Пути заданы от каталога gibrid. Поля card и line указывают карточку и строку, иногда общий заголовок. В ранних тройках mechanism задаёт общую идею, variant уточняет отдельный номер. В 844–883 variant хранит правило, в 884–1633 парное сравнение, в 1634–2133 координаты группы, источника и варианта. Сокращения определены в specification. Для разных h порядок в краткой записи 1, 5, 22. Столбец dev54 считает наборы, ноль означает отсутствие сопоставимой ведомости в данном реестре. Поле local_pass относится только к сопоставимому отбору с 844.

Поиск охватывает [прежнюю опись](../revision_883/rounds.csv), [механизмы](../g006/knowledge/MECHANISMS.csv), [резерв](../g006/reserve/inventory.csv), [первый аудит DEV](../waves_1634/selection/SEL.md) и исходные карточки. В implementation префикс перед двоеточием указывает снимок Git и путь от корня. До очистки 47ac0bcb4 исходники доступны в 7bb97c237. Для 327–332 взята точная версия 26a2d256d из описи резерва. Проверены все 1 053 записи её модулей. Для 2 131 номера найдены ссылки на код, исключения 829 и 843. Наличие ссылки не доказывает успешность запуска или независимость проверки.

В столбце evidence_sha256 свёрнуты в указанном порядке хеши файлов card, specification, implementation, document и verification, разделитель нескольких путей в одном поле — « · ». Пустой verification означает, что отдельная ссылка на проверку не внесена. Это указатель на сохранённые документы и сводки. Итоговые панели не открывались, исходные потери не пересчитывались.

Из этого каталога запустить `python3 -B -W error history.py` для побайтной сверки CSV и обзора. Нужна история Git с указанными снимками.

## Указатель семейств

До 843 семейства служат тематическими разделами для поиска. После 843 это группы выпусков либо заранее описанных формул. Ссылка ведёт к первой спецификации раздела.

|Номера|Число|Семейство|
|---|---:|---|"""
    out = [header]
    for name, group in index.items():
        path = group[0].get("specification")
        link = f"[{name}](../{path})" if path else name
        out.append(f"|{ranges([r['round'] for r in group])}|{len(group)}|{link}|")
    return "\n".join(out)+"\n"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    rows = build()
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=COLUMNS,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for f, text in [("history.csv",buf.getvalue()),("HISTORY.md",report(rows))]:
        dest = HERE/f
        if args.write:
            dest.write_bytes(text.encode())
        need(dest.read_bytes()==text.encode(),f)
    print("HISTORY 1–2133 verified, DEV 1441 rounds, 1290 signed releases, 7740 decisions")

if __name__ == "__main__":
    main()
