# Сверка сводок карты

G1 CHECK использовать только парные публикации через check().
G2 CHECK номера строк, группы, повторы, режимы, пересечения.
G3 CHECK центры, ограничения, заявляемая точность проверки.

Итог G1–3 PASS для доступных сводок [отчёта](../krugi/revision_map_report.md).
Самостоятельно проверены все 1922 связи, 416 первых описаний,
группы режимов, 17 строк операций и пересечений, отдельно отсутствие
ryad_signala на верхнем уровне. Подтверждена связь №1401 со строкой
1402, слотом 610 и первой записью №375. Списки логов, статусы
C1–129, восьмёрка первичного допуска и отдельные статусы экономической
проверки согласованы. Покрыты все 21214 ключей. Другой генератор
таблиц не использовался.

Предел проверки. Для вложенных полей доступна только отметка PRESENT.
Одинаковый видимый набор не доказывает тождество внутренних параметров.
Проверена сводка changed, не исходные байты описаний. Цитируемые из
ранних отчётов 341 расхождение чисел, 794 сравнения входов,
пояснения причин экономических отказов и детали старших гейтов
из этих двух карт не выводятся. Повторных расчётов не было.

Команда из корня ветки, ожидается PASS 1922 416 21214

```sh
cd docs/plany/diap/krugi
python3 - <<'PY'
from revision_joint_verify import check
from collections import Counter
pareto,M=check()
R=pareto["rows"]
reg=M["registry"]
first={}
counts=Counter()
visible={"S5":[], "S6":[]}
seen=set()
def cover(k):
    assert k in R and k not in seen
    seen.add(k)
assert len(reg)==1922
for i in sorted(reg,key=int):
    a=reg[i]
    key="r/"+str(a["record"])
    cover(key)
    e=R[key][3]
    s=a["strategy"]
    assert e[:5]==[str(a["krug"]),s,i,a["hash"],str(a["parent"] or "")]
    assert e[8:]==[str(a["empty"]),str(a["legacy_admit"])]
    assert not a["changed"] and not a["empty"]
    origin=first.setdefault((s,a["hash"]),int(i))
    assert origin==a["first"]
    assert a["parent"]==(None if int(i)==origin else origin)
    mode={"proboj":"BREAK","otskok":"BOUNCE"}[a["ops"]["rezhim"]]
    assert mode==a["class"]
    counts[s,mode,int(i)==origin]+=1
    if int(i)==origin:
        visible[s].append(set(a["ops"]))
assert len(first)==416
for s,expected in [("S5",[208,816,5,5]),("S6",[180,662,23,23])]:
    assert [counts[s,c,t] for c in ("BREAK","BOUNCE") for t in (True,False)]==expected
assert Counter((a["strategy"],a["legacy_admit"]) for a in reg.values())=={
    ("S5",0):103,("S5",1):931,("S6",0):120,("S6",1):768}
A,B,C,D,E,F,G="filtr_obem top_n vtoroe vhod_s vyhod_okno portfel otbor_bumag".split()
columns=[[A],[B],[C],[D],[E],[C,B],[C,D],[C,E],[B,C,D,E],[F],[F,A],[G],[F,G],
         ["vyhod_rost"],["vyhod_plyus"],["chast_vyhod"],["predel_ubytka_dnya_pct"],["ryad_signala"]]
for s,v in visible.items():
    expected={"S5":[111,14,6,8,2,0,0,0,0,38,38,14,2,6,6,0,0,0],
              "S6":[151,137,111,93,65,107,89,63,59,8,8,1,0,0,0,3,4,0]}
    assert [sum(set(c)<=z for z in v) for c in columns]==expected[s]
def ops(i):
    return reg[str(i)]["ops"]
assert reg["1401"]["record"]==1402 and reg["1401"]["parent"]==375
assert reg["1401"]["slot"]==610 and ops(1401)==ops(375)
assert {F,D}<=ops(1017).keys()
assert [ops(i)["razmer"] for i in [1559,1734]]==["FULL","PART"]
assert all(ops(i)[F]=="PRESENT" for i in [1559,1734])
assert {C,D}<=ops(355).keys() and ops(355)[B]==3
assert {B,C,D,E}<=ops(378).keys() and {B,C,D,E,F}<=ops(1027).keys()
logs=Counter()
for file,z in M["logs"].items():
    used=set()
    for lo,hi,kind in z["ranges"]:
        assert lo<=hi
        for line in range(lo,hi+1):
            assert line not in used
            used.add(line)
            k=f"p/{file}/{line}"
            logs[kind,k in R]+=1
            if kind=="BAD":
                assert file=="prosmotry_c68_S6.csv"
            if kind=="ROW" and z["round"] and 1<=z["round"]<100:
                cover(k)
assert logs=={("ROW",True):19147,("ROW",False):833,("BAD",False):2}
g=M["gaps"]
assert set(g)=={"C"+str(i) for i in range(1,130)}
assert Counter(v["status"] for v in g.values())==dict(UNKNOWN=12,INDEX_ONLY=91,LISTED=24,STRUCTURAL=2)
assert {i for i in range(1,130) if g["C"+str(i)]["status"]=="UNKNOWN"}=={1,2,3,4,5,6,46,62,122,123,127,129}
assert g["C108"]["status"]==g["C111"]["status"]=="STRUCTURAL"
centres=M["centres"]
for key,v in centres.items():
    cover(key)
    if ":S6-" in key:
        assert {"М","Б"}<=set(v["failed"])
    assert (v["technical"]=="REJECTED")==key.startswith("C109:")
assert Counter(v["economic"] for v in centres.values())==dict(UNKNOWN=120,FAIL=12,INCONCLUSIVE=9)
assert {k for k,v in centres.items() if not v["failed"]}=={
    "C117:S5-3","C118:S5-1","C124:S5-1","C124:S5-2","C126:S5-2","C126:S5-3","C128:S5-1","C128:S5-2"}
assert centres["C117:S5-3"]["later"]=="CORRELATION"
assert centres["C118:S5-1"]["later"]=="NEIGHBOUR"
assert set(R)-seen=={"C117:S5-3:q-1/10","C117:S5-3:q1/10","C118:S5-1:offset-1","C118:S5-1:offset1"}
assert len(R)==21214
print("PASS",len(reg),len(first),len(R))
PY
```
