# GATES — карточка круга 3 (`LESTNICA_KRUG3.md`), 04.12.2026

Закрыто 9 из 9. Команды запускаются из корня копии `PhD_Vol_trading_gl3v_harj`. Обучений и расчётов прогнозов не было; G3–G5 читают `features_all.parquet` только с фильтром `date ≤ 2025-12-31`. Последний прогон — 14:31 по `date`.

## G1 — формула 2.6 найдена и выписана дословно
CHECK: `python3 -c "import zipfile,re,sys;x=zipfile.ZipFile(sys.argv[1]).read('word/document.xml').decode();t=re.sub(r'<[^>]+>','',re.sub(r'</w:p>','\n',x)).split('\n');k=['βdln','пять переменных: текущую','переоцениваются ежегодно на расширяющемся','охватывает 2014-2015','целевой переменной ln(RV_(t+h))'];print(sum(any(s in l for l in t) for s in k),'из',len(k))" ~/.claude/jobs/fb9a18aa/tmp/g3/docx/d.docx; grep -c "ln(RVt+h)=α +βdln(RVtd) +βwln(RVtw) +βmln(RVtm)+γ'Jt +εt" docs/plany/harj/LESTNICA_KRUG3.md`
EXPECT: `5 из 5`, затем `1`
EVIDENCE: `5 из 5` / `1`. Ручная часть: источник — копия docx (sha256 18105eff…5f14c); оригинал в `~/Downloads` этой сессии не читается («Interrupted system call»).

## G2 — правило `diss`: якорь Y учится на датах ≤ 31.12.(Y−2)
CHECK: `sed -n 50,51p models_v2/gl3v/common/wf.py; sed -n 64p models_v2/gl3v/t1/engine.py`
EXPECT: `t_end = pd.Timestamp(year - 2, 12, 31)`, `date.dt.year < year - 1`, `rng_year - 2, 12, 31`
EVIDENCE: `t_end = pd.Timestamp(year - 2, 12, 31)` / `train = pr.index[date.dt.year < year - 1].to_numpy()` / `t_end = pd.Timestamp(rng_year - 2, 12, 31) if cfg["rule"] == "diss" …`

## G3 — пять столбцов скачков: J^ann = √(252J), лаги = shift(1, 5, 22); доля J = 0
CHECK: `python3 -c "import numpy as np,pandas as pd;df=pd.read_parquet('moex_volatility/data/features/features_all.parquet',columns=['date','ticker','jump','jump_annualized','jump_lag1','jump_lag5','jump_lag22'],filters=[('date','<=',pd.Timestamp('2025-12-31'))]).sort_values(['ticker','date']).reset_index(drop=True);g=df.groupby('ticker',sort=False);print(max(float((df[f'jump_lag{k}']-g['jump'].shift(k)).abs().max()) for k in (1,5,22)),float((df['jump_annualized']-np.sqrt(252*df['jump'])).abs().max()),round(float((df['jump']==0).mean()),4))"`
EXPECT: `0.0`, ≤ 1e-12, `0.1846`
EVIDENCE: `лаги max|разн| 0.0 Jann 8.881784197001252e-16 доля J=0 0.1846`

## G4 — скачок дня дефекта IRAO входит в jump_lag22 строки +22 (вне окна 22 строк круга 2)
CHECK: `python3 -c "import pandas as pd;df=pd.read_parquet('moex_volatility/data/features/features_all.parquet',columns=['date','ticker','jump','jump_lag22'],filters=[('ticker','==','IRAO'),('date','<=',pd.Timestamp('2015-03-31'))]);df['date']=pd.to_datetime(df['date']);df=df.sort_values('date').reset_index(drop=True);j=df.index[df.date=='2015-01-20'][0];print(round(df.loc[j,'jump'],4),df.loc[j+22,'date'].date(),round(df.loc[j+22,'jump_lag22'],4))"`
EXPECT: `21.2735 2015-02-19 21.2735`
EVIDENCE: `J дефекта 21.2735 строка+22 2015-02-19 lag22 21.2735`

## G5 — пары на бумагу: якорь 2017 (все окна) и окно 2 года якоря 2025
CHECK: `python3 -c "import pandas as pd;d=pd.read_parquet('moex_volatility/data/features/features_all.parquet',columns=['date','ticker'],filters=[('date','<=',pd.Timestamp('2025-12-31'))]).sort_values(['ticker','date']);d['date']=pd.to_datetime(d['date']);d['i']=d.groupby('ticker').cumcount();d=d[d.i>=21];e=d[d.date<='2015-12-31'].groupby('ticker').size();r=d[(d.date<='2023-12-31')&(d.date>'2021-12-31')].groupby('ticker').size();print(e.min(),e.max(),r.min(),r.max())"`
EXPECT: `355 373 486 488`
EVIDENCE: `якорь 2017 пар/бумагу 355 373 ; якорь 2025 окно 2 года 486 488`

## G6 — список ступеней: 13 кандидатов + контроль, id уникальны, просмотров full 39
CHECK: `python3 -c "import re;t=open('docs/plany/harj/LESTNICA_KRUG3.md').read();ids=re.findall(r'^\| (K3\.[A-Za-z0-9\-]+) \|',t,re.M);c=[i for i in ids if i!='K3.K0'];print(len(ids),len(c),3*len(c),len(set(ids))==len(ids))"`
EXPECT: `14 13 39 True`
EVIDENCE: `строк 14 кандидатов 13 просмотров 39 уникальны True`

## G7 — ссылки «файл:строка» карточки существуют
CHECK: `python3 -c "import re,os;t=open('docs/plany/harj/LESTNICA_KRUG3.md').read();P=['','docs/plany/harj/','docs/otchety/gl3v/','docs/otchety/gl3v/FIX/','docs/otchety/gl3v/MAT/','docs/otchety/gl3v/T1/C1/','docs/otchety/gl3v/T1/','models_v2/gl3v/'];b=n=0
for m in re.finditer(r'([\w/.\-]+\.(?:py|md|csv|json)):(\d+)(?:[-–](\d+))?',t):
  f,e=m.group(1),int(m.group(3) or m.group(2));n+=1;c=[p+f for p in P if os.path.isfile(p+f)];b+=(not c) or sum(1 for _ in open(c[0],errors='ignore'))<e
print(n,b)"`
EXPECT: `61 0`
EVIDENCE: `ссылок 61 битых 0`. Ручная часть: содержание строк сверено при чтении; совпадение имени файла в разных каталогах разрешается по списку P.

## G8 — до счёта: в реестре нет K3, рядов нет, записаны только два файла
CHECK: `grep -c '^reg,K3\.' docs/otchety/gl3v/REESTR.csv; ls data/regen/gl3v/HARJ/K3 2>&1 | head -1; git status --short docs/plany/harj/LESTNICA_KRUG3.md docs/plany/harj/GATES_KRUG3.md`
EXPECT: `0`; «No such file or directory»; две строки `??`
EVIDENCE: `0` / `ls: data/regen/gl3v/HARJ/K3: No such file or directory` / `?? docs/plany/harj/LESTNICA_KRUG3.md` (в момент проверки `GATES_KRUG3.md` ещё не был записан; после записи строк две).

## G9 — опорные числа ожиданий взяты из файлов
CHECK: `sed -n 957p docs/otchety/gl3v/FIX/FIX_h1.json; sed -n 933p docs/otchety/gl3v/FIX/FIX_h5.json; sed -n 803p docs/otchety/gl3v/FIX/FIX_h22.json; for l in 28 55 82; do sed -n ${l}p docs/otchety/gl3v/T1/C1/C1_DEV.md | cut -d'|' -f3,6; done`
EXPECT: 0.4204…, 0.7621…, 0.9136…; K5b 0.3490 / 0.4156 / 0.5472
EVIDENCE: `0.4204317171920505` / `0.7621176839961059` / `0.9136860544485499` / `K5b | 0.3490` / `K5b | 0.4156` / `K5b | 0.5472`

## Реестр
Закрыто 9 из 9 (G1, G7, G8 — с ручной частью, она названа). Ожидания М17 full в карточке — оценки и гейтом не проверяются.
