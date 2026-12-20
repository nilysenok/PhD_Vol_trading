"""Saved matrix verification, service correspondence and contrasts common to Y0–Y4."""
import sys
import json
from ybase import ACTIVE,CANDIDATES,archive,HERE,BASE,S3,digest,demand,np,read
from universal3 import matrix,a,table,join,fmt,HALVES
import s3frac_audit


def read_book(n,attempt):
    folder = BASE/str(n)/attempt
    text = (folder/'journal.jsonl').read_text()
    events = list(map(json.loads,text.splitlines()))
    first,last = events[0],events[-1]
    require = a.require
    require(first['event']=='START' and last['event']=='COMPLETE','complete')
    require(first['attempt']==attempt and first['number']==n,'attempt')
    for name,pin in first['files'].items():
        path = HERE/name
        actual = (a.hashlib.sha256(b''.join(path.read_bytes().splitlines(keepends=True)[:24])).hexdigest()
                  if name=='../RESULTS.csv' else digest(path))
        require(actual==pin,name)
    body = (folder/'result.json').read_text()
    require(digest(folder/'result.json')==last['result'],'SHA result')
    data = json.loads(body)
    require(data['s4_unchanged'] and data['control_error']<=1.e-12,'baseline')
    require(digest(a.RUN/'s3-70/s4.parquet')==json.loads((S3/'INPUT70.json').read_text())['local']['s4'],'S4')
    require(set(data['candidates'])==set(CANDIDATES[n]),'search slots')
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    require(len(pins)==events[2]['count']==len(events)-4 and set(data['ledger'])==set(pins),'fields')
    dates = a.read_dates()
    valid = matrix.observations(dates)
    w,parts,stats = {},{},[]
    for k,pin in pins.items():
        path = folder/(k+'.npz')
        require(digest(path)==pin,k)
        inspect = s3frac_audit.inspect if n in (2,3) else matrix.inspect
        w[k],_ = inspect(path,k,data['ledger'][k],valid)
        with np.load(path) as z:
            if k in ('K0','K1'):
                with np.load(a.RUN/'evidence70/02'/(k+'.npz')) as ref:
                    for tag in ref.files:
                        np.testing.assert_array_equal(z[tag],ref[tag])
            for label in data['ledger'][k]:
                require(not ((z[label+'_fills']>0)&~z['rights']).any(),'purchase')
            a.equal(z['gross'],z['night']+z['intra']+z['payout'],k+' split')
            a.equal(z['gross']-z['fee'],a.net(w[k]['main']).mean(1),k+' daily')
            parts[k] = {tag:z[tag] for tag in ('night','intra','payout','fee')}
            row = data['ledger'][k]['main']
            stats.append([k,row['closed'],row['edge'],fmt(row['total_pp']),fmt(row['without_top_5_pp']),
                          int((~z['active']).sum()),int((z['gross']<z['fee']).sum()),
                          *[fmt(100*f.sum()) for f in parts[k].values()]])
    grids = table(['Книга','Закрыто','Край','Итог','Без 5%','Простой','Потери, дней',
                   'Разрывы','Внутри дня','Выплаты','Плата'],stats)
    return data,w,parts,dates,folder,grids,last['result'],{f'out{n}.json':body,f'log{n}.jsonl':text}


def contrast(folder,dates,pairs):
    proof = read()
    rows = []
    for k,old in pairs.items():
        number = int(old[:3]) if not old.startswith('76') else 76
        key = old[len(str(number)):]
        with np.load(folder/(k+'.npz')) as z,archive(number,key) as ref:
            for tag in ('main','entry','exit','both'):
                if tag+'_fills' not in z:
                    continue
                x = proof.get(old,{}).get(tag,{}).get('changes',{})
                def change(field):
                    ind = tag+'_'+field
                    count = int((z[ind]!=ref[ind]).sum())
                    if old not in ('108A1','108B1','108C1') and field in x:
                        demand(count==x[field],old+tag+field)
                    return count
                def net(o):
                    return a.PP*(o[tag+'_G']-o[tag+'_C'])[-len(dates):]
                delta = net(z)-net(ref)
                mask = a.rubrics(dates)
                field = 'weight' if tag+'_weight' in z else 'held'
                rows.append([k,old,tag,change('orders'),change('fills'),change(field),
                             *[round(delta[mask[h]].sum(),5) for h in HALVES],
                             round(abs(delta).sum(),5)])
    return table(['Y','Было','Срок','Заявки','Исполнения','Доли','До 2019','С 2019','Модуль'],rows)


def pair(w,dates,k,ref):
    b,c = w[k]['main'],w[ref]['main']
    net = a.net(b)-a.net(c)
    diff = (np.abs(net)>1.e-12)|(np.abs(b['P']-c['P'])>1.e-12)|(np.abs(b['C']-c['C'])>1.e-12)
    out = []
    for h in HALVES:
        mask = a.rubrics(dates)[h]
        months = np.unique(dates[mask][diff[mask].any(1)].astype('datetime64[M]')).size
        out.append([k,ref,h,months,diff[mask].any(0).sum(),round(a.PP*net[mask].sum(),5),
                    round(a.PP*(b['C'][mask]-c['C'][mask]).sum(),5)])
    return out


def compared(rows):
    return table(['Y','Пара','Часть','Месяцы','Имена','Чистая разность','Доплата'],rows)


def publish(n,files,report,proof):
    files.update({f'REPORT{n}.md':'\n\n'.join(report)+'\n',f'VERIFY{n}.md':'\n\n'.join(proof)+'\n'})
    for name,text in files.items():
        path = HERE/name
        if '--write' in sys.argv and not path.exists():
            with path.open('x') as out:
                out.write(text)
        demand(path.read_text().startswith(text) if name.startswith('REPORT') else path.read_text()==text,name)
    print(files[f'VERIFY{n}.md'])
