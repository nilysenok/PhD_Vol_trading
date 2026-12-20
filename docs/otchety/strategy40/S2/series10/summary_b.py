from .summary import review,pool,holm,archived,write,FOLDER,sha,csv,json,TEMP


def expanded(rows):
    starts={a['id']:a for a in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
            if a['state']=='START'}
    for i,r in enumerate(csv.DictReader((FOLDER/'RESULTS.csv').open())):
        n=i+418
        batch={v['key'][-1]:v for v in rows[i*3:i*3+3]}
        run=batch['A']['run']
        screen=starts[run]['prior']['screen']['id']
        source=FOLDER/f'OUTCOMES{n}.csv'
        plan=FOLDER/('VIEWS423b.csv' if n==423 else f'VIEWS{n}.csv')
        assert sha(plan)==starts[run]['code'][plan.name]
        assert sha(FOLDER/r['report'])==r['report_sha256'] and sha(source) in (FOLDER/r['report']).read_text()
        tests=json.loads((TEMP/run/'summary.json').read_text())['scenarios']['base']['tests']
        count=0
        plans,results=[list(csv.DictReader(f.open())) for f in (plan,source)]
        assert len(plans)==len(results)==starts[run]["views"]
        for seq,out in zip(plans,results):
            assert out['id']==seq['id'] and out['family']==seq['family']
            if seq['id'].startswith('S2.10.423.v1.screen.'):
                assert out['attempt']=='s423a' and out['joint_sign']=='incomplete'
                assert starts['s423a']['code']['VIEWS423.csv']==sha(FOLDER/'VIEWS423.csv')
            else:
                assert out['attempt']==dict(screen=screen,run=run)[seq['role']]
            a,b=out['before_2019'],out['since_2019']
            state='incomplete' if not (a and b) else 'positive' if min(float(a),float(b))>0 else 'failed'
            assert out['joint_sign']==state
            primary=seq['family']=='primary'
            if primary or seq['metric'].startswith('block'):
                key=seq['target'][0]
                length='21' if primary else seq['metric'][5:]
                t=tests[key]
                assert float(out['p_raw'])==t['blocks'][length]['p']
                assert float(out['p_upper'])==(float(out['p_raw']) if t['powered'] else 1.)
                if primary:
                    assert batch[key]['p']==float(out['p_upper'])
                    count+=1
            else:
                assert not out['p_raw'] and float(out['p_upper'])==1.
            yield out
        assert count==3


def write(rows,name,prev):
    col='p' if name=='CONCENTRATION' else 'p_upper'
    ps=[float(r[col]) for r in rows]
    m=len(prev)+len(rows)
    for row,v,h,p in zip(rows,holm(ps),holm(prev+ps)[len(prev):],ps):
        row.update(series=v,history=h,bonferroni=min(1.,m*p))
    with (FOLDER/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(name,len(rows),m,m/20001,min(ps),min(r['series'] for r in rows),min(r['history'] for r in rows))


if __name__=='__main__':
    rows=list(review())
    ext=list(expanded(rows))
    assert len({r['id'] for r in ext})==len(ext)
    prev=[p for k,p,h in pool()]+list(archived())
    assert len(prev)==1083
    write(rows,'CONCENTRATION',prev)
    write(ext,'EXTENDED',prev)
    from collections import Counter
    print(Counter(r['joint_sign'] for r in ext),sum(not r['p_raw'] for r in ext))
    for part in (rows,rows[-9:]):
        print(len(part),{key:sum(int(r[key]>0) for r in part) for key in ('powered','net','both','no3','no20','joint','late')})
