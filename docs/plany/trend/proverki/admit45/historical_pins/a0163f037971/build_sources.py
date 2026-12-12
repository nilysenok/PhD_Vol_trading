"""Source-only namespace/parameter adaptation; no scientific imports."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
OLD=Path('/tmp/trend44_admit')
core=(OLD/'own44_core.py').read_text()
core=core.replace('def quality_states(mk,original):','def quality_states(mk,original,window=63,threshold=.75,overlap_window=None,overlap_threshold=None):')
core=core.replace('value=tail_values(db,t);out=', 'value=tail_values(db,t,window);ov=overlap_values(db,t,overlap_window) if overlap_window else None;out=')
core=core.replace('value[k]<=.75','value[k]<=threshold and (ov is None or (np.isfinite(ov[k]) and ov[k]<=overlap_threshold))')
core=core.replace('def monthly(mk,shadow):','def monthly(mk,shadow,wp_threshold=.50,top=3):')
core=core.replace('wpvalue>=.50','wpvalue>=wp_threshold').replace('][:3]','][:top]')
core=core.replace('def positions(mk):','def positions(mk,spec=(63,.75,None,None,.50,3)):')
core=core.replace('states,counts=quality_states(mk,original);choices,review=monthly(mk,shadow)', 'window,threshold,ow,oq,wp,top=spec\n    states,counts=quality_states(mk,original,window,threshold,ow,oq);choices,review=monthly(mk,shadow,wp,top)')
marker='def quality_states'
overlap='''def overlap_values(db,t,window):
    value=np.full(len(db.c),np.nan)
    if not (np.isfinite(db.h).all() and np.isfinite(db.l).all() and (db.l>0).all() and (db.h>=db.l).all()):
        raise ValueError('invalid independent OHLC')
    valid=same_units(t,db.days[:-1],db.days[1:])
    intersection=np.maximum(0,np.minimum(db.h[:-1],db.h[1:])-np.maximum(db.l[:-1],db.l[1:]))
    union=np.maximum(db.h[:-1],db.h[1:])-np.minimum(db.l[:-1],db.l[1:])
    ratio=np.ones(len(union));np.divide(intersection,union,out=ratio,where=union>0)
    ratio[~valid]=np.nan
    for k in range(window,len(db.c)):
        terms=ratio[k-window:k]
        if np.isfinite(terms).all():value[k]=float(np.mean(terms))
    return value


'''
core=core.replace(marker,overlap+marker)
(HERE/'own45_core.py').write_text(core)
metrics=(OLD/'own44_metrics.py').read_text().replace('own44_core','own45_core')
(HERE/'own45_metrics.py').write_text(metrics)
# Preserve independent old simulator, metrics and IO code separately.
for name in ['own44_core.py','own44_metrics.py','saved44.py','proverka44.py']:
 (HERE/('ancestor_'+name)).write_bytes((OLD/name).read_bytes())
saved=(OLD/'saved44.py').read_text().replace('own44_core','own45_core').replace('own44_metrics','own45_metrics')
saved=saved.replace("RUN=Path('/tmp/trend44_run')", "RUN=Path('/tmp/trend45_run')")
saved=saved.replace("SPEC={'G44A':((4,5),(63,126)),'G44B':((2,4),(50,75)),'G44C':((63,126),(50,75))}", "SPEC={'G45A':((42,84),(50,75)),'G45B':((50,60),(2,4)),'G45C':((10,20),(50,75))}")
a=saved.index('    token=',saved.index('def name('));z=saved.index('\n\n\ndef read_path',a)
saved=saved[:a]+'''    token=f'ltce{x}q{y}' if f=='G45A' else 'ltce63q75'+(f'+ove{x}q{y}' if f=='G45C' else '')
    stem=BASE[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    if f=='G45B':stem=stem.replace('wpa504p50top3wS50',f'wpa504p{x}top{y}wS50')
    return stem+suffix
'''+saved[z:]
saved=saved.replace("if len(wh)!=122 or wh.num.tolist()!=list(range(1,123)):raise ValueError('historical cap changed')", "if len(wh)!=124 or wh.num.tolist()!=list(range(1,125)):raise ValueError('current opening history changed')\n    wh=wh[wh.num<=123]\n    if len(wh)!=123:raise ValueError('historical cap123 changed')")
saved=saved.replace("'cap':122", "'cap':123")
saved=saved.replace('7b2d335a46792e3b5036f823840b871f495ef9df17ce32b811f405f8a1429b58','02051cfe16d869df72899f1eaccb4a48e02b1da6a94992131e9a9c8bf47aa2a6')
saved=saved.replace('df.krug==44','df.krug==45').replace('len(df)!=2577','len(df)!=2601').replace('range(2554,2578)','range(2578,2602)').replace('selection44.csv','selection45.csv').replace('control44.json','control45.json').replace('attempts44.jsonl','attempts45.jsonl')
saved=saved.replace("    if set(selected)!={'G44C'} or selected['G44C']['name']!=CANDIDATE:raise ValueError('independent selection differs from named candidate')", "    # Ordered reserves/none are returned; no guessed candidate is forced.")
saved=saved.replace("'registry_previous':2553,'registry_total':2577", "'registry_previous':2577,'registry_total':2601")
(HERE/'saved45.py').write_text(saved)
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
(HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('source files prepared only')
