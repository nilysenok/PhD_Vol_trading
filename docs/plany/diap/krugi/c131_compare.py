"""C131 cross-role parity on decoded, already authenticated artifacts. No file I/O."""
from itertools import product
from numbers import Real, Integral

import numpy as np
import pandas as pd

P = 'REF118 BASE LEFT RIGHT OLD DAY T'.split()
Q = P[1:5]
ID = ['C131:'+p+'-S6' for p in ['CTRL']+P]
CTRL = ['original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw']
SYMBOLS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
R = ['R1','R2']
SCORES = set(('sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct ekspoziciya_pct '
              'sdelok_vhodov_v_god sharpe_den sharpe_ew_252 skos kurtosis n_dnej let vhodov '
              'dnej_v_pozicii bumag_s_vhodami years R1 R2 mera without_best5 removed_best5 deviations').split())
META = set(('policy_id offset policy_years input_arrays input_bar_inventory source_digest '
            'rate_view_id rate_view_proof rate_evidence_schema feature_version').split())
CONTROL = set(('potential_events transition_journal internal_rank best5_trade_convention '
               'inherited_auxiliary_from public_aux input_arrays rate_view_id rate_view_proof rate_evidence_schema').split())
CTRL_REASON = ['legacy_position_transition','transition']
AUX = ['decision_time','typical','vplus','minute']
ENRICHED = ('P R1 S1 R2 S2 atr obem_sr tr_bum_50 tr_bum_100 tr_bum_200 tr_rynok_50 '
            'tr_rynok_100 tr_rynok_200 vwap_den vwap_ned vwap_mes ind_izm').split()
TRADE = 'trade_id:ticker vhod vyhod storona ves cena_vhoda cena_vyhoda barov rezultat prichina'
MONEY = dict(positions='ticker bar:vremya den open high low close volume div zapret_div i_setki i_dnya position',
             dni='ticker den:net eksp vhody oborot komissiya',rate='date:rate',source_calendar='date:',
             trades=TRADE,best5_ranking=TRADE+' rank removed',best5_selected=TRADE+' rank removed deduction_day')
MONEY['best5_reduced_days'] = MONEY['dni']
for a,b in product(('base','adjusted'),('nominal','calendar')):
    MONEY[f'c105_rate_{a}_{b}'] = 'date:nominal_rate'

TRACE = dict(
    source_native='ticker bar:vremya den decision_time R3 A14 Vbar20 previous_day_close Wstd zone previous_zone cross_S5 cross_S6 source_ready',
    source_common='ticker den:A20 Q0 A20_defined Q0_defined',
    crossings='ticker bar direction:level typical weight ready volume_ok qualified',
    evening='ticker day:end_bar reason stats admitted',
    events='ticker source_id:strategy bar signal_start signal_time signal_date admission_ready Q0 L_star reason',
    decisions='ticker source_id:bar decision_time action selected reason',
    orders='ticker source_id:bar status open_bar',
    ledger='ticker bar:timestamp old_x x delta_x fee price source_id reason cap',
    day_hours='ticker at:bar d1 d2 d3 d4 m_mask b_mask ready discount anchor reason',
    flags='ticker source_id:route g free occupied sold spent active',
    edges='ticker source_id:own_status legacy_status exit_status')
ANALYSIS = dict(
    flow='p i at:source route g free occupied sold spent active prev_sell first own legacy entry exit cap end wait_signal wait_open gap delay held',
    loss='p r first:n',hours='r hour mask:reached ready discount anchor missing zero cold nonpositive',
    night='p i d:slice own ref result cause',pair='p i at:ft fp gt gp bt bp e side',
    member='p r side i d:at regime net',cell='p r side hour regime:n dates tickers total mean both',
    joint='p d:nu nv union_n sum_u sum_v',daily='p i d:buy route net fee exp rf x negatives inside sync',
    risk='p i:peak bottom dd positive negative sync moved',
    trade='p i d:route entry exit net fee rank removed k x1 x2',
    amount='p r route state:buys net fee k x',
    match='p i d:kind removed_t removed_p dk_common k_t_other k_p_other',
    delta='p r:dx dk common other_t other_p',
    gate='id test:lhs rhs diff oriented_diff op bound status reason')
FLOAT = set(('net fee eksp oborot komissiya rezultat R3 A14 Vbar20 previous_day_close Wstd '
             'A20 Q0 L_star level gap total mean sum_u sum_v exp rf x sync dd positive negative '
             'k x1 x2 dk_common k_t_other k_p_other dx dk common other_t other_p lhs rhs diff oriented_diff').split())
DATETIME = set('at prev_sell entry exit cap d buy peak bottom'.split())
FLAGS = set('g free occupied sold spent active ft fp gt gp bt bp e both inside moved removed removed_t removed_p'.split())
NUM = set(('wait_signal wait_open delay held n hour mask reached ready discount anchor missing zero cold '
           'nonpositive dates tickers nu nv union_n negatives rank buys').split())


def require(test,path):
    if not test:
        raise ValueError(path)


def inventory(obj,expected,path):
    require(isinstance(obj,dict),path)
    keys = set(expected)
    require(set(obj)==keys,f'{path}: keys {set(obj)^keys}')


def schema(spec):
    keys,rest = spec.split(':')
    return keys.split(),keys.split()+rest.split()


def signed(a,b,path,report):
    x,y = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    delta = np.abs(x-y)
    bad = (~np.isfinite(delta)) | (delta>2e-12) | (np.sign(x)!=np.sign(y))
    if bad.any():
        j = int(np.flatnonzero(bad)[0])
        raise ValueError(path(j) if callable(path) else path)
    report['max_abs'] = max(report['max_abs'],float(delta.max(initial=0.)))


def nested(a,b,path,report,exact=False):
    if isinstance(a,dict):
        inventory(b,a,path)
        for k in a:
            nested(a[k],b[k],f'{path}/{k}',report,exact)
    elif isinstance(a,(list,tuple,np.ndarray)):
        require(isinstance(b,(list,tuple,np.ndarray)) and len(a)==len(b),path)
        for i,(x,y) in enumerate(zip(a,b)):
            nested(x,y,f'{path}/{i}',report,exact)
    elif isinstance(a,(bool,np.bool_)) or isinstance(b,(bool,np.bool_)):
        require(isinstance(a,(bool,np.bool_)) and isinstance(b,(bool,np.bool_)) and a==b,path)
    elif isinstance(a,Real) and isinstance(b,Real):
        if pd.isna(a) or pd.isna(b):
            require(pd.isna(a) and pd.isna(b),path)
        elif exact or isinstance(a,Integral) or isinstance(b,Integral):
            require(a==b and np.isfinite(a) and np.isfinite(b),path)
        else:
            signed([a],[b],path,report)
    else:
        require(type(a)==type(b) and a==b,path)


def columns(frame,cols,path,ordered=False):
    require(isinstance(frame,pd.DataFrame) and frame.columns.is_unique,path)
    require(set(frame)==set(cols),f'{path}: columns {set(frame)^set(cols)}')
    if ordered:
        require(list(frame)==cols,path+'/column order')


def check_key(frame,keys,path,ordered):
    if not keys:
        return
    require(not frame[keys].isna().any().any(),path+'/null key')
    dup = frame.duplicated(keys)
    if dup.any():
        raise ValueError(f'{path}/duplicate {tuple(frame.loc[dup,keys].iloc[0])}')
    if ordered and len(frame):
        require(pd.MultiIndex.from_frame(frame[keys]).is_monotonic_increasing,path+'/row order')


def compare_table(a,b,keys,path,report,*,analysis=False,exact=False):
    require(len(a)==len(b),path+'/length')
    require(a.index.equals(b.index),path+'/index')
    if exact:
        for k in a:
            require(a[k].dtype==b[k].dtype,path+'/'+str(k)+'/dtype')
    for col in a:
        x,y = a[col],b[col]
        def label(j):
            return f'{path}/{col} {tuple(a[keys].iloc[j]) if keys else j}'
        if analysis:
            for series in (x,y):
                kind = str(series.dtype)
                expected = ('datetime64[ns]' if col in DATETIME else
                            'boolean' if col in ('removed_t','removed_p','both') else
                            'bool' if col in FLAGS else 'Int64' if col in ('held','wait_signal','wait_open','delay') else
                            'int64' if col in NUM else 'float64' if col in FLOAT or col=='bound' else 'string')
                require(kind==expected,f'{path}/{col} dtype {kind} expected {expected}')
                if col in ('d','buy','peak','bottom'):
                    require(series.dropna().dt.normalize().equals(series.dropna()),path+'/'+col+'/date')
        if not len(a):
            continue
        na,nb = x.isna().to_numpy(),y.isna().to_numpy()
        if not np.array_equal(na,nb):
            raise ValueError(label(int(np.flatnonzero(na!=nb)[0]))+'/NA')
        if not exact and col in FLOAT and not (col=='x' and not analysis):
            valid = np.flatnonzero(~na)
            signed(x.iloc[valid],y.iloc[valid],lambda j:label(valid[j]),report)
        elif not x.equals(y):
            if x.dtype==object or y.dtype==object:
                for j,(u,v) in enumerate(zip(x,y)):
                    if not na[j]:
                        nested(u,v,label(j),report,True)
            else:
                mismatch = (x!=y).fillna(False).to_numpy(dtype=bool)
                if mismatch.any():
                    raise ValueError(label(int(np.flatnonzero(mismatch)[0])))
                require(x.dtype.kind==y.dtype.kind,path+'/'+str(col)+'/type')
    report['tables'] += 1
    report['rows'] += len(a)


def control_meta(view,side,idx,path,report):
    meta = view['metadata']
    inventory(meta,CONTROL|({'book'} if side else {'input_bar_inventory','frame_summary'}),path)
    require(meta['potential_events']=='unavailable_public_E_API',path+'/potential_events')
    require(meta['inherited_auxiliary_from']==[None,CTRL[0],None,CTRL[2]][idx],path+'/parent')
    expected = 'E_public_child_trades_reference' if not idx else 'nonzero_position_series'
    require(meta['best5_trade_convention']==expected,path+'/convention')
    if side:
        require(meta['transition_journal']=='executed changes only' and meta['internal_rank']=='public auxiliary only'
                and meta['book']=='own independent day/trade/W5/reducers',path+'/legacy metadata')
    else:
        require(meta['transition_journal']=='executed position changes, not potential events' and
                meta['internal_rank']=='unavailable_public_E_API unless among saved public auxiliary tables',path+'/legacy metadata')
        t = view['tables']
        positions,days = t['positions'],t['dni']
        part = days[days.den.between('2015-01-01','2021-12-30')]
        right = {row.ticker:dict(timestamp=str(row.vremya),close=float(row.close),position=float(row.position))
                 for row in positions.groupby('ticker').tail(1).itertuples()}
        summary = meta['frame_summary']
        nested({k:summary[k] for k in ('sum_net','sum_fees','sum_exposure','n_dates')},
               dict(sum_net=float(part.net.sum()/17),sum_fees=float(part.komissiya.sum()/17),
                    sum_exposure=float(part.eksp.sum()/17),n_dates=int(part.den.nunique())),path+'/summary',report)
        nested(summary['right_mark'],right,path+'/right_mark',report,True)
        annual = meta['input_arrays']['annual_rate_schema']
        require(summary['rate_index_name']==annual['index_name'] and summary['rate_index_type']=='DatetimeIndex',path+'/rate_index')
        inv = {t:{k:item[k] for k in ('rows','time_sha256')} for t,item in meta['input_arrays']['frames'].items()}
        nested(meta['input_bar_inventory'],inv,path+'/inventory',report,True)


def normalized(frame,name,side,ctrl,tables,path):
    if name=='positions':
        require(set(frame.ticker)==set(SYMBOLS),path+'/ticker')
        if side:
            present = set(frame)&set(AUX)
            if present:
                require(present==set(AUX),path+'/auxiliary')
                expected = dict(decision_time=frame.vremya+pd.Timedelta(minutes=10),
                                typical=((frame.high+frame.low)+frame.close)/3.,vplus=np.maximum(frame.volume,0.),
                                minute=frame.vremya.dt.hour*60+frame.vremya.dt.minute)
                for k,v in expected.items():
                    require(frame[k].eq(v).all(),path+'/'+k)
                frame = frame.drop(columns=AUX)
    if not ctrl and name in TRACE and name not in ('source_native','source_common'):
        for col in frame:
            expected = ('datetime64[ns]' if col in 'day signal_start signal_time signal_date decision_time timestamp cap at d1 d2 d3 d4'.split()
                        else 'int64' if col in 'bar direction end_bar open_bar m_mask b_mask'.split()
                        else 'bool' if col in 'ready volume_ok qualified admitted admission_ready selected discount anchor g free occupied sold spent active'.split()
                        else 'float64' if col in 'level typical weight Q0 L_star old_x x delta_x fee price'.split() else 'object')
            require(str(frame[col].dtype)==expected,path+'/'+str(col)+'/dtype')
    if ctrl and name=='events':
        columns(frame,['ticker','signal_time'] if side else ['unavailable_public_E_API'],path,True)
        require(not len(frame),path+'/unavailable')
        return pd.DataFrame()
    if ctrl and name=='ledger':
        require(frame.reason.eq(CTRL_REASON[side]).all(),path+'/transition')
        frame = frame.assign(reason='executed')
    if ctrl and name=='source_calendar' and side:
        columns(frame,['date','cal','annual_rate'],path,True)
        expected = frame.date.diff().dt.days.fillna(1)
        require(frame.cal.eq(expected).all(),path+'/cal')
        annual = tables['rate'].set_index('date').rate.reindex(frame.date)
        require(np.array_equal(annual.to_numpy(),frame.annual_rate.to_numpy()),path+'/annual_rate')
        frame = frame[['date']]
    return frame


def views(author,independent):
    report = dict(status='PASS',callbacks=8,views=0,position_arrays=0,tables=0,rows=0,max_abs=0.)
    for obj in [author,independent]:
        inventory(obj,ID,'callbacks')
    for policy in ID:
        ctrl = policy==ID[0]
        names = CTRL if ctrl else ['primary']
        for obj in [author,independent]:
            inventory(obj[policy],names,policy)
        for idx,name in enumerate(names):
            label = policy+'/'+name
            a,b = author[policy][name],independent[policy][name]
            spec = dict(MONEY,**(dict(events=':',ledger='ticker bar:timestamp old_x x delta_x fee reason') if ctrl else TRACE))
            for side,v in enumerate((a,b)):
                inventory(v,['tables','metrics','metadata'],label)
                metrics = v['metrics']
                inventory(metrics,SCORES|({'primary_screen'} if policy==ID[-1] else set()),label+'/metrics')
                inventory(metrics['years'],map(str,range(2015,2022)),label+'/years')
                inventory(metrics['deviations'],'sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct'.split(),label+'/deviations')
                if policy==ID[-1]:
                    inventory(metrics['primary_screen'],'sharpe years measure drawdown without_best5'.split(),label+'/screen')
                    require(all(type(x) in (bool,np.bool_) for x in metrics['primary_screen'].values()),label+'/screen flag')
                if ctrl:
                    control_meta(v,side,idx,label,report)
                else:
                    meta = v['metadata']
                    inventory(meta,META,label+'/metadata')
                    require(meta['policy_id']==policy and meta['feature_version']=='C131:T-S6:1' and
                            type(meta['offset']) is int and meta['offset']==0,label+'/identity')
            nested(a['metrics'],b['metrics'],label+'/metrics',report)
            if ctrl:
                for k in CONTROL-{'internal_rank','transition_journal'}:
                    x,y = a['metadata'][k],b['metadata'][k]
                    if k=='public_aux' and ('aux_sekund' in x or 'aux_sekund' in y):
                        # E publishes elapsed perf_counter time, independently per role.
                        x,y = x.copy(),y.copy()
                        times = {}
                        for role,obj in [('author',x),('independent',y)]:
                            value = obj.pop('aux_sekund',None)
                            require(type(value) is float and np.isfinite(value) and value>=0,
                                    label+'/public_aux/aux_sekund/'+role)
                            times[role] = value
                        report.setdefault('aux_sekund',{})[label] = times
                    nested(x,y,label+'/'+k,report,True)
            else:
                nested(a['metadata'],b['metadata'],label+'/metadata',report,True)
            left,right = a['tables'],b['tables']
            required = set(spec)
            if ctrl:
                required.update(k for k in left if k=='aux' or k.startswith('aux_'))
            for tables in (left,right):
                inventory(tables,required,label+'/tables')
            for k in sorted(required):
                path = label+'/'+k
                x,y = [normalized(t[k],k,s,ctrl,t,path) for s,t in enumerate((left,right))]
                if k not in spec:
                    columns(y,list(x),path,True)
                    compare_table(x,y,[],path,report,exact=True)
                    continue
                keys,cols = schema(spec[k])
                if ctrl and name in CTRL[:3] and k=='positions' and set(ENRICHED).intersection(set(x)|set(y)):
                    cols += ENRICHED
                for f in (x,y):
                    columns(f,cols,path,k in TRACE and not ctrl)
                    check_key(f,keys,path,False)
                    if not ctrl and k in ('events','decisions','orders','ledger','crossings','evening'):
                        check_key(f,keys if k in ('evening','crossings') else ['ticker','bar'],path,True)
                    if k in ('best5_ranking','best5_selected'):
                        require(f['rank'].tolist()==list(range(1,1+len(f))),path+'/rank')
                    if k in ('day_hours','source_native','source_common') and not ctrl:
                        check_key(f,keys,path,True)
                if (policy==ID[1] and k=='day_hours') or (policy==ID[-2] and k in ('crossings','evening')):
                    require(not len(x),path+'/structural empty')
                compare_table(x,y,keys,path,report,exact=k=='positions')
            if not ctrl:
                for t in (left,right):
                    for k,base in [('flags','events'),('edges','orders'),('decisions','events')]:
                        require(t[k][['ticker','source_id']].equals(t[base][['ticker','source_id']]),label+'/'+k+'/order')
            report['views'] += 1
            report['position_arrays'] += 17
    return report


def gate_keys():
    groups = {'C131:PRIMARY:T-S6':'sharpe years mera dd w5','C131:TARGET:T-S6':'sharpe return dd days',
              'C131:FULL:T-S6':'x k'}
    for p,r in product(Q,R):
        groups[f'C131:PAIR:T-S6~{p}-S6:{r}'] = 'dates_U tickers_U dates_V tickers_V mean spread'
    for r in R:
        groups[f'C131:DAYLEG:DAY-S6:{r}'] = 'x k dates tickers'
        groups[f'C131:DAYLEG:T-S6:{r}'] = 'x k'
    for p in P[:5]:
        groups[f'C131:FULL:T-S6~{p}-S6'] = 'x k'+(' return days dd sync x_R1 x_R2' if p=='REF118' else '')
    return {(key,test) for key,value in groups.items() for test in value.split()}


def fixed_rows():
    lists = [*product(Q,R,['U','V']),*product(['DAY'],R,['D'])]
    return dict(gate=gate_keys(),delta=set(product(P[:-1],R+['R'])),risk=set(product(P,SYMBOLS)),
                amount=set(product(P,R+['R'],['DAY','NIGHT','ALL'],['CLOSED','OPEN','ALL'])),
                hours=set(product(R,range(11,17),range(-1,256))),
                loss=set(product(P[1:],R,'filter occupied_or_closed_day spent div expired pending filled not_ready no_discount hole'.split())),
                cell={(*key,h,regime) for key,h,regime in product(lists,[0,*range(11,17)],['ALL','-1','0','1','NA'])})


def gate_rule(key,test):
    if ':PRIMARY:' in key:
        return {'years':'GT','mera':'LE'}.get(test,'GE'),0.
    if ':TARGET:' in key or test.startswith(('dates','tickers')):
        return 'GE',0.
    if test in ('dd','sync'):
        return 'GE',-2e-12
    return 'GT',2e-12


def check_gate(frame,status):
    checks = []
    for row in frame.itertuples(index=False):
        name = f'{row.id}/{row.test}'
        op,bound = gate_rule(row.id,row.test)
        require(row.status in ('PASS','FAIL','INCONCLUSIVE') and row.op==op and row.bound==bound,name+'/op')
        require(row.reason in ('under_support','undefined','inequality','met'),name)
        if test_value := {'dates':20,'tickers':5}.get(row.test.split('_')[0]):
            require(row.rhs==test_value,name+'/support')
        if ':TARGET:' in row.id:
            require(row.rhs==dict(sharpe=2.06,days=61.4,dd=-4.7,**{'return':3.7})[row.test],name+'/target')
        undefined = pd.isna(row.lhs) or pd.isna(row.rhs)
        require(pd.isna(row.diff)==undefined and pd.isna(row.oriented_diff)==undefined,name+'/undefined')
        if undefined or row.reason=='under_support':
            require(row.status=='INCONCLUSIVE' and row.reason in ('under_support','undefined'),name+'/inconclusive')
        if not undefined:
            require(row.diff==row.lhs-row.rhs and row.oriented_diff==(-row.diff if row.op=='LE' else row.diff),
                    name+'/orientation')
            if row.reason!='under_support':
                ok = row.oriented_diff>row.bound if row.op=='GT' else row.oriented_diff>=row.bound
                require((row.status,row.reason)==(('PASS','met') if ok else ('FAIL','inequality')),name+'/predicate')
        if not row.id.startswith('C131:TARGET:'):
            checks.append(row.status)
    result = next(k for k in ('INCONCLUSIVE','FAIL','PASS') if k in checks)
    require(status==result,'analysis/status')


def analysis(author,independent):
    report = dict(status='PASS',analysis_status=author['status'],tables=0,rows=0,max_abs=0.)
    dense = fixed_rows()
    for obj in [author,independent]:
        inventory(obj,['schema','status','tables'],'analysis')
        require(obj['schema']=='C131.analysis.v1' and obj['status']==author['status'],'analysis/header')
        inventory(obj['tables'],ANALYSIS,'analysis/tables')
    for k,spec in ANALYSIS.items():
        keys,cols = schema(spec)
        frames = [obj['tables'][k] for obj in (author,independent)]
        for frame in frames:
            columns(frame,cols,k,True)
            check_key(frame,keys,k,True)
            if k in dense:
                diff = set(frame[keys].itertuples(index=False,name=None))^dense[k]
                if diff:
                    raise ValueError(f'{k}/inventory {next(iter(diff))}')
            if 'p' in keys:
                names = dict(night=Q+['T'],pair=Q,member=Q+['DAY'],joint=Q,match=P[:-1])
                require(frame.p.isin(names.get(k,P)).all(),k+'/p')
            if 'i' in keys:
                require(frame.i.isin(SYMBOLS).all(),k+'/i')
        compare_table(*frames,keys,k,report,analysis=True)
    for obj in [author,independent]:
        check_gate(obj['tables']['gate'],obj['status'])
    report['gates'] = len(dense['gate'])
    return report


def safe(fn,author,independent):
    try:
        return fn(author,independent)
    except (TypeError,KeyError,AttributeError,IndexError,OverflowError) as error:
        raise ValueError(f'{fn.__name__}: {error}') from error


def compare_views(author,independent):
    return safe(views,author,independent)


def compare_analysis(author,independent):
    return safe(analysis,author,independent)
