"""Observe an unchanged own replay call; do not inject any target labels."""
from datetime import timedelta
import math
import hashlib
import json
from bootstrap import Stop
import history_engine
from history_engine import NAMES
from old_interface import legacy_certificate_sha,observation
import assemble


def converted(row,name,branch,bounds,cut):
    if not (row['block_cut']<=row['s']<row['block_stop'] and row['block_cut']<=row['v']<row['block_stop']
            and row['s']<row['v']<cut and row['v']<row['received']<=cut):
        raise Stop('unmatured/foreign-block training row before NUM fit')
    if type(row['target_idx']) is not int or not math.isfinite(row['Y']) or row['Y']<0:
        raise Stop('invalid training target before NUM fit')
    if name=='IRAO' and row['v'].isoformat()=='2015-01-20':
        raise Stop('excluded training goal')
    match=[block for block,(cut,stop) in bounds.items()
           if cut==row['block_cut'].isoformat() and stop==row['block_stop'].isoformat()]
    if len(match)!=1:
        raise Stop('training source block identity differs')
    out={k:row[k] for k in ['B','X','Y','mu_old','errors','target_idx']}
    out.update(branch=branch,source_block=match[0],ticker=name,
        s=row['s'].isoformat(),v=row['v'].isoformat(),received=row['received'].isoformat())
    expr=row['market_expr']
    out['market']={c:(lambda ctx,channel=c,value=expr:value.evaluate(ctx)[channel]) for c in ['S','M','F']} if expr is not None else None
    return out


class ObservedReplay(history_engine.CausalReplay):
    def __init__(self,*args,numeric_sink,registry,scope,stop_after=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.numeric_sink=numeric_sink;self.registry=registry;self.scope=scope
        self.bounds={b:(c.isoformat(),s.isoformat()) for b,c,s in self.blocks}
        self.context=None
        self.stop_after=stop_after;self.resumed_checks=[]
        self.num_parameter_cache={};self.converted_cache={}

    def issue(self,query,block,cut,stop):
        self.context=(query,block,cut,stop)
        self.numeric_sink.begin(block,cut,stop)
        original=history_engine.issue_real
        def capture(b,x,mu,errors,expressions,loadings,ready):
            menu,certificates=original(b,x,mu,errors,expressions,loadings,ready)
            self.export_call(b,x,mu,errors,expressions,ready,menu,certificates)
            return menu,certificates
        history_engine.issue_real=capture
        try:
            return super().issue(query,block,cut,stop)
        finally:
            history_engine.issue_real=original

    def export_call(self,b,x,mu,errors,expressions,ready,menu,certificates):
        query,block,cut,stop=self.context
        previous=(query-timedelta(days=1)).isoformat()
        last=self.source.receipts[-1]
        if last[0][:10]!=previous or last[1][:10]!=query.isoformat():
            raise Stop('actual input receipt is not s-1 before query')
        requested={k for k in self.registry.certificates if k[:3]==(self.branch,block,query.isoformat())}
        if requested!={(self.branch,block,query.isoformat(),p) for p in certificates}:
            raise Stop('old certificate key set differs')
        if block in self.numeric_sink.resumed:
            for policy,certificate in certificates.items():
                key=(self.branch,block,query.isoformat(),policy)
                self.resumed_checks.extend(self.registry.certificate(key,legacy_certificate_sha(certificate)))
            self.registry.context(self.branch,block)
            return
        if cut not in self.converted_cache:
            rows={};selected={}
            for name in NAMES:
                rows[name]=tuple(converted(r,name,self.branch,self.bounds,cut) for r in self.fit_cache[cut][name])
                selected[name]=tuple(converted(r,name,self.branch,self.bounds,cut) for r in self.fit_cache[cut][name] if r['market_expr'] is not None)
            self.converted_cache[cut]=(rows,selected)
        rows,selected=self.converted_cache[cut]
        market=[None if expr is None else {c:(lambda ctx,channel=c,value=expr:value.evaluate(ctx)[channel]) for c in ['S','M','F']} for expr in expressions]
        frame=dict(verified_temporal_scope=self.scope,branch=self.branch,block=block,
            cut=cut.isoformat(),s=query.isoformat(),raw_source_cut=cut.isoformat(),source_cut=previous,
            block_bounds=self.bounds,names=NAMES,B=b,X=x,queries=[dict(B=b[i],X=x[i],errors=errors[i]) for i in range(17)],
            records=rows,loading_records=selected,errors=errors,market=market,
            parameter_cache=self.num_parameter_cache)
        values,refinements=assemble.refine(frame)
        daily=values['daily'][0]
        old=[]
        for i,name in enumerate(NAMES):
            old.append(dict(branch=self.branch,block=block,s=query.isoformat(),ticker=name,
                source_cut=cut.isoformat(),B=b[i].hex(),X=x[i].hex(),mu_old=mu[i].hex(),
                ready_D=ready['D'],ready_U=ready['U'],ready_S=ready['S'],
                pi={p:menu[p][i].hex() for p in menu}))
        observation(old,daily,cut.isoformat(),stop.isoformat())
        expected={(self.branch,block,query.isoformat(),p) for p in certificates}
        if expected!=requested:
            raise Stop('old certificate key set differs')
        for policy,certificate in certificates.items():
            key=(self.branch,block,query.isoformat(),policy)
            new_sha=legacy_certificate_sha(certificate)
            values.setdefault('provenance',[]).extend(self.registry.certificate(key,new_sha))
        values.setdefault('provenance',[]).extend(self.registry.context(self.branch,block))
        self.numeric_sink.put(values,refinements)

    def seal(self,block):
        if block in self.sealed:
            return
        super().seal(block)
        self.output.close_block(self.branch,block)
        records=self.registry.closed_streams(self.branch,block,self.output.directory)
        if block in self.numeric_sink.resumed:
            self.resumed_checks.extend(records)
        else:
            self.numeric_sink.put({'provenance':records},[])
        self.numeric_sink.finish(block)
        if block==self.stop_after:
            raise Stop('INJECTED_STOP_AFTER_SEALED_BLOCK')
