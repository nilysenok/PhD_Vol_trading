"""Executed chronological own S chain plus technical NUM hooks; no E."""
from bootstrap import canonical,digest
from history_flow_opt import HistoricalFlow
from real import real,mean,g,log
from model import personal_scores,market_scores
from models import coarse,loading,training,prediction
from numeric import enclosure
from s_digest import expressions
from assemble import assemble

class NumericalFlow(HistoricalFlow):
    def __init__(self,source,branch,sink,tables):
        super().__init__(source,branch,sink);self.tables=tables;self.verified_dates=[];self.numeric_seen=set()
    def provenance(self,key,new,status='REPRODUCED'):
        key=tuple(key);old=self.sink.objects[key]
        assert key not in self.numeric_seen
        self.numeric_seen.add(key)
        if old is not None:assert new==old,('NUM_OLD_SHA_MISMATCH',key)
        row=dict(branch=key[0],block=key[1],key=list(key),old_sha256=old,
                 reproduced_sha256=new,status='UNSIGNED_COLD' if old is None else status,
                 source_inventory_binding=self.tables.inputs_sha)
        self.tables.write('provenance',row)
    def fit(self,block,cut,stop):
        self.tables.close();self.tables.start(self.branch,block,cut,stop)
        super().fit(block,cut,stop)
        if self.tables.skip:return
        self.num_fits={};outputs=[];all_loads={}
        eligible=[r for r in self.completed if r['tp']<cut and r['received']<=cut and r['block_stop']<=cut]
        eligible.sort(key=lambda r:(r['s'],r['ticker']))
        for ticker in self.names:
            selected=[r for r in eligible if r['ticker']==ticker]
            inputs=[dict(target=r['target_idx'],phi=r['phi'],q=real(r['Y'])/real(r['B'])) for r in selected]
            c,fit=coarse(inputs);self.num_fits[ticker]=fit
            new=expressions(fit['beta']+fit['center']+[fit['qbar']]) if fit else None
            self.provenance([self.branch,block,cut.isoformat(),ticker,'coarse_coefficients'],new)
            sources=[dict(target=r['target_idx'],Y=r['Y'],mu_old=r['mu_old'],**r['T']) for r in selected if r['T']['ready']]
            loads={};all_loads[ticker]={}
            for channel in ('S','M','F'):
                loads[channel],beta=loading(sources,channel);all_loads[ticker][channel]=beta
                self.tables.write('provenance',dict(branch=self.branch,block=block,
                    key=[self.branch,block,cut.isoformat(),ticker,'loading_'+channel],
                    old_sha256=None,reproduced_sha256=None,status='OLD_INDIVIDUAL_SIGNATURE_NOT_SAVED',
                    source_inventory_binding=self.tables.inputs_sha))
            outputs.append(dict(branch=self.branch,block=block,cut=cut.isoformat(),ticker=ticker,coarse=c,loadings=loads))
            for method in ('coarse','S','M','F'):
                group=selected if method=='coarse' else [r for r in selected if r['T']['ready']]
                records=[dict(branch=self.branch,source_block=r['block'],s=r['s'].isoformat(),
                    v=r['tp'].isoformat(),received=r['received'].isoformat(),ticker=ticker,target_idx=r['target_idx'],
                    block_cut=r['block_cut'].isoformat(),block_stop=r['block_stop'].isoformat(),valid=r['valid'],T_ready=r['T']['ready']) for r in group]
                t=training(records,cut.isoformat(),method!='coarse')
                t.update(branch=self.branch,block=block,cut=cut.isoformat(),ticker=ticker,model=method)
                self.tables.write('training',t)
        betaG=mean(all_loads[n]['S'] for n in self.names)
        for record in outputs:record['beta_G']=enclosure(betaG)
        self.model_records=outputs
    def issue(self,day):
        self.sink.daily=[]
        super().issue(day)
        readiness={k:self.sink.daily[0]['ready_'+k] for k in ('D','U','S')}
        self.verified_dates.append((day.isoformat(),readiness))
        if self.tables.skip:return
        for record in self.model_records:
            record.update(global_ready=readiness['S'],global_ready_at_s=day.isoformat())
            assert day.isoformat()==record['cut']
            self.tables.write('models',record)
        self.model_records=[]
        assert len(self.sink.daily)==17
        snapshots={}
        for records in self.pending.values():
            for r in records:
                if r['s']==day:snapshots[r['ticker']]=r
        assert set(snapshots)==set(self.names)
        B=[snapshots[n]['B'] for n in self.names];X=[snapshots[n]['X'] for n in self.names]
        mu=[snapshots[n]['mu_old'] for n in self.names]
        ready={k:self.sink.daily[0]['ready_'+k] for k in ('D','U','S')}
        assert all(all(row['ready_'+k]==ready[k] for k in ready) for row in self.sink.daily)
        ideals=[prediction(snapshots[n]['B'],snapshots[n]['phi'],self.num_fits[n]) for n in self.names]
        scores={}
        if ready['D']:
            personal=[]
            for n in self.names:
                archive=[r for r in self.archives[n] if r['received']<=day and r['tp']<day and r['valid']
                         and r['block_cut']<=r['s']<r['block_stop'] and r['block_cut']<=r['tp']<r['block_stop']]
                archive.sort(key=lambda r:(r['received'],r['target_idx'],r['block'],r['s']))
                personal.append(personal_scores([r['e_value'] for r in archive[-22:]]))
            for k in ('D','U','UP','UV'):scores[k]=[r[k] for r in personal]
            scores['C']=[(1+g((1/real(b)-1/real(x))*real(m)+log(real(b)/real(x))))/2 for b,x,m in zip(B,X,mu)]
            scores['DC']=scores['D'];scores['UC']=scores['U']
        if ready['S']:
            market=market_scores(B,X,[snapshots[n]['T'] for n in self.names],[self.loads[n] for n in self.names])
            assert market['ready']
            for k in ('S','SM','SF','SG'):scores[k]=market[k]
        block,cut,stop=__import__('history_flow_opt').block_at(day,self.branch)
        d,certs,geo,reproduced=assemble(self.branch,block,cut.isoformat(),day.isoformat(),self.names,
                B,X,mu,ideals,scores,ready,self.last_received.isoformat(),self.tables.proofs)
        for i,row in enumerate(self.sink.daily):
            assert row['ticker']==self.names[i] and row['B']==d['B'][i] and row['X']==d['X'][i] and row['mu_old']==d['mu_saved'][i]
            assert all(row['pi'][k]==v[i] for k,v in d['pi_saved'].items()),'saved RN64 changed'
        for (policy,purpose),value in reproduced.items():
            self.provenance([self.branch,block,day.isoformat(),policy,purpose],value)
        self.tables.write('daily',d)
        for c in certs:self.tables.write('certificates',c)
        self.tables.write('geometry',geo)
    def run(self,start,until):
        result=super().run(start,until)
        expected={k for k in self.sink.seen if k[0]+'_'+k[1] not in self.tables.resume}
        assert self.numeric_seen==expected,'numeric old-obligation coverage incomplete'
        self.tables.close();return result
