"""Audit wrapper around the actual sealed FrozenLJ; no replacement learner."""
def fit_metadata(api,model,bank,cut,names):
    np,pd,old=api['np'],api['pd'],api['old'];arrays={}
    for h in old.H:
        a={};old.merged(bank.history16[h],'bank16',a);old.merged(bank.history19[h],'bank19',a)
        for label,history,heads in [('bank16',bank.history16[h],('XP','O','T0','R')),('bank19',bank.history19[h],('T0',))]:
            den=[];source=[]
            for entry in history:
                for s,i in zip(entry[0],entry[2]):
                    issued,_=bank.issues[h,str(s)];den.append([issued[k][0,i] for k in heads]);source.append(str(pd.Period(pd.Timestamp(s),freq='Q')))
            a[label+'_denominator']=np.asarray(den,float).reshape(-1,len(heads));a[label+'_sourceblock']=np.asarray(source,dtype='U8')
            a[label+'_denominator_sha256']=np.array(api['sha256'](np.ascontiguousarray(a[label+'_denominator'],dtype='<f8').tobytes()).hexdigest())
        _,r16,ready16=old.level.eligible(bank.history16[h],cut);_,r19,ready19=old.contrast.eligible(bank.history19[h],cut)
        old.export_fit('fit16',r16,ready16,a);old.export_fit('fit19',r19,ready19,a)
        a['state_parameters']=model.state.parameters.copy();ids=a['bank19_i'];count=np.bincount(ids,minlength=17)
        a['bank19_weight']=1./(17*count[ids]) if len(ids) else np.empty(0);arrays[h]=a
    return arrays

class CaptureFactory:
    def __init__(self,api,tag,year,names):
        self.api=api;self.tag=tag;self.year=year;self.names=names;self.metadata={};self.model=None
    def __call__(self,branch,prefix,bank,cut):
        if branch!=self.tag:raise ValueError('branch factory isolation')
        api=self.api;pd=api['pd']
        model=api['Model'](branch,prefix,bank,cut)
        if type(model) is not api['Model']:raise ValueError('actual sealed FrozenLJ required')
        block=str(pd.Period(pd.Timestamp(cut),freq='Q')) if pd.Timestamp(cut).year<self.year else str(self.year)
        self.metadata[block]=fit_metadata(api,model,bank,cut,self.names);self.model=model
        return model

class Exporter:
    def __init__(self,api,frame,tag,year,names,factory,emit):
        self.api=api;self.frame=frame;self.tag=tag;self.year=year;self.names=names;self.factory=factory;self.emit=emit
        self.current=None;self.packets={h:[] for h in (1,5,22)}
    def __call__(self,packet,phase):
        block=str(packet['originblock'].item())
        if self.current is not None and block!=self.current:self.finish()
        self.current=block;copy=dict(packet)
        copy['state_at_query']=self.factory.model.state.state[:,:,0].copy()[None,:,:]
        self.packets[int(packet['h'])].append(copy)
    def finish(self):
        if self.current is None:return
        api=self.api;np,pd,old=api['np'],api['pd'],api['old'];block=self.current
        period=pd.Period(block,freq='Q' if 'Q' in block else 'Y')
        scoped=self.frame[(self.frame.date>=period.start_time)&(self.frame.date<=period.end_time)]
        axis=np.sort(scoped.date.unique()).astype('datetime64[D]')
        for h,packets in self.packets.items():
            s=np.concatenate([p['s'] for p in packets]);use=np.isin(s,axis)
            a=dict(self.factory.metadata[block][h]);keys=('B','XP','O','R','T0','L_J','z16','z19','ready16','ready19','state_at_query')
            a.update({key:np.concatenate([p[key] for p in packets])[use] for key in keys})
            a.update(tag=np.array(self.tag),block=np.array(block),h=np.array(h),cut=np.array(np.datetime64(period.start_time,'D')),
                end=np.array(np.datetime64(period.end_time,'D')),names=np.array(self.names),s=s[use],availability_policy=np.array('DATED_DAILYBAR_REPLAY_V1'))
            panel=self.frame[self.frame.date<=period.end_time];y,v=old.p.labels(panel,a['s'],list(self.names),h)
            a.update(Y=y,v=v,mask16=old.trainer.trainmask(self.names,y,v)&a['ready16'],mask19=old.trainer.trainmask(self.names,y,v)&a['ready19'])
            self.emit(f'{self.tag}_{block}_{h}',a)
        self.packets={h:[] for h in (1,5,22)}
