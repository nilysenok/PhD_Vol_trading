"""Evidence-format adapter, not predictor: OWN107 computational trace -> public X4."""
import hashlib
import json
import struct
from c107_independent_fit import predict_integer


def public_tree(model,rows):
    matrix=[row['bins4'] for row in rows];groups={}
    for stage,tree in enumerate(model['trees']):
        stack=[('',tree,list(range(len(matrix))))]
        while stack:
            path,node,indices=stack.pop();groups[(stage,path)]=indices
            if 'leaf' not in node:
                feature=node['feature'];boundary=node['boundary']
                if not isinstance(feature,int) or not 0<=feature<4:raise ValueError('public node feature must be X4')
                left=[i for i in indices if matrix[i][feature]<=boundary]
                right=[i for i in indices if matrix[i][feature]>boundary]
                stack.extend([(path+'R',node['right'],right),(path+'L',node['left'],left)])
    trace=[]
    for record in model['trace']:
        indices=groups[(record['stage'],record['path'])];n=len(indices)
        before=hashlib.sha256(struct.pack('<'+'i'*n,*indices)).hexdigest()
        if before!=record['membership_sha256'] or n!=record['count']:raise ValueError('computational membership differs')
        if record['sum']!=record['residual_sum']:raise ValueError('redundant sum alias differs')
        item={k:v for k,v in record.items() if k not in ('sum','membership','membership_sha256')}
        item['membership_sha256']=hashlib.sha256(struct.pack('<'+'q'*n,*indices)).hexdigest()
        trace.append(item)
    result={k:model[k] for k in ('f0','trees','n','stages','min_leaf')}
    result['trace']=trace
    result['train_predictions']=predict_integer(model,[row+[0,0,0,0] for row in matrix])
    return result


def computational_sha(model):
    return hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':')).encode()).hexdigest()
