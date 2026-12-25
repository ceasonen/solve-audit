"""Read only the distributed records. Times are in milliseconds."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr
D=Path(__file__).resolve().parents[2]/'experiments/verification'
def capture(loss,score,k):
    order=np.argsort(-score,kind='stable')
    return loss[order[:k]].sum()/loss.sum()
def summarize(e,s,c,p=None):
    k=len(s)//5
    return [spearmanr(s,e).statistic,100*capture(e,s,k),100*capture((e>c).astype(float),s,k),
            100*capture(e if p is None else p,s,k)]
def darcy():
    d=np.load(D/'darcy.npz')
    for key in ['rough','head_full','head_diag','sub_full','sub_diag','field']:
        r=[]
        for i in range(3):
            get=lambda k,split='test':d[f'{i}_{split}__{k}'].astype(float)
            r.append(summarize(get('field'),get(key),np.quantile(get('field','calibration'),.9),get('flux')))
        yield key,np.array(r)
def flow(h):
    for key in ('gradient','persistence','defect','error'):
        r=[]
        for i in range(3):
            d=np.load(D/f'flow{i}_{h}.npz')
            r.append(summarize(d['error'][1000:],d[key][1000:],np.quantile(d['error'][:1000],.9)))
        yield key,np.array(r)
def well():
    for split in ['test','extension']:
        d=np.load(D/f'well_{split}.npz')
        y=d['error'].reshape(-1,30).astype(float)
        severe=(y>d['cutoff']).sum(1)
        yield split,[100*y.mean(),severe.sum(),max(0,severe.sum()-6*len(y)),np.maximum(0,severe-6).sum(),
                     100*np.sort(y.ravel())[-6*len(y):].sum()/y.sum(),100*np.sort(y)[:,-6:].sum()/y.sum()]
def live():
    rows=json.loads((D/'live.json').read_text())
    for key in ('fifo','roughness','cold'):
        yield key,np.array([r[2:] for r in rows if r[1]==key]).reshape(3,10,9,6)
def stream(paired=False):
    d=np.load(D/'stream.npz')
    rng=np.random.default_rng(2026120935)
    orders=[rng.permutation(512) for _ in range(24)]
    block=np.arange(4).repeat(128)
    mixed=[rng.permutation(block) for _ in orders]
    for key,score in [('residual',d['residual']),('random',rng.random(2048))]:
        for kind,arrivals in [('blocks',[block]*24),('mixed',mixed)]:
            rows=[]
            for order,bands in zip(orders,arrivals):
                idx=order+512*bands
                if paired and kind=='mixed':
                    # Same 512 geometry/contrast pairs as the block schedule.
                    pos=np.argsort(np.argsort(bands,kind='stable'),kind='stable')
                    idx=order[pos]+512*bands
                s=score[idx]
                t=np.quantile(np.lib.stride_tricks.sliding_window_view(s[:-1],64),.8,axis=1)
                want=np.r_[np.zeros(64,bool),s[64:]>(t if key=='residual' else .8)]
                x=d['curves'][idx]
                episode=[]
                for refill in [.25,.5,1.,2.,4.,8.]:
                    spent=bank=credit=gain=calls=0.
                    counts=np.zeros(4)
                    for i,row in enumerate(x):
                        bank=min(32.,bank+refill)
                        credit=min(10,credit+1)
                        if key=='residual':
                            fee=min(row[0],bank)
                            bank-=fee
                            spent+=fee
                            if fee<row[0]:continue
                        if want[i] and credit>=5 and bank>0:
                            credit-=5
                            counts[bands[i]]+=1
                            calls+=1
                            j=int((row[2::2]<=bank).sum())
                            charge=min(bank,row[-2])
                            gain+=row[1]-row[2*j+1]
                            bank-=charge
                            spent+=charge
                    assert spent<=512*refill+1e-8 and calls<=102
                    episode.append([spent/512,100*gain/x[:,1].sum(),calls,*counts])
                rows.append(episode)
            yield kind+'_'+key,np.mean(rows,axis=0)
def scale(e,s,ratio):
    # The same cap buys n/5 solves if scores are free. No negative call counts.
    k=max(0,len(e)//5-int(np.ceil(len(e)/ratio)))
    return 100*capture(e,s,k)
def ratios():
    d=np.load(D/'darcy.npz')
    r=np.array([5,10,20,50,100,1000,10000])
    for key in ['rough','sub_full','defect','persistence']:
        lines=[]
        for i in range(3):
            if key in ('rough','sub_full'):
                e,s=[d[f'{i}_test__'+a] for a in ['field',key]]
            else:
                v=np.load(D/f'flow{i}_1.npz')
                e,s=[v[a][1000:] for a in ['error',key]]
            lines.append([scale(e,s,t) for t in r])
        yield key,np.mean(lines,0)
if __name__=='__main__':
    for name,a in darcy():print(name,np.round(a.mean(0),4))
    for t in [1,2,4,8]:
        for name,a in flow(t):print(t,name,np.round(a.mean(0)[:3],4))
    for k,v in well():print(k,np.round(v,4))
    for k,v in live():print(k,'setup',np.median(v[...,1]),'300',v[:,:,2,3:5].mean((0,1)))
    for k,v in stream():
        print(k,np.round(np.interp([.5,1,1.5,2],v[:,0],v[:,1]),4),np.round([np.interp(2,v[:,0],p) for p in v.T[2:]],2))
    for k,v in ratios():print(k,np.round(v,3))
    for k,v in stream(paired=True):
        print("fixed cases",k,np.round(np.interp([.5,1,1.5,2],v[:,0],v[:,1]),4))
