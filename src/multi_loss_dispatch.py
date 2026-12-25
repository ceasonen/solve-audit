"""Matched error recovery on the same forecasts, including validation-only score choice."""
from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parents[3]/'experiments/verification/cross'
scores=['Defect','Roughness','LUNO','Diagonal','KFAC','SNGP','Dropout','Ensemble']
cases=['darcyplus','pulse','vort64','phase64']
def evaluate(x,budget):
 n=x.shape[1]
 assert x.shape==(3,n,10) and np.isfinite(x).all()
 ids=np.argsort(-x[:,:,2:],axis=1,kind='stable')[:,:round(n*budget)]
 loss=x[:,:,None,:2]
 taken=np.take_along_axis(loss,ids[...,None],axis=1)
 return 100*taken.sum(1)/loss.sum(1)
def choose(a,b,k):
 i=np.argmax(a[:,:,k],axis=1)
 return b[np.arange(3),i],i
if __name__=='__main__':
 rng=np.random.default_rng(80631)
 lib=np.load(root/'library_scores.npz')
 result={}
 boot=np.random.default_rng(951273)
 with np.load(root/'case_scores.npz') as src:
  for task in cases:
   z=np.load(root/f'target_{task}.npz')
   v,x=z['valid'],z['test']
   for split in ('valid','test'):
    for i in range(3):
     w=src[f'{task}_{i}_luno_{split}']
     assert np.allclose(w,z[split][i][:,[0,6,4,5]],atol=3e-6)
     assert np.allclose(src[f'{task}_{i}_sngp_{split}'][:,1],z[split][i,:,7])
   for split,obs in (('valid',v),('test',x)):
    for i in range(3):
     obs[i,:,6]=lib[f'{task}_{i}_kfac_{split}']
     obs[i,:,7]=lib[f'{task}_{i}_edward_{split}'][:,1]
   result[task]={}
   for frac in [.05,.10,.20,.30,.40]:
    b=evaluate(x,frac)
    entry={key:b[:,j].mean(0).tolist() for j,key in enumerate(scores)}
    for labels in [8,16,32,len(v[0])]:
     vals=[]
     for _ in range(20 if labels!=len(v[0]) else 1):
      a=evaluate(v[:,rng.permutation(v.shape[1])[:labels]],max(frac,1/labels))
      vals.append([choose(a,b,k)[0] for k in [0,1]])
     entry[str(labels)]=np.mean(vals,(0,2)).tolist()
    result[task][str(frac)]=entry
    if frac==.2:
     gaps=[]
     for _ in range(40):
      ids=boot.integers(x.shape[1],size=(100,x.shape[1]))
      draws=x[:,ids]
      def captured(j):
       ix=np.argpartition(-draws[:,:,:,j],x.shape[1]//5-1,axis=2)[:,:,:x.shape[1]//5]
       loss=draws[:,:,:,:2]
       return (100*np.take_along_axis(loss,ix[:,:,:,None],axis=2).sum(2)/loss.sum(2)).mean(0)
      gaps.extend(captured(2)-captured(6))
     entry['paired_defect_minus_kfac']=np.vstack([np.subtract(entry['Defect'],entry['KFAC']),np.percentile(gaps,[2.5,97.5],axis=0)]).tolist()
     print(task,np.round(entry['paired_defect_minus_kfac'],2).T.tolist())
     print(task,' '.join(f'{k} {p:.2f}/{q:.2f}' for k,(p,q) in list(entry.items())[:8]))
     print('choice',len(v[0]),np.round(entry[str(len(v[0]))],2).tolist(),np.round(entry['32'],2).tolist())
 (root/'dispatch.json').write_text(json.dumps(result,indent=2))
