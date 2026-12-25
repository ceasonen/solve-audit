"""New Darcy cohorts. Run with P pointing at physics experiments. See protocol.md."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr
import torch
from cross_basis_data import darcy_operator, sample_coefficient
from darcy_fno import DarcyFNO


def library():
    rng = np.random.default_rng(71021)
    mats = [np.eye(32)]
    for _ in range(256):
        q, r = np.linalg.qr(rng.normal(size=(32, 32)))
        mats.append(q * np.sign(r.diagonal()))
    return np.stack(mats)


def entropy(g, q):
    e = ((q @ g) * q).sum(-1).clamp_min(0).sqrt()
    p = ((e - e.quantile(.85, dim=1, keepdim=True)) / .2).sigmoid().clamp(1e-6,1-1e-6)
    return -(p*p.log() + (1-p)*torch.log1p(-p)).mean(-1)


def select(e, physical, scores):
    def ratio(s, y):
        keep = np.argsort(s, kind="stable")[:4 * len(e) // 5]
        return float(y[keep].mean() / y.mean())
    signs, metrics = [], []
    for s in scores:
        rho = float(spearmanr(s,e).statistic)
        sign = 1 if rho >= 0 else -1
        signs.append(sign)
        metrics.append([abs(rho), ratio(sign*s,e), ratio(sign*s,physical)])
    r, f, p = np.array(metrics).T
    allowed = (np.minimum.outer(r,r) >= .1) & (abs(np.subtract.outer(r,r)) <= .03)
    allowed &= (abs(np.subtract.outer(f,f)) <= .001)
    left, right = np.where(np.triu(allowed,1))
    if not len(left):
        raise ValueError('No eligible pair')
    j = np.argmax(abs(p[left]-p[right]))
    ids = sorted([int(left[j]),int(right[j])], key=lambda k:p[k])
    return dict(ids=ids, signs=[signs[i] for i in ids], stats=[metrics[i] for i in ids],
                count=len(left), cutoff=float(np.quantile(e,.9)))


def generate(models, n, seed, chosen=None):
    rng = np.random.default_rng(seed)
    rows = []
    grams = [[] for model in models]
    mats = torch.as_tensor(library(),device='cuda')
    max_drift = 0.
    rhs = np.ones(1024)
    for i in range(0,n,50):
        a = np.stack([sample_coefficient(rng)**.5 for j in range(50)])
        x = torch.from_numpy(np.log(a)[:,None]).float().cuda()
        outputs = []
        for k, model in enumerate(models):
            z = model.features(x)
            yh = model.readout(z)*model.envelope
            outputs.append(yh.cpu().numpy().reshape(50,-1).astype(float))
            h = z.flatten(2).double()
            g = h @ h.mT / 1024
            if chosen is None:
                grams[k].append(g)
            else:
                pair = []
                for j,sign in zip(chosen[k]['ids'],chosen[k]['signs']):
                    q = mats[j]
                    pair.append(sign * entropy(g,q))
                    w = model.readout.weight.flatten(1) @ q.float().T
                    v = torch.nn.functional.conv2d(torch.einsum('ij,bjhw->bihw',q.float(),z),
                                                   w[:,:,None,None],model.readout.bias)
                    max_drift = max(max_drift, float((v*model.envelope-yh).abs().max()))
                grams[k].append(torch.stack(pair,1))
        for j,coef in enumerate(a):
            A = darcy_operator(coef)
            t = perf_counter()
            ref = spsolve(A,rhs)
            ms = 1000*(perf_counter()-t)
            if np.linalg.norm(A@ref-rhs)>1e-8:
                raise ArithmeticError('reference residual')
            # h times flux density a*u/h gives a*u on each boundary face.
            def east(u):
                return (u.reshape(-1,32,32)[:,:,-1] @ coef[:,-1])
            def losses(u):
                return np.linalg.norm(u-ref,axis=1)/np.linalg.norm(ref), abs(east(u)/east(ref)-1)
            pred = np.stack([y[j] for y in outputs])
            e,p = losses(pred)
            for _ in range(2):
                pred += (2/3)*(rhs - (A@pred.T).T)/A.diagonal()
            ec,pc = losses(pred)
            rows.append([ms,*e,*p,*ec,*pc])
        if (i+50)%2500==0:
            print(seed,i+50)
    values = np.array(rows)
    record = {'ms':values[:,0]}
    for key,v in zip(['e','p','ec','pc'],np.split(values[:,1:],4,axis=1)):
        record[key] = v.T
    if chosen is None:
        decisions = []
        for k,gs in enumerate(grams):
            g = torch.cat(gs)
            scores = torch.stack([entropy(g,q) for q in mats]).cpu().numpy()
            decisions.append(select(record['e'][k],record['p'][k],scores))
            np.savez(f'cal_scores_{k}.npz',scores=scores,e=record['e'][k],p=record['p'][k])
        return decisions
    record['scores'] = np.stack([torch.cat(s).cpu().numpy() for s in grams])
    record['drift'] = np.array(max_drift)
    record['cutoffs'] = np.array([c['cutoff'] for c in chosen])
    return record


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    root = Path(os.environ['P'])/'evaluation_darcy'
    models = []
    for seed in range(3):
        model = DarcyFNO().cuda().eval()
        model.load_state_dict(torch.load(root/f'seed_{seed}/weights.pt',weights_only=True))
        models.append(model)
    selection = generate(models,5000,26121201)
    Path('outlet_selection.json').write_text(json.dumps(selection,indent=2))
    print(selection)
    result = generate(models,20000,26121202,selection)
    print('drift',result['drift'])
    np.savez('outlet_full.npz',**result)
