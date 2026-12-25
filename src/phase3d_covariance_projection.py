"""Small fully linearized spectral operator on periodic 3-D Allen-Cahn."""
import torch as t, time, json, math, sys
smoke='--smoke' in sys.argv
D='cpu' if smoke else 'cuda'
N,A,V,B=(8,32,8,40) if smoke else (32,1024,128,1000)
t.set_num_threads(3)
t.set_default_dtype(t.float64)
t.manual_seed(261214070)
dims=(-3,-2,-1)
def F(x):return t.fft.rfftn(x,dim=dims)
def I(x):return t.fft.irfftn(x,s=(N,N,N),dim=dims)
k=t.fft.fftfreq(N,1/N,device=D)
q=k[:,None,None]**2+k[None,:,None]**2+k[None,None,:N//2+1]**2
L=.02*q
def ref(x,m):
 h=.2/m
 f=(-.5*h*L).exp()
 a=math.exp(-2*h)
 for _ in range(m):
  y=I(F(x)*f)
  x=I(f*F(y/(a+(1-a)*y.square()).sqrt()))
 return x
def energy(x):return (.5*x*I(L*F(x))+.25*(1-x.square()).square()).mean(dims)
def norm(x):return x.flatten(1).norm(dim=1)
def loss(x,y):return t.stack((norm(x-y)/norm(y),abs(energy(x)/energy(y)-1)),1)
bank=t.stack([(-s*L).exp() for s in [0,.07,.16,.30]])
def features(x):
 f=t.stack([F(x),F(x**3)],1)
 return I((f[:,:,None]*bank).flatten(1,2))
def dot(X,w):return (X*w[None,:,None,None,None]).sum(1)
def forward(X,w,jac=False):
 h=dot(X,w[:8])
 Y=features(h)
 u=dot(Y,w[8:])
 if not jac:return u
 a=(bank*w[8:12,None,None,None]).sum(0)
 b=(bank*w[12:,None,None,None]).sum(0)
 J=I(F(X)*a+F(3*h[:,None].square()*X)*b)
 return u,t.cat([J,Y],1).flatten(2)
def gram(w):
 H=t.zeros(16,16,device=D)
 g=t.zeros(16,device=D)
 for i in range(0,A,32):
  u,J=forward(X[i:i+32],w,True)
  H+=(J@J.mT).sum(0)
  g+=(J@(u-y[i:i+32]).reshape(len(u),-1,1)).sum(0).flatten()
 return H/(A*N**3),g/(A*N**3)
def mse(w):
 return sum((forward(X[i:i+32],w)-y[i:i+32]).square().sum() for i in range(0,A,32))/(A*N**3)
def train(seed):
 t.manual_seed(41214+seed)
 w=.03*t.randn(16,device=D)
 w[1]+=1;w[10]+=1
 lam=1e-4
 best=float('inf')
 for ep in range(3 if smoke else 24):
  H,g=gram(w)
  cand=w-t.linalg.solve(H+lam*eye,g)
  if mse(cand)<mse(w):
   w=cand
   lam=max(1e-10,lam/2)
  else:lam*=5
  val=loss(forward(X[A:A+V],w),y[A:A+V])[:,0].mean().item()
  if val<best:best,keep=val,w.clone()
 print('FIT',seed,best,flush=True)
 return keep
print('START',D,N,flush=True)
x=I(F(t.randn(A+V+B,N,N,N,device=D))*t.exp(-q/24))
x=t.tanh(x/x.square().mean(dims,keepdim=True).sqrt())
y=t.cat([ref(v,32) for v in x.split(64)])
fine=loss(y[:64],ref(x[:64],64)).max(0).values
print('CHECK',fine.tolist(),flush=True)
assert fine.max()<1e-4
X=t.cat([features(v) for v in x.split(64)])
eye=t.eye(16,device=D)
R=t.linalg.qr(t.randn_like(eye))[0]
weights=[train(j) for j in range(3)]
def predict(w):return t.cat([forward(z,w) for z in X[-B:].split(32)])
P=t.stack([predict(w) for w in weights])
base=x[-B:]
target=y[-B:]
coarse=ref(base,1)
print('COARSE',loss(coarse,target).mean(0).tolist(),flush=True)
results=[]
for i,w in enumerate(weights):
 u,J=forward(X[:2],w,True)
 v=t.randn_like(w)
 fd=(forward(X[:2],w+1e-6*v)-forward(X[:2],w-1e-6*v))/2e-6
 assert (fd.flatten(1)-(v@J)).abs().max()<1e-7
 H=gram(w)[0]+1e-6*eye
 G=[]
 for batch in X[-B:].split(32):
  _,J=forward(batch,w,True)
  G.append(J@J.mT/N**3)
 G=t.cat(G)
 def post(Q):
  p=Q@H@Q.T
  g=Q@G@Q.T
  return (g*t.linalg.inv(p)).sum((1,2)),(g.diagonal(dim1=1,dim2=2)/p.diag()).sum(1)
 full,diag=post(eye)
 rot,approx=post(R)
 assert t.allclose(full,rot,rtol=1e-7,atol=1e-9)
 scores=dict(full=full,diag=diag,rotated_diag=approx,spread=P.var(0).mean(dims),energy=energy(base),coarse_gap=norm(P[i]-coarse)/norm(P[i]))
 errors=loss(P[i],target)
 def mask(s):return s.argsort().argsort()>=B-B//5
 row={k:(100*errors[mask(s)].sum(0)/errors.sum(0)).tolist() for k,s in scores.items()}
 row['change']=[100*float((mask(a)!=mask(b)).double().mean()) for a,b in [(full,rot),(diag,approx)]]
 row['mean_error']=errors.mean(0).tolist()
 print('AC3',i,json.dumps(row),flush=True)
 results.append((w,errors,scores))
if not smoke:t.save(results,'phase3d.pt')
if not smoke:
 # Warm, device-resident, matched batches; scoring costs include network inference.
 def profile(b):
  a=base[:b]
  H=gram(weights[0])[0]+1e-6*eye
  inv=t.linalg.inv(H)
  def score():
   u,J=forward(features(a),weights[0],True)
   return u,((J@J.mT)*inv).sum((1,2))
  def ensemble():
   bank=features(a)
   return t.stack([forward(bank,w) for w in weights]).var(0).mean(dims)
  for name,fn in [('net',lambda:forward(features(a),weights[0])),('posterior',score),('spread',ensemble),('coarse',lambda:ref(a,1)),('reference',lambda:ref(a,32))]:
   samples=[]
   for rep in range(23):
    t.cuda.synchronize()
    start=time.perf_counter()
    out=fn()
    t.cuda.synchronize()
    if rep>=3:samples.append(1e3*(time.perf_counter()-start))
   print('ACMS',b,name,json.dumps(t.tensor(samples).quantile(t.tensor([.1,.5,.9])).tolist()),flush=True)
 for b in [1,32]:profile(b)
