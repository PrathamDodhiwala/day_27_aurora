import numpy as np
N=10
START=(9,0); GOAL=(0,9)
MOVES=[(-1,0),(0,1),(1,0),(0,-1)]
WALLS={(r,3) for r in range(2,9) if r!=5}|{(r,6) for r in range(1,8) if r!=3}|{(7,c) for c in range(7,10)}
def step(s,a):
    r,c=s; dr,dc=MOVES[a]; t=(r+dr,c+dc)
    if not (0<=t[0]<N and 0<=t[1]<N) or t in WALLS: return s,-3,False
    return t, (30 if t==GOAL else -1), t==GOAL

def train(episodes,alpha,gamma,epsilon,seed):
    rng=np.random.default_rng(seed); q=np.zeros((N,N,4)); history=[]
    for ep in range(episodes):
        s=START; total=0; done=False
        for i in range(250):
            a=int(rng.integers(4)) if rng.random()<max(.03,epsilon*(1-ep/episodes)) else int(rng.choice(np.flatnonzero(q[s]==q[s].max())))
            t,r,done=step(s,a); q[s][a]+=alpha*(r+(0 if done else gamma*q[t].max())-q[s][a]); total+=r; s=t
            if done: break
        history.append((ep+1,total,i+1,int(done)))
    return q,np.array(history)

def route(q):
    s=START; path=[s]
    for _ in range(100):
        t,_,done=step(s,int(q[s].argmax())); path.append(t)
        if done or t in path[:-1]: break
        s=t
    return path
