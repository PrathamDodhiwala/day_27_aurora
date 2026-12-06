import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from engine import *
st.set_page_config(page_title='AURORA | Navigation Lab',layout='wide',page_icon='🧭')
st.markdown('''<style>
.stApp{background:#0a101c} .block-container{max-width:1600px;padding:2rem 2.5rem} [data-testid="stSidebar"]{background:#101a2a} .eyebrow{color:#54e3d5;font-size:11px;letter-spacing:3px;font-weight:700}.brand{font-size:30px;font-weight:800;letter-spacing:-1px}.panel{border:1px solid #29394d;background:#101b2c;border-radius:12px;padding:18px;margin-bottom:12px}.big{font-size:36px;font-weight:750;color:#65e9db}.muted{color:#a8b9cd;font-size:12px} [data-testid="stMetric"]{background:#142034;border:1px solid #29394d;padding:14px;border-radius:10px} [data-testid="stRadio"] label{padding:7px 0} </style>''',unsafe_allow_html=True)
@st.cache_data
def run(e,a,g,x,s): return train(e,a,g,x,s)
with st.sidebar:
    st.markdown('<div class="brand">◈ AURORA</div><div class="eyebrow">AUTONOMOUS SYSTEMS / 027</div>',unsafe_allow_html=True)
    page=st.radio('Workspace',['Mission control','Policy atlas','Learning telemetry','Data & export'],label_visibility='collapsed')
    st.divider(); st.caption('TRAINING CONFIGURATION')
    e=st.slider('Episodes',100,3000,1200,100); a=st.slider('Learning rate',.05,.9,.3,.05); g=st.slider('Discount factor',.5,.99,.95,.01); x=st.slider('Initial exploration',.1,1.,.8,.05); seed=st.number_input('Seed',0,9999,42)
q,h=run(e,a,g,x,int(seed)); path=route(q); success=path[-1]==GOAL
frame=pd.DataFrame(h,columns=['episode','reward','steps','success']).astype({'episode':int,'steps':int,'success':int})
def figure():
    fig,ax=plt.subplots(figsize=(7,6),facecolor='#101b2c'); ax.set_facecolor('#101b2c'); ax.tick_params(colors='#a8b9cd');
    for sp in ax.spines.values(): sp.set_color('#29394d')
    return fig,ax
def show(fig):
    st.pyplot(fig,use_container_width=True); plt.close(fig)
def grid(policy=False,k=None):
    fig,ax=figure(); data=np.zeros((N,N));
    for w in WALLS: data[w]=1
    data[GOAL]=2; data[START]=3
    ax.imshow(data,cmap=ListedColormap(['#142238','#34465c','#c99a42','#197d82']),vmin=0,vmax=3)
    ax.set_xticks(np.arange(-.5,N,1),minor=True); ax.set_yticks(np.arange(-.5,N,1),minor=True); ax.grid(which='minor',color='#27394f',linewidth=.8); ax.set_xticks([]); ax.set_yticks([])
    if policy:
        for r in range(N):
            for c in range(N):
                if (r,c) not in WALLS and (r,c)!=GOAL and np.any(q[r,c]):
                    dr,dc=MOVES[q[r,c].argmax()]; ax.arrow(c,r,dc*.28,dr*.28,color='#65e9db',head_width=.15,length_includes_head=True)
    else:
        p=np.array(path[:k+1] if k is not None else path); ax.plot(p[:,1],p[:,0],color='#65e9db',lw=3,marker='o',ms=3); ax.scatter(p[-1,1],p[-1,0],s=160,c='#ffffff',edgecolors='#65e9db',zorder=5)
    ax.text(START[1],START[0]+.32,'S',color='white',ha='center',fontsize=9); ax.text(GOAL[1],GOAL[0]+.32,'G',color='white',ha='center',fontsize=9); fig.tight_layout(); return fig
st.markdown('<div class="eyebrow">REINFORCEMENT LEARNING / EXPERIMENT 027</div>',unsafe_allow_html=True)
st.title(page)
if page=='Mission control':
    left,right=st.columns([2.1,1],gap='large')
    with left:
        st.caption('01 / NAVIGATION VIEWPORT · 10 × 10 GRID'); k=st.slider('Replay route step',0,max(1,len(path)-1),len(path)-1); show(grid(k=k)); st.caption('Cyan: learned route · Gold: goal · Slate: obstacles · White: agent')
    with right:
        st.markdown(f'<div class="panel"><div class="eyebrow">MISSION RESULT</div><div class="big">{"GOAL REACHED" if success else "INCOMPLETE"}</div><div class="muted">Greedy policy evaluation from fixed start</div></div>',unsafe_allow_html=True)
        st.metric('Route moves',len(path)-1); st.metric('Last 100 training success',f'{frame.success.tail(100).mean():.0%}'); st.metric('Mean recent reward',f'{frame.reward.tail(100).mean():.1f}'); st.caption('Training success includes exploratory actions; route evaluation does not.')
elif page=='Policy atlas':
    l,r=st.columns(2)
    with l: st.subheader('Greedy action field'); show(grid(policy=True))
    with r:
        st.subheader('State value landscape'); fig,ax=figure(); values=q.max(axis=2).copy();
        for w in WALLS: values[w]=np.nan
        im=ax.imshow(values,cmap='viridis'); fig.colorbar(im,ax=ax).ax.tick_params(colors='white'); show(fig)
elif page=='Learning telemetry':
    for col,title in [('reward','Episode reward'),('steps','Episode length'),('success','Rolling success rate')]:
        st.subheader(title); fig,ax=figure(); ax.plot(frame.episode,frame[col].rolling(50,min_periods=1).mean(),color='#65e9db'); ax.grid(alpha=.15); show(fig)
else:
    st.dataframe(frame.tail(100),use_container_width=True); st.download_button('Download training history',frame.to_csv(index=False),'training.csv'); st.download_button('Download learned route',pd.DataFrame(path,columns=['row','column']).to_csv(index=False),'route.csv'); st.download_button('Download Q-table',pd.DataFrame(q.reshape(-1,4),columns=['up','right','down','left']).assign(row=np.repeat(np.arange(N),N),column=np.tile(np.arange(N),N)).to_csv(index=False),'q_table.csv')
st.caption('Educational fixed-grid simulation. Not a validated robotics navigation system.')
