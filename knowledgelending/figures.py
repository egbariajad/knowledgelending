"""Draw the paper's figures from the saved results into report_figures/ (PNG, PDF and SVG).
Figs. 3, 4 and the limited-data figure (single column): theory_and_panel_transfer/outputs/data/panel_results.json.
Figs. 5a and 5b: agent_transfer/outputs/building_curves.csv."""
from pathlib import Path
import csv, json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
import numpy as np
ROOT=Path(__file__).resolve().parent
out=ROOT/'report_figures'
B='#1262BA'
O='#BC4B0F'
G='#007967'
S='#475565'
INK='#172636'
MUTED='#475665'
GRID='#DFE6ED'
ZERO='#647789'
FAINT='#A9BAC9'
mpl.rcParams.update({
    'font.family':'Arial','font.size':9.5, 'font.weight':'normal',
    'text.color':INK,'axes.labelcolor':INK,'axes.axisbelow':True,
    'xtick.color':MUTED, 'ytick.color':MUTED, 'axes.spines.top':False,
    'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,
    'xtick.major.pad':5.0,'ytick.major.pad':5.0,'xtick.major.size':0,'ytick.major.size':0,
    'axes.labelsize':10.5, 'axes.labelpad':6.5,'xtick.labelsize':9.2,'ytick.labelsize':9.2,
    'lines.solid_capstyle':'round','lines.dash_capstyle':'butt',
    'mathtext.fontset':'stixsans','mathtext.default':'it','pdf.fonttype':42,
    'svg.fonttype':'path','svg.hashsalt':'gain-over-f1','axes.unicode_minus':True,
    'savefig.facecolor':'white','figure.facecolor':'white',
})
def page(h,w):
    fig=plt.figure(figsize=(w/72,h/72),dpi=144)
    fig.tw,fig.th=w,h
    return fig
def layout(fig,l,b,r,t):
    return fig.add_axes([l/fig.tw,b/fig.th,(r-l)/fig.tw,(t-b)/fig.th])
def export(fig,stem,title):
    for fmt in ('png','pdf','svg'):
        p=out/fmt.upper()
        p.mkdir(exist_ok=True,parents=True)
        meta={'Title':title}
        if fmt=='pdf': meta['CreationDate']=None
        if fmt=='svg': meta['Date']=None
        fig.savefig(p/(stem+'.'+fmt),dpi=600,metadata=meta)
    plt.close(fig)
# Test R^2 gain over the old model after each search step: starting again, lent model raw and net, full refit
revs=[v['revision'] for v in json.loads((ROOT/'theory_and_panel_transfer/outputs/data/panel_results.json').read_text()).values() if v['revision']]
D=np.array([[[s-r['old_test_r2'] for s in r['searches'][k]] for r in revs] for k in ('starting_again','lent_raw','lent_net','full_refit')])
D[np.abs(D)<1e-13]=0
frac=D[:,:,-1]/D[3,:,-1]
raw,net=frac[1:3]
x=np.array([abs(r['overlap_training']) for r in revs])
# Agent gains by round: (a) family supplied: no record, record only, lent model; (b) blind choice: the same three
with open(ROOT/'agent_transfer/outputs/building_curves.csv') as f:
    curves=list(csv.DictReader(f))
A=np.array([[[[float(r[f'gain_{t}']) for t in range(7)] for r in curves if r['frame']==frame and r['arm']==arm]
             for arm in arms] for frame,arms in (('supplied',('none','model_info','model')),('chosen',('isolation','info_only','delayed')))])
SMALL={'xtick.labelsize':7.3,'ytick.labelsize':7.3,'xtick.major.pad':3.3,'ytick.major.pad':3.0}    # single-column figures
def fmt(x):
    return ('%+.3f'%x).replace('-','−')
def fig3():
    with mpl.rc_context(SMALL):
        f=page(166,234)
        a=layout(f,34,29,229,162)
        a.set(xlim=(-.009,.547),ylim=(.395,1.055),xticks=np.arange(0,.551,.1),yticks=np.arange(.4,1.01,.1))
        a.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f'{y:.1f}'))
        a.grid(axis='y',lw=.55,color=GRID)
        a.set_ylabel(r'Final gain ratio,  $\Delta R^2 \,/\, \Delta R^2_{\mathrm{refit}}$',fontsize=8.3,labelpad=3)
        a.set_xlabel(r'Absolute training correlation,  $|\mathrm{corr}(z, x_1)|$',fontsize=8.3,labelpad=3)
        a.axhline(1,color=ZERO,lw=.8,zorder=1)
        xx=np.linspace(0,.542,301)
        a.plot(xx,1-xx**2,color=S,ls=(0,(4,2.4)),lw=1.1,zorder=1.2)
        a.vlines(x,np.minimum(raw,net),np.maximum(raw,net),color=FAINT,lw=.8,zorder=1.6)
        a.scatter(x,raw,s=13,marker='v',facecolor=O,edgecolor='white',linewidth=.3,zorder=3)
        a.scatter(x,net,s=11,marker='s',facecolor=B,edgecolor='white',linewidth=.36,zorder=4)
        handles=[Line2D([],[],marker='s',color=B,ls='',ms=3.6),Line2D([],[],marker='v',color=O,ls='',ms=4.2),Line2D([],[],color=S,lw=1.1,ls=(0,(4,2.4)))]
        a.legend(handles,['Net form','Raw form',r'Linear prediction, $1-\rho^2$'],fontsize=7.0,loc='lower left',
                 bbox_to_anchor=(0,.03),frameon=False,handlelength=2.4,borderaxespad=.2,labelspacing=.35)
    export(f,'Figure_3_Overlap_single_column','Figure 3. Final gain relative to Full Refit across 32 datasets. Single column')
def yfmt(y,_):
    return ('0' if abs(y)<.0001 else f'{y:+.1f}').replace('-','−')
def style(a,n):
    a.set(xlim=(-.15 if n==8 else -.21,n+(.15 if n==8 else .21)),ylim=(-.65,.56),
          xticks=np.arange(n+1),yticks=np.arange(-.6,.41,.2))
    a.yaxis.set_major_formatter(FuncFormatter(yfmt))
    a.grid(axis='y',color=GRID,lw=.55)
    a.axhline(0,color=ZERO,lw=.95,zorder=1.4)
    a.text(.991,-.078,r'$F_1$ baseline',fontsize=7.1,ha='right',va='center',transform=a.get_yaxis_transform(),color=MUTED)
def draw(ax,xs,ys,k,key=False,scale=1):
    kw={'clip_on':not key,'transform':ax.transAxes if key else ax.transData}
    ind=[1] if key else None
    if not key and len(xs)==9:
        ind=[[0,1,2,3,4,5,7],[1,2,3,4,5,6,7,8],[0,1,3,6],[2,4,8]][k]
    if k==0:
        ax.plot(xs,ys,color=S,lw=1.6*scale,marker='o',ms=4.4*scale,mfc=S,mec='white',mew=.52*scale,markevery=ind,zorder=3.4,**kw)
    elif k==1:
        ax.plot(xs,ys,color=O,lw=1.54*scale,marker='v',ms=4.1*scale,mfc=O,mec='white',mew=.48*scale,markevery=ind,zorder=3.1,**kw)
    elif k==2:
        ax.plot(xs,ys,color=B,lw=1.5*scale,ls=(0,(5.8,2.7)),marker='s',ms=4.6*scale,mfc='white' if len(xs)==9 else 'none',mec=B,mew=1.05*scale,markevery=ind,zorder=4.1,**kw)
    elif k==3:
        ax.plot(xs,ys,color=G,lw=1.4*scale,ls=(0,(1.4,2.5)),marker='^',ms=5.8*scale,mfc=G,mec='white',mew=.4*scale,markevery=ind,zorder=3.0,**kw)
    elif k==4:
        ax.plot(xs,ys,color=O,lw=1.7*scale,marker='D',ms=4.0*scale,mfc=O,mec='white',mew=.42*scale,markevery=ind,zorder=3.15,**kw)
def fig4():
    with mpl.rc_context(SMALL):
        f=page(166,234)
        a=layout(f,34,29,229,162)
        style(a,8)
        a.set_ylabel(r'Mean test $\Delta R^2$ relative to $F_1$',fontsize=8.3,labelpad=3)
        a.set_xlabel('Search step',fontsize=8.3,labelpad=3)
        t=np.arange(9)
        m=D.mean(1)
        for k,y in enumerate(m):
            draw(a,t,y,k,scale=.7)
        for k,ix,mk,cl,sz in [(3,[2,4,8],'^',G,4.3),(0,[5,7],'o',S,3.4)]:
            a.plot(t[ix],m[k,ix],ls='none',marker=mk,ms=sz,mfc=cl,mew=.34,mec='white',zorder=5)
        a.annotate(fmt(m[0,0]),(0,m[0,0]),xytext=(6,-1.5),textcoords='offset points',va='center',fontsize=7.1,color=S)
        for j,(k,name) in enumerate([(0,'Starting again'),(1,'Lent model, raw form'),(2,'Lent model, net form'),(3,'Full refit')]):
            yy=.37-.075*j
            draw(a,[.47,.505,.54],[yy]*3,k,key=True,scale=.8)
            a.text(.565,yy,name,transform=a.transAxes,va='center',ha='left',size=7.0)
    export(f,'Figure_4_Search_single_column','Figure 4. Mean change in test R² over eight search steps in 32 datasets. Single column')
def fig5_split():
    # Fig. 5 as two single-column figures, (a) family supplied and (b) agent chooses, on the same y scale
    m=A.mean(2)
    for j,stem,title in [(0,'Figure_5a_Family_Supplied','Figure 5a. Mean change in test R² over six rounds, correct family supplied'),
                         (1,'Figure_5b_Agent_Chooses','Figure 5b. Mean change in test R² over six rounds, agent chooses the family')]:
        with mpl.rc_context(SMALL):
            f=page(166,234)
            a=layout(f,34,29,229,162)
            style(a,6)
            a.set_ylabel(r'Mean test $\Delta R^2$ relative to $F_1$',fontsize=8.3,labelpad=3)
            a.set_xlabel('Building round',fontsize=8.3,labelpad=3)
            t=np.arange(7)
            for k,y in enumerate(m[j]):
                draw(a,t,y,[0,4,2][k],scale=.7)
            a.plot([0],[m[j,0,0]],ls='none',marker='D',ms=3.9,mfc=O,mec='white',mew=.32,zorder=4.25)
            a.plot([0],[m[j,0,0]],ls='none',marker='o',ms=2.4,mfc=S,mec='white',mew=.36,zorder=4.3)
            a.annotate('Intercept',(0,m[j,0,0]),xytext=(4,1.5),textcoords='offset points',ha='left',va='center',color=MUTED,fontsize=7.1)
            a.text(.97,.37,'Round 6',transform=a.transAxes,ha='right',va='center',size=7.0,color=MUTED,weight='bold')
            for i,(k,name) in enumerate([(0,'No record'),(4,'Record only'),(2,'Lent model')]):
                yy=.29-.075*i
                draw(a,[.42,.455,.49],[yy]*3,k,key=True,scale=.8)
                a.text(.515,yy,name,transform=a.transAxes,va='center',ha='left',size=7.0)
                a.text(.97,yy,fmt(m[j,i,-1]),transform=a.transAxes,va='center',ha='right',size=7.0)
        export(f,stem,title)

def fig_limited():
    # Sec. 2.5.3: mean test R^2 over the 32 datasets against the number of new labelled rows (log scale)
    lim=[r['limited_data'] for r in revs]
    n=np.array([row['n'] for row in lim[0]])
    series=[('nine_term_refit','Starting again','#00a888','o','-'),
            ('lean_refit','Leaner refit','#d28e05','^',(0,(1.4,2.2))),
            ('net_old_rows','Net form (lent model)',B,'s',(0,(5,2.6)))]
    with mpl.rc_context(SMALL):
        f=page(166,234)
        a=layout(f,34,29,229,162)
        a.set_xscale('log')
        a.set(xlim=(20.5,1800),ylim=(.742,.894),xticks=n,yticks=np.arange(.75,.9,.05))
        a.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:,.0f}'))
        a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:.2f}'))
        a.grid(axis='y',color=GRID,lw=.55)
        a.set_xlabel('New labelled rows',fontsize=8.3,labelpad=3)
        a.set_ylabel(r'Mean test $R^2$',fontsize=8.3,labelpad=3)
        for key,name,col,mk,ls in series:
            y=np.array([np.mean([w[i][key] for w in lim]) for i in range(len(n))])
            a.plot(n,y,color=col,lw=1.25,ls=ls,marker=mk,ms=4.0,mfc=col,mec='white',mew=.45,label=name,zorder=3)
        a.legend(loc='lower right',bbox_to_anchor=(1,.05),fontsize=7.0,frameon=False,handlelength=2.4,borderaxespad=.2,labelspacing=.35)
    export(f,'Figure_Limited_Data','Mean test R2 by the number of new labelled rows, 32 datasets')

fig3(); fig4(); fig5_split(); fig_limited()
