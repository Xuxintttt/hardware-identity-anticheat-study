"""Exact finite-population experiment. Standard library only, Python 3.10+.
No network, device interfaces, accounts or files containing real observations.
Run: python study.py [output_directory]
"""
from itertools import product
from collections import defaultdict
from functools import lru_cache
from math import isclose, log2
from pathlib import Path
from dataclasses import dataclass, replace
import sys
import csv

@dataclass(frozen=True)
class Setting:
    p_d: float=.06     # candidate-pair prior, not estimated from an actual system
    shared: float=.20
    transfer: float=.015
    y1: float=.12
    y0: float=.001
    copy: float=.95
    c_fn: float=100
    c_fp: float=400
    s: float=.90       # review sensitivity
    f: float=.015      # review false positive probability
    k: float=1
    scale: float=1
    costs: tuple=(.015,.04,.015)
    sizes: tuple=(16,32,16)  # illustrative incremental payload bytes
    times: tuple=(30,100,30) # illustrative aggregate service demand in microseconds
    quality: float=1

def bern(x,p):
    return p if x else 1-p

@lru_cache(None)
def population(cfg):
    # key = (shared context, same device, violation, behavior tier, A, B, C)
    # marginalize the latent operator identity U. No real identifiers.
    w=defaultdict(float)
    for g,d,u,y,a,b,c in product((0,1),repeat=7):
        q_u=(.10 if g else .90) if d else cfg.transfer
        p=bern(g,cfg.shared)*bern(d,cfg.p_d)*bern(u,q_u)*bern(y,cfg.y1 if u else cfg.y0)
        pa=.50+cfg.quality*((.85 if d else .10)-.50)
        pb=.50+cfg.quality*((.78 if d else .18)-.50)
        pc=cfg.copy*a+(1-cfg.copy)*pa
        p*=bern(a,pa)*bern(b,pb)*bern(c,pc)
        for z,pz in enumerate((.07,.33,.60) if y else (.95,.048,.002)):
            w[g,d,y,z,a,b,c]+=p*pz
    assert isclose(sum(w.values()),1,abs_tol=1e-12)
    return w

def risk(p,review,cfg):
    return (cfg.k+p*(1-cfg.s)*cfg.c_fn+(1-p)*cfg.f*cfg.c_fp
            if review else p*cfg.c_fn)

def make_policy(cfg,mode):
    w=population(cfg)
    @lru_cache(None)
    def posterior(z,obs):
        mass=pos=0.0
        for (g,d,y,t,*x),v in w.items():
            if t!=z or any(a!=-1 and a!=b for a,b in zip(obs,x)):continue
            mass+=v
            pos+=v*y
        return mass,(pos/mass if mass else 0.0)

    @lru_cache(None)
    def opt(z,obs):
        mass,p=posterior(z,obs)
        ans=(min(risk(p,False,cfg),risk(p,True,cfg)),-1)
        if mass==0:return ans
        for i in range(3):
            if obs[i]!=-1:continue
            test=cfg.costs[i]*cfg.scale
            for b in (0,1):
                nx=obs[:i]+(b,)+obs[i+1:]
                test+=posterior(z,nx)[0]/mass*opt(z,nx)[0]
            if test+1.e-11<ans[0]:ans=(test,i)
        return ans

    @lru_cache(None)
    def tiered(z):
        # Decide on one subset before seeing any group values. No second stage.
        out=(float('inf'),())
        for mask in range(8):
            subset=tuple(i for i in range(3) if mask & (1<<i))
            score=cfg.scale*sum(cfg.costs[i] for i in subset)
            for values in product((0,1),repeat=len(subset)):
                obs=[-1,-1,-1]
                for i,value in zip(subset,values):obs[i]=value
                mass,p=posterior(z,tuple(obs))
                score+=mass/posterior(z,(-1,-1,-1))[0]*min(risk(p,False,cfg),risk(p,True,cfg))
            if score+1.e-11<out[0]:out=(score,subset)
        return out[1]

    @lru_cache(None)
    def choose(d,z,x):
        obs=(-1,-1,-1)
        if mode in ('perfect_D','D_only'):
            mass=sum(v for (g,h,y,t,*_),v in w.items() if h==d and (mode=='D_only' or t==z))
            p=sum(v*y for (g,h,y,t,*_),v in w.items() if h==d and (mode=='D_only' or t==z))/mass
        else:
            if mode=='tiered':
                obs=tuple(x[i] if i in tiered(z) else -1 for i in range(3))
            elif mode=='sequential':
                for _ in range(3):
                    i=opt(z,obs)[1]
                    if i==-1:break
                    obs=obs[:i]+(x[i],)+obs[i+1:]
            else:
                which={'event':'','A':'A','B':'B','C':'C','AB':'AB','AC':'AC','BC':'BC','ABC':'ABC','indep':'ABC'}[mode]
                obs=tuple(v if name in which else -1 for name,v in zip('ABC',x))
            p=posterior(z,obs)[1]
        return tuple(i for i,j in enumerate(obs) if j!=-1),risk(p,True,cfg)<risk(p,False,cfg),p
    return choose

def div(a,b):
    return a/b if b else 'NA'

MODES=['event','A','B','C','AB','AC','BC','ABC','indep','sequential','perfect_D','D_only']
SCALE=100000
def evaluate(cfg,mode,design=None):
    # Evaluation always uses the true joint distribution, even for a miscalibrated rule.
    design=design or cfg
    used=replace(design,copy=0.) if mode=='indep' else design
    decide=make_policy(used,mode)
    totals=defaultdict(float)
    for (g,d,y,z,a,b,c),mass in population(cfg).items():
        if not mass:continue
        obs,r,p=decide(d,z,(a,b,c))
        amounts={'v':y,'review':r,'tp':y*r*cfg.s,'fp':(1-y)*r*cfg.f,
                 'fn':y*(1-r*cfg.s),'tests':len(obs),
                 'buy':bool(obs),'payload':sum(cfg.sizes[i] for i in obs),
                 'service_us':sum(cfg.times[i] for i in obs),
                 'acq':cfg.scale*sum(cfg.costs[i] for i in obs),
                 'brier':(p-y)**2,'bits':-log2(p if y else 1-p),
                 'g0':(1-g)*(1-y),'g1':g*(1-y),
                 'bad0':(1-g)*(1-y)*r*cfg.f,'bad1':g*(1-y)*r*cfg.f}
        for k,v in amounts.items():totals[k]+=mass*v
    t=totals
    gross=cfg.k*t['review']+cfg.c_fp*t['fp']+cfg.c_fn*t['fn']
    out={'mode':mode,'prior_y':t['v'],'review':SCALE*t['review'],
         'true_action':SCALE*t['tp'],'false_action':SCALE*t['fp'],
         'missed':SCALE*t['fn'],'precision':div(t['tp'],t['tp']+t['fp']),
         'recall':div(t['tp'],t['v']),'fpr':div(t['fp'],1-t['v']),
         'fpr_private_per100k':SCALE*div(t['bad0'],t['g0']),
         'fpr_shared_per100k':SCALE*div(t['bad1'],t['g1']),
         'any_observation':t['buy'],'observations':t['tests'],'payload_bytes':t['payload'],
         'service_us':t['service_us'],'brier':t['brier'],'bits':t['bits'],
         'acquisition_loss':SCALE*t['acq'],'decision_loss':SCALE*gross,
         'total_loss':SCALE*(gross+t['acq'])}
    assert isclose(t['fn']+t['tp'],t['v'],abs_tol=1e-12)
    assert isclose(t['g0']+t['g1']+t['v'],1.,abs_tol=1e-12)
    return out

def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as fo:
        w=csv.DictWriter(fo,list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:format(v,'.12g') if isinstance(v,float) else v for k,v in row.items()})

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    cfg=Setting()
    table={m:evaluate(cfg,m) for m in MODES}
    save(out/'base.csv',list(table.values()))
    for m,vals in table.items():
        print(m,' '.join(f'{vals[k]:.6g}' for k in ('prior_y','review','true_action','false_action','missed',
                            'precision','recall','fpr_private_per100k','fpr_shared_per100k',
                            'any_observation','payload_bytes','service_us','bits','decision_loss','total_loss')))
    rows=[]
    tier_rows=[]
    for field,vals in [('shared',[.01,.10,.20,.40,.60,.80,.95]),
                       ('copy',[0.,.5,.8,.9,.95,.99,1.]),
                       ('scale',[0.,.05,.1,.25,.5,1.,2.,5.,10.,20.]),
                       ('y0',[.0001,.0005,.001,.002,.005,.01,.02]),
                       ('c_fp',[50.,100.,200.,400.,800.,1600.,3200.]),
                       ('quality',[0.,.25,.50,.75,.90,1.])]:
        for value in vals:
            scenario=replace(cfg,**{field:value})
            results={m:evaluate(scenario,m) for m in MODES}
            tier=evaluate(scenario,'tiered')
            t_loss=tier['total_loss']
            d_loss=results['sequential']['total_loss']
            best=min(results[m]['total_loss'] for m in MODES[:8])
            assert d_loss<=t_loss+1.e-6 and t_loss<=best+1.e-6
            tier_rows.append({'parameter':field,'value':value,'best_fixed':best,
                              'sequential_loss':d_loss,'difference':t_loss-d_loss,**tier})
            for mode,r in results.items():
                rows.append({'parameter':field,'value':value,'design':'updated',**r})
                if field in ('shared','quality','y0','copy') and mode in ('event','ABC','sequential'):
                    rows.append({'parameter':field,'value':value,'design':'frozen',**evaluate(scenario,mode,cfg)})
            tol=1.e-6
            assert results['sequential']['total_loss']<=min(results[m]['total_loss'] for m in MODES if m not in ('perfect_D','D_only'))+tol
            assert results['perfect_D']['decision_loss']<=min(r['decision_loss'] for r in results.values())+tol
            assert results['ABC']['decision_loss']<=results['AB']['decision_loss']+tol
    save(out/'sensitivity.csv',rows)
    save(out/'tiered.csv',tier_rows)
    stress=[]
    # With the base prevalence and y1 held fixed, 1% would require negative y0.
    for shared in [.05,.1,.2,.4,.6,.8,.95]:
        pu=cfg.p_d*(.9-.8*shared)+(1-cfg.p_d)*cfg.transfer
        scenario=replace(cfg,shared=shared,y0=(table['event']['prior_y']-pu*cfg.y1)/(1-pu))
        assert 0 < scenario.y0 < cfg.y1
        for m in ['event','ABC','sequential','perfect_D']:
            for label,design in [('updated',scenario),('frozen',cfg)]:
                result=evaluate(scenario,m,design)
                assert abs(result['prior_y']-table['event']['prior_y'])<1.e-10
                stress.append({'shared':shared,'y0':scenario.y0,'design':label,**result})
    save(out/'fixed_prevalence.csv',stress)
    frontier=[]
    for price in (50,100,200,400,800,1600,3200):
        # Different design weights compared under ONE fixed cost accounting system.
        for m in MODES[:8]+['sequential']:
            frontier.append({'design_fp':price,**evaluate(cfg,m,replace(cfg,c_fp=price))})
    save(out/'common_cost.csv',frontier)
    assert abs(evaluate(replace(cfg,copy=1.),'ABC')['decision_loss']-table['AB']['decision_loss'])<1.e-6
    print('scenarios:',len(set((r['parameter'],r['value'])for r in rows)),'rows:',len(rows))
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data')
