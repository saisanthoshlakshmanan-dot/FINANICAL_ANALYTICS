"""Reproducible historical banking-stock analytics. All returns internally in decimals."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student_t, f as f_dist
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance

BANKS = ['IOB', 'Bank of Baroda', 'PNB', 'Indian Bank']
N = 252

def wealth(r):
    return (1+r).cumprod()

def perf(r, rf=.06):
    """Annualized arithmetic mean, annualized sample volatility, historical tail risk."""
    r = pd.Series(r).dropna()
    w = wealth(r)
    dd = w / w.cummax().clip(lower=1) - 1
    v = r.std(ddof=1) * np.sqrt(N)
    a = r.mean() * N
    q = r.quantile(.05)
    return {'Cumulative return': w.iloc[-1]-1, 'Annual return': a, 'Volatility': v,
            'Sharpe': (a-rf)/v if v > 1e-12 else np.nan, 'Max drawdown': dd.min(),
            'VaR 95% (daily)': q, 'CVaR 95% (daily)': r[r<=q].mean()}

def portfolios(r, rf=.06, cap=1.0):
    mu = r.mean().to_numpy()*N
    cov = r.cov().to_numpy()*N
    x0 = np.ones(len(mu))/len(mu)
    bounds = [(0,cap)]*len(mu)
    eq = {'type':'eq','fun':lambda w:w.sum()-1}
    vol = lambda w: np.sqrt(max(w@cov@w,1e-16))
    def solve(fun, extra=()):
        out = minimize(fun,x0,method='SLSQP',bounds=bounds,
                       constraints=[eq,*extra],options={'ftol':1e-12,'maxiter':1000})
        if not out.success or abs(out.x.sum()-1)>1e-6:
            raise ValueError('Optimizer did not converge: '+out.message)
        return out.x
    minvar = solve(lambda w:w@cov@w)
    maxsh = solve(lambda w:-(w@mu-rf)/vol(w))
    weights = pd.DataFrame({'Equal weight':x0,'Minimum variance':minvar,
                           'Maximum Sharpe':maxsh},index=r.columns).T
    series = r @ weights.T
    metrics = pd.DataFrame({name:perf(series[name],rf) for name in series}).T
    # Maximum feasible return under the cap, then trace the efficient branch.
    maxret = solve(lambda w:-w@mu)
    targets = np.linspace(minvar@mu,maxret@mu,32)
    frontier=[]
    for t in targets:
        try:
            w = solve(lambda w:w@cov@w,({'type':'eq','fun':lambda w,t=t:w@mu-t},))
            frontier.append((vol(w),w@mu))
        except ValueError:
            continue
    return weights, metrics, series, pd.DataFrame(frontier,columns=['Volatility','Annual return'])

def ardl_design(r, target, p, orders, contemporaneous, holdback=None):
    """ARDL(p,q1,q2,q3), optionally excluding contemporaneous terms."""
    others = [b for b in BANKS if b!=target]
    X = pd.DataFrame({'Intercept':1.0}, index=r.index)
    for lag in range(1,p+1):
        X[f'{target} L{lag}'] = r[target].shift(lag)
    for bank,q in zip(others,orders):
        for lag in range(0 if contemporaneous else 1,q+1):
            X[f'{bank} L{lag}']=r[bank].shift(lag)
    d = pd.concat([r[target].rename('y'),X],axis=1)
    if holdback is not None:
        d=d.iloc[holdback:]
    d=d.dropna()
    return d.y, d.drop(columns='y')

def ardl_select(r,target,maxlag,contemporaneous):
    """Select lag orders by AIC on identical observations for fair comparison."""
    y,X=ardl_design(r,target,maxlag,[maxlag]*3,contemporaneous,holdback=maxlag)
    z=X.to_numpy(); yy=y.to_numpy(); gram=z.T@z; xy=z.T@yy; y2=yy@yy
    names=list(X.columns); peers=[b for b in BANKS if b!=target]; n=len(y)
    best=None
    for p in range(1,maxlag+1):
        for q in product(range(0 if contemporaneous else 1,maxlag+1),repeat=3):
            keep=['Intercept']+[f'{target} L{i}' for i in range(1,p+1)]
            keep += [f'{b} L{i}' for b,k in zip(peers,q) for i in range(0 if contemporaneous else 1,k+1)]
            idx=[names.index(k) for k in keep]
            g=gram[np.ix_(idx,idx)]; h=xy[idx]
            if np.linalg.matrix_rank(g)<len(idx): continue
            b=np.linalg.solve(g,h)
            sse=max(y2-b@h,1e-15)
            aic=n*(np.log(2*np.pi)+1+np.log(sse/n))+2*(len(idx)+1)
            if best is None or aic<best[0]: best=(aic,p,q)
    if best is None: raise ValueError('No full-rank ARDL model.')
    return best

def ardl_fit(r,target,p=2,orders=(1,1,1),contemporaneous=True, holdback=None):
    """OLS estimation of conditional ARDL with classical inference and joint peer F-test."""
    y,X=ardl_design(r,target,p,orders,contemporaneous,holdback)
    z=X.to_numpy(); yy=y.to_numpy(); n,k=z.shape
    beta,_,rank,_=np.linalg.lstsq(z,yy,rcond=None)
    if rank<k or n<=k: raise ValueError('Insufficient variation or observations for ARDL.')
    fitted=z@beta; resid=yy-fitted; sse=resid@resid
    se=np.sqrt(np.diag(np.linalg.inv(z.T@z))*sse/(n-k))
    tstat=beta/se
    coefs=pd.DataFrame({'Coefficient':beta,'Std error':se,'t':tstat,
                        'p-value':2*student_t.sf(np.abs(tstat),n-k)},index=X.columns)
    tot=((yy-yy.mean())**2).sum()
    r2=1-sse/tot
    restricted=X[['Intercept']+[f'{target} L{i}' for i in range(1,p+1)]].to_numpy()
    er=yy-restricted@np.linalg.lstsq(restricted,yy,rcond=None)[0]
    q=k-restricted.shape[1]
    f=max(0,((er@er-sse)/q)/(sse/(n-k)))
    aic=n*(np.log(2*np.pi)+1+np.log(sse/n))+2*(k+1)
    bic=n*(np.log(2*np.pi)+1+np.log(sse/n))+np.log(n)*(k+1)
    autoreg=coefs.loc[[f'{target} L{i}' for i in range(1,p+1)],'Coefficient']
    roots=np.roots(np.r_[-autoreg.to_numpy()[::-1],1.])
    stable=bool(np.all(np.abs(roots)>1.0000001))
    denominator=1-autoreg.sum()
    mult={b:coefs.loc[[i for i in coefs.index if i.startswith(b+' L')],'Coefficient'].sum()/denominator
          if stable and abs(denominator)>1e-8 else np.nan for b in BANKS if b!=target}
    return coefs, {'Observations':n,'R²':r2,'Adjusted R²':1-(1-r2)*(n-1)/(n-k),
                   'AIC':aic,'BIC':bic,'Peer F':f,'Peer p-value':f_dist.sf(f,q,n-k),'Stable':stable}, pd.DataFrame({'Actual':yy,'Fitted':fitted,'Residual':resid},index=y.index), pd.Series(mult,name='Return multiplier')

def lambda_fit(r,target,peer):
    """Two lag pairwise restricted vs unrestricted model, matching supplied lambda method."""
    d=pd.DataFrame({'y':r[target],'y1':r[target].shift(1),'y2':r[target].shift(2),
                    'x1':r[peer].shift(1),'x2':r[peer].shift(2)}).dropna()
    y=d.y.to_numpy()
    z=np.column_stack([np.ones(len(d)),d[['y1','x1','y2','x2']]])
    beta=np.linalg.lstsq(z,y,rcond=None)[0]; e=y-z@beta; sse=e@e; n=len(y); k=5
    zr=z[:,[0,1,3]]; er=y-zr@np.linalg.lstsq(zr,y,rcond=None)[0]
    f=max(0,((er@er-sse)/2)/(sse/(n-k)))
    g1,g2=beta[2],beta[4]; lam=g2/g1 if abs(g1)>1e-10 else np.nan
    return {'Peer':peer,'Gamma 1':g1,'Gamma 2':g2,'Lambda':lam,
            'Geometric mean lag':lam/(1-lam) if 0<lam<1 else np.nan,
            'Joint F':f,'p-value':f_dist.sf(f,2,n-k),'R²':1-sse/((y-y.mean())@(y-y.mean()))}

def trade(r, short=10,long=30,momentum=10,cost_bps=10,test_pct=.30,rf=.06):
    """Long or cash, signal at previous close, daily close-to-close return, one-way costs."""
    idx=wealth(r)
    signals={'SMA crossover':(idx.rolling(short).mean()>idx.rolling(long).mean()).astype(float),
             'Momentum':(idx.pct_change(momentum)>0).astype(float)}
    start=max(int(len(r)*(1-test_pct)),long+1,momentum+1)
    if start>=len(r)-10: raise ValueError('Not enough holdout rows; shorten lookbacks.')
    results={}; records=[]; positions={}
    for b in BANKS:
        results[(b,'Buy & hold')]=r[b].iloc[start:].copy()
        results[(b,'Buy & hold')].iloc[0]-=cost_bps/10000
        positions[(b,'Buy & hold')]=pd.Series(1.,index=r.index[start:])
        for name,s in signals.items():
            pos=s[b].shift(1).iloc[start:].fillna(0)
            turnover=pos.diff().abs(); turnover.iloc[0]=abs(pos.iloc[0])
            results[(b,name)]=pos*r[b].iloc[start:]-turnover*cost_bps/10000
            positions[(b,name)]=pos
        for name in ['Buy & hold',*signals]:
            rr=results[(b,name)]; pos=positions[(b,name)]; turn=pos.diff().abs().fillna(pos.iloc[0])
            records.append({'Bank':b,'Strategy':name,**perf(rr,rf),
                            'Trades':int(turn.sum()),'Exposure':pos.mean()})
    return pd.DataFrame(records),results,positions

def classification(r, test_pct=.30):
    """Predict r_t > 0 using information available only through close t-1."""
    X=pd.DataFrame(index=r.index)
    for b in BANKS:
        past=r[b].shift(1)
        for lag in (1,2,3): X[f'{b} return L{lag}']=r[b].shift(lag)
        X[f'{b} mean 5']=past.rolling(5).mean()
        X[f'{b} mean 20']=past.rolling(20).mean()
        X[f'{b} volatility 10']=past.rolling(10).std()
        X[f'{b} momentum 10']=(1+past).rolling(10).apply(np.prod,raw=True)-1
    X=X.dropna()
    split=int(len(X)*(1-test_pct)); train=X.iloc[:split]; test=X.iloc[split:]
    if len(train)<50 or len(test)<20: raise ValueError('Insufficient model train/test observations.')
    models={'Logistic regression':lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42)),
            'Decision tree':lambda:DecisionTreeClassifier(max_depth=4,min_samples_leaf=12,random_state=42),
            'Random forest':lambda:RandomForestClassifier(n_estimators=150,max_depth=6,min_samples_leaf=10,random_state=42,n_jobs=1)}
    output=[]; details={}
    for b in BANKS:
        y=(r[b].loc[X.index]>0).astype(int); yt=y.iloc[:split]; yv=y.iloc[split:]
        baseline=int(yt.mean()>=.5)
        base_acc=accuracy_score(yv,np.full(len(yv),baseline))
        for name,factory in models.items():
            m=factory(); m.fit(train,yt)
            pred=m.predict(test); prob=m.predict_proba(test)[:,list(m.classes_).index(1)]
            auc=roc_auc_score(yv,prob) if yv.nunique()==2 else np.nan
            cm=confusion_matrix(yv,pred,labels=[0,1])
            pi=permutation_importance(m,test,yv,n_repeats=3,random_state=42,scoring='balanced_accuracy',n_jobs=1)
            importance=pd.Series(pi.importances_mean,index=X.columns).sort_values(ascending=False)
            fpr,tpr,_=roc_curve(yv,prob) if yv.nunique()==2 else (np.array([]),np.array([]),None)
            output.append({'Bank':b,'Model':name,'Accuracy':accuracy_score(yv,pred),
                         'Balanced accuracy':balanced_accuracy_score(yv,pred),
                         'Precision':precision_score(yv,pred,zero_division=0),
                         'Recall':recall_score(yv,pred,zero_division=0),
                         'F1':f1_score(yv,pred,zero_division=0),'ROC-AUC':auc,
                         'Majority baseline':base_acc,'Train n':len(train),'Test n':len(test)})
            details[(b,name)]={'confusion':pd.DataFrame(cm,index=['Actual Down/flat','Actual Up'],columns=['Pred Down/flat','Pred Up']),
                  'importance':importance,'roc':pd.DataFrame({'FPR':fpr,'TPR':tpr}),
                  'prediction':pd.DataFrame({'Actual up':yv,'Predicted up':pred,'P(up)':prob},index=test.index)}
    return pd.DataFrame(output),details,train.index,test.index

def volatility_models(r, bank, window=20, decay=.94):
    """Historical realized, EWMA and fitted Gaussian GARCH(1,1) annualized vol.
    Use % returns for numerical conditioning. Fit on the selected historical sample.
    """
    s=r[bank].dropna()
    eps=(s-s.mean()).to_numpy()*100
    var0=max(float(np.var(eps,ddof=1)),1e-8)
    def variance(theta):
        omega,alpha,beta=theta
        h=np.empty(len(eps)); h[0]=var0
        for i in range(1,len(eps)):
            h[i]=omega+alpha*eps[i-1]**2+beta*h[i-1]
        return h
    def objective(theta):
        h=variance(theta)
        if np.any(h<=0): return 1e20
        return .5*np.sum(np.log(2*np.pi)+np.log(h)+eps**2/h)
    starts=[(.04*var0,.10,.86),(.08*var0,.12,.80),(.20*var0,.15,.65)]
    fits=[minimize(objective,x,method='SLSQP',
                   bounds=[(1e-9,var0*10),(0,.998),(0,.998)],
                   constraints=[{'type':'ineq','fun':lambda t:.999-t[1]-t[2]}],
                   options={'maxiter':600,'ftol':1e-9}) for x in starts]
    valid=[x for x in fits if x.success and x.x[1]+x.x[2]<1]
    if not valid: raise ValueError('GARCH optimization failed for these inputs.')
    best=min(valid,key=lambda x:x.fun); omega,alpha,beta=best.x; garch=variance(best.x)
    ewma=np.empty(len(eps)); ewma[0]=var0
    for i in range(1,len(eps)):
        ewma[i]=decay*ewma[i-1]+(1-decay)*eps[i-1]**2
    next_garch=omega+alpha*eps[-1]**2+beta*garch[-1]
    next_ewma=decay*ewma[-1]+(1-decay)*eps[-1]**2
    scale=np.sqrt(N)/100
    chart=pd.DataFrame({'Rolling realized':s.rolling(window).std()*np.sqrt(N),
                        'EWMA':np.sqrt(ewma)*scale,'GARCH(1,1)':np.sqrt(garch)*scale},index=s.index)
    return chart, {'Omega (%²)':omega,'Alpha':alpha,'Beta':beta,'Persistence':alpha+beta,
                   'EWMA next-day annualized volatility':np.sqrt(next_ewma)*scale,
                   'GARCH next-day annualized volatility':np.sqrt(next_garch)*scale,
                   'GARCH unconditional annualized volatility':np.sqrt(omega/(1-alpha-beta))*scale,
                   'Gaussian log likelihood':-best.fun}
