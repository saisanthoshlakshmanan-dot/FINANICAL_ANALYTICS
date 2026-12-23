"""BankQuant – single-file Streamlit app. All models and data functions embedded."""
from types import SimpleNamespace

# === Analytics ===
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

a = SimpleNamespace(BANKS=BANKS, ardl_fit=ardl_fit, ardl_select=ardl_select, classification=classification, lambda_fit=lambda_fit, perf=perf, portfolios=portfolios, trade=trade, volatility_models=volatility_models, wealth=wealth)

# === Data loading ===
"""Historical market data retrieval; no keys or private data committed to GitHub."""
import io
import numpy as np
import pandas as pd

BANKS = ['IOB', 'Bank of Baroda', 'PNB', 'Indian Bank']
TICKERS = dict(zip(BANKS, ['IOB.NS', 'BANKBARODA.NS', 'PNB.NS', 'INDIANB.NS']))

def validate_returns(r):
    r = r.copy()
    r.index = pd.DatetimeIndex(pd.to_datetime(r.index, errors='raise')).tz_localize(None).normalize()
    if r.index.duplicated().any():
        raise ValueError('Duplicate dates in daily data.')
    missing = set(BANKS) - set(r.columns)
    if missing:
        raise ValueError('Missing bank columns: ' + ', '.join(sorted(missing)))
    r = r[BANKS].apply(pd.to_numeric, errors='raise').sort_index()
    if not np.isfinite(r.to_numpy()).all() or (r <= -1).any().any():
        raise ValueError('Returns must be finite and greater than -100%.')
    if len(r) < 100:
        raise ValueError('Please select at least 100 common trading observations.')
    return r

def from_upload(contents, filename, period, units='Percentage points'):
    """Read original Lambda workbook's Returns tabs or CSV with matching bank columns."""
    buffer = io.BytesIO(contents)
    if filename.lower().endswith('.xlsx'):
        sheet = 'Returns_1_Year' if period == '1 Year' else 'Returns_5_Years'
        book = pd.ExcelFile(buffer, engine='openpyxl')
        if sheet not in book.sheet_names:
            if len(book.sheet_names) == 1:
                sheet = book.sheet_names[0]
            else:
                raise ValueError(f'Workbook needs a sheet called {sheet}, or one sheet with Date + four bank columns.')
        df = book.parse(sheet)
    else:
        df = pd.read_csv(buffer)
    df.columns = df.columns.astype(str).str.strip()
    if 'Date' not in df:
        raise ValueError('Missing Date column.')
    missing = set(BANKS) - set(df.columns)
    if missing: raise ValueError('Missing bank columns: ' + ', '.join(sorted(missing)))
    r = df.set_index('Date')[BANKS].apply(pd.to_numeric, errors='raise')
    r = validate_returns(r / 100 if units == 'Percentage points' else r)
    if period == '1 Year':
        r = r.loc[r.index > r.index.max() - pd.DateOffset(years=1)]
    else:
        r = r.loc[r.index > r.index.max() - pd.DateOffset(years=5)]
    return validate_returns(r)

def close_frame(raw):
    """Normalize multi-ticker yfinance daily adjusted close output without hardcoding ordering."""
    if raw is None or raw.empty:
        raise ValueError('Yahoo Finance returned no daily prices. Try again or use the file upload.')
    if isinstance(raw.columns, pd.MultiIndex):
        level = next((i for i in range(raw.columns.nlevels)
                      if 'Close' in raw.columns.get_level_values(i)), None)
        if level is None:
            raise ValueError('Close prices not found in Yahoo Finance output.')
        close = raw.xs('Close', axis=1, level=level)
    else:
        raise ValueError('Expected four ticker columns from Yahoo Finance.')
    if isinstance(close.columns, pd.MultiIndex):
        raise ValueError('Unexpected multi-level price columns.')
    missing = [ticker for ticker in TICKERS.values() if ticker not in close or close[ticker].dropna().empty]
    if missing:
        raise ValueError('Missing price history for '+', '.join(missing)+'. Try again or upload a data file.')
    close = close[list(TICKERS.values())].rename(columns={v:k for k,v in TICKERS.items()})
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close.sort_index()
    close = close.dropna(how='all')
    if (close.dropna() <= 0).any().any() or close.index.duplicated().any():
        raise ValueError('Yahoo Finance response contains invalid price data.')
    return close

def from_yahoo(start, end):
    """End date inclusive in UI; yfinance end is exclusive. Delayed/EOD data, not live execution."""
    import yfinance as yf
    end_exclusive = pd.Timestamp(end) + pd.Timedelta(days=1)
    raw = yf.download(list(TICKERS.values()), start=str(start), end=end_exclusive.strftime('%Y-%m-%d'),
                      interval='1d', auto_adjust=True, group_by='column', progress=False,
                      threads=False, timeout=15, multi_level_index=True)
    close = close_frame(raw)
    # Calculate each stock's adjacent daily return first; retain common valid days.
    # Never forward-fill or treat a multi-day gap as one aligned daily return.
    returns = close.pct_change(fill_method=None).dropna(how='any')
    returns = validate_returns(returns)
    return close.dropna(how='any'), returns

md = SimpleNamespace(from_upload=from_upload, from_yahoo=from_yahoo)

# === Streamlit interface ===
"""Group 09 | Financial Analytics | Streamlit dashboard."""
from datetime import date, timedelta
import base64
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BankQuant | Financial Analytics", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root {--bq-blue:#2563EB; --bq-red:#E11D48; --bq-cyan:#0EA5E9; --bq-violet:#8B5CF6;}
.block-container {max-width:1480px; padding-top:3.7rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {border-right:2px solid rgba(37,99,235,.25);}
[data-testid="stSidebar"] [role="radiogroup"] label {border-radius:9px; padding:4px 6px; transition:background .15s ease;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:rgba(37,99,235,.12);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:linear-gradient(90deg,rgba(37,99,235,.19),rgba(225,29,72,.08)); border-left:3px solid #2563EB;}
[data-testid="stMetric"] {background:linear-gradient(135deg,rgba(37,99,235,.12),rgba(225,29,72,.055)); border:1px solid rgba(37,99,235,.25); border-left:4px solid #2563EB; border-radius:14px; padding:15px 16px; min-height:112px; box-shadow:0 3px 10px rgba(30,64,175,.07);}
[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] {border-left-color:#E11D48;}
[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] {border-left-color:#0EA5E9;}
[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] {border-left-color:#8B5CF6;}
[data-testid="stPlotlyChart"] {border:1px solid rgba(37,99,235,.22); border-radius:15px; padding:5px 8px; box-shadow:0 2px 9px rgba(37,99,235,.045);}
h1,h2,h3 {letter-spacing:-.025em;}
h1 {font-weight:780!important;}
.bankquant-brand {font-weight:850;font-size:1.82rem;letter-spacing:-.055em;line-height:1.2;color:#3075FA;}
.bankquant-brand em {font-style:normal;color:#E11D48;}
.bankquant-header {position:relative; overflow:hidden; border-radius:17px; background:linear-gradient(105deg,#123A96 0%,#2563EB 48%,#B8184B 100%); color:#fff; padding:19px 23px; margin-bottom:20px; box-shadow:0 7px 24px rgba(37,99,235,.18);}
.bankquant-header span {font-size:.80rem;font-weight:750;letter-spacing:.085em;color:#fff;}
.bankquant-header p {margin:6px 0 0;font-size:.91rem;color:#F5F8FF;font-weight:500;}
.bq-bank-card {background:linear-gradient(145deg,color-mix(in srgb,var(--bank-color) 14%, transparent),color-mix(in srgb,var(--bank-color) 3%, transparent)); border:1px solid color-mix(in srgb,var(--bank-color) 36%, transparent); border-top:4px solid var(--bank-color); border-radius:13px; padding:16px 15px; min-height:135px; box-shadow:0 3px 14px color-mix(in srgb,var(--bank-color) 12%, transparent);}
.bq-bank-label {font-size:.90rem;font-weight:700;display:flex;align-items:center;gap:7px;min-height:1.6rem;}
.bq-bank-dot {width:10px;height:10px;border-radius:3px;background:var(--bank-color);flex-shrink:0;}
.bq-bank-value {font-size:clamp(1.45rem,2.45vw,2.15rem);font-weight:800;letter-spacing:-.04em;margin:5px 0 3px;line-height:1.2;font-variant-numeric:tabular-nums;}
.bq-bank-detail {font-size:.79rem;opacity:.81;}
.bq-stock-symbol {font-size:.70rem;font-weight:700;opacity:.72;letter-spacing:.055em;}

/* Academic identity: visible on every dashboard page, even before data loads. */
.st-key-project_header {border-top:4px solid #2563EB; border-radius:16px; background:linear-gradient(115deg,rgba(37,99,235,.07),rgba(225,29,72,.045));}
.st-key-project_header [data-testid="stImage"] img {border-radius:10px; max-width:100%; height:auto; background:#fff;}
.bq-project-title {font-weight:800;font-size:clamp(1.45rem,2.6vw,2.2rem);letter-spacing:-.035em;line-height:1.14;margin:3px 0 9px;}
.bq-project-university {font-size:.87rem;font-weight:700;letter-spacing:.045em;color:inherit;opacity:.84;}
.bq-project-meta {font-weight:750;font-size:1rem;color:inherit;margin:0 0 12px;}
.bq-project-group {color:#E11D48;font-weight:850;}
.bq-project-members-label {font-size:.82rem;font-weight:650;opacity:.76;margin-bottom:5px;}
.bq-project-members {display:flex;flex-wrap:wrap;gap:6px 17px;}
.bq-project-member {font-size:.91rem;font-weight:600;line-height:1.5;white-space:nowrap;}
@media (max-width:640px) {
  .bq-project-members {gap:5px 12px;}
  .bq-project-title {font-size:1.55rem;}
}
</style>
""", unsafe_allow_html=True)


# Original NMIMS logo supplied by the team; embedded to keep app.py self-contained.
NMIMS_LOGO_BASE64 = (
    "UklGRhRrAABXRUJQVlA4WAoAAAAgAAAAfwcA2wQASUNDUMgBAAAAAAHIAAAAAAQwAABtbnRyUkdCIFhZWiAH4AABAAEAAAAA"
    "AABhY3NwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAA9tYAAQAAAADTLQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAlkZXNjAAAA8AAAACRyWFlaAAABFAAAABRnWFlaAAABKAAAABRiWFlaAAABPAAA"
    "ABR3dHB0AAABUAAAABRyVFJDAAABZAAAAChnVFJDAAABZAAAAChiVFJDAAABZAAAAChjcHJ0AAABjAAAADxtbHVjAAAAAAAA"
    "AAEAAAAMZW5VUwAAAAgAAAAcAHMAUgBHAEJYWVogAAAAAAAAb6IAADj1AAADkFhZWiAAAAAAAABimQAAt4UAABjaWFlaIAAA"
    "AAAAACSgAAAPhAAAts9YWVogAAAAAAAA9tYAAQAAAADTLXBhcmEAAAAAAAQAAAACZmYAAPKnAAANWQAAE9AAAApbAAAAAAAA"
    "AABtbHVjAAAAAAAAAAEAAAAMZW5VUwAAACAAAAAcAEcAbwBvAGcAbABlACAASQBuAGMALgAgADIAMAAxADZWUDggJmkAAHB7"
    "A50BKoAH3AQ+bTaZSaQjIqEg82iogA2JaW78RvnhWQ/oH++P9hr23buIq2w7yfkfi8fLd2gPEv/x38z6wHmA/Xz9t/fj9F3+"
    "99QD+nf2DrKPQA8s/9s/gw/bD9rvaA//+s2eTv6//df239+3yL9K/yH9d/v3/J8UX1r+H/tv+B/0/xfX1/VP7fzL/jX2n/c/"
    "2r/Jf9j47fzP/C/zH7Lf3X0Z+en+d6gv5B/Yv9P+Yf90/dP10e1X67/hf971BfgH7H/tv8H+8X+0+Dn4//1/2r1Q/Vf75/5v"
    "7v8AP9A/tn/W/wvuH/xPCn/C/739u/gC/mH93/+P+f/1fw6f1f/x/1f+s/dj3Afpf+a/9n+i/2vyJfz7+9/9z/K+13///b7+"
    "3//99039mf///yQnPOXF5n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n2z1e0Tf8Kb48G+1JSUlJSUkjj/PM0H5ZAWFhYWFhYLUd4aW8XDlZmozvClHnLi8z7cz7cz7cz7cz7"
    "cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz0rX6Otm6wU+3JlI7SOOZ9uSPML/MZAIhOXF5n25n25n25n25n25n25n25n25n"
    "25n25n25n25n25n25n25n25n25lcbvYxPkwdl5MpHv+QRYKUeb0qhY5SlrOTzlxeZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9"
    "uZ9uZ9uZ9uZ9uZ9uZ9uZXNXog3nLi6K7GR7E+DsvLAIyn4m4FPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPt"
    "zPtzPtzPrth0FVecuLosxOw++tdt4xUgiSD4FPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPrt4R"
    "dZcz7cmV9NgFCuiqHkYrv/lS1Jy4vM+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+u6FtR+7svM9YM8"
    "nOlMM6axF5nqIfJkKfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbQjEm6o9uZ9tFm0R3x+0jaqJ"
    "zN5ldZc2mrPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzK4I0Cwo85TcG7AL0PwXs2l1aY5Kfg"
    "jZl7eMV4Uo85cXmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbQJVSGvbxipdsOZXOWyZsdMJDrls/FUiV2FHnL"
    "i8z7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7Z/MZtFhYKfbkywuXGTkwOCuedaOE31YCyWlbzPtzPtzP"
    "tzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtnrxIClHnKbg3S8YYj2tRLGQwbqEjCn25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n2z91hTeMV4BNJ/tzK4cb4MhFNSRFKPOXF5n25n25n25n25n25n25n25n25n"
    "25n25n25n25n25n25n25n25n25K5lu27F5lnBul4xUjpbDf7Ze8HZeZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9u"
    "Z9uZ9uZ9uZ9uSu9+22CvClB9sOZ9uSwiPxJuC7BkQnLi8z7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7c"
    "z67I082p4ewo8lZuFKPN7MkTV0IWHaXmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfXMH8WR38B"
    "erCX4DYU8xK2ZwVX68POXE3yboDfEag+zL28YrwpR5y4vM+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+2gWZa7n"
    "9PWF4Ut0PGqhrS0tLS0tLOfibkKl0gaop5r3jzXvHmvePNe7Jo3bkDblWBmD8DBC5NYecuLzPtzPtzPtzPtzPtzPtzPtzPtz"
    "PtzPtzPtzPtzPtzPtzPtzPtzPtngDtcnymo3LelVdFEYaVTt/kStWdnZ2dnZ2NDjI0L5LddMC2f2bTJxCam/unqQ7UxahyFL"
    "CjzlxeZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZXvcHPQ2dEWxD32//bGBLj7Ms00Q8KUeRa6vM+uCFw"
    "HQvsmUgRGBaZYTFs78z5j1VdXR0T9l5n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n13C7CB2VrmobI"
    "pLEcYu4QAbnZy3MXLS0tLS0rGQSPDfwo4wZ26Jj2NhJ3egMFJ1DYERV0a1vO3VbkUzwpR5y4vM+3M+3M+3M+3M+3M+3M+3M+"
    "3M+3M+3M+3M+3M+3M+3M+3M+3M9QxLtL+6YfxFOXBbEahnZxZ7KPrb9YXYG9nyeI6DN4w1Pa6vMq4Ba+pS00SZebf7TAaitw"
    "sDcp9fl7LO142Rs5C8KUecuLzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzg4HqRwVGxG0IQg2IQMjZxVI"
    "O45PKvaU8OHZ+f0VFRT/fdHc1vSf00Ak4c/XgPaAEdiYQGXGPPDLztTeGmqxhsy4kD/XFaXjFeFKPOXF5n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25lcasEzElL/WkxJYUKz3SeDQ0r+oYcoRJNuZVek9SN2QVok9OBHaTkyCoKWxmkDFAJ2"
    "S7dXp7Q2xf/c25BpHH3Jy4vM+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+3M+2i/SdWZR9QUkezkQJY3n"
    "5ZQYy1QdVynPFACyWU59AqBha6HKVr7bvEoVZVfh09fNcRUWzWPRCM86xCYL2+GOAsxBr/NlonpfIn8YVF+M+QvtzPtzPtzP"
    "tzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtyT7pRIH+y/lArYGxjHnZ/qkuvGlA/a/2N2Dx+soL98OMjOppjT"
    "jmg+8wK0JeUsvDUKq0eCib/YQRXYM871E15FD+4E52HmRwTvwF8+cui3twJS49qvdwYGoLsluxeZ9uZ9uZ9uZ9uZ9uZ9uZ9u"
    "Z9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uSLS62A9x0oMccaEgNwrE94f4b/27jd3CiuPwpLwuR77bslhCKikWymtKJAkKWGPE2m5GT2t7"
    "fVA4hf0PvDM988CbPWgwb8CD8gU0v8SNfIGzAsEPpPDMDFQc4xEL/k0tUcYPyajJ8d9IPtCknUIgfsk4Lj8md/urtUAhkoK7"
    "KSetLsBW6F4g+WGMg+u9cSp9/a9iQNn/bmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmVQqXzKI4LNZJOg"
    "WoZPSzBYsK6clM7eRkFAoA7MrPtMd8tWoLW/2GGz40+zCb85DXEaOjxV1WLkkzTd5wwosdE6wbF3F7ml6hjT0lNMZ0ikCDam"
    "DTgYvvkLh+IClkLfxrweL8gMcVaCl9lWG4tqCIKWirkpih3qXaqAMjNF51wAKSp9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ"
    "9uZ9uZ9uZ9uZ9uZ9uSl+r9cotvCR/cYMuwIBkxRkg1sfFoHJbSRWN1W8kmg7/MTrRWc7bXJxN0IBRC3rTAQiguVpSNKijuhk"
    "rv7ZbHPiOtSMkKelS0zGJmoXXvsP6qapQRARcYF8wDm9UCZRe6U+OvUaBO//+1yxzKkUIAYin8jEXN9NoFD7cz7cz7cz7cz7"
    "cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz67qLTqRj1a5Hlk1BTIM+AfHtDsvLOx9S8xqcntcZGgVQRMU7nyfRF2wsKP"
    "P9jciWxZmAQwQSoERbLC5hm42w85cXmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmj4FPtzPtzP2an2"
    "5n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25np3Vxy0prQEOsarGinqgtKS0stgtOBSrhsZDgDsN5FnN"
    "4p6r2Hea287BHBT00Ik5u9V9EtQpYWe3zxEWmV/c6A0QQaMvbxivClHnLi8z7cz7cz7cz7cz7cz7cz7cz7cz7cywxL2T6AD/"
    "t4pRw6Ed0hRIH/t8oSAXXXLEeNU8CSy5yg2Q0YmAyMUlMq3uJV/bWXE3ECDQb3sVXTInLhxtYFMxyk+oxNBg6V1CGkYxMuEf"
    "JjDBNdf6MxuyridxoFI78KOO4FiDpQqSzVoRWHzYeAWyHlSi01Pzp+MFPwCddkEnsixfjLkin25n25n25n25n25n25n25n25"
    "n25n25n25n25n25nqORr5dRN1U76lc1ripMbA0Sn2cfM6fauHauTr3M46+MEwrD8y3hiPUZqG+gHHBqLKPlXEizRYNyeuGam"
    "E6d64IRuKJwJzf0s0s8u1eW0in25n25n25n25n25n25n25n25n25n25n25n25n25np9M8shln1q4SPuny0GEPWmuHbi41vyI"
    "q3UfSQ2+zDfl9x+3KQnAhh0FpWVcuubM5LlU/eEgYz9uyW3IWxeMRLmqpErtwSob1S4/ZLq1vnyOO9Lr4N3G8MFhYsQAM05c"
    "XmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmfbmWXQO3spE8qlQKVhoJ2vw6mh1pEVgI+e+yPKFdmNJJuGFAx/1Qs5mj4OYH/"
    "LLT90FI9ytmMUrOjBhP3AZNMd5iO8gW9S62n+Fn2P2lWP+WWWImGs+GCx82l0jxHmy4rQCiOZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9u"
    "Z9uZ9uZ9uZ9uZ9uZ6utLRw5kdDnEovJs/GFSNKHzX+qwrY6oVIdRr9eh3eIfbKgUg3mpzdwtHWf7FvNZ94A2Mzg5hDGy9OGO"
    "u7qjuaz1gyus3aec8LdcCz+4fR3J7msP3J4Wrc/9/L2l8Mec8PeFKPOXF5n25n25n25n25n25n25n25n25n25n25n25McTM1"
    "Iw9ixruWCOAUkqLgb4MZMkS8CKJ2ZeMG261SX93B0y/pz2ca8DHLKs6zLLAnS6SlZ0YNdZ+yj0Fw2ghl6fVMvU1kJdpoLpID"
    "uYyQ8FVDF3BoLAxOzRPjlgQAFFgA97t++cuLzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzLLojzQ06Q/MM+nCWhpjY0bG"
    "L0D6dQluUTGI+dBfN5DjDQ55rfAHEWOojGYY+5YDAz68z5tBmkI3CJHWARRUrnY1FP2JHuybTr9hNIrkV+PbnyEdpvFU+tWN"
    "WD2OIalXQxAEQnLi8z7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7aJvg3GSIB9Yur8VWQY0sgHdACY8am7hA3ikpVozGD/t6"
    "CXAXaxLgFPxAYT9tyTggTAGxmcQ6uAthQZWhqtkOVlCPVQHE+JYRSj/baHhSVrID/7RHR+0kmgUWEjiUxvXjFeFKPOXF5n25"
    "n25n25n25n25n25n25n25n25n1zGHy+OtBj+DzVHKyhwAiHIYew/mUicZgkJg2UxMEt+G67rsC6EFnpc7XDLlsV36SXV9ShX"
    "RRQmSIP18AZC6zOM8g/nOqoRz6voEKRhQyIGhCcsPr5HLYkMd/bxivClHnLi8z7cz7cz7cz7cz7cz7cz7cz7cz7cz67dUFGs"
    "JeLrwPXJASa4mnjPvtZBjDTwvkDwth9MnQYfrTABdP1Ok1xNkN5cSj2GNpiGNMEAnjuX52Lr+fDwrrvB7cqC5Q8nnmtQ72IH"
    "ntEWOQtJ4S0yx5lWCXSkDgGxIugimUHMsk6A48vFBTJkRrOyzXwOkaboWFHnLi8z7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7c"
    "lm/hPlf+enIVaRRD6KZ6guORwlSuvNEwI7oxxmzN6ly1JpSb7yf4CtSHqZH1SOrpmWySZikbuVUEXQ/DKPCHf9Ub9/SBJ53z"
    "fTZfZWUKez75ABu/yR0hJca/wQG7GIU0oXVJv29Xzsy55rZSnHeKLjJaKKQNPQktNgW12cYR9ZcXRt3vU+1hYfecuLzPtzPt"
    "zPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPt"
    "zPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtzPtyW0SjIlLS0tLS0tLS0"
    "tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLStWk7zgp9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9"
    "uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9uZ9s9a0AM/JR"
    "2gahsboNSUdneRrjTYOBUY7cuKrHdr0J3nVkSqjiutfA4DkKpFgHsIFbQsrcaQw4KLUtmYEIdMGZ9uZ9uZ9uZ9uZ9uZ9uZ9u"
    "Z9uZ9uZ9uZ9uZ9uZ9uStVRwHX/Run8ssOxvXFgU+uOISxdw/hxunjPBP/JAz6wPsS7S2eWmrA5YXtrAM5cepR3U1niO6gUMp"
    "/5U7hsGzE4HWgspAN94Xd3NXUBGRD6DwmPIl3g9fBybnTwEhVdNjFgnvJz1hzU2JGSWOsDQU1Q3Hy/DZHl5S32Z/ymzRy4os"
    "IH815xU27ck5rWAAYqZ9sQe4cknd+nqaPTkBnFz5v2VyD51Peo5tGTdkUD+RzP3vpIOadrR5y4vM+3M+3M+3M+3M+3M+3M+3"
    "M+3M+3M+3M+3MsuJPvmYHCKWDhZs/dVML6QHt/k6iuWc+yopx5pMiqcStI7Km2rvhaf1PIgWZ5Rhcxz0Rv7vO9aWZxhGglAY"
    "6zun8RuB7u27XoTIB4gbgllk5Sm1GWBujR7J+Pxt+Ma7lXA+aOJe+U5HGe1N26zdrTWgTLS7skUVAMVcqe9VVroJjU4w6Yce"
    "nyU7DUi6dFhOiEgEfGixiRyDCI0YYv5GISUhvgveOb4dd8Y5eRO5OgOb59SlZDrRzhAyGuLKxoluxeZ9uZ9uZ9uZ9uZ9uZ9u"
    "Z9uZ9uZ9uZ9uZ9uZ9uZUgUKqQxkxFME9qNpF2kcF3QAZKi7cFNLb5hKPJFbjlVz8bE/ibydmej2u5AG+d32kS8jXltE/W4Ve"
    "g/0tVcJBUia5eqGSP/AAtpQYaPpn17dQBzNFwcirBZxbckqDRL+hfQ4GcMGivh/ANGGH0NhEXAYd/20EoWT+PsydVw8CV2WA"
    "qOjb5Q/de7A+KPyWbtNy7mBuoAIWWKbxr45PaXeBfPunjtbn0Z2YMbSmBJxW0hdfp+PK7LsHgk8Y1xyyzcHOLi9kWJ0mNVDK"
    "2D59LGdLxivClHnLi8z7cz7cz7cz7cz7cz7cz7cz7cz7cz7cz7c0gf+MV4S4kfIFRMTExMTz30f2e3t7e3rYUc1UoODF4Gtm"
    "nQeF9E/XDAyianhe3jFeFKPOXF5n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25n25"
    "n25n25n25n1wAAD+/9k0AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAaBWyx1a7XMVywL162B1wl9"
    "+eICm8Cdtbs08LZzymRxXitup8n5kNINBD86TGrLXtNlY4gXvSBOyFv5rObzRifh8NZGLXpDQ4J5loPC0XxHFiIwiVRrytfR"
    "Aql7au5W/BNRIs85pCnfItgcVnmkUlwhGgtx/ovOeBiEAsJGwQ+VIZWpGMI7JLKS0/dtIf/CaI/SsOu96RBLRA7wP73ayDu0"
    "vSr0q/5FeGdx0EmXJ+QAAIkp5wR0lIc4UTwYBBZ+Cj3UvAts8UA4EnDLnMoHjZDi1DBDqYxbKHf5+2615c7gu4uOoBrdIXiF"
    "RgxMlwD0cN+Sb6WQX75HA8a+gvcUPTqzAABEzo6A/quj57IGATrCbdDGCSZBAxA5UzHyQiXW1YLxYZLzSp2uu1zzZbvr5U3n"
    "hsfaZcU2Y9ti3R/FLzWb1k8AABKo2Rkn/ZVTpPWvT5t/hp7PNchZHcyoikrdrmPl9D5kgDkh8J2YBSfzxtb7Yx5Rn7rk23fN"
    "8lUp1Ojwln7D2LulAAAbqaT73VHBs9n47PbTsnqBko/vE9iWt+GS2+gLB5SNrgZ1Y/hluJNHVOnOe32pK1vr/WTgAAwvD1TS"
    "VgartSTEp4uTCIorKcQhL3+rmB0RpixVC2kDP0MaZerIqDDDZ5aVNt3kCna5cusnzSReW0Vwiq5V3JkIAABBovNcTEs15LWA"
    "lf9E8J1f3ukKrG7huY+6IN9aE6t31bzDJixomBly+CCuxI9nNwnYLbNLHFMqC5DPIm7OVhNW/359AlDoAARZHa1z4T4GJpxh"
    "srRRFxCYcKJxX1WxvREwrDXIRZNdIKJinluP4C/n10kdU8bcqH78E1hG1xUkYLJwBa/cqyZUkMN6RsXyACaUAa06cUJMEteD"
    "OAAA/SoNOT4QzZWni8ztqQ8pzSkE9JZurVLmKlw1FApj7zphiGOMgktUsYKcQbKpiE28522Blbv13ED3JzNbOO4y5lSOw3t3"
    "CQhgzkVobUvRqcW2MAAjtOce8TVmdUe4FVTUVMbZQXGRyErulyn9Q/GyjFIiO+sGG4vcA1F+JtpIrDBkAjUz7vdoQSkrbi4V"
    "GjmnKQdqvqgcbqrL1JwuIetujAQ7o5gAAKGGzC0ruzHkGNkC6PTbwHGgRMpB0u4mqzQUx0W6Tkas71WFtZJXQNp7Y1BqvRss"
    "dWl6FjcL/BTAoi7k5FlY7+ykcrCgkRGSc+HM7EgCb1r7S6wAAEnf3hUW4ANGUBfjBaBMKaSyj8RRUN41XFRrfJXHmHxordhx"
    "bVxwYZvn1uXlS+FoRKNDAisJIRbm7fggAAG5S7NwubaIOaMe+BSOV0PB6B6QetpIGUJSVj9BBetRhk1qR/7DYP3uHqyGkT5O"
    "evDU5EBHT8QaqrgxjAAHcjwzhT1Rb65Mx4WVqFdFXgVdFckJVx70Z/p6YbH3MyilZQ0lXjuw9U/yH10kyaKF92h4UAAAGBsL"
    "9+GBnme+M25P2wz6FLR0lXhSq52C83WoVGKg+ZcVdJkZcV7n6qwQEf4DZLf0QAAMvy9ShUikA//J9n4n0PgrXL56Kfiy45lr"
    "UE8rNJLBKv7RGP46RgWZMCegmUYY1Gsz+xm87J1uSA97m/PbCVH7JLFJWLMIUNgAAB0+DhQGcYurfyygwX7uome1h4/1DOyO"
    "SawPfU5/G7lBwt/Xq8H0VjqJKj13JGUjirZWVNAAuo96eryynB52KeBzCRFyMBHL0AAJgSwiB48GgBwv02CHnbYTFFF2tTsT"
    "sgQUkQFph1Cibmf6H6cQZ243roVEF8gUaImeu/RbNrsCp4ZZlTYd45Nos79BaWZLYDwtvbXLGPXUZVAhKkzPX8kToAHB2Sbj"
    "FCuZ5KiLxhO2I2jFTaMN4jbvfNLyiLUX/0od+qeMlQW/rQzPxtFbdFaGBXn3CdLbFbG4zROrqHRp4cdX3L6m++bLM+emLrg1"
    "E2Wnxf/IrwWsvAHY4vsANZms32XXG3i6PaxeZz0EXoMR04m5qJYPriEzqsRtKWa0bLgbOhzhIxg+7ZQGUK29jqiVs5BlX7O+"
    "av1jgAACiFlTehBhd99IfvGKazIeUe+rTbY8s4NnNEadSklsD32bXbmPejpoqlqOsGMCNxJUS3CDTnPKiQeooZhJFeGgo+F7"
    "0jANULCCjK9OmEYz4Q+yaC+2LQYimNF7nRyM24zpSsZMzycq4l+ogedDyR+Dq7Qjckh5+12QlCtvroNI3pofHOG+RixNetlo"
    "TsN5jN8AD2VJMGat8b4y5dA0UuiEelRwIZPo+jvEEHFLh2/J73mMqk6h4yTqgDcJ6cOf7u83G7xwPhZ8IjRmYRyvUDaAJmI2"
    "og/nVQPlSgu0iE5UZLAsSztV/E7D62uQtvenkPLU/q7IMWN5bA/uASVQWvzWUeOmO13LHQXQnj/sq7HCvfeKaiePO6R+6Is8"
    "cYA4lL00JtN1882j9FWsf+mgguso4AAKaE08BaKccM+yz5epbQ1qSEt77D+90yBFWeYpzzwAkKkebmqYxslljhs8Gl66eok1"
    "U4+dr8OpXsX+vlOBpbP0NaEu5LLNZXv3mnQBm6UH/lx6j2VQkLESoPxsEq7f7z1ijSFJg6d666MmSk671IMPH2ow1bQuQkgE"
    "K3HWSoOzNh78O09fbysxg3HP9rLO0VuAILOeVv4rMeG2X62HiF++64g8yy++u4KtzeAI8JGap6mDzw3URdcBZoqt1BEXmOO4"
    "H9c/q+MhV6h2foLYI6s+Im2Ls2V9+ICbjvLf2ohh8J+cAYZITk+V8esUdmbzUZEiOC11KGnUSd6l18cnXxPly0+OnIgfWMFz"
    "0JaSAOxmneO17jGvSPwjig1ruhqg3J1pMKwH05Dzj330Uw8exmA0AAAChXqtY3Esa7mISnQzfE1VaShDPxOfJ80Zra9zyGWr"
    "qeNJkW8T6uJGILFbsZy2QUnSPlgxyOIII1x8mO47x3LurbNCBWJonGZvTD94mbwHT9BCEmbdjZwif9SC2u8B5sw35pZm70z/"
    "zHIYo7ijLUgRMviH0nndQpn/vuIIzzimfmEEM2/4HduCO99jkAh6/HLqedpw/ZVNS2R3nhIPF1fD47FMFCv0/g9u7MeFshFP"
    "p8pH2IDcVyvP5ATW4gJ8Ds97LpcVZyzgskBshvjCno2lf1NdhPTKKMoGrqJuqQO0LOLXAW2pTUUj2KeMXkc1vhtMqLaFagF3"
    "us9CEmxKaCQA1fvNWGJBJ3sJC7X//e2Z3Ngaj12XFNZY3/SqGdWt3r4acZW9g3+YHLRxUkCAXxhDFbBMTGohKQg0QQcDmxyz"
    "rJ2qFFPRmI15uiRPRUJKN1FtWQAAABmr6TBE3FovzGwY9QuuMSYwSQWO4qIuui+Sb30rCtyhushxWLcWa7vHIJHuj7RVRfAz"
    "B1PPZBAJFqRKYxS8UylJby3RIgJ6bJQ65Yl5zZGGQVHf56XDhrsquyrfd8LgL/1mFGJsQLynpQhdpzEvWEuta1NgwIeoW6fZ"
    "rDgDTUCx/pRMYqmIygvVyoadBI7lX8QnNqZUqVwUGJ73WZScnU/2kXyVI3daGuEZ687ZJujxp/VqLZA71snUjYAis5ucOBxS"
    "4Xm8e2nk8E4TiXJ1ww0JufAIQLOfsP+7PdmvFS614DvXrzXeQ/IgPZOzN0da2DVUS6A6eayAtT4AI70iOFecjtaW9TMVNhfn"
    "4IeWr2u/OmBu9ygKWYWovakpWKHLPu6ofWtRWfsPl1Col/DVYFv1ABYB+BjJLiPdCnZ8l/7XFoXXeuIBlbZaJ/THGd8bYKL5"
    "f5WgWTMOPbsz46EB89L440goqDhH499fhwc9wm7vIPsdDu+cV8C9SSUOimgJM5aeuMwEmpGMqAAOjE8Dqr1v0wu7xsmf1WQz"
    "uSpE3zr6AfaU4AAAcdq4hE92NHB5glXBjBAavohBf5K/OX/l6Z2R7uf8UlDnwBlkiSVX7T790LmP8uCUk1Mw9NGoiJXrHOIe"
    "cbrjQznSzlSJq9ER4JqQpRpF2dhezN1H3UGn+FwsKhGw6OrbPLeCdYVI/q8ybixAunRDjs4WkZj+SR0je6xMelMzzKjiXMgS"
    "tJSILdYbbpsDGzLIqRejp1HG7dQ8EEzlaiOJbg5IwbXhwUbqwNWfjZdILwoGnbVeKZoYh7YIOIM4iumTEaIzkjbfIasz2Kju"
    "z8UVeMTayc6JU6wYMULwqBGWZAH5ZXsKP242ALZctfcD4Hy71WNiXkYRsbEul95svHvTlmtp5QMi5+4mTpw3/W+whL12MvxJ"
    "mm8bZ7IYrEuO3pqJr6OJbxGAgdrmt1ohJmIe0UWNeCLToQ+LO7DuZMPa0eTMC8/CCFWu0JRJMNxjzNGGDHbnyDgSHJYOhD9h"
    "EelYG4HbDZhgapLAdTcMaFTlSR/miQxtR6rcgsOd9L/UAepj19NDdmD5vQt+QieCBP79Tospz3Jv4iYGOs8nRLOdmxPNNFZv"
    "lsngfzRASM6nOnthrzC1c2CqRFdpzBXzRiAJzfVdpYwAArpTEfnYcNpMpBk3QXtqgB/AKgkVj/PDhhZtoX9DwKzWrm2cdSe8"
    "UK3y1zSt3QmsrlVqZzud6mzrUiHjrGadocUZ7nnp2q8YTauV+LSDTsBmoRnN0wMN6+b8QCqgU4dPvlFDPKFMSJFIl2Nwep2H"
    "dQPPG3UlMgZ/sgSG4Soo/fh/R8DB2+4CEZjY5aNjNdx44A1XYJYRZX362AUC+36bsHbGyN8Bxny9QQUkEDsbl7Gi1uesqP+/"
    "H03W3rZAnt6EgpEvwBQeR4Lt1ZzL1hu/+5u1vHgSZpsPLDOlz6FVADfBsenUKDW0Rgd3KTHjul+lwxnZ9MMU+tqir/g9ZIu/"
    "zDwQFop7V2YYN1ZlaXFYPjkMX7r6ZUpIXYA7VMXzCnA6dSfi8vIRmEhhvz5l4yCHbmku6K7b5R50O6zw+hAzgJuCrDvU2Vjy"
    "QmMoWIKzisq1Ro7NkpAl7lwQWO3NREYK/6/6ZvNli/pUHxIUwbjZPCdA4w8xbW4DSpBoxUVX5YHViI8PNmO+R639WMscRqsR"
    "sK72WGhIA0UgH0RuSlh3zRMEbVJKo//KzsRoQEihNoF9xH7hDxk9kUdiai2q3+Zw/jsdnYeaf9tmgBb7Sd7p58lg4UQIdXYa"
    "sTcwk2zscRBQU/2sw3AAAQi0udCuMQ6Zgo0f5j7+C10r4yj270d54oDgSW3VJvN4iPSdsD6Ce38hbqABF1In6g1nFom0fPJv"
    "2xxCe4PnpfaEGsSU1LlG3Y5jnUI3OGoMj825amNsk9uTU9+SImum5XNjMPZxNW9yzOiyJDeg8/C8TpCVr6+v/nYAp5n4/07F"
    "ApAca1atEgbvgk07Os3qP1x+xkBRI4j49GptMSPP4G45IApX7FMkCJdasAMKc2PIF3Ycr1eal4juERB0N9uycbiP10gW8K1v"
    "u3jeP+e+tqhg50us0GN3iUUogATy/SunTOr/QiB+KNV8f6V+2hMA86gtaClVIMV1FIt/+53e5Z8smjThBMYUAi1kosQSsD3h"
    "TlR4+Qz1ORgOwGJsKamuiXYPWqjCjF2BhoWbrX384w2GnzkbOf90+8CiNA4Lu4QQ/f89tNLxpbG8fyjJbVRXWq41Tc2vBnFp"
    "+pj6j872+Mk5hhyipTfK2EhW0wwFxiMOmbODEeXC1NiuxAtAm8jfSfVga4eetRd2dzAlnT5yrifj2Q7Qz0mmy472VvuBSD7l"
    "p0npqL+4ZhmbzMSv8tZIc61B7ljeAXvbHB55V5DfRovn8Dl8NqL72UOMQz1+FJ/Sen9qIflDnQcKZZ7CyQo6CH7F/N7e5i4e"
    "GcuQIT5uItF3doOcDxJdZ4FTXUnNDSZl0wqwaQDqfTPzqwcGzVie7VdyjCMTG5dfZlI0ytyNyWRL6fZdEZi0yqvZSu9mKwlN"
    "4DAWD5wzUxjRI9aRRSDOwCzVaqzPmAwJ/vcbJhucHSVEvhC+4AAAPHqrSIwZGI4bttMBzEww2jlnwlOiq8AdW8BpCpikrwTZ"
    "NvE4RgtIsSZV/B9kYZnYyPxMp8FjtljCHKiCdQ1xQ5aH3savHbRYVGWNAe3GzviR3Nssjs4zwShEnpxGP2O82ay0kfV9g4CS"
    "iADTMXZPRHS8heJ9gY5p9uRqPhPLfNSMkC+iDp0takKntvzifWe8tJuiu+Jyj5jcfYu6JAp9q6crgCev7TbZtnE5jk8C2EiF"
    "EPEZereXP+WCbcha00RFGCVTK2cGG4TVarXBRvaG5E5wylRJ43+tkmBVNsRUFIdT2epqTBkEr9Cr/yvF/+SmkEdOZ8vyqcbf"
    "OJ6uFjUpNHHjRYyF8Orva7yvVf/rzrm0za4i8ANUMDFCYgJGks9A5alTTRbH/TAPXv6DzRdEyTjLaz9kpv4q407CMAtae7Mf"
    "5dkuWjKnMVFhFQhKjd1qFyzkQ33llS4mIhbvF/Ct08kzQc1ohztXqr6euwNuUL74oo8yU2/WtiAOmcQaQHucVAXyzPrl3qhY"
    "Xv4bWOPIsWNfhVSzdviYIdVrrCpbw3bAws46hHEkLeAxSGN2yomVkFSWkJ928t7w8NR37EJ3qPeiq5RxOUdFfx8TY/51qrmo"
    "Q/LdrccJU+eBmlbWzse7isnDvFhY4wi50U2Wbqy/D8E58dYFgXC9PywdM+9uTeYzKqB4eadpsFa39WF0L2IAWi7Qdjf9Kpo/"
    "RosEtnt/tR/oRZY54veZObs59GImtf+iT94bCxbNjKBiWSWOcdRqALvjdjOnw8fRl7GBOCjmL1j+VqYko6kL1gEyNvcKXbGe"
    "67Qq8AhT2vhswTdl9MWe6XUVgoIOLb/WGJx3fFubBxtioEg6bix0J0rvaEzjc6TwTsSBgj3QDLZudkujakr967IoY5daeb85"
    "BuEw30gxu9zukbfOas5Ij24h43NH/aj8qCde6RziaAAAMOy0ub/GLlXVIcWh/DK/Iz7jAFSdsNER5eME0SZ/EfTqoqw6wYgT"
    "8TJTb7kecviJYDrHwJ31mzlZmv0Bu17kY2XwTjo/4l09Ljtq7F4kFNo46EXAcQvYGmWhY17iJlC0RqcdM+qMFyJ3KP4qUZpg"
    "3VNCk+NeW/zgkPn0nxNasQyewPvFOYtxC+cgTsU/07i6MrVk//c5STptZuvZP5YC2BHdfIAdrkFtJADIR2eAhEajH3pioU2U"
    "/nZzFolt4aSI2CuXzRALeWWe5rXT3FxtGzI7joABpovi8DG9gHCWfKKv0aUBAgIy5hNhfop6Pd9v7jtMXfMhOANeu57/zbQs"
    "Jf+oqghAt8e2du/DUY7vO9B1R5i1awOphaalbJzwAACf8YAuN2ZU65zdIl1+5d35irt+pDm6vxK+STrdDvYpsBwXN/+WDA2J"
    "scvLXkigcBMLhYeLAc4irO5Y6Y5YazYiiygYb1Pb0g5FD4AVeRiFGNTfGlR1G9Fzs83FtEJJbPidwTv3UPtWmeZ6cxa728uv"
    "fMd3Z5z0blAoCrqn9Kqjh69A8rx7opYFuITy70zfjj0KgwS1XN7b7Ol0fVeA3kTzuMiTtyb5zuWkbTvTpJLIPKj2jtK3VvVi"
    "4L9joXKOcqueTwTMZ4uatqni3Uu99rfWybQ27Z/QyV98mYyw1u0jAs/1KJiOTPVVJ3loTPIXituVdo/jdCoQZgatK2JzkHP7"
    "9kZhEK3lnjybAADx3spj4cX5/D0LIZNrrGuk+VQkZxzCHBOQnVaKTWD2Eo8RdiCVhvO0NClJYRMGa+Ae9Yy1qlAunqTjh1zV"
    "hQzzfYCBrbBZdPbwjeGW2M0uXZ2Q9eBCWqjM+glZcLk7FXMoqvtmzeceSG1PebfHejhGxVzbqmOsb9IsH1u0nTKcSl6clfeN"
    "/FhnMVLLa4P22KMQy2W3/tfpbvT7p128GkOQh9c3/hXDovXcH7YNS5+zEUTDd3VadWSPzwhZDQHXm53uPdJ34sIyBQQrAixS"
    "lH9HLhFKcc3tN6f0VMkIqLSWCiL/SDYZBv0jgivuzFYQX2fMI8J2uBpiVNoYV99pym4C9ulsIRlIVRxeA5qgYAqoIm8tODkp"
    "xbSn6R0T63BSPsixmoprcwKAv4AADLVQi2p3OLDpCh7WaOR9MBi7ug8JA/WKTidZLI+dmN99HOD0TiSv1RBVK9DfFs0mQJPi"
    "5YtLBbTcA58vHX7YpxNMl/zRwaz2c925ojnDF0DpICS9Tti7wRCxBMIzd0nooaCi9cCUukSR9gX5BeMSi9ZjZ517huLiLXlp"
    "ReRB5brCofq7J1e5xmHejLcpFU30aL7tApI6p0wp1YSZnZGqsGlvOv8UmlMu8rSzG3Mwipj61th5Xc3D8Gl4ciS8S1Z6uKnK"
    "M7AQr9MyeUs1Y5qaklmUJTqIdxnxV4jpcKv5E8lOBka5Y4pbusVBqzI2Tc9nG+AhQioRSoJs53E6QPNgiADgoS3G+iIYWHa4"
    "YaYM7Pt/N8/ax6XwhKDSuVgwtrn6vOxm7xfyuRp2AnYH4RDx1L1aUc+oZa8t4cEm0dkpbQjaqnoQ9WbLUupggaqNiwboW7DK"
    "w+V2/QQz9gyto/eu7f2MKoC30VWhR+0qSMty8UreM0FGye1axZoUTNerLExyTc9//ssEc+E1JwCj/XQAALg1AR6AZoDiBoTx"
    "CrgIbyhEJuXTmvlBDw7kmfjyXWUT3AK//J2UwY/xmwsXSxxnkVcKwPsjSXVTJuE4ZGAo+vFO2AucZy7nolMF4zTrbF84Cd6S"
    "nuhlZg73JWq1SfNXKcZlj3DrHRkT7ckHiteXq+db5yOXHZqDW7BY9l9OUHovrev3n09Im38gThAwDoH+EtUvi0LGKBiso8OO"
    "vurCUBI20f/yb/3WUrcjALEqweiw4zI5U9F9wvg+0+2RFw2RbBUnZroxdxOeRZFUjeYbyBRFzG1E/fmdDSdrm8CRSsrO6JZm"
    "3lq6iOmMsAWJa2cHvZxb/ur5VbwMqURuOFJLlEry4Pf5ppl6EZQkyrUKjGlvfrJI98cVLx/tFfBUrMiL/xnJMW76n7tKZ7dS"
    "7fDWBNddhiJ0PNGchmYhJqpAw+Tu35RhvLlktui9kEfWF5WrmCVcerwc98pU3EO6MU8XqTuEHJYYJOQ1SdDaI20M0xIRe0kJ"
    "rBWoMVbp0tCUJQNSEsVW7aLdKwXCLwn8yscqxmaXR/3W924b4QhZVX1oS59/msFGm+qNOx3WRtV94GRzXshms0UqoIz49O+d"
    "1IXrssxQNF+iWoBH2ZhgynGV5iZCNZHPUqwQXIltMsKR2n80p4iaYCYMFA/rxd92Hn2oyWuAtG5u607ElNgiYgNzd2cowdZF"
    "K7xsAZNNqDOsYz5gt4VH46mjpzZ3z9lfQ89JI6R81ShxMvAsA2njJe7iBE1IKBvM/G4XjMvkqIOTkXda9Eo8SCGlB9/2J6O3"
    "DpyUDmoCQFr2aM9fSTmFmmQ2/zuf27QSOMpXkAnzay6I6FHPVaKlvs2yYWD/gsPKHHcHfXYfn0cwARkZcB1zJHtuaaSYkXqL"
    "KOUvoM9KtwUASIRzjSWRY5FzYxqJKs8aLkMRcdj9Q7HFXnCX4WsP3iraXfZy9lccfb3pcT10ucn62ryVtOjObEXwCejo0F5o"
    "i/VEGhGRHBkVIRXx7flLqbbpzQR0er7XQbc6Fqe9ynciIh29yjPgrzC0jymcjdvra1uJcLuJDFfacaWyS+TEOW9sDwlY8L9Q"
    "iEB9EIfGY6jwhizxTTGIBkn1VDQJpQf+TDhsEdhLgNPMlacLvv7lLQ4Fb4CYQ07YBmWucROLsfNkINNeCqkKWaEBl1QkKnKb"
    "MN4R+hBZk96VfXJhzVufRpyvWwTMZfGZk51+lAyTUrNngBmO9026nhhuY+4Vei/DwMggYBNe65KOaASz2/FxS/P7Cu/xj8H1"
    "jpub7RQPfVmNVnVPM1WAmTAZoX6AAADzSAu8VFcFMqnbx+AYGafed4adoCxxlJzpUaX9B/Rhi4gqNB+6lz7g8Mf76BDqdxBO"
    "yi5vs0q+X+XpGmN4jfHvsOz1rg3tQ8KcDklKvmH2a2mNE5IUQnVfXj35NwXEEUmOwAKj6bxKaKyxNeVfrkERAwXXYQgO4LJG"
    "xXgVMtulWOihcXmD639tPgGuN2d1boohUruvSMorC+nMgcy/qpsu3tlBFUp5RfaQeh/LYaVehojmegUmzXaWZ+bCNalHOB79"
    "dClyVbd0ZBuGVlZHmPafuMayey9uxKOqMijUU0EEclwFyIZUQuYaVALBe8AErvXY7yHqUbLNR9drQjXSNV/bA8+ElevnV3iX"
    "riRiiFRapvGot2X485dfMdRedzs49MoKWXvb36Y1QJ7MR/suMn9oUtWzgbnXh1+//0mRHaf+XTB23ITj4w2DO9NZW8tHzJFb"
    "K5Q7FszgTRJ4/nojGd6nUmpxX0D08EIEgLx1XUAq/UHgLMSdMpf0Nszt00rUL6fHa8g8FWV7ZuD/9lluDFQegSqNfsIe3XwV"
    "s246r1eSKk8HauwJzKlySWKgSRxXoX3uQYbNJgdgJT2/wYdQXEvS7+Arwv1oq+j+ZPKP5I6Ep0qrO2NbJRavqVtrhljE8utX"
    "wqdn5lWqB5uLSilVhN/FKV//WOfAY6AeSHEfa+2OVpYWwlNOHhsqZb7U9hcQWtX+0QCErvCjtaDbD76HKEdsbuN9wTooo/BF"
    "NvTKxy1AKjMYJDlqoSaha46Zp/6JA2UyebjifCS32INsofcSJHP919gUXCkTAcElwXlkgLQ3nTVnZ8TBTjIAXMw384uxXKET"
    "sFGmyE9blQJqbbhDTsz2bi8TdLSOtPE4xPZyrjdmhOYwrlAJCJ/s2F/dewxJw7C8/YN2f+lazfjWqwOwp3syrKihiVBrlIps"
    "RmpsAva83YZh8bphgDft/HES4xquNJ/Ces/o6eDUSMvGmnpgb+1+/1cn98BVGU10WJeaikUwr/NEnFGKpd2SV7zTO2jAKkEZ"
    "xxC/glpxTxRwK0H+vqRcMNLgV4R5dtXj7oowFRZDYP+DfwVyBiZcwzRaVe9vQPVGA3yU9l+07SdoBXKKgYax18wgs1Gi5VvR"
    "EgCmGZDrXQmyAbvqoGmmHbe2ChMeygx3NChKAaH4BrNwh978GoBu7hVfLrJ33kGOtHSRHwX0QWuT8rp/XE5wPmOERGsXgsfT"
    "K1jBHqGo55WAMWmVTSN0derBkuLKmDfhQABRzJZrtieZcmvolvNnNbyEhskD+cbYoV2e/CziZ8N0DFrTC4JQcRuTJ1mHog99"
    "jZuAaORAHsElKQNazddmCsoAiKlSLCS5WP+5/5vi7f+FMGjEq4TnTZ3V0o42YX8F7IatXeeB44TWRsm33w0jo2FVNDMMxW20"
    "9pzQlPeM4KdssgpQ+3Uf+iYzeXIZsBqz1NQMvJdgU0OL/8jAGsTkS2P3W/ghmcvzBxyF38mIZNK3o/gzOb39RaWrX/4uL81c"
    "5AsPIVDJeSRUn/I0XtW4/c7Tqh1UKt+fTdvYWQ3RKFmIwF1/gdDsXl/PwLrFOuZ2IYyvYempto955nT7skswf429SFb+rZHW"
    "FU39tUDY4L26Ya5WzMHWz4qDs1zKT+unFhiW82ryURtsfZJNcIMBbIr736uVQyrAFH7+7gXOdCoziI2PaZGsyHqtNIEh0A5P"
    "oTBbblXgUsLpXDLzsxDLT/ogAAAAAAIRz5WD9Nejnf8NenVrroiS3GV8mXmd1XVVdnXBgQqAHp/E0foHwwgDAgrxuqQm7d4H"
    "Nc8zceQU7WDCtf3FLR/gmILG9LttY6acfYm/NuWRBXj2P9qyR+8r4o8tIxAotuLcyXgy53UK5q/pv3BOCjI0vNf1viObj66N"
    "0Ye5lIg34UKh+2J+rrU7z2m+2ULJQMKT9EYfMYrO+KQyR+8rqRLWiJM7QLNfZ8TtpJ0X9vLHgDyYyfeqzSvd2GJMoOIdsTjK"
    "Yz1NHnjI1JgOhC7E8yGg8ytcgcdxqA3DybgpJkTCJuCNxMFISFEiIeHroQXKHNgWszrd/59L1HgAh4gErCupbXihT8Tg4gis"
    "uB/k+cRAf4HyaI+g5lW3Qa/CLlgAFE14XCBogivX0UL4iJUuBh9ykKAt3kvKpVxnmY8y52sE4UUgbugF0d4y1V3fsQTeeODX"
    "mHUdI96FNVTheEvqZnBVC61cfkB3kQHB/WQcNJ/35EutA7WFiUGO1NwJjUwYQPrbx4hQFpbb5ZfF1o0Z1mUFcMJC15oT4okE"
    "PGCv8KvAl7Ym3uyxA/4z6/mdEgtVMKHZTUSbGXZcT9m/yVP5BwWRs31KWpLk/TutFLQFJLXvWRK/U9QR0/jIN2dNWslDG8qZ"
    "n9rTVOC3YHkWYjHFNrbT2wUM2TvXuXp5Wnwm81FK2Jtp2pMcwb74tnsAzeYoxD8zGbaO4VB6dFGjGzdnsJoKC03vNhS7ZrUr"
    "/9/guapbQYL3ICDpDfdrWkNQKwvlflBwQt+3eZkcs5B6TZfCPfRTHW8stTdQMiCAa8DRltpka5euwKcC9psql7E5b10E99rT"
    "ELHmsAX+CUltf6+kORJE8ae0rk2PvOHfDaKAsfCvjcZtZCVbHrjcegtGDNm/ORsI9ajB/z7rtylfBVl9zZpDUMisgXaRZCSf"
    "daP09SeJbFEQ+wlssI3BsUmSRMbgAcK7KsNqTx6i7H736Kc6t6ql5/+IpIhN23nU1WaZJQthYA702OgPq2s6na7fFZhoox1v"
    "HCXnnnTRqA+HQo+4en2lSgcgb8NnLJa3v8F3u0JFadcP+EyROfZ7XcumsexGDIfwUXJtmnS2KFqf2ueZEQ5x1yzwnrN6ucU+"
    "xULUNM4o6ac5avwihDR5/D4Kp0PgUan6xyBI/Rcee+SPdDcUPn2wo0HaZzDwKI4YLfYOw4NyBOTyLhJs8Y4BPXw1OUBOd/Fn"
    "ULzx+7rZibaPFxzIf0N699zGM2iiCNftyidN+iEyn5Nze8xbfIsbXATtgejov5PY+uN9h4UvK3oSnXfq5Ml74hY0JM0P555c"
    "TpaEaKIcFGluJczUSM3QnbqajdfJAw13sR0iqpQp4MHiP71nCpYKzhdmFLr00263M4ABYu4BGRK5iHVI7Ve0KJVbLH/C/DpO"
    "Pmt2gk1gn6+aTtk1Qdjj30yYQsrFTMCWi6xM05nnD/aB7DgOj7aObID00/iYAt1330V23eyXAJbSxmaA4GHll9jNtjQ+fAMW"
    "Lh+PzfXgekpcfEyQRC6Wy0Kh84LueUFdVZ/sn6VpXaETVyWoWhotFwyxaua2vIyCmRY5WfwofJnX56JsLKCCyWjfrftc/5Lq"
    "e0wHbdgNq6c0aVTA4NvSCX8ymtw4soBiOBzZ3lvLDAehvj+hs2M8l/C9060uJATWNEaZgf+2VHGjmquQJyottbWgX8qWYi+d"
    "Wa/tyfr43z6+t3EcdglS4LnwBX2sdziZGVWXDIpsFuoqvEBF5tl3ywvcsxXHqPyUZS6d+tfC4iv3yJFzxFa+xBJsN/k306wE"
    "SozhuL3eCUsvQ708UAzjn7Ds0g7Hh7idiSwI2qvrUm3x4cV3RJJWlHuAWIds9HeKc5EW69CdEaRi2p1mO1oistiERg0B8f6E"
    "DPrKWC8pf2bkscoX9rH3zNXKo/8ahRBKXvuYJ4CQKU5ylCIilvl/uHCE3WWeB6kgCeRLGNEs412g1ogIXpLLanx700OVsAGw"
    "qw3c8CtO19IV9kd8oFMLAMfMWgXyZkRH6tO1Zq+fLCU/n7oCN+aVOLZex9SMdUOzUbrt7+pH7J2NCwz8OFOj/p9KofkQ/4le"
    "zTfThAGkRCjDiCY7Yj3Iod9e/KPwdvILwlPXrlnBcibo7INbhA9MYZe7cNhb+SG71jdCxoCheqdd50Ft4f/xZtVgAFtUIEaS"
    "ki+DkL0GmCxNW/FBX358ooH/y5EvEGBle4S/3FktbkM6tXF3MrzErJMklipG5kDjWm2IxPqrSncdds9Ye/SuCOE7pjKjvNY5"
    "x9XNNcmS0d3J/sl/iWZqzNuSe0faQoP3ZzGPrzieJDCKRIhWXtmPkDMo/KeHUmwlKzigjmGwxGo66nFbM8ifbUaw7SB15mj2"
    "/jrHse1utW54Hfk0kMBBGW5TY24/7J/5xKSkUKxk/1Jh3uk8S1AtNumiuMFIZRUK4kLdHXhiBltWvXPeJUU3/mw+GFiDHJxF"
    "2RTWTi0CKXtX/vl/EOJOc8UQMq+WFMSP0TcVYSQ/iUmxnludge/jlQzgheY9Mnlg/eWgtS1ioqxyVmHCkVaYqHkrXcCMKIOs"
    "K4q9GPIDFCxXpoQA1xWUw63KKwDM8VrxdpqaU9Kh7OE+9A9TOIlE0y7NMILSWdHqr8wuIvVAQuyuH5VG/E4xG5gezYeVa94o"
    "ftV1n1XQrzD/lMgF28oOiRt9AAAGcpqEfgOnW54zFGYuimQfoksTrd8/sDNaguklLk+rT2b0bNiqy3a7e9dl4KSChOA8hJnN"
    "L4CRjqmf5m5JcLKABl/ZTAr9r0qzh2YBFfV9QhHZtP0tF4VeN/iFg2brjDH5equ/MMyobbRO98qRryTCIiW1tlxvSD/2m9Fw"
    "+rB5JpOOhUZGR69ilzJfqx86Fh3jlQCe1UsiFWpQ357VdTxnDfAdqiSdOc9l34molxGdpSMApdMOibE3jsMxe+YhaOjMxjDG"
    "cQkWYmhG8v0ehVmHOuAmnxpxEBrqGraUfKLS9+GJdFxbUV7/+mMvskp0SCv4JbtZA4pvV83glkv44iJ9Lgi4xlTdYkewa7Yb"
    "QHeHKuM8CSKUH1Aq/+/D35xW58+o/iOmRwHGd9jxH4GdLz/V+595yldOzcktsXOoNGQ1ESHMewMgbvJpmZ6aX3VU0mh+GrjP"
    "FFRu5hXzza+fxmxYFaxgZT2d+28I/wkGVRMHVgreJCSPfvYFg0ok+x7gqmv/ztsooK7ZnoyRjP6TxTds75IgRtvmjtk7mw9N"
    "Y+AYTat9AIfYZ7x0PLayld7tEjAczBGrVQ4ThWTzY2myjY+Dhh2+RMAo9+PFomCV8AHguVyXK9EpVlHc9AMtIueV4qvjrhXt"
    "AYLZGpAEU3D5KduEzaBidQj2irA9aiwGiCUCjddj8c5te1aY4ZXKSHvdJgA2Dlnccb5cQnLPdHbOMw4l1s5mJ2N8ENrwJuj5"
    "Uw7kvxSRlh4jgvj2Dut42C3NmpuYyVL5LV0SrSBPEGlQOaKK1B0hs06ZoXvV8N+5EmZCm0MJxOUKBqTR47QnPgituhdy6CPF"
    "Ei2wKWqkZTHCXa6xpDTzdqCrINrjpHtIspgyiQgCD3Ik8hERyf/cCzjrp3v7U/FaP0qxS991dnUUCBFzgJkDQZaMhuF82768"
    "BqtTzKrMnkuQlWuuDQ+pRFbsYA2BM250h/pUcGB/HYVttSBOQRcbUic9dunCj1DggSp2e7BpASX46QlHiHUo6sxQZH4UeTWz"
    "THRUHURy/ShT1JQ+WCx3Kq88U8VatK7Z23tYWjTyY9ilOkg0uA8wJrzbFH0/QL1OTO4dijvoymNUz9lCgGBCSskKlDRUnk9h"
    "YX4NO+dHehsP8D2ukzY9Ib5CP7MJAliFFgN33F6gOuTUwI22ijyJiuJxijGfM5VM9ZbNAIiIYb9aLlwTN6j7pfnux98pWExF"
    "3GNpUYu2PvgiuiYE0r6e/TlJPFeGfRLaQ8/NOqRdJ8t2JeWquWevz/eFOa7U557mK3/43U+ZNiaJ5RYZcHlFW6jvyzjgHd2a"
    "2LF3f+N2pAEvM/YF5mCrTQdyzJZDHjl7qVOypBN2tdPhigeOYQSl9bviMfmzjsrGNPmM5Rjeh70MGYikWAxdqPoVOlPyZ/Nh"
    "ra4kJ/i5md+7Xr9MPITMRGvSBL3b57FpnAvO03Ns956IGAAtZ/sRQjML9KjyTMj/5B91zz67Afm1SkiUnPvKMOD758vGL22u"
    "4j3tAC/zHOhpmqtXEORdQh1LiSGT91w4bx/mpiIDFPJaDJnoZn1FZNF6br1ftIFNtPGGtH1TuEc2zJIDtiq1KDl+1rLVwpVQ"
    "pjQdu7SvlOrNw2+HaEHWWiXXo7LWFKpIMOSyaC360+waTfN0ylTq7SikjoWfp4HmFDBY3YuHXkBor2c9Q4KJhS6om5JY49w5"
    "iz7IkD59DkH332lkIx/hNnOl2MzB/+2t9GjGthZKAq8qJblWPQiv5ViC/u/re0sOMYypuPX+YL+aP0H6H68AgvlzP7fuwYVh"
    "Pj6aR2t04+UF/ahJcEhuLDckxP63HWLOOHwEuU+zJ60kp+unRV1agJx3l1RAKB3T5o7LiF163AiGvn6j+5mF/JQdcXScSTpx"
    "dRBCzhZQtaFn4JS7kAxmUQCHgRVI8oPdnR/wSaenbEAzjkth44PZ9GHe6l4xtzsIq/7nQSgebgsT6xMH/6OBlI0i0B4lvQm0"
    "t+pDgIDs3wKWfRcxJkVbT+JYWZAHCYSunuGYTPGfN83JhxFILwGWsWiPnXGUZXk4ZPWaoIqOuqaahdO3QZVGWZwjm37STmOx"
    "3pY3KCfPkX3IR9J0duEPNV1VXqcj20Fmk0/ckERu8fSkSiyD6u+tcdrGLgeHbEjadntZoMyJDNw+TF7mZWM6jz0x5ZwkMAAy"
    "wmT4YZlIh2ehVg2682hK+T0Gx+RD0vxgyibZ4bEnn6Fj9WR/x6hNSUDsvlD0J37THcpRGeuZikMjMQWowRcOdkO5RP08Wf9/"
    "dmiPh61b5JgEvJfSA6a9QN2TPtODXfOZilpL/r4T4k05Ls3NqyywyCkooskT+W7CI978lzs8c4VaICYODCRiNzFYSeXe491G"
    "u8vh9Mk6wubrWwBgCw0vAuI8pR8KhDZkyR0xdZk3X76tAli7H3YulaTOyatW/LxyXHWY8GC9LT09lRlqu+hFVUO6W7rQSaQu"
    "Onyr99Gli1MkAPWXk3ZzdyqjE0MybtAMywNCAZNXEUZkW6kWEfFN3zrb5cxQYot/IcvSGI38E/inXj9mLFs3f6V8xWtQriic"
    "ZQ7b568tODXfOZilpL/uCTZkddJ3g3AyK22cCTsst5MhuUcA0/Jc7PHOHfuyCy3h4hg1SCRPMI5XtQnhmLzZYQHOyeSfVYxH"
    "t99MWtJ5V+rx8H1Z7wvg6Z4LLdLvdN8qANSTzbdrX5bkqxANoh12uAofYtMOk8+KPxujjDE6oqAYRGgZsDpMu0rN2TLw/AmE"
    "UqZuXB5Sem28HaqMpMDW+XhjrTo+/UEV6RmLvbIwAnocdJRXjYfrLXm7bM2pGbeZ7JtmJES2+WKWNUDSQC232gDw64FgW2qo"
    "/RsnYyxUr3CvEHjlReFzMhI5FRFwC2zZPLaKiRFZOQNPwGS5qRf1HQSmcS9zngt7sYCtxzrPLXzU+AFzkRUQzNzyBTfhZec9"
    "CkAAmEn49gES+4S5bAhrh277NwWHuztCqxu4EhdkqasKqXaWPikZSHocicDQROpUiJ/5wcu8kgdlimOGjHmkW2NYIkxNJb4M"
    "5FppMiWIKQi3qb1vbhs1HveCrixqLz9Dx3eaplaf7UrMhA+zx0EVnpiB9uq2GZnr2bDv3HPB7/72V9xAFLd36ro0MFx8W1hN"
    "do53hBtmtzLKX3mROvZuXQk8iVg5TmvxuZZitYdo89860SJbqcCQpbk2jlMXv6FFK2//pbkcoXlQviBrMUXR/7TI+ibJljbc"
    "omicoFtu5yuxTve4Sf4dZywQrC76MVwPmTKFHxhf0X9nDUXVsVq5fpKjfx1EctZ7drdUNWf/UksGKfG93mqZZB/aln44Cgj/"
    "LFHo5XLWisc50i1yy8PYNOv8NsTgkIda4t37u8N862hVlZV+50SnGuZN65llL7zInVWubVA0W6ZLgj0BjMUp8cPb+ItgxGJE"
    "DuYE6wSVoJ5xirbIqacS9dYwztaOqJ8pypdut642CStv6T7gSOMtlKsNv/2H0coEo1iDV8M2J/YCTDwJ+6Us6x2ildqSkqb+"
    "bv3GrIdWWbzZ+OMrakwd9KEBtqy+dvCNvjPeCZv0iL0GYaJSDnpAhpwrJ4klhrK9yp800n7cxXzIJojzbqmhZTcUNDSewABJ"
    "sqFfGYaR52m8/5U10TmJUxkozsXQoWjNRToiI+uCXXL+AtRJbfG9eXD1JbuVF5hJg3xjBw0WcgOTNYKbdcsz1x42Wivvgk0s"
    "zlWkmV9dcjxwcxmUqZQA8aZj28if+60iSUeD2jGOenxj6vd7oJXDBK7vim8dAVklUBlx2dRNk8b/aRQDjYUQ3mMxQsdiLk5+"
    "LInnWnyfMsEdYEJP4UFtCpbVl6u9qoGf6oFw3vh8LZoz4Li4YshnDVDQWeRVp1C4jW94TmJQxV9uo2Q0ElI1nANo5UGuZ5Du"
    "CWCVQCHkvk/zNawM7rENX8MmATRGWiAZdIQhHEDiaHjb422kmNnb7Tekl4aH3xA2FkgZDCwxek1Wf+k8Pr71MWRe2pjthdpr"
    "PPhr/l5UxbhJ/b/sGZWbE6qWrUNozTPTuQEPDFeqrY+pcyUtMyiSC60ZC+ux1XtBPmH9AnBx7xSErGinGRxtemy1aQXVmoZO"
    "hD7rgO7wNgAtW1X2znd6MxJpw5rEJpnQpaGeuFWuUCWqD6Vavfmm+3UgDOR984zktnzrSz9gabtwHu3NbEYXqu9pTG6slwQ8"
    "caKIk5yu6epoUolDr4sUgavMe5tvzoiKlOCY4WPyrWGzhBQidk7C+/dg+FOUGKImePh6Vo7GRX5P54pplSQDRG+EbnkBJGog"
    "H4AgAt+1yAk0j3H6XT8djHZYNnQS81XLZcfPC9ce3YrUSwPyWKaGg3O0e0UZ7RmpZtjIQ6pVmQC8JMz6smSJNI5Pv1fuWpry"
    "zvpd/vvxNy96azlr+XZuxsUJ+/sFNYI0g8lkOGyzXqat5G6eHVZAGwIce/ZNVyVPNlMwkjzQRKAnDxz+FW5J1uFSTBgHuVHy"
    "GfBe8n0/82b+foW4HI50hrtuGSeTiR9QZR2miJouFlg4CZC3EUnaKVtSG/gg30wy9jV4xw2gtCi/LWGzWxntKv7QK54K8RIe"
    "WcAnlRTeOsD4OZjCo5ez5zG0PENmYBS9I7vNLjM7PpaFmneE+SRXqirRZ6Yv8/pLeMW5ZzUCl0kU+TFKkxdWxGNYzQg7nzrx"
    "GtZDtxc8HGrcNzUwetjflEirVb9efdxcxMViknpiRzYa4s1GTTp+DJt+g4THVH9yCuxynVNrQ3PWfm7YmWgF9iPSIlZh/XVX"
    "6I5ScHRBbssUS6MhoEmXQn/vT6vclkOGyza6vycXT/B55+HHMrZI2ZUgMmV0JU4r+/2J8Ct74cDOKTcnncwIB7mGeFAr+AYT"
    "AN3H/iKNGs7PQi5jmBuDA0ptDkqoz5ocYmW170DFtvLBOVOTdSYWhbMh9dpDq1LXCsMvi2+lRMvxYz8nnP4RvEbTBAlmb9Ep"
    "yvuKqJbc0rG/vlgGpyNx9Njr89Q+JhxDXZSH2hF4fgjsdwTE+GHSf861nQwSiG0zRrRZ0NVFDp+nVLxmye1cx6LrN8tfEAeT"
    "H7M7Ao3UPELP3NxgAu1SkN5Xn4iffhJ6kkBGjrO+M3JDo+BPqa50ApxOm2+aBON476PTBbnAADOkTfqHi/8Eo79EljBwkWLA"
    "RKU+QhoJBIvJ//vicTmhk1ZR9ybgo8+xAu8xfd0eap+wYwV3PlIppUDcQhnsaMgRyUeWbrwR7ACU10Nt4F2UEjPTFOasPvz2"
    "7WzhhhEmHpUubTELYl5WH4QxkYwYlBge/YDdycK9N+jHhNUk0d0VvqrHX9h2TAvK1tPnZyEFuPtxP9ETqCix+kDbOFSZwTim"
    "eTjjDHjQdFEUDY17sTsZCLPSYOVFWFlSe0AJItj67/SaNcTY1EfqwnpFZUQSGE/P8MXFbXKQHg/Cy+3imPnhUyEDWHFFIVeI"
    "CUJL4/aiLWJtAaSQvVclc3SRkdioLt+fMa39MTXcbw08DF69uPR6tWXUE+G6A4Rz5JbiJ0emfV1dKk5iEjHadmK7sfyt5Xuh"
    "Lq6+bMoP+fcm8vk7DMRsnhi463ECvQjfvvFSPogz36natSFepGP5gEXBlf34aI6tkTZ6QbRaf/fbpLgAEXpS/VcHAJK3Vesc"
    "B2PH80wj3sse8j4380ROkcoO7so5dKR0ONpNNoxxGpZ9Kmm47x2LSLtcEK9IHR+rPMVN+vxLIVTwG4flJ3gQgfJJltRpUeen"
    "aPMEWg/bVYNvZvGwaxPzDlrWbGmrVslMiTqRnwP90PyvXX378+F9/IODC0PsY+bf4OidzkkgAZUd8wT+3h9WbUvgr2qYcGnR"
    "hN/cEcwOW9VMAtFn/TEtU98y9S/GHZuswAWRMubUD2DDjMmyMP/XtlJDzUQe3DgFztn8F2vydkTmqESlPOunoD0TGmBFEwf4"
    "8by4PMAshkZntAKwfKWPz0Gu4obBZhbDqMEmkFXR623w/aViNTOEqnZTw0s9/aYaMiKDdm7SrcmvzdRTE3xdYRs/9uhozh+q"
    "ad+tJzL74pbdtFdQoxkQEXv+3jHKrj9iEcGBdDq2JxXmt0Irn/podjmBGjU/jM3lkWPsM+XdAAAAAAAAAAOSmekX/NsyDvQq"
    "Z3WgcAMinHmpyP5F0BYucONeHdZrQA2gQxERsptiQzEAAAAAAA/l3HHr4cK0BbnTAU9y7fwKZFMQbM6MdJVepkI+lsRSBZVY"
    "SOVWXxNzYnpHjDNZ24fY84Z43JK3nGhVrSi6o8m1320Qk+Zp0nPbiVac6bmfnWpThjJMlnUUxwI/EQirdpnL/S0mRo1kyUw9"
    "VnVMFCRfDmIfZWZNKtUfnlOfGR5uby7M0nUvyrHdAGD7M9l4XBspmKy/bYFx8L+QZCA89SiZZA/g6H3LHHzLZgqm8J+9KlIy"
    "of8Bag2LOL9hKbP4buBxnjpyxwE34AEULKQ5OIpUL1KsHVFcz3Nm+1QtDtkg3S4YgIk5R8wvgX4OR57C376yAvIDyKNhHE3s"
    "qe1j4Uvd87laE1bGlJKt3H/gkYhFU31kyL6WkuQ93Clmil6V/DwbhvvmpcbSOlzYC3KvrAA7jqTdyebNmj25KqT3P3fdFDMh"
    "dOpgg0f6C/k/iX2DDV6H0YJf+B9hGs95XwCcLgYMOPdjC++c36G+pzjzR3t8PnVL2JX+j+wb68BvSgr6FkfEKbMuwnhMVu60"
    "32e3UVnzGFupfwBuydMT/Jx77FHEsGPGTHt2Mz5z8YlIR2XQajUj4Jz7hfmpPZgztcOuMLbAnytiX0udrD/W1lCQ4zBIC8w/"
    "jBFCLP1mzOM7UkKd6ntoN3/Gyk60aYni2x4UZdYr6txuf04FxV9q6kYHPIid5AjPv3NDg3jmariGQgD2TUrvVKqzJjYgvQyJ"
    "/w2SsI+17c/JfbN2j03ertXo6Gl5pW1neG+HF7on0tTf/TCoptMufD4rx4Puw0A23Ah62Xx6QIKLWds0t5GcXs3dAENOwCxN"
    "7v0cS3o7wmuf8vap+G0cKp5SeU1nIuQ3oej65uKH9MOjckcPyCp9NsRzwpM4NJaqF0ymyLQEHot1z0NEiCR4kMfLGHPaG74W"
    "WONOB4UMM1sTbevdx/WkvyxPTBRHOPgKYw/MU8PiHVhaJCMv2sVuAuDE7phSsO8kRp3K3z4bYyevmHWPdwuAihgoKnDOVmPY"
    "CGgY5u6ZlX1iGtfgx2yuxYxYqiTpPj8Zg/C+de7bnHHK34YJaEDRuskem5AYp559H4c7JXZwp2mhmhfAhqt+1KnsgdONBi/p"
    "4oj4RHxY5zvKYSEHuCUjnPZdKn63a7GEClxnFtCqhuqjXiag+p/g1R4ooTTgDJL3s9/YZv+jF2y4sj+XTunHTCMZH22ohV8f"
    "MKMKmcd1pAahO5iHY36nNUGl1b4rpunb0wOXoADphE+RUSfdFGRKjeMDKIoVuyZ/95JpNSfqk9jUyt3Zsqxo6RCz6WKFwWhc"
    "4IxYMVPsfdm4AVvadVPfWQ5BqDhJKoBiDPZOsHsIcIN2kRxIskty1zKWDaDs0VEtPA+g2tuC+Bu/YzPXgKsyT+Q3FU9OaYmu"
    "KD4miZheQPhtBZgdI19Lt1CSAuwZXHAbWeOonfqo/h/s7advfUo8SGdftHc+sJMeXBW3DMewu81KcAXKLNURPlaEhkuKAP0m"
    "lSjg8RXBE9+i43oLlS4tf48Gc2KnDN3hnTnAFulFBRVLPfZ1kHAyAELwwK6Ne1lbXqo2ELJe5SYT4kVN5DFGn8wS1r1w0vxa"
    "Wk/KK3rPCMhc/1u75XH3tEtmlYgaQtif1ik2QKxUP4pHUQFa0dL+mu6mCSz558jl8vwCFIxAErpHYVz02F7UgmMVcvIMfVhJ"
    "M0QED5moaK39CdVhWb0/dVqVQwHd6mm7c7jexZTieHPV6viT22PnXS9e95OUCxYjeBzxuYjx9ahZVeAN80tqtPagxaI+o6uA"
    "c4y8p3hvJGZzcNyvHgaG0sS4A1iTZ3yU4sDdIGkJGuAOt0XbLEKlsIVisEhfr74J0E8TBZr6+JK2Z195ge0rRedGBHWC8xJQ"
    "YZNWTzW5NyD2IUSujZcbxwhEP5mFkSmVgsJXFFkyO03KuCbNcACh3Zs6z9IcfomyY+nb63gm8V8wqP5Awe5t6lyXNCMK2ecq"
    "Xhn0PP35ZZxKgY11JA0WfXTRFWgQUrOhs1S+uIWppr1kzbOQK7kY1CFFTCY11mfphyyD3xLrCCGy6Uz+/O4Ri12MxYouvf6M"
    "t8rN5tSVmXB0z74QCxiZDuug/pdVBzLrsOzU927pzV1rTYWg6MyNQgIl2VQ9SCCmSySgMlDlu+WLXly0cOWVNYSIyWM29nu5"
    "IBYd2RJufoTUQLFo1D+eWNJGVut9xXgcSO6OdDRguZEd0jZp5r6ohnrMrPVSAAPjYAoIJlLQP5fzMYjnYLp3Wfv8SJCcpw5t"
    "cgiUxdzO9GnGEY5IzJZLyfu8+X62zSotPqCXuTqp1PbmDW86Lac/B966uUUf7mezaLWWcuGcgCmJw5CEJ+2FwBbGP4cWJohL"
    "zoIFdtWzrP6GxipRf2arWe3IHE1Spx0/jpXt7JvK15KcdxXZs6Q70aZ1gZ+0tUbgZ/syzgANTujcim+bS/TMUEaYP9cdphsF"
    "d+FLBWfAEG4zcxk6J6Mm2dabyF+oIdK4MBJ8ZFazp/z1kh/nya1sEr0K0jnn4cXbG2zB9nTo+8K9s/U/V+Pp20LuLKtGW3HH"
    "64gwmf3Z6BSbxkAUcCFcfX89tK72T1//nUVGGB2WjzC+6DWQ2e+mpS18H0hqFjOihiSTHKnXdbouKFoO6bvnB6zcCP6o4EXR"
    "gNG2KfIhNnVJ+MVgNMNyxM4XCpSWbXpYCRjyeeztSjhvFBIInPgUTnsz20rlr1KT8I0BkPJ5iolhZiTaaGOFRWXZBNPnqJHp"
    "XryQocgZw58aMSx1me8EGoJYMUEjsPiU+5hT89xfWuZ3/hEiQNp76AKa5FFfMq9NxbzUsiScxw/E2cq5HEbg0a/ezX2R+dmN"
    "cMJPTHLAa4XmjArmJ4ryeY72L1eBfmVkH3mjiyySxLfV5YJvgxzq7EV3fND59ooripKTNjwuHChuu+1mhWmNkvqx4V1v/OCU"
    "3atkB6C9AaElFH+slUBH9iaXNFS9lkKdrasMnWtGgqrjvaB3l0I4oz+8mHoTgaexPlVJRbLD92tz1PwuBfoGlNA0MGxvnIKm"
    "MsLYJGmJsfDIQHreepZSadREIEXu68+LXg7FeT6qy40lbmAjdVnKuic8agWjKVmG14Jmv1cuovPnUau2QYe/qs9r5caxjLrE"
    "X4lPajpUwzB/RwtO7OhyvsPwujrIQyifKxPu+USAI1KfyW2l7BNT67iD6GeCvtMxujxO9uKQ6uIYb7/yJqN0aZOoY7x8cvZi"
    "dKuE3rKi4Mxr9iIcU+47JLjOxHW4ngTGhy/gRyII8E6z5mQ8SmO8eW9PwcDccTWdU+5ocQyMRZmsMlZYNR0tBgzguo5ik15N"
    "cG/gCWBt+l11bcs8x6kjrIIDDjLw2OsiLhDkvO4rCi2+8fCDOhUckzu2eB/t/h4TmZykSECvUAPoEb44A7g/cVjscHVSYO69"
    "zAh45DiZR/EgNPxYBLr3gZhPkvYw02cnrHV11AVBP/2fv0oD4NRYv3mGYKdTRHxbh0IxUq48yd1u456MbMD0HOKhlAMXIvrf"
    "wqQ3/mbt+6NYMRiN36U/rGOGOkDzW8jwPZUigrVXq/oZktHqxPb3ox3urNscb8jw86VhQbu58H3ndiuiTm3V9e/XxvHJLQJ8"
    "uSqdsscwnRabempkpYbzLSOudIp8U2WZZdcscaPUtzVuPmUusJfu5N5j0/qjH4n/N0wNXSOgjSx9oYAWgRYQhWC0T5R1Tw7X"
    "YHHGHBngIBVUHG6JrdoboqcSGnyHYVWj3GqjR6vHvikyImC3wMBnq9JBnpFJIAKgY5aISP71G4CpLUK6IAFR1kqvziPAgFip"
    "Bo5G3Q3o9fElVa6mgJXZbNi9pKMzbagg4Z77yVAdyUsDFiSR6ASdzlS0tnUP41qxiSRJD2CitFVSyCsTuCBLFGfkGMTlfwP6"
    "FA0iMBML53z7HfCF6tUb86zRhBz1e+zO8vx/qZSg1OxAmF6XqLuPQeEL7t2CNnSS0RPTFjorTJseiNcU+y3WZqBHOhMWKIim"
    "c+g3H+f72osNrEZyytxAFDfmUH0acCK7QcdZPqLUoVSXe1AJYkwTtwBsC8hKZhR7leygF3OjzFf4QPboWfQA0xIYFTTZrB7n"
    "ehV21wds5ccyZxxrCJpYWZoUbSDCdcCt4RFOQATdLhO2UGQgOurw6ZEAC1f/RKgLQ2F/1Gf7tRfbJxyOsdd/2hkzP+8QrZcs"
    "2k8gx2QJtGLD6l1ZEExzD8dHz6HpNy9C5g2yEtO6kTJRNxL5MYUN/8eQu7AEriEOoHEd3FDDPidoiErKe1ZSlgBSdHemWUPS"
    "dVMM8bZSSlu9T17ZBUUImljpoFldoUzaPol+ifalZt1CXmX+Hc+CMCWjBRjGYGVuZ0dUAfpwSDGg77u28PzYYdFdK+LJ23rq"
    "zlDX34Rqg/4BpMA0iv0xrmagMZmozRLG5uvXOhjiQf5qqvhy3EuMu27czQqHXEQh945tyDc2MZiCUh+ntfP+9C/AAZgFUWb8"
    "kfIPokP7f7V86LNdNxeY2ckZlNZsQZfTTcXgqFHXurxOhjrevQKMF3FYdEu1/tQP5VB84G8x0L7cEtGTpEwnl8nPRfkh2uA+"
    "G+kiNtuRmJeC6ImC3oN7sdzhgR4MEvbzLfMehkiBKbPPvd8M0giULUljDcqTc4vzEaLwWLE1tujaEKW4TYhllsc5mAvXhL7U"
    "FGcjHjIVn13Kx5O4gDHN56GVeUTpJniazhGtC/1pHVqDsFECrmIK3Obboq9mUOEHbobOWw29TEbPFiikE1pAi9qIG+1eSU3q"
    "0Hyt04pbuSCKVBL26uIPUKaodld8XoRmhS7Y3Y1Q0SqLmudWeg8zRk1UjV/FPttJaa0sQ4rsTsSM3otULhR8S79LSsr4EZvj"
    "+aV4r+jD0MehDbdfil/0AsNgMrfUqPZ901pgwwRcnxStYRTzixj2lL3OGgXPjtl4oxly7lryEC5SgknXJ8wpot8SLHYR98Fo"
    "u0BWGa+7Nunra6SmRx65NbZ3zKqN2gXHVT/eVgsnxHaHsjxOR95ydMgARi7T82IoqcADqocp7Bt+XOTnWu6IhPuiXgaBzudl"
    "wuTw7rVKGnkzqMC1Ag6hemfYn5LBgR4bkPVtIHd+jHRvBGl+8Z+7zFZ8Io8YzE2KtaMDUzSPm/c2eC0zXm9soJzWY/r6hxLP"
    "sGF2sFT2IP/bapy1CBg6dk2CEzGZe/ZfjwXwv+DL5p0oyAL0IYbqvSkE0PPN6iINZY+tKXSWgD/gPTmQWYNmerGBmS34Flph"
    "ckajdOByaqX+SOGuFxZRWLgHxyJxXzdevXJ1gCO/H9Fn/DPTVZAehqWlgSesbZfXSuCyAOfiXO1txLfzgQrkmgLx/IGYCgGs"
    "Yz91+6PAk7P0diYsxA4hT5ERqfkNOHotQPlzeEQdaMgSkiPZ4Dm2pycYLNq1SYRFkMYFEHhTKqMRqZX7uPdpBX8r8Cbif1Zi"
    "sQySq+MYrMtzCkefjIfm6Vs1mhMMC7vdFNl5FeXzlNwZRLULh/+RYE/A3ELYkOUchxL0Vh3RcyQl5/WtKTR5Dg7c7eqv2tNO"
    "4A+RGDh9pOjDdj3Jr1qrxyAiJzVePOZg/ws+PFXhonbBmwOjM+XcfaZswlYk36ZP4EnICMiR+TanCYw/6xAI4HxHJ/EzD0Zu"
    "Wt2XePWv9DOj32j5v/GwvmBIHU8lcz+Aw8qdWZrxbDHuk0uvtE1V9Ei1aOMg3oqs83GgV6px5XOAAAifXZzcqYuWCIGD/XRB"
    "AXNEBfMXRLdxBerETGFsRYxzsH9yWUx+9zdK64ae1v2NaO9AVi7Am3kvdghJZ8jJC/mzMV0kOECh+yPTFcHJKqsBWR2r5xJN"
    "60nwQV0QUgUq24lHNcISV8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
)

with st.container(border=True, key="project_header"):
    logo_col, identity_col = st.columns([1, 3.8], vertical_alignment="center")
    with logo_col:
        st.image(io.BytesIO(base64.b64decode(NMIMS_LOGO_BASE64)), width=245)
    with identity_col:
        st.markdown("""
<div class="bq-project-university">NMIMS Bengaluru</div>
<div class="bq-project-title">Financial Analytics</div>
<div class="bq-project-meta"><span class="bq-project-group">Group 09</span> &nbsp;·&nbsp; Division A</div>
<div class="bq-project-members-label">Group members</div>
<div class="bq-project-members">
<span class="bq-project-member">Govind Shiv</span>
<span class="bq-project-member">Suriya Vinodh</span>
<span class="bq-project-member">Aakanksha Chhokra</span>
<span class="bq-project-member">Fatima Iqbal</span>
<span class="bq-project-member">Gauri Kunwar</span>
</div>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_port(r,rf,cap): return a.portfolios(r,rf,cap)
@st.cache_data(show_spinner=False)
def cached_ml(r,test_pct): return a.classification(r,test_pct)
@st.cache_data(show_spinner=False)
def cached_select(r,bank,maxlag,contemp): return a.ardl_select(r,bank,maxlag,contemp)
@st.cache_data(ttl=1800,show_spinner=False)
def cached_yahoo(start,end): return md.from_yahoo(start,end)
@st.cache_data(show_spinner=False)
def cached_vol(r,bank,window,decay): return a.volatility_models(r,bank,window,decay)

def csv_download(df,label,filename):
    st.download_button(label,df.to_csv().encode('utf-8'),filename,'text/csv')

def money_pct(x): return f'{x:.2%}' if np.isfinite(x) else '—'
def fmt_num(x): return f'{x:.3f}' if np.isfinite(x) else '—'
def format_perf(df):
    result=df.copy()
    for c in ['Cumulative return','Annual return','Volatility','Max drawdown','VaR 95% (daily)','CVaR 95% (daily)','Exposure']:
        if c in result: result[c] = result[c].map(money_pct)
    if 'Sharpe' in result: result['Sharpe']=result['Sharpe'].map(fmt_num)
    return result


# === Interactive chart components ===
PALETTE=['#2563EB','#E11D48','#0EA5E9','#8B5CF6','#F59E0B','#14B8A6']
BANK_COLORS=dict(zip(BANKS,PALETTE))
SERIES_COLORS={
    **BANK_COLORS,
    'Logistic regression':'#2563EB','Decision tree':'#E11D48','Random forest':'#8B5CF6',
    'Buy & hold':'#2563EB','SMA crossover':'#E11D48','Momentum':'#0EA5E9',
    'Maximum Sharpe':'#2563EB','Minimum variance':'#E11D48','Equal weight':'#0EA5E9',
    'Rolling realized':'#2563EB','EWMA':'#0EA5E9','GARCH(1,1)':'#E11D48',
    'Actual':'#2563EB','Fitted':'#E11D48','Residual':'#8B5CF6',
    'Efficient frontier':'#2563EB',
}
def series_color(name,i=0):
    return SERIES_COLORS.get(name,PALETTE[i%len(PALETTE)])

def _vals(x):
    return [None if pd.isna(v) else float(v) for v in x]

def layout(height=350,x_title='',y_title='',legend=True,**extra):
    out={'height':height,'margin':{'l':46,'r':24,'t':24,'b':48},'autosize':True,
         'colorway':PALETTE,'showlegend':legend,'legend':{'orientation':'h','y':1.02,'x':0},
         'hoverlabel':{'namelength':-1},'xaxis':{'title':x_title,'automargin':True},
         'yaxis':{'title':y_title,'automargin':True},'hovermode':'closest'}
    out.update(extra);return out

def show_chart(traces, settings, key):
    st.plotly_chart({'data':traces,'layout':settings},use_container_width=True,
                   theme='streamlit',key=key,config={'displaylogo':False,'scrollZoom':True,'responsive':True,
                   'modeBarButtonsToRemove':['select2d','lasso2d']})

def line_trace(x,y,name,i=0,**kwargs):
    trace={'type':'scatter','mode':'lines','x':list(x),'y':_vals(y),'name':name,
           'line':{'color':series_color(name,i),'width':2},'connectgaps':False,
           'hovertemplate':'%{x}<br>%{y:,.3f}<extra>%{fullData.name}</extra>'}
    trace.update(kwargs);return trace

def line_fig(data,key,y_title='',height=370,range_slider=False,extra_traces=None,steps=False):
    if isinstance(data,pd.Series):data=data.to_frame(name=data.name or 'Value')
    traces=[line_trace(data.index,data[c],str(c),i,
              **({'line':{'shape':'hv','color':series_color(str(c),i),'width':2.1}} if steps else {}))
              for i,c in enumerate(data.columns)]
    if extra_traces:traces+=extra_traces
    xaxis={'automargin':True}
    if range_slider:
        xaxis.update({'rangeslider':{'visible':True,'thickness':.113},
                      'rangeselector':{'y':1.18,'yanchor':'top','x':0,'buttons':[{'count':1,'step':'month','stepmode':'backward','label':'1M'},
                          {'count':3,'step':'month','stepmode':'backward','label':'3M'},
                          {'count':6,'step':'month','stepmode':'backward','label':'6M'},
                          {'count':1,'step':'year','stepmode':'backward','label':'1Y'},{'step':'all','label':'All'}]}})
    show_chart(traces,layout(height,y_title=y_title,hovermode='x unified',xaxis=xaxis,margin={'l':46,'r':24,'t':67 if range_slider else 40,'b':48}),key)

def bar_fig(data,key,y_title='',height=350,group=True):
    if isinstance(data,pd.Series):data=data.to_frame(name=data.name or 'Value')
    traces=[{'type':'bar','x':[str(v) for v in data.index],'y':_vals(data[c]),'name':str(c),
              'marker':{'color':series_color(str(c),i),'line':{'width':0}},
              'hovertemplate':'%{x}<br>%{y:,.3f}<extra>%{fullData.name}</extra>'} for i,c in enumerate(data.columns)]
    show_chart(traces,layout(height,y_title=y_title,barmode='group' if group else 'stack'),key)

def horizontal_fig(series,key,x_title='',height=350,colors=None):
    data=series.iloc[::-1]
    color=list(colors[::-1]) if colors is not None else ['#2563EB' if v>=0 else '#E11D48' for v in data]
    show_chart([{'type':'bar','orientation':'h','x':_vals(data),'y':[str(x) for x in data.index],
                 'marker':{'color':color},'hovertemplate':'%{y}<br>%{x:.4f}<extra></extra>'}],
               layout(height,x_title=x_title,legend=False,margin={'l':150,'r':24,'t':15,'b':44}),key)

def heat_fig(data,key,height=330,correlation=False):
    z=[_vals(data.iloc[i]) for i in range(len(data))]
    text=[[('—' if v is None else (f'{v:.2f}' if correlation else f'{v:.0f}')) for v in row] for row in z]
    trace={'type':'heatmap','z':z,'x':[str(x) for x in data.columns],'y':[str(y) for y in data.index],
           'text':text,'texttemplate':'%{text}','textfont':{'size':14,'color':'#14284D'},
           'colorscale':[[0,'#FB7894'],[.5,'#F3F6FC'],[1,'#6CA3F7']] if correlation else [[0,'#EAF1FF'],[1,'#6CA3F7']],
           'hovertemplate':'%{y} × %{x}<br>Value: %{z:.3f}<extra></extra>','showscale':True}
    if correlation:trace.update({'zmin':-1,'zmax':1})
    else:trace['zmin']=0
    show_chart([trace],layout(height,legend=False,margin={'l':86,'r':28,'t':10,'b':75},
                             yaxis={'autorange':'reversed','automargin':True}),key)

def donut_fig(weights,key):
    show_chart([{'type':'pie','hole':.66,'labels':list(weights.index),'values':_vals(weights*100),
                 'marker':{'colors':[BANK_COLORS[x] for x in weights.index]},'sort':False,
                 'textinfo':'label+percent','textposition':'auto',
                 'hovertemplate':'%{label}<br>%{value:.2f}%<extra></extra>'}],
               layout(340,legend=False,annotations=[{'text':'100%<br>Allocated','showarrow':False,'x':.5,'y':.5,'font':{'size':17}}]),key)

def frontier_fig(front,metrics,key):
    traces=[line_trace(front['Volatility']*100,front['Annual return']*100,'Efficient frontier',0)]
    for i,(name,row) in enumerate(metrics.iterrows()):
        traces.append({'type':'scatter','mode':'markers','x':[float(row['Volatility']*100)],'y':[float(row['Annual return']*100)],
                       'name':name,'marker':{'size':13,'symbol':['circle','diamond','star'][i],
                       'color':series_color(name,i+1),'line':{'width':1,'color':'#FFFFFF'}},
                       'hovertemplate':'%{fullData.name}<br>Volatility %{x:.2f}%<br>Return %{y:.2f}%<extra></extra>'})
    show_chart(traces,layout(365,'Annualized volatility (%)','Annualized expected return (%)'),key)

def roc_fig(details,bank,key):
    traces=[]
    for i,model in enumerate(['Logistic regression','Decision tree','Random forest']):
        roc=details[(bank,model)]['roc']
        if len(roc):traces.append(line_trace(roc.FPR,roc.TPR,model,i))
    traces.append({'type':'scatter','mode':'lines','x':[0,1],'y':[0,1],'name':'Chance',
                   'line':{'dash':'dash','color':'#9CA3AF'},'hoverinfo':'skip'})
    show_chart(traces,layout(360,'False positive rate','True positive rate',xaxis={'range':[0,1],'title':'False positive rate'},
                            yaxis={'range':[0,1],'title':'True positive rate'}),key)

with st.sidebar:
    st.markdown('<div class="bankquant-brand">Bank<em>Quant</em></div>',unsafe_allow_html=True)
    st.caption('GROUP 09 · FINANCIAL ANALYTICS · DIVISION A')
    page=st.radio('Workspace', ['Overview','Portfolio optimization','Algorithmic trading','ARDL & lambda','Volatility modelling','Machine learning'],label_visibility='visible',
        format_func=lambda x: {'Overview':'◉  Market overview','Portfolio optimization':'◈  Portfolio optimization','Algorithmic trading':'↗  Algorithmic trading','ARDL & lambda':'⟷  ARDL & lambda','Volatility modelling':'∿  Volatility modelling','Machine learning':'◎  Machine learning'}[x])
    st.divider()
    source=st.radio('Data source',['Yahoo Finance (daily adjusted close)','Upload historical returns'])
    uploaded=None
    if source.startswith('Yahoo'):
        period=st.radio('Historical window',['Since January 2021','5 Years','1 Year','Custom'])
        today=date.today()
        end_default=today-timedelta(days=1)
        start_default={'Since January 2021':date(2021,1,1),'5 Years':(pd.Timestamp(end_default)-pd.DateOffset(years=5)).date(),
                       '1 Year':(pd.Timestamp(end_default)-pd.DateOffset(years=1)).date(),'Custom':date(2021,1,1)}[period]
        if period=='Custom':
            dates=st.date_input('Date range',(start_default,end_default),max_value=end_default,min_value=date(2000,1,1))
            if len(dates)!=2:
                st.info('Choose both start and end dates.'); st.stop()
            start,end=dates
        else:
            start,end=start_default,end_default
        if st.button('Refresh market data',use_container_width=True):
            cached_yahoo.clear()
        st.caption('Yahoo Finance via yfinance; delayed end-of-day history only.')
    else:
        period=st.radio('Historical window',['5 Years','1 Year'])
        uploaded=st.file_uploader('Upload Four_Banks_Lambda.xlsx or a CSV',type=['csv','xlsx'],
            help='Date plus IOB, Bank of Baroda, PNB, Indian Bank. Use Returns_1_Year / Returns_5_Years sheets in the existing workbook.')
        units=st.radio('Return values',['Percentage points','Decimals'],help='The supplied Lambda workbook uses percentage points.')
    rf=st.slider('Annual risk-free rate (%)',0.0,10.0,6.0,0.25)/100
    st.caption('Group 09 · Division A')
    st.caption('Academic analysis; no live trading or personal investment advice.')

prices=None
try:
    if source.startswith('Yahoo'):
        with st.spinner('Loading adjusted daily closing prices for the four banks…'):
            prices,r=cached_yahoo(start,end)
        label='Yahoo Finance · adjusted EOD closes'
    else:
        if uploaded is None:
            st.title('Upload project return data')
            st.info('Select your original Four_Banks_Lambda.xlsx, or a CSV with Date, IOB, Bank of Baroda, PNB, Indian Bank columns.')
            st.stop()
        r=md.from_upload(uploaded.getvalue(),uploaded.name,period,units)
        label='Uploaded historical return data'
except Exception as e:
    st.error(f'Data unavailable: {e}')
    st.info('If Yahoo Finance fails or is rate-limited, switch to Upload historical returns and select your supplied Four_Banks_Lambda.xlsx.')
    st.stop()

st.markdown(f'<div class="bankquant-header"><span>BANKQUANT / GROUP 09 &nbsp; • &nbsp; 4 NSE BANKS</span><p>{label} &nbsp; | &nbsp; {r.index.min():%d %b %Y} – {r.index.max():%d %b %Y} &nbsp; | &nbsp; {len(r):,} common observations</p></div>',unsafe_allow_html=True)
if page=='Overview':
    st.title('Four-bank financial analytics')
    st.write('Historical risk, return, inter-bank dynamics and next-day direction for four Indian public-sector banking stocks.')
    individual=pd.DataFrame({b:a.perf(r[b],rf) for b in a.BANKS}).T
    cards=st.columns(4)
    for b,c in zip(a.BANKS,cards):
        gain=individual.loc[b,'Cumulative return']
        vol=individual.loc[b,'Volatility']
        # Fixed bank names/tickers and computed numeric values only.
        card=f'<div class="bq-bank-card" style="--bank-color:{BANK_COLORS[b]}"><div class="bq-bank-label"><i class="bq-bank-dot"></i>{b}</div><div class="bq-stock-symbol">{TICKERS[b]}</div><div class="bq-bank-value">{gain:+.2%}</div><div class="bq-bank-detail">Cumulative return · {vol:.1%} annual volatility</div></div>'
        c.markdown(card,unsafe_allow_html=True)
    if prices is not None:
        st.subheader('Adjusted closing prices (INR)')
        pbank=st.selectbox('Show price history',a.BANKS)
        st.metric(f'{pbank} · last available adjusted close',f'₹{prices[pbank].iloc[-1]:,.2f}',f'{prices.index[-1]:%d %b %Y}',delta_color='off')
        line_fig(prices[pbank],'adjusted-close',y_title='Adjusted close (₹)',height=380,range_slider=True)
        st.caption('Adjusted daily close (including corporate-action adjustments), not a real-time quote.')
    st.subheader('Performance explorer')
    selected=st.multiselect('Compare banks',a.BANKS,default=a.BANKS,key='overview-banks')
    view=st.segmented_control('Display',['Indexed performance','Daily returns','Drawdown'],default='Indexed performance',key='overview-display') or 'Indexed performance'
    if selected:
        growth=a.wealth(r[selected])
        to_plot={'Indexed performance':growth*100,'Daily returns':r[selected]*100,'Drawdown':(growth/growth.cummax().clip(lower=1)-1)*100}[view]
        line_fig(to_plot,'overview-comparison',y_title='Index (base 100)' if view=='Indexed performance' else 'Percent (%)',height=440,range_slider=True)
    else:
        st.info('Select at least one bank to display its historical series.')
    st.caption('Index view starts from a normalized base of 100. Daily returns and drawdown are shown as percentages; none of these views are actual rupee share prices.')
    c1,c2=st.columns([1.6,1])
    with c1:
        st.subheader('Risk and return')
        st.dataframe(format_perf(individual),use_container_width=True)
    with c2:
        st.subheader('Return correlation')
        heat_fig(r.corr(),'bank-correlation',height=355,correlation=True)
    st.info(f'{individual["Cumulative return"].idxmax()} had the highest compounded return in this sample; {individual["Volatility"].idxmin()} had the lowest annualized volatility. The two measures describe different dimensions of historical performance.')
    st.subheader('Data and scope')
    st.write('Market mode downloads daily corporate-action-adjusted prices from Yahoo Finance for IOB.NS, BANKBARODA.NS, PNB.NS and INDIANB.NS. Historical upload mode uses the supplied observations only. Returns are aligned across banks; missing data are not forward-filled. Results depend on the chosen dates and source and can differ from your earlier reports.')
    csv_download(r*100,'Download return data (%)','bank_returns_percent.csv')

elif page=='Portfolio optimization':
    st.title('Portfolio optimization')
    st.write('Markowitz mean–variance optimization across the four banks. Fully invested, long-only, with no leverage.')
    cap=st.slider('Maximum allocation to any individual bank (%)',25,100,100,5)/100
    try:
        with st.spinner('Optimizing allocations…'):
            weights,metrics,ret,frontier=cached_port(r,rf,cap)
    except ValueError as e:
        st.error(str(e)); st.stop()
    cols=st.columns(3)
    cols[0].metric('Maximum Sharpe',fmt_num(metrics.loc['Maximum Sharpe','Sharpe']))
    cols[1].metric('Minimum volatility',money_pct(metrics.loc['Minimum variance','Volatility']))
    cols[2].metric('Max-Sharpe annual return',money_pct(metrics.loc['Maximum Sharpe','Annual return']))
    c1,c2=st.columns(2)
    with c1:
        st.subheader('Portfolio allocation')
        portfolio=st.segmented_control('Allocation view',list(weights.index),default='Maximum Sharpe',key='portfolio-choice') or 'Maximum Sharpe'
        donut_fig(weights.loc[portfolio],'weight-donut')
        st.caption('Portfolio weights (%)')
        st.dataframe((weights*100).round(2),use_container_width=True)
    with c2:
        st.subheader('Efficient frontier')
        front=frontier.assign(**{'Volatility (%)':frontier.Volatility*100,'Return (%)':frontier['Annual return']*100})
        frontier_fig(frontier,metrics,'portfolio-frontier')
        st.caption('Higher expected return generally comes with higher estimated risk. Frontier uses in-sample means and covariance.')
    st.subheader('Portfolio performance comparison')
    st.dataframe(format_perf(metrics),use_container_width=True)
    st.subheader('Compare optimized portfolio weights')
    bar_fig(weights.T*100,'weight-comparison','Allocation (%)')
    st.subheader('Historical portfolio growth (normalized base 100)')
    line_fig(a.wealth(ret)*100,'portfolio-growth',y_title='Normalized value',range_slider=True,height=410)
    maxw=weights.loc['Maximum Sharpe']; minw=weights.loc['Minimum variance']
    st.success(f'Maximum Sharpe: largest estimated allocation is {maxw.idxmax()} ({maxw.max():.1%}). Minimum variance: largest allocation is {minw.idxmax()} ({minw.max():.1%}). This illustrates the difference between historical risk-adjusted return and risk minimization.')
    st.warning('Optimization and portfolio performance use the same historical sample (in-sample), assume daily rebalancing, and exclude taxes and trading costs. Concentration and sector risk remain; estimated weights are not future investment advice.')
    with st.expander('Methodology'):
        st.markdown('Annual return = mean daily return × 252; volatility = daily standard deviation × √252; Sharpe = (annual return − risk-free rate) / annual volatility. Minimize wᵀΣw or maximize Sharpe subject to weights summing to one and the selected cap. VaR is the 5th percentile of daily returns; CVaR is the mean of the worst 5%. Negative values indicate losses.')
    csv_download(weights,'Download allocations','portfolio_weights.csv')
    csv_download(metrics,'Download portfolio results','portfolio_metrics.csv')

elif page=='Algorithmic trading':
    st.title('Algorithmic trading')
    st.write('Compare long-or-cash trend-following rules with buy-and-hold across all four banks. Signals enter on the next return interval; no future returns inform the trade.')
    c1,c2,c3,c4=st.columns(4)
    short=c1.number_input('Fast SMA (days)',2,29,10,1)
    long=c2.number_input('Slow SMA (days)',int(short)+1,60,max(30,int(short)+1),1)
    mom=c3.number_input('Momentum (days)',2,30,10,1)
    cost=c4.number_input('One-way cost (bps)',0,100,10,1)
    test_pct=st.slider('Final evaluation window (%)',20,50,30,5)/100
    try:
        table,series,positions=a.trade(r,short,long,mom,cost,test_pct,rf)
    except ValueError as e:
        st.error(str(e)); st.stop()
    bank=st.selectbox('Inspect bank',a.BANKS)
    sub=table[table.Bank==bank].set_index('Strategy').drop(columns='Bank')
    best=sub['Sharpe'].fillna(-np.inf).idxmax()
    curves=pd.DataFrame({s:a.wealth(series[(bank,s)])*100 for s in sub.index})
    cc=st.columns(3)
    cc[0].metric('Highest test Sharpe',best)
    cc[1].metric('Risk-adjusted score',fmt_num(sub.loc[best,'Sharpe']))
    cc[2].metric('Cumulative return',money_pct(sub.loc[best,'Cumulative return']))
    st.subheader('Moving-average analysis')
    index=a.wealth(r[bank])*100
    ma=pd.DataFrame({'Normalized price':index, f'SMA {short}':index.rolling(short).mean(), f'SMA {long}':index.rolling(long).mean()})
    show_signals=st.toggle('Show SMA entry / exit signals on the holdout',value=True,key='show-trades')
    markers=[]
    if show_signals:
        position=positions[(bank,'SMA crossover')]
        changes=position.diff().fillna(position.iloc[0])
        for name,mask,color,symbol in [('Long entry',changes>0,'#2563EB','triangle-up'),('Cash entry',changes<0,'#E11D48','triangle-down')]:
            dates=changes.index[mask]
            markers.append({'type':'scatter','mode':'markers','name':name,'x':list(dates),
                            'y':_vals(index.reindex(dates)),'marker':{'symbol':symbol,'size':9,'color':color},
                            'hovertemplate':'%{x}<br>%{y:.2f}<extra>%{fullData.name}</extra>'})
    line_fig(ma,'moving-average',y_title='Normalized price',height=405,range_slider=True,extra_traces=markers)
    st.caption('A long position is signalled when the fast SMA exceeds the slow SMA; markers indicate the return interval to which the prior-day signal applies.')
    st.subheader('Historical holdout strategy equity')
    st.caption(f'Holdout: {curves.index.min():%d %b %Y} to {curves.index.max():%d %b %Y}')
    strategy_subset=st.multiselect('Display strategies',list(curves.columns),default=list(curves.columns),key='strategy-compare')
    strategy_view=st.segmented_control('Backtest view',['Growth','Drawdown'],default='Growth',key='strategy-view') or 'Growth'
    if strategy_subset:
        chosen=curves[strategy_subset]
        if strategy_view=='Drawdown':chosen=(chosen/chosen.cummax().clip(lower=100)-1)*100
        line_fig(chosen,'strategy-equity',y_title='Starting value 100' if strategy_view=='Growth' else 'Drawdown (%)',height=425,range_slider=True)
    else:st.info('Select at least one strategy.')
    st.dataframe(format_perf(sub),use_container_width=True)
    st.subheader('All four banks: strategy evaluation')
    st.dataframe(format_perf(table),use_container_width=True,hide_index=True)
    st.success(f'For {bank}, {best} had the highest historical holdout Sharpe at the selected settings; its cumulative return was {sub.loc[best,"Cumulative return"]:.2%}, versus {sub.loc["Buy & hold","Cumulative return"]:.2%} for buy-and-hold. A different window or cost may reverse this ranking.')
    st.subheader('Signal history')
    line_fig(pd.DataFrame({s:positions[(bank,s)] for s in sub.index if s!='Buy & hold'}),'position-history',y_title='Position: 1 = long, 0 = cash',height=300,steps=True,range_slider=True)
    with st.expander('Strategy logic and risks'):
        st.markdown('**SMA crossover:** hold when the fast moving average of the normalized index exceeds the slow average. **Momentum:** hold when the trailing index return is positive. Otherwise hold cash. Signals computed through day t−1 apply to day t. One-way cost × absolute position change is subtracted, including initial entry. Cash earns zero; closing positions at the end is not simulated. Close-to-close data imply idealized execution at the prior close, without intraday slippage beyond the cost input.')
        st.write('Fixed rule parameters are not optimized on the holdout. Changing settings repeatedly after viewing the test can lead to overfitting; do not treat the best displayed backtest as a validated live strategy.')
    csv_download(table,'Download trading performance','trading_results.csv')

elif page=='ARDL & lambda':
    st.title('ARDL & distributed lag analysis')
    st.write('Examine own-bank persistence and how peer returns are associated with the selected bank. Change the dependent bank to analyze each of the four banks.')
    c1,c2,c3=st.columns(3)
    bank=c1.selectbox('Dependent bank',a.BANKS)
    mode=c2.radio('Peer timing',['Current + lagged returns','Lagged returns only'])
    method=c3.radio('Lag specification',['Fixed ARDL (2,1,1,1)','AIC selection'])
    contemp=mode.startswith('Current')
    if method.startswith('AIC'):
        maxlag=st.slider('Maximum candidate lag',1,5,5)
        with st.spinner('Selecting lags on a common sample…'):
            _,p,orders=cached_select(r,bank,maxlag,contemp)
        holdback=maxlag
    else:
        p=2;orders=(1,1,1);holdback=None
    try:
        co,stats,fit,mult=a.ardl_fit(r,bank,p,orders,contemp,holdback)
    except ValueError as e:
        st.error(str(e)); st.stop()
    peers=[b for b in a.BANKS if b!=bank]
    st.subheader(f'ARDL ({p},{",".join(map(str,orders))}) · {bank}')
    st.caption('Peer lag order: '+', '.join(peers))
    cc=st.columns(4)
    for col,k in zip(cc,['R²','Adjusted R²','AIC','Peer p-value']): col.metric(k,fmt_num(stats[k]))
    st.dataframe(co.round(6),use_container_width=True)
    show_coeff=co.loc[co.index!='Intercept'].sort_values('Coefficient',ascending=False)
    st.subheader('Conditional effect by return term')
    horizontal_fig(show_coeff.Coefficient,'ardl-coef',x_title='Coefficient',height=max(350,33*len(show_coeff)+65),
                   colors=['#2563EB' if p<.05 else '#94A3B8' for p in show_coeff['p-value']])
    st.caption('Blue = individual p-value below 0.05; gray = not significant at 5%.')
    sig=co[(co['p-value']<.05)&(co.index!='Intercept')]
    st.info(f'{len(sig)} return terms are individually significant at 5%. Joint peer F-test p = {stats["Peer p-value"]:.4f}: '+('reject the null that all peer terms are zero.' if stats['Peer p-value']<.05 else 'fail to reject the null that all peer terms are zero.'))
    if len(sig):
        term=sig.Coefficient.abs().idxmax()
        st.write(f'The largest absolute significant coefficient is **{term}** ({co.loc[term,"Coefficient"]:+.4f}); this is a conditional association holding the other terms fixed.')
    st.subheader('Actual and fitted returns (%)')
    line_fig(fit[['Actual','Fitted']]*100,'ardl-fit',y_title='Daily return (%)',height=385,range_slider=True)
    st.subheader('Residuals (%)')
    r1,r2=st.columns([1.65,1])
    with r1:line_fig(fit[['Residual']]*100,'ardl-residual',y_title='Residual (%)',height=335,range_slider=True)
    with r2:show_chart([{'type':'histogram','x':_vals(fit['Residual']*100),'nbinsx':35,'marker':{'color':'#2563EB'}}],
                       layout(335,'Residual (%)','Frequency',legend=False),'ardl-hist')
    st.subheader('Steady-state return multipliers')
    st.dataframe(mult.to_frame().round(5),use_container_width=True)
    st.caption('Sum of each peer’s terms divided by 1 − sum of own lag coefficients, only when the autoregressive dynamics are stable. This is a return-scale multiplier, not proof of long-run price cointegration.')
    st.warning('Contemporaneous peer terms use the same day and are explanatory, not a tradable forecast. Classical OLS p-values may be unreliable under volatility clustering; significance is not causality. No ARDL bounds test on price levels is claimed because the supplied data are returns.')
    st.subheader('Pairwise two-lag lambda analysis')
    lam=pd.DataFrame([a.lambda_fit(r,bank,peer) for peer in peers])
    st.dataframe(lam.round(5),use_container_width=True,hide_index=True)
    nonsig=int((lam['p-value']>=.05).sum())
    st.write(f'{nonsig} of the 3 peer-lag F-tests fail to reject at 5%. λ = γ₂ / γ₁. A positive geometric mean lag is displayed only when 0 < λ < 1; otherwise the geometric decay interpretation is inappropriate.')
    with st.expander('Methodology'):
        st.write('ARDL estimates current bank return on its own lagged returns and lagged (optionally current) returns of each peer using ordinary least squares. AIC selection evaluates candidate lag combinations with a common sample, no look-ahead model trading claims. Pairwise lambda compares a restricted own-lag regression with the unrestricted own and peer two-lag regression.')
    csv_download(co,'Download ARDL coefficients','ardl_coefficients.csv')
    csv_download(lam,'Download lambda analysis','lambda_results.csv')

elif page=='Volatility modelling':
    st.title('Volatility modelling')
    st.write('Compare rolling realized volatility, exponentially weighted moving average (EWMA) and GARCH(1,1) on bank stock returns.')
    c1,c2,c3=st.columns(3)
    bank=c1.selectbox('Bank',a.BANKS)
    window=c2.slider('Rolling window (days)',10,60,20)
    decay=c3.slider('EWMA decay factor',.80,.99,.94,.01)
    try:
        with st.spinner('Estimating Gaussian GARCH(1,1)…'):
            curve,summary=cached_vol(r,bank,window,decay)
    except ValueError as e:
        st.error(str(e));st.stop()
    c1,c2,c3=st.columns(3)
    c1.metric('Realized annualized volatility',money_pct(curve['Rolling realized'].dropna().iloc[-1]))
    c2.metric('GARCH next-day annualized estimate',money_pct(summary['GARCH next-day annualized volatility']))
    c3.metric('EWMA next-day annualized estimate',money_pct(summary['EWMA next-day annualized volatility']))
    st.subheader('Volatility dynamics')
    vol_sel=st.multiselect('Compare volatility estimates',list(curve.columns),default=list(curve.columns),key='vol-models')
    if vol_sel:line_fig(curve[vol_sel]*100,'volatility-series',y_title='Annualized volatility (%)',height=435,range_slider=True)
    else:st.info('Choose at least one volatility series.')
    st.subheader('GARCH estimates')
    st.dataframe(pd.DataFrame({'Value':[summary[k] for k in ['Omega (%²)','Alpha','Beta','Persistence','Gaussian log likelihood']]},
                             index=['Omega, percent-return variance','Alpha (shock response)','Beta (persistence)','Alpha + Beta','Log likelihood']).round(6),use_container_width=True)
    st.info(f'Estimated persistence α + β is {summary["Persistence"]:.4f}. Values near one imply that fitted volatility shocks decay slowly; α captures responses to new shocks and β captures the carryover of earlier conditional variance.')
    st.caption('Unconditional annualized volatility estimate: '+money_pct(summary['GARCH unconditional annualized volatility']))
    with st.expander('Model methodology and limitations'):
        st.write('GARCH(1,1): conditional variance = ω + α × prior squared demeaned return + β × prior variance. Gaussian maximum likelihood, α and β nonnegative and α+β below one. EWMA puts greater weight on recent shocks. The historical curves use parameters estimated on the full selected sample, so they are not an out-of-sample volatility forecast. Forecast metrics are conditional on the fitted model and are not guarantees.')
    csv_download(curve,'Download historical volatility','volatility_results.csv')

else:
    st.title('Machine learning classification')
    st.write('Logistic regression (Logit), decision tree and random forest predict whether a bank’s next trading-day return is positive (Up = 1; Down/flat = 0). All 12 bank–model combinations are fitted.')
    test_pct=st.slider('Chronological test holdout (%)',20,40,30,5)/100
    with st.spinner('Training 12 classifiers and calculating test-set feature importance…'):
        try:
            table,details,train,test=cached_ml(r,test_pct)
        except ValueError as e:
            st.error(str(e)); st.stop()
    st.caption(f'Train: {train.min():%d %b %Y} – {train.max():%d %b %Y} ({len(train)} days) | Test: {test.min():%d %b %Y} – {test.max():%d %b %Y} ({len(test)} days)')
    st.subheader('All banks · held-out performance')
    percentcols=['Accuracy','Balanced accuracy','Precision','Recall','F1','Majority baseline']
    display_table=table.copy()
    display_table[percentcols]=(display_table[percentcols]*100).round(2)
    display_table['ROC-AUC']=display_table['ROC-AUC'].round(3)
    display_table=display_table.rename(columns={k:k+' (%)' for k in percentcols})
    st.dataframe(display_table,hide_index=True,use_container_width=True)
    metric=st.segmented_control('Compare metric',['ROC-AUC','Accuracy','Balanced accuracy','Precision','Recall','F1'],default='ROC-AUC',key='model-metric') or 'ROC-AUC'
    comparison=table.pivot(index='Bank',columns='Model',values=metric).reindex(a.BANKS)
    bar_fig(comparison*100 if metric!='ROC-AUC' else comparison,'ml-comparison',y_title=metric+(' (%)' if metric!='ROC-AUC' else ''),height=365)
    st.subheader('Inspect a bank and classifier')
    c1,c2=st.columns(2)
    bank=c1.selectbox('Bank',a.BANKS)
    model=c2.selectbox('Model',['Logistic regression','Decision tree','Random forest'])
    row=table[(table.Bank==bank)&(table.Model==model)].iloc[0]
    d=details[(bank,model)]
    cols=st.columns(4)
    for c,k in zip(cols,['Accuracy','ROC-AUC','F1','Majority baseline']):
        c.metric(k,fmt_num(row[k]) if k=='ROC-AUC' else money_pct(row[k]))
    c1,c2=st.columns(2)
    with c1:
        st.markdown('**ROC curves on the held-out test set**')
        roc_fig(details,bank,'ml-roc')
        st.caption('The diagonal corresponds to chance-level probability ranking.')
        st.markdown('**Confusion matrix · selected classifier**')
        threshold=st.slider('Exploratory classification threshold',0.05,0.95,0.50,0.05,key='ml-threshold')
        pred=d['prediction']
        threshold_pred=(pred['P(up)']>=threshold).astype(int) if not np.isclose(threshold,.5) else pred['Predicted up']
        cm=pd.DataFrame(confusion_matrix(pred['Actual up'],threshold_pred,labels=[0,1]),index=['Actual Down/flat','Actual Up'],columns=['Pred Down/flat','Pred Up'])
        heat_fig(cm,'ml-confusion',height=280)
        st.caption(f'At the selected threshold: accuracy {accuracy_score(pred["Actual up"],threshold_pred):.2%}; precision {precision_score(pred["Actual up"],threshold_pred,zero_division=0):.2%}; recall {recall_score(pred["Actual up"],threshold_pred,zero_division=0):.2%}. This is an exploratory test-set view only; do not tune on the test set.')
    with c2:
        st.markdown('**Top held-out permutation importances**')
        horizontal_fig(d['importance'].head(8),'ml-importance',x_title='Balanced-accuracy decrease',height=375)
        st.caption('Positive importance = model worsened when that input was shuffled; importance may be unstable with correlated features.')
        st.markdown('**Predicted probability over time**')
        line_fig(d['prediction'][['P(up)']]*100,'ml-probability',y_title='Probability of Up (%)',height=330,range_slider=True)
    sub=table[table.Bank==bank]
    best=sub.loc[sub['ROC-AUC'].idxmax(),'Model'] if sub['ROC-AUC'].notna().any() else sub.loc[sub.Accuracy.idxmax(),'Model']
    delta=row.Accuracy-row['Majority baseline']
    st.success(f'{model} on {bank} achieved {row.Accuracy:.2%} accuracy and ROC-AUC {row["ROC-AUC"]:.3f}. Accuracy was {abs(delta):.2%} '+('above' if delta>=0 else 'below')+f' the training-majority baseline. {best} had the highest ROC-AUC for this bank on the holdout. AUC near 0.5 indicates weak ranking ability; strong-looking one-sample differences require further validation.')
    st.write('**Model interpretation:** Logit estimates a linear relationship in log-odds; decision tree learns interpretable nonlinear splits; random forest averages trees to reduce variance. The selected classifier’s most positive permutation-importance feature is '+f'**{d["importance"].index[0]}** ({d["importance"].iloc[0]:+.4f})'+'. Feature importance does not establish causality.')
    with st.expander('Training and validation methodology'):
        st.write('Features: each bank’s lagged returns (1–3 days), trailing mean (5/20 days), 10-day volatility and 10-day compounded momentum. Every input is shifted before the outcome date. Train on earlier days, test on later days (no random shuffle); scale inputs for logistic regression using the training set only. Tree and random forest have fixed depth and leaf-size controls. 0.5 classification threshold; positive class is Up. The majority-class baseline is chosen on training labels.')
        st.write('Accuracy is the share correct; balanced accuracy averages class recalls; precision = true positive / predicted positive; recall = true positive / actual positive; F1 is their harmonic mean; ROC-AUC measures ranking across thresholds. No claim of reliable trading profits follows from classification accuracy.')
    csv_download(table,'Download all model results','ml_results.csv')
    csv_download(d['prediction'],'Download selected test predictions','ml_test_predictions.csv')

st.divider()
st.caption('NMIMS Bengaluru · Financial Analytics · Division A · Group 09 | Historical educational analysis · Hover, zoom, pan and toggle series on the interactive charts.')
