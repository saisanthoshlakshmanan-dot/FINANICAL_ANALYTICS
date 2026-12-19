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
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BankQuant | Financial Analytics", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root {--bq-blue:#2563EB; --bq-red:#E11D48; --bq-cyan:#0EA5E9; --bq-violet:#8B5CF6;}
.block-container {max-width:1480px; padding-top:1.8rem; padding-bottom:3rem;}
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
</style>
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
    st.caption('GROUP 09 · FINANCIAL ANALYTICS')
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
st.caption('NMIMS Bengaluru · Financial Analytics · Group 09 | Historical educational analysis · Hover, zoom, pan and toggle series on the interactive charts.')
