"""Group 09 | Financial Analytics | Streamlit dashboard."""
from datetime import date, timedelta
import numpy as np
import pandas as pd
import streamlit as st
from modules import bank_models as a
from utils import market_data as md

st.set_page_config(page_title="BankQuant | Group 09", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {background: rgba(21,130,124,.07); border: 1px solid rgba(21,130,124,.23); border-radius: 12px; padding: 14px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(20,100,100,.18);}
h1,h2,h3 {letter-spacing: -.025em;}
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

with st.sidebar:
    st.title('BankQuant')
    st.caption('FINANCIAL ANALYTICS · NMIMS')
    page=st.radio('Analysis', ['Overview','Portfolio optimization','Algorithmic trading','ARDL & lambda','Volatility modelling','Machine learning'],label_visibility='collapsed')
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

st.caption(f'{label}  •  {r.index.min():%d %b %Y} – {r.index.max():%d %b %Y}  •  {len(r):,} common return observations')
if page=='Overview':
    st.title('Four-bank financial analytics')
    st.write('Historical risk, return, inter-bank dynamics and next-day direction for four Indian public-sector banking stocks.')
    individual=pd.DataFrame({b:a.perf(r[b],rf) for b in a.BANKS}).T
    cards=st.columns(4)
    for b,c in zip(a.BANKS,cards):
        c.metric(b,money_pct(individual.loc[b,'Cumulative return']),f'{individual.loc[b,"Volatility"]:.1%} annual volatility',delta_color='off')
    if prices is not None:
        st.subheader('Adjusted closing prices (INR)')
        pbank=st.selectbox('Show price history',a.BANKS)
        st.metric(f'{pbank} · last available adjusted close',f'₹{prices[pbank].iloc[-1]:,.2f}',f'{prices.index[-1]:%d %b %Y}',delta_color='off')
        st.line_chart(prices[pbank],y_label='Adjusted close (₹)')
        st.caption('Adjusted daily close (including corporate-action adjustments), not a real-time quote.')
    st.subheader('Growth of a ₹100 normalized return index')
    st.line_chart(a.wealth(r)*100)
    st.caption('Reconstructed from daily simple returns; normalized index, not actual rupee share prices.')
    c1,c2=st.columns([1.6,1])
    with c1:
        st.subheader('Risk and return')
        st.dataframe(format_perf(individual),use_container_width=True)
    with c2:
        st.subheader('Return correlation')
        st.dataframe(r.corr().style.background_gradient(cmap='Blues').format('{:.3f}'),use_container_width=True)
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
        st.bar_chart(weights.T*100,stack=False,y_label='Weight (%)')
        st.dataframe(weights.style.format('{:.2%}'),use_container_width=True)
    with c2:
        st.subheader('Efficient frontier')
        front=frontier.assign(**{'Volatility (%)':frontier.Volatility*100,'Return (%)':frontier['Annual return']*100})
        st.line_chart(front,x='Volatility (%)',y='Return (%)')
        st.caption('Higher expected return generally comes with higher estimated risk. Frontier uses in-sample means and covariance.')
    st.subheader('Portfolio performance comparison')
    st.dataframe(format_perf(metrics),use_container_width=True)
    st.line_chart(a.wealth(ret)*100,y_label='Normalized value')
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
    st.line_chart(ma,y_label='Normalized price')
    st.caption('A long position is signalled when the fast SMA exceeds the slow SMA; it applies to the next trading interval.')
    st.subheader('Historical holdout strategy equity')
    st.caption(f'Holdout: {curves.index.min():%d %b %Y} to {curves.index.max():%d %b %Y}')
    st.line_chart(curves,y_label='Starting value 100, net of modeled costs')
    st.dataframe(format_perf(sub),use_container_width=True)
    st.subheader('All four banks: strategy evaluation')
    st.dataframe(format_perf(table),use_container_width=True,hide_index=True)
    st.success(f'For {bank}, {best} had the highest historical holdout Sharpe at the selected settings; its cumulative return was {sub.loc[best,"Cumulative return"]:.2%}, versus {sub.loc["Buy & hold","Cumulative return"]:.2%} for buy-and-hold. A different window or cost may reverse this ranking.')
    st.subheader('Signal history')
    st.line_chart(pd.DataFrame({s:positions[(bank,s)] for s in sub.index if s!='Buy & hold'}),y_label='Position: 1 = long, 0 = cash')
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
    st.dataframe(co.style.format('{:.6f}'),use_container_width=True)
    sig=co[(co['p-value']<.05)&(co.index!='Intercept')]
    st.info(f'{len(sig)} return terms are individually significant at 5%. Joint peer F-test p = {stats["Peer p-value"]:.4f}: '+('reject the null that all peer terms are zero.' if stats['Peer p-value']<.05 else 'fail to reject the null that all peer terms are zero.'))
    if len(sig):
        term=sig.Coefficient.abs().idxmax()
        st.write(f'The largest absolute significant coefficient is **{term}** ({co.loc[term,"Coefficient"]:+.4f}); this is a conditional association holding the other terms fixed.')
    st.subheader('Actual and fitted returns (%)')
    st.line_chart(fit[['Actual','Fitted']]*100)
    st.subheader('Residuals (%)')
    st.line_chart(fit[['Residual']]*100)
    st.subheader('Steady-state return multipliers')
    st.dataframe(mult.to_frame().style.format('{:.5f}'),use_container_width=True)
    st.caption('Sum of each peer’s terms divided by 1 − sum of own lag coefficients, only when the autoregressive dynamics are stable. This is a return-scale multiplier, not proof of long-run price cointegration.')
    st.warning('Contemporaneous peer terms use the same day and are explanatory, not a tradable forecast. Classical OLS p-values may be unreliable under volatility clustering; significance is not causality. No ARDL bounds test on price levels is claimed because the supplied data are returns.')
    st.subheader('Pairwise two-lag lambda analysis')
    lam=pd.DataFrame([a.lambda_fit(r,bank,peer) for peer in peers])
    st.dataframe(lam.style.format(precision=5),use_container_width=True,hide_index=True)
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
    st.line_chart(curve*100,y_label='Annualized volatility (%)')
    st.subheader('GARCH estimates')
    st.dataframe(pd.DataFrame({'Value':[summary[k] for k in ['Omega (%²)','Alpha','Beta','Persistence','Gaussian log likelihood']]},
                             index=['Omega, percent-return variance','Alpha (shock response)','Beta (persistence)','Alpha + Beta','Log likelihood']).style.format('{:.6f}'),use_container_width=True)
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
    st.dataframe(table.style.format({**{k:'{:.2%}' for k in percentcols},'ROC-AUC':'{:.3f}'}),hide_index=True,use_container_width=True)
    st.bar_chart(table.pivot(index='Bank',columns='Model',values='ROC-AUC'),stack=False,y_label='ROC-AUC')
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
        st.markdown('**Confusion matrix (test)**')
        st.dataframe(d['confusion'].style.background_gradient(cmap='Blues'),use_container_width=True)
        st.markdown('**ROC curve (test)**')
        if len(d['roc']): st.line_chart(d['roc'],x='FPR',y='TPR')
    with c2:
        st.markdown('**Top held-out permutation importances**')
        st.bar_chart(d['importance'].head(8),horizontal=True,x_label='Balanced-accuracy decrease')
        st.caption('Positive importance = model worsened when that input was shuffled; importance may be unstable with correlated features.')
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
st.caption('NMIMS Bengaluru · Financial Analytics · Group 09 | Historical educational analysis')
