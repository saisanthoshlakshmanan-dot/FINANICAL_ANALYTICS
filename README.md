# BankQuant — Four-bank Financial Analytics | Group 09

A Streamlit academic dashboard for the Financial Analytics project at NMIMS Bengaluru, following the workflow in Joshith Gopidi's "How to build Your Own Financial Analytics App" tutorial (December 7, 2026).

## Banks
| Bank | NSE ticker |
|---|---|
| Indian Overseas Bank | IOB.NS |
| Bank of Baroda | BANKBARODA.NS |
| Punjab National Bank | PNB.NS |
| Indian Bank | INDIANB.NS |

## What the app contains
- **Overview:** adjusted end-of-day closing prices, normalized returns, risk metrics and correlations.
- **Portfolio optimization:** Markowitz mean-variance, max Sharpe, min variance, equal weights, concentration cap and efficient frontier.
- **Algorithmic trading:** fast/slow SMA, momentum, long-or-cash signals applied on the next trading interval, historical holdout backtest, buy-and-hold comparison and simulated transaction costs.
- **ARDL:** choose any dependent bank; fixed ARDL(2,1,1,1) or lag selection using AIC, joint peer F-test, residuals, coefficients, return multipliers and two-lag Lambda analysis.
- **Volatility modelling:** rolling realized volatility, EWMA and Gaussian GARCH(1,1) maximum likelihood. These are fitted historical volatility measures, not validated out-of-sample forecasts.
- **Machine learning:** Logit, Decision Tree and Random Forest separately for all four stocks; next-day positive-return target, chronological train/test, majority baseline, confusion matrix, ROC-AUC, accuracy, F1 and permutation importance. Results and interpretations generated on the selected sample.

## GitHub: follow the tutorial
1. Sign into [GitHub](https://github.com/).
2. Open [JOS-RE/fin-app-tutorial](https://github.com/JOS-RE/fin-app-tutorial), shown on slide 9 of the tutorial.
3. Click Fork. Choose your personal account as Owner, name the fork `four-bank-financial-analytics` (or retain the original name), and keep "Copy the main branch only" selected. Click Create fork.
4. Extract the provided ZIP. Open the resulting folder and drag its **contents** onto **Add file → Upload files** in the root of your fork. Confirm replacement of the root `app.py`, `requirements.txt`, and optionally `README.md`; add the new module files, preserving the directory paths below. Keep the upstream LICENSE and other template files.
5. Commit changes to main with a meaningful message. The app is self-contained and does not rely on old template modules. If the template repository is inaccessible, create a new repo and upload the same project contents.

Required root structure:
```
app.py
requirements.txt
modules/
    __init__.py
    bank_models.py
utils/
    __init__.py
    market_data.py
```
Optional: `.streamlit/config.toml` (theme), `.gitignore`, `README.md`, `test_models.py`.
Do not upload the ZIP itself or nest everything one directory deeper.

## Streamlit Community Cloud
1. Sign in at [share.streamlit.io](https://share.streamlit.io/) and authorize the GitHub connection as shown in the tutorial.
2. Click Create app. Choose the GitHub deployment option.
3. Repository: YOUR_USERNAME/four-bank-financial-analytics (or your actual fork's name).
4. Branch: main.
5. Main file path: app.py.
6. An optional app URL can use an available subdomain, e.g. group09-bankquant (availability not guaranteed). In advanced settings choose Python 3.12.
7. Click Deploy. Once the app loads, navigate through all six modules. Copy the actual generated URL for assignment submission.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Data sources
Yahoo Finance through yfinance automatically downloads daily adjusted closes for all four tickers, with the previous calendar day as the default maximum date (avoid using an in-progress trading day). Data is historical, potentially delayed and dependent on Yahoo availability. A shared cache lasts 30 minutes; use Refresh market data if necessary. Calculations use common complete trading observations.

If Yahoo fails, select **Upload historical returns** in the sidebar and select your existing `Four_Banks_Lambda.xlsx`. Choose 1 Year or 5 Years and Percentage points. The original workbook has the required Returns_1_Year and Returns_5_Years tabs. A CSV with Date, IOB, Bank of Baroda, PNB, Indian Bank is also supported; choose Percentage points or Decimals to match its units. The original project return data is not included in the public source ZIP. Only use third-party data in accordance with source licensing and your institution's permissions. Historical upload data is submitted to the app server during use; don't upload restricted or confidential data to a public app.

## Run locally
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
python -m unittest -v test_models
```

## Important limitations
Academic research and historical simulations only, no real trades. Portfolio optimization is in-sample and assumes daily rebalancing, no leverage, taxes or costs. Trading holdout Sharpe ranks the tested rules, not reliable investment advice. Price indices reconstructed from uploaded returns are normalized, not actual stock prices. Conditional ARDL with contemporaneous returns is explanatory, not a tradable forecast; the use of return data does not establish price-level cointegration. The ML target is next-day return direction, with lagged inputs only. Model-vs-baseline comparison is more informative than accuracy alone. Data source and dates affect all results.

## References
- Tutorial deck: Joshith Gopidi (2026), "How to build Your Own Financial Analytics App"; JOS-RE/fin-app-tutorial.
- Market history: Yahoo Finance via yfinance (https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html).
- Streamlit official deployment guide above.
