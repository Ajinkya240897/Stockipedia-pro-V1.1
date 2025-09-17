
"""
Stockipedia Pro - Fixed release (no syntax-escape issues)

Notes:
- UI simplified: only ticker, horizon, optional FMP API key
- System picks historical period automatically
- No chart (per user request)
- Backtest computes directional accuracy and warns if below 80%
- IMPORTANT: This app estimates historical directional accuracy but CANNOT GUARANTEE
  future accuracy will be >= 80%. The app will show the backtested directional accuracy
  and a warning if it is below 80% for the chosen ticker/horizon.
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from datetime import datetime, timedelta

# ---------- Helpers ----------

def choose_history_period(horizon_days:int):
    """Choose history period for yfinance based on horizon."""
    if horizon_days <= 15:
        return '1y'
    if horizon_days <= 90:
        return '2y'
    if horizon_days <= 180:
        return '4y'
    return 'max'

def try_fetch_ticker_variants(ticker: str, period: str='3y', interval: str='1d'):
    """Try plain ticker, then common Indian suffixes."""
    attempts = [ticker, ticker + '.NS', ticker + '.BO', ticker + '.NSE', ticker + '.BSE']
    for t in attempts:
        try:
            tk = yf.Ticker(t)
            df = tk.history(period=period, interval=interval)
            if df is None or df.empty:
                continue
            df = df[['Open','High','Low','Close','Volume']].copy()
            df.index = pd.to_datetime(df.index)
            return df, t
        except Exception:
            continue
    return pd.DataFrame(), None

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Momentum_10'] = df['Close'] - df['Close'].shift(10)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / roll_down
    df['RSI_14'] = 100.0 - (100.0 / (1.0 + rs))
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['Returns'] = df['Close'].pct_change()
    df['Vol_20'] = df['Returns'].rolling(20).std() * np.sqrt(252)
    df = df.dropna()
    return df

def make_features_targets(df: pd.DataFrame, lookback: int = 30, horizon: int = 7):
    feature_cols = ['Close','Volume','SMA_10','SMA_50','EMA_12','EMA_26','MACD','Momentum_10','RSI_14','ATR_14','Vol_20']
    X_list = []
    y_list = []
    idx = []
    for i in range(lookback, len(df) - horizon + 1):
        window = df.iloc[i - lookback:i]
        feats = []
        for col in feature_cols:
            arr = window[col].values
            feats.extend([arr[-1], arr.mean(), arr.std(), arr.min(), arr.max()])
        feats.append((df['Close'].iloc[i-1] - df['Close'].iloc[i-2]) / df['Close'].iloc[i-2])
        X_list.append(feats)
        y_list.append(df['Close'].iloc[i + horizon - 1])
        idx.append(df.index[i + horizon - 1])
    return np.array(X_list), np.array(y_list), idx

def train_ensemble(X, y):
    gbr = GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3)
    rfr = RandomForestRegressor(n_estimators=150, max_depth=8)
    gbr.fit(X, y)
    rfr.fit(X, y)
    return {'gbr': gbr, 'rfr': rfr}

def predict_ensemble(models, X):
    p1 = models['gbr'].predict(X)
    p2 = models['rfr'].predict(X)
    preds = (p1 + p2) / 2.0
    stds = np.std(np.vstack([p1,p2]), axis=0)
    conf = 1 / (1 + (stds / (np.abs(preds) + 1e-9)))
    return preds, conf

def backtest_directional_accuracy(df_ind, lookback, horizon):
    X, y, idx = make_features_targets(df_ind, lookback=lookback, horizon=horizon)
    if len(y) < 40:
        return None
    tscv = TimeSeriesSplit(n_splits=5)
    dir_accs = []
    for train_index, test_index in tscv.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        models = train_ensemble(X_train_s, y_train)
        preds, _ = predict_ensemble(models, X_test_s)
        dir_pred = np.sign(preds[1:] - preds[:-1])
        dir_true = np.sign(y_test[1:] - y_test[:-1])
        dir_acc = (dir_pred == dir_true).mean()
        dir_accs.append(dir_acc)
    return np.mean(dir_accs)

def fetch_fmp_news(symbol: str, api_key: str, limit:int=5):
    if not api_key:
        return []
    base = 'https://financialmodelingprep.com/api/v3'
    try:
        news = requests.get(f"{base}/stock_news?tickers={symbol}&limit={limit}&apikey={api_key}", timeout=8).json()
        return news
    except Exception:
        return []

def compute_fundamentals_score(fmp_data: dict) -> float:
    if not fmp_data:
        return np.nan
    score = 50.0
    try:
        profile = fmp_data.get('profile', [])
        ratios = fmp_data.get('ratios', [])
        if profile and isinstance(profile, list) and len(profile) > 0:
            prof = profile[0]
            mktcap = prof.get('mktCap', None)
            if mktcap:
                if mktcap > 5e10: score += 5
                elif mktcap > 1e10: score += 2
        if ratios and isinstance(ratios, list) and len(ratios) > 0:
            latest = ratios[0]
            try:
                revenue_growth = float(latest.get('revenueGrowth', 0) or 0)
                if revenue_growth > 0.15: score += 8
                elif revenue_growth > 0.05: score += 4
            except: pass
            try:
                net_margin = float(latest.get('netProfitMargin', 0) or 0)
                if net_margin > 0.15: score += 8
                elif net_margin > 0.05: score += 4
            except: pass
            try:
                debtEquity = float(latest.get('debtEquityRatio', 0) or 0)
                if debtEquity < 0.5: score += 6
                elif debtEquity < 1.0: score += 2
            except: pass
            try:
                roe = float(latest.get('returnOnEquity', 0) or 0)
                if roe > 0.15: score += 8
                elif roe > 0.08: score += 3
            except: pass
    except Exception:
        pass
    return round(max(0, min(100, score)), 1)

def build_recommendation(current_price, predicted_price, conf, fundamentals_score, holding_period_days):
    implied_return = (predicted_price - current_price) / current_price * 100.0 if current_price else 0.0
    conf_pct = float(np.clip(conf * 100.0, 0, 100))
    if implied_return > 5 and conf_pct > 60 and (not np.isnan(fundamentals_score) and fundamentals_score > 50):
        decision = 'BUY'
        reason = f"Model expects upside {implied_return:.2f}% in ~{holding_period_days} days and fundamentals look good."
        buy_at = round(current_price * 0.98,2); sell_at = round(predicted_price * 1.02,2); stop_loss = round(current_price * 0.92,2)
    elif implied_return > 0 and conf_pct > 50:
        decision = 'HOLD'
        reason = f"Model expects small upside {implied_return:.2f}% with moderate confidence."
        buy_at = round(current_price * 0.995,2); sell_at = round(predicted_price * 1.01,2); stop_loss = round(current_price * 0.95,2)
    else:
        decision = 'SELL'
        reason = f"Model expects limited or negative returns ({implied_return:.2f}%)."
        buy_at = round(current_price * 0.98,2); sell_at = round(current_price * 0.95,2); stop_loss = round(current_price * 0.97,2)
    return {'decision':decision,'reason':reason,'buy_at':buy_at,'sell_at':sell_at,'stop_loss':stop_loss,'implied_return_pct':round(implied_return,2),'confidence_pct':round(conf_pct,1),'holding_period_days':holding_period_days}

# ---------- Streamlit UI ----------

st.set_page_config(page_title='Stockipedia Pro', layout='wide', initial_sidebar_state='expanded')
st.markdown("""
<div style='display:flex;align-items:center;gap:10px'>
  <div style='font-size:26px;font-weight:700'>📈 Stockipedia Pro</div>
  <div style='color:gray'>— Simple, smart stock guidance</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header('Inputs')
    st.write('Type only the ticker symbol (no exchange suffix). Example: TCS, AAPL')
    ticker = st.text_input('Ticker', value='TCS').strip().upper()
    fmp_api_key = st.text_input('FinancialModelingPrep API Key (optional)', value='').strip()
    horizon_choice = st.selectbox('Prediction horizon', options=['3-15 days (Shortest)','1-3 months (Short)','3-6 months (Mid)','1-3 years (Long)'], index=1)
    use_backtest = st.checkbox('Show backtest accuracy (recommended)', value=True)
    submit = st.button('Run Stockipedia Pro')

horizon_map = {'3-15 days (Shortest)':7,'1-3 months (Short)':45,'3-6 months (Mid)':120,'1-3 years (Long)':365}
horizon_days = horizon_map[horizon_choice]

st.markdown('---')
st.markdown('### How it works (short)')
st.markdown('- Enter ticker only (no suffix). The app chooses historical data automatically.')
st.markdown('- It uses technical features and an ensemble to predict price and give a simple recommendation.')
st.markdown('---')

if submit:
    if not ticker:
        st.error('Please enter a ticker symbol.')
    else:
        st.info('Fetching data... this may take a few seconds.')
        period = choose_history_period(horizon_days)
        interval = '1d'
        df, used_ticker = try_fetch_ticker_variants(ticker, period=period, interval=interval)
        if df.empty:
            st.error('Could not fetch price data for this ticker. Try checking ticker spelling or try again later.')
        else:
            df_ind = add_technical_indicators(df)
            last_close = float(df_ind['Close'].iloc[-1])
            X, y, idx = make_features_targets(df_ind, lookback=30, horizon=horizon_days)
            predicted_price = None; rec = None; confidence = 0.0; fundamentals_score = np.nan; est_dir_acc = None
            if len(y) >= 12:
                scaler = StandardScaler()
                X_s = scaler.fit_transform(X)
                models = train_ensemble(X_s, y)
                X_last = X_s[-1].reshape(1,-1)
                preds, conf = predict_ensemble(models, X_last)
                predicted_price = float(preds[0]); confidence = float(conf[0])
                # backtest (directional accuracy)
                if use_backtest:
                    est_dir_acc = backtest_directional_accuracy(df_ind, lookback=30, horizon=horizon_days)
                # fundamentals/news
                fmp_news = fetch_fmp_news(used_ticker or ticker, fmp_api_key) if fmp_api_key else []
                if fmp_api_key:
                    try:
                        profile = requests.get(f'https://financialmodelingprep.com/api/v3/profile/{ticker}?apikey={fmp_api_key}', timeout=8).json()
                        ratios = requests.get(f'https://financialmodelingprep.com/api/v3/ratios/{ticker}?limit=5&apikey={fmp_api_key}', timeout=8).json()
                        fmp_data = {'profile': profile, 'ratios': ratios}
                        fundamentals_score = compute_fundamentals_score(fmp_data)
                    except Exception:
                        fundamentals_score = np.nan
                else:
                    fmp_news = []
                    fundamentals_score = np.nan
                rec = build_recommendation(last_close, predicted_price, confidence, fundamentals_score if not np.isnan(fundamentals_score) else 50, horizon_days)
            # Display tiles
            st.markdown('### Result (simple)')
            c1,c2,c3,c4 = st.columns(4)
            c1.metric('Current Price', f'₹{last_close:,.2f}')
            if predicted_price is not None:
                c2.metric('Predicted Price', f'₹{predicted_price:,.2f}', delta=f'₹{predicted_price-last_close:+.2f}')
            else:
                c2.metric('Predicted Price','N/A')
            momentum = df_ind['Momentum_10'].iloc[-1]
            c3.metric('Momentum (10d)', f'{momentum:.2f}')
            c4.metric('Company health (0-100)', f'{fundamentals_score if not np.isnan(fundamentals_score) else "N/A"}')
            st.markdown('---')
            # Recommendation and levels
            if rec:
                st.markdown(f"**Recommendation: {rec['decision']}**")
                st.write(rec['reason'])
                st.write(f"Suggested BUY at or below: ₹{rec['buy_at']}") 
                st.write(f"Suggested SELL target: ₹{rec['sell_at']}") 
                st.write(f"Suggested STOP LOSS: ₹{rec['stop_loss']}") 
                st.write(f"Suggested holding period: ~{rec['holding_period_days']} days") 
            else:
                st.write('Model could not produce a full recommendation due to insufficient data.')
            st.markdown('---')
            # Confidence/implied return
            if predicted_price is not None:
                implied = (predicted_price - last_close) / last_close * 100.0
                st.write(f'**Implied return:** {implied:.2f}%   |   **Confidence:** {round(rec.get("confidence_pct",0) if rec else confidence*100,1)}%')
            # Backtest accuracy check against 80% target
            if est_dir_acc is not None:
                est_pct = round(est_dir_acc*100,1)
                if est_pct >= 80.0:
                    st.success(f'Estimated historical directional accuracy: {est_pct}% (meets 80% target)')
                else:
                    st.warning(f'Estimated historical directional accuracy: {est_pct}% (BELOW 80%). This means past performance on this ticker/horizon did not reach 80% and future accuracy is not guaranteed. Consider caution.')
            else:
                st.info('Not enough history to compute reliable backtest accuracy.')
            # News snippets
            st.markdown('### News / Current affairs (short)')
            if fmp_api_key and fmp_news:
                for item in fmp_news[:5]:
                    title = item.get('title',''); date = item.get('publishedDate',''); text = item.get('text','')
                    st.write(f'- {date}: {title}')
                    if text:
                        st.write('  ' + (text[:150] + '...' if len(text)>150 else text))
            else:
                st.write('No news found or API key not provided.')
            # Download predictions
            if len(y) >= 12:
                try:
                    X_all_s = scaler.transform(X)
                    preds_all, conf_all = predict_ensemble(models, X_all_s)
                    hist_df = pd.DataFrame({'date': idx, 'predicted_close': preds_all, 'confidence': conf_all})
                    hist_df = hist_df.set_index('date')
                    csv = hist_df.to_csv().encode('utf-8')
                    st.download_button('Download predictions (CSV)', data=csv, file_name=f'{ticker}_predictions.csv', mime='text/csv')
                except Exception:
                    pass
            st.info('Stockipedia Pro is a prototype and not financial advice. Use stop-loss and manage risk.')
else:
    st.markdown('Enter a ticker above and press "Run Stockipedia Pro". The app chooses historical data automatically.')
