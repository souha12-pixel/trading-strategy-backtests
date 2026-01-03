import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import warnings

# Ignorer les warnings pour un affichage plus propre
warnings.filterwarnings("ignore")

# --- paramètres (à tuner)
LOOKBACK = 63
THRESHOLD = 0.0
INITIAL_CAPITAL = 100000
TARGET_VOL = 0.10
STOP_LOSS_PCT = 0.08  # 8% stop
COMMISSION_PCT = 0.0005
SLIPPAGE_PCT = 0.0005
START = '2019-10-01'
END = '2025-10-01'

# --- Récupération des données
df = yf.download('SPY', start=START, end=END, progress=False)
adj = df['Close']
adj.name = 'Adj Close'

# --- Calcul du signal momentum
momentum = adj.pct_change(LOOKBACK)
sig = (momentum > THRESHOLD).astype(int)

# --- Position sizing (vol target)
daily_ret = adj.pct_change()
realized_vol = daily_ret.rolling(window=LOOKBACK).std() * np.sqrt(252)
realized_vol = realized_vol.replace(0, np.nan).ffill().fillna(TARGET_VOL)
dollar_exposure = INITIAL_CAPITAL * (TARGET_VOL / realized_vol)
shares = (dollar_exposure / adj).fillna(0).astype(int)

# --- Boucle de backtest
positions = np.zeros(len(adj), dtype=int)
equity = np.zeros(len(adj))
cash = INITIAL_CAPITAL
current_shares = 0
entry_price = None
max_price_since_entry = None

for t in range(len(adj)):
    price = float(adj.iloc[t].item())
    desired_shares = int(shares.iloc[t].item() * sig.iloc[t].item())

    # --- Vérifier le stop-loss
    if current_shares > 0:
        max_price_since_entry = max(max_price_since_entry, price)
        if (max_price_since_entry - price) / max_price_since_entry > STOP_LOSS_PCT:
            # sortie avec slippage et commission
            exec_price = price * (1 - SLIPPAGE_PCT)
            cash += current_shares * exec_price * (1 - COMMISSION_PCT)
            current_shares = 0
            entry_price = None
            max_price_since_entry = None

    # --- Rebalancer la position
    if desired_shares != current_shares:
        diff = desired_shares - current_shares
        if diff > 0:
            # Achat
            exec_price = price * (1 + SLIPPAGE_PCT)
            cost = diff * exec_price * (1 + COMMISSION_PCT)
            if cash >= cost:
                cash -= cost
                current_shares += diff
                if entry_price is None:
                    entry_price = exec_price
                    max_price_since_entry = exec_price
        else:
            # Vente
            exec_price = price * (1 - SLIPPAGE_PCT)
            proceeds = (-diff) * exec_price * (1 - COMMISSION_PCT)
            cash += proceeds
            current_shares += diff
            if current_shares == 0:
                entry_price = None
                max_price_since_entry = None

    positions[t] = current_shares
    equity[t] = cash + current_shares * price

# --- Résultats
res = pd.DataFrame({
    'AdjClose': adj.values.flatten(),
    'Position': positions,
    'Equity': equity
}, index=adj.index)
res['DailyRet'] = res['Equity'].pct_change().fillna(0)

# --- Statistiques de performance
total_return = res['Equity'].iloc[-1] / INITIAL_CAPITAL - 1
ann_ret = (1 + total_return) ** (252.0 / len(res)) - 1
ann_vol = res['DailyRet'].std() * np.sqrt(252)
sharpe = ann_ret / ann_vol if ann_vol != 0 else np.nan
cummax = res['Equity'].cummax()
drawdown = (res['Equity'] / cummax - 1)
max_dd = drawdown.min()

print(f"Total return: {total_return:.2%}")
print(f"Annualized return: {ann_ret:.2%}")
print(f"Annualized volatility: {ann_vol:.2%}")
print(f"Sharpe ratio: {sharpe:.2f}")
print(f"Max Drawdown: {max_dd:.2%}")

# --- Graphiques
plt.figure(figsize=(12,6))
plt.plot(res['Equity'])
plt.title('Equity Curve')
plt.xlabel('Date')
plt.ylabel('Portfolio Value')
plt.grid(True)
plt.show()

plt.figure(figsize=(12,4))
plt.plot(drawdown)
plt.title('Drawdown')
plt.xlabel('Date')
plt.grid(True)
plt.show()

plt.figure(figsize=(12,6))
plt.plot(adj, label='Price')
buy_idx = res[(res['Position'] > res['Position'].shift(1))].index
sell_idx = res[(res['Position'] < res['Position'].shift(1))].index
plt.scatter(buy_idx, adj.loc[buy_idx], marker='^', color='green', label='Buy')
plt.scatter(sell_idx, adj.loc[sell_idx], marker='v', color='red', label='Sell')
plt.legend()
plt.title('Price and Trades')
plt.show()
