# 0. En-tête : imports et vérifications
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['figure.figsize'] = (12, 6)
from sklearn.model_selection import ParameterGrid
from tqdm import tqdm
import seaborn as sns

# 1. Récupérer une liste statique de tickers
def fetch_sp500_tickers():
    tickers = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'TSLA', 'JPM', 'V', 'WMT', 'DIS']
    company_names = ['Apple', 'Microsoft', 'Amazon', 'Alphabet', 'Meta', 'Tesla', 'JPMorgan', 'Visa', 'Walmart', 'Disney']
    return tickers, company_names

tickers, names = fetch_sp500_tickers()
print(f'Found {len(tickers)} tickers (first 10):', tickers[:10])

# 2. Télécharger les données historiques
def download_universe(tickers, start='2019-01-01', end=None):
    df = yf.download(tickers, start=start, end=end, progress=False, group_by='ticker', auto_adjust=True)
    adj = pd.DataFrame()
    for t in tickers:
        if t in df.columns.levels[0]:
            adj[t] = df[t]['Close']
    adj.index = pd.to_datetime(adj.index)
    return adj

subset = tickers[:5]
prices = download_universe(subset, start='2019-01-01')
print('prices shape:', prices.shape)

# 3. Calcul des indicateurs
def compute_momentum(prices, lookback=63):
    return prices.pct_change(lookback)

def compute_returns(prices):
    return prices.pct_change()

def rolling_vol(returns, window=63):
    return returns.rolling(window).std() * np.sqrt(252)

# 4. Générer les signaux
def rank_and_select(momentum_df, topk=5):
    ranks = momentum_df.rank(axis=1, ascending=False, method='first')
    sel = ranks <= topk
    weights = sel.div(sel.sum(axis=1), axis=0).fillna(0)
    return weights

# 5. Backtest vectorisé
def backtest_vectorized(prices, weights, vol_target=0.10, cost_per_trade=0.0005, slippage=0.0005):
    returns = prices.pct_change()
    vol_est = returns.rolling(63).std() * np.sqrt(252)
    vol_est = vol_est.replace(0, np.nan).ffill().bfill()
    port_daily_returns = (weights.shift(1) * returns).sum(axis=1)
    port_ann_vol = port_daily_returns.rolling(63).std() * np.sqrt(252)
    scaling = (vol_target / port_ann_vol).replace([np.inf, -np.inf], 0).fillna(0)
    scaled_weights = weights.multiply(scaling, axis=0).clip(lower=0)
    exec_returns = (scaled_weights.shift(1) * returns).sum(axis=1)
    turnover = (scaled_weights - scaled_weights.shift(1)).abs().sum(axis=1)
    cost_series = turnover * cost_per_trade + turnover * slippage
    eq = (1 + exec_returns - cost_series).cumprod()
    eq.iloc[0] = 1.0
    roll_max = eq.cummax()
    drawdown = (eq - roll_max) / roll_max
    return pd.DataFrame({'equity': eq, 'returns': exec_returns, 'turnover': turnover, 'costs': cost_series, 'drawdown': drawdown})

# 6. Walk-forward optimization
def walk_forward_optimization(prices, param_grid, train_days=252, test_days=63, start_index=None):
    n = len(prices)
    results = []
    if start_index is None:
        start_index = 0
    grid = list(ParameterGrid(param_grid))
    i = start_index
    pbar = tqdm(total=max(0, n - train_days - test_days - start_index))
    while i + train_days + test_days <= n:
        train_slice = slice(i, i + train_days)
        test_slice = slice(i + train_days, i + train_days + test_days)
        prices_train = prices.iloc[train_slice]
        prices_test = prices.iloc[test_slice]
        bests = []
        for params in grid:
            mom = compute_momentum(prices_train, lookback=params['lookback'])
            weights_train = rank_and_select(mom, topk=params['topk'])
            bt_train = backtest_vectorized(prices_train, weights_train, vol_target=params['vol_target'], cost_per_trade=params['cost_per_trade'], slippage=params['slippage'])
            stats_train = summarize_performance(bt_train['equity'])
            mom_test = compute_momentum(prices_test, lookback=params['lookback'])
            weights_test = rank_and_select(mom_test, topk=params['topk'])
            bt_test = backtest_vectorized(prices_test, weights_test, vol_target=params['vol_target'], cost_per_trade=params['cost_per_trade'], slippage=params['slippage'])
            stats_test = summarize_performance(bt_test['equity'])
            bests.append({'params': params, 'train_sharpe': stats_train['sharpe'], 'test_sharpe': stats_test['sharpe'], 'test_cagr': stats_test['cagr'], 'test_maxdd': stats_test['max_drawdown']})
        best_param = sorted(bests, key=lambda x: x['test_sharpe'], reverse=True)[0]
        results.append({'window_start': prices.index[i], 'window_end': prices.index[i + train_days + test_days - 1], 'best': best_param, 'all': bests})
        i += test_days
        pbar.update(test_days)
    pbar.close()
    return results

# 7. Résumé des métriques
def summarize_performance(equity_series):
    eq = equity_series.dropna()
    returns = eq.pct_change().dropna()
    total_return = eq.iloc[-1] / eq.iloc[0] - 1
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1/years) - 1 if years > 0 else np.nan
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = cagr / ann_vol if ann_vol != 0 else np.nan
    roll_max = eq.cummax()
    drawdown = (eq - roll_max) / roll_max
    max_dd = drawdown.min()
    return {'total_return': total_return, 'cagr': cagr, 'ann_vol': ann_vol, 'sharpe': sharpe, 'max_drawdown': max_dd}

# 8. Heatmap des résultats
def heatmap_from_grid_results(grid_results, metric='test_sharpe', param_x='lookback', param_y='topk'):
    rows = []
    for r in grid_results:
        for item in r['all']:
            row = item['params'].copy()
            row[metric] = item.get(metric, np.nan)
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        print("Aucune donnée valide pour générer le heatmap.")
        return
    pivot = df.pivot_table(index=param_y, columns=param_x, values=metric, aggfunc='mean')
    if pivot.empty or pivot.isnull().all().all():
        print("Le tableau pivot est vide ou ne contient que des NaN.")
        return
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt='.2f')
    plt.title(f'Heatmap {metric} by {param_y} x {param_x}')
    plt.show()

# 9. Grille de paramètres
param_grid = {'lookback': [63, 126], 'topk': [2, 3], 'vol_target': [0.08, 0.10], 'cost_per_trade': [0.0005], 'slippage': [0.0005]}

# 10. Exécuter l'optimisation
wf_results = walk_forward_optimization(prices, param_grid, train_days=252, test_days=63)

# 11. Afficher le heatmap
if wf_results:
    heatmap_from_grid_results(wf_results, metric='test_sharpe', param_x='lookback', param_y='topk')
else:
    print("Aucun résultat d'optimisation disponible.")

# 12. Tracer l'equity curve
best_overall = wf_results[0]['best']['params'] if len(wf_results) > 0 else {'lookback': 63, 'topk': 2, 'vol_target': 0.10}
print('Best overall params (from first window):', best_overall)
mom_full = compute_momentum(prices, lookback=best_overall['lookback'])
weights_full = rank_and_select(mom_full, topk=best_overall['topk'])
bt_full = backtest_vectorized(prices, weights_full, vol_target=best_overall['vol_target'])
plt.plot(bt_full['equity'], label='Strategy Equity')
plt.title('Strategy Equity — Full Sample')
plt.legend()
plt.show()

# 13. Sauvegarder les résultats
bt_full['equity'].to_csv('strategy_equity.csv')
print('Done — Script completed.')
