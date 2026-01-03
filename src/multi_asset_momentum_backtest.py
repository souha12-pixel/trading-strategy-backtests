import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.model_selection import ParameterGrid
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import os
warnings.filterwarnings('ignore')

# --- Utilities ---

def download_data(ticker='^GSPC', start='2019-01-01', end=None):
    """Download price data from Yahoo Finance"""
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    
    # Handle MultiIndex columns (yfinance sometimes returns MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Clean column names
    df.columns = [str(col).strip() for col in df.columns]
    
    # Ensure we have the Adj Close column
    if 'Adj Close' not in df.columns:
        if 'Close' in df.columns:
            df['Adj Close'] = df['Close']
        else:
            raise ValueError("Cannot find Close or Adj Close columns")
    
    # Select and rename
    df = df[['Adj Close']].rename(columns={'Adj Close': 'adj_close'})
    df['ret'] = df['adj_close'].pct_change()
    return df


def rolling_vol(returns, window=63):
    """Calculate rolling annualized volatility"""
    return returns.rolling(window).std() * np.sqrt(252)


# --- Strategy functions ---

def compute_momentum(df, lookback=63):
    """Compute momentum as percentage change over lookback period"""
    return df['adj_close'].pct_change(lookback)


def generate_signals(df, lookback=63, threshold=0.0):
    """Generate trading signals based on momentum"""
    mom = compute_momentum(df, lookback)
    sig = np.where(mom > threshold, 1.0, 0.0)  # long-only: 1 if momentum > threshold, else 0
    return pd.Series(sig, index=df.index)


# --- Backtester ---

def backtest(df, signals, vol_target=0.10, stop_loss_pct=None, cost_per_trade=0.0005, slippage=0.0005):
    """
    Run backtest with volatility targeting and optional stop loss
    """
    capital = 1.0
    positions = pd.Series(0.0, index=df.index)
    equity = pd.Series(np.nan, index=df.index)

    # volatility estimate for position sizing
    vol_est = rolling_vol(df['ret'], window=63)
    position_size = (vol_target / vol_est).clip(upper=1.0)
    position_size = position_size.fillna(0.0)

    position = 0.0
    entry_price = np.nan

    for i in range(1, len(df)):
        date = df.index[i]
        yesterday = df.index[i-1]
        sig = signals.iloc[i-1]  # signal computed at close -> execute next day
        size = position_size.iloc[i-1]

        # compute desired position (fraction of capital)
        desired_pos = sig * size

        # calculate trade
        trade = desired_pos - position
        
        # update position P&L from returns
        ret = df['ret'].iloc[i]
        pnl = position * ret
        capital = capital * (1 + pnl)

        # apply trade costs when changing position
        if abs(trade) > 1e-6:
            trade_cost = abs(trade) * cost_per_trade
            trade_slippage = abs(trade) * slippage
            capital *= (1 - trade_cost - trade_slippage)
            if desired_pos > 0:
                entry_price = df['adj_close'].iloc[i]

        position = desired_pos

        # stop loss check
        if stop_loss_pct is not None and position > 0 and not np.isnan(entry_price):
            draw = (df['adj_close'].iloc[i] - entry_price) / entry_price
            if draw <= -abs(stop_loss_pct):
                # exit position fully
                capital *= (1 - cost_per_trade - slippage)
                position = 0.0
                entry_price = np.nan

        positions.iloc[i] = position
        equity.iloc[i] = capital

    res = pd.DataFrame({'equity': equity, 'position': positions})
    res['equity'] = res['equity'].ffill().fillna(1.0)
    res['position'] = res['position'].ffill().fillna(0.0)
    return res


# --- Metrics ---

def performance_stats(equity):
    """Calculate performance statistics"""
    eq = equity.dropna()
    if len(eq) < 2:
        return {
            'total_return': np.nan,
            'cagr': np.nan,
            'ann_vol': np.nan,
            'sharpe': np.nan,
            'max_drawdown': np.nan
        }
    
    returns = eq.pct_change().dropna()
    total_return = eq.iloc[-1] / eq.iloc[0] - 1
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1/years) - 1 if years > 0 else np.nan
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = cagr / ann_vol if ann_vol > 0 else np.nan

    # max drawdown
    roll_max = eq.cummax()
    drawdown = (eq - roll_max) / roll_max
    max_dd = drawdown.min()

    return {
        'total_return': total_return,
        'cagr': cagr,
        'ann_vol': ann_vol,
        'sharpe': sharpe,
        'max_drawdown': max_dd
    }


# --- Grid search + walk-forward ---

def grid_search(df, param_grid, walk_forward_splits=6):
    """
    Perform grid search with walk-forward validation
    """
    results = []
    dates = df.index
    n = len(dates)
    split_size = n // (walk_forward_splits + 1)

    print(f"Running grid search with {len(list(ParameterGrid(param_grid)))} parameter combinations...")
    
    for params in tqdm(list(ParameterGrid(param_grid))):
        scores = []
        
        # walk-forward splits
        for k in range(walk_forward_splits):
            train_start = 0
            train_end = split_size * (k+1)
            test_start = train_end
            test_end = test_start + split_size
            if test_end > n:
                break

            df_train = df.iloc[train_start:train_end]
            df_test = df.iloc[test_start:test_end]

            # Train set evaluation
            sig_train = generate_signals(df_train, lookback=params['lookback'], threshold=params['threshold'])
            bt_train = backtest(df_train, sig_train, vol_target=params['vol_target'])
            stats_train = performance_stats(bt_train['equity'])

            # Test set evaluation (FIXED: this was missing)
            sig_test = generate_signals(df_test, lookback=params['lookback'], threshold=params['threshold'])
            bt_test = backtest(df_test, sig_test, vol_target=params['vol_target'])
            stats_test = performance_stats(bt_test['equity'])

            scores.append({
                'train': stats_train,
                'test': stats_test,
                'train_period': (df_train.index[0], df_train.index[-1]),
                'test_period': (df_test.index[0], df_test.index[-1])
            })

        results.append({
            'params': params,
            'scores': scores
        })

    return results


# --- Visualization functions ---

def plot_equity_curve(df, signals, params):
    """Plot equity curve vs buy and hold"""
    bt = backtest(df, signals, vol_target=params['vol_target'])
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Equity curve
    axes[0].plot(bt.index, bt['equity'], label='Strategy', linewidth=2)
    buy_hold = df['adj_close'] / df['adj_close'].iloc[0]
    axes[0].plot(df.index, buy_hold, label='Buy & Hold', linewidth=2, alpha=0.7)
    axes[0].set_ylabel('Equity')
    axes[0].set_title(f'Equity Curve (Lookback={params["lookback"]}, Threshold={params["threshold"]:.2%})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Drawdown
    roll_max = bt['equity'].cummax()
    drawdown = (bt['equity'] - roll_max) / roll_max
    axes[1].fill_between(drawdown.index, drawdown, 0, alpha=0.3, color='red')
    axes[1].plot(drawdown.index, drawdown, color='red', linewidth=1)
    axes[1].set_ylabel('Drawdown')
    axes[1].set_title('Drawdown')
    axes[1].grid(True, alpha=0.3)
    
    # Position sizing
    axes[2].plot(bt.index, bt['position'], linewidth=1)
    axes[2].set_ylabel('Position Size')
    axes[2].set_xlabel('Date')
    axes[2].set_title('Position Sizing Over Time')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_monthly_returns(df, signals, params):
    """Plot monthly returns heatmap"""
    bt = backtest(df, signals, vol_target=params['vol_target'])
    returns = bt['equity'].pct_change()
    
    # Resample to monthly
    monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    
    # Create pivot table
    monthly_df = pd.DataFrame({
        'year': monthly_returns.index.year,
        'month': monthly_returns.index.month,
        'return': monthly_returns.values
    })
    
    pivot = monthly_df.pivot(index='month', columns='year', values='return')
    
    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(pivot.values * 100, cmap='RdYlGn', aspect='auto', vmin=-10, vmax=10)
    
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(12))
    ax.set_yticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.set_xlabel('Year')
    ax.set_ylabel('Month')
    ax.set_title('Monthly Returns Heatmap (%)')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Return (%)')
    
    # Add text annotations
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            if not np.isnan(pivot.values[i, j]):
                text = ax.text(j, i, f'{pivot.values[i, j]*100:.1f}',
                             ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    return fig


def plot_parameter_analysis(results):
    """Plot parameter grid search results"""
    # Extract results
    param_summary = []
    for result in results:
        params = result['params']
        scores = result['scores']
        
        # Average test performance across folds
        avg_sharpe = np.mean([s['test']['sharpe'] for s in scores if not np.isnan(s['test']['sharpe'])])
        avg_return = np.mean([s['test']['cagr'] for s in scores if not np.isnan(s['test']['cagr'])])
        avg_maxdd = np.mean([s['test']['max_drawdown'] for s in scores if not np.isnan(s['test']['max_drawdown'])])
        
        param_summary.append({
            'lookback': params['lookback'],
            'threshold': params['threshold'],
            'vol_target': params['vol_target'],
            'sharpe': avg_sharpe,
            'cagr': avg_return,
            'max_dd': avg_maxdd
        })
    
    df_summary = pd.DataFrame(param_summary)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Sharpe by lookback
    for vt in df_summary['vol_target'].unique():
        mask = df_summary['vol_target'] == vt
        axes[0, 0].plot(df_summary[mask]['lookback'], df_summary[mask]['sharpe'], 
                       marker='o', label=f'Vol Target={vt:.1%}')
    axes[0, 0].set_xlabel('Lookback Period')
    axes[0, 0].set_ylabel('Average Sharpe Ratio')
    axes[0, 0].set_title('Sharpe Ratio vs Lookback Period')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # CAGR by threshold
    for vt in df_summary['vol_target'].unique():
        mask = df_summary['vol_target'] == vt
        axes[0, 1].plot(df_summary[mask]['threshold'], df_summary[mask]['cagr'] * 100, 
                       marker='o', label=f'Vol Target={vt:.1%}')
    axes[0, 1].set_xlabel('Threshold')
    axes[0, 1].set_ylabel('Average CAGR (%)')
    axes[0, 1].set_title('CAGR vs Momentum Threshold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Scatter: Sharpe vs Max DD
    scatter = axes[1, 0].scatter(df_summary['max_dd'] * 100, df_summary['sharpe'], 
                                c=df_summary['lookback'], s=100, alpha=0.6, cmap='viridis')
    axes[1, 0].set_xlabel('Max Drawdown (%)')
    axes[1, 0].set_ylabel('Sharpe Ratio')
    axes[1, 0].set_title('Risk-Return Profile')
    plt.colorbar(scatter, ax=axes[1, 0], label='Lookback')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Heatmap: Sharpe by lookback and threshold
    pivot = df_summary.pivot_table(values='sharpe', index='threshold', columns='lookback', aggfunc='mean')
    im = axes[1, 1].imshow(pivot.values, cmap='RdYlGn', aspect='auto')
    axes[1, 1].set_xticks(range(len(pivot.columns)))
    axes[1, 1].set_xticklabels(pivot.columns)
    axes[1, 1].set_yticks(range(len(pivot.index)))
    axes[1, 1].set_yticklabels([f'{x:.2f}' for x in pivot.index])
    axes[1, 1].set_xlabel('Lookback Period')
    axes[1, 1].set_ylabel('Threshold')
    axes[1, 1].set_title('Sharpe Ratio Heatmap')
    plt.colorbar(im, ax=axes[1, 1], label='Sharpe Ratio')
    
    plt.tight_layout()
    return fig


def print_performance_summary(stats):
    """Print formatted performance statistics"""
    print("\n" + "="*60)
    print("PERFORMANCE SUMMARY")
    print("="*60)
    print(f"Total Return:      {stats['total_return']*100:>8.2f}%")
    print(f"CAGR:              {stats['cagr']*100:>8.2f}%")
    print(f"Annual Volatility: {stats['ann_vol']*100:>8.2f}%")
    print(f"Sharpe Ratio:      {stats['sharpe']:>8.2f}")
    print(f"Max Drawdown:      {stats['max_drawdown']*100:>8.2f}%")
    print("="*60 + "\n")


# --- Main execution ---



def main(
    ticker: str = "^GSPC",
    start: str = "2019-01-01",
    end: str = "2024-12-31",
    optimize: bool = True,
    lookbacks=(21, 42, 63, 126, 252),
    thresholds=(-0.05, 0.0, 0.05, 0.10),
    vol_targets=(0.10, 0.15),
    walk_forward_splits: int = 5,
    save_dir: str = "results",
):
    """Run the multi-asset style pipeline (single ticker by default) with optional grid-search.

    Notes:
    - This script was originally an experimentation notebook-like script. This `main()` turns it into
      a reproducible entrypoint, which is easier to present for internships.
    """
    os.makedirs(save_dir, exist_ok=True)

    print("Downloading data...")
    df = download_data(ticker=ticker, start=start, end=end)
    print(f"Data loaded: {len(df)} days from {df.index[0]} to {df.index[-1]}")

    if optimize:
        param_grid = {
            "lookback": list(lookbacks),
            "threshold": list(thresholds),
            "vol_target": list(vol_targets),
        }
        results = grid_search(df, param_grid, walk_forward_splits=walk_forward_splits)

        # Best by average test Sharpe
        best_result = None
        best_sharpe = -np.inf
        for result in results:
            avg_sharpe = np.mean([s["test"]["sharpe"] for s in result["scores"] if s.get("test")])
            if avg_sharpe > best_sharpe:
                best_sharpe = avg_sharpe
                best_result = result

        best_params = best_result["params"]
        print("\nBest parameters found:")
        print(f"  Lookback: {best_params['lookback']} days")
        print(f"  Threshold: {best_params['threshold']:.2%}")
        print(f"  Vol Target: {best_params['vol_target']:.2%}")
        print(f"  Average Test Sharpe: {best_sharpe:.2f}")
    else:
        results = []
        best_params = {"lookback": int(lookbacks[0]), "threshold": float(thresholds[0]), "vol_target": float(vol_targets[0])}
        print("Optimization disabled; running with:")
        print(best_params)

    # Run full backtest
    signals = generate_signals(df, lookback=best_params["lookback"], threshold=best_params["threshold"])
    bt = backtest(df, signals, vol_target=best_params["vol_target"])
    stats = performance_stats(bt["equity"])
    print_performance_summary(stats)

    print("Generating visualizations...")
    fig1 = plot_equity_curve(df, signals, best_params)
    fig1_path = os.path.join(save_dir, "equity_curve.png")
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved: {fig1_path}")

    fig2 = plot_monthly_returns(df, signals, best_params)
    fig2_path = os.path.join(save_dir, "monthly_returns.png")
    plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved: {fig2_path}")

    if results:
        fig3 = plot_parameter_analysis(results)
        fig3_path = os.path.join(save_dir, "parameter_analysis.png")
        plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
        print(f"  ✓ Saved: {fig3_path}")

    plt.show()
    return {"df": df, "signals": signals, "bt": bt, "stats": stats, "results": results, "best_params": best_params}


if __name__ == "__main__":
    main()
