# momentum_backtest.py
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import yfinance as yf
import backtrader as bt
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from math import floor
import itertools

try:
    from joblib import Parallel, delayed
    JOBLIB = True
except Exception:
    JOBLIB = False

# --------------------------
# 1) Paramètres généraux
# --------------------------
TICKER = "SPY"
START = "2019-01-01"
END = "2025-10-30"
INITIAL_CASH = 100000.0

# --------------------------
# 2) Indicateurs / Strategy
# --------------------------
class MomentumRiskStrategy(bt.Strategy):
    params = (
        ('momentum_window', 90),
        ('momentum_threshold', 0.0),
        ('atr_period', 14),
        ('atr_mult', 2.0),
        ('risk_per_trade', 0.01),
        ('printlog', False),
    )

    def log(self, txt, dt=None):
        if self.params.printlog:
            dt = dt or self.datas[0].datetime.date(0)
            print(f"{dt.isoformat()} {txt}")

    def __init__(self):
        d = self.datas[0]
        self.close_vec = d.close
        self.atr = bt.indicators.ATR(d, period=self.params.atr_period)
        self.order = None
        self.entry_price = None
        self.addminperiod(self.params.momentum_window + 1)

    def next(self):
        if len(self.data) <= self.params.momentum_window:
            return

        momentum = (self.data.close[0] / self.data.close[-self.params.momentum_window]) - 1.0

        pos_size = self.position.size
        available_cash = self.broker.get_cash()
        portfolio_value = self.broker.getvalue()
        atr_val = self.atr[0] if self.atr[0] is not None else 0.0
        stop_distance = self.params.atr_mult * atr_val if atr_val > 0 else 0.0

        # ENTRY condition
        if not self.position:
            if momentum > self.params.momentum_threshold and stop_distance > 0:
                risk_dollars = portfolio_value * self.params.risk_per_trade
                if stop_distance <= 0:
                    return
                size = floor(risk_dollars / stop_distance)
                max_affordable = floor(available_cash / self.data.close[0])
                size = max(0, min(size, max_affordable))
                if size > 0:
                    self.order = self.buy(size=size)
                    self.entry_price = self.data.close[0]
                    self.log(f"BUY {size} @ {self.entry_price:.2f}, momentum={momentum:.4f}")
        else:
            # check stop-loss
            if stop_distance > 0 and self.entry_price is not None:
                stop_price = self.entry_price - stop_distance
                if self.data.close[0] <= stop_price:
                    self.log(f"STOP LOSS hit at {self.data.close[0]:.2f} (stop {stop_price:.2f})")
                    self.close()
                    self.entry_price = None
            # momentum exit
            momentum_now = (self.data.close[0] / self.data.close[-self.params.momentum_window]) - 1.0
            if momentum_now <= self.params.momentum_threshold:
                self.log(f"MOMENTUM exit at {self.data.close[0]:.2f}, momentum={momentum_now:.4f}")
                self.close()
                self.entry_price = None

    def notify_order(self, order):
        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(f"ORDER BUY EXECUTED @ {order.executed.price:.2f}, size={order.executed.size}")
            elif order.issell():
                self.log(f"ORDER SELL EXECUTED @ {order.executed.price:.2f}, size={order.executed.size}")
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log("Order Canceled/Margin/Rejected")
        self.order = None

    def stop(self):
        pnl = self.broker.getvalue() - INITIAL_CASH
        self.log(f"Ending Value {self.broker.getvalue():.2f}, P&L {pnl:.2f}")

# --------------------------
# 3) Utility metrics
# --------------------------
def compute_metrics(equity_series, returns_series):
    total_ret = equity_series.iloc[-1] / equity_series.iloc[0] - 1.0
    days = (equity_series.index[-1] - equity_series.index[0]).days
    annual_ret = (1.0 + total_ret) ** (365.0 / days) - 1.0

    ann_vol = returns_series.std() * np.sqrt(252)
    sharpe = (returns_series.mean() * 252) / ann_vol if ann_vol != 0 else np.nan

    roll_max = equity_series.cummax()
    drawdown = (equity_series - roll_max) / roll_max
    max_dd = drawdown.min()

    return {
        "total_return": total_ret,
        "annual_return": annual_ret,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "equity": equity_series,
        "drawdown": drawdown
    }

# --------------------------
# 4) Backtest runner
# --------------------------
def run_backtest(params, data, initial_cash=INITIAL_CASH, return_cerebro=False):
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(initial_cash)
    cerebro.addstrategy(MomentumRiskStrategy,
                        momentum_window=params["momentum_window"],
                        momentum_threshold=params["momentum_threshold"],
                        atr_period=params["atr_period"],
                        atr_mult=params["atr_mult"],
                        risk_per_trade=params["risk_per_trade"],
                        printlog=False)
    datafeed = bt.feeds.PandasData(dataname=data)
    cerebro.adddata(datafeed)
    cerebro.addsizer(bt.sizers.FixedSize, stake=1)
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='timereturn')
    result = cerebro.run(maxcpus=1)
    strat = result[0]
    tr = strat.analyzers.timereturn.get_analysis()
    tr_series = pd.Series(tr).sort_index()
    equity = (1 + tr_series).cumprod() * initial_cash
    daily_ret = tr_series
    metrics = compute_metrics(equity, daily_ret)
    if return_cerebro:
        return metrics, cerebro, strat
    return metrics

# --------------------------
# 5) Data load
# --------------------------
def load_data(ticker=TICKER, start=START, end=END):
    # Utiliser auto_adjust=True pour avoir Adj Close directement dans Close
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    
    # Gérer le MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # S'assurer que nous avons toutes les colonnes nécessaires
    df.columns = [str(col).strip() for col in df.columns]
    
    # Si 'Adj Close' n'existe pas, le créer à partir de Close
    if 'Adj Close' not in df.columns:
        if 'Close' in df.columns:
            df['Adj Close'] = df['Close']
        else:
            raise ValueError("Impossible de trouver les colonnes Close ou Adj Close")
    
    required_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    df = df[required_cols].dropna()
    
    return df

# --------------------------
# 6) Walk-forward optimization
# --------------------------
def walk_forward_opt(data, param_grid, train_window_years=3, test_window_years=1):
    start_date = data.index[0].date()
    end_date = data.index[-1].date()

    results = []
    cur_train_start = start_date
    
    while True:
        train_end = cur_train_start + timedelta(days=int(365*train_window_years))
        test_end = train_end + timedelta(days=int(365*test_window_years))
        if test_end > end_date:
            break
        train_df = data[(data.index.date >= cur_train_start) & (data.index.date < train_end)]
        test_df = data[(data.index.date >= train_end) & (data.index.date < test_end)]

        if len(train_df) < 30 or len(test_df) < 30:
            break

        def eval_on_train(param_tuple):
            p = dict(
                momentum_window=param_tuple[0],
                momentum_threshold=param_tuple[1],
                atr_period=param_tuple[2],
                atr_mult=param_tuple[3],
                risk_per_trade=param_tuple[4],
            )
            try:
                m = run_backtest(p, train_df)
                return (p, m["annual_return"])
            except Exception as e:
                print(f"Error with params {p}: {e}")
                return (p, -999)

        param_list = list(param_grid)
        # Désactiver joblib car problème de sérialisation avec Backtrader
        # if JOBLIB:
        #     scores = Parallel(n_jobs=-1)(delayed(eval_on_train)(t) for t in param_list)
        # else:
        #     scores = [eval_on_train(t) for t in param_list]
        
        # Utiliser un simple loop avec barre de progression
        scores = []
        print(f"  Testing {len(param_list)} parameter combinations...")
        for i, t in enumerate(param_list):
            if (i + 1) % 6 == 0 or i == len(param_list) - 1:
                print(f"    Progress: {i+1}/{len(param_list)}", end='\r')
            scores.append(eval_on_train(t))
        print()  # nouvelle ligne après la barre de progression

        best_param, best_score = max(scores, key=lambda x: x[1])
        test_metrics = run_backtest(best_param, test_df)
        results.append({
            "train_start": cur_train_start,
            "train_end": train_end,
            "test_end": test_end,
            "best_param": best_param,
            "train_score": best_score,
            "test_metrics": test_metrics
        })

        cur_train_start = cur_train_start + timedelta(days=int(365*test_window_years))

    return results

# --------------------------
# 7) Main execution
# --------------------------
if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    print(f"Data loaded: {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")

    df6 = df.copy()

    default_params = {
        "momentum_window": 90,
        "momentum_threshold": 0.0,
        "atr_period": 14,
        "atr_mult": 2.0,
        "risk_per_trade": 0.01
    }
    
    print("\nRunning baseline backtest...")
    base_metrics = run_backtest(default_params, df6, return_cerebro=False)
    print(f"Baseline annual return: {base_metrics['annual_return']*100:.2f}%")
    print(f"Baseline Sharpe: {base_metrics['sharpe']:.2f}")
    print(f"Baseline Max Drawdown: {base_metrics['max_drawdown']*100:.2f}%")

    # Parameter grid
    mwindows = [60, 90, 120]
    mthres = [0.0, 0.02]
    atr_periods = [14]
    atr_mults = [1.5, 2.0, 3.0]
    risk_per_trades = [0.005, 0.01]

    grid = list(itertools.product(mwindows, mthres, atr_periods, atr_mults, risk_per_trades))
    print(f"\nGrid size: {len(grid)} param combos")

    print("Running walk-forward optimization (this can take a while)...")
    wf_results = walk_forward_opt(df6, grid, train_window_years=3, test_window_years=1)

    # Summarize results
    print("\n" + "="*60)
    print("WALK-FORWARD OPTIMIZATION RESULTS")
    print("="*60)
    
    all_test_metrics = []
    for r in wf_results:
        m = r["test_metrics"]
        row = dict(
            train_start=str(r["train_start"]),
            train_end=str(r["train_end"]),
            test_end=str(r["test_end"]),
            best_param=r["best_param"],
            test_annual_return=m["annual_return"],
            test_sharpe=m["sharpe"],
            test_max_dd=m["max_drawdown"]
        )
        all_test_metrics.append(row)
        print(f"\nWF period: {row['train_start']} -> {row['test_end']}")
        print(f"  Best params: {row['best_param']}")
        print(f"  Test ann return: {row['test_annual_return']*100:.2f}%")
        print(f"  Test sharpe: {row['test_sharpe']:.2f}")
        print(f"  Test max DD: {row['test_max_dd']*100:.2f}%")

    # Plot baseline equity curve
    print("\n\nGenerating plots...")
    metrics, cerebro, strat = run_backtest(default_params, df6, return_cerebro=True)
    tr = strat.analyzers.timereturn.get_analysis()
    tr_series = pd.Series(tr).sort_index()
    equity = (1 + tr_series).cumprod() * INITIAL_CASH
    drawdown = metrics["drawdown"]

    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(equity.index, equity.values, linewidth=2)
    ax[0].set_title("Equity Curve (Baseline Parameters)", fontsize=14, fontweight='bold')
    ax[0].set_ylabel("Portfolio Value ($)", fontsize=12)
    ax[0].grid(True, alpha=0.3)
    ax[0].axhline(y=INITIAL_CASH, color='r', linestyle='--', alpha=0.5, label='Initial Capital')
    ax[0].legend()
    
    ax[1].fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
    ax[1].plot(drawdown.index, drawdown.values, linewidth=2, color='darkred')
    ax[1].set_title("Drawdown", fontsize=14, fontweight='bold')
    ax[1].set_ylabel("Drawdown (%)", fontsize=12)
    ax[1].set_xlabel("Date", fontsize=12)
    ax[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

    print("\nDone!")