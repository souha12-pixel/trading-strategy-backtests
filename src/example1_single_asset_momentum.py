import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def run_single_asset_momentum(
    ticker: str = "SPY",
    start: str = "2018-01-01",
    end: str = "2024-12-31",
    window: int = 63,
    show_plots: bool = True,
):
    """Simple single-asset momentum signal demo.

    Downloads OHLCV data (Yahoo Finance), computes returns + a momentum series,
    and plots price/returns/momentum + entry/exit markers.
    """
    data = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if data.empty:
        raise ValueError(f"No data returned for ticker={ticker}.")

    # Basic features
    data["Return"] = data["Adj Close"].pct_change()
    data["LogReturn"] = np.log(data["Adj Close"] / data["Adj Close"].shift(1))

    # Momentum (e.g., 63 trading days ≈ 1 quarter)
    data["Momentum"] = data["Adj Close"] / data["Adj Close"].shift(window) - 1

    # Signal: long when momentum > 0
    data["Signal"] = (data["Momentum"] > 0).astype(int)

    if show_plots:
        # Overview plots
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        axes[0].plot(data["Adj Close"], label="Adjusted price")
        axes[0].legend()
        axes[1].plot(data["Return"], label="Daily return")
        axes[1].legend()
        axes[2].plot(data["Momentum"], label=f"Momentum ({window} days)")
        axes[2].axhline(0, linestyle="--")
        axes[2].legend()
        fig.suptitle(f"Single-asset momentum demo: {ticker}")

        # Entry/exit markers
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data["Close"], label=f"Price ({ticker})", alpha=0.7)
        plt.plot(
            data.loc[data["Signal"] == 1].index,
            data.loc[data["Signal"] == 1, "Close"],
            "^",
            markersize=7,
            label="Long",
        )
        plt.plot(
            data.loc[data["Signal"] == 0].index,
            data.loc[data["Signal"] == 0, "Close"],
            "v",
            markersize=7,
            label="Flat",
        )
        plt.title(f"Momentum signal (window={window}) on {ticker}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return data


def main():
    # Defaults are intentionally simple; use run.py for CLI options.
    run_single_asset_momentum()


if __name__ == "__main__":
    main()
