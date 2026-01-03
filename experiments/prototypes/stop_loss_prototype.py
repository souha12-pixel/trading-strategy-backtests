# NOTE: Prototype kept for iteration. TODO: Apply stop-loss exit logic in the trading rules.

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Télécharger les données
data = yf.download("SPY", start="2018-01-01", end="2024-12-31", auto_adjust=False)

momentum_window = 250
data["Signal"] = np.where(data["Close"] > data["Close"].shift(momentum_window), 1, 0)
data["Return"] = data["Close"].pct_change()

# Stratégie pure momentum
data["Strategy_Return_Pure"] = data["Signal"].shift(1) * data["Return"]
data["Cumulative_Strategy_Pure"] = (1 + data["Strategy_Return_Pure"].fillna(0)).cumprod()
data["Cumulative_Market"] = (1 + data["Return"].fillna(0)).cumprod()

# Stratégie avec gestion du risque (avec Stop-Loss)
def risk_management(df, capital=10000, target_risk=0.01, stop_factor=2):
    df = df.copy()

    # Calculer la volatilité
    df["Volatility"] = df["Return"].rolling(window=20).std()

    # Remplacer les NaN dans la volatilité
    df["Volatility"] = df["Volatility"].fillna(method='bfill').fillna(0)

    # Calculer la taille de la position
    df["Position_Size"] = (target_risk / df["Volatility"]).clip(upper=1)

    # Calculer le stop-loss
    stop_loss_values = df["Close"] * (1 - stop_factor * df["Volatility"])
    df = df.assign(Stop_Loss=stop_loss_values)

    # Calculer le rendement de la stratégie
    df["Strategy_Return_Risk"] = df["Position_Size"].shift(1).fillna(0) * df["Signal"] * df["Return"].fillna(0)

    # Calculer le capital cumulé
    df["Cumulative_Strategy_Risk"] = (1 + df["Strategy_Return_Risk"]).cumprod() * capital

    return df

data_risk = risk_management(data)

# Fonction de statistiques
def performance_metrics(series):
    series = series.dropna()
    if len(series) == 0:
        return {
            "Rendement annualisé": "N/A",
            "Ratio de Sharpe": "N/A",
            "Drawdown max": "N/A",
        }

    daily_return = series.mean()
    daily_vol = series.std()
    sharpe = (daily_return / daily_vol) * np.sqrt(252) if daily_vol != 0 else np.nan
    total_return = (1 + series).cumprod().iloc[-1] - 1
    annual_return = (1 + total_return) ** (252 / len(series)) - 1
    cummax = (1 + series).cumprod().cummax()
    drawdown = ((1 + series).cumprod() - cummax) / cummax
    max_drawdown = drawdown.min()
    return {
        "Rendement annualisé": f"{annual_return*100:.2f} %" if not np.isnan(annual_return) else "N/A",
        "Ratio de Sharpe": f"{sharpe:.2f}" if not np.isnan(sharpe) else "N/A",
        "Drawdown max": f"{max_drawdown*100:.2f} %" if not np.isnan(max_drawdown) else "N/A",
    }

# Comparaison
stats_pure = performance_metrics(data["Strategy_Return_Pure"])
stats_risk = performance_metrics(data_risk["Strategy_Return_Risk"])

plt.figure(figsize=(12, 6))
plt.plot(data["Cumulative_Market"], label="SPY (Buy & Hold)", alpha=0.5)
plt.plot(data["Cumulative_Strategy_Pure"], label="Momentum Pur", alpha=0.8)
plt.plot(data_risk["Cumulative_Strategy_Risk"], label="Momentum + Risk Mgmt + Stop-Loss", alpha=0.8)
plt.title("Comparaison des stratégies")
plt.legend()
plt.show()

print("Statistiques Momentum Pur :")
for k, v in stats_pure.items():
    print(f"{k:<20}: {v}")

print("\nStatistiques Momentum + Risk Mgmt + Stop-Loss :")
for k, v in stats_risk.items():
    print(f"{k:<20}: {v}")
