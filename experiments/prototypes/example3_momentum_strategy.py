import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Télécharger les données ---
data = yf.download("SPY", start="2018-01-01", end="2024-12-31", auto_adjust=False)
momentum_window = 50
data["Signal"] = np.where(data["Close"] > data["Close"].shift(momentum_window), 1, 0)
data["Return"] = data["Close"].pct_change()

# --- Stratégie pure momentum ---
data["Strategy_Return_Pure"] = data["Signal"].shift(1) * data["Return"]
data["Cumulative_Strategy_Pure"] = (1 + data["Strategy_Return_Pure"]).cumprod()
data["Cumulative_Market"] = (1 + data["Return"]).cumprod()

# --- Stratégie avec gestion du risque (sans Stop-Loss) ---
def risk_management(df, capital=10000, target_risk=0.01):
    df = df.copy()

    # Volatilité dynamique sur 20 jours
    df["Volatility"] = df["Return"].rolling(window=20).std()

    # Taille de position dynamique
    df["Position_Size"] = (target_risk / df["Volatility"]).clip(upper=1).fillna(0)

    # Rendement de la stratégie
    df["Strategy_Return_Risk"] = df["Position_Size"].shift(1) * df["Signal"].shift(1) * df["Return"]

    # Capital cumulé
    df["Cumulative_Strategy_Risk"] = (1 + df["Strategy_Return_Risk"]).cumprod() * capital

    return df

data_risk = risk_management(data)

# --- Fonction de statistiques ---
def performance_metrics(series):
    series = series.dropna()
    daily_return = series.mean()
    daily_vol = series.std()
    sharpe = (daily_return / daily_vol) * np.sqrt(252)
    total_return = (1 + series).cumprod().iloc[-1] - 1
    annual_return = (1 + total_return) ** (252 / len(series)) - 1
    cummax = (1 + series).cumprod().cummax()
    drawdown = ((1 + series).cumprod() - cummax) / cummax
    max_drawdown = drawdown.min()
    return {
        "Rendement annualisé": f"{annual_return*100:.2f} %",
        "Ratio de Sharpe": f"{sharpe:.2f}",
        "Drawdown max": f"{max_drawdown*100:.2f} %",
    }

# --- Comparaison ---
stats_pure = performance_metrics(data["Strategy_Return_Pure"])
stats_risk = performance_metrics(data_risk["Strategy_Return_Risk"])

plt.figure(figsize=(12, 6))
plt.plot(data["Cumulative_Market"], label="SPY (Buy & Hold)", alpha=0.5)
plt.plot(data["Cumulative_Strategy_Pure"], label="Momentum Pur", alpha=0.8)
#plt.plot(data_risk["Cumulative_Strategy_Risk"], label="Momentum + Risk Mgmt", alpha=0.8)
plt.title("Comparaison des stratégies")
plt.legend()
plt.show()

print("Statistiques Momentum Pur :")
for k, v in stats_pure.items():
    print(f"{k:<20}: {v}")

print("\nStatistiques Momentum + Risk Mgmt :")
for k, v in stats_risk.items():
    print(f"{k:<20}: {v}")
