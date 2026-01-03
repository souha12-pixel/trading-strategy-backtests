import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = yf.download("SPY", start="2018-01-01", end="2024-12-31", auto_adjust=False)

# Paramètre pour le signal momentum (par exemple, 50 jours)
momentum_window = 50

# Génération du signal momentum : 1 si le prix actuel > prix il y a `momentum_window` jours, sinon 0
data["Signal"] = np.where(data["Close"] > data["Close"].shift(momentum_window), 1, 0)

# Calcul des rendements
data["Return"] = data["Close"].pct_change()
data["Strategy_Return"] = data["Signal"].shift(1) * data["Return"]

# Calcul des rendements cumulés
data["Cumulative_Market"] = (1 + data["Return"]).cumprod()
data["Cumulative_Strategy"] = (1 + data["Strategy_Return"]).cumprod()

# --- Fonction de statistiques ---
def performance_metrics(df):
    daily_return = df["Strategy_Return"].mean()
    daily_vol = df["Strategy_Return"].std()
    sharpe = (daily_return / daily_vol) * np.sqrt(252)
    
    total_return = df["Cumulative_Strategy"].iloc[-1] - 1
    annual_return = (1 + total_return)**(252 / len(df)) - 1
    
    cummax = df["Cumulative_Strategy"].cummax()
    drawdown = (df["Cumulative_Strategy"] - cummax) / cummax
    max_drawdown = drawdown.min()
    
    return {
        "Rendement annualisé": f"{annual_return*100:.2f} %",
        "Ratio de Sharpe": f"{sharpe:.2f}",
        "Drawdown max": f"{max_drawdown*100:.2f} %",
    }

stats = performance_metrics(data)

# --- Visualisation du backtest ---
plt.figure(figsize=(12, 6))
plt.plot(data["Cumulative_Market"], label="SPY (Buy & Hold)", alpha=0.6)
plt.plot(data["Cumulative_Strategy"], label="Stratégie Momentum", alpha=0.8)
plt.title("Comparaison des rendements cumulés")
plt.legend()
plt.show()

# --- Résultats ---
print("Statistiques de performance :")
for k, v in stats.items():
    print(f"{k:<20}: {v}")
    