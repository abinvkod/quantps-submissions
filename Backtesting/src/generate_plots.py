import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from ingestion import load_and_clean_day
import os

def generate_distribution_plots():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading data for plots...")
    df = load_and_clean_day(file_path)
    
    # 1-min returns
    prices = df['Price'].dropna()
    returns = np.log(prices / prices.shift(60)).dropna()
    
    # Clean infinities just in case
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Plot 1: Histogram vs Fitted Normal
    plt.figure(figsize=(10, 6))
    
    # Plot histogram
    plt.hist(returns, bins=100, density=True, alpha=0.6, color='blue', label='Empirical Returns')
    
    # Fit normal distribution
    mu, std = stats.norm.fit(returns)
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p = stats.norm.pdf(x, mu, std)
    
    # Plot normal curve
    plt.plot(x, p, 'k', linewidth=2, label=f'Fitted Normal\n($\mu$={mu:.6f}, $\sigma$={std:.6f})')
    plt.title('1-Minute Returns: Histogram vs. Fitted Normal Distribution')
    plt.xlabel('Log Return')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    hist_path = os.path.join(os.getcwd(), 'return_histogram.png')
    plt.savefig(hist_path, bbox_inches='tight')
    plt.close()
    
    # Plot 2: QQ-Plot
    plt.figure(figsize=(8, 8))
    stats.probplot(returns, dist="norm", plot=plt)
    plt.title('QQ-Plot: 1-Minute Returns vs Normal Distribution')
    plt.grid(True, alpha=0.3)
    
    qq_path = os.path.join(os.getcwd(), 'return_qq_plot.png')
    plt.savefig(qq_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved plots to {hist_path} and {qq_path}")

if __name__ == "__main__":
    generate_distribution_plots()
