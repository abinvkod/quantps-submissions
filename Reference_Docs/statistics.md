# Part 1 & 2: Descriptive Statistics & Distribution Analysis

## 1. Data Hygiene Summary
The provided high-frequency dataset ("EBX") was ingested utilizing a strict 1-second sampling frequency grid. To prevent look-ahead bias, a **Forward-Fill (ffill)** policy was applied. 
Days 65-79 were identified as missing from the raw Kaggle dataset, which was handled natively via episodic intraday processing (treating each trading day as an independent session).

*   **Total Rows Analyzed:** 1,596,012
*   **Missing / Duplicate Timestamps:** 0
*   **NaN / Negative Prices:** 0
*   **Suspicious Ticks (>5% jumps):** 0

## 2. Descriptive Statistics (Representative Sample: Day 1)

| Metric | Price Level | 1-Second Log Returns |
| :--- | :--- | :--- |
| **Mean** | 100.113 | 0.000000 |
| **Median** | 100.104 | 0.000000 |
| **Std Deviation (Vol)**| 0.0947 | 0.000021 |
| **Skewness** | 0.543 | -0.965 |
| **Kurtosis** | -0.173 | **19.545** |

### Surprising Findings (Microstructure Noise)
The 1-lag Autocorrelation of the 1-second returns was calculated at **-0.038**. In a perfectly efficient, random-walk market, this value should be zero. The negative autocorrelation is empirical evidence of the **bid-ask bounce**—a market microstructure phenomenon where the traded price rapidly bounces between the bid and ask quotes, inducing artificial negative serial correlation at high frequencies.

---

## 3. Distribution & Tail Analysis

### Normality Testing
To test the assumption of normality, we evaluated the 1-minute returns using the Jarque-Bera and Shapiro-Wilk statistical tests.

*   **Jarque-Bera Statistic:** 9427.97 (p-value: 0.000)
*   **Shapiro-Wilk Statistic:** 0.964 (p-value: 2.62e-33)

**Inference:** With p-values effectively at absolute zero, we conclusively reject the null hypothesis that EBX returns are normally distributed. A standard normal distribution has a kurtosis of 3; our data exhibits a kurtosis of 19.5, indicating extremely "fat tails" (Leptokurtic distribution). 

### Sigma-Event Analysis ($3\sigma$ events)

| Threshold | Actual Observations | Expected (If Normal) |
| :--- | :--- | :--- |
| **Outside $1\sigma$** | 5,973 | ~ 7,386 |
| **Outside $2\sigma$** | 1,269 | ~ 1,059 |
| **Outside $3\sigma$** | **384** | **~ 62** |

### Risk Management Implications (The Failure of Gaussian VaR)
A naive Gaussian Value-at-Risk (VaR) model assumes that extreme market movements are exceptionally rare. Based on the normal distribution, a $3\sigma$ price drop should only occur roughly 62 times in our sample. 
In reality, the market breached this threshold **384 times** (more than a 600% increase over theoretical expectations). 

If a risk manager applied a standard Gaussian VaR to the EBX asset, they would drastically underestimate tail risk. The portfolio would routinely breach its maximum loss limits, exposing the firm to catastrophic ruin during volatile regimes. Robust risk models for this asset must incorporate heavy-tailed distributions or dynamic volatility targeting (e.g., GARCH).
