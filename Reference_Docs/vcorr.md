# Volume-Based (VB) Feature Forensics Mapping (Incl. Dollar Volume)
This document maps every single masked `VB` feature to the custom volume indicator it most strongly correlates with. We tested both Share Volume and Dollar Volume.

> **✅ SOLVED:** Indicates a mathematical exact match (`> 0.999`).

> **🔍 PROXY:** Indicates the closest match we found.


| Dataset Feature | Most Correlated Indicator | Correlation (r) | Status |
| :--- | :--- | :--- | :--- |
| **VB1_T1** | `Vol_EMA_10` | 0.58952 | 🔍 PROXY |
| **VB1_T2** | `Vol_EMA_10` | 0.64507 | 🔍 PROXY |
| **VB1_T3** | `Vol_EMA_30` | 0.59150 | 🔍 PROXY |
| **VB1_T4** | `Vol_SMA_60` | 0.65207 | 🔍 PROXY |
| **VB1_T5** | `Vol_SMA_60` | 0.67692 | 🔍 PROXY |
| **VB1_T6** | `Vol_Sum_120` | 0.59223 | 🔍 PROXY |
| **VB1_T7** | `Vol_Sum_300` | 0.73800 | 🔍 PROXY |
| **VB1_T8** | `DVol_EMA_300` | 0.78652 | 🔍 PROXY |
| **VB1_T9** | `DVol_EMA_300` | 0.80050 | 🔍 PROXY |
| **VB1_T10** | `DVol_EMA_300` | 0.54665 | 🔍 PROXY |
| **VB1_T11** | `DVol_EMA_300` | 0.63109 | 🔍 PROXY |
| **VB1_T12** | `DVol_EMA_300` | 0.80359 | 🔍 PROXY |
| **VB2_T1** | `Vol_StdDev_120` | -0.22723 | 🔍 PROXY |
| **VB2_T2** | `Vol_StdDev_10` | -0.31261 | 🔍 PROXY |
| **VB2_T3** | `Vol_StdDev_30` | -0.32896 | 🔍 PROXY |
| **VB2_T4** | `Vol_StdDev_120` | -0.37698 | 🔍 PROXY |
| **VB2_T5** | `Vol_StdDev_120` | -0.44848 | 🔍 PROXY |
| **VB2_T6** | `Vol_StdDev_300` | -0.54646 | 🔍 PROXY |
| **VB2_T7** | `DVol_Max_300` | -0.86044 | 🔍 PROXY |
| **VB2_T8** | `Vol_SMA_300` | -0.62500 | 🔍 PROXY |
| **VB2_T9** | `Vol_SMA_300` | -0.47755 | 🔍 PROXY |
| **VB2_T10** | `Vol_Sum_300` | -0.60662 | 🔍 PROXY |
| **VB2_T11** | `Vol_SMA_300` | -0.58887 | 🔍 PROXY |
| **VB2_T12** | `DVol_EMA_300` | 0.78797 | 🔍 PROXY |
| **VB3_T1** | `Vol_StdDev_10` | -0.21228 | 🔍 PROXY |
| **VB3_T2** | `Vol_StdDev_120` | -0.27583 | 🔍 PROXY |
| **VB3_T3** | `Vol_StdDev_120` | -0.33803 | 🔍 PROXY |
| **VB3_T4** | `Vol_StdDev_120` | -0.40385 | 🔍 PROXY |
| **VB3_T5** | `Vol_StdDev_120` | -0.46887 | 🔍 PROXY |
| **VB3_T6** | `DVol_StdDev_120` | -0.43617 | 🔍 PROXY |
| **VB3_T7** | `DVol_Max_300` | -0.81187 | 🔍 PROXY |
| **VB3_T8** | `Vol_SMA_300` | -0.83122 | 🔍 PROXY |
| **VB3_T9** | `Vol_Sum_300` | -0.75028 | 🔍 PROXY |
| **VB3_T10** | `Vol_Sum_300` | -0.80180 | 🔍 PROXY |
| **VB3_T11** | `Vol_SMA_300` | -0.79630 | 🔍 PROXY |
| **VB3_T12** | `DVol_EMA_300` | 0.60911 | 🔍 PROXY |
| **VB4_T1** | `Vol_StdDev_10` | -0.21228 | 🔍 PROXY |
| **VB4_T2** | `Vol_StdDev_120` | -0.27582 | 🔍 PROXY |
| **VB4_T3** | `Vol_StdDev_120` | -0.33803 | 🔍 PROXY |
| **VB4_T4** | `Vol_StdDev_120` | -0.40385 | 🔍 PROXY |
| **VB4_T5** | `Vol_StdDev_120` | -0.46887 | 🔍 PROXY |
| **VB4_T6** | `DVol_StdDev_120` | -0.43619 | 🔍 PROXY |
| **VB4_T7** | `DVol_Max_300` | -0.81188 | 🔍 PROXY |
| **VB4_T8** | `Vol_Sum_300` | -0.83121 | 🔍 PROXY |
| **VB4_T9** | `Vol_SMA_300` | -0.75027 | 🔍 PROXY |
| **VB4_T10** | `Vol_SMA_300` | -0.80180 | 🔍 PROXY |
| **VB4_T11** | `Vol_Sum_300` | -0.79630 | 🔍 PROXY |
| **VB4_T12** | `DVol_EMA_300` | 0.60911 | 🔍 PROXY |
| **VB5_T1** | `Vol_EMA_10` | -0.31615 | 🔍 PROXY |
| **VB5_T2** | `Vol_EMA_10` | -0.35660 | 🔍 PROXY |
| **VB5_T3** | `Vol_EMA_30` | -0.44405 | 🔍 PROXY |
| **VB5_T4** | `Vol_EMA_60` | -0.57197 | 🔍 PROXY |
| **VB5_T5** | `Vol_SMA_60` | -0.59505 | 🔍 PROXY |
| **VB5_T6** | `Vol_SMA_120` | -0.52509 | 🔍 PROXY |
| **VB5_T7** | `DVol_EMA_300` | -0.81606 | 🔍 PROXY |
| **VB5_T8** | `DVol_EMA_300` | -0.84454 | 🔍 PROXY |
| **VB5_T9** | `DVol_EMA_300` | -0.88367 | 🔍 PROXY |
| **VB5_T10** | `DVol_EMA_300` | -0.83936 | 🔍 PROXY |
| **VB5_T11** | `DVol_EMA_300` | -0.90386 | 🔍 PROXY |
| **VB5_T12** | `DVol_SMA_300` | -0.81143 | 🔍 PROXY |
| **VB6_T1** | `Vol_StdDev_10` | 0.09562 | 🔍 PROXY |
| **VB6_T2** | `DVol_StdDev_10` | 0.08911 | 🔍 PROXY |
| **VB6_T3** | `Vol_Min_120` | -0.05537 | 🔍 PROXY |
| **VB6_T4** | `Vol_Min_120` | -0.05737 | 🔍 PROXY |
| **VB6_T5** | `DVol_SMA_30` | 0.06226 | 🔍 PROXY |
| **VB6_T6** | `DVol_EMA_300` | 0.07843 | 🔍 PROXY |
| **VB6_T7** | `DVol_EMA_300` | 0.12480 | 🔍 PROXY |
| **VB6_T8** | `DVol_EMA_300` | 0.13108 | 🔍 PROXY |
| **VB6_T9** | `DVol_Max_300` | 0.14292 | 🔍 PROXY |
| **VB6_T10** | `DVol_Max_300` | 0.17666 | 🔍 PROXY |
| **VB6_T11** | `DVol_Max_300` | 0.19042 | 🔍 PROXY |
| **VB6_T12** | `DVol_Max_300` | 0.21039 | 🔍 PROXY |