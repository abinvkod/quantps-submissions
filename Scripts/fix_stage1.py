import re

with open('stage1report.tex', 'r') as f:
    content = f.read()

# Add \resizebox to all \begin{tabular}...\end{tabular}
def replace_tabular(match):
    return "\\resizebox{\\textwidth}{!}{\n" + match.group(0) + "\n}"

content = re.sub(r'\\begin\{tabular\}.*?\\end\{tabular\}', replace_tabular, content, flags=re.DOTALL)

# Add return histogram and QQ plot at the end of Section 2.1
section_2_1_end = r"underestimate drawdown depth and experience catastrophic stop-outs during regular market turbulence."
plots_2_1 = r"""underestimate drawdown depth and experience catastrophic stop-outs during regular market turbulence.

\begin{figure}[h!]
\centering
\begin{minipage}{0.48\textwidth}
  \centering
  \includegraphics[width=\linewidth]{return_histogram.png}
  \caption{Empirical Return Histogram vs Normal Distribution}
\end{minipage}\hfill
\begin{minipage}{0.48\textwidth}
  \centering
  \includegraphics[width=\linewidth]{return_qq_plot.png}
  \caption{Quantile-Quantile (Q-Q) Plot of Returns}
\end{minipage}
\end{figure}
"""
content = content.replace(section_2_1_end, plots_2_1)

# Add PCA plots at the end of Section 4.4
section_4_4_end = r"Retain PCA for volume features (\texttt{PC1}--\texttt{PC5}) to eliminate microstructure noise."
plots_4_4 = r"""Retain PCA for volume features (\texttt{PC1}--\texttt{PC5}) to eliminate microstructure noise.
\end{itemize}

\begin{figure}[h!]
\centering
\begin{minipage}{0.48\textwidth}
  \centering
  \includegraphics[width=\linewidth]{pca_price_variance.png}
  \caption{PCA Cumulative Explained Variance (Price Features)}
\end{minipage}\hfill
\begin{minipage}{0.48\textwidth}
  \centering
  \includegraphics[width=\linewidth]{pca_vol_variance.png}
  \caption{PCA Cumulative Explained Variance (Volume Features)}
\end{minipage}
\end{figure}
"""
content = content.replace(section_4_4_end + "\n\\end{itemize}", plots_4_4)

with open('stage1report_fixed.tex', 'w') as f:
    f.write(content)
