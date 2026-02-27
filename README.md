## Futures Backtesting (VectorBT)\n
\n
Backtest three strategy archetypes (Trend Following, Scalping, Mean Reversion) on Yahoo Finance continuous S&P 500 E-mini futures data (`ES=F`) using VectorBT.\n
\n
### Quickstart\n
\n
- **Install**:\n
\n
```bash\n
pip install -r requirements.txt\n
```\n
\n
- **Run CLI backtest**:\n
\n
```bash\n
python backtester.py\n
```\n
\n
- **Run notebook**:\n
Open `Backtest_ES_VectorBT.ipynb` and run cells top-to-bottom.\n
\n
### Prop-firm constraint\n
Simulates a $50,000 account with a **$2,000 trailing drawdown** barrier. A strategy is flagged as failed if the equity curve’s peak-to-trough drawdown exceeds $2,000 at any point.\n
