import json
import warnings
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

from strategy import PullbackToMAStrategy

warnings.filterwarnings("ignore")


class Backtest:
    def __init__(self, config_path: str = "config.json"):
        with open(config_path) as f:
            self.config = json.load(f)

        self.ticker: str = self.config["ticker"]
        self.start_date: str = self.config["start_date"]
        self.end_date: str = self.config["end_date"]
        self.initial_capital: float = float(self.config["initial_capital"])
        self.annual_addition: float = float(self.config["annual_addition"])

        sc = self.config["strategy"]
        self.strategy = PullbackToMAStrategy(
            ema_period=sc["ema_period"],
            sma_period=sc["sma_period"],
            risk_reward_ratio=sc["risk_reward_ratio"],
            risk_per_trade_pct=sc["risk_per_trade_pct"],
            volume_ma_period=sc["volume_ma_period"],
            pullback_tolerance=sc["pullback_tolerance"],
        )

        self.cash: float = self.initial_capital
        self.open_position: dict | None = None
        self.trades: list[dict] = []
        self.daily_records: list[dict] = []

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _load_data(self) -> pd.DataFrame:
        print(f"[1/4] Downloading {self.ticker}  ({self.start_date} → {self.end_date}) ...")
        df = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=True,
            progress=False,
        )
        print(df.shape)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        print(f"[1/4] {len(df)} trading days loaded")
        return df

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def _enter_position(self, entry_price: float, stop: float, target: float) -> None:
        risk_per_share = entry_price - stop
        if risk_per_share <= 0.01:
            return

        risk_amount = self.cash * self.strategy.risk_per_trade_pct
        shares = risk_amount / risk_per_share
        cost = shares * entry_price

        if cost > self.cash:
            shares = self.cash / entry_price
            cost = shares * entry_price

        if shares < 0.001 or cost < 10:
            return

        self.cash -= cost
        self.open_position = {
            "entry_price": entry_price,
            "shares": shares,
            "cost": cost,
            "stop": stop,
            "target": target,
        }

    def _close_position(self, date: pd.Timestamp, exit_price: float, reason: str) -> None:
        pos = self.open_position
        proceeds = pos["shares"] * exit_price
        pnl = proceeds - pos["cost"]
        self.cash += proceeds
        self.trades.append(
            {
                "exit_date": date,
                "entry_price": pos["entry_price"],
                "exit_price": exit_price,
                "shares": pos["shares"],
                "pnl": pnl,
                "pnl_pct": pnl / pos["cost"] * 100,
                "reason": reason,
            }
        )
        self.open_position = None

    def _manage_position(self, date: pd.Timestamp, row: pd.Series) -> None:
        pos = self.open_position
        open_p = float(row["Open"])
        high = float(row["High"])
        low = float(row["Low"])

        if open_p <= pos["stop"]:
            self._close_position(date, open_p, "stop_loss")
            return
        if open_p >= pos["target"]:
            self._close_position(date, open_p, "target")
            return
        # Stop takes priority intraday (conservative)
        if low <= pos["stop"]:
            self._close_position(date, pos["stop"], "stop_loss")
        elif high >= pos["target"]:
            self._close_position(date, pos["target"], "target")

    # ------------------------------------------------------------------
    # Main simulation loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        df = self._load_data()
        print("[2/4] Calculating indicators ...")
        df = self.strategy.calculate_indicators(df)

        current_year = pd.Timestamp(self.start_date).year
        pending_stop: float | None = None  # stop price pending next-bar entry
        warmup = self.strategy.sma_period + 1

        print("[3/4] Running simulation ...")
        bar = tqdm(
            range(warmup, len(df)),
            desc="  Backtesting",
            unit="day",
            dynamic_ncols=True,
        )
        for idx in bar:
            date = df.index[idx]
            row = df.iloc[idx]

            # Annual capital contribution
            if date.year > current_year:
                self.cash += self.annual_addition
                current_year = date.year
                bar.write(f"  +${self.annual_addition:.0f} added on {date.date()}  →  cash: ${self.cash:,.2f}")

            # Enter pending position at today's open
            if pending_stop is not None and self.open_position is None:
                entry_price = float(row["Open"])
                target = self.strategy.get_target_price(entry_price, pending_stop)
                self._enter_position(entry_price, pending_stop, target)
                pending_stop = None
                if self.open_position:
                    self._manage_position(date, row)

            # Manage open position
            elif self.open_position is not None:
                self._manage_position(date, row)

            # Check for new signal (next bar entry)
            if self.open_position is None and pending_stop is None:
                if (
                    self.strategy.is_uptrend(df, idx)
                    and self.strategy.is_pullback_to_ma(df, idx)
                    and self.strategy.is_bullish_reversal(df, idx)
                    and self.strategy.is_volume_confirmed(df, idx)
                ):
                    pending_stop = self.strategy.get_stop_price(df, idx)

            # Record daily snapshot
            pos_val = (
                self.open_position["shares"] * float(row["Close"])
                if self.open_position
                else 0.0
            )
            portfolio_value = self.cash + pos_val
            self.daily_records.append(
                {
                    "date": date,
                    "portfolio_value": portfolio_value,
                    "cash": self.cash,
                    "position_value": pos_val,
                }
            )

            bar.set_postfix(
                date=str(date.date()),
                value=f"${portfolio_value:,.0f}",
                trades=len(self.trades),
            )

            if portfolio_value < 50:
                bar.write(f"\n  *** Account blown out on {date.date()} — value: ${portfolio_value:.2f} ***")
                break

        bar.close()

        # Close any remaining position at last price
        if self.open_position:
            last_row = df.iloc[-1]
            self._close_position(df.index[-1], float(last_row["Close"]), "end_of_backtest")
            if self.daily_records:
                self.daily_records[-1]["portfolio_value"] = self.cash
                self.daily_records[-1]["position_value"] = 0.0

        return self._calculate_and_display()

    # ------------------------------------------------------------------
    # Metrics & output
    # ------------------------------------------------------------------

    def _calculate_and_display(self) -> dict:
        if not self.daily_records:
            print("No data recorded.")
            return {}

        daily_df = pd.DataFrame(self.daily_records).set_index("date")

        monthly_df = pd.DataFrame(
            {
                "portfolio_value": daily_df["portfolio_value"].resample("ME").last(),
                "cash": daily_df["cash"].resample("ME").last(),
                "position_value": daily_df["position_value"].resample("ME").last(),
            }
        )
        monthly_df["monthly_return"] = monthly_df["portfolio_value"].pct_change()

        start_val = self.initial_capital
        end_val = float(monthly_df["portfolio_value"].iloc[-1])
        years = (monthly_df.index[-1] - monthly_df.index[0]).days / 365.25

        cagr = (end_val / start_val) ** (1 / years) - 1 if years > 0 else 0.0

        rolling_max = monthly_df["portfolio_value"].cummax()
        drawdown = (monthly_df["portfolio_value"] - rolling_max) / rolling_max
        max_drawdown = float(drawdown.min())

        monthly_ret = monthly_df["monthly_return"].dropna()
        std = monthly_ret.std()
        sharpe = float((monthly_ret.mean() / std) * np.sqrt(12)) if std > 0 else 0.0

        total_trades = len(self.trades)
        wins = sum(1 for t in self.trades if t["pnl"] > 0)
        win_rate = wins / total_trades * 100 if total_trades > 0 else 0.0

        total_contributed = self.initial_capital + (
            (pd.Timestamp(self.end_date).year - pd.Timestamp(self.start_date).year)
            * self.annual_addition
        )

        metrics = {
            "ticker": self.ticker,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "initial_capital": start_val,
            "total_contributed": total_contributed,
            "final_value": end_val,
            "net_profit": end_val - total_contributed,
            "total_return_pct": (end_val - start_val) / start_val * 100,
            "cagr_pct": cagr * 100,
            "max_drawdown_pct": max_drawdown * 100,
            "sharpe_ratio": sharpe,
            "total_trades": total_trades,
            "win_rate_pct": win_rate,
        }

        self._print_metrics(metrics)
        self._print_yearly_summary(monthly_df)
        print("[4/4] Generating charts ...")
        self._plot(monthly_df, drawdown)

        return metrics

    def _print_metrics(self, m: dict) -> None:
        print("\n" + "=" * 55)
        print("  BACKTEST RESULTS  —  Pullback to MA Strategy")
        print("=" * 55)
        print(f"  Ticker           : {m['ticker']}")
        print(f"  Period           : {m['start_date']} → {m['end_date']}")
        print(f"  Initial Capital  : ${m['initial_capital']:>10,.2f}")
        print(f"  Total Contributed: ${m['total_contributed']:>10,.2f}")
        print(f"  Final Value      : ${m['final_value']:>10,.2f}")
        print(f"  Net Profit       : ${m['net_profit']:>10,.2f}")
        print(f"  Total Return     : {m['total_return_pct']:>9.2f}%  (vs initial)")
        print(f"  CAGR             : {m['cagr_pct']:>9.2f}%")
        print(f"  Max Drawdown     : {m['max_drawdown_pct']:>9.2f}%")
        print(f"  Sharpe Ratio     : {m['sharpe_ratio']:>9.2f}")
        print(f"  Total Trades     : {m['total_trades']:>10}")
        print(f"  Win Rate         : {m['win_rate_pct']:>9.1f}%")
        print("=" * 55)

    def _print_yearly_summary(self, monthly_df: pd.DataFrame) -> None:
        print("\n  YEARLY PERFORMANCE")
        print("  " + "-" * 42)
        print(f"  {'Year':>4}  {'End Value':>12}  {'YoY Return':>10}")
        print("  " + "-" * 42)

        yearly = monthly_df["portfolio_value"].resample("YE").last()
        prev_val = self.initial_capital

        for date, val in yearly.items():
            ret = (float(val) - prev_val) / prev_val * 100
            sign = "+" if ret >= 0 else ""
            print(f"  {date.year:>4}  ${float(val):>11,.2f}  {sign}{ret:>8.1f}%")
            prev_val = float(val)

        print()

    def _plot(self, monthly_df: pd.DataFrame, drawdown: pd.Series) -> None:
        fig = plt.figure(figsize=(18, 12))
        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32)

        # Portfolio value
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(monthly_df.index, monthly_df["portfolio_value"], color="#2196F3", linewidth=2)
        ax1.fill_between(monthly_df.index, monthly_df["portfolio_value"], alpha=0.15, color="#2196F3")
        ax1.set_title("Portfolio Value Over Time", fontsize=13, fontweight="bold")
        ax1.set_ylabel("Value ($)")
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax1.grid(True, alpha=0.3)

        # Monthly returns
        ax2 = fig.add_subplot(gs[1, 0])
        monthly_ret_pct = monthly_df["monthly_return"].dropna() * 100
        bar_colors = ["#4CAF50" if r >= 0 else "#F44336" for r in monthly_ret_pct]
        ax2.bar(monthly_ret_pct.index, monthly_ret_pct, color=bar_colors, alpha=0.8, width=20)
        ax2.axhline(0, color="black", linewidth=0.7)
        ax2.set_title("Monthly Returns (%)", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Return (%)")
        ax2.grid(True, alpha=0.3)

        # Drawdown
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.fill_between(drawdown.index, drawdown * 100, 0, color="#F44336", alpha=0.6)
        ax3.set_title("Drawdown from Peak (%)", fontsize=12, fontweight="bold")
        ax3.set_ylabel("Drawdown (%)")
        ax3.grid(True, alpha=0.3)

        # Yearly returns
        ax4 = fig.add_subplot(gs[2, 0])
        yearly = monthly_df["portfolio_value"].resample("YE").last().pct_change().dropna() * 100
        yr_colors = ["#4CAF50" if r >= 0 else "#F44336" for r in yearly]
        ax4.bar([str(d.year) for d in yearly.index], yearly.values, color=yr_colors, alpha=0.8)
        ax4.axhline(0, color="black", linewidth=0.7)
        ax4.set_title("Year-over-Year Returns (%)", fontsize=12, fontweight="bold")
        ax4.set_ylabel("Return (%)")
        ax4.tick_params(axis="x", rotation=45)
        ax4.grid(True, alpha=0.3)

        # Cash vs in-position
        ax5 = fig.add_subplot(gs[2, 1])
        ax5.stackplot(
            monthly_df.index,
            monthly_df["cash"],
            monthly_df["position_value"],
            labels=["Cash", "In Position"],
            colors=["#90CAF9", "#1565C0"],
            alpha=0.85,
        )
        ax5.set_title("Monthly Portfolio Breakdown", fontsize=12, fontweight="bold")
        ax5.set_ylabel("Value ($)")
        ax5.legend(loc="upper left", fontsize=9)
        ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax5.grid(True, alpha=0.3)

        plt.suptitle(
            f"Pullback to MA Strategy  —  {self.ticker}   ({self.start_date} to {self.end_date})",
            fontsize=14,
            fontweight="bold",
        )

        out_path = Path("backtest_results.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"\n  Chart saved → {out_path.resolve()}")


if __name__ == "__main__":
    print("Implementing the backtest for the Pullback to MA strategy...")
    bt = Backtest("config.json")
    bt.run()
