import pandas as pd
import numpy as np


class PullbackToMAStrategy:
    """
    Pullback to Moving Average swing strategy.

    Entry conditions (all required):
      1. Uptrend: EMA20 > SMA50 and EMA20 is rising
      2. Pullback: candle low touched/came near EMA20 or SMA50,
         with 3 prior closes above EMA20 (pullback, not breakdown)
      3. Bullish reversal candle: hammer or bullish engulfing
      4. Volume confirmation: volume > 110% of 20-day average

    Exit: stop just below signal candle low/MAs, target at 2:1 R:R
    """

    def __init__(
        self,
        ema_period: int = 20,
        sma_period: int = 50,
        risk_reward_ratio: float = 2.0,
        risk_per_trade_pct: float = 0.02,
        volume_ma_period: int = 20,
        pullback_tolerance: float = 0.005,
    ):
        self.ema_period = ema_period
        self.sma_period = sma_period
        self.risk_reward_ratio = risk_reward_ratio
        self.risk_per_trade_pct = risk_per_trade_pct
        self.volume_ma_period = volume_ma_period
        self.pullback_tolerance = pullback_tolerance

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["ema20"] = df["Close"].ewm(span=self.ema_period, adjust=False).mean()
        df["sma50"] = df["Close"].rolling(window=self.sma_period).mean()
        df["vol_ma"] = df["Volume"].rolling(window=self.volume_ma_period).mean()
        return df

    def is_uptrend(self, df: pd.DataFrame, idx: int) -> bool:
        """EMA20 above SMA50 (trend alignment) and EMA20 rising."""
        if idx < 1:
            return False
        row = df.iloc[idx]
        prev = df.iloc[idx - 1]
        return (
            pd.notna(row["ema20"])
            and pd.notna(row["sma50"])
            and float(row["ema20"]) > float(row["sma50"])
            and float(row["ema20"]) > float(prev["ema20"])
        )

    def is_pullback_to_ma(self, df: pd.DataFrame, idx: int) -> bool:
        """Low touched/near EMA20 or SMA50 while prior 3 closes were above EMA20."""
        if idx < 3:
            return False
        row = df.iloc[idx]
        tol = self.pullback_tolerance

        near_ema = float(row["Low"]) <= float(row["ema20"]) * (1 + tol)
        near_sma = float(row["Low"]) <= float(row["sma50"]) * (1 + tol)

        prior_above_ema = all(
            float(df.iloc[idx - i]["Close"]) > float(df.iloc[idx - i]["ema20"])
            for i in range(1, 4)
        )

        return (near_ema or near_sma) and prior_above_ema

    def _is_hammer(self, row: pd.Series) -> bool:
        body = abs(float(row["Close"]) - float(row["Open"]))
        lower_shadow = min(float(row["Close"]), float(row["Open"])) - float(row["Low"])
        upper_shadow = float(row["High"]) - max(float(row["Close"]), float(row["Open"]))
        total_range = float(row["High"]) - float(row["Low"])

        if total_range < 0.001 or body == 0:
            return False

        return (
            lower_shadow >= 2 * body
            and upper_shadow <= body
            and lower_shadow / total_range >= 0.6
        )

    def _is_bullish_engulfing(self, df: pd.DataFrame, idx: int) -> bool:
        if idx < 1:
            return False
        curr = df.iloc[idx]
        prev = df.iloc[idx - 1]
        return (
            float(prev["Close"]) < float(prev["Open"])
            and float(curr["Close"]) > float(curr["Open"])
            and float(curr["Open"]) <= float(prev["Close"])
            and float(curr["Close"]) >= float(prev["Open"])
        )

    def is_bullish_reversal(self, df: pd.DataFrame, idx: int) -> bool:
        return self._is_hammer(df.iloc[idx]) or self._is_bullish_engulfing(df, idx)

    def is_volume_confirmed(self, df: pd.DataFrame, idx: int) -> bool:
        row = df.iloc[idx]
        vol_ma = float(row["vol_ma"]) if pd.notna(row["vol_ma"]) else 0
        return vol_ma > 0 and float(row["Volume"]) > vol_ma * 1.1

    def get_stop_price(self, df: pd.DataFrame, idx: int) -> float:
        row = df.iloc[idx]
        return min(float(row["Low"]), float(row["ema20"]), float(row["sma50"])) * 0.995

    def get_target_price(self, entry: float, stop: float) -> float:
        risk = entry - stop
        return entry + risk * self.risk_reward_ratio
