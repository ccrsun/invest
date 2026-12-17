#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
价格行为交易系统回测：顺势见位 + 区间突破失败

用法示例：
    python pa_backtest.py --symbol ETH --bars 8000 --out results/eth
    python pa_backtest.py --symbol BTC --bars 8000 --risk 1 --rr 2 --charts 20
    python pa_backtest.py --symbol ETH --csv data/ETH_USDT_5m.csv --no-fetch

数据：Gate.io USDT 永续 5m K 线（最多约 10000 根，约 34 天）。
输出：trades.csv、metrics.json、equity.png、charts/trade_*.png、report.html
"""

import argparse
import datetime as dt
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

API = "https://api.gateio.ws/api/v4/futures/usdt/candlesticks"
FONT = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
if os.path.exists(FONT):
    from matplotlib.font_manager import FontProperties
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
    plt.rcParams["axes.unicode_minus"] = False

C_UP = "#16A085"
C_DN = "#E74C3C"
C_BLUE = "#1558E8"
C_INK = "#0E1B3D"
C_MUTED = "#5B6785"
C_GOLD = "#D9A400"
C_PALE = "#EAF1FE"


# ----------------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------------
def fetch_gate(symbol: str, bars: int, end_ts: int | None = None) -> pd.DataFrame:
    """向后分页抓取 5m K 线，返回按时间升序、已收盘的 DataFrame。"""
    contract = f"{symbol.upper()}_USDT"
    end_ts = int(end_ts or time.time())
    rows: dict[int, dict] = {}
    to_ts = end_ts
    while len(rows) < bars + 1:
        r = requests.get(API, params={"contract": contract, "interval": "5m",
                                      "to": to_ts, "limit": 2000}, timeout=40)
        if r.status_code != 200:
            if "too long ago" in r.text:
                break
            print("API error:", r.status_code, r.text[:200])
            break
        data = r.json()
        if not isinstance(data, list) or not data:
            break
        for x in data:
            rows[int(x["t"])] = x
        first = min(int(x["t"]) for x in data)
        if first >= to_ts:
            break
        to_ts = first - 300
        if len(data) < 3:
            break
        time.sleep(0.15)
    if not rows:
        raise RuntimeError("没有取到数据，请检查网络或稍后重试")
    df = pd.DataFrame(rows.values())
    for c in ["o", "h", "l", "c", "v"]:
        df[c] = df[c].astype(float)
    df["t"] = df["t"].astype(int)
    df = df.sort_values("t").drop_duplicates("t").reset_index(drop=True)
    # 去掉未收盘的当前 K 线
    df = df[df["t"] + 300 <= int(time.time())].reset_index(drop=True)
    df = df.tail(bars).reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["t"], unit="s", utc=True)
    return df[["dt", "o", "h", "l", "c", "v"]]


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "dt" not in df:
        df["dt"] = pd.to_datetime(df["t"], unit="s", utc=True)
    else:
        df["dt"] = pd.to_datetime(df["dt"], utc=True)
    return df.sort_values("dt").reset_index(drop=True)


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    x = df.set_index("dt").resample(rule, label="left", closed="left").agg(
        {"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}
    ).dropna().reset_index()
    return x


# ----------------------------------------------------------------------------
# 指标与结构
# ----------------------------------------------------------------------------
def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tr = pd.concat([
        df["h"] - df["l"],
        (df["h"] - df["c"].shift()).abs(),
        (df["l"] - df["c"].shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sma20"] = df["c"].rolling(20).mean()
    df["atr"] = atr(df, 14)
    return df


def swing_levels(df: pd.DataFrame, k: int = 3):
    """返回已确认的最近波段高/低序列（在 i+k 根确认，避免未来函数）。"""
    h, l = df["h"].values, df["l"].values
    sh = np.full(len(df), np.nan)
    sl = np.full(len(df), np.nan)
    for i in range(k, len(df) - k):
        if h[i] == h[i - k:i + k + 1].max():
            sh[i + k] = h[i]
        if l[i] == l[i - k:i + k + 1].min():
            sl[i + k] = l[i]
    return (pd.Series(sh, index=df.index).ffill(),
            pd.Series(sl, index=df.index).ffill())


def align(feat: pd.Series, base_dt: pd.Series, minutes: int, shift: int = 1) -> np.ndarray:
    if not isinstance(feat.index, pd.DatetimeIndex):
        return feat.shift(shift).to_numpy()
    s = feat.shift(shift)
    s.index = s.index + pd.Timedelta(minutes=minutes)
    return s.reindex(base_dt, method="ffill").to_numpy()


def find_swings_in_window(h: np.ndarray, l: np.ndarray, k: int = 3):
    sh, sl = [], []
    for i in range(k, len(h) - k):
        if h[i] == h[i - k:i + k + 1].max():
            sh.append(i)
        if l[i] == l[i - k:i + k + 1].min():
            sl.append(i)
    return sh, sl


# ----------------------------------------------------------------------------
# 信号
# ----------------------------------------------------------------------------
@dataclass
class Signal:
    side: str                 # long / short
    setup: str                # A / B
    grade: str                # A / B
    entry: float
    stop: float
    target: float
    zone_low: float
    zone_high: float
    reason: str
    rr: float = 0.0
    range_upper: float | None = None
    range_lower: float | None = None
    range_mid: float | None = None


def cluster_levels(levels: list[float], width: float) -> list[float]:
    if not levels:
        return []
    best = []
    for x in levels:
        c = [y for y in levels if abs(y - x) <= width]
        if len(c) > len(best):
            best = c
    return best


def signal_a(i: int, df: pd.DataFrame, ctx: dict) -> Signal | None:
    """顺势见位：趋势中的 50%/20MA/前高回踩，5m 确认。"""
    state = ctx["state"][i]
    if state not in ("强多", "弱多", "强空", "弱空"):
        return None
    a = ctx["atr5"][i]
    o, h, l, c = df["o"].iat[i], df["h"].iat[i], df["l"].iat[i], df["c"].iat[i]
    hv, lv = df["h"].values, df["l"].values
    if not np.isfinite(a) or a <= 0:
        return None
    if state in ("强多", "弱多") and not (ctx["sma5_slope"][i] > 0 or c > ctx["sma5"][i]):
        return None
    if state in ("强空", "弱空") and not (ctx["sma5_slope"][i] < 0 or c < ctx["sma5"][i]):
        return None

    if state in ("强多", "弱多"):
        leg_h, leg_l = ctx["leg_h"][i], ctx["leg_l"][i]
        if not (np.isfinite(leg_h) and np.isfinite(leg_l) and leg_h > leg_l):
            return None
        fib = (leg_h + leg_l) / 2
        sma15 = ctx["sma15"][i]
        levels = [fib, sma15]
        if c > leg_h:
            levels.append(leg_h)
        levels = [x for x in levels if np.isfinite(x)]
        best = cluster_levels(levels, 0.3 * a)
        if len(best) < 1:
            return None
        zl, zh = min(best), max(best)
        # 到位 + 收线确认
        if l > zh + 0.05 * a or h < zl - 0.05 * a:
            return None
        lower_wick = min(o, c) - l
        half = (h - l) / 2
        engulf = i > 0 and c > o and df["c"].iat[i - 1] < df["o"].iat[i - 1] and c >= df["o"].iat[i - 1] and o <= df["c"].iat[i - 1]
        two_closes = i > 0 and c > zh and df["c"].iat[i - 1] > zh
        confirm = (c > zl and c > o and (c - zh) <= 0.5 * a
                   and ((c > zh and lower_wick >= 0.25 * max(h - l, 1e-9)) or engulf or two_closes))
        if not confirm:
            return None
        entry = c
        stop = min(zl, float(np.min(lv[i - 4:i + 1]))) - max(0.15 * a, c * 0.0003)
        target = leg_h
        risk = entry - stop
        if risk <= 0 or target <= entry:
            return None
        rr = (target - entry) / risk
        if rr < ctx["rr_min"] or not (0.25 * a <= risk <= 1.5 * a):
            return None
        grade = "A" if (rr >= 3 and len(best) >= 2) else "B"
        return Signal("long", "A", grade, entry, stop, target, zl, zh,
                      f"50%+20MA 重叠 {len(best)} 条", rr)

    # 空头
    leg_h, leg_l = ctx["leg_h"][i], ctx["leg_l"][i]
    if not (np.isfinite(leg_h) and np.isfinite(leg_l) and leg_h > leg_l):
        return None
    fib = (leg_h + leg_l) / 2
    sma15 = ctx["sma15"][i]
    levels = [fib, sma15]
    if c < leg_l:
        levels.append(leg_l)
    levels = [x for x in levels if np.isfinite(x)]
    best = cluster_levels(levels, 0.3 * a)
    if len(best) < 1:
        return None
    zl, zh = min(best), max(best)
    if h < zl - 0.05 * a or l > zh + 0.05 * a:
        return None
    upper_wick = h - max(o, c)
    engulf = i > 0 and c < o and df["c"].iat[i - 1] > df["o"].iat[i - 1] and c <= df["o"].iat[i - 1] and o >= df["c"].iat[i - 1]
    two_closes = i > 0 and c < zl and df["c"].iat[i - 1] < zl
    confirm = (c < zh and c < o and (zl - c) <= 0.5 * a
               and ((c < zl and upper_wick >= 0.25 * max(h - l, 1e-9)) or engulf or two_closes))
    if not confirm:
        return None
    entry = c
    stop = max(zh, float(np.max(hv[i - 4:i + 1]))) + max(0.15 * a, c * 0.0003)
    target = leg_l
    risk = stop - entry
    if risk <= 0 or target >= entry:
        return None
    rr = (entry - target) / risk
    if rr < ctx["rr_min"] or not (0.25 * a <= risk <= 1.5 * a):
        return None
    grade = "A" if (rr >= 3 and len(best) >= 2) else "B"
    return Signal("short", "A", grade, entry, stop, target, zl, zh,
                  f"50%+20MA 重叠 {len(best)} 条", rr)


def detect_range(i: int, df: pd.DataFrame, a: float, lookback: int = 60):
    lo = max(0, i - lookback)
    win = df.iloc[lo:i + 1]
    if len(win) < 30:
        return None
    h, l = win["h"].values, win["l"].values
    sh, sl = find_swings_in_window(h, l, 3)
    if len(sh) < 2 or len(sl) < 2:
        return None
    upper = max(h[j] for j in sh[-2:])
    lower = min(l[j] for j in sl[-2:])
    height = upper - lower
    if not (1.5 * a <= height <= 6.0 * a):
        return None
    top_touch = int((h >= upper - 0.25 * a).sum())
    bot_touch = int((l <= lower + 0.25 * a).sum())
    if top_touch < 2 or bot_touch < 2:
        return None
    start = lo + min(min(sh[-2:]), min(sl[-2:])) - 3
    return {"upper": float(upper), "lower": float(lower),
            "mid": float((upper + lower) / 2), "start": int(max(0, start))}


def signal_b_pending(i: int, df: pd.DataFrame, ctx: dict, pending: dict) -> Signal | None:
    """处理突破后的收回；pending 由主循环维护。"""
    a = ctx["atr5"][i]
    c, h, l = df["c"].iat[i], df["h"].iat[i], df["l"].iat[i]
    if pending["dir"] == "up":
        if c < pending["upper"]:
            entry = c
            stop = pending["extreme"] + max(0.15 * a, c * 0.0003)
            target = pending["mid"]
            risk = stop - entry
            if risk <= 0 or target >= entry:
                return None
            rr = (entry - target) / risk
            if rr < ctx["rr_min"] or not (0.25 * a <= risk <= 1.5 * a):
                return None
            return Signal("short", "B", "A" if rr >= 2.5 else "B", entry, stop, target,
                          pending["lower"], pending["upper"], "区间上破失败，收回",
                          rr, pending["upper"], pending["lower"], pending["mid"])
    else:
        if c > pending["lower"]:  # 收回区间
            entry = c
            stop = pending["extreme"] - max(0.15 * a, c * 0.0003)
            target = pending["mid"]
            risk = entry - stop
            if risk <= 0 or target <= entry:
                return None
            rr = (target - entry) / risk
            if rr < ctx["rr_min"] or not (0.25 * a <= risk <= 1.5 * a):
                return None
            return Signal("long", "B", "A" if rr >= 2.5 else "B", entry, stop, target,
                          pending["lower"], pending["upper"], "区间下破失败，收回",
                          rr, pending["upper"], pending["lower"], pending["mid"])
    return None


# ----------------------------------------------------------------------------
# 回测
# ----------------------------------------------------------------------------
def build_context(df: pd.DataFrame, rr_min: float) -> dict:
    df15 = add_indicators(resample(df, "15min")).set_index("dt")
    df1h = add_indicators(resample(df, "1h")).set_index("dt")
    sh15, sl15 = swing_levels(df15, 3)
    sh1h, sl1h = swing_levels(df1h, 3)

    base_dt = pd.DatetimeIndex(df["dt"])
    ctx = {
        "atr5": align(add_indicators(df)["atr"], base_dt, 5, 0),
        "sma5": align(add_indicators(df)["sma20"], base_dt, 5, 0),
        "sma5_slope": align(add_indicators(df)["sma20"].diff(5), base_dt, 5, 0),
        "sma15": align(df15["sma20"], base_dt, 15),
        "atr15": align(df15["atr"], base_dt, 15),
        "sma1h": align(df1h["sma20"], base_dt, 60),
        "atr1h": align(df1h["atr"], base_dt, 60),
        "leg_h": align(sh15, base_dt, 15, 1),
        "leg_l": align(sl15, base_dt, 15, 1),
        "h1_close": align(df1h["c"], base_dt, 60),
        "h15_close": align(df15["c"], base_dt, 15),
        "slope1h": align(df1h["sma20"].diff(10), base_dt, 60),
        "slope15": align(df15["sma20"].diff(10), base_dt, 15),
        "slope5": align(add_indicators(df)["sma20"].diff(10), base_dt, 5, 0),
        "rr_min": rr_min,
    }

    states = []
    for i in range(len(df)):
        c1, s1, sl1 = ctx["h1_close"][i], ctx["sma1h"][i], ctx["slope1h"][i]
        c15, s15, sl15v = ctx["h15_close"][i], ctx["sma15"][i], ctx["slope15"][i]
        if not all(np.isfinite(x) for x in [c1, s1, sl1, c15, s15, sl15v]):
            states.append("未知")
            continue
        bull = c1 > s1 and sl1 > 0 and sl15v > 0
        bear = c1 < s1 and sl1 < 0 and sl15v < 0
        if bull:
            states.append("强多" if c15 > s15 else "弱多")
        elif bear:
            states.append("强空" if c15 < s15 else "弱空")
        else:
            a1, a15 = ctx["atr1h"][i], ctx["atr15"][i]
            flat = abs(sl1) < 0.15 * a1 and abs(sl15v) < 0.15 * a15
            states.append("区间" if flat else "冲突")
    ctx["state"] = states
    return ctx


def run_backtest(df: pd.DataFrame, risk_pct=1.0, rr_min=2.0, fee=0.0005, slip=0.0002,
                  max_trades_day=2, daily_stop=-2.0, time_stop=15, cooldown=5):
    ctx = build_context(df, rr_min)
    n = len(df)
    equity = 10000.0
    start_equity = equity
    pos = None
    pending = None
    trades = []
    curve = []
    day = None
    day_start_eq = equity
    day_trades = 0
    day_blocked = False
    losses_today = 0
    cooldown_until = -1
    last_exit_i = -1

    for i in range(300, n):
        bar_day = df["dt"].iat[i].date()
        if bar_day != day:
            day = bar_day
            day_start_eq = equity
            day_trades = 0
            day_blocked = False
            losses_today = 0
            pending = None

        # 持仓管理
        if pos is not None:
            o, h, l, c = df["o"].iat[i], df["h"].iat[i], df["l"].iat[i], df["c"].iat[i]
            if pos["side"] == "long":
                pos["mfe"] = max(pos.get("mfe", 0.0), h - pos["entry_px"])
            else:
                pos["mfe"] = max(pos.get("mfe", 0.0), pos["entry_px"] - l)
            exit_price = None
            reason = None
            if pos["side"] == "long":
                if l <= pos["stop"]:
                    exit_price, reason = pos["stop"], "止损"
                elif h >= pos["target"]:
                    exit_price, reason = pos["target"], "目标"
                elif pos.get("inv") is not None and c < pos["inv"]:
                    exit_price, reason = c, "结构失效"
                elif i - pos["entry_i"] >= time_stop and pos.get("mfe", 0) < pos["risk0"]:
                    exit_price, reason = c, "时间止损"
            else:
                if h >= pos["stop"]:
                    exit_price, reason = pos["stop"], "止损"
                elif l <= pos["target"]:
                    exit_price, reason = pos["target"], "目标"
                elif pos.get("inv") is not None and c > pos["inv"]:
                    exit_price, reason = c, "结构失效"
                elif i - pos["entry_i"] >= time_stop and pos.get("mfe", 0) < pos["risk0"]:
                    exit_price, reason = c, "时间止损"

            if exit_price is not None:
                if pos["side"] == "long":
                    px = exit_price * (1 - slip)
                    pnl = (px - pos["entry_px"]) * pos["qty"]
                else:
                    px = exit_price * (1 + slip)
                    pnl = (pos["entry_px"] - px) * pos["qty"]
                pnl -= (pos["entry_px"] + px) * pos["qty"] * fee
                equity += pnl
                r_mult = pnl / pos["risk_amt"] if pos["risk_amt"] else 0
                trades.append({
                    **pos, "exit_i": i, "exit_time": df["dt"].iat[i], "exit_px": px,
                    "exit_reason": reason, "pnl": pnl, "r": r_mult, "equity": equity,
                })
                pos = None
                last_exit_i = i
                cooldown_until = i + cooldown
                if pnl < 0:
                    losses_today += 1
                    if losses_today >= 2:
                        day_blocked = True
                if equity <= day_start_eq * (1 + daily_stop / 100):
                    day_blocked = True
                pending = None

        # 开仓
        if pos is None and not day_blocked and i > cooldown_until and day_trades < max_trades_day:
            # B 突破状态维护
            if pending is not None:
                # 取消条件
                if pending["dir"] == "up":
                    pending["extreme"] = max(pending["extreme"], df["h"].iat[i])
                    if df["c"].iat[i] > pending["upper"] + 0.6 * ctx["atr5"][i]:
                        pending = None
                else:
                    pending["extreme"] = min(pending["extreme"], df["l"].iat[i])
                    if df["c"].iat[i] < pending["lower"] - 0.6 * ctx["atr5"][i]:
                        pending = None
                if pending is not None and i - pending["start"] > 3:
                    pending = None
                if pending is not None:
                    sig = signal_b_pending(i, df, ctx, pending)
                    if sig is not None and not day_blocked:
                        # 强趋势同向不做反向
                        if sig.side == "short" and ctx["state"][i] == "强多":
                            sig = None
                        elif sig.side == "long" and ctx["state"][i] == "强空":
                            sig = None
                    if sig is not None:
                        pass
                else:
                    sig = None
            else:
                sig = None

            # 新的区间突破
            if sig is None and pending is None:
                r = detect_range(i - 1, df, ctx["atr5"][i - 1])
                if r is not None:
                    c = df["c"].iat[i]
                    a = ctx["atr5"][i]
                    if c > r["upper"] + 0.2 * a:
                        if c < r["upper"]:
                            sig = signal_b_pending(i, df, ctx, {
                                "dir": "up", "upper": r["upper"], "lower": r["lower"],
                                "mid": r["mid"], "extreme": df["h"].iat[i], "start": i,
                            })
                        else:
                            pending = {"dir": "up", "upper": r["upper"], "lower": r["lower"],
                                       "mid": r["mid"], "extreme": df["h"].iat[i], "start": i}
                    elif c < r["lower"] - 0.2 * a:
                        if c > r["lower"]:
                            sig = signal_b_pending(i, df, ctx, {
                                "dir": "down", "upper": r["upper"], "lower": r["lower"],
                                "mid": r["mid"], "extreme": df["l"].iat[i], "start": i,
                            })
                        else:
                            pending = {"dir": "down", "upper": r["upper"], "lower": r["lower"],
                                       "mid": r["mid"], "extreme": df["l"].iat[i], "start": i}

            # 顺势见位
            if sig is None and pending is None:
                sig = signal_a(i, df, ctx)

            if sig is not None:
                # 强趋势过滤（B 反向）
                if sig.setup == "B":
                    if sig.side == "short" and ctx["state"][i] == "强多":
                        sig = None
                    elif sig.side == "long" and ctx["state"][i] == "强空":
                        sig = None
            if sig is not None:
                risk_amt = equity * (risk_pct / 100.0) * (0.5 if sig.grade == "B" else 1.0)
                entry_px = sig.entry * (1 + slip) if sig.side == "long" else sig.entry * (1 - slip)
                stop_dist = abs(entry_px - sig.stop)
                if stop_dist <= 0:
                    sig = None
            if sig is not None:
                exit_t = sig.target * (1 - slip) if sig.side == "long" else sig.target * (1 + slip)
                net_reward = abs(exit_t - entry_px) - entry_px * fee * 2
                net_risk = abs(entry_px - sig.stop) + entry_px * fee * 2
                if net_reward <= 0 or net_risk <= 0 or net_reward / net_risk < rr_min:
                    sig = None
            if sig is not None:
                qty = risk_amt / (stop_dist + entry_px * fee * 2)
                if qty * entry_px > equity * 5:
                    qty = equity * 5 / entry_px
                if qty <= 0:
                    sig = None
            if sig is not None:
                pos = {
                    "side": sig.side, "setup": sig.setup, "grade": sig.grade,
                    "entry_i": i, "entry_time": df["dt"].iat[i], "entry": sig.entry,
                    "entry_px": entry_px, "stop": sig.stop, "target": sig.target,
                    "qty": qty, "risk_amt": risk_amt, "rr_plan": sig.rr,
                    "risk0": stop_dist, "mfe": 0.0,
                    "zone_low": sig.zone_low, "zone_high": sig.zone_high,
                    "range_upper": sig.range_upper, "range_lower": sig.range_lower,
                    "range_mid": sig.range_mid, "reason": sig.reason,
                    "inv": (sig.range_upper + 0.5 * ctx["atr5"][i]) if (sig.setup == "B" and sig.side == "short")
                    else ((sig.range_lower - 0.5 * ctx["atr5"][i]) if (sig.setup == "B" and sig.side == "long") else None),
                }
                day_trades += 1
                pending = None

        # 记录净值（含浮盈）
        unreal = 0.0
        if pos is not None:
            c = df["c"].iat[i]
            unreal = (c - pos["entry_px"]) * pos["qty"] if pos["side"] == "long" else (pos["entry_px"] - c) * pos["qty"]
        curve.append({"time": df["dt"].iat[i], "equity": equity + unreal})

    if pos is not None:
        c = df["c"].iat[-1]
        px = c * (1 - slip) if pos["side"] == "long" else c * (1 + slip)
        pnl = ((px - pos["entry_px"]) if pos["side"] == "long" else (pos["entry_px"] - px)) * pos["qty"]
        pnl -= (pos["entry_px"] + px) * pos["qty"] * fee
        equity += pnl
        trades.append({**pos, "exit_i": n - 1, "exit_time": df["dt"].iat[-1], "exit_px": px,
                       "exit_reason": "数据结束", "pnl": pnl,
                       "r": pnl / pos["risk_amt"] if pos["risk_amt"] else 0, "equity": equity})

    tdf = pd.DataFrame(trades)
    m = compute_metrics(tdf, pd.DataFrame(curve), start_equity, equity)
    return tdf, pd.DataFrame(curve), m


def compute_metrics(t: pd.DataFrame, curve: pd.DataFrame, start_eq: float, end_eq: float) -> dict:
    if t.empty:
        return {"trades": 0, "return_pct": 0.0, "win_rate": 0.0, "expectancy_r": 0.0,
                "profit_factor": 0.0, "max_dd_pct": 0.0, "avg_win_r": 0.0, "avg_loss_r": 0.0}
    wins = t[t["r"] > 0]
    losses = t[t["r"] <= 0]
    pf = wins["pnl"].sum() / abs(losses["pnl"].sum()) if losses["pnl"].sum() != 0 else float("inf")
    eq = curve["equity"].astype(float)
    dd = (eq / eq.cummax() - 1).min() * 100 if len(eq) else 0
    return {
        "trades": int(len(t)),
        "return_pct": (end_eq / start_eq - 1) * 100,
        "win_rate": len(wins) / len(t) * 100,
        "expectancy_r": t["r"].mean(),
        "profit_factor": pf,
        "max_dd_pct": dd,
        "avg_win_r": wins["r"].mean() if len(wins) else 0,
        "avg_loss_r": losses["r"].mean() if len(losses) else 0,
        "avg_plan_rr": t["rr_plan"].mean(),
        "long_trades": int((t["side"] == "long").sum()),
        "short_trades": int((t["side"] == "short").sum()),
        "setup_a": int((t["setup"] == "A").sum()),
        "setup_b": int((t["setup"] == "B").sum()),
    }


# ----------------------------------------------------------------------------
# 图表
# ----------------------------------------------------------------------------
def plot_equity(curve: pd.DataFrame, path: str):
    if curve.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=150)
    ax.plot(curve["time"], curve["equity"], color=C_BLUE, lw=1.5)
    ax.fill_between(curve["time"], curve["equity"], curve["equity"].cummax(), color=C_DN, alpha=0.12)
    ax.set_title("Equity Curve", color=C_INK, fontsize=12)
    ax.grid(alpha=0.15)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_trade(df: pd.DataFrame, t: pd.Series, path: str):
    i0, i1 = int(t["entry_i"]), int(t["exit_i"])
    lo = max(0, i0 - 45)
    hi = min(len(df), i1 + 25)
    w = df.iloc[lo:hi].reset_index(drop=True)
    x = np.arange(len(w))
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=150)
    for k in range(len(w)):
        up = w["c"].iat[k] >= w["o"].iat[k]
        col = C_UP if up else C_DN
        ax.plot([k, k], [w["l"].iat[k], w["h"].iat[k]], color=col, lw=0.8)
        b = min(w["o"].iat[k], w["c"].iat[k])
        hh = max(abs(w["c"].iat[k] - w["o"].iat[k]), 1e-9)
        ax.add_patch(Rectangle((k - 0.32, b), 0.64, hh, facecolor=col, edgecolor=col, lw=0.3))
    sma = w["sma20"] if "sma20" in w.columns else w["c"].rolling(20).mean()
    ax.plot(x, sma, color=C_BLUE, lw=1.2, label="20MA")

    e = i0 - lo
    side = t["side"]
    # 区间/见位区
    if pd.notna(t.get("range_upper")):
        ax.axhspan(t["range_lower"], t["range_upper"], color=C_PALE, alpha=0.55, zorder=0)
        ax.axhline(t["range_mid"], color=C_MUTED, ls=":", lw=0.9)
    elif pd.notna(t.get("zone_low")):
        ax.axhspan(t["zone_low"], t["zone_high"], color=C_PALE, alpha=0.6, zorder=0)

    # 入场、止损、目标
    ax.scatter([e], [t["entry_px"]], marker="^" if side == "long" else "v",
               s=130, color=C_BLUE, edgecolor="white", zorder=8)
    ax.axhline(t["stop"], color=C_DN, ls="--", lw=1.2, label="止损")
    ax.axhline(t["target"], color=C_UP, ls="--", lw=1.2, label="目标")
    ax.axhline(t["entry_px"], color=C_BLUE, ls=":", lw=0.9, label="入场")
    xe = int(t["exit_i"]) - lo
    ax.scatter([xe], [t["exit_px"]], marker="x", s=90, color=C_INK, zorder=9)

    ax.annotate(f"入场 {t['entry_px']:.2f}", (e, t["entry_px"]), xytext=(8, -16),
                textcoords="offset points", fontsize=9, color=C_BLUE)
    ax.annotate(f"止损 {t['stop']:.2f}", (2, t["stop"]), xytext=(2, 5),
                textcoords="offset points", fontsize=8.5, color=C_DN)
    ax.annotate(f"目标 {t['target']:.2f}", (2, t["target"]), xytext=(2, 5),
                textcoords="offset points", fontsize=8.5, color=C_UP)
    ax.annotate(f"离场 {t['exit_px']:.2f} · {t['exit_reason']}",
                (xe, t["exit_px"]), xytext=(6, 10), textcoords="offset points",
                fontsize=8.5, color=C_INK)

    title = f"{t.get('symbol','')} 5m · {'顺势见位' if t['setup']=='A' else '区间突破失败'} · {'多' if side=='long' else '空'} · {t['r']:+.2f}R"
    ax.set_title(title, color=C_INK, fontsize=13, loc="left")
    ax.set_xlim(-2, len(w) + 2)
    step = max(10, len(w) // 6)
    ticks = list(range(0, len(w), step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([(w["dt"].iloc[k] + pd.Timedelta(hours=8)).strftime("%m-%d %H:%M") for k in ticks],
                       fontsize=8, rotation=30, ha="right")
    ax.grid(alpha=0.12)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_report(outdir: str, t: pd.DataFrame, m: dict, charts: list[str], symbol: str,
                 period: str):
    rows = []
    for k, r in t.iterrows():
        cls = "up" if r["r"] > 0 else "dn"
        rows.append(
            f'<tr>'
            f'<td data-label="#">{k+1}</td>'
            f'<td data-label="入场时间">{r["entry_time"]:%m-%d %H:%M}</td>'
            f'<td data-label="方向">{"多" if r["side"]=="long" else "空"}</td>'
            f'<td data-label="方案">{"A" if r["setup"]=="A" else "B"}</td>'
            f'<td data-label="评级">{r["grade"]}</td>'
            f'<td data-label="入场">{r["entry_px"]:.2f}</td>'
            f'<td data-label="止损">{r["stop"]:.2f}</td>'
            f'<td data-label="目标">{r["target"]:.2f}</td>'
            f'<td data-label="离场">{r["exit_px"]:.2f}</td>'
            f'<td data-label="原因">{r["exit_reason"]}</td>'
            f'<td data-label="R" class="{cls}">{r["r"]:+.2f}R</td>'
            f'</tr>'
        )

    img_parts = []
    for p in charts:
        rel = os.path.relpath(p, outdir)
        name = os.path.basename(p)
        img_parts.append(
            f'<figure><a href="{rel}" target="_blank" rel="noopener">'
            f'<img src="{rel}" loading="lazy" alt="{name}"></a>'
            f'<figcaption>{name} · 点击查看原图</figcaption></figure>'
        )
    imgs = "".join(img_parts)

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{symbol} 回测报告</title>
<style>
*{{box-sizing:border-box}}
html{{-webkit-text-size-adjust:100%}}
body{{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f7faff;color:#3A4766;line-height:1.6}}
.wrap{{max-width:1180px;margin:0 auto;padding:36px 24px 60px}}
h1{{color:#0E1B3D;margin:0 0 6px;font-size:clamp(22px,3.4vw,32px);line-height:1.3}}
.sub{{color:#5B6785;font-size:13px;margin-bottom:24px;line-height:1.7}}
.cards{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:18px 0}}
.card{{background:#fff;border:1px solid #D9E3F3;border-radius:10px;padding:14px;min-width:0}}
.card b{{display:block;font-size:11px;color:#5B6785;font-weight:400}}
.card span{{font-size:20px;color:#1558E8;font-family:Consolas,monospace}}
.table-wrap{{width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;border-radius:10px}}
table{{width:100%;min-width:760px;border-collapse:collapse;background:#fff;border:1px solid #D9E3F3;font-size:12px}}
th,td{{padding:7px 8px;border-bottom:1px solid #EDF2FB;text-align:left;white-space:nowrap}}
th{{background:#EAF1FE;color:#123A9C;font-weight:500}}
.up{{color:#16A085}} .dn{{color:#E74C3C}}
figure{{margin:18px 0;background:#fff;border:1px solid #D9E3F3;border-radius:10px;padding:8px}}
figure a{{display:block}}
figure img{{width:100%;height:auto;display:block;border-radius:4px}}
figcaption{{font-size:11px;color:#5B6785;padding:6px 4px 2px}}
.note{{font-size:12px;color:#5B6785;margin-top:20px;line-height:1.8}}
@media (max-width:720px){{
  .wrap{{padding:22px 14px 42px}}
  h1{{font-size:23px}}
  .sub{{font-size:12px;margin-bottom:16px}}
  .cards{{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}}
  .card{{padding:10px 12px}}
  .card span{{font-size:17px}}
  .table-wrap{{overflow:visible;border-radius:0}}
  table{{min-width:0;border:none;background:transparent;font-size:12.5px}}
  thead{{display:none}}
  tbody,tr,td{{display:block;width:100%}}
  tr{{background:#fff;border:1px solid #D9E3F3;border-radius:10px;margin-bottom:10px;padding:6px 12px}}
  td{{display:flex;justify-content:space-between;gap:18px;border-bottom:1px dashed #EDF2FB;padding:6px 0;text-align:right;white-space:normal}}
  td:last-child{{border-bottom:none}}
  td::before{{content:attr(data-label);color:#5B6785;font-weight:400;text-align:left;flex:0 0 auto}}
  figure{{padding:6px;overflow-x:auto;-webkit-overflow-scrolling:touch}}
  figure a{{min-width:720px}}
  figure img{{min-width:720px}}
  h2{{font-size:18px !important;margin-top:22px !important}}
  .note{{font-size:11.5px;line-height:1.7}}
}}
</style>
</head>
<body>
<div class="wrap">
<h1>{symbol}USDT 永续 · 5 分钟回测</h1>
<div class="sub">{period}｜顺势见位 + 区间突破失败｜最低盈亏比 1:2.0</div>
<div class="cards">
<div class="card"><b>交易笔数</b><span>{m['trades']}</span></div>
<div class="card"><b>胜率</b><span>{m['win_rate']:.1f}%</span></div>
<div class="card"><b>期望 R</b><span>{m['expectancy_r']:+.2f}</span></div>
<div class="card"><b>最大回撤</b><span>{m['max_dd_pct']:.1f}%</span></div>
<div class="card"><b>收益</b><span>{m['return_pct']:+.1f}%</span></div>
<div class="card"><b>利润因子</b><span>{m['profit_factor']:.2f}</span></div>
<div class="card"><b>A / B</b><span>{m['setup_a']} / {m['setup_b']}</span></div>
<div class="card"><b>多 / 空</b><span>{m['long_trades']} / {m['short_trades']}</span></div>
</div>
<div class="table-wrap">
<table><thead><tr><th>#</th><th>入场时间</th><th>方向</th><th>方案</th><th>评级</th><th>入场</th><th>止损</th><th>目标</th><th>离场</th><th>原因</th><th>R</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
</div>
<h2 style="color:#0E1B3D;margin-top:30px">逐笔标注</h2>
{imgs}
<div class="note">自动回测基于简化规则，仅用于验证与训练，不构成投资建议。数据源：Gate.io USDT 永续 5m。区间/见位为算法识别，可能与人工读图有差异。</div>
</div>
</body>
</html>"""
    with open(os.path.join(outdir, "report.html"), "w", encoding="utf-8") as f:
        f.write(html)


# ----------------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="顺势见位 + 区间突破失败 5m 回测")
    ap.add_argument("--symbol", default="ETH", choices=["ETH", "BTC"])
    ap.add_argument("--bars", type=int, default=0, help="5m K 线数量；0=自动（抓取 8000，CSV 全部）")
    ap.add_argument("--risk", type=float, default=1.0, help="单笔风险百分比")
    ap.add_argument("--rr", type=float, default=2.0, help="最低盈亏比")
    ap.add_argument("--fee", type=float, default=0.0005, help="单边手续费率")
    ap.add_argument("--slip", type=float, default=0.0002, help="单边滑点率")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--csv", default=None, help="离线 CSV，列：dt,o,h,l,c,v")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--charts", type=int, default=20, help="最多生成多少张逐笔图")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs("data", exist_ok=True)
    cache = f"data/{args.symbol.upper()}_USDT_5m.csv"

    bars = args.bars or 8000
    if args.csv:
        df = load_csv(args.csv)
        if args.bars > 0:
            df = df.tail(args.bars).reset_index(drop=True)
    elif args.no_fetch and os.path.exists(cache):
        df = load_csv(cache)
        df = df.tail(bars).reset_index(drop=True)
    else:
        print(f"抓取 {args.symbol}USDT 5m，目标 {bars} 根 ...")
        df = fetch_gate(args.symbol, bars)
        df.to_csv(cache, index=False)
        print("已缓存", cache)

    if len(df) < 350:
        raise SystemExit("数据不足 350 根，无法回测")

    print(f"回测区间：{df['dt'].iloc[0]} → {df['dt'].iloc[-1]}，共 {len(df)} 根")
    trades, curve, m = run_backtest(df, risk_pct=args.risk, rr_min=args.rr,
                                    fee=args.fee, slip=args.slip)

    t = trades.copy()
    if not t.empty:
        t["symbol"] = args.symbol.upper()
        t["entry_time"] = pd.to_datetime(t["entry_time"])
        t["exit_time"] = pd.to_datetime(t["exit_time"])
        t.drop(columns=["entry_i", "exit_i"], inplace=True, errors="ignore")
    t.to_csv(os.path.join(args.out, "trades.csv"), index=False)
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2, default=str)
    if not curve.empty:
        curve.to_csv(os.path.join(args.out, "equity.csv"), index=False)
        plot_equity(curve, os.path.join(args.out, "equity.png"))

    charts = []
    if not t.empty:
        cdir = os.path.join(args.out, "charts")
        import shutil
        if os.path.isdir(cdir):
            shutil.rmtree(cdir)
        os.makedirs(cdir, exist_ok=True)
        # 按 |R| 排序，优先展示典型交易；也可改成按时间
        pick = t.reindex(t["r"].abs().sort_values(ascending=False).index).head(args.charts)
        for rank, (idx, row) in enumerate(pick.iterrows(), 1):
            # 用原始 trades 的索引取 i0/i1
            raw = trades.loc[idx].copy()
            raw["symbol"] = args.symbol.upper()
            p = os.path.join(cdir, f"trade_{rank:03d}_{row['setup']}_{row['side']}_{row['r']:+.2f}R.png")
            plot_trade(df, raw, p)
            charts.append(p)

    period = f"{df['dt'].iloc[0]:%Y-%m-%d %H:%M} → {df['dt'].iloc[-1]:%Y-%m-%d %H:%M} UTC"
    write_report(args.out, t, m, charts, args.symbol.upper(), period)

    print("\n===== 回测结果 =====")
    for k, v in m.items():
        print(f"{k:>16}: {v:.4f}" if isinstance(v, float) else f"{k:>16}: {v}")
    print(f"\n输出目录：{os.path.abspath(args.out)}")
    print("交易明细：trades.csv｜指标：metrics.json｜逐笔图：charts/｜报告：report.html")


if __name__ == "__main__":
    main()
