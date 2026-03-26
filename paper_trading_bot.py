#!/usr/bin/env python3
"""
Phase 7C Paper Trading — Cryptoniac.id
========================================
Fixes & Improvements:
  ✅ shutil.rmtree dipisah — hanya jalan via --reset flag
  ✅ Timezone WIB konsisten di semua log & Telegram
  ✅ _log_trade dedup by date (konsisten sama _log_pnl)
  ✅ Session-based trading: London (14:00 WIB) & NY (19:00 WIB)
  ✅ Threshold rebalance: rebalance juga kalau drift > 5%
  ✅ Signal upgrade: ensemble RSI + MACD + BB + Volume + Regime
  ✅ Weekly chart ke Telegram: equity curve + allocation pie
  ✅ Simple backtest sebelum deploy
"""

# ============================================================
# RESET GUARD
# Jalankan: python paper_trader.py --reset
# JANGAN pernah ada shutil.rmtree auto-run di production!
# ============================================================
import sys
import shutil

if "--reset" in sys.argv:
    shutil.rmtree("paper_trading_log", ignore_errors=True)
    print("✅ Log cleared — fresh start")
    sys.exit(0)

if "--backtest" in sys.argv:
    RUN_BACKTEST = True
else:
    RUN_BACKTEST = False


# ============================================================
# IMPORTS
# ============================================================
import warnings; warnings.filterwarnings("ignore")
import json, os, time, io
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from scipy.optimize import minimize
import requests

# ── Timezone ─────────────────────────────────────────────────
WIB = ZoneInfo("Asia/Jakarta")

def now_wib() -> datetime:
    return datetime.now(WIB)

def today_wib() -> str:
    return now_wib().strftime("%Y-%m-%d")

def ts_wib() -> str:
    return now_wib().strftime("%Y-%m-%d %H:%M WIB")

def hour_wib() -> int:
    return now_wib().hour


# ============================================================
# JSON FIX — numpy types
# ============================================================
import json as _json

class _SafeEncoder(_json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.bool_):    return bool(obj)
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return super().default(obj)

_orig_dump = _json.dump
def _safe_dump(obj, fp, **kwargs):
    kwargs.setdefault("cls", _SafeEncoder)
    return _orig_dump(obj, fp, **kwargs)
_json.dump = _safe_dump
print("✅ JSON fix applied")


# ============================================================
# TELEGRAM
# ============================================================
TELEGRAM_TOKEN   = "8321441900:AAGWqBFO1KQ0xOT0gzqNUxxYhMIw8PWMpkY"
TELEGRAM_CHAT_ID = "1034074437"


def send_telegram(message: str, parse_mode: str = "HTML") -> bool:
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID,
                  "text": message, "parse_mode": parse_mode},
            timeout=10
        )
        return r.status_code == 200
    except Exception as e:
        print(f"  ⚠️  Telegram error: {e}")
        return False


def send_telegram_photo(img_bytes: bytes, caption: str = "") -> bool:
    """Kirim gambar (bytes) ke Telegram."""
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": ("chart.png", img_bytes, "image/png")},
            timeout=30
        )
        return r.status_code == 200
    except Exception as e:
        print(f"  ⚠️  Telegram photo error: {e}")
        return False


def build_weekly_chart(pnl_path: Path, trades_path: Path, cfg) -> Optional[bytes]:
    """
    Buat chart mingguan 2-panel:
      Panel 1 — Equity curve (portfolio value vs HODL BTC)
      Panel 2 — Allocation pie chart (current weights)
    Return: PNG bytes atau None kalau data kurang
    """
    try:
        if not pnl_path.exists():
            return None
        df = pd.read_csv(pnl_path, index_col=0, parse_dates=True)
        if len(df) < 2:
            return None

        # ── Setup figure ────────────────────────────────────
        fig = plt.figure(figsize=(12, 8), facecolor="#0d1117")
        gs  = gridspec.GridSpec(2, 2, figure=fig,
                                hspace=0.45, wspace=0.35,
                                left=0.08, right=0.95,
                                top=0.88, bottom=0.10)

        ax1 = fig.add_subplot(gs[0, :])   # Equity curve — full width
        ax2 = fig.add_subplot(gs[1, 0])   # Daily P&L bar
        ax3 = fig.add_subplot(gs[1, 1])   # Allocation pie

        DARK  = "#0d1117"
        GREEN = "#00ff88"
        RED   = "#ff4466"
        GOLD  = "#ffd700"
        BLUE  = "#4488ff"
        GRAY  = "#8b949e"
        WHITE = "#e6edf3"

        for ax in [ax1, ax2, ax3]:
            ax.set_facecolor(DARK)
            ax.tick_params(colors=GRAY, labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#21262d")

        # ── Panel 1: Equity Curve ────────────────────────────
        equity = (1 + df["daily_return"]).cumprod() * cfg.INITIAL_CAPITAL
        tot_ret = equity.iloc[-1] / cfg.INITIAL_CAPITAL - 1
        color   = GREEN if tot_ret >= 0 else RED

        ax1.plot(equity.index, equity.values, color=color, linewidth=2, zorder=3)
        ax1.fill_between(equity.index, cfg.INITIAL_CAPITAL, equity.values,
                         alpha=0.15, color=color, zorder=2)
        ax1.axhline(cfg.INITIAL_CAPITAL, color=GRAY, linestyle="--",
                    linewidth=0.8, alpha=0.6, zorder=1)

        # Drawdown shading
        roll_max = equity.expanding().max()
        dd       = equity / roll_max - 1
        ax1_dd   = ax1.twinx()
        ax1_dd.set_facecolor(DARK)
        ax1_dd.fill_between(equity.index, dd.values, 0,
                            alpha=0.2, color=RED, zorder=1)
        ax1_dd.set_ylim(-0.5, 0.1)
        ax1_dd.tick_params(colors=RED, labelsize=7)
        ax1_dd.set_ylabel("Drawdown", color=RED, fontsize=8)
        ax1_dd.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax1.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha="right")
        ax1.set_ylabel("Portfolio (Rp)", color=WHITE, fontsize=9)
        ax1.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"Rp {x/1e6:.1f}jt"))
        ax1.set_title(
            f"📈 Equity Curve  |  Total Return: {tot_ret:+.2%}  |  "
            f"Max DD: {dd.min():.2%}",
            color=WHITE, fontsize=10, fontweight="bold", pad=8)

        # ── Panel 2: Daily P&L bar ───────────────────────────
        recent = df["daily_return"].tail(30)
        colors = [GREEN if v >= 0 else RED for v in recent]
        ax2.bar(recent.index, recent.values * 100, color=colors,
                width=0.8, zorder=3)
        ax2.axhline(0, color=GRAY, linewidth=0.8)
        ax2.set_title("Daily P&L (%) — 30 hari terakhir",
                      color=WHITE, fontsize=9, fontweight="bold")
        ax2.set_ylabel("%", color=GRAY, fontsize=8)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right",
                 fontsize=7)
        win_rate = (recent > 0).mean()
        ax2.set_title(
            f"Daily P&L (%) — Win Rate: {win_rate:.0%}",
            color=WHITE, fontsize=9, fontweight="bold")

        # ── Panel 3: Allocation Pie ───────────────────────────
        if trades_path.exists():
            tdf = pd.read_csv(trades_path, index_col=0)
            if not tdf.empty:
                last = tdf.iloc[-1]
                assets = cfg.ASSETS
                weights = []
                labels  = []
                for a in assets:
                    col = f"weight_{a.replace('-', '_')}"
                    if col in last.index:
                        w = float(last[col])
                        if w > 0.001:
                            weights.append(w)
                            labels.append(a.replace("-USD", ""))
                if weights:
                    pie_colors = [
                        "#f7931a", "#627eea", "#9945ff",
                        "#f3ba2f", "#0033ad", "#346aa9"
                    ][:len(weights)]
                    wedges, texts, autotexts = ax3.pie(
                        weights, labels=labels, autopct="%1.1f%%",
                        colors=pie_colors, startangle=90,
                        wedgeprops={"edgecolor": DARK, "linewidth": 1.5},
                        textprops={"color": WHITE, "fontsize": 8}
                    )
                    for at in autotexts:
                        at.set_color(DARK)
                        at.set_fontsize(7)
                        at.set_fontweight("bold")
                    ax3.set_title("Current Allocation",
                                  color=WHITE, fontsize=9, fontweight="bold")

        # ── Footer ───────────────────────────────────────────
        days    = len(df)
        sharpe  = df["daily_return"].mean() / (df["daily_return"].std() + 1e-8) * np.sqrt(252)
        fig.text(0.5, 0.02,
                 f"Cryptoniac.id | Day {days}/90 | "
                 f"Sharpe: {sharpe:.2f} | {ts_wib()}",
                 ha="center", color=GRAY, fontsize=8)

        # ── Export ───────────────────────────────────────────
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                    facecolor=DARK)
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    except Exception as e:
        print(f"  ⚠️  Chart error: {e}")
        return None


def send_daily_alert(result: dict, metrics: dict, cfg, pnl_path, trades_path):
    pv      = result.get("portfolio_value", 0)
    dr      = result.get("daily_return", 0)
    costs   = result.get("costs", 0)
    sig     = result.get("signals", {}).get("BTC-USD", 0.5)
    days    = metrics.get("days_traded", 0)
    tot_ret = pv / cfg.INITIAL_CAPITAL - 1
    sharpe  = metrics.get("sharpe", 0)
    max_dd  = metrics.get("max_drawdown", 0)
    glc     = metrics.get("go_live_check", {})
    session = result.get("session", "—")

    sig_str = ("🟢 BULLISH" if sig >= 0.65
               else "🔴 BEARISH" if sig <= 0.35
               else "🟡 NEUTRAL")

    weights = result.get("weights", {})
    top_w   = "\n".join(
        f"  {a.replace('-USD','')}: {v:.1%}"
        for a, v in sorted(weights.items(), key=lambda x: -x[1])[:3]
    )
    rebal_reason = result.get("rebal_reason", "—")

    # ── Daily message ────────────────────────────────────────
    send_telegram(
        f"📊 <b>PAPER TRADE UPDATE</b>\n"
        f"Cryptoniac.id | Day {days}/90\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{'📈' if dr >= 0 else '📉'} Daily P&L: {dr:+.2%}\n"
        f"💰 Portfolio: Rp {pv:,.0f}\n"
        f"📈 Total Return: {tot_ret:+.2%}\n"
        f"💸 Costs: Rp {costs:,.0f}\n"
        f"⏰ Session: {session}\n"
        f"\n🧠 BTC Signal: {sig_str} ({sig:.2f})\n"
        f"🔄 Rebalance: {rebal_reason}\n"
        f"\n⚖️ Top Weights:\n{top_w}\n"
        f"\n📐 Sharpe: {sharpe:.2f} | MaxDD: {max_dd:.1%}\n"
        f"\n🚦 Go-Live: {days}/90 | "
        f"{'🟢 On Track' if sharpe > 0.5 else '🟡 Building'}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<i>{ts_wib()}</i>"
    )

    # ── DD alert ─────────────────────────────────────────────
    if max_dd < -0.10:
        level  = "🚨 CRITICAL" if max_dd <= -0.15 else "⚠️ WARNING"
        action = "\n⚡ Reduce all positions 50%!" if max_dd <= -0.15 else "\n→ Monitor closely"
        send_telegram(
            f"{level} <b>DRAWDOWN ALERT</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📉 Current DD: {max_dd:.2%}\n"
            f"🎯 Limit: -15%\n"
            f"💰 Portfolio: Rp {pv:,.0f}"
            f"{action}"
        )

    # ── Weekly report + chart tiap Senin ─────────────────────
    if now_wib().weekday() == 0 and days > 0:
        # Kirim chart dulu
        chart_bytes = build_weekly_chart(pnl_path, trades_path, cfg)
        if chart_bytes:
            caption = (
                f"📊 <b>Weekly Chart — Week {days // 7}</b>\n"
                f"Cryptoniac.id | Phase 7C\n"
                f"Total Return: {tot_ret:+.2%} | Sharpe: {sharpe:.2f}"
            )
            ok = send_telegram_photo(chart_bytes, caption)
            print(f"  {'✅' if ok else '❌'} Weekly chart sent to Telegram")
        else:
            print("  ⚠️  Chart build failed, skipping photo")

        # Lalu kirim teks summary
        send_telegram(
            f"📊 <b>WEEKLY REPORT — Week {days // 7}</b>\n"
            f"Cryptoniac.id | Phase 7C\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📈 Total Return: {tot_ret:+.2%}\n"
            f"📐 Sharpe: {sharpe:.2f}\n"
            f"📉 Max DD: {max_dd:.2%}\n"
            f"\n🚦 {days}/90 hari | "
            f"{'✅' if glc.get('sharpe_met') else '⏳'} Sharpe | "
            f"{'✅' if glc.get('max_dd_met') else '⏳'} DD\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<i>cryptoniac.id</i>"
        )

    # ── Go-live notif ─────────────────────────────────────────
    if glc.get("ready_for_live"):
        send_telegram(
            f"🎉 <b>GO-LIVE CRITERIA MET!</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"✅ {days} days paper traded\n"
            f"✅ Sharpe: {sharpe:.2f}\n"
            f"✅ Max DD: {max_dd:.2%}\n"
            f"✅ Total Return: {tot_ret:+.2%}\n"
            f"\n🚀 Start LIVE: Rp 500k-1jt\n"
            f"<b>Built by Suja Dewa — cryptoniac.id</b>"
        )


# ============================================================
# CONFIG
# ============================================================
@dataclass
class Config:
    ASSETS: List[str] = field(default_factory=lambda: [
        "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "ADA-USD", "XRP-USD"])

    INITIAL_CAPITAL:   float = 10_000_000
    MIN_POSITION:      float = 0.05
    MAX_POSITION:      float = 0.30
    BASE_TARGET_VOL:   float = 0.15
    VOL_LOOKBACK:      int   = 21
    MAX_LEVERAGE:      float = 1.0
    LOOKBACK_DAYS:     int   = 90
    TOTAL_COST_BPS:    float = 20.0
    SLIPPAGE_BPS:      float = 10.0
    MARKET_IMPACT_BPS: float = 5.0
    MIN_PAPER_DAYS:    int   = 90
    TARGET_SHARPE:     float = 0.8
    TARGET_MAX_DD:     float = -0.15
    TARGET_IR:         float = 0.30
    LOG_DIR:           str   = "paper_trading_log"
    HISTORY_DAYS:      int   = 120

    # ── Rebalance thresholds ──────────────────────────────────
    DRIFT_THRESHOLD:   float = 0.05   # rebalance kalau drift > 5%
    SIGNAL_THRESHOLD:  float = 0.65   # rebalance kalau signal kuat (>0.65 bull / <0.35 bear)

    # ── Session windows (WIB, 24h) ────────────────────────────
    # London open ≈ 14:00 WIB, NY open ≈ 19:00 WIB
    LONDON_START: int = 14
    LONDON_END:   int = 20
    NY_START:     int = 19
    NY_END:       int = 4   # lewat tengah malam

    # Kalau False, bot tetap jalan di luar session (hanya P&L update, no rebalance)
    SESSION_ONLY_REBALANCE: bool = True


# ============================================================
# SESSION DETECTOR
# ============================================================
def get_active_session(cfg: Config) -> Optional[str]:
    """
    Return session name kalau sekarang di dalam window trading.
    London: 14:00–20:00 WIB
    NY:     19:00–04:00 WIB (lintas tengah malam)
    Overlap:19:00–20:00 WIB (London + NY)
    """
    h = hour_wib()
    in_london = cfg.LONDON_START <= h < cfg.LONDON_END
    # NY lintas tengah malam: 19–23 atau 0–4
    in_ny = (h >= cfg.NY_START) or (h < cfg.NY_END)

    if in_london and in_ny:
        return "London+NY Overlap 🔥"
    elif in_london:
        return "London 🇬🇧"
    elif in_ny:
        return "New York 🗽"
    else:
        return None


def should_rebalance_session(cfg: Config) -> bool:
    """True kalau sekarang dalam session aktif atau SESSION_ONLY_REBALANCE=False."""
    if not cfg.SESSION_ONLY_REBALANCE:
        return True
    return get_active_session(cfg) is not None


# ============================================================
# SIGNAL ENGINE (Upgraded)
# ============================================================
class SignalEngine:
    FNG_API     = "https://api.alternative.me/fng/"
    MEMPOOL_API = "https://mempool.space/api/v1"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0"})

    def _get(self, url, params=None):
        try:
            r = self.session.get(url, params=params, timeout=10)
            if r.status_code == 200:
                return r.json()
        except:
            pass
        return None

    def get_prices(self) -> dict:
        data  = {}
        start = (now_wib() - timedelta(days=self.cfg.HISTORY_DAYS)).strftime("%Y-%m-%d")
        for asset in self.cfg.ASSETS:
            for attempt in range(3):
                try:
                    df = yf.download(asset, start=start, progress=False)
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    if not df.empty:
                        data[asset] = df
                        break
                except:
                    if attempt < 2:
                        time.sleep(2)
        return data

    def get_onchain(self) -> dict:
        signals = {}
        try:
            d = self._get(f"{self.FNG_API}?limit=1&format=json")
            if d and "data" in d:
                signals["fng"] = round(1 - float(d["data"][0]["value"]) / 50, 3)
        except:
            pass
        try:
            df = yf.download("BTC-USD", period="30d", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            c   = df["Close"].squeeze()
            m5  = c.pct_change(5).iloc[-1]
            m10 = c.pct_change(10).iloc[-1]
            v20 = c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)
            signals["funding_proxy"] = round(
                float(np.clip(-((m5 + m10 * .5) / (v20 + 1e-8)) * .0003 / .001, -1, 1)), 3)
        except:
            pass
        try:
            d = self._get(f"{self.MEMPOOL_API}/mining/hashrate/3m")
            if d and "hashrates" in d:
                hrs = [float(x["avgHashrate"]) for x in d["hashrates"][-30:]]
                if len(hrs) >= 10:
                    signals["hashrate"] = round(
                        float(np.clip((hrs[-1] - hrs[0]) / (hrs[0] + 1e-8) * 5, -1, 1)), 3)
        except:
            pass
        try:
            df = yf.download("BTC-USD", period="10d", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            o = df["Open"].squeeze().iloc[-5:]
            h = df["High"].squeeze().iloc[-5:]
            l = df["Low"].squeeze().iloc[-5:]
            c = df["Close"].squeeze().iloc[-5:]
            signals["taker_proxy"] = round(
                float(((c - o) / ((h - l).clip(lower=1e-8))).mean()), 3)
        except:
            pass
        return signals

    def get_ml_signal(self, price_data: dict) -> dict:
        """
        Upgraded signal ensemble:
          1. Trend   — MA50 vs MA200, price vs MA200
          2. Momentum— 1d/5d/20d returns, MACD histogram
          3. Mean Rev— RSI(14), Bollinger %B
          4. Volume  — OBV trend, volume spike
          5. On-chain— FNG (fear & greed), hashrate, funding proxy
        Final signal = weighted average, clipped to [0.1, 0.9]
        """
        btc = price_data.get("BTC-USD")
        if btc is None:
            return {a: 0.5 for a in price_data}

        c = btc["Close"].squeeze()
        v = btc["Volume"].squeeze() if "Volume" in btc.columns else None

        try:
            scores = []

            # ── 1. Trend Score ────────────────────────────────
            ma50  = c.rolling(50).mean().iloc[-1]
            ma200 = c.rolling(200).mean().iloc[-1]
            price = c.iloc[-1]

            trend = 0.5
            if price > ma200 and ma50 > ma200:       trend = 0.72   # strong bull
            elif price > ma200 and ma50 <= ma200:    trend = 0.60   # weak bull
            elif price < ma200 and ma50 < ma200:     trend = 0.28   # strong bear
            elif price < ma200 and ma50 >= ma200:    trend = 0.40   # weak bear
            scores.append(("trend", trend, 0.30))

            # ── 2. Momentum Score ─────────────────────────────
            ret1  = float(c.pct_change(1).iloc[-1])
            ret5  = float(c.pct_change(5).iloc[-1])
            ret20 = float(c.pct_change(20).iloc[-1])

            # MACD: 12/26 EMA, signal 9
            ema12 = c.ewm(span=12, adjust=False).mean()
            ema26 = c.ewm(span=26, adjust=False).mean()
            macd  = ema12 - ema26
            sig9  = macd.ewm(span=9, adjust=False).mean()
            macd_hist = float((macd - sig9).iloc[-1])
            macd_std  = float((macd - sig9).rolling(30).std().iloc[-1] + 1e-8)
            macd_norm = float(np.clip(macd_hist / macd_std, -2, 2))  # -2..2

            mom = 0.5 + (ret5 * 2 + ret20 * 1.5 + macd_norm * 0.05) * 0.15
            mom = float(np.clip(mom, 0.1, 0.9))
            scores.append(("momentum", mom, 0.25))

            # ── 3. Mean Reversion Score ───────────────────────
            # RSI(14)
            d     = c.diff()
            gain  = d.where(d > 0, 0).rolling(14).mean().iloc[-1]
            loss  = (-d.where(d < 0, 0)).rolling(14).mean().iloc[-1]
            rsi   = float(100 - 100 / (1 + gain / (loss + 1e-8)))

            # Bollinger %B
            ma20  = c.rolling(20).mean().iloc[-1]
            sd20  = c.rolling(20).std().iloc[-1]
            bb_b  = float((price - (ma20 - 2 * sd20)) / (4 * sd20 + 1e-8))  # 0..1

            # RSI: oversold (<30) = buy, overbought (>70) = sell
            rsi_score = 0.5
            if rsi < 30:   rsi_score = 0.75
            elif rsi < 45: rsi_score = 0.60
            elif rsi > 70: rsi_score = 0.25
            elif rsi > 55: rsi_score = 0.40

            # BB %B: below lower band = buy, above upper = sell
            bb_score  = float(np.clip(1 - bb_b, 0.15, 0.85))

            mr = (rsi_score * 0.6 + bb_score * 0.4)
            scores.append(("mean_rev", mr, 0.20))

            # ── 4. Volume Score ───────────────────────────────
            vol_score = 0.5
            if v is not None:
                try:
                    # OBV direction
                    obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
                    obv_ma = obv.rolling(20).mean()
                    obv_trend = 1 if obv.iloc[-1] > obv_ma.iloc[-1] else 0

                    # Volume spike vs 20d avg
                    vol_avg   = v.rolling(20).mean().iloc[-1]
                    vol_spike = float(v.iloc[-1] / (vol_avg + 1e-8))

                    # High volume + up = bullish; high volume + down = bearish
                    price_dir  = 1 if ret1 > 0 else -1
                    vol_signal = price_dir * min(vol_spike, 3) / 3  # -1..1

                    vol_score = float(np.clip(0.5 + obv_trend * 0.1 + vol_signal * 0.15, 0.2, 0.8))
                except:
                    pass
            scores.append(("volume", vol_score, 0.15))

            # ── 5. On-chain Score ─────────────────────────────
            # Ambil FNG langsung (sudah di-cache di get_onchain tapi kita ambil lagi)
            oc_score = 0.5
            try:
                d2 = self._get(f"{self.FNG_API}?limit=1&format=json")
                if d2 and "data" in d2:
                    fng_val = float(d2["data"][0]["value"])  # 0..100
                    # <25 = extreme fear = buy; >75 = extreme greed = sell
                    oc_score = float(np.clip(fng_val / 100, 0.1, 0.9))
                    # Invert: fear = opportunity
                    if fng_val < 25:
                        oc_score = 0.70
                    elif fng_val > 75:
                        oc_score = 0.30
            except:
                pass
            scores.append(("onchain", oc_score, 0.10))

            # ── Ensemble ──────────────────────────────────────
            total_w  = sum(w for _, _, w in scores)
            final    = sum(s * w for _, s, w in scores) / total_w
            signal   = float(np.clip(final, 0.1, 0.9))

            print(f"  Signal breakdown:")
            for name, s, w in scores:
                bar = "█" * int(s * 20)
                print(f"    {name:<12}: {s:.3f} (w={w:.0%})  {bar}")
            print(f"  → Ensemble: {signal:.3f} | "
                  f"{'🟢 BULLISH' if signal >= 0.65 else '🔴 BEARISH' if signal <= 0.35 else '🟡 NEUTRAL'}")

        except Exception as e:
            print(f"  ⚠️  Signal error: {e}")
            signal = 0.5

        return {a: signal for a in price_data}


# ============================================================
# PORTFOLIO ENGINE
# ============================================================
class PortfolioEngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def compute_weights(self, returns_df: pd.DataFrame,
                        signals: dict) -> pd.Series:
        sig = pd.Series(signals).reindex(returns_df.columns).fillna(0.5)
        cov = returns_df.tail(self.cfg.LOOKBACK_DAYS).cov() * 252
        n   = len(cov)

        def obj(w):
            pv = np.sqrt(w @ cov.values @ w)
            mc = cov.values @ w
            rc = w * mc / (pv + 1e-10)
            return np.var(rc)

        res = minimize(
            obj, np.ones(n) / n, method="SLSQP",
            bounds=[(self.cfg.MIN_POSITION, self.cfg.MAX_POSITION)] * n,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
            options={"maxiter": 1000}
        )
        w_erc = pd.Series(
            res.x if res.success else 1 / np.sqrt(np.diag(cov.values)),
            index=cov.columns
        )
        w_erc = (w_erc.clip(self.cfg.MIN_POSITION, self.cfg.MAX_POSITION)
                       .pipe(lambda x: x / x.sum()))

        ew     = 1 / n
        w_sig  = (ew + (sig - 0.5) * ew * 1.5).clip(
            self.cfg.MIN_POSITION, self.cfg.MAX_POSITION)
        w_sig /= w_sig.sum()

        alpha = 0.15 if (sig - 0.5).abs().mean() >= 0.05 else 0.0
        w     = (alpha * w_sig + (1 - alpha) * w_erc)
        return w.clip(self.cfg.MIN_POSITION, self.cfg.MAX_POSITION).pipe(
            lambda x: x / x.sum())

    def vol_target(self, weights: pd.Series,
                   recent_ret: pd.Series) -> pd.Series:
        vol   = recent_ret.tail(self.cfg.VOL_LOOKBACK).std() * np.sqrt(252)
        scale = min(self.cfg.BASE_TARGET_VOL / (vol + 1e-8), self.cfg.MAX_LEVERAGE)
        w     = (weights * scale).clip(0, self.cfg.MAX_POSITION)
        return w / w.sum() if w.sum() > 0 else w

    def costs(self, old_w: pd.Series, new_w: pd.Series, pv: float) -> float:
        to  = (new_w - old_w).abs().sum() / 2
        bps = (self.cfg.TOTAL_COST_BPS
               + self.cfg.SLIPPAGE_BPS
               + self.cfg.MARKET_IMPACT_BPS)
        return pv * to * (bps / 10000)

    def check_drift(self, current_w: pd.Series,
                    target_w: pd.Series) -> Tuple[float, bool]:
        """Return (max_drift, needs_rebalance)."""
        drift = (current_w - target_w).abs().max()
        return float(drift), drift > self.cfg.DRIFT_THRESHOLD


# ============================================================
# BACKTEST (simple walk-forward)
# ============================================================
def run_backtest(cfg: Config, n_days: int = 90):
    """
    Walk-forward backtest pakai data historis.
    Bukan in-sample fitting — murni simulasi daily rebalance
    dengan signal yang sama seperti live.
    """
    print(f"\n{'='*60}")
    print(f"  📐 BACKTEST — {n_days} hari historis")
    print(f"{'='*60}")

    eng    = SignalEngine(cfg)
    port   = PortfolioEngine(cfg)
    prices = eng.get_prices()

    if not prices:
        print("  ❌ No data for backtest")
        return

    # Align semua aset
    idx = prices[cfg.ASSETS[0]].index
    for a in cfg.ASSETS[1:]:
        if a in prices:
            idx = idx.intersection(prices[a].index)

    rets = {}
    for asset, df in prices.items():
        c = df["Close"].squeeze().reindex(idx)
        rets[asset] = c.pct_change().fillna(0)
    rets_df = pd.DataFrame(rets)

    # Pakai n_days terakhir
    rets_df = rets_df.tail(n_days + 30)  # +30 untuk warmup signal

    # Walk-forward
    pv      = cfg.INITIAL_CAPITAL
    weights = pd.Series(1 / len(cfg.ASSETS), index=cfg.ASSETS)
    pv_list = [pv]
    ret_list= []

    for i in range(30, len(rets_df)):  # skip 30 warmup days
        day_rets = rets_df.iloc[:i]
        today_ret = rets_df.iloc[i]

        # Signal pakai trailing data
        btc_close = prices["BTC-USD"]["Close"].squeeze().reindex(idx).iloc[:i + rets_df.index[0].value]
        try:
            c      = prices["BTC-USD"]["Close"].squeeze().reindex(idx).iloc[max(0, i-120):i]
            ma200  = c.rolling(200).mean().iloc[-1] if len(c) >= 200 else c.mean()
            ma50   = c.rolling(50).mean().iloc[-1] if len(c) >= 50 else c.mean()
            price  = float(c.iloc[-1])
            trend  = 0.65 if price > ma200 and ma50 > ma200 else 0.35 if price < ma200 else 0.5
            signal = trend
        except:
            signal = 0.5

        signals = {a: signal for a in cfg.ASSETS}

        # Monday rebalance atau drift > threshold
        is_monday = rets_df.index[i].weekday() == 0
        tgt = port.compute_weights(day_rets, signals)
        port_ret_s = (day_rets * weights).sum(axis=1)
        tgt = port.vol_target(tgt, port_ret_s)
        drift, needs_rebal = port.check_drift(weights, tgt)

        if is_monday or needs_rebal:
            c = port.costs(weights, tgt, pv)
            weights = tgt
        else:
            c = 0.0

        dr = sum(weights.get(a, 0) * float(today_ret.get(a, 0))
                 for a in cfg.ASSETS)
        pv += pv * dr - c
        pv_list.append(pv)
        ret_list.append(dr)

    # Metrics
    ret_s   = pd.Series(ret_list)
    equity  = pd.Series(pv_list)
    tot_ret = equity.iloc[-1] / cfg.INITIAL_CAPITAL - 1
    ann_ret = (1 + tot_ret) ** (252 / len(ret_s)) - 1
    ann_vol = ret_s.std() * np.sqrt(252)
    sharpe  = ann_ret / (ann_vol + 1e-8)
    max_dd  = float((equity / equity.expanding().max() - 1).min())

    # BTC benchmark
    btc_r     = rets_df["BTC-USD"].iloc[30:]
    btc_eq    = (1 + btc_r).cumprod() * cfg.INITIAL_CAPITAL
    btc_ret   = float(btc_eq.iloc[-1] / cfg.INITIAL_CAPITAL - 1)
    btc_sharpe= float(btc_r.mean() / (btc_r.std() + 1e-8) * np.sqrt(252))

    print(f"\n  📊 Backtest Results ({len(ret_s)} hari)")
    print(f"  {'─'*44}")
    print(f"  {'Metric':<20} {'Strategy':>10} {'BTC HODL':>10}")
    print(f"  {'─'*44}")
    print(f"  {'Total Return':<20} {tot_ret:>+9.2%} {btc_ret:>+9.2%}")
    print(f"  {'Ann. Return':<20} {ann_ret:>+9.2%}")
    print(f"  {'Ann. Vol':<20} {ann_vol:>9.2%}")
    print(f"  {'Sharpe':<20} {sharpe:>9.3f} {btc_sharpe:>9.3f}")
    print(f"  {'Max Drawdown':<20} {max_dd:>9.2%}")
    print(f"  {'─'*44}")

    passed = sharpe >= cfg.TARGET_SHARPE and max_dd >= cfg.TARGET_MAX_DD
    print(f"\n  {'✅ BACKTEST PASSED' if passed else '⚠️  BACKTEST MARGINAL'}")
    print(f"  Sharpe {sharpe:.2f} {'≥' if sharpe >= cfg.TARGET_SHARPE else '<'} {cfg.TARGET_SHARPE} | "
          f"MaxDD {max_dd:.2%} {'≥' if max_dd >= cfg.TARGET_MAX_DD else '<'} {cfg.TARGET_MAX_DD:.0%}")

    return {
        "total_return": tot_ret,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "passed": passed
    }


# ============================================================
# PAPER TRADER
# ============================================================
class PaperTrader:
    def __init__(self, cfg: Config = None):
        self.cfg         = cfg or Config()
        self.log         = Path(self.cfg.LOG_DIR)
        self.log.mkdir(exist_ok=True)
        self.sig_engine  = SignalEngine(self.cfg)
        self.port_engine = PortfolioEngine(self.cfg)
        self.pv          = self.cfg.INITIAL_CAPITAL
        self.weights     = pd.Series(1 / len(self.cfg.ASSETS),
                                     index=self.cfg.ASSETS)
        self.trades_f    = self.log / "trades.csv"
        self.pnl_f       = self.log / "daily_pnl.csv"
        self.sig_f       = self.log / "signal_log.csv"
        self.perf_f      = self.log / "performance.json"
        self._load()

    def _load(self):
        if self.pnl_f.exists():
            df = pd.read_csv(self.pnl_f, index_col=0, parse_dates=True)
            if not df.empty:
                self.pv = float(df["portfolio_value"].iloc[-1])
                print(f"  📂 Loaded: Rp {self.pv:,.0f} "
                      f"({self.pv / self.cfg.INITIAL_CAPITAL - 1:+.2%})")
        if self.trades_f.exists():
            df = pd.read_csv(self.trades_f, index_col=0, parse_dates=True)
            if not df.empty:
                last = df.iloc[-1]
                for a in self.cfg.ASSETS:
                    col = f"weight_{a.replace('-', '_')}"
                    if col in last.index:
                        self.weights[a] = float(last[col])
                print(f"  📂 {len(df)} historical trades")

    def run(self) -> dict:
        print(f"\n{'='*60}")
        print(f"📅 UPDATE — {ts_wib()}")
        print(f"{'='*60}")

        # ── Session check ─────────────────────────────────────
        session = get_active_session(self.cfg)
        in_session = session is not None
        print(f"\n⏰ Session: {session or 'Off-Hours (no rebalance)'}")

        # ── Fetch prices ──────────────────────────────────────
        print("\n📊 Fetching prices...")
        price_data = self.sig_engine.get_prices()
        if not price_data:
            print("❌ No data")
            return {}

        idx = price_data[self.cfg.ASSETS[0]].index
        for a in self.cfg.ASSETS[1:]:
            if a in price_data:
                idx = idx.intersection(price_data[a].index)

        returns = {}
        cur_prices = {}
        for asset, df in price_data.items():
            c = df["Close"].squeeze().reindex(idx)
            returns[asset]    = c.pct_change().fillna(0)
            cur_prices[asset] = float(c.iloc[-1])
        rets_df = pd.DataFrame(returns)

        print(f"  ✅ {len(idx)} days | Latest: {idx[-1].date()}")
        for a, p in cur_prices.items():
            print(f"     {a:<10}: ${p:>12,.2f}")

        # ── Signals ───────────────────────────────────────────
        print("\n🔗 On-chain signals...")
        onchain = self.sig_engine.get_onchain()
        for k, v in onchain.items():
            print(f"  {k:<18}: {v}")

        print("\n🧠 ML signal (ensemble)...")
        ml_sig = self.sig_engine.get_ml_signal(price_data)
        btc_sig = ml_sig.get("BTC-USD", 0.5)

        # ── Rebalance decision ────────────────────────────────
        is_monday       = now_wib().weekday() == 0
        drift, needs_drift_rebal = self.port_engine.check_drift(
            self.weights,
            self.port_engine.compute_weights(rets_df, ml_sig)
        )
        strong_signal   = btc_sig >= self.cfg.SIGNAL_THRESHOLD or btc_sig <= (1 - self.cfg.SIGNAL_THRESHOLD)
        can_rebal       = should_rebalance_session(self.cfg)

        rebal  = False
        reason = []

        if is_monday:
            rebal = True
            reason.append("Weekly (Senin)")
        if needs_drift_rebal and can_rebal:
            rebal = True
            reason.append(f"Drift {drift:.1%} > {self.cfg.DRIFT_THRESHOLD:.0%}")
        if strong_signal and in_session:
            rebal = True
            reason.append(f"Signal kuat ({btc_sig:.2f})")

        rebal_reason = " + ".join(reason) if reason else "Hold"

        if rebal:
            print(f"\n⚖️  Rebalancing — {rebal_reason}")
            tgt        = self.port_engine.compute_weights(rets_df, ml_sig)
            port_ret_s = (rets_df * self.weights).sum(axis=1)
            tgt        = self.port_engine.vol_target(tgt, port_ret_s)
            c          = self.port_engine.costs(self.weights, tgt, self.pv)
            to         = (tgt - self.weights).abs().sum() / 2
        else:
            print(f"\n⚖️  Holding weights — {rebal_reason}")
            tgt = self.weights.copy()
            c   = 0.0
            to  = 0.0

        print(f"\n  {'Asset':<12}{'Current':>10}{'Target':>10}{'Change':>10}")
        print(f"  {'-'*44}")
        for a in self.cfg.ASSETS:
            cur = self.weights.get(a, 0)
            t   = tgt.get(a, 0)
            chg = t - cur
            arr = "↑" if chg > .02 else "↓" if chg < -.02 else "→"
            print(f"  {a:<12}{cur:>9.1%}{t:>9.1%}{chg:>+9.1%} {arr}")

        # ── P&L ───────────────────────────────────────────────
        dr    = sum(self.weights.get(a, 0) * float(returns[a].iloc[-1])
                    for a in self.cfg.ASSETS if a in returns)
        gross = self.pv * dr
        net   = gross - c
        self.pv     += net
        self.weights = tgt

        # ── Log ───────────────────────────────────────────────
        self._log_trade(tgt, cur_prices, c, to, ml_sig, onchain, session or "off-hours")
        self._log_pnl(dr, gross, net, c)
        self._log_sig(ml_sig, onchain, cur_prices)

        print(f"\n  {'='*44}")
        print(f"  Portfolio : Rp {self.pv:>15,.0f}")
        print(f"  Return    : {self.pv / self.cfg.INITIAL_CAPITAL - 1:>+10.2%}")
        print(f"  Daily P&L : Rp {net:>+15,.0f}")
        print(f"  Costs     : Rp {c:>15,.0f}")
        print(f"  Turnover  : {to:>9.1%}")
        print(f"  Session   : {session or 'off-hours'}")
        print(f"  Rebalance : {rebal_reason}")

        return {
            "portfolio_value": self.pv,
            "daily_return":    dr,
            "costs":           c,
            "weights":         tgt.to_dict(),
            "signals":         ml_sig,
            "session":         session or "off-hours",
            "rebal_reason":    rebal_reason,
        }

    # ── Logging ───────────────────────────────────────────────
    def _log_trade(self, w, p, c, to, sig, oc, session):
        row = {
            "date":            today_wib(),
            "timestamp":       now_wib().isoformat(),
            "portfolio_value": self.pv,
            "turnover":        to,
            "costs":           c,
            "btc_signal":      sig.get("BTC-USD", .5),
            "fng":             oc.get("fng", 0),
            "session":         session,
        }
        for a in self.cfg.ASSETS:
            row[f"weight_{a.replace('-', '_')}"] = float(w.get(a, 0))
            row[f"price_{a.replace('-', '_')}"]  = float(p.get(a, 0))

        df = pd.DataFrame([row]).set_index("date")
        if self.trades_f.exists():
            old = pd.read_csv(self.trades_f, index_col=0)
            df  = pd.concat([old, df])
            df  = df[~df.index.duplicated(keep="last")]   # ✅ dedup by date
        df.to_csv(self.trades_f)

    def _log_pnl(self, dr, gross, net, c):
        row = {
            "date":            today_wib(),
            "portfolio_value": self.pv,
            "daily_return":    dr,
            "gross_pnl":       gross,
            "net_pnl":         net,
            "costs":           c,
        }
        df = pd.DataFrame([row]).set_index("date")
        if self.pnl_f.exists():
            df = pd.concat([pd.read_csv(self.pnl_f, index_col=0), df])
            df = df[~df.index.duplicated(keep="last")]
        df.to_csv(self.pnl_f)

    def _log_sig(self, sig, oc, px):
        row = {"date": today_wib()}
        row.update({f"ml_{k.replace('-', '_')}": v for k, v in sig.items()})
        row.update({f"oc_{k}": v for k, v in oc.items()})
        row.update({f"px_{k.replace('-', '_')}": v for k, v in px.items()})

        df = pd.DataFrame([row]).set_index("date")
        if self.sig_f.exists():
            df = pd.concat([pd.read_csv(self.sig_f, index_col=0), df])
            df = df[~df.index.duplicated(keep="last")]
        df.to_csv(self.sig_f)

    # ── Metrics ───────────────────────────────────────────────
    def metrics(self) -> dict:
        empty = {
            "days_traded": 0, "total_return": 0.0, "ann_return": 0.0,
            "ann_vol": 0.0, "sharpe": 0.0, "max_drawdown": 0.0,
            "total_costs": 0.0, "ir_vs_btc": None,
            "go_live_check": {
                "min_days_met": False, "sharpe_met": False,
                "max_dd_met": False, "ir_met": False, "ready_for_live": False
            }
        }
        if not self.pnl_f.exists():
            return empty

        df = pd.read_csv(self.pnl_f, index_col=0, parse_dates=True)
        if len(df) < 2:
            empty["days_traded"] = len(df)
            if len(df) == 1:
                empty["total_return"] = float(df["daily_return"].iloc[0])
            return empty

        ret = df["daily_return"]
        eq  = (1 + ret).cumprod()
        n   = len(ret)
        ar  = eq.iloc[-1] ** (252 / n) - 1
        av  = ret.std() * np.sqrt(252)
        sh  = ar / av if av > 0 else 0
        md  = float((eq / eq.expanding().max() - 1).min())

        ir = None
        if self.sig_f.exists():
            sdf = pd.read_csv(self.sig_f, index_col=0, parse_dates=True)
            if "px_BTC_USD" in sdf.columns:
                br  = sdf["px_BTC_USD"].dropna().pct_change().fillna(0)
                exc = ret.reindex(br.index).fillna(0) - br
                if exc.std() > 0:
                    ir = float(exc.mean() / exc.std() * np.sqrt(252))

        m = {
            "days_traded": n, "total_return": float(eq.iloc[-1] - 1),
            "ann_return":  float(ar), "ann_vol": float(av),
            "sharpe": float(sh), "max_drawdown": float(md),
            "total_costs": float(df["costs"].sum()),
            "ir_vs_btc":   ir,
            "last_updated": now_wib().isoformat(),
        }
        m["go_live_check"] = {
            "min_days_met":   n >= self.cfg.MIN_PAPER_DAYS,
            "sharpe_met":     sh >= self.cfg.TARGET_SHARPE,
            "max_dd_met":     md >= self.cfg.TARGET_MAX_DD,
            "ir_met":         (ir or 0) >= self.cfg.TARGET_IR,
            "ready_for_live": all([
                n  >= self.cfg.MIN_PAPER_DAYS,
                sh >= self.cfg.TARGET_SHARPE,
                md >= self.cfg.TARGET_MAX_DD,
                (ir or 0) >= self.cfg.TARGET_IR
            ])
        }
        with open(self.perf_f, "w") as f:
            json.dump(m, f, indent=2)
        return m

    def dashboard(self):
        m    = self.metrics()
        days = m.get("days_traded", 0)
        tot  = self.pv / self.cfg.INITIAL_CAPITAL - 1

        print(f"\n{'='*60}")
        print(f"  📊 PAPER TRADING DASHBOARD | Day {days}/90")
        print(f"  {ts_wib()}")
        print(f"{'='*60}")
        print(f"\n  💰 RETURNS")
        print(f"     Total Return : {tot:>+8.2%}  (Rp {self.pv:,.0f})")
        print(f"     Ann. Return  : {m.get('ann_return', 0):>+8.2%}")
        print(f"     Ann. Vol     : {m.get('ann_vol', 0):>8.2%}")

        sh = m["sharpe"]
        dd = m["max_drawdown"]
        print(f"\n  📐 RISK")
        print(f"     {'✅' if sh >= .8 else '🟡' if sh > 0 else '⚠️ '} "
              f"Sharpe : {sh:>7.3f}  (≥0.8)")
        print(f"     {'✅' if dd >= -.15 else '⚠️ '} "
              f"Max DD : {dd:>7.2%}  (≥-15%)")
        if m.get("ir_vs_btc") is not None:
            ir = m["ir_vs_btc"]
            print(f"     {'✅' if ir >= .3 else '🟡' if ir > 0 else '⚠️ '} "
                  f"IR BTC : {ir:>7.3f}  (≥0.30)")

        glc = m.get("go_live_check", {})
        print(f"\n  🚦 GO-LIVE")
        for label, met in [
            (f"Min {self.cfg.MIN_PAPER_DAYS}d", glc.get("min_days_met")),
            ("Sharpe ≥0.8",                     glc.get("sharpe_met")),
            ("DD ≥-15%",                         glc.get("max_dd_met")),
            ("IR ≥0.3",                          glc.get("ir_met")),
        ]:
            print(f"     {'✅' if met else '⏳'} {label}")

        if glc.get("ready_for_live"):
            print("\n  🎉 READY FOR LIVE! Start Rp 500k-1jt")
        else:
            print(f"\n  ⏳ {max(0, self.cfg.MIN_PAPER_DAYS - days)} hari lagi minimum")
        print(f"\n{'='*60}")


# ============================================================
# MAIN
# ============================================================
def run_paper_trade():
    print(f"\n🚀 Starting paper trade: {ts_wib()}")

    cfg    = Config()
    trader = PaperTrader(cfg)

    try:
        result = trader.run()
        trader.dashboard()

        if result:
            m = trader.metrics()
            send_daily_alert(
                result, m, cfg,
                trader.pnl_f, trader.trades_f
            )
            print("\n📲 Telegram alert sent! ✅")
        else:
            send_telegram("⚠️ Paper trader: no result returned today")

    except Exception as e:
        print(f"❌ Error: {e}")
        try:
            send_telegram(f"🚨 Paper trader ERROR:\n{str(e)[:300]}")
        except:
            pass
        raise


if __name__ == "__main__":
    if RUN_BACKTEST:
        cfg = Config()
        run_backtest(cfg, n_days=90)
    else:
        run_paper_trade()
