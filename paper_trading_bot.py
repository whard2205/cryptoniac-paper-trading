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
  ✅ [FIX] Weekly report lock — tidak kirim 2x di hari yang sama
  ✅ [FIX] Sharpe N/A guard — tidak tampil sampai >= 30 hari data
  ✅ [FIX] Chart footer Sharpe — pakai formula yang sama dengan metrics()
  ✅ [FIX] Telegram — cek data.ok bukan hanya HTTP 200
  ✅ [UPGRADE] IR guard >= 30 hari — sama seperti Sharpe
  ✅ [UPGRADE] 3-way benchmark — BTC HODL, Equal Weight, MarketCap Weight
  ✅ [UPGRADE] Monday rebalance — cek minimum turnover threshold
  ✅ [UPGRADE] Weekly chart — tambah benchmark comparison panel
  ✅ [UPGRADE] XGBoost ML signal — replace rule-based if/else
               Walk-forward training, 70/30 blend dengan rule-based
               Top feature importance dilaporkan tiap run
  ✅ [FIX] Look-ahead bias — P&L pakai return hari sebelumnya

  === v2 FIXES ===
  ✅ [FIX-1] HISTORY_DAYS 120→300 — cukup untuk MA50 + XGBoost training window
  ✅ [FIX-1] build_ml_features — hapus MA200, ganti MA20/MA50 yang realistis
  ✅ [FIX-2] Per-asset XGBoost signal — tiap aset train model sendiri
  ✅ [FIX-3] Tiered slippage per-asset — BTC 7bps vs ADA 35bps
  ✅ [FIX-4] FNG standardized 0-1 scale di get_onchain()

  === v2.1 FIXES (Telegram + Quant) ===
  ✅ [FIX-TELE] Hapus karakter '<' di semua label Telegram HTML
  ✅ [FIX-TELE] Auto-retry plain text kalau HTML parse gagal
  ✅ [FIX-TELE] Ann Return disembunyikan jika < 30 hari
  ✅ [FIX-TELE] Signal label diperjelas: 0.32 = BEARISH
  ✅ [QUANT] Sortino ratio ditambah ke metrics & dashboard
  ✅ [QUANT] Calmar ratio ditambah ke metrics & dashboard
  ✅ [QUANT] Win rate, Profit Factor, Streak ke daily alert
  ✅ [QUANT] Alpha vs EqWeight sebagai secondary benchmark

  === v2.2 FIXES (Signal Efficacy + Display) ===
  ✅ [FIX-A] Ann Vol disembunyikan jika < 30 hari — noise bukan info
  ✅ [FIX-B] Signal alpha 0.15 → tiered 0.20/0.35 — supaya sinyal ML
             benar-benar menggerakkan portfolio, bukan di-override ERC
  ✅ [FIX-B] Per-asset signal tilt langsung di compute_weights —
             ADA BEARISH tidak boleh weightnya naik
  ✅ [FIX-C] Cash buffer 10% saat avg signal <= 0.35 (bearish market)
             sebagai natural de-risking tanpa leverage
  ✅ [FIX-C] Cash buffer label di Telegram & dashboard
  ✅ [QUANT] avg_win_pct, avg_loss_pct, max_single_loss di win_stats
             untuk investigasi Profit Factor anomaly
"""

# ============================================================
# RESET GUARD
# ============================================================
import sys
import shutil

if "--reset" in sys.argv:
    shutil.rmtree("paper_trading_log", ignore_errors=True)
    print("✅ Log cleared — fresh start")
    sys.exit(0)

RUN_BACKTEST = "--backtest" in sys.argv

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

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("  ⚠️  XGBoost not installed — fallback ke rule-based signal")
    print("  Run: pip install xgboost scikit-learn")

WIB = ZoneInfo("Asia/Jakarta")

def now_wib() -> datetime:  return datetime.now(WIB)
def today_wib() -> str:     return now_wib().strftime("%Y-%m-%d")
def ts_wib() -> str:        return now_wib().strftime("%Y-%m-%d %H:%M WIB")
def hour_wib() -> int:      return now_wib().hour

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
# LABEL HELPERS — bebas karakter < > untuk Telegram HTML
# ============================================================

def sharpe_label(sharpe: float, days: int) -> str:
    return "N/A (min 30d)" if days < 30 else f"{sharpe:.2f}"

def ir_label(ir: Optional[float], days: int) -> str:
    return "N/A (min 30d)" if (ir is None or days < 30) else f"{ir:.2f}"

def ann_return_label(ann_ret: float, days: int) -> str:
    """[FIX-A] Sembunyikan Ann Return jika < 30 hari — meaningless noise."""
    return "N/A (min 30d)" if days < 30 else f"{ann_ret:+.2%}"

def ann_vol_label(ann_vol: float, days: int) -> str:
    """[FIX-A] Sembunyikan Ann Vol jika < 30 hari — std dari 14 obs = tidak valid."""
    return "N/A (min 30d)" if days < 30 else f"{ann_vol:.2%}"

def signal_direction_label(sig: float) -> str:
    if sig >= 0.65:   return f"🟢 BULLISH ({sig:.2f})"
    elif sig <= 0.35: return f"🔴 BEARISH ({sig:.2f})"
    else:             return f"🟡 NEUTRAL ({sig:.2f})"

def rebal_direction(sig: float) -> str:
    if sig >= 0.65:   return "Risk-On ↑"
    elif sig <= 0.35: return "Risk-Off ↓"
    else:             return "Neutral →"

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
        data = r.json()
        if not data.get("ok"):
            print(f"  ⚠️  Telegram error: {data.get('description')}")
            if parse_mode == "HTML":
                print("  🔄 Retrying without parse_mode...")
                r2 = requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                    data={"chat_id": TELEGRAM_CHAT_ID, "text": message},
                    timeout=10
                )
                d2 = r2.json()
                if d2.get("ok"):
                    print("  ✅ Sent via plain text fallback")
                    return True
            return False
        return True
    except Exception as e:
        print(f"  ⚠️  Telegram error: {e}")
        return False

def send_telegram_photo(img_bytes: bytes, caption: str = "") -> bool:
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": ("chart.png", img_bytes, "image/png")},
            timeout=30
        )
        data = r.json()
        if not data.get("ok"):
            print(f"  ⚠️  Telegram photo error: {data.get('description')}")
            return False
        return True
    except Exception as e:
        print(f"  ⚠️  Telegram photo error: {e}")
        return False

# ============================================================
# TIERED SLIPPAGE PER ASSET
# ============================================================
SLIPPAGE_BPS_PER_ASSET = {
    "BTC-USD": 7,
    "ETH-USD": 10,
    "BNB-USD": 10,
    "SOL-USD": 15,
    "XRP-USD": 25,
    "ADA-USD": 35,
}

# ============================================================
# BENCHMARK ENGINE
# ============================================================
MARKET_CAP_WEIGHTS = {
    "BTC-USD": 0.52,
    "ETH-USD": 0.18,
    "BNB-USD": 0.08,
    "SOL-USD": 0.10,
    "XRP-USD": 0.07,
    "ADA-USD": 0.05,
}

def compute_benchmarks(rets_df: pd.DataFrame, initial_capital: float) -> dict:
    assets = rets_df.columns.tolist()
    n      = len(assets)

    btc_eq = (1 + rets_df["BTC-USD"]).cumprod() * initial_capital

    ew_w   = pd.Series(1 / n, index=assets)
    ew_ret = (rets_df * ew_w).sum(axis=1)
    ew_eq  = (1 + ew_ret).cumprod() * initial_capital

    mc_w   = pd.Series(MARKET_CAP_WEIGHTS).reindex(assets).fillna(0)
    mc_w  /= mc_w.sum()
    mc_ret = (rets_df * mc_w).sum(axis=1)
    mc_eq  = (1 + mc_ret).cumprod() * initial_capital

    return {
        "btc_hodl":     btc_eq,
        "equal_weight": ew_eq,
        "marketcap_w":  mc_eq,
        "ew_ret":       ew_ret,
        "mc_ret":       mc_ret,
    }

# ============================================================
# QUANT RISK METRICS
# ============================================================

def sortino_ratio(returns: pd.Series, ann_factor: int = 252) -> float:
    """Sortino: hanya hitung downside vol — lebih relevan untuk fat-tail crypto."""
    if len(returns) < 2:
        return 0.0
    ann_ret  = float((1 + returns).prod() ** (ann_factor / len(returns)) - 1)
    downside = returns[returns < 0].std() * np.sqrt(ann_factor)
    return float(ann_ret / downside) if downside > 1e-8 else 0.0

def calmar_ratio(returns: pd.Series, ann_factor: int = 252) -> float:
    """Calmar: ann return / max drawdown. Metric favorit hedge fund."""
    if len(returns) < 2:
        return 0.0
    eq  = (1 + returns).cumprod()
    mdd = float((eq / eq.expanding().max() - 1).min())
    if abs(mdd) < 1e-8:
        return 0.0
    ann_ret = float(eq.iloc[-1] ** (ann_factor / len(returns)) - 1)
    return float(ann_ret / abs(mdd))

def win_stats(returns: pd.Series) -> dict:
    """
    Win rate, avg win/loss, profit factor, streak.
    [FIX-C] Tambah avg_win_pct, avg_loss_pct, max_single_loss
    untuk investigasi Profit Factor anomaly.
    """
    wins   = returns[returns > 0]
    losses = returns[returns < 0]
    avg_w  = float(wins.mean())   if len(wins)   > 0 else 0.0
    avg_l  = float(losses.mean()) if len(losses) > 0 else 0.0
    pf     = abs(avg_w / avg_l)   if abs(avg_l) > 1e-8 else float("inf")

    # Current streak — positif = winning, negatif = losing
    streak    = 0
    last_sign = 0
    if len(returns) > 0:
        last_sign = 1 if returns.iloc[-1] > 0 else -1
        for r in reversed(returns.values):
            cur_sign = 1 if r > 0 else -1
            if cur_sign == last_sign:
                streak += 1
            else:
                break
        streak *= last_sign

    return {
        "win_rate":        float((returns > 0).mean()),
        "avg_win":         avg_w,
        "avg_loss":        avg_l,
        "avg_win_pct":     avg_w  * 100,              # untuk debug PF
        "avg_loss_pct":    avg_l  * 100,              # untuk debug PF
        "max_single_loss": float(returns.min() * 100), # cari outlier loss
        "max_single_win":  float(returns.max() * 100),
        "profit_factor":   pf,
        "streak":          streak,
        "n_wins":          int(len(wins)),
        "n_losses":        int(len(losses)),
    }

# ============================================================
# CHART BUILDER
# ============================================================

def build_weekly_chart(pnl_path: Path, trades_path: Path, sig_path: Path, cfg) -> Optional[bytes]:
    try:
        if not pnl_path.exists():
            return None

        df = pd.read_csv(pnl_path, index_col=0, parse_dates=True)
        if len(df) < 2:
            return None

        fig = plt.figure(figsize=(14, 9), facecolor="#0d1117")
        gs  = gridspec.GridSpec(2, 2, figure=fig,
                                hspace=0.45, wspace=0.35,
                                left=0.08, right=0.95,
                                top=0.88, bottom=0.10)

        ax1 = fig.add_subplot(gs[0, :])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[1, 1])

        DARK   = "#0d1117"
        GREEN  = "#00ff88"
        RED    = "#ff4466"
        GRAY   = "#8b949e"
        WHITE  = "#e6edf3"
        GOLD   = "#ffd700"
        BLUE   = "#4488ff"
        PURPLE = "#bb88ff"

        for ax in [ax1, ax2, ax3]:
            ax.set_facecolor(DARK)
            ax.tick_params(colors=GRAY, labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#21262d")

        equity  = (1 + df["daily_return"]).cumprod() * cfg.INITIAL_CAPITAL
        tot_ret = equity.iloc[-1] / cfg.INITIAL_CAPITAL - 1
        color   = GREEN if tot_ret >= 0 else RED

        ax1.plot(equity.index, equity.values,
                 color=color, linewidth=2.5, zorder=5, label="Strategy")
        ax1.fill_between(equity.index, cfg.INITIAL_CAPITAL, equity.values,
                         alpha=0.10, color=color, zorder=2)
        ax1.axhline(cfg.INITIAL_CAPITAL, color=GRAY, linestyle="--",
                    linewidth=0.8, alpha=0.5, zorder=1)

        if sig_path.exists():
            try:
                sdf     = pd.read_csv(sig_path, index_col=0, parse_dates=True)
                px_cols = [c for c in sdf.columns if c.startswith("px_")]
                if len(px_cols) >= 2:
                    px_df   = sdf[px_cols].copy()
                    px_df.columns = [c.replace("px_", "").replace("_", "-") for c in px_cols]
                    rets_bm = px_df.pct_change().fillna(0).reindex(df.index).fillna(0)
                    bm = compute_benchmarks(rets_bm, cfg.INITIAL_CAPITAL)
                    ax1.plot(rets_bm.index, bm["btc_hodl"].reindex(rets_bm.index).values,
                             color=GOLD, linewidth=1.2, linestyle="--", alpha=0.8, zorder=3, label="BTC HODL")
                    ax1.plot(rets_bm.index, bm["equal_weight"].reindex(rets_bm.index).values,
                             color=BLUE, linewidth=1.2, linestyle=":", alpha=0.8, zorder=3, label="Equal Weight")
                    ax1.plot(rets_bm.index, bm["marketcap_w"].reindex(rets_bm.index).values,
                             color=PURPLE, linewidth=1.2, linestyle="-.", alpha=0.8, zorder=3, label="MktCap Weight")
                    ax1.legend(loc="upper left", fontsize=7,
                               facecolor="#161b22", edgecolor=GRAY,
                               labelcolor=WHITE, framealpha=0.8)
            except Exception as e:
                print(f"  ⚠️  Benchmark overlay error: {e}")

        roll_max = equity.expanding().max()
        dd       = equity / roll_max - 1
        ax1_dd   = ax1.twinx()
        ax1_dd.set_facecolor(DARK)
        ax1_dd.fill_between(equity.index, dd.values, 0, alpha=0.18, color=RED, zorder=1)
        ax1_dd.set_ylim(-0.5, 0.1)
        ax1_dd.tick_params(colors=RED, labelsize=7)
        ax1_dd.set_ylabel("Drawdown", color=RED, fontsize=8)
        ax1_dd.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax1.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha="right")
        ax1.set_ylabel("Portfolio (Rp)", color=WHITE, fontsize=9)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rp {x/1e6:.1f}jt"))
        ax1.set_title(
            f"Equity Curve  |  Strategy: {tot_ret:+.2%}  |  Max DD: {dd.min():.2%}",
            color=WHITE, fontsize=10, fontweight="bold", pad=8)

        recent   = df["daily_return"].tail(30)
        colors_b = [GREEN if v >= 0 else RED for v in recent]
        ax2.bar(recent.index, recent.values * 100, color=colors_b, width=0.8, zorder=3)
        ax2.axhline(0, color=GRAY, linewidth=0.8)
        ax2.set_ylabel("%", color=GRAY, fontsize=8)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)
        ax2.set_title(f"Daily P&L (%) — Win Rate: {(recent > 0).mean():.0%}",
                      color=WHITE, fontsize=9, fontweight="bold")

        if trades_path.exists():
            tdf = pd.read_csv(trades_path, index_col=0)
            if not tdf.empty:
                last    = tdf.iloc[-1]
                weights = []
                labels  = []
                for a in cfg.ASSETS:
                    col = f"weight_{a.replace('-', '_')}"
                    if col in last.index:
                        w = float(last[col])
                        if w > 0.001:
                            weights.append(w)
                            labels.append(a.replace("-USD", ""))
                if weights:
                    pie_colors = ["#f7931a", "#627eea", "#9945ff",
                                  "#f3ba2f", "#0033ad", "#346aa9"][:len(weights)]
                    _, _, autotexts = ax3.pie(
                        weights, labels=labels, autopct="%1.1f%%",
                        colors=pie_colors, startangle=90,
                        wedgeprops={"edgecolor": DARK, "linewidth": 1.5},
                        textprops={"color": WHITE, "fontsize": 8}
                    )
                    for at in autotexts:
                        at.set_color(DARK); at.set_fontsize(7); at.set_fontweight("bold")
                    ax3.set_title("Current Allocation", color=WHITE, fontsize=9, fontweight="bold")

        n     = len(df)
        ret_s = df["daily_return"]
        eq_s  = (1 + ret_s).cumprod()
        ar    = eq_s.iloc[-1] ** (252 / n) - 1
        av    = ret_s.std() * np.sqrt(252)
        sh    = float(ar / av) if (av > 0 and n >= 30) else 0.0
        sh_footer = f"Sharpe: {sh:.2f}" if n >= 30 else "Sharpe: N/A (min 30d)"

        fig.text(0.5, 0.02,
                 f"Cryptoniac.id | Day {n}/90 | {sh_footer} | {ts_wib()}",
                 ha="center", color=GRAY, fontsize=8)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=DARK)
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    except Exception as e:
        print(f"  ⚠️  Chart error: {e}")
        return None

# ============================================================
# DAILY ALERT
# ============================================================

def send_daily_alert(result: dict, metrics: dict, cfg, pnl_path, trades_path, sig_path):
    pv      = result.get("portfolio_value", 0)
    dr      = result.get("daily_return", 0)
    costs   = result.get("costs", 0)
    sig_map = result.get("signals", {})
    btc_sig = sig_map.get("BTC-USD", 0.5)
    days    = metrics.get("days_traded", 0)
    tot_ret = pv / cfg.INITIAL_CAPITAL - 1
    sharpe  = metrics.get("sharpe", 0)
    sortino = metrics.get("sortino", 0)
    calmar  = metrics.get("calmar", 0)
    max_dd  = metrics.get("max_drawdown", 0)
    glc     = metrics.get("go_live_check", {})
    session = result.get("session", "—")
    ws      = metrics.get("win_stats", {})
    cash_pct = result.get("cash_buffer_pct", 0.0)

    weights      = result.get("weights", {})
    top_w        = "\n".join(
        f"  {a.replace('-USD','')}: {v:.1%}"
        for a, v in sorted(weights.items(), key=lambda x: -x[1])[:3]
    )
    rebal_reason = result.get("rebal_reason", "—")

    sh_lbl  = sharpe_label(sharpe, days)
    ir_val  = metrics.get("ir_vs_btc")
    ir_lbl  = ir_label(ir_val, days)
    ar_lbl  = ann_return_label(metrics.get("ann_return", 0), days)
    av_lbl  = ann_vol_label(metrics.get("ann_vol", 0), days)    # [FIX-A]
    sig_lbl = signal_direction_label(btc_sig)
    rdir    = rebal_direction(btc_sig)

    sortino_lbl = f"{sortino:.2f}" if days >= 30 else "N/A (min 30d)"
    calmar_lbl  = f"{calmar:.2f}"  if days >= 30 else "N/A (min 30d)"

    wr         = ws.get("win_rate", 0)
    streak     = ws.get("streak", 0)
    streak_lbl = (f"{streak}W 🔥" if streak > 0 else f"{abs(streak)}L ❄️") if streak != 0 else "—"
    pf         = ws.get("profit_factor", 0)
    pf_lbl     = f"{pf:.2f}" if pf != float("inf") else "inf"

    # Win stats debug — avg win vs avg loss
    avg_w_pct = ws.get("avg_win_pct", 0)
    avg_l_pct = ws.get("avg_loss_pct", 0)
    max_l_pct = ws.get("max_single_loss", 0)
    n_w       = ws.get("n_wins", 0)
    n_l       = ws.get("n_losses", 0)

    # [FIX-C] Cash buffer line
    cash_line = f"  Cash Buffer   : {cash_pct:.0%} (Risk-Off)\n" if cash_pct > 0 else ""

    # Benchmark
    bm_line = ""
    try:
        if sig_path.exists():
            sdf     = pd.read_csv(sig_path, index_col=0, parse_dates=True)
            px_cols = [c for c in sdf.columns if c.startswith("px_")]
            if len(px_cols) >= 2:
                px_df   = sdf[px_cols].copy()
                px_df.columns = [c.replace("px_", "").replace("_", "-") for c in px_cols]
                rets_bm = px_df.pct_change().fillna(0)
                bm      = compute_benchmarks(rets_bm, cfg.INITIAL_CAPITAL)
                btc_bm  = float(bm["btc_hodl"].iloc[-1] / cfg.INITIAL_CAPITAL - 1)
                ew_bm   = float(bm["equal_weight"].iloc[-1] / cfg.INITIAL_CAPITAL - 1)
                mc_bm   = float(bm["marketcap_w"].iloc[-1] / cfg.INITIAL_CAPITAL - 1)
                alpha_btc = tot_ret - btc_bm
                alpha_ew  = tot_ret - ew_bm
                bm_line = (
                    f"\n📊 vs Benchmark:\n"
                    f"  Strategy:  {tot_ret:+.2%}\n"
                    f"  BTC HODL:  {btc_bm:+.2%}\n"
                    f"  EqWeight:  {ew_bm:+.2%}\n"
                    f"  MktCap:    {mc_bm:+.2%}\n"
                    f"  Alpha/BTC: {alpha_btc:+.2%} {'✅' if alpha_btc > 0 else '⚠️'}\n"
                    f"  Alpha/EqW: {alpha_ew:+.2%} {'✅' if alpha_ew > 0 else '⚠️'}\n"
                )
    except Exception as e:
        print(f"  ⚠️  Benchmark calc error: {e}")

    ok = send_telegram(
        f"📊 <b>PAPER TRADE UPDATE</b>\n"
        f"Cryptoniac.id  |  Day {days}/90\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{'📈' if dr >= 0 else '📉'} Daily P&L : {dr:+.2%}\n"
        f"💰 Portfolio  : Rp {pv:,.0f}\n"
        f"📈 Total Ret  : {tot_ret:+.2%}\n"
        f"📅 Ann. Ret   : {ar_lbl}\n"
        f"📉 Ann. Vol   : {av_lbl}\n"
        f"💸 Costs      : Rp {costs:,.0f}\n"
        f"⏰ Session    : {session}\n"
        f"\n🧠 BTC Signal  : {sig_lbl}\n"
        f"🔄 Rebalance  : {rebal_reason} | {rdir}\n"
        f"\n⚖️ Top Weights:\n{top_w}\n"
        f"{cash_line}"
        f"{bm_line}"
        f"\n📐 Risk Metrics:\n"
        f"  Sharpe  : {sh_lbl}\n"
        f"  Sortino : {sortino_lbl}\n"
        f"  Calmar  : {calmar_lbl}\n"
        f"  Max DD  : {max_dd:.1%}\n"
        f"  IR/BTC  : {ir_lbl}\n"
        f"\n🎯 Win Stats ({n_w}W / {n_l}L):\n"
        f"  Win Rate      : {wr:.0%}\n"
        f"  Avg Win       : {avg_w_pct:+.2f}%\n"
        f"  Avg Loss      : {avg_l_pct:+.2f}%\n"
        f"  Max Loss      : {max_l_pct:+.2f}%\n"
        f"  Profit Factor : {pf_lbl}\n"
        f"  Streak        : {streak_lbl}\n"
        f"\n🚦 Go-Live: {days}/90 | "
        f"{'🟢 On Track' if days >= 30 and sharpe > 0.5 else '🟡 Building'}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<i>{ts_wib()}</i>"
    )

    if not ok:
        print("  ⚠️  Daily alert failed — check Telegram token/chat_id")

    if max_dd < -0.10:
        level  = "🚨 CRITICAL" if max_dd <= -0.15 else "⚠️ WARNING"
        action = "\n⚡ Reduce all positions 50%!" if max_dd <= -0.15 else "\n→ Monitor closely"
        send_telegram(
            f"{level} <b>DRAWDOWN ALERT</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📉 Current DD : {max_dd:.2%}\n"
            f"🎯 Limit      : -15%\n"
            f"💰 Portfolio  : Rp {pv:,.0f}{action}"
        )

    weekly_lock  = Path(cfg.LOG_DIR) / "weekly_sent.txt"
    already_sent = (
        weekly_lock.exists() and
        weekly_lock.read_text().strip() == today_wib()
    )

    if now_wib().weekday() == 0 and days > 0 and not already_sent:
        weekly_lock.write_text(today_wib())
        chart_bytes = build_weekly_chart(pnl_path, trades_path, sig_path, cfg)
        if chart_bytes:
            ok = send_telegram_photo(
                chart_bytes,
                f"📊 <b>Weekly Chart — Week {days // 7}</b>\n"
                f"Cryptoniac.id | Phase 7C\n"
                f"Strategy: {tot_ret:+.2%} | Sharpe: {sh_lbl}"
            )
            print(f"  {'✅' if ok else '❌'} Weekly chart sent")
        else:
            print("  ⚠️  Chart build failed")

        send_telegram(
            f"📊 <b>WEEKLY REPORT — Week {days // 7}</b>\n"
            f"Cryptoniac.id | Phase 7C\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📈 Total Return : {tot_ret:+.2%}\n"
            f"📐 Sharpe       : {sh_lbl}\n"
            f"🌊 Sortino      : {sortino_lbl}\n"
            f"🏔️ Calmar       : {calmar_lbl}\n"
            f"📉 Max DD       : {max_dd:.1%}\n"
            f"🎯 Win Rate     : {wr:.0%} | PF: {pf_lbl}\n"
            f"{bm_line}"
            f"\n🚦 {days}/90 hari | "
            f"{'✅' if glc.get('sharpe_met') else '⏳'} Sharpe | "
            f"{'✅' if glc.get('max_dd_met') else '⏳'} DD\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<i>cryptoniac.id</i>"
        )

    if glc.get("ready_for_live"):
        send_telegram(
            f"🎉 <b>GO-LIVE CRITERIA MET!</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"✅ {days} days paper traded\n"
            f"✅ Sharpe  : {sharpe:.2f}\n"
            f"✅ Sortino : {sortino:.2f}\n"
            f"✅ Max DD  : {max_dd:.2%}\n"
            f"✅ Total   : {tot_ret:+.2%}\n"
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
    INITIAL_CAPITAL:    float = 10_000_000
    MIN_POSITION:       float = 0.05
    MAX_POSITION:       float = 0.30
    BASE_TARGET_VOL:    float = 0.15
    VOL_LOOKBACK:       int   = 21
    MAX_LEVERAGE:       float = 1.0
    LOOKBACK_DAYS:      int   = 90
    TOTAL_COST_BPS:     float = 20.0
    SLIPPAGE_BPS:       float = 15.0
    MARKET_IMPACT_BPS:  float = 5.0
    MIN_PAPER_DAYS:     int   = 90
    TARGET_SHARPE:      float = 0.8
    TARGET_MAX_DD:      float = -0.15
    TARGET_IR:          float = 0.30
    LOG_DIR:            str   = "paper_trading_log"
    HISTORY_DAYS:       int   = 300
    DRIFT_THRESHOLD:    float = 0.05
    SIGNAL_THRESHOLD:   float = 0.65
    MIN_TURNOVER_REBAL: float = 0.02
    LONDON_START:       int   = 14
    LONDON_END:         int   = 20
    NY_START:           int   = 19
    NY_END:             int   = 4
    SESSION_ONLY_REBALANCE: bool = True
    # [FIX-C] Cash buffer saat bearish market
    BEARISH_CASH_BUFFER: float = 0.10   # 10% cash saat avg signal <= 0.35

# ============================================================
# SESSION DETECTOR
# ============================================================
def get_active_session(cfg: Config) -> Optional[str]:
    h         = hour_wib()
    in_london = cfg.LONDON_START <= h < cfg.LONDON_END
    in_ny     = (h >= cfg.NY_START) or (h < cfg.NY_END)
    if in_london and in_ny: return "London+NY Overlap 🔥"
    elif in_london:         return "London 🇬🇧"
    elif in_ny:             return "New York 🗽"
    return None

def should_rebalance_session(cfg: Config) -> bool:
    return True if not cfg.SESSION_ONLY_REBALANCE else get_active_session(cfg) is not None

# ============================================================
# ML FEATURES
# ============================================================

def build_ml_features(close: pd.Series, volume: pd.Series = None) -> pd.DataFrame:
    df = pd.DataFrame(index=close.index)

    ma20  = close.rolling(20).mean()
    ma50  = close.rolling(50).mean()
    ma100 = close.rolling(100).mean()

    df["price_vs_ma20"]  = close / (ma20  + 1e-8) - 1
    df["price_vs_ma50"]  = close / (ma50  + 1e-8) - 1
    df["price_vs_ma100"] = close / (ma100 + 1e-8) - 1
    df["ma20_vs_ma50"]   = ma20  / (ma50  + 1e-8) - 1
    df["ma50_vs_ma100"]  = ma50  / (ma100 + 1e-8) - 1

    df["ret1"]  = close.pct_change(1)
    df["ret5"]  = close.pct_change(5)
    df["ret10"] = close.pct_change(10)
    df["ret20"] = close.pct_change(20)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    sig9  = macd.ewm(span=9, adjust=False).mean()
    macd_hist     = macd - sig9
    macd_hist_std = macd_hist.rolling(30).std() + 1e-8
    df["macd_norm"] = macd_hist / macd_hist_std

    d    = close.diff()
    gain = d.where(d > 0, 0).rolling(14).mean()
    loss = (-d.where(d < 0, 0)).rolling(14).mean()
    df["rsi"]      = 100 - 100 / (1 + gain / (loss + 1e-8))
    df["rsi_norm"] = df["rsi"] / 100

    sd20 = close.rolling(20).std() + 1e-8
    df["bb_pct"] = (close - (ma20 - 2*sd20)) / (4*sd20)

    ret_daily      = close.pct_change()
    df["vol_21"]   = ret_daily.rolling(21).std() * np.sqrt(252)
    df["vol_ratio"] = (ret_daily.rolling(5).std() /
                       (ret_daily.rolling(21).std() + 1e-8))

    if volume is not None:
        vol_ma          = volume.rolling(20).mean() + 1e-8
        df["vol_spike"] = volume / vol_ma
        obv             = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        obv_ma          = obv.rolling(20).mean() + 1e-8
        df["obv_ratio"] = obv / obv_ma
    else:
        df["vol_spike"] = 1.0
        df["obv_ratio"] = 1.0

    return df


def train_xgb_signal(
    close: pd.Series,
    volume: pd.Series = None,
    min_train: int    = 60,
    asset_name: str   = "UNKNOWN",
) -> Tuple[Optional[object], Optional[List[str]], float]:
    if not XGB_AVAILABLE:
        return None, None, 0.5

    try:
        feat_df  = build_ml_features(close, volume)
        target   = (close.pct_change().shift(-1) > 0).astype(int)
        combined = feat_df.copy()
        combined["__target__"] = target
        combined = combined.dropna()

        if len(combined) < min_train:
            print(f"    [{asset_name}] XGB: data terlalu sedikit ({len(combined)} < {min_train}) — fallback")
            return None, None, 0.5

        feature_cols = [c for c in combined.columns if c != "__target__"]
        X = combined[feature_cols].values
        y = combined["__target__"].values

        X_train, y_train = X[:-1], y[:-1]
        X_today          = X[-1:]

        if len(set(y_train)) < 2:
            return None, None, 0.5

        model = XGBClassifier(
            n_estimators     = 200,
            max_depth        = 3,
            learning_rate    = 0.05,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            min_child_weight = 5,
            gamma            = 0.1,
            reg_alpha        = 0.1,
            reg_lambda       = 1.0,
            eval_metric      = "logloss",
            random_state     = 42,
            verbosity        = 0,
        )
        model.fit(X_train, y_train)

        prob_up = float(model.predict_proba(X_today)[0][1])
        signal  = float(np.clip(prob_up, 0.1, 0.9))

        return model, feature_cols, signal

    except Exception as e:
        print(f"    [{asset_name}] XGBoost error: {e}")
        return None, None, 0.5

# ============================================================
# SIGNAL ENGINE
# ============================================================
class SignalEngine:
    FNG_API     = "https://api.alternative.me/fng/"
    MEMPOOL_API = "https://mempool.space/api/v1"

    def __init__(self, cfg: Config):
        self.cfg     = cfg
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0"})

    def _get(self, url, params=None):
        try:
            r = self.session.get(url, params=params, timeout=10)
            if r.status_code == 200: return r.json()
        except: pass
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
                        data[asset] = df; break
                except:
                    if attempt < 2: time.sleep(2)
        return data

    def get_onchain(self) -> dict:
        signals = {}
        try:
            d = self._get(f"{self.FNG_API}?limit=1&format=json")
            if d and "data" in d:
                signals["fng"] = round(float(d["data"][0]["value"]) / 100, 3)
        except: pass

        try:
            df = yf.download("BTC-USD", period="30d", progress=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
            c   = df["Close"].squeeze()
            m5  = c.pct_change(5).iloc[-1]
            m10 = c.pct_change(10).iloc[-1]
            v20 = c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)
            signals["funding_proxy"] = round(
                float(np.clip(-((m5 + m10*.5) / (v20 + 1e-8)) * .0003 / .001, -1, 1)), 3)
        except: pass

        try:
            d = self._get(f"{self.MEMPOOL_API}/mining/hashrate/3m")
            if d and "hashrates" in d:
                hrs = [float(x["avgHashrate"]) for x in d["hashrates"][-30:]]
                if len(hrs) >= 10:
                    signals["hashrate"] = round(
                        float(np.clip((hrs[-1] - hrs[0]) / (hrs[0] + 1e-8) * 5, -1, 1)), 3)
        except: pass

        try:
            df = yf.download("BTC-USD", period="10d", progress=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
            o = df["Open"].squeeze().iloc[-5:]
            h = df["High"].squeeze().iloc[-5:]
            l = df["Low"].squeeze().iloc[-5:]
            c = df["Close"].squeeze().iloc[-5:]
            signals["taker_proxy"] = round(float(((c - o) / ((h - l).clip(lower=1e-8))).mean()), 3)
        except: pass

        return signals

    def _compute_rule_based(self, close: pd.Series, volume: pd.Series = None) -> float:
        try:
            scores = []

            ma50  = close.rolling(50).mean().iloc[-1]
            ma100 = close.rolling(100).mean().iloc[-1]
            price = close.iloc[-1]
            trend = (0.72 if price > ma100 and ma50 > ma100 else
                     0.60 if price > ma100 else
                     0.28 if price < ma100 and ma50 < ma100 else
                     0.40 if price < ma100 else 0.5)
            scores.append(("trend", trend, 0.30))

            ret5  = float(close.pct_change(5).iloc[-1])
            ret20 = float(close.pct_change(20).iloc[-1])
            ema12 = close.ewm(span=12, adjust=False).mean()
            ema26 = close.ewm(span=26, adjust=False).mean()
            macd  = ema12 - ema26
            sig9  = macd.ewm(span=9, adjust=False).mean()
            macd_norm = float(np.clip(
                float((macd - sig9).iloc[-1]) /
                (float((macd - sig9).rolling(30).std().iloc[-1]) + 1e-8), -2, 2))
            mom = float(np.clip(0.5 + (ret5*2 + ret20*1.5 + macd_norm*0.05)*0.15, 0.1, 0.9))
            scores.append(("momentum", mom, 0.25))

            d    = close.diff()
            gain = d.where(d > 0, 0).rolling(14).mean().iloc[-1]
            loss = (-d.where(d < 0, 0)).rolling(14).mean().iloc[-1]
            rsi  = float(100 - 100 / (1 + gain / (loss + 1e-8)))
            ma20 = close.rolling(20).mean().iloc[-1]
            sd20 = close.rolling(20).std().iloc[-1]
            bb_b = float((price - (ma20 - 2*sd20)) / (4*sd20 + 1e-8))
            rsi_s = (0.75 if rsi < 30 else 0.60 if rsi < 45 else
                     0.25 if rsi > 70 else 0.40 if rsi > 55 else 0.5)
            bb_s  = float(np.clip(1 - bb_b, 0.15, 0.85))
            scores.append(("mean_rev", rsi_s*0.6 + bb_s*0.4, 0.20))

            vol_score = 0.5
            if volume is not None:
                try:
                    ret1      = float(close.pct_change(1).iloc[-1])
                    obv       = (np.sign(close.diff()) * volume).fillna(0).cumsum()
                    obv_trend = 1 if obv.iloc[-1] > obv.rolling(20).mean().iloc[-1] else 0
                    vol_spike = float(volume.iloc[-1] / (volume.rolling(20).mean().iloc[-1] + 1e-8))
                    price_dir = 1 if ret1 > 0 else -1
                    vol_score = float(np.clip(
                        0.5 + obv_trend*0.1 + price_dir*min(vol_spike, 3)/3*0.15, 0.2, 0.8))
                except: pass
            scores.append(("volume", vol_score, 0.15))

            oc_score = 0.5
            try:
                d2 = self._get(f"{self.FNG_API}?limit=1&format=json")
                if d2 and "data" in d2:
                    fng_val  = float(d2["data"][0]["value"])
                    oc_score = float(np.clip(fng_val / 100, 0.1, 0.9))
                    if fng_val < 25:   oc_score = 0.70
                    elif fng_val > 75: oc_score = 0.30
            except: pass
            scores.append(("onchain", oc_score, 0.10))

            total_w = sum(w for _, _, w in scores)
            return float(np.clip(sum(s*w for _, s, w in scores) / total_w, 0.1, 0.9))

        except Exception as e:
            print(f"    Rule-based error: {e}")
            return 0.5

    def get_ml_signal(self, price_data: dict) -> dict:
        print(f"  🧠 Computing per-asset signals...")
        signals_out = {}

        for asset, a_data in price_data.items():
            try:
                a_close = a_data["Close"].squeeze()
                a_vol   = a_data["Volume"].squeeze() if "Volume" in a_data.columns else None

                rule_sig    = self._compute_rule_based(a_close, a_vol)
                xgb_success = False
                xgb_signal  = 0.5

                if XGB_AVAILABLE and len(a_close) >= 60:
                    model, feat_names, xgb_signal = train_xgb_signal(
                        a_close, a_vol, min_train=60, asset_name=asset.replace("-USD", "")
                    )
                    if model is not None:
                        xgb_success = True
                        if asset == "BTC-USD" and feat_names is not None:
                            imp  = dict(zip(feat_names, model.feature_importances_))
                            top5 = sorted(imp.items(), key=lambda x: -x[1])[:5]
                            print(f"  📊 BTC Top features:")
                            for feat, imp_val in top5:
                                bar = "█" * int(imp_val * 100)
                                print(f"    {feat:<22}: {imp_val:.3f}  {bar}")

                if xgb_success:
                    final = float(np.clip(0.70 * xgb_signal + 0.30 * rule_sig, 0.1, 0.9))
                    mode  = f"XGB {xgb_signal:.3f} + rule {rule_sig:.3f} → {final:.3f}"
                else:
                    final = rule_sig
                    mode  = f"rule-based → {final:.3f}"

                signals_out[asset] = final
                label = "🟢 BULLISH" if final >= 0.65 else "🔴 BEARISH" if final <= 0.35 else "🟡 NEUTRAL"
                print(f"  {asset.replace('-USD',''):<6}: {mode}  {label}")

            except Exception as e:
                print(f"  ⚠️  Signal error for {asset}: {e}")
                signals_out[asset] = 0.5

        return signals_out

# ============================================================
# PORTFOLIO ENGINE
# [FIX-B] Tiered alpha + per-asset signal tilt
# [FIX-C] Cash buffer saat bearish
# ============================================================
class PortfolioEngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def compute_weights(
        self,
        returns_df: pd.DataFrame,
        signals: dict,
    ) -> Tuple[pd.Series, float]:
        """
        Returns (weights, cash_buffer_pct).

        [FIX-B] Tiered alpha: sinyal kuat (>= 0.15 avg deviation) → alpha 0.35
                              sinyal sedang (>= 0.05)             → alpha 0.20
                              sinyal lemah                        → alpha 0.0
        [FIX-B] Per-asset signal tilt langsung ke w_sig sebelum blend,
                sehingga ADA BEARISH benar-benar dapat weight lebih kecil.
        [FIX-C] Cash buffer 10% saat avg signal <= 0.35 (bearish market).
        """
        sig = pd.Series(signals).reindex(returns_df.columns).fillna(0.5)
        cov = returns_df.tail(self.cfg.LOOKBACK_DAYS).cov() * 252
        n   = len(cov)

        # ── ERC weights ───────────────────────────────────────────────
        def obj(w):
            pv = np.sqrt(w @ cov.values @ w)
            mc = cov.values @ w
            return np.var(w * mc / (pv + 1e-10))

        res = minimize(obj, np.ones(n)/n, method="SLSQP",
                       bounds=[(self.cfg.MIN_POSITION, self.cfg.MAX_POSITION)]*n,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}],
                       options={"maxiter": 1000})

        w_erc = pd.Series(
            res.x if res.success else 1/np.sqrt(np.diag(cov.values)),
            index=cov.columns
        )
        w_erc = (w_erc.clip(self.cfg.MIN_POSITION, self.cfg.MAX_POSITION)
                      .pipe(lambda x: x/x.sum()))

        # ── [FIX-B] Per-asset signal tilt ────────────────────────────
        # Signal 0.5 = neutral → tidak ubah EW
        # Signal 0.65 → overweight 22.5% lebih dari EW
        # Signal 0.35 → underweight 22.5% dari EW
        ew = 1 / n
        w_sig = pd.Series(index=cov.columns, dtype=float)
        for asset in cov.columns:
            s = float(sig.get(asset, 0.5))
            # Tilt ±30% dari EW berdasarkan signal deviation dari 0.5
            tilt = (s - 0.5) * ew * 1.5 * 2.0   # [FIX-B] factor 2.0 vs sebelumnya 1.5
            w_sig[asset] = ew + tilt
        w_sig = w_sig.clip(self.cfg.MIN_POSITION, self.cfg.MAX_POSITION)
        w_sig /= w_sig.sum()

        # ── [FIX-B] Tiered alpha ──────────────────────────────────────
        sig_strength = float((sig - 0.5).abs().mean())
        if sig_strength >= 0.15:
            alpha = 0.35   # strong signal — ML dominates more
        elif sig_strength >= 0.05:
            alpha = 0.20   # medium signal
        else:
            alpha = 0.0    # weak signal — pure ERC

        w = (alpha * w_sig + (1 - alpha) * w_erc)
        w = w.clip(self.cfg.MIN_POSITION, self.cfg.MAX_POSITION)
        w /= w.sum()

        # ── [FIX-C] Cash buffer saat bearish ─────────────────────────
        avg_sig     = float(sig.mean())
        cash_buffer = self.cfg.BEARISH_CASH_BUFFER if avg_sig <= 0.35 else 0.0
        if cash_buffer > 0:
            w = w * (1.0 - cash_buffer)
            # Sisa cash_buffer tidak diinvest — natural de-risking
            print(f"  ⚠️  Bearish market detected — {cash_buffer:.0%} cash buffer applied")

        return w, cash_buffer

    def vol_target(self, weights: pd.Series, recent_ret: pd.Series) -> pd.Series:
        vol   = recent_ret.tail(self.cfg.VOL_LOOKBACK).std() * np.sqrt(252)
        scale = min(self.cfg.BASE_TARGET_VOL / (vol + 1e-8), self.cfg.MAX_LEVERAGE)
        w     = (weights * scale).clip(0, self.cfg.MAX_POSITION)
        return w / w.sum() if w.sum() > 0 else w

    def costs(self, old_w: pd.Series, new_w: pd.Series, pv: float) -> float:
        total_cost = 0.0
        for asset in old_w.index:
            turnover = abs(float(new_w.get(asset, 0)) - float(old_w.get(asset, 0))) / 2
            if turnover < 1e-6:
                continue
            slip_bps  = SLIPPAGE_BPS_PER_ASSET.get(asset, self.cfg.SLIPPAGE_BPS)
            total_bps = self.cfg.TOTAL_COST_BPS + slip_bps + self.cfg.MARKET_IMPACT_BPS
            total_cost += pv * turnover * (total_bps / 10_000)
        return total_cost

    def check_drift(self, current_w: pd.Series, target_w: pd.Series) -> Tuple[float, bool]:
        drift = (current_w - target_w).abs().max()
        return float(drift), drift > self.cfg.DRIFT_THRESHOLD

    def check_turnover(self, old_w: pd.Series, new_w: pd.Series) -> float:
        return float((new_w - old_w).abs().sum() / 2)

# ============================================================
# BACKTEST
# ============================================================
def run_backtest(cfg: Config, n_days: int = 90):
    print(f"\n{'='*60}\n  📐 BACKTEST — {n_days} hari historis\n{'='*60}")
    eng    = SignalEngine(cfg)
    port   = PortfolioEngine(cfg)
    prices = eng.get_prices()
    if not prices: print("  ❌ No data"); return

    idx = prices[cfg.ASSETS[0]].index
    for a in cfg.ASSETS[1:]:
        if a in prices: idx = idx.intersection(prices[a].index)

    rets = {}
    for asset, df in prices.items():
        c = df["Close"].squeeze().reindex(idx)
        rets[asset] = c.pct_change().fillna(0)
    rets_df = pd.DataFrame(rets).tail(n_days + 30)

    pv       = cfg.INITIAL_CAPITAL
    weights  = pd.Series(1/len(cfg.ASSETS), index=cfg.ASSETS)
    pv_list  = [pv]
    ret_list = []

    for i in range(30, len(rets_df) - 1):
        day_rets = rets_df.iloc[:i+1]
        next_ret = rets_df.iloc[i+1]

        try:
            c      = prices["BTC-USD"]["Close"].squeeze().reindex(idx).iloc[max(0, i-150):i+1]
            ma50   = c.rolling(50).mean().iloc[-1]  if len(c) >= 50  else c.mean()
            ma100  = c.rolling(100).mean().iloc[-1] if len(c) >= 100 else c.mean()
            price  = float(c.iloc[-1])
            signal = 0.65 if price > ma100 and ma50 > ma100 else 0.35 if price < ma100 else 0.5
        except:
            signal = 0.5

        signals  = {a: signal for a in cfg.ASSETS}
        tgt, _   = port.compute_weights(day_rets, signals)
        tgt      = port.vol_target(tgt, (day_rets * weights).sum(axis=1))
        drift, needs_rebal = port.check_drift(weights, tgt)
        turnover = port.check_turnover(weights, tgt)
        is_monday = rets_df.index[i+1].weekday() == 0

        if (is_monday and turnover > cfg.MIN_TURNOVER_REBAL) or needs_rebal:
            c = port.costs(weights, tgt, pv); weights = tgt
        else:
            c = 0.0

        dr = sum(weights.get(a, 0) * float(next_ret.get(a, 0)) for a in cfg.ASSETS)
        pv += pv*dr - c
        pv_list.append(pv); ret_list.append(dr)

    ret_s   = pd.Series(ret_list)
    equity  = pd.Series(pv_list)
    tot_ret = equity.iloc[-1] / cfg.INITIAL_CAPITAL - 1
    ann_ret = (1 + tot_ret) ** (252/len(ret_s)) - 1
    ann_vol = ret_s.std() * np.sqrt(252)
    sharpe  = ann_ret / (ann_vol + 1e-8)
    so      = sortino_ratio(ret_s)
    ca      = calmar_ratio(ret_s)
    max_dd  = float((equity / equity.expanding().max() - 1).min())
    ws      = win_stats(ret_s)

    bm    = compute_benchmarks(rets_df.iloc[30:], cfg.INITIAL_CAPITAL)
    btc_r = float(bm["btc_hodl"].iloc[-1] / cfg.INITIAL_CAPITAL - 1)
    ew_r  = float(bm["equal_weight"].iloc[-1] / cfg.INITIAL_CAPITAL - 1)
    mc_r  = float(bm["marketcap_w"].iloc[-1] / cfg.INITIAL_CAPITAL - 1)
    btc_s = float(rets_df["BTC-USD"].iloc[30:].mean() /
                  (rets_df["BTC-USD"].iloc[30:].std() + 1e-8) * np.sqrt(252))

    print(f"\n  📊 Backtest Results ({len(ret_s)} hari)")
    print(f"  {'─'*60}")
    print(f"  {'Metric':<22} {'Strategy':>10} {'BTC':>8} {'EqW':>8} {'MktCap':>8}")
    print(f"  {'─'*60}")
    print(f"  {'Total Return':<22} {tot_ret:>+9.2%} {btc_r:>+7.2%} {ew_r:>+7.2%} {mc_r:>+7.2%}")
    print(f"  {'Ann. Return':<22} {ann_ret:>+9.2%}")
    print(f"  {'Ann. Vol':<22} {ann_vol:>9.2%}")
    print(f"  {'Sharpe':<22} {sharpe:>9.3f} {btc_s:>7.3f}")
    print(f"  {'Sortino':<22} {so:>9.3f}")
    print(f"  {'Calmar':<22} {ca:>9.3f}")
    print(f"  {'Max Drawdown':<22} {max_dd:>9.2%}")
    print(f"  {'Win Rate':<22} {ws['win_rate']:>9.0%}")
    print(f"  {'Avg Win':<22} {ws['avg_win_pct']:>+8.2f}%")
    print(f"  {'Avg Loss':<22} {ws['avg_loss_pct']:>+8.2f}%")
    print(f"  {'Max Single Loss':<22} {ws['max_single_loss']:>+8.2f}%")
    print(f"  {'Profit Factor':<22} {ws['profit_factor']:>9.2f}")
    print(f"  {'Alpha vs BTC':<22} {tot_ret-btc_r:>+9.2%}")
    print(f"  {'─'*60}")

    passed = sharpe >= cfg.TARGET_SHARPE and max_dd >= cfg.TARGET_MAX_DD
    print(f"\n  {'✅ BACKTEST PASSED' if passed else '⚠️  BACKTEST MARGINAL'}")
    return {
        "total_return": tot_ret, "sharpe": sharpe, "sortino": so,
        "calmar": ca, "max_drawdown": max_dd, "passed": passed, "win_stats": ws,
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
        self.weights     = pd.Series(1/len(self.cfg.ASSETS), index=self.cfg.ASSETS)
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
                print(f"  📂 Loaded: Rp {self.pv:,.0f} ({self.pv/self.cfg.INITIAL_CAPITAL-1:+.2%})")
        if self.trades_f.exists():
            df = pd.read_csv(self.trades_f, index_col=0, parse_dates=True)
            if not df.empty:
                last = df.iloc[-1]
                for a in self.cfg.ASSETS:
                    col = f"weight_{a.replace('-', '_')}"
                    if col in last.index: self.weights[a] = float(last[col])
                print(f"  📂 {len(df)} historical trades")

    def run(self) -> dict:
        print(f"\n{'='*60}\n📅 UPDATE — {ts_wib()}\n{'='*60}")
        session    = get_active_session(self.cfg)
        in_session = session is not None

        print(f"\n⏰ Session: {session or 'Off-Hours (no rebalance)'}")
        print("\n📊 Fetching prices...")
        price_data = self.sig_engine.get_prices()
        if not price_data: print("❌ No data"); return {}

        idx = price_data[self.cfg.ASSETS[0]].index
        for a in self.cfg.ASSETS[1:]:
            if a in price_data: idx = idx.intersection(price_data[a].index)

        returns    = {}
        cur_prices = {}
        for asset, df in price_data.items():
            c = df["Close"].squeeze().reindex(idx)
            returns[asset]    = c.pct_change().fillna(0)
            cur_prices[asset] = float(c.iloc[-1])

        rets_df = pd.DataFrame(returns)
        print(f"  ✅ {len(idx)} days | Latest: {idx[-1].date()}")
        for a, p in cur_prices.items():
            print(f"     {a:<10}: ${p:>12,.2f}")

        print("\n🔗 On-chain signals...")
        onchain = self.sig_engine.get_onchain()
        for k, v in onchain.items(): print(f"  {k:<18}: {v}")

        print("\n🧠 ML signal (per-asset)...")
        ml_sig  = self.sig_engine.get_ml_signal(price_data)
        btc_sig = ml_sig.get("BTC-USD", 0.5)

        is_monday = now_wib().weekday() == 0

        # [FIX-B/C] compute_weights sekarang return (weights, cash_buffer_pct)
        tgt_raw, cash_pct = self.port_engine.compute_weights(rets_df, ml_sig)

        drift, needs_drift_rebal = self.port_engine.check_drift(self.weights, tgt_raw)
        turnover     = self.port_engine.check_turnover(self.weights, tgt_raw)
        strong_signal = (btc_sig >= self.cfg.SIGNAL_THRESHOLD or
                         btc_sig <= (1 - self.cfg.SIGNAL_THRESHOLD))
        can_rebal    = should_rebalance_session(self.cfg)

        rebal  = False
        reason = []

        if is_monday and turnover > self.cfg.MIN_TURNOVER_REBAL:
            rebal = True
            reason.append(f"Weekly (turnover {turnover:.1%})")
        elif is_monday:
            reason.append(f"Monday skip — low turnover ({turnover:.1%})")

        if needs_drift_rebal and can_rebal:
            rebal = True
            reason.append(f"Drift {drift:.1%} > {self.cfg.DRIFT_THRESHOLD:.0%}")

        if strong_signal and in_session:
            rebal = True
            reason.append(f"Signal {signal_direction_label(btc_sig)}")

        rebal_reason = " + ".join(reason) if reason else "Hold"

        if rebal:
            print(f"\n⚖️  Rebalancing — {rebal_reason}")
            tgt, cash_pct  = self.port_engine.compute_weights(rets_df, ml_sig)
            port_ret_s     = (rets_df * self.weights).sum(axis=1)
            tgt            = self.port_engine.vol_target(tgt, port_ret_s)
            c              = self.port_engine.costs(self.weights, tgt, self.pv)
            to             = (tgt - self.weights).abs().sum() / 2
        else:
            print(f"\n⚖️  Holding weights — {rebal_reason}")
            tgt = self.weights.copy(); c = 0.0; to = 0.0; cash_pct = 0.0

        print(f"\n  {'Asset':<12}{'Current':>10}{'Target':>10}{'Change':>10}")
        print(f"  {'-'*44}")
        for a in self.cfg.ASSETS:
            cur = self.weights.get(a, 0); t = tgt.get(a, 0); chg = t - cur
            arr = "↑" if chg > .02 else "↓" if chg < -.02 else "→"
            print(f"  {a:<12}{cur:>9.1%}{t:>9.1%}{chg:>+9.1%} {arr}")

        if cash_pct > 0:
            print(f"  {'CASH':<12}{'—':>9}  {cash_pct:>9.1%}  (Risk-Off buffer)")

        # P&L pakai return kemarin (look-ahead bias fix)
        dr = sum(
            self.weights.get(a, 0) * float(returns[a].iloc[-2])
            for a in self.cfg.ASSETS
            if a in returns and len(returns[a]) >= 2
        )
        gross = self.pv * dr
        net   = gross - c
        self.pv     += net
        self.weights = tgt

        self._log_trade(tgt, cur_prices, c, to, ml_sig, onchain, session or "off-hours", cash_pct)
        self._log_pnl(dr, gross, net, c)
        self._log_sig(ml_sig, onchain, cur_prices)

        print(f"\n  {'='*44}")
        print(f"  Portfolio : Rp {self.pv:>15,.0f}")
        print(f"  Return    : {self.pv/self.cfg.INITIAL_CAPITAL-1:>+10.2%}")
        print(f"  Daily P&L : Rp {net:>+15,.0f}")
        print(f"  Costs     : Rp {c:>15,.0f}")
        print(f"  Turnover  : {to:>9.1%}")
        print(f"  Session   : {session or 'off-hours'}")
        print(f"  Rebalance : {rebal_reason}")
        if cash_pct > 0:
            print(f"  Cash Buf  : {cash_pct:.0%} (bearish de-risk)")

        return {
            "portfolio_value": self.pv, "daily_return": dr,
            "costs": c, "weights": tgt.to_dict(),
            "signals": ml_sig, "session": session or "off-hours",
            "rebal_reason": rebal_reason,
            "cash_buffer_pct": cash_pct,
        }

    def _log_trade(self, w, p, c, to, sig, oc, session, cash_pct=0.0):
        row = {
            "date": today_wib(), "timestamp": now_wib().isoformat(),
            "portfolio_value": self.pv, "turnover": to, "costs": c,
            "btc_signal": sig.get("BTC-USD", .5), "fng": oc.get("fng", 0),
            "session": session, "cash_buffer_pct": cash_pct,
        }
        for a in self.cfg.ASSETS:
            row[f"weight_{a.replace('-', '_')}"] = float(w.get(a, 0))
            row[f"price_{a.replace('-', '_')}"]  = float(p.get(a, 0))

        df = pd.DataFrame([row]).set_index("date")
        if self.trades_f.exists():
            old = pd.read_csv(self.trades_f, index_col=0)
            df  = pd.concat([old, df])
            df  = df[~df.index.duplicated(keep="last")]
        df.to_csv(self.trades_f)

    def _log_pnl(self, dr, gross, net, c):
        row = {
            "date": today_wib(), "portfolio_value": self.pv,
            "daily_return": dr, "gross_pnl": gross, "net_pnl": net, "costs": c,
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

    def metrics(self) -> dict:
        empty = {
            "days_traded": 0, "total_return": 0.0, "ann_return": 0.0,
            "ann_vol": 0.0, "sharpe": 0.0, "sortino": 0.0, "calmar": 0.0,
            "max_drawdown": 0.0, "total_costs": 0.0,
            "ir_vs_btc": None, "win_stats": {},
            "go_live_check": {
                "min_days_met": False, "sharpe_met": False,
                "max_dd_met": False, "ir_met": False, "ready_for_live": False
            }
        }

        if not self.pnl_f.exists(): return empty
        df = pd.read_csv(self.pnl_f, index_col=0, parse_dates=True)
        if len(df) < 2:
            empty["days_traded"] = len(df)
            if len(df) == 1: empty["total_return"] = float(df["daily_return"].iloc[0])
            return empty

        ret = df["daily_return"]
        eq  = (1 + ret).cumprod()
        n   = len(ret)
        ar  = eq.iloc[-1] ** (252/n) - 1
        av  = ret.std() * np.sqrt(252)

        sh  = float(ar/av)          if (av > 0 and n >= 30) else 0.0
        so  = sortino_ratio(ret)    if n >= 30               else 0.0
        ca  = calmar_ratio(ret)     if n >= 30               else 0.0
        md  = float((eq / eq.expanding().max() - 1).min())
        ws  = win_stats(ret)

        ir = None
        if self.sig_f.exists() and n >= 30:
            sdf = pd.read_csv(self.sig_f, index_col=0, parse_dates=True)
            if "px_BTC_USD" in sdf.columns:
                br  = sdf["px_BTC_USD"].dropna().pct_change().fillna(0)
                exc = ret.reindex(br.index).fillna(0) - br
                if exc.std() > 0:
                    ir = float(exc.mean() / exc.std() * np.sqrt(252))

        m = {
            "days_traded": n, "total_return": float(eq.iloc[-1]-1),
            "ann_return": float(ar), "ann_vol": float(av),
            "sharpe": float(sh), "sortino": float(so), "calmar": float(ca),
            "max_drawdown": float(md), "total_costs": float(df["costs"].sum()),
            "ir_vs_btc": ir, "win_stats": ws,
            "last_updated": now_wib().isoformat(),
        }

        m["go_live_check"] = {
            "min_days_met":   n  >= self.cfg.MIN_PAPER_DAYS,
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
        sh   = m["sharpe"]
        so   = m.get("sortino", 0)
        ca   = m.get("calmar", 0)
        dd   = m["max_drawdown"]
        ir   = m.get("ir_vs_btc")
        ws   = m.get("win_stats", {})

        print(f"\n{'='*60}")
        print(f"  📊 PAPER TRADING DASHBOARD | Day {days}/90")
        print(f"  {ts_wib()}")
        print(f"{'='*60}")

        print(f"\n  💰 RETURNS")
        print(f"     Total Return : {tot:>+8.2%}  (Rp {self.pv:,.0f})")
        print(f"     Ann. Return  : {ann_return_label(m.get('ann_return',0), days)}")
        print(f"     Ann. Vol     : {ann_vol_label(m.get('ann_vol',0), days)}")   # [FIX-A]

        print(f"\n  📐 RISK METRICS")
        sh_disp = f"{sh:>7.3f}" if days >= 30 else "  N/A (min 30d)"
        so_disp = f"{so:>7.3f}" if days >= 30 else "  N/A (min 30d)"
        ca_disp = f"{ca:>7.3f}" if days >= 30 else "  N/A (min 30d)"
        print(f"     {'✅' if sh>=.8  else '🟡' if sh>0  else '⚠️ '} Sharpe  : {sh_disp}  (≥0.8)")
        print(f"     {'✅' if so>=1.0 else '🟡' if so>0  else '⚠️ '} Sortino : {so_disp}  (≥1.0)")
        print(f"     {'✅' if ca>=0.5 else '🟡' if ca>0  else '⚠️ '} Calmar  : {ca_disp}  (≥0.5)")
        print(f"     {'✅' if dd>=-.15 else '⚠️ '} Max DD  : {dd:>7.2%}  (≥-15%)")
        ir_disp = f"{ir:>7.3f}" if (ir is not None and days >= 30) else "  N/A (min 30d)"
        print(f"     {'✅' if (ir or 0)>=.3 else '⏳'} IR/BTC  : {ir_disp}  (≥0.30)")

        if ws:
            print(f"\n  🎯 WIN STATS  ({ws.get('n_wins',0)}W / {ws.get('n_losses',0)}L)")
            streak = ws.get("streak", 0)
            streak_str = f"{streak}W 🔥" if streak > 0 else f"{abs(streak)}L ❄️" if streak < 0 else "—"
            pf = ws.get("profit_factor", 0)
            pf_str = f"{pf:.2f}" if pf != float("inf") else "inf"
            print(f"     Win Rate      : {ws.get('win_rate',0):.0%}")
            print(f"     Avg Win       : {ws.get('avg_win_pct',0):>+.2f}%")
            print(f"     Avg Loss      : {ws.get('avg_loss_pct',0):>+.2f}%")
            print(f"     Max Loss      : {ws.get('max_single_loss',0):>+.2f}%")
            print(f"     Profit Factor : {pf_str}")
            print(f"     Streak        : {streak_str}")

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
            print(f"\n  ⏳ {max(0, self.cfg.MIN_PAPER_DAYS-days)} hari lagi minimum")

        print(f"\n{'='*60}")

# ============================================================
# MAIN
# ============================================================
def run_paper_trade():
    print(f"\n🚀 Starting paper trade v2.2: {ts_wib()}")
    print("  [FIX-1]    HISTORY_DAYS=300, no MA200 in features")
    print("  [FIX-2]    Per-asset XGBoost signal")
    print("  [FIX-3]    Tiered slippage per asset")
    print("  [FIX-4]    FNG standardized 0-1 scale")
    print("  [FIX-TELE] No HTML special chars in Telegram labels")
    print("  [QUANT]    Sortino + Calmar + Win Stats")
    print("  [FIX-A]    Ann Vol hidden until 30d")
    print("  [FIX-B]    Tiered alpha (0.0/0.20/0.35) + per-asset tilt x2")
    print("  [FIX-C]    10% cash buffer saat bearish market")

    cfg    = Config()
    trader = PaperTrader(cfg)

    try:
        result = trader.run()
        trader.dashboard()

        if result:
            m = trader.metrics()
            send_daily_alert(result, m, cfg,
                             trader.pnl_f, trader.trades_f, trader.sig_f)
            print("\n📲 Telegram alert sent! ✅")
        else:
            send_telegram("⚠️ Paper trader: no result returned today")

    except Exception as e:
        print(f"❌ Error: {e}")
        try: send_telegram(f"🚨 Paper trader ERROR:\n{str(e)[:300]}")
        except: pass
        raise

if __name__ == "__main__":
    if RUN_BACKTEST: run_backtest(Config(), n_days=90)
    else:            run_paper_trade()
