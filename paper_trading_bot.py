#!/usr/bin/env python3
"""
Phase 7C Paper Trading — Cryptoniac.id
Auto-generated from CryptoniacPaperBot.ipynb
"""

# ============================================================
# CELL 2
# ============================================================
import shutil
shutil.rmtree("paper_trading_log", ignore_errors=True)
print("✅ Log cleared — fresh start")

# ============================================================
# CELL 3
# ============================================================
# ── CELL 2: Telegram Setup & Test ────────────────────────────
# Credentials sudah di-set, tinggal run dan cek HP
import requests
from datetime import datetime

TELEGRAM_TOKEN   = "8321441900:AAGWqBFO1KQ0xOT0gzqNUxxYhMIw8PWMpkY"
TELEGRAM_CHAT_ID = "1034074437"

def send_telegram(message, parse_mode="HTML"):
    """Kirim pesan ke Telegram bot."""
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

def send_daily_alert(result, metrics):
    """Kirim daily summary ke Telegram."""
    pv      = result.get("portfolio_value", 0)
    dr      = result.get("daily_return", 0)
    costs   = result.get("costs", 0)
    sig     = result.get("signals", {}).get("BTC-USD", 0.5)
    days    = metrics.get("days_traded", 0)
    tot_ret = pv / 10_000_000 - 1
    sharpe  = metrics.get("sharpe", 0)
    max_dd  = metrics.get("max_drawdown", 0)
    glc     = metrics.get("go_live_check", {})
    sig_str = "🟢 BULLISH" if sig >= 0.65 else "🔴 BEARISH" if sig <= 0.35 else "🟡 NEUTRAL"

    weights = result.get("weights", {})
    top_w   = "\n".join(
        f"  {a.replace('-USD','')}: {v:.1%}"
        for a,v in sorted(weights.items(), key=lambda x: -x[1])[:3]
    )

    # Daily summary
    send_telegram(
        f"📊 <b>PAPER TRADE UPDATE</b>\n"
        f"Cryptoniac.id | Day {days}/90\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{'📈' if dr>=0 else '📉'} Daily P&L: {dr:+.2%}\n"
        f"💰 Portfolio: Rp {pv:,.0f}\n"
        f"📈 Total Return: {tot_ret:+.2%}\n"
        f"💸 Costs: Rp {costs:,.0f}\n"
        f"\n🧠 BTC Signal: {sig_str} ({sig:.2f})\n"
        f"\n⚖️ Top Weights:\n{top_w}\n"
        f"\n📐 Sharpe: {sharpe:.2f} | MaxDD: {max_dd:.1%}\n"
        f"\n🚦 Go-Live: {days}/90 hari | "
        f"{'🟢 On Track' if sharpe > 0.5 else '🟡 Building'}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<i>{datetime.now().strftime('%Y-%m-%d %H:%M WIB')}</i>"
    )

    # DD alert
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

    # Weekly report tiap Senin
    if datetime.now().weekday() == 0 and days > 0:
        send_telegram(
            f"📊 <b>WEEKLY REPORT — Week {days//7}</b>\n"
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

    # Go-live notif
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

# Test koneksi sekarang
ok = send_telegram(
    "🤖 <b>Cryptoniac Paper Trader</b>\n"
    "━━━━━━━━━━━━━━━━━━━━\n"
    "✅ Bot connected & ready!\n"
    f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M WIB')}\n"
    "\nPaper trading alerts aktif 🔔"
)
print("✅ Telegram connected! Cek HP lo." if ok else "❌ Failed — cek token/chat_id")

# ============================================================
# CELL 4
# ============================================================
# ── CELL 3: Paper Trading Engine (run sekali) ─────────────────
import warnings; warnings.filterwarnings('ignore')
import json, os, time
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from scipy.optimize import minimize
import requests

# ── Config ────────────────────────────────────────────────────
@dataclass
class Config:
    ASSETS: List[str] = field(default_factory=lambda: [
        "BTC-USD","ETH-USD","SOL-USD","BNB-USD","ADA-USD","XRP-USD"])
    INITIAL_CAPITAL:  float = 10_000_000
    MIN_POSITION:     float = 0.05
    MAX_POSITION:     float = 0.30
    BASE_TARGET_VOL:  float = 0.15
    VOL_LOOKBACK:     int   = 21
    MAX_LEVERAGE:     float = 1.0
    LOOKBACK_DAYS:    int   = 90
    TOTAL_COST_BPS:   float = 20.0
    SLIPPAGE_BPS:     float = 10.0
    MARKET_IMPACT_BPS:float = 5.0
    MIN_PAPER_DAYS:   int   = 90
    TARGET_SHARPE:    float = 0.8
    TARGET_MAX_DD:    float = -0.15
    TARGET_IR:        float = 0.30
    LOG_DIR:          str   = "paper_trading_log"
    HISTORY_DAYS:     int   = 120

# ── Signal Engine ─────────────────────────────────────────────
class SignalEngine:
    FNG_API     = "https://api.alternative.me/fng/"
    MEMPOOL_API = "https://mempool.space/api/v1"

    def __init__(self, cfg):
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0"})

    def _get(self, url, params=None):
        try:
            r = self.session.get(url, params=params, timeout=10)
            if r.status_code == 200: return r.json()
        except: pass
        return None

    def get_prices(self):
        data  = {}
        start = (datetime.now()-timedelta(days=self.cfg.HISTORY_DAYS)).strftime("%Y-%m-%d")
        for asset in self.cfg.ASSETS:
            for attempt in range(3):
                try:
                    df = yf.download(asset, start=start, progress=False)
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    if not df.empty: data[asset] = df; break
                except:
                    if attempt < 2: time.sleep(2)
        return data

    def get_onchain(self):
        signals = {}
        try:
            d = self._get(f"{self.FNG_API}?limit=1&format=json")
            if d and "data" in d:
                signals["fng"] = round(1 - float(d["data"][0]["value"])/50, 3)
        except: pass
        try:
            df = yf.download("BTC-USD", period="30d", progress=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
            c  = df["Close"].squeeze()
            m5 = c.pct_change(5).iloc[-1]; m10 = c.pct_change(10).iloc[-1]
            v20= c.pct_change().rolling(20).std().iloc[-1]*np.sqrt(252)
            signals["funding_proxy"] = round(float(np.clip(-((m5+m10*.5)/(v20+1e-8))*.0003/.001,-1,1)),3)
        except: pass
        try:
            d = self._get(f"{self.MEMPOOL_API}/mining/hashrate/3m")
            if d and "hashrates" in d:
                hrs = [float(x["avgHashrate"]) for x in d["hashrates"][-30:]]
                if len(hrs)>=10:
                    signals["hashrate"] = round(float(np.clip((hrs[-1]-hrs[0])/(hrs[0]+1e-8)*5,-1,1)),3)
        except: pass
        try:
            df = yf.download("BTC-USD", period="10d", progress=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
            o=df["Open"].squeeze().iloc[-5:]; h=df["High"].squeeze().iloc[-5:]
            l=df["Low"].squeeze().iloc[-5:];  c=df["Close"].squeeze().iloc[-5:]
            signals["taker_proxy"] = round(float(((c-o)/((h-l).clip(lower=1e-8))).mean()),3)
        except: pass
        return signals

    def get_ml_signal(self, price_data):
        btc = price_data.get("BTC-USD")
        if btc is None: return {a: 0.5 for a in price_data}
        c = btc["Close"].squeeze()
        try:
            f = {}
            for w in [1,3,5,10,20,60]:
                v=c.pct_change(w).iloc[-1]; f[f"ret_{w}d"]=float(v) if not np.isnan(v) else 0.0
            for w in [5,10,20]:
                v=c.pct_change().rolling(w).std().iloc[-1]; f[f"vol_{w}d"]=float(v) if not np.isnan(v) else .01
            for w in [5,10,20]:
                ret=c.pct_change(w).iloc[-1]; vol=c.pct_change().rolling(w).std().iloc[-1]*np.sqrt(w)
                f[f"sharpe_{w}d"]=float(ret/(vol+1e-8)) if not np.isnan(ret) else 0.0
            d=c.diff(); g=d.where(d>0,0).rolling(14).mean().iloc[-1]; l=(-d.where(d<0,0)).rolling(14).mean().iloc[-1]
            f["rsi_14"]=float(100-100/(1+g/(l+1e-8)))
            ma20=c.rolling(20).mean().iloc[-1]; sd20=c.rolling(20).std().iloc[-1]
            f["bb_pos"]=float((c.iloc[-1]-ma20)/(2*sd20+1e-8))
            ma50=c.rolling(50).mean().iloc[-1]; ma200=c.rolling(200).mean().iloc[-1]
            regime="bull" if c.iloc[-1]>ma200 and ma50>ma200 else "bear" if c.iloc[-1]<ma200 and ma50<ma200 else "neutral"
            bs=(f["ret_20d"]>.05)+(f["rsi_14"]<70)+(f["bb_pos"]>0)
            brs=(f["ret_20d"]<-.05)+(f["rsi_14"]>70)+(f["bb_pos"]<0)
            raw = .5+(bs-brs)*(.1 if regime=="bull" else -.1 if regime=="bear" else .05)
            sig = float(np.clip(raw,.1,.9))
            print(f"  Regime: {regime.upper()} | Signal: {sig:.3f}")
        except: sig=0.5
        return {a: sig for a in price_data}

# ── Portfolio Engine ───────────────────────────────────────────
class PortfolioEngine:
    def __init__(self, cfg): self.cfg = cfg

    def compute_weights(self, returns_df, signals):
        sig = pd.Series(signals).reindex(returns_df.columns).fillna(0.5)
        cov = returns_df.tail(self.cfg.LOOKBACK_DAYS).cov()*252
        n   = len(cov)
        def obj(w):
            pv=np.sqrt(w@cov.values@w); mc=cov.values@w; rc=w*mc/(pv+1e-10)
            return np.var(rc)
        res = minimize(obj, np.ones(n)/n, method="SLSQP",
                       bounds=[(self.cfg.MIN_POSITION,self.cfg.MAX_POSITION)]*n,
                       constraints=[{"type":"eq","fun":lambda w:w.sum()-1}],
                       options={"maxiter":1000})
        w_erc = pd.Series(res.x if res.success else 1/np.sqrt(np.diag(cov.values)),
                          index=cov.columns)
        w_erc = (w_erc.clip(self.cfg.MIN_POSITION,self.cfg.MAX_POSITION)
                       .pipe(lambda x:x/x.sum()))
        ew=1/n; w_sig=(ew+(sig-.5)*ew*1.5).clip(self.cfg.MIN_POSITION,self.cfg.MAX_POSITION)
        w_sig/=w_sig.sum()
        alpha=0.15 if (sig-.5).abs().mean()>=0.05 else 0.0
        w=(alpha*w_sig+(1-alpha)*w_erc)
        return w.clip(self.cfg.MIN_POSITION,self.cfg.MAX_POSITION).pipe(lambda x:x/x.sum())

    def vol_target(self, weights, recent_ret):
        vol=recent_ret.tail(self.cfg.VOL_LOOKBACK).std()*np.sqrt(252)
        scale=min(self.cfg.BASE_TARGET_VOL/(vol+1e-8),self.cfg.MAX_LEVERAGE)
        w=(weights*scale).clip(0,self.cfg.MAX_POSITION)
        return w/w.sum() if w.sum()>0 else w

    def costs(self, old_w, new_w, pv):
        to=(new_w-old_w).abs().sum()/2
        bps=self.cfg.TOTAL_COST_BPS+self.cfg.SLIPPAGE_BPS+self.cfg.MARKET_IMPACT_BPS
        return pv*to*(bps/10000)

# ── Paper Trader ──────────────────────────────────────────────
class PaperTrader:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.log = Path(self.cfg.LOG_DIR); self.log.mkdir(exist_ok=True)
        self.sig_engine  = SignalEngine(self.cfg)
        self.port_engine = PortfolioEngine(self.cfg)
        self.pv          = self.cfg.INITIAL_CAPITAL
        self.weights     = pd.Series(1/len(self.cfg.ASSETS), index=self.cfg.ASSETS)
        self.trades_f    = self.log/"trades.csv"
        self.pnl_f       = self.log/"daily_pnl.csv"
        self.sig_f       = self.log/"signal_log.csv"
        self.perf_f      = self.log/"performance.json"
        self._load()

    def _load(self):
        if self.pnl_f.exists():
            df=pd.read_csv(self.pnl_f,index_col=0,parse_dates=True)
            if not df.empty:
                self.pv=float(df["portfolio_value"].iloc[-1])
                print(f"  📂 Loaded: Rp {self.pv:,.0f} ({self.pv/self.cfg.INITIAL_CAPITAL-1:+.2%})")
        if self.trades_f.exists():
            df=pd.read_csv(self.trades_f,index_col=0,parse_dates=True)
            if not df.empty:
                last=df.iloc[-1]
                for a in self.cfg.ASSETS:
                    col=f"weight_{a.replace('-','_')}"
                    if col in last.index: self.weights[a]=float(last[col])
                print(f"  📂 {len(df)} historical trades")

    def run(self):
        print(f"\n{'='*60}\n📅 UPDATE — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n{'='*60}")

        # Prices
        print("\n📊 Fetching prices...")
        price_data = self.sig_engine.get_prices()
        if not price_data: print("❌ No data"); return {}
        idx = price_data[self.cfg.ASSETS[0]].index
        for a in self.cfg.ASSETS[1:]:
            if a in price_data: idx=idx.intersection(price_data[a].index)
        returns={}; cur_prices={}
        for asset,df in price_data.items():
            c=df["Close"].squeeze().reindex(idx)
            returns[asset]=c.pct_change().fillna(0)
            cur_prices[asset]=float(c.iloc[-1])
        rets_df=pd.DataFrame(returns)
        print(f"  ✅ {len(idx)} days | Latest: {idx[-1].date()}")
        for a,p in cur_prices.items(): print(f"     {a:<10}: ${p:>12,.2f}")

        # Signals
        print("\n🔗 On-chain signals...")
        onchain=self.sig_engine.get_onchain()
        for k,v in onchain.items(): print(f"  {k:<18}: {v}")
        print("\n🧠 ML signal...")
        ml_sig=self.sig_engine.get_ml_signal(price_data)

        # Weights — only Monday
        is_monday = datetime.now().weekday()==0
        if not is_monday and self.trades_f.exists():
            print("\n⚖️  Holding weights (rebalance: Monday)")
            tgt=self.weights.copy(); c=0.0; to=0.0
        else:
            print("\n⚖️  Weekly rebalance...")
            tgt=self.port_engine.compute_weights(rets_df,ml_sig)
            port_ret=(rets_df*self.weights).sum(axis=1)
            tgt=self.port_engine.vol_target(tgt,port_ret)
            c=self.port_engine.costs(self.weights,tgt,self.pv)
            to=(tgt-self.weights).abs().sum()/2

        print(f"\n  {'Asset':<12}{'Current':>10}{'Target':>10}{'Change':>10}")
        print(f"  {'-'*44}")
        for a in self.cfg.ASSETS:
            cur=self.weights.get(a,0); t=tgt.get(a,0); chg=t-cur
            arr="↑" if chg>.02 else "↓" if chg<-.02 else "→"
            print(f"  {a:<12}{cur:>9.1%}{t:>9.1%}{chg:>+9.1%} {arr}")

        # P&L
        dr=sum(self.weights.get(a,0)*float(returns[a].iloc[-1])
               for a in self.cfg.ASSETS if a in returns)
        gross=self.pv*dr; net=gross-c
        self.pv+=net; self.weights=tgt

        # Log
        self._log_trade(tgt,cur_prices,c,to,ml_sig,onchain)
        self._log_pnl(dr,gross,net,c)
        self._log_sig(ml_sig,onchain,cur_prices)

        print(f"\n  {'='*44}")
        print(f"  Portfolio : Rp {self.pv:>15,.0f}")
        print(f"  Return    : {self.pv/self.cfg.INITIAL_CAPITAL-1:>+10.2%}")
        print(f"  Daily P&L : Rp {net:>+15,.0f}")
        print(f"  Costs     : Rp {c:>15,.0f}")
        print(f"  Turnover  : {to:>9.1%}")

        return {"portfolio_value":self.pv,"daily_return":dr,
                "costs":c,"weights":tgt.to_dict(),"signals":ml_sig}

    def _log_trade(self,w,p,c,to,sig,oc):
        row={"timestamp":datetime.now().isoformat(),"portfolio_value":self.pv,
             "turnover":to,"costs":c,"btc_signal":sig.get("BTC-USD",.5),"fng":oc.get("fng",0)}
        for a in self.cfg.ASSETS:
            row[f"weight_{a.replace('-','_')}"]=float(w.get(a,0))
            row[f"price_{a.replace('-','_')}"]=float(p.get(a,0))
        df=pd.DataFrame([row]).set_index("timestamp")
        if self.trades_f.exists(): df=pd.concat([pd.read_csv(self.trades_f,index_col=0),df])
        df.to_csv(self.trades_f)

    def _log_pnl(self,dr,gross,net,c):
        row={"date":datetime.now().date().isoformat(),"portfolio_value":self.pv,
             "daily_return":dr,"gross_pnl":gross,"net_pnl":net,"costs":c}
        df=pd.DataFrame([row]).set_index("date")
        if self.pnl_f.exists():
            df=pd.concat([pd.read_csv(self.pnl_f,index_col=0),df])
            df=df[~df.index.duplicated(keep="last")]
        df.to_csv(self.pnl_f)

    def _log_sig(self,sig,oc,px):
        row={"date":datetime.now().date().isoformat()}
        row.update({f"ml_{k.replace('-','_')}":v for k,v in sig.items()})
        row.update({f"oc_{k}":v for k,v in oc.items()})
        row.update({f"px_{k.replace('-','_')}":v for k,v in px.items()})
        df=pd.DataFrame([row]).set_index("date")
        if self.sig_f.exists():
            df=pd.concat([pd.read_csv(self.sig_f,index_col=0),df])
            df=df[~df.index.duplicated(keep="last")]
        df.to_csv(self.sig_f)

    def metrics(self):
        empty={"days_traded":0,"total_return":0.0,"ann_return":0.0,"ann_vol":0.0,
               "sharpe":0.0,"max_drawdown":0.0,"total_costs":0.0,"ir_vs_btc":None,
               "go_live_check":{"min_days_met":False,"sharpe_met":False,
                                "max_dd_met":False,"ir_met":False,"ready_for_live":False}}
        if not self.pnl_f.exists(): return empty
        df=pd.read_csv(self.pnl_f,index_col=0,parse_dates=True)
        if len(df)<2:
            empty["days_traded"]=len(df)
            if len(df)==1: empty["total_return"]=float(df["daily_return"].iloc[0])
            return empty
        ret=df["daily_return"]; eq=(1+ret).cumprod()
        n=len(ret); ar=(eq.iloc[-1])**(252/n)-1; av=ret.std()*np.sqrt(252)
        sh=ar/av if av>0 else 0; md=(eq/eq.expanding().max()-1).min()
        ir=None
        if self.sig_f.exists():
            sdf=pd.read_csv(self.sig_f,index_col=0,parse_dates=True)
            if "px_BTC_USD" in sdf.columns:
                br=sdf["px_BTC_USD"].dropna().pct_change().fillna(0)
                exc=ret.reindex(br.index).fillna(0)-br
                if exc.std()>0: ir=float(exc.mean()/exc.std()*np.sqrt(252))
        m={"days_traded":n,"total_return":float(eq.iloc[-1]-1),"ann_return":float(ar),
           "ann_vol":float(av),"sharpe":float(sh),"max_drawdown":float(md),
           "total_costs":float(df["costs"].sum()),"ir_vs_btc":ir,
           "last_updated":datetime.now().isoformat()}
        m["go_live_check"]={
            "min_days_met":n>=self.cfg.MIN_PAPER_DAYS,
            "sharpe_met":sh>=self.cfg.TARGET_SHARPE,
            "max_dd_met":md>=self.cfg.TARGET_MAX_DD,
            "ir_met":(ir or 0)>=self.cfg.TARGET_IR,
            "ready_for_live":all([n>=self.cfg.MIN_PAPER_DAYS,sh>=self.cfg.TARGET_SHARPE,
                                  md>=self.cfg.TARGET_MAX_DD,(ir or 0)>=self.cfg.TARGET_IR])}
        with open(self.perf_f,"w") as f: json.dump(m,f,indent=2)
        return m

    def dashboard(self):
        m=self.metrics(); days=m.get("days_traded",0)
        tot=self.pv/self.cfg.INITIAL_CAPITAL-1
        print(f"\n{'='*60}\n  📊 PAPER TRADING DASHBOARD | Day {days}/90\n{'='*60}")
        print(f"\n  💰 RETURNS")
        print(f"     Total Return : {tot:>+8.2%}  (Rp {self.pv:,.0f})")
        print(f"     Ann. Return  : {m.get('ann_return',0):>+8.2%}")
        print(f"     Ann. Vol     : {m.get('ann_vol',0):>8.2%}")
        sh=m["sharpe"]; dd=m["max_drawdown"]
        print(f"\n  📐 RISK")
        print(f"     {'✅' if sh>=.8 else '🟡' if sh>0 else '⚠️ '} Sharpe : {sh:>7.3f}  (≥0.8)")
        print(f"     {'✅' if dd>=-.15 else '⚠️ '} Max DD : {dd:>7.2%}  (≥-15%)")
        if m.get("ir_vs_btc") is not None:
            ir=m["ir_vs_btc"]
            print(f"     {'✅' if ir>=.3 else '🟡' if ir>0 else '⚠️ '} IR BTC : {ir:>7.3f}  (≥0.30)")
        glc=m.get("go_live_check",{})
        print(f"\n  🚦 GO-LIVE")
        for label,met in [(f"Min {self.cfg.MIN_PAPER_DAYS}d",glc.get("min_days_met")),
                          ("Sharpe ≥0.8",glc.get("sharpe_met")),
                          ("DD ≥-15%",glc.get("max_dd_met")),
                          ("IR ≥0.3",glc.get("ir_met"))]:
            print(f"     {'✅' if met else '⏳'} {label}")
        if glc.get("ready_for_live"):
            print("\n  🎉 READY FOR LIVE! Start Rp 500k-1jt")
        else:
            print(f"\n  ⏳ {max(0,self.cfg.MIN_PAPER_DAYS-days)} hari lagi minimum")
        print(f"\n{'='*60}")

print("✅ Paper Trading Engine loaded!")
print("   Jalankan Cell 4 untuk daily update")

# ============================================================
# CELL 5
# ============================================================
# ── FIX: JSON serialization untuk numpy bool ──────────────────
import json as _json

class _SafeEncoder(_json.JSONEncoder):
    def default(self, obj):
        import numpy as np
        if isinstance(obj, (np.bool_)):     return bool(obj)
        if isinstance(obj, (np.integer)):   return int(obj)
        if isinstance(obj, (np.floating)):  return float(obj)
        if isinstance(obj, (np.ndarray)):   return obj.tolist()
        return super().default(obj)

# Monkey-patch json.dump supaya otomatis handle numpy types
_orig_dump = _json.dump
def _safe_dump(obj, fp, **kwargs):
    kwargs.setdefault("cls", _SafeEncoder)
    return _orig_dump(obj, fp, **kwargs)
_json.dump = _safe_dump

print("✅ JSON fix applied — numpy types now serializable")


# ============================================================
# MAIN — GitHub Actions entry point
# ============================================================
def run_paper_trade():
    """Single daily run for GitHub Actions."""
    print(f"\n🚀 Starting paper trade: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    
    try:
        trader = PaperTrader()
        result = trader.run()
        trader.dashboard()
        
        if result:
            m = trader.metrics()
            send_daily_alert(result, m)
            print("\n📲 Telegram alert sent! ✅")
        else:
            send_telegram("⚠️ Paper trader: no result returned today")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        try:
            send_telegram(f"🚨 Paper trader ERROR:\n{str(e)[:300]}")
        except: pass
        raise

if __name__ == "__main__":
    run_paper_trade()
