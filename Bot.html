"""
Scalping bot (spot, long-only) using ccxt.

- Scans the most liquid USDT pairs on the exchange
- Signal: EMA9/EMA21 cross-up + RSI filter + volume check on 1m candles
- Every trade has a stop-loss and take-profit (ATR based)
- Daily loss limit, max open positions, fee-aware sizing
- PAPER mode by default (no real orders). Set MODE=live only after testing.

IMPORTANT: No bot can guarantee profit or avoid losses. Test in paper mode
for weeks, then go live with a very small amount you can afford to lose.

Setup:
    pip install ccxt pandas
    export EXCHANGE=binance
    export API_KEY=...       # create with TRADE permission only, NO withdrawal
    export API_SECRET=...
    export MODE=paper        # paper | live
    python scalper_bot.py
"""
import os
import time
import logging
import ccxt
import pandas as pd

# ------------------------- CONFIG -------------------------
EXCHANGE_ID = os.getenv("EXCHANGE", "binance")
API_KEY = os.getenv("API_KEY", "")
API_SECRET = os.getenv("API_SECRET", "")
MODE = os.getenv("MODE", "paper").lower()          # paper | live

QUOTE = "USDT"
TOP_N_PAIRS = 30            # scan the N most liquid pairs
TIMEFRAME = "1m"
MAX_OPEN_POSITIONS = 3
RISK_PER_TRADE = 0.01       # risk 1% of balance per trade
MAX_POSITION_PCT = 0.25     # never put more than 25% of balance in one trade
ATR_SL_MULT = 1.0           # stop-loss distance = 1.0 x ATR
ATR_TP_MULT = 1.5           # take-profit distance = 1.5 x ATR
MAX_HOLD_SECONDS = 15 * 60  # close stale trades after 15 minutes
DAILY_LOSS_LIMIT = 0.03     # stop trading for the day at -3%
FEE_RATE = 0.001            # 0.1% per side (used for paper mode)
MIN_VOLUME_RATIO = 1.5      # current volume vs 20-candle average
LOOP_SLEEP = 10             # seconds between scans
PAPER_START_BALANCE = 1000.0
# ----------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("scalper")


def make_exchange():
    cls = getattr(ccxt, EXCHANGE_ID)
    params = {"enableRateLimit": True}
    if MODE == "live":
        if not API_KEY or not API_SECRET:
            raise SystemExit("Live mode needs API_KEY and API_SECRET env vars.")
        params.update({"apiKey": API_KEY, "secret": API_SECRET})
    return cls(params)


# ----------------------- indicators -----------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def get_candles(ex, symbol, limit=100):
    raw = ex.fetch_ohlcv(symbol, TIMEFRAME, limit=limit)
    return pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])


def signal(df):
    """Return (should_buy, atr_value) using the last CLOSED candle."""
    if len(df) < 40:
        return False, 0.0
    df = df.copy()
    df["ema_fast"] = ema(df["close"], 9)
    df["ema_slow"] = ema(df["close"], 21)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["vol_avg"] = df["volume"].rolling(20).mean()

    prev, last = df.iloc[-3], df.iloc[-2]   # -1 is the unfinished candle
    crossed_up = prev["ema_fast"] <= prev["ema_slow"] and last["ema_fast"] > last["ema_slow"]
    rsi_ok = 45 < last["rsi"] < 70
    vol_ok = last["volume"] > MIN_VOLUME_RATIO * last["vol_avg"]
    # skip if ATR is too small to beat fees (need TP move > 2x round-trip fees)
    move_ok = (ATR_TP_MULT * last["atr"]) / last["close"] > FEE_RATE * 2 * 1.5
    return bool(crossed_up and rsi_ok and vol_ok and move_ok), float(last["atr"])


# ----------------------- bot -----------------------
class Bot:
    def __init__(self):
        self.ex = make_exchange()
        self.ex.load_markets()
        self.positions = {}   # symbol -> dict(entry, qty, sl, tp, t)
        self.paper_balance = PAPER_START_BALANCE
        self.day = time.strftime("%Y-%m-%d")
        self.day_start_equity = self.equity()
        self.halted = False

    # ---- account ----
    def free_quote(self):
        if MODE == "paper":
            return self.paper_balance
        return float(self.ex.fetch_balance()["free"].get(QUOTE, 0))

    def equity(self):
        eq = self.free_quote()
        for s, p in getattr(self, "positions", {}).items():
            eq += p["qty"] * self.last_price(s)
        return eq

    def last_price(self, symbol):
        return float(self.ex.fetch_ticker(symbol)["last"])

    # ---- universe ----
    def pairs(self):
        tickers = self.ex.fetch_tickers()
        rows = []
        for sym, t in tickers.items():
            m = self.ex.markets.get(sym)
            if not m or not m.get("spot") or not m.get("active"):
                continue
            if m["quote"] != QUOTE:
                continue
            if any(x in sym for x in ("UP/", "DOWN/", "BULL/", "BEAR/")):
                continue
            rows.append((sym, t.get("quoteVolume") or 0))
        rows.sort(key=lambda r: r[1], reverse=True)
        return [r[0] for r in rows[:TOP_N_PAIRS]]

    # ---- orders ----
    def open_position(self, symbol, atr_val):
        price = self.last_price(symbol)
        sl = price - ATR_SL_MULT * atr_val
        tp = price + ATR_TP_MULT * atr_val
        equity = self.equity()
        risk_amount = equity * RISK_PER_TRADE
        qty = risk_amount / (price - sl)
        qty = min(qty, equity * MAX_POSITION_PCT / price)
        qty = float(self.ex.amount_to_precision(symbol, qty))
        cost = qty * price
        min_cost = (self.ex.markets[symbol].get("limits", {}).get("cost", {}) or {}).get("min") or 5
        if qty <= 0 or cost < min_cost or cost > self.free_quote():
            return
        if MODE == "paper":
            self.paper_balance -= cost * (1 + FEE_RATE)
        else:
            order = self.ex.create_market_buy_order(symbol, qty)
            price = order.get("average") or price
            qty = order.get("filled") or qty
        self.positions[symbol] = dict(entry=price, qty=qty, sl=sl, tp=tp, t=time.time())
        log.info(f"[{MODE}] BUY {symbol} qty={qty} @ {price:.6f} SL={sl:.6f} TP={tp:.6f}")

    def close_position(self, symbol, reason):
        p = self.positions.pop(symbol)
        price = self.last_price(symbol)
        if MODE == "paper":
            self.paper_balance += p["qty"] * price * (1 - FEE_RATE)
        else:
            order = self.ex.create_market_sell_order(symbol, p["qty"])
            price = order.get("average") or price
        pnl_pct = (price / p["entry"] - 1) * 100
        log.info(f"[{MODE}] SELL {symbol} @ {price:.6f} ({reason}) PnL {pnl_pct:+.2f}%")

    def manage_positions(self):
        for symbol in list(self.positions):
            p = self.positions[symbol]
            price = self.last_price(symbol)
            if price <= p["sl"]:
                self.close_position(symbol, "stop-loss")
            elif price >= p["tp"]:
                self.close_position(symbol, "take-profit")
            elif time.time() - p["t"] > MAX_HOLD_SECONDS:
                self.close_position(symbol, "time-exit")

    # ---- risk ----
    def check_daily_limit(self):
        today = time.strftime("%Y-%m-%d")
        if today != self.day:
            self.day, self.day_start_equity, self.halted = today, self.equity(), False
        if self.equity() < self.day_start_equity * (1 - DAILY_LOSS_LIMIT):
            if not self.halted:
                log.warning("Daily loss limit hit. No new trades today.")
            self.halted = True

    # ---- main loop ----
    def run(self):
        log.info(f"Starting in {MODE.upper()} mode on {EXCHANGE_ID}")
        while True:
            try:
                self.check_daily_limit()
                self.manage_positions()
                if not self.halted and len(self.positions) < MAX_OPEN_POSITIONS:
                    for symbol in self.pairs():
                        if symbol in self.positions:
                            continue
                        if len(self.positions) >= MAX_OPEN_POSITIONS:
                            break
                        buy, a = signal(get_candles(self.ex, symbol))
                        if buy:
                            self.open_position(symbol, a)
                log.info(f"Equity: {self.equity():.2f} {QUOTE} | open: {list(self.positions)}")
            except ccxt.BaseError as e:
                log.warning(f"Exchange error: {e}")
            except KeyboardInterrupt:
                log.info("Stopping. Closing open positions...")
                for s in list(self.positions):
                    self.close_position(s, "shutdown")
                break
            time.sleep(LOOP_SLEEP)


if __name__ == "__main__":
    Bot().run()
