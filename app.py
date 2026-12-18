"""
Aplikasi Sinyal Saham Syariah JII - Streamlit v3
Fitur: Sinyal Harian + Walk-Forward Validation + Backtest Portofolio
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from itertools import product
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Sinyal JII Syariah",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

JII_TICKERS = [
    "AADI.JK", "ADMR.JK", "ADRO.JK", "AMMN.JK", "ANTM.JK",
    "ARCI.JK", "BKSL.JK", "BRMS.JK", "BUMI.JK", "CPIN.JK",
    "DEWA.JK", "ENRG.JK", "EXCL.JK", "ICBP.JK", "INCO.JK",
    "INDF.JK", "INKP.JK", "JPFA.JK", "KLBF.JK", "MBMA.JK",
    "MDKA.JK", "PGAS.JK", "PTBA.JK", "RAJA.JK", "TINS.JK",
    "TLKM.JK", "TPIA.JK", "UNTR.JK", "UNVR.JK", "WIFI.JK",
]

FEE_BUY = 0.0015
FEE_SELL = 0.0015
TAX_SELL = 0.001
TOTAL_COST = FEE_BUY + FEE_SELL + TAX_SELL

# ============ CACHE & DATA ============
@st.cache_data(ttl=3600)
def fetch_data(ticker, period="5y"):
    try:
        df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if df.empty or len(df) < 100:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = df.index.tz_localize(None)
        return df
    except Exception:
        return None

@st.cache_data(ttl=3600)
def fetch_fundamental(ticker):
    try:
        info = yf.Ticker(ticker).info
        return {
            "roe": info.get("returnOnEquity"),
            "der": info.get("debtToEquity"),
            "per": info.get("trailingPE"),
            "name": info.get("longName", ticker),
        }
    except Exception:
        return {}

@st.cache_data(ttl=3600)
def load_all_data(period="5y"):
    """Fetch semua saham JII + fitur. Cache 1 jam."""
    data = {}
    for ticker in JII_TICKERS:
        df = fetch_data(ticker, period)
        if df is not None:
            data[ticker] = add_features(df)
    return data

# ============ INDIKATOR ============
def ema(s, span): return s.ewm(span=span, adjust=False).mean()

def rsi(s, period=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(period).mean()
    l = (-d.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + g / l.replace(0, np.nan)))

def macd(s, fast=12, slow=26, sig=9):
    m = ema(s, fast) - ema(s, slow)
    sl = ema(m, sig)
    return m, sl, m - sl

def atr(df, period=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def add_features(df):
    df = df.copy()
    df["EMA5"] = ema(df["Close"], 5)
    df["EMA13"] = ema(df["Close"], 13)
    df["RSI14"] = rsi(df["Close"], 14)
    df["MACD"], df["MACD_sig"], df["MACD_hist"] = macd(df["Close"])
    df["Vol_MA13"] = df["Volume"].rolling(13).mean()
    df["ATR14"] = atr(df, 14)
    df["ATR_prev"] = df["ATR14"].shift(1)
    return df

# ============ SINYAL BERPARAMETER ============
def generate_signals(df, ema_fast=5, ema_slow=13, rsi_max=70, vol_mult=1.5, min_votes=3):
    df = df.copy()
    df["EMA_F"] = ema(df["Close"], ema_fast)
    df["EMA_S"] = ema(df["Close"], ema_slow)
    trend = df["EMA_F"] > df["EMA_S"]
    momentum = (df["RSI14"] < rsi_max) & (df["MACD_hist"] > 0)
    volume = df["Volume"] > (vol_mult * df["Vol_MA13"])
    vola = df["ATR14"] > df["ATR_prev"]
    votes = trend.astype(int) + momentum.astype(int) + volume.astype(int) + vola.astype(int)
    df["Signal"] = "HOLD"
    df.loc[votes >= min_votes, "Signal"] = "BUY"
    df.loc[votes <= 1, "Signal"] = "SELL"
    df["StopLoss"] = df["Close"] - 2 * df["ATR14"]
    df["Target"] = df["Close"] + 4 * df["ATR14"]
    return df

def backtest_single(df, initial_capital=100_000_000):
    capital = initial_capital
    position = 0
    entry_price = 0
    entry_capital = 0
    trades = []
    equity = []

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        if position > 0:
            stop = entry_price - 2 * prev["ATR14"]
            target = entry_price + 4 * prev["ATR14"]
            exit_price = None
            if row["Low"] <= stop:
                exit_price = stop
            elif row["High"] >= target:
                exit_price = target
            if exit_price is not None:
                gross = (exit_price - entry_price) / entry_price
                net = gross - TOTAL_COST
                capital = entry_capital * (1 + net)
                trades.append({"net_pnl": net})
                position = 0

        if position == 0 and prev["Signal"] == "BUY":
            position = 1
            entry_price = row["Close"]
            entry_capital = capital
        equity.append(capital)

    eq = pd.Series(equity, index=df.index[1:])
    peak = eq.cummax()
    max_dd = ((eq - peak) / peak).min()
    rets = eq.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0
    return {
        "total_return": (capital - initial_capital) / initial_capital,
        "num_trades": len(trades),
        "win_rate": sum(1 for t in trades if t["net_pnl"] > 0) / len(trades) if trades else 0,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "equity": eq,
    }

# ============ WALK-FORWARD ============
def run_walk_forward(data_dict, train_months=12, test_months=3):
    param_grid = [
        (5, 13, 70, 1.5, 3),
        (5, 20, 70, 1.5, 3),
        (8, 20, 70, 1.5, 3),
        (10, 26, 70, 1.5, 3),
        (5, 13, 65, 1.5, 3),
        (5, 13, 75, 1.5, 3),
        (5, 13, 70, 1.2, 3),
        (5, 13, 70, 2.0, 3),
        (5, 13, 70, 1.5, 2),
    ]

    all_dates = sorted(set().union(*[set(df.index) for df in data_dict.values()]))
    start = pd.Timestamp(all_dates[0])
    end = pd.Timestamp(all_dates[-1])

    windows = []
    cur = start
    while True:
        train_end = cur + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)
        if test_end > end + pd.Timedelta(days=5):
            break
        windows.append((cur, train_end, test_end))
        cur = train_end

    oos_results = []
    for w_idx, (tr_start, tr_end, te_end) in enumerate(windows, 1):
        best_params = None
        best_score = -np.inf
        for params in param_grid:
            scores = []
            for ticker, df in data_dict.items():
                tr_df = df[(df.index >= tr_start) & (df.index < tr_end)]
                if len(tr_df) < 60:
                    continue
                tr_df = generate_signals(tr_df, *params)
                bt = backtest_single(tr_df)
                scores.append(bt["sharpe"])
            if scores:
                m = np.mean(scores)
                if m > best_score:
                    best_score = m
                    best_params = params

        if best_params is None:
            continue

        oos_returns = []
        for ticker, df in data_dict.items():
            te_df = df[(df.index >= tr_end) & (df.index < te_end)]
            if len(te_df) < 20:
                continue
            te_df = generate_signals(te_df, *best_params)
            bt = backtest_single(te_df)
            oos_returns.append({
                "return": bt["total_return"],
                "sharpe": bt["sharpe"],
                "win_rate": bt["win_rate"],
                "trades": bt["num_trades"],
            })

        if oos_returns:
            oos_df = pd.DataFrame(oos_returns)
            oos_results.append({
                "Window": w_idx,
                "Test Start": tr_end.date(),
                "Test End": te_end.date(),
                "Best Params": str(best_params),
                "OOS Return%": round(oos_df["return"].mean() * 100, 1),
                "OOS Sharpe": round(oos_df["sharpe"].mean(), 2),
                "OOS WinRate%": round(oos_df["win_rate"].mean() * 100, 1),
                "OOS Trades": int(oos_df["trades"].mean()),
            })

    return pd.DataFrame(oos_results)

# ============ PORTOFOLIO ============
def run_portfolio(data_dict, start_date, end_date, max_positions=5):
    prepared = {}
    for ticker, df in data_dict.items():
        d = df[(df.index >= start_date) & (df.index <= end_date)].copy()
        if len(d) < 60:
            continue
        d = generate_signals(d)
        prepared[ticker] = d

    if not prepared:
        return None

    all_dates = sorted(set().union(*[set(d.index) for d in prepared.values()]))
    initial_capital = 100_000_000
    capital = initial_capital
    positions = {}
    equity_curve = []
    trade_log = []

    for date in all_dates:
        # Exit
        for ticker in list(positions.keys()):
            d = prepared.get(ticker)
            if d is None or date not in d.index:
                continue
            row = d.loc[date]
            pos = positions[ticker]
            exit_price = None
            if row["Low"] <= pos["stop"]:
                exit_price = pos["stop"]
            elif row["High"] >= pos["target"]:
                exit_price = pos["target"]
            if exit_price is None:
                continue
            gross = (exit_price - pos["entry_price"]) / pos["entry_price"]
            net = gross - TOTAL_COST
            pnl = pos["entry_cap"] * net
            capital += pos["entry_cap"] + pnl
            trade_log.append({
                "Ticker": ticker.replace(".JK", ""),
                "Entry Date": pos["entry_date"].date(),
                "Exit Date": date.date(),
                "Entry": round(pos["entry_price"], 0),
                "Exit": round(exit_price, 0),
                "PnL%": round(net * 100, 1),
            })
            del positions[ticker]

        # Entry
        if len(positions) < max_positions:
            for ticker, d in prepared.items():
                if ticker in positions:
                    continue
                if date not in d.index:
                    continue
                idx = d.index.get_loc(date)
                if idx == 0:
                    continue
                if d.iloc[idx - 1]["Signal"] != "BUY":
                    continue
                alloc = initial_capital / max_positions
                if capital < alloc:
                    continue
                row = d.loc[date]
                positions[ticker] = {
                    "entry_price": row["Close"],
                    "entry_cap": alloc,
                    "stop": row["Close"] - 2 * row["ATR14"],
                    "target": row["Close"] + 4 * row["ATR14"],
                    "entry_date": date,
                }
                capital -= alloc
                if len(positions) >= max_positions:
                    break

        # MtM
        mtm = capital
        for ticker, pos in positions.items():
            d = prepared.get(ticker)
            if d is not None and date in d.index:
                mtm += pos["entry_cap"] * (d.loc[date, "Close"] / pos["entry_price"])
        equity_curve.append({"date": date, "equity": mtm, "n_pos": len(positions)})

    eq_df = pd.DataFrame(equity_curve).set_index("date")
    eq = eq_df["equity"]

    # Benchmark
    bh = []
    for ticker, d in prepared.items():
        if len(d) >= 2:
            bh.append((d["Close"].iloc[-1] - d["Close"].iloc[0]) / d["Close"].iloc[0])
    bh_mean = np.mean(bh) if bh else 0

    total_ret = (eq.iloc[-1] - initial_capital) / initial_capital
    rets = eq.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0
    peak = eq.cummax()
    max_dd = ((eq - peak) / peak).min()

    return {
        "equity": eq,
        "n_pos": eq_df["n_pos"],
        "total_return": total_ret,
        "benchmark_bh": bh_mean,
        "excess_return": total_ret - bh_mean,
        "num_trades": len(trade_log),
        "win_rate": sum(1 for t in trade_log if t["PnL%"] > 0) / len(trade_log) if trade_log else 0,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "trade_log": pd.DataFrame(trade_log),
    }

# ============ UI ============
st.title("📈 Sinyal Saham Syariah JII")
st.caption("DES Desember 2026 · Periode JII Des 2026–Mei 2027 · Biaya transaksi 0,40%/trade")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    roe_min = st.slider("ROE min (%)", 0, 30, 10) / 100
    der_max = st.slider("DER max (%)", 50, 300, 150)
    per_max = st.slider("PER max", 5, 40, 20)
    max_pos = st.slider("Maks posisi portofolio", 3, 10, 5)
    st.divider()
    st.caption("Data dari Yahoo Finance (delay 15 menit). Cache 1 jam.")

tab1, tab2, tab3 = st.tabs(["🟢 Sinyal Harian", "🔁 Walk-Forward", "💼 Portofolio"])

# ============ TAB 1: SINYAL HARIAN ============
with tab1:
    st.subheader("Sinyal Beli Terkini + Backtest per Saham")
    run1 = st.button("🚀 Jalankan Sinyal Harian", type="primary", key="run1")

    if run1:
        data_all = load_all_data("2y")
        results = []
        prog = st.progress(0, text="Analisis...")
        for i, (ticker, df) in enumerate(data_all.items(), 1):
            passed, fund = fundamental_pass(ticker, roe_min, der_max, per_max)
            if not passed:
                prog.progress(i / len(data_all))
                continue
            d = generate_signals(df)
            last = d.iloc[-1]
            bt = backtest_single(d)
            results.append({
                "Ticker": ticker.replace(".JK", ""),
                "Nama": fund.get("name", ticker),
                "Sinyal": last["Signal"],
                "Votes": int(last["Votes"]) if "Votes" in last else None,
                "Close": round(last["Close"], 0),
                "SL": round(last["StopLoss"], 0),
                "Target": round(last["Target"], 0),
                "ROE": round(fund["roe"] * 100, 1) if fund.get("roe") else None,
                "PER": round(fund["per"], 1) if fund.get("per") else None,
                "Return%": round(bt["total_return"] * 100, 1),
                "WinRate%": round(bt["win_rate"] * 100, 1),
                "MaxDD%": round(bt["max_drawdown"] * 100, 1),
                "Sharpe": round(bt["sharpe"], 2),
            })
            prog.progress(i / len(data_all))
        prog.empty()
        if results:
            df_res = pd.DataFrame(results)
            df_buy = df_res[df_res["Sinyal"] == "BUY"].sort_values("Sharpe", ascending=False)
            st.markdown("### 🟢 Sinyal BUY")
            if df_buy.empty:
                st.info("Tidak ada sinyal BUY saat ini.")
            else:
                st.dataframe(df_buy, use_container_width=True, hide_index=True)
            st.markdown("### 📊 Semua Saham Lolos Filter")
            st.dataframe(df_res.sort_values("Votes", ascending=False).drop(columns=["Votes"]),
                         use_container_width=True, hide_index=True)
        else:
            st.warning("Tidak ada saham lolos filter fundamental.")

def fundamental_pass(ticker, roe_min, der_max, per_max):
    f = fetch_fundamental(ticker)
    roe, der, per = f.get("roe"), f.get("der"), f.get("per")
    if roe is None or der is None or per is None:
        return False, f
    if roe < roe_min or der > der_max or per <= 0 or per > per_max:
        return False, f
    return True, f

# ============ TAB 2: WALK-FORWARD ============
with tab2:
    st.subheader("Walk-Forward Validation")
    st.caption("Optimasi parameter di data train, uji di data test, geser per window. "
               "Yang dilaporkan adalah performa out-of-sample.")
    train_m = st.number_input("Train (bulan)", 6, 24, 12, key="train_m")
    test_m = st.number_input("Test (bulan)", 1, 6, 3, key="test_m")
    run2 = st.button("🔁 Jalankan Walk-Forward", type="primary", key="run2")

    if run2:
        with st.spinner("Mengambil data 5 tahun untuk 30 saham... (1-3 menit)"):
            data_wf = load_all_data("5y")
        if len(data_wf) < 5:
            st.error("Data tidak cukup.")
        else:
            with st.spinner(f"Menjalankan walk-forward {train_m}m train / {test_m}m test..."):
                wf = run_walk_forward(data_wf, train_m, test_m)
            if wf.empty:
                st.warning("Tidak ada window yang bisa diuji. Coba kurangi train/test bulan.")
            else:
                st.dataframe(wf, use_container_width=True, hide_index=True)
                c1, c2 = st.columns(2)
                c1.metric("OOS mean return", f"{wf['OOS Return%'].mean():+.1f}%")
                c2.metric("OOS mean Sharpe", f"{wf['OOS Sharpe'].mean():.2f}")

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=wf["Window"].astype(str),
                    y=wf["OOS Return%"],
                    name="OOS Return%",
                    marker_color=["#2E86AB" if v > 0 else "#D64545" for v in wf["OOS Return%"]]
                ))
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0),
                                  yaxis_title="Return OOS (%)", xaxis_title="Window")
                st.plotly_chart(fig, use_container_width=True)

                csv = wf.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download CSV", csv, "walk_forward.csv", "text/csv")

# ============ TAB 3: PORTOFOLIO ============
with tab3:
    st.subheader("Backtest Portofolio")
    st.caption(f"Equal-weight, maks {max_pos} posisi, stop loss ATR 2x, target ATR 4x, "
               f"biaya {TOTAL_COST*100:.2f}%/trade.")
    periode = st.selectbox("Periode backtest", ["6 bulan", "1 tahun", "2 tahun"], index=1, key="pf_periode")
    run3 = st.button("💼 Jalankan Backtest Portofolio", type="primary", key="run3")

    if run3:
        end = pd.Timestamp.today()
        if periode == "6 bulan":
            start = end - pd.DateOffset(months=6)
        elif periode == "1 tahun":
            start = end - pd.DateOffset(years=1)
        else:
            start = end - pd.DateOffset(years=2)

        with st.spinner("Mengambil data 5 tahun..."):
            data_pf = load_all_data("5y")
        with st.spinner("Menjalankan backtest portofolio..."):
            pf = run_portfolio(data_pf, start, end, max_positions=max_pos)

        if pf is None:
            st.error("Data tidak cukup untuk periode ini.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Return portofolio", f"{pf['total_return']*100:+.1f}%")
            c2.metric("Benchmark B&H JII", f"{pf['benchmark_bh']*100:+.1f}%")
            c3.metric("Excess return", f"{pf['excess_return']*100:+.1f}%")
            c4.metric("Max drawdown", f"{pf['max_drawdown']*100:.1f}%")

            c5, c6, c7 = st.columns(3)
            c5.metric("Jumlah trade", pf["num_trades"])
            c6.metric("Win rate", f"{pf['win_rate']*100:.1f}%")
            c7.metric("Sharpe", f"{pf['sharpe']:.2f}")

            st.markdown("### 📈 Equity Curve")
            eq = pf["equity"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=eq.index, y=eq.values, mode="lines", name="Portofolio",
                line=dict(color="#2E86AB", width=2)
            ))
            # Benchmark line
            bh_eq = eq.iloc[0] * (1 + np.linspace(0, pf["benchmark_bh"], len(eq)))
            fig.add_trace(go.Scatter(
                x=eq.index, y=bh_eq, mode="lines", name="Buy&Hold JII",
                line=dict(color="#999", width=1.5, dash="dash")
            ))
            fig.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0),
                              yaxis_title="Modal (Rp)", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### 📉 Jumlah Posisi Aktif")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=pf["n_pos"].index, y=pf["n_pos"].values,
                mode="lines", fill="tozeroy", line=dict(color="#2E86AB")
            ))
            fig2.update_layout(height=200, margin=dict(l=0, r=0, t=20, b=0),
                               yaxis_title="Posisi")
            st.plotly_chart(fig2, use_container_width=True)

            if not pf["trade_log"].empty:
                st.markdown("### 📋 Log Trade")
                st.dataframe(pf["trade_log"], use_container_width=True, hide_index=True)
                csv = pf["trade_log"].to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download Log Trade", csv, "portfolio_trades.csv", "text/csv")

st.divider()
st.caption(
    "⚠️ Alat bantu analisis, bukan rekomendasi investasi. Backtest ≠ prediksi. "
    "Data Yahoo Finance delay 15 menit."
)
