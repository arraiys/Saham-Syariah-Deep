"""
Aplikasi Sinyal Saham Syariah JII - Streamlit v5
+ time.sleep antar ticker
+ tampilkan semua saham (termasuk yang gagal filter / no data)
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import warnings
import time
import random
from curl_cffi import requests as curl_requests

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


# ============ DATA ============
def make_session():
    return curl_requests.Session(impersonate="chrome")


def safe_history(ticker, period="5y", retries=3):
    for attempt in range(retries):
        try:
            session = make_session()
            df = yf.Ticker(ticker, session=session).history(period=period, auto_adjust=True)
            if not df.empty and len(df) >= 60:
                return df
        except Exception:
            pass
        time.sleep(2 * (attempt + 1) + random.uniform(0, 1))
    return None


def safe_info(ticker, retries=3):
    for attempt in range(retries):
        try:
            session = make_session()
            info = yf.Ticker(ticker, session=session).info
            if info and ("symbol" in info or "shortName" in info or "longName" in info):
                return info
        except Exception:
            pass
        time.sleep(2 * (attempt + 1) + random.uniform(0, 1))
    return {}


@st.cache_data(ttl=3600)
def fetch_data(ticker, period="5y"):
    df = safe_history(ticker, period)
    if df is None:
        return None
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = df.index.tz_localize(None)
    return df


@st.cache_data(ttl=3600)
def fetch_fundamental(ticker):
    info = safe_info(ticker)
    return {
        "roe": info.get("returnOnEquity"),
        "der": info.get("debtToEquity"),
        "per": info.get("trailingPE"),
        "name": info.get("longName") or info.get("shortName") or ticker,
    }


@st.cache_data(ttl=3600)
def fetch_jii_index(period="5y"):
    for tkr in ["^JII", "JII.JK", "^JKSE"]:
        df = safe_history(tkr, period)
        if df is not None:
            d = df[["Close"]].copy()
            d.index = d.index.tz_localize(None)
            return d, tkr
    return None, None


# ============ INDIKATOR ============
def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()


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


@st.cache_data(ttl=3600)
def load_all_data(period="5y"):
    """Ambil data semua saham JII + jeda antar ticker untuk menghindari rate limit."""
    data = {}
    failed = []
    for i, ticker in enumerate(JII_TICKERS, 1):
        df = fetch_data(ticker, period)
        if df is not None:
            data[ticker] = add_features(df)
        else:
            failed.append(ticker)
        time.sleep(0.5)  # jeda 0,5 detik antar ticker
    return data, failed


# ============ SINYAL ============
def generate_signals(df, ema_fast=5, ema_slow=13, rsi_max=70, vol_mult=1.5, min_votes=3):
    df = df.copy()
    df["EMA_F"] = ema(df["Close"], ema_fast)
    df["EMA_S"] = ema(df["Close"], ema_slow)
    trend = df["EMA_F"] > df["EMA_S"]
    momentum = (df["RSI14"] < rsi_max) & (df["MACD_hist"] > 0)
    volume = df["Volume"] > (vol_mult * df["Vol_MA13"])
    vola = df["ATR14"] > df["ATR_prev"]
    votes = trend.astype(int) + momentum.astype(int) + volume.astype(int) + vola.astype(int)
    df["Votes"] = votes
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


def check_fundamental(fund, roe_min, der_max, per_max):
    """Kembalikan (status, alasan)."""
    roe, der, per = fund.get("roe"), fund.get("der"), fund.get("per")
    if roe is None or der is None or per is None:
        return "NO_DATA", "Data fundamental tidak lengkap"
    if roe < roe_min:
        return "GAGAL", f"ROE {roe*100:.1f}% < {roe_min*100:.0f}%"
    if der > der_max:
        return "GAGAL", f"DER {der:.0f}% > {der_max:.0f}%"
    if per <= 0 or per > per_max:
        return "GAGAL", f"PER {per:.1f} > {per_max}"
    return "LOLOS", "OK"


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
    start, end = pd.Timestamp(all_dates[0]), pd.Timestamp(all_dates[-1])
    windows = []
    cur = start
    while True:
        tr_end = cur + pd.DateOffset(months=train_months)
        te_end = tr_end + pd.DateOffset(months=test_months)
        if te_end > end + pd.Timedelta(days=5):
            break
        windows.append((cur, tr_end, te_end))
        cur = tr_end

    oos_results = []
    for w_idx, (tr_start, tr_end, te_end) in enumerate(windows, 1):
        best_params, best_score = None, -np.inf
        for params in param_grid:
            scores = []
            for ticker, df in data_dict.items():
                tr_df = df[(df.index >= tr_start) & (df.index < tr_end)]
                if len(tr_df) < 60:
                    continue
                tr_df = generate_signals(tr_df, *params)
                scores.append(backtest_single(tr_df)["sharpe"])
            if scores:
                m = np.mean(scores)
                if m > best_score:
                    best_score, best_params = m, params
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
            o = pd.DataFrame(oos_returns)
            oos_results.append({
                "Window": w_idx,
                "Test Start": tr_end.date(),
                "Test End": te_end.date(),
                "Best Params": str(best_params),
                "OOS Return%": round(o["return"].mean() * 100, 1),
                "OOS Sharpe": round(o["sharpe"].mean(), 2),
                "OOS WinRate%": round(o["win_rate"].mean() * 100, 1),
                "OOS Trades": int(o["trades"].mean()),
            })
    return pd.DataFrame(oos_results)


# ============ PORTOFOLIO ============
def run_portfolio(data_dict, start_date, end_date, max_positions=5):
    prepared = {}
    for ticker, df in data_dict.items():
        d = df[(df.index >= start_date) & (df.index <= end_date)].copy()
        if len(d) < 60:
            continue
        prepared[ticker] = generate_signals(d)
    if not prepared:
        return None

    all_dates = sorted(set().union(*[set(d.index) for d in prepared.values()]))
    initial_capital = 100_000_000
    capital = initial_capital
    positions, equity_curve, trade_log = {}, [], []

    for date in all_dates:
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

        if len(positions) < max_positions:
            for ticker, d in prepared.items():
                if ticker in positions or date not in d.index:
                    continue
                idx = d.index.get_loc(date)
                if idx == 0 or d.iloc[idx - 1]["Signal"] != "BUY":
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

        mtm = capital
        for ticker, pos in positions.items():
            d = prepared.get(ticker)
            if d is not None and date in d.index:
                mtm += pos["entry_cap"] * (d.loc[date, "Close"] / pos["entry_price"])
        equity_curve.append({"date": date, "equity": mtm, "n_pos": len(positions)})

    eq_df = pd.DataFrame(equity_curve).set_index("date")
    eq = eq_df["equity"]

    jii_df, jii_tkr = fetch_jii_index("5y")
    benchmark_name = "Buy&Hold JII (equal-weight)"
    benchmark_bh = np.mean([
        (d["Close"].iloc[-1] - d["Close"].iloc[0]) / d["Close"].iloc[0]
        for d in prepared.values() if len(d) >= 2
    ])
    benchmark_series = None

    if jii_df is not None:
        j = jii_df[(jii_df.index >= start_date) & (jii_df.index <= end_date)].copy()
        if len(j) >= 2:
            j["Return"] = j["Close"] / j["Close"].iloc[0] - 1
            benchmark_bh = j["Return"].iloc[-1]
            benchmark_name = f"Indeks {jii_tkr}"
            benchmark_series = eq.iloc[0] * (1 + j["Return"])
            benchmark_series.index = j.index

    total_ret = (eq.iloc[-1] - initial_capital) / initial_capital
    rets = eq.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0
    peak = eq.cummax()
    max_dd = ((eq - peak) / peak).min()

    return {
        "equity": eq,
        "n_pos": eq_df["n_pos"],
        "total_return": total_ret,
        "benchmark_bh": benchmark_bh,
        "benchmark_name": benchmark_name,
        "benchmark_series": benchmark_series,
        "excess_return": total_ret - benchmark_bh,
        "num_trades": len(trade_log),
        "win_rate": sum(1 for t in trade_log if t["PnL%"] > 0) / len(trade_log) if trade_log else 0,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "trade_log": pd.DataFrame(trade_log),
    }


# ============ CARD VIEW ============
def render_signal_cards(df, show_status=False):
    for _, row in df.iterrows():
        with st.container(border=True):
            st.markdown(f"### {row['Ticker']} — {row['Nama']}")
            badge = "🟢" if row["Sinyal"] == "BUY" else ("🔴" if row["Sinyal"] == "SELL" else "⚪")
            st.markdown(f"**Sinyal: {badge} {row['Sinyal']}** · Votes {int(row.get('Votes', 0))}/4")
            if show_status:
                st.caption(f"Status filter: **{row['StatusFilter']}** — {row['Alasan']}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Harga", f"Rp {row['Close']:,.0f}" if row["Close"] else "-")
            c2.metric("Stop Loss", f"Rp {row['SL']:,.0f}" if row["SL"] else "-")
            c3.metric("Target", f"Rp {row['Target']:,.0f}" if row["Target"] else "-")
            c4, c5 = st.columns(2)
            c4.metric("Return backtest", f"{row['Return%']:+.1f}%" if row["Return%"] is not None else "-")
            c5.metric("Win rate", f"{row['WinRate%']:.1f}%" if row["WinRate%"] is not None else "-")
            st.caption(
                f"ROE {row['ROE']}% · PER {row['PER']} · "
                f"Sharpe {row['Sharpe']} · MaxDD {row['MaxDD%']}%"
            )


# ============ UI ============
st.title("📈 Sinyal Saham Syariah JII")
st.caption("DES Desember 2026 · Periode JII Des 2026–Mei 2027 · Biaya transaksi 0,40%/trade")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    tampilan = st.radio("Tampilan", ["Kartu (HP)", "Tabel (Desktop)"], index=0)
    roe_min = st.slider("ROE min (%)", 0, 30, 10) / 100
    der_max = st.slider("DER max (%)", 50, 300, 150)
    per_max = st.slider("PER max", 5, 40, 20)
    max_pos = st.slider("Maks posisi portofolio", 3, 10, 5)
    st.divider()
    st.caption("Data Yahoo Finance, delay 15 menit. Cache 1 jam.")

tab1, tab2, tab3 = st.tabs(["🟢 Sinyal Harian", "🔁 Walk-Forward", "💼 Portofolio"])

with tab1:
    st.subheader("Sinyal Beli Terkini")
    run1 = st.button("🚀 Jalankan Sinyal Harian", type="primary", key="run1")
    if run1:
        data_all, failed = load_all_data("2y")

        results_lolos = []
        results_gagal = []

        prog = st.progress(0, text="Analisis...")
        for i, (ticker, df) in enumerate(data_all.items(), 1):
            fund = fetch_fundamental(ticker)
            status, alasan = check_fundamental(fund, roe_min, der_max, per_max)

            d = generate_signals(df)
            last = d.iloc[-1]
            bt = backtest_single(d)

            row = {
                "Ticker": ticker.replace(".JK", ""),
                "Nama": fund.get("name", ticker),
                "Sinyal": last["Signal"],
                "Votes": int(last["Votes"]),
                "Close": last["Close"],
                "SL": last["StopLoss"],
                "Target": last["Target"],
                "ROE": round(fund["roe"] * 100, 1) if fund.get("roe") else 0,
                "DER": round(fund["der"], 0) if fund.get("der") else 0,
                "PER": round(fund["per"], 1) if fund.get("per") else 0,
                "Return%": round(bt["total_return"] * 100, 1),
                "WinRate%": round(bt["win_rate"] * 100, 1),
                "MaxDD%": round(bt["max_drawdown"] * 100, 1),
                "Sharpe": round(bt["sharpe"], 2),
                "StatusFilter": status,
                "Alasan": alasan,
            }
            if status == "LOLOS":
                results_lolos.append(row)
            else:
                results_gagal.append(row)
            prog.progress(i / max(len(data_all), 1))
        prog.empty()

        # Saham yang gagal fetch data
        for t in failed:
            results_gagal.append({
                "Ticker": t.replace(".JK", ""), "Nama": t,
                "Sinyal": "-", "Votes": 0, "Close": None, "SL": None, "Target": None,
                "ROE": 0, "DER": 0, "PER": 0,
                "Return%": None, "WinRate%": None, "MaxDD%": None, "Sharpe": "-",
                "StatusFilter": "NO DATA", "Alasan": "Gagal fetch data (401/timeout)",
            })

        if not results_lolos and not results_gagal:
            st.warning("Tidak ada data saham yang berhasil diambil.")
        else:
            df_lolos = pd.DataFrame(results_lolos) if results_lolos else pd.DataFrame()
            df_gagal = pd.DataFrame(results_gagal) if results_gagal else pd.DataFrame()

            st.markdown(f"### 🟢 Sinyal BUY (lolos filter: {len(df_lolos)} saham)")
            if df_lolos.empty:
                st.info("Tidak ada saham yang lolos filter fundamental.")
            else:
                df_buy = df_lolos[df_lolos["Sinyal"] == "BUY"].sort_values("Sharpe", ascending=False)
                if df_buy.empty:
                    st.info("Tidak ada sinyal BUY saat ini di antara saham yang lolos filter.")
                elif tampilan == "Kartu (HP)":
                    render_signal_cards(df_buy)
                else:
                    cols = ["Ticker", "Nama", "Votes", "Close", "SL", "Target",
                            "ROE", "PER", "Return%", "WinRate%", "Sharpe"]
                    st.dataframe(df_buy[cols], width="stretch", hide_index=True)

                st.markdown("### 📊 Semua Saham Lolos Filter")
                if tampilan == "Kartu (HP)":
                    render_signal_cards(df_lolos.sort_values("Votes", ascending=False))
                else:
                    st.dataframe(df_lolos.sort_values("Votes", ascending=False),
                                 width="stretch", hide_index=True)

            if not df_gagal.empty:
                with st.expander(f"❌ Saham Tidak Lolos Filter / No Data ({len(df_gagal)} saham)"):
                    st.caption("Saham ini tidak masuk karena fundamental tidak memenuhi threshold, "
                               "data tidak lengkap, atau gagal fetch data.")
                    if tampilan == "Kartu (HP)":
                        render_signal_cards(df_gagal.sort_values("Ticker"), show_status=True)
                    else:
                        cols = ["Ticker", "Nama", "Sinyal", "ROE", "DER", "PER",
                                "StatusFilter", "Alasan"]
                        st.dataframe(df_gagal[cols], width="stretch", hide_index=True)

with tab2:
    st.subheader("Walk-Forward Validation")
    train_m = st.number_input("Train (bulan)", 6, 24, 12, key="train_m")
    test_m = st.number_input("Test (bulan)", 1, 6, 3, key="test_m")
    run2 = st.button("🔁 Jalankan Walk-Forward", type="primary", key="run2")
    if run2:
        with st.spinner("Mengambil data 5 tahun..."):
            data_wf, _ = load_all_data("5y")
        if len(data_wf) < 5:
            st.error("Data tidak cukup.")
        else:
            with st.spinner("Menjalankan walk-forward..."):
                wf = run_walk_forward(data_wf, train_m, test_m)
            if wf.empty:
                st.warning("Tidak ada window yang bisa diuji.")
            else:
                st.dataframe(wf, width="stretch", hide_index=True)
                c1, c2 = st.columns(2)
                c1.metric("OOS mean return", f"{wf['OOS Return%'].mean():+.1f}%")
                c2.metric("OOS mean Sharpe", f"{wf['OOS Sharpe'].mean():.2f}")
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=wf["Window"].astype(str), y=wf["OOS Return%"],
                    marker_color=["#2E86AB" if v > 0 else "#D64545" for v in wf["OOS Return%"]]
                ))
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0),
                                  yaxis_title="Return OOS (%)")
                st.plotly_chart(fig, width="stretch")
                st.download_button("⬇️ Download CSV",
                                   wf.to_csv(index=False).encode("utf-8"),
                                   "walk_forward.csv", "text/csv")

with tab3:
    st.subheader("Backtest Portofolio")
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
            data_pf, _ = load_all_data("5y")
        with st.spinner("Menjalankan backtest portofolio..."):
            pf = run_portfolio(data_pf, start, end, max_positions=max_pos)
        if pf is None:
            st.error("Data tidak cukup.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Return portofolio", f"{pf['total_return']*100:+.1f}%")
            c2.metric("Benchmark", f"{pf['benchmark_bh']*100:+.1f}%")
            c3.metric("Excess return", f"{pf['excess_return']*100:+.1f}%")
            c4.metric("Max drawdown", f"{pf['max_drawdown']*100:.1f}%")
            c5, c6, c7 = st.columns(3)
            c5.metric("Jumlah trade", pf["num_trades"])
            c6.metric("Win rate", f"{pf['win_rate']*100:.1f}%")
            c7.metric("Sharpe", f"{pf['sharpe']:.2f}")
            st.caption(f"Benchmark: {pf['benchmark_name']}")

            st.markdown("### 📈 Equity Curve")
            eq = pf["equity"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines",
                                     name="Portofolio", line=dict(color="#2E86AB", width=2)))
            if pf["benchmark_series"] is not None:
                fig.add_trace(go.Scatter(x=pf["benchmark_series"].index,
                                         y=pf["benchmark_series"].values, mode="lines",
                                         name=pf["benchmark_name"],
                                         line=dict(color="#999", width=1.5, dash="dash")))
            else:
                bh_line = eq.iloc[0] * (1 + np.linspace(0, pf["benchmark_bh"], len(eq)))
                fig.add_trace(go.Scatter(x=eq.index, y=bh_line, mode="lines",
                                         name=pf["benchmark_name"],
                                         line=dict(color="#999", width=1.5, dash="dash")))
            fig.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0),
                              yaxis_title="Modal (Rp)", hovermode="x unified")
            st.plotly_chart(fig, width="stretch")

            st.markdown("### 📉 Jumlah Posisi Aktif")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=pf["n_pos"].index, y=pf["n_pos"].values,
                                      mode="lines", fill="tozeroy", line=dict(color="#2E86AB")))
            fig2.update_layout(height=200, margin=dict(l=0, r=0, t=20, b=0), yaxis_title="Posisi")
            st.plotly_chart(fig2, width="stretch")

            if not pf["trade_log"].empty:
                st.markdown("### 📋 Log Trade")
                st.dataframe(pf["trade_log"], width="stretch", hide_index=True)
                st.download_button("⬇️ Download Log Trade",
                                   pf["trade_log"].to_csv(index=False).encode("utf-8"),
                                   "portfolio_trades.csv", "text/csv")

st.divider()
st.caption("⚠️ Alat bantu analisis, bukan rekomendasi investasi. Backtest ≠ prediksi.")
