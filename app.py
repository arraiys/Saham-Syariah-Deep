"""
Aplikasi Sinyal Saham Syariah JII - Streamlit v6
Optimalisasi kualitas sinyal untuk trading harian (swing)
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


def sma(s, window):
    return s.rolling(window).mean()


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
    df["SMA200"] = sma(df["Close"], 200)
    df["RSI14"] = rsi(df["Close"], 14)
    df["MACD"], df["MACD_sig"], df["MACD_hist"] = macd(df["Close"])
    df["Vol_MA13"] = df["Volume"].rolling(13).mean()
    df["Vol_MA20"] = df["Volume"].rolling(20).mean()
    df["ATR14"] = atr(df, 14)
    df["ATR_prev"] = df["ATR14"].shift(1)
    return df


@st.cache_data(ttl=3600)
def load_all_data(period="5y"):
    data = {}
    failed = []
    for ticker in JII_TICKERS:
        df = fetch_data(ticker, period)
        if df is not None:
            data[ticker] = add_features(df)
        else:
            failed.append(ticker)
        time.sleep(0.5)
    return data, failed


# ============ SINYAL ============
def generate_signals(df, ema_fast=5, ema_slow=13, rsi_max=70,
                     vol_mult=1.5, min_votes=3, target_mult=6, stop_mult=2):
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
    df["StopLoss"] = df["Close"] - stop_mult * df["ATR14"]
    df["Target"] = df["Close"] + target_mult * df["ATR14"]
    return df


def backtest_single(df, initial_capital=100_000_000, stop_mult=2, target_mult=6):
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
            stop = entry_price - stop_mult * prev["ATR14"]
            target = entry_price + target_mult * prev["ATR14"]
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


def evaluate_signal_quality(last_close, last_sma200, avg_turnover,
                            bt_sharpe, bt_winrate, likuid_min):
    issues = []
    if pd.isna(last_sma200):
        issues.append("MA200 tidak tersedia")
    elif last_close <= last_sma200:
        issues.append(f"Harga {last_close:,.0f} di bawah MA200 {last_sma200:,.0f}")

    if avg_turnover < likuid_min:
        issues.append(f"Likuiditas Rp {avg_turnover/1e9:.2f} M < {likuid_min/1e9:.1f} M")

    if bt_sharpe <= 0:
        issues.append(f"Sharpe backtest {bt_sharpe:.2f} <= 0")
    if bt_winrate < 0.40:
        issues.append(f"Win rate {bt_winrate*100:.1f}% < 40%")

    if not issues:
        label = "KUAT"
    elif len(issues) == 1:
        label = "LEMAH"
    else:
        label = "TIDAK LAYAK"

    score = bt_sharpe * 2 + bt_winrate * 2 - abs(bt_winrate - 0.5)
    if label != "KUAT":
        score -= 5
    return label, "; ".join(issues) if issues else "Semua kriteria terpenuhi", round(score, 2)


# ============ WALK-FORWARD ============
def run_walk_forward(data_dict, train_months=12, test_months=3):
    param_grid = [
        (5, 13, 70, 1.5, 3, 6, 2),
        (5, 20, 70, 1.5, 3, 6, 2),
        (8, 20, 70, 1.5, 3, 6, 2),
        (10, 26, 70, 1.5, 3, 6, 2),
        (5, 13, 65, 1.5, 3, 6, 2),
        (5, 13, 75, 1.5, 3, 6, 2),
        (5, 13, 70, 1.2, 3, 6, 2),
        (5, 13, 70, 2.0, 3, 6, 2),
        (5, 13, 70, 1.5, 2, 6, 2),
        (5, 13, 70, 1.5, 3, 4, 2),
        (5, 13, 70, 1.5, 3, 6, 1.5),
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
                scores.append(backtest_single(
                    tr_df, stop_mult=params[-1], target_mult=params[-2]
                )["sharpe"])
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
            bt = backtest_single(te_df, stop_mult=best_params[-1],
                                 target_mult=best_params[-2])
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
def run_portfolio(data_dict, start_date, end_date, max_positions=5,
                  target_mult=6, stop_mult=2):
    prepared = {}
    for ticker, df in data_dict.items():
        d = df[(df.index >= start_date) & (df.index <= end_date)].copy()
        if len(d) < 60:
            continue
        prepared[ticker] = generate_signals(d, target_mult=target_mult, stop_mult=stop_mult)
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
                    "stop": row["Close"] - stop_mult * row["ATR14"],
                    "target": row["Close"] + target_mult * row["ATR14"],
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
            q_badge = "✅" if row.get("Kualitas") == "KUAT" else (
                "⚠️" if row.get("Kualitas") == "LEMAH" else "❌"
            )
            st.markdown(
                f"**Sinyal: {badge} {row['Sinyal']}** · Votes {int(row.get('Votes', 0))}/4 · "
                f"**Kualitas: {q_badge} {row.get('Kualitas', '-')}**"
            )
            if show_status:
                st.caption(f"Status filter: **{row['StatusFilter']}** — {row['Alasan']}")
            if row.get("KualitasAlasan"):
                st.caption(f"Alasan kualitas: {row['KualitasAlasan']}")

            c1, c2, c3 = st.columns(3)
            c1.metric("Harga", f"Rp {row['Close']:,.0f}" if row["Close"] else "-")
            c2.metric("Stop Loss", f"Rp {row['SL']:,.0f}" if row["SL"] else "-")
            c3.metric("Target", f"Rp {row['Target']:,.0f}" if row["Target"] else "-")
            c4, c5 = st.columns(2)
            c4.metric("Return backtest", f"{row['Return%']:+.1f}%" if row["Return%"] is not None else "-")
            c5.metric("Win rate", f"{row['WinRate%']:.1f}%" if row["WinRate%"] is not None else "-")
            st.caption(
                f"ROE {row['ROE']}% · PER {row['PER']} · Sharpe {row['Sharpe']} · "
                f"MaxDD {row['MaxDD%']}% · Skor {row.get('Skor', '-')}"
            )


# ============ UI ============
st.title("📈 Sinyal Saham Syariah JII")
st.caption("DES Desember 2026 · Periode JII Des 2026–Mei 2027 · Trading harian (swing), bukan scalping")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    tampilan = st.radio("Tampilan", ["Kartu (HP)", "Tabel (Desktop)"], index=0)
    st.markdown("**Fundamental**")
    roe_min = st.slider("ROE min (%)", 0, 30, 10) / 100
    der_max = st.slider("DER max (%)", 50, 300, 150)
    per_max = st.slider("PER max", 5, 40, 20)

    st.markdown("**Kualitas sinyal**")
    likuid_min_juta = st.slider("Min likuiditas (Rp juta/hari)", 100, 50000, 5000, step=100)
    likuid_min = likuid_min_juta * 1_000_000
    min_sharpe_bt = st.slider("Min Sharpe backtest", -1.0, 2.0, 0.0, 0.1)
    min_winrate_bt = st.slider("Min win rate backtest (%)", 0, 70, 40) / 100

    st.markdown("**Manajemen trade**")
    target_mult = st.select_slider("Target (xATR)", options=[4, 5, 6, 8], value=6)
    stop_mult = st.select_slider("Stop (xATR)", options=[1.5, 2.0, 2.5, 3.0], value=2.0)
    max_pos = st.slider("Maks posisi portofolio", 3, 10, 5)
    st.divider()
    st.caption("Data Yahoo Finance, delay 15 menit. Cache 1 jam.")

tab1, tab2, tab3 = st.tabs(["🟢 Sinyal Harian", "🔁 Walk-Forward", "💼 Portofolio"])

# ---------- TAB 1 ----------
with tab1:
    st.subheader("Sinyal Beli Terkini")
    run1 = st.button("🚀 Jalankan Sinyal Harian", type="primary", key="run1")
    if run1:
        data_all, failed = load_all_data("2y")
        results_lolos, results_gagal = [], []

        prog = st.progress(0, text="Analisis...")
        for i, (ticker, df) in enumerate(data_all.items(), 1):
            fund = fetch_fundamental(ticker)
            status, alasan = check_fundamental(fund, roe_min, der_max, per_max)

            d = generate_signals(df, target_mult=target_mult, stop_mult=stop_mult)
            last = d.iloc[-1]
            bt = backtest_single(d, stop_mult=stop_mult, target_mult=target_mult)

            recent = d.tail(20)
            avg_turnover = float((recent["Volume"] * recent["Close"]).mean())

            kualitas, kualitas_alasan, skor = evaluate_signal_quality(
                last["Close"], last["SMA200"], avg_turnover,
                bt["sharpe"], bt["win_rate"], likuid_min
            )
            if bt["sharpe"] < min_sharpe_bt:
                kualitas = "TIDAK LAYAK"
            if bt["win_rate"] < min_winrate_bt:
                kualitas = "TIDAK LAYAK"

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
                "LikuiditasM": round(avg_turnover / 1e9, 2),
                "MA200": round(last["SMA200"], 0) if not pd.isna(last["SMA200"]) else None,
                "Kualitas": kualitas,
                "KualitasAlasan": kualitas_alasan,
                "Skor": skor,
                "StatusFilter": status,
                "Alasan": alasan,
            }
            if status == "LOLOS":
                results_lolos.append(row)
            else:
                results_gagal.append(row)
            prog.progress(i / max(len(data_all), 1))
        prog.empty()

        for t in failed:
            results_gagal.append({
                "Ticker": t.replace(".JK", ""), "Nama": t,
                "Sinyal": "-", "Votes": 0, "Close": None, "SL": None, "Target": None,
                "ROE": 0, "DER": 0, "PER": 0,
                "Return%": None, "WinRate%": None, "MaxDD%": None, "Sharpe": "-",
                "LikuiditasM": 0, "MA200": None, "Kualitas": "TIDAK LAYAK",
                "KualitasAlasan": "Gagal fetch data", "Skor": -99,
                "StatusFilter": "NO DATA", "Alasan": "Gagal fetch data (401/timeout)",
            })

        if not results_lolos and not results_gagal:
            st.warning("Tidak ada data saham yang berhasil diambil.")
        else:
            df_lolos = pd.DataFrame(results_lolos) if results_lolos else pd.DataFrame()
            df_gagal = pd.DataFrame(results_gagal) if results_gagal else pd.DataFrame()

            if not df_lolos.empty:
                df_buy_all = df_lolos[df_lolos["Sinyal"] == "BUY"]
                df_buy_kuat = df_buy_all[df_buy_all["Kualitas"] == "KUAT"]
                df_buy_lemah = df_buy_all[df_buy_all["Kualitas"] == "LEMAH"]
                c1, c2, c3 = st.columns(3)
                c1.metric("Sinyal BUY total", len(df_buy_all))
                c2.metric("Layak dieksekusi (KUAT)", len(df_buy_kuat))
                c3.metric("Lemah (perlu dicek)", len(df_buy_lemah))

            st.markdown("### 🟢 Sinyal BUY — Layak Eksekusi")
            if df_lolos.empty:
                st.info("Tidak ada saham yang lolos filter fundamental.")
            else:
                df_buy_kuat = df_lolos[
                    (df_lolos["Sinyal"] == "BUY") & (df_lolos["Kualitas"] == "KUAT")
                ].sort_values("Skor", ascending=False)

                if df_buy_kuat.empty:
                    st.info("Tidak ada sinyal BUY yang memenuhi semua kriteria kualitas.")
                elif tampilan == "Kartu (HP)":
                    render_signal_cards(df_buy_kuat)
                else:
                    cols = ["Ticker", "Nama", "Votes", "Close", "SL", "Target",
                            "ROE", "PER", "Return%", "WinRate%", "Sharpe",
                            "LikuiditasM", "Skor"]
                    st.dataframe(df_buy_kuat[cols], width="stretch", hide_index=True)

                df_buy_lemah = df_lolos[
                    (df_lolos["Sinyal"] == "BUY") & (df_lolos["Kualitas"] == "LEMAH")
                ].sort_values("Skor", ascending=False)
                if not df_buy_lemah.empty:
                    with st.expander(f"⚠️ Sinyal BUY LEMAH ({len(df_buy_lemah)} saham)"):
                        if tampilan == "Kartu (HP)":
                            render_signal_cards(df_buy_lemah)
                        else:
                            cols = ["Ticker", "Nama", "Votes", "Close", "KualitasAlasan",
                                    "Return%", "WinRate%", "Sharpe", "Skor"]
                            st.dataframe(df_buy_lemah[cols], width="stretch", hide_index=True)

                st.markdown("### 📊 Semua Saham Lolos Filter")
                if tampilan == "Kartu (HP)":
                    render_signal_cards(df_lolos.sort_values("Skor", ascending=False))
                else:
                    cols = ["Ticker", "Nama", "Sinyal", "Votes", "Close", "SL", "Target",
                            "ROE", "DER", "PER", "Return%", "WinRate%", "MaxDD%",
                            "Sharpe", "LikuiditasM", "MA200", "Kualitas", "Skor"]
                    st.dataframe(df_lolos.sort_values("Skor", ascending=False)[cols],
                                 width="stretch", hide_index=True)

            if not df_gagal.empty:
                with st.expander(f"❌ Saham Tidak Lolos Filter / No Data ({len(df_gagal)} saham)"):
                    if tampilan == "Kartu (HP)":
                        render_signal_cards(df_gagal.sort_values("Ticker"), show_status=True)
                    else:
                        cols = ["Ticker", "Nama", "Sinyal", "ROE", "DER", "PER",
                                "StatusFilter", "Alasan"]
                        st.dataframe(df_gagal[cols], width="stretch", hide_index=True)

# ---------- TAB 2 ----------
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
                fig.add_trace(go
