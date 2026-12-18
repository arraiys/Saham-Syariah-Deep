"""
Aplikasi Sinyal Beli Saham Syariah - JII (DES Desember 2026)
Versi Streamlit: bisa dibuka dari browser HP
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ============ KONFIGURASI HALAMAN ============
st.set_page_config(
    page_title="Sinyal JII Syariah",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============ DAFTAR JII ============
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
TOTAL_COST = FEE_BUY + FEE_SELL + TAX_SELL  # 0,40%

# ============ FUNGSI ============
@st.cache_data(ttl=3600)
def fetch_data(ticker, period="2y"):
    try:
        df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if df.empty or len(df) < 60:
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
            "pbv": info.get("priceToBook"),
            "name": info.get("longName", ticker),
        }
    except Exception:
        return {}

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

def generate_signals(df):
    df = df.copy()
    df["EMA5"] = ema(df["Close"], 5)
    df["EMA13"] = ema(df["Close"], 13)
    df["RSI14"] = rsi(df["Close"], 14)
    df["MACD"], df["MACD_sig"], df["MACD_hist"] = macd(df["Close"])
    df["Vol_MA13"] = df["Volume"].rolling(13).mean()
    df["ATR14"] = atr(df, 14)
    df["ATR_prev"] = df["ATR14"].shift(1)

    trend = df["EMA5"] > df["EMA13"]
    momentum = (df["RSI14"] < 70) & (df["MACD_hist"] > 0)
    volume = df["Volume"] > (1.5 * df["Vol_MA13"])
    vola = df["ATR14"] > df["ATR_prev"]

    votes = trend.astype(int) + momentum.astype(int) + volume.astype(int) + vola.astype(int)
    df["Votes"] = votes
    df["Signal"] = "HOLD"
    df.loc[votes >= 3, "Signal"] = "BUY"
    df.loc[votes <= 1, "Signal"] = "SELL"
    df["StopLoss"] = df["Close"] - 2 * df["ATR14"]
    df["Target"] = df["Close"] + 4 * df["ATR14"]
    return df

def backtest(df, initial_capital=100_000_000):
    capital = initial_capital
    position = 0
    entry_price = 0
    entry_capital = 0
    trades = []
    equity = []
    days_in_market = 0

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        if position > 0:
            days_in_market += 1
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

    bh_return = (df["Close"].iloc[-1] - df["Close"].iloc[0]) / df["Close"].iloc[0] - TOTAL_COST
    wins = sum(1 for t in trades if t["net_pnl"] > 0)
    win_rate = wins / len(trades) if trades else 0
    eq = pd.Series(equity, index=df.index[1:])
    peak = eq.cummax()
    max_dd = ((eq - peak) / peak).min()
    rets = eq.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0

    return {
        "total_return": (capital - initial_capital) / initial_capital,
        "bh_return": bh_return,
        "excess_return": (capital - initial_capital) / initial_capital - bh_return,
        "num_trades": len(trades),
        "win_rate": win_rate,
        "max_drawdown": max_dd,
        "exposure": days_in_market / len(df),
        "sharpe": sharpe,
        "equity": eq,
    }

def fundamental_pass(ticker, roe_min=0.10, der_max=150, per_max=20):
    f = fetch_fundamental(ticker)
    roe, der, per = f.get("roe"), f.get("der"), f.get("per")
    if roe is None or der is None or per is None:
        return False, f
    if roe < roe_min or der > der_max or per <= 0 or per > per_max:
        return False, f
    return True, f

# ============ UI ============
st.title("📈 Sinyal Beli Saham Syariah - JII")
st.caption("Sumber daftar: DES Desember 2026 (KEP-31/PM.01/2026) · Periode JII Des 2026–Mei 2027")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    period = st.selectbox("Periode data", ["1y", "2y", "5y"], index=1)
    roe_min = st.slider("ROE minimum (%)", 0, 30, 10) / 100
    der_max = st.slider("DER maksimum (%)", 50, 300, 150)
    per_max = st.slider("PER maksimum", 5, 40, 20)
    run_btn = st.button("🚀 Jalankan Analisis", type="primary", use_container_width=True)

st.info(
    "Aplikasi ini menghasilkan **sinyal referensi** berdasarkan parameter teknikal & fundamental standar. "
    "Bukan jaminan keuntungan. Backtest ≠ prediksi. Selalu lakukan riset sendiri."
)

if run_btn:
    results = []
    progress = st.progress(0, text="Menganalisis saham JII...")
    status = st.empty()

    for i, ticker in enumerate(JII_TICKERS, 1):
        status.text(f"[{i}/{len(JII_TICKERS)}] {ticker}")
        passed, fund = fundamental_pass(ticker, roe_min, der_max, per_max)
        if not passed:
            progress.progress(i / len(JII_TICKERS))
            continue

        df = fetch_data(ticker, period)
        if df is None:
            progress.progress(i / len(JII_TICKERS))
            continue

        df = generate_signals(df)
        last = df.iloc[-1]
        bt = backtest(df)

        results.append({
            "Ticker": ticker.replace(".JK", ""),
            "Nama": fund.get("name", ticker),
            "Sinyal": last["Signal"],
            "Votes": int(last["Votes"]),
            "Close": round(last["Close"], 0),
            "StopLoss": round(last["StopLoss"], 0),
            "Target": round(last["Target"], 0),
            "ROE": round(fund["roe"] * 100, 1) if fund.get("roe") else None,
            "DER": round(fund["der"], 1) if fund.get("der") else None,
            "PER": round(fund["per"], 1) if fund.get("per") else None,
            "Return%": round(bt["total_return"] * 100, 1),
            "B&H%": round(bt["bh_return"] * 100, 1),
            "Excess%": round(bt["excess_return"] * 100, 1),
            "Trades": bt["num_trades"],
            "WinRate%": round(bt["win_rate"] * 100, 1),
            "MaxDD%": round(bt["max_drawdown"] * 100, 1),
            "Sharpe": round(bt["sharpe"], 2),
            "_equity": bt["equity"],
        })
        progress.progress(i / len(JII_TICKERS))

    progress.empty()
    status.empty()

    if not results:
        st.warning("Tidak ada saham yang lolos filter fundamental. Coba longgarkan slider.")
    else:
        df_res = pd.DataFrame(results)

        # ============ METRIK AGREGAT ============
        n = len(df_res)
        beat = (df_res["Excess%"] > 0).sum()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Saham lolos filter", n)
        c2.metric("Rata-rata return strategi", f"{df_res['Return%'].mean():+.1f}%")
        c3.metric("Rata-rata Buy&Hold", f"{df_res['B&H%'].mean():+.1f}%")
        c4.metric("Mengalahkan B&H", f"{beat}/{n}")

        # ============ TABEL SINYAL BUY ============
        st.subheader("🟢 Sinyal BUY")
        df_buy = df_res[df_res["Sinyal"] == "BUY"].sort_values(
            ["Votes", "Sharpe"], ascending=False
        )
        if df_buy.empty:
            st.info("Tidak ada sinyal BUY saat ini.")
        else:
            cols = ["Ticker", "Nama", "Votes", "Close", "StopLoss", "Target",
                    "ROE", "PER", "WinRate%", "Return%", "Excess%", "Sharpe"]
            st.dataframe(df_buy[cols], use_container_width=True, hide_index=True)

        # ============ TABEL SEMUA ============
        st.subheader("📊 Semua Saham Lolos Filter")
        st.dataframe(
            df_res.drop(columns=["_equity"]).sort_values("Votes", ascending=False),
            use_container_width=True, hide_index=True
        )

        # ============ GRAFIK EQUITY ============
        st.subheader("📈 Equity Curve (saham terpilih)")
        pilihan = st.selectbox(
            "Pilih saham untuk melihat equity curve",
            df_res["Ticker"].tolist()
        )
        row = df_res[df_res["Ticker"] == pilihan].iloc[0]
        eq = row["_equity"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq.values, mode="lines", name="Strategi",
            line=dict(color="#2E86AB", width=2)
        ))
        fig.update_layout(
            height=350, margin=dict(l=0, r=0, t=30, b=0),
            yaxis_title="Modal (Rp)", xaxis_title=None,
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)

        # ============ DOWNLOAD ============
        csv = df_res.drop(columns=["_equity"]).to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV", csv, "jii_signals.csv", "text/csv",
            use_container_width=True
        )

st.divider()
st.caption(
    "⚠️ Disclaimer: Aplikasi ini hanya alat bantu analisis. Bukan rekomendasi investasi. "
    "Keputusan investasi sepenuhnya tanggung jawab pengguna. "
    "Data dari Yahoo Finance (delay 15 menit, bukan real-time)."
)