import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import warnings, time, random
from curl_cffi import requests as curl_requests
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Sinyal JII Syariah", page_icon="📈", layout="wide")

JII = ["AADI.JK","ADMR.JK","ADRO.JK","AMMN.JK","ANTM.JK","ARCI.JK","BKSL.JK","BRMS.JK","BUMI.JK","CPIN.JK","DEWA.JK","ENRG.JK","EXCL.JK","ICBP.JK","INCO.JK","INDF.JK","INKP.JK","JPFA.JK","KLBF.JK","MBMA.JK","MDKA.JK","PGAS.JK","PTBA.JK","RAJA.JK","TINS.JK","TLKM.JK","TPIA.JK","UNTR.JK","UNVR.JK","WIFI.JK"]
COST = 0.0015 + 0.0015 + 0.001

def sess(): return curl_requests.Session(impersonate="chrome")

def safe_hist(t, p="5y", retries=2):
    for i in range(retries):
        try:
            df = yf.Ticker(t, session=sess()).history(period=p, auto_adjust=True)
            if not df.empty and len(df) >= 60: return df
        except Exception: pass
        time.sleep(1 + random.uniform(0, 1))
    return None

def safe_info(t, retries=2):
    for i in range(retries):
        try:
            info = yf.Ticker(t, session=sess()).info
            if info and ("symbol" in info or "longName" in info): return info
        except Exception: pass
        time.sleep(1 + random.uniform(0, 1))
    return {}

@st.cache_data(ttl=3600)
def fetch_data(t, p="5y"):
    df = safe_hist(t, p)
    if df is None: return None
    df = df[["Open","High","Low","Close","Volume"]].copy()
    df.index = df.index.tz_localize(None)
    return df

@st.cache_data(ttl=3600)
def fetch_fund(t):
    i = safe_info(t)
    return {"roe":i.get("returnOnEquity"),"der":i.get("debtToEquity"),"per":i.get("trailingPE"),"name":i.get("longName") or i.get("shortName") or t}

@st.cache_data(ttl=3600)
def fetch_jii(p="5y"):
    for tkr in ["^JII","JII.JK","^JKSE"]:
        df = safe_hist(tkr, p)
        if df is not None:
            d = df[["Close"]].copy(); d.index = d.index.tz_localize(None); return d, tkr
    return None, None

def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(s, n=14):
    d = s.diff(); g = d.clip(lower=0).rolling(n).mean(); l = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100/(1 + g/l.replace(0,np.nan))
def atr(df, n=14):
    h,l,c = df["High"],df["Low"],df["Close"]
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    return tr.rolling(n).mean()

def add_feat(df):
    df = df.copy()
    df["EMA5"] = ema(df["Close"],5); df["EMA13"] = ema(df["Close"],13)
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["RSI14"] = rsi(df["Close"]); df["MACD_hist"] = ema(df["Close"],12)-ema(df["Close"],26)-ema(ema(df["Close"],12)-ema(df["Close"],26),9)
    df["Vol_MA13"] = df["Volume"].rolling(13).mean()
    df["ATR14"] = atr(df); df["ATR_prev"] = df["ATR14"].shift(1)
    return df

@st.cache_data(ttl=3600)
def load_all(p="2y"):
    data, failed = {}, []
    for t in JII:
        df = fetch_data(t, p)
        if df is not None: data[t] = add_feat(df)
        else: failed.append(t)
        time.sleep(0.2)
    return data, failed

def gen_signal(df, ef=5, es=13, rsi_max=70, vm=1.5, mv=3, tm=6, sm=2):
    df = df.copy()
    t = ema(df["Close"],ef) > ema(df["Close"],es)
    m = (df["RSI14"] < rsi_max) & (df["MACD_hist"] > 0)
    v = df["Volume"] > vm * df["Vol_MA13"]
    a = df["ATR14"] > df["ATR_prev"]
    votes = t.astype(int)+m.astype(int)+v.astype(int)+a.astype(int)
    df["Votes"] = votes; df["Signal"] = "HOLD"
    df.loc[votes >= mv, "Signal"] = "BUY"; df.loc[votes <= 1, "Signal"] = "SELL"
    df["StopLoss"] = df["Close"] - sm*df["ATR14"]; df["Target"] = df["Close"] + tm*df["ATR14"]
    return df

def bt_single(df, cap0=1e8, sm=2, tm=6):
    cap, pos, ep, ecap, trades, eq = cap0, 0, 0, 0, [], []
    for i in range(1, len(df)):
        r, p = df.iloc[i], df.iloc[i-1]
        if pos > 0:
            stop, tgt = ep - sm*p["ATR14"], ep + tm*p["ATR14"]
            ex = stop if r["Low"] <= stop else (tgt if r["High"] >= tgt else None)
            if ex is not None:
                net = (ex-ep)/ep - COST; cap = ecap*(1+net); trades.append(net); pos = 0
        if pos == 0 and p["Signal"] == "BUY": pos, ep, ecap = 1, r["Close"], cap
        eq.append(cap)
    eq = pd.Series(eq, index=df.index[1:]); peak = eq.cummax()
    rets = eq.pct_change().dropna()
    return {"total_return":(cap-cap0)/cap0,"num_trades":len(trades),"win_rate":sum(1 for t in trades if t>0)/len(trades) if trades else 0,"max_drawdown":((eq-peak)/peak).min(),"sharpe":(rets.mean()/rets.std()*np.sqrt(252)) if rets.std()>0 else 0,"equity":eq}

def check_fund(f, roe_min, der_max, per_max):
    roe,der,per = f.get("roe"),f.get("der"),f.get("per")
    if None in (roe,der,per): return "NO_DATA","Data tidak lengkap"
    if roe < roe_min: return "GAGAL",f"ROE {roe*100:.1f}% < {roe_min*100:.0f}%"
    if der > der_max: return "GAGAL",f"DER {der:.0f}% > {der_max:.0f}%"
    if per <= 0 or per > per_max: return "GAGAL",f"PER {per:.1f} > {per_max}"
    return "LOLOS","OK"

def eval_quality(close, sma200, turn, sharpe, wr, lik_min):
    iss = []
    if pd.isna(sma200): iss.append("MA200 N/A")
    elif close <= sma200: iss.append(f"Harga < MA200")
    if turn < lik_min: iss.append(f"Likuiditas Rp {turn/1e9:.2f}M < {lik_min/1e9:.1f}M")
    if sharpe <= 0: iss.append(f"Sharpe {sharpe:.2f} <= 0")
    if wr < 0.40: iss.append(f"WR {wr*100:.0f}% < 40%")
    lab = "KUAT" if not iss else ("LEMAH" if len(iss)==1 else "TIDAK LAYAK")
    sc = sharpe*2 + wr*2 - abs(wr-0.5) - (5 if lab != "KUAT" else 0)
    return lab, "; ".join(iss) if iss else "OK", round(sc,2)

def walk_fwd(data, trm=12, tem=3):
    grid = [(5,13,70,1.5,3,6,2),(5,20,70,1.5,3,6,2),(8,20,70,1.5,3,6,2),(10,26,70,1.5,3,6,2),(5,13,65,1.5,3,6,2),(5,13,75,1.5,3,6,2),(5,13,70,1.2,3,6,2),(5,13,70,2.0,3,6,2),(5,13,70,1.5,2,6,2),(5,13,70,1.5,3,4,2),(5,13,70,1.5,3,6,1.5)]
    all_d = sorted(set().union(*[set(d.index) for d in data.values()]))
    start, end = pd.Timestamp(all_d[0]), pd.Timestamp(all_d[-1])
    wins, cur = [], start
    while True:
        tre = cur + pd.DateOffset(months=trm); tee = tre + pd.DateOffset(months=tem)
        if tee > end + pd.Timedelta(days=5): break
        wins.append((cur,tre,tee)); cur = tre
    res = []
    for wi,(a,b,c) in enumerate(wins,1):
        bp, bs = None, -1e9
        for p in grid:
            scs = []
            for t,df in data.items():
                d = df[(df.index>=a)&(df.index<b)]
                if len(d) < 60: continue
                scs.append(bt_single(gen_signal(d,*p), sm=p[-1], tm=p[-2])["sharpe"])
            if scs and np.mean(scs) > bs: bs, bp = np.mean(scs), p
        if bp is None: continue
        oos = []
        for t,df in data.items():
            d = df[(df.index>=b)&(df.index<c)]
            if len(d) < 20: continue
            r = bt_single(gen_signal(d,*bp), sm=bp[-1], tm=bp[-2])
            oos.append({"ret":r["total_return"],"sh":r["sharpe"],"wr":r["win_rate"],"tr":r["num_trades"]})
        if oos:
            o = pd.DataFrame(oos)
            res.append({"Window":wi,"Test Start":b.date(),"Test End":c.date(),"Best Params":str(bp),"OOS Return%":round(o["ret"].mean()*100,1),"OOS Sharpe":round(o["sh"].mean(),2),"OOS WinRate%":round(o["wr"].mean()*100,1),"OOS Trades":int(o["tr"].mean())})
    return pd.DataFrame(res)

def portfolio(data, start, end, maxpos=5, tm=6, sm=2):
    prep = {t: gen_signal(df[(df.index>=start)&(df.index<=end)], tm=tm, sm=sm) for t,df in data.items() if len(df[(df.index>=start)&(df.index<=end)]) >= 60}
    if not prep: return None
    all_d = sorted(set().union(*[set(d.index) for d in prep.values()]))
    cap0, cap = 1e8, 1e8; pos, eqc, logs = {}, [], []
    for dt in all_d:
        for t in list(pos.keys()):
            d = prep.get(t)
            if d is None or dt not in d.index: continue
            r, p = d.loc[dt], pos[t]
            ex = p["stop"] if r["Low"] <= p["stop"] else (p["target"] if r["High"] >= p["target"] else None)
            if ex is not None:
                net = (ex-p["entry"])/p["entry"] - COST
                cap += p["alloc"]*(1+net)
                logs.append({"Ticker":t.replace(".JK",""),"Entry Date":p["edate"].date(),"Exit Date":dt.date(),"Entry":round(p["entry"],0),"Exit":round(ex,0),"PnL%":round(net*100,1)})
                del pos[t]
        if len(pos) < maxpos:
            for t,d in prep.items():
                if t in pos or dt not in d.index: continue
                idx = d.index.get_loc(dt)
                if idx == 0 or d.iloc[idx-1]["Signal"] != "BUY": continue
                alloc = cap0/maxpos
                if cap < alloc: continue
                r = d.loc[dt]
                pos[t] = {"entry":r["Close"],"alloc":alloc,"stop":r["Close"]-sm*r["ATR14"],"target":r["Close"]+tm*r["ATR14"],"edate":dt}
                cap -= alloc
                if len(pos) >= maxpos: break
        mtm = cap + sum(p["alloc"]*(prep[t].loc[dt,"Close"]/p["entry"]) for t,p in pos.items() if t in prep and dt in prep[t].index)
        eqc.append({"date":dt,"equity":mtm,"n_pos":len(pos)})
    eqdf = pd.DataFrame(eqc).set_index("date"); eq = eqdf["equity"]
    jii, tkr = fetch_jii("5y")
    bname = "B&H JII (equal-weight)"
    bh = np.mean([(d["Close"].iloc[-1]-d["Close"].iloc[0])/d["Close"].iloc[0] for d in prep.values() if len(d)>=2])
    bser = None
    if jii is not None:
        j = jii[(jii.index>=start)&(jii.index<=end)].copy()
        if len(j) >= 2:
            j["Return"] = j["Close"]/j["Close"].iloc[0]-1
            bh, bname = j["Return"].iloc[-1], f"Indeks {tkr}"
            bser = eq.iloc[0]*(1+j["Return"]); bser.index = j.index
    tot = (eq.iloc[-1]-cap0)/cap0; rets = eq.pct_change().dropna()
    return {"equity":eq,"n_pos":eqdf["n_pos"],"total_return":tot,"benchmark_bh":bh,"benchmark_name":bname,"benchmark_series":bser,"excess_return":tot-bh,"num_trades":len(logs),"win_rate":sum(1 for x in logs if x["PnL%"]>0)/len(logs) if logs else 0,"max_drawdown":((eq-eq.cummax())/eq.cummax()).min(),"sharpe":(rets.mean()/rets.std()*np.sqrt(252)) if rets.std()>0 else 0,"trade_log":pd.DataFrame(logs)}

def cards(df, show_st=False):
    for _,r in df.iterrows():
        with st.container(border=True):
            st.markdown(f"### {r['Ticker']} — {r['Nama']}")
            b = "🟢" if r["Sinyal"]=="BUY" else ("🔴" if r["Sinyal"]=="SELL" else "⚪")
            q = "✅" if r.get("Kualitas")=="KUAT" else ("⚠️" if r.get("Kualitas")=="LEMAH" else "❌")
            st.markdown(f"**Sinyal: {b} {r['Sinyal']}** · Votes {int(r.get('Votes',0))}/4 · **Kualitas: {q} {r.get('Kualitas','-')}**")
            if show_st: st.caption(f"Filter: **{r['StatusFilter']}** — {r['Alasan']}")
            if r.get("KualitasAlasan"): st.caption(f"Kualitas: {r['KualitasAlasan']}")
            c1,c2,c3 = st.columns(3)
            c1.metric("Harga", f"Rp {r['Close']:,.0f}" if r["Close"] else "-")
            c2.metric("Stop Loss", f"Rp {r['SL']:,.0f}" if r["SL"] else "-")
            c3.metric("Target", f"Rp {r['Target']:,.0f}" if r["Target"] else "-")
            c4,c5 = st.columns(2)
            c4.metric("Return backtest", f"{r['Return%']:+.1f}%" if r["Return%"] is not None else "-")
            c5.metric("Win rate", f"{r['WinRate%']:.1f}%" if r["WinRate%"] is not None else "-")
            st.caption(f"ROE {r['ROE']}% · PER {r['PER']} · Sharpe {r['Sharpe']} · MaxDD {r['MaxDD%']}% · Skor {r.get('Skor','-')}")

st.title("📈 Sinyal Saham Syariah JII")
st.caption("DES Desember 2026 · JII Des 2026–Mei 2027 · Trading harian (swing), bukan scalping")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    view = st.radio("Tampilan", ["Kartu (HP)","Tabel (Desktop)"], index=0)
    roe_min = st.slider("ROE min (%)",0,30,10)/100
    der_max = st.slider("DER max (%)",50,300,150)
    per_max = st.slider("PER max",5,40,20)
    lik_min = st.slider("Min likuiditas (Rp juta/hari)",100,50000,5000,step=100)*1e6
    min_sh = st.slider("Min Sharpe backtest",-1.0,2.0,0.0,0.1)
    min_wr = st.slider("Min win rate (%)",0,70,40)/100
    tm = st.select_slider("Target (xATR)", options=[4,5,6,8], value=6)
    sm = st.select_slider("Stop (xATR)", options=[1.5,2.0,2.5,3.0], value=2.0)
    maxpos = st.slider("Maks posisi portofolio",3,10,5)

tab1, tab2, tab3 = st.tabs(["🟢 Sinyal Harian","🔁 Walk-Forward","💼 Portofolio"])

with tab1:
    st.subheader("Sinyal Beli Terkini")
    if st.button("🚀 Jalankan Sinyal Harian", type="primary", key="run1"):
        data_all, failed = load_all("1y")
        lolos, gagal = [], []
        prog = st.progress(0, text="Analisis...")
        for i, (t, df) in enumerate(data_all.items(), 1):
            f = fetch_fund(t)
            stf, als = check_fund(f, roe_min, der_max, per_max)
            d = gen_signal(df, tm=tm, sm=sm)
            last = d.iloc[-1]
            bt = bt_single(d, sm=sm, tm=tm)
            rec = d.tail(20)
            turn = float((rec["Volume"] * rec["Close"]).mean())
            kual, kalas, skor = eval_quality(
                last["Close"], last["SMA200"], turn,
                bt["sharpe"], bt["win_rate"], lik_min
            )
            if bt["sharpe"] < min_sh or bt["win_rate"] < min_wr:
                kual = "TIDAK LAYAK"
            row = {
                "Ticker": t.replace(".JK", ""),
                "Nama": f.get("name", t),
                "Sinyal": last["Signal"],
                "Votes": int(last["Votes"]),
                "Close": last["Close"],
                "SL": last["StopLoss"],
                "Target": last["Target"],
                "ROE": round(f["roe"] * 100, 1) if f.get("roe") else 0,
                "DER": round(f["der"], 0) if f.get("der") else 0,
                "PER": round(f["per"], 1) if f.get("per") else 0,
                "Return%": round(bt["total_return"] * 100, 1),
                "WinRate%": round(bt["win_rate"] * 100, 1),
                "MaxDD%": round(bt["max_drawdown"] * 100, 1),
                "Sharpe": round(bt["sharpe"], 2),
                "LikuiditasM": round(turn / 1e9, 2),
                "MA200": round(last["SMA200"], 0) if not pd.isna(last["SMA200"]) else None,
                "Kualitas": kual,
                "KualitasAlasan": kalas,
                "Skor": skor,
                "StatusFilter": stf,
                "Alasan": als,
            }
            (lolos if stf == "LOLOS" else gagal).append(row)
            prog.progress(i / max(len(data_all), 1))
        prog.empty()

        for t in failed:
            gagal.append({
                "Ticker": t.replace(".JK", ""), "Nama": t,
                "Sinyal": "-", "Votes": 0, "Close": None, "SL": None, "Target": None,
                "ROE": 0, "DER": 0, "PER": 0,
                "Return%": None, "WinRate%": None, "MaxDD%": None, "Sharpe": "-",
                "LikuiditasM": 0, "MA200": None,
                "Kualitas": "TIDAK LAYAK", "KualitasAlasan": "Gagal fetch data",
                "Skor": -99, "StatusFilter": "NO DATA",
                "Alasan": "Gagal fetch data (401/timeout)",
            })

        dfl = pd.DataFrame(lolos) if lolos else pd.DataFrame()
        dfg = pd.DataFrame(gagal) if gagal else pd.DataFrame()

        if not dfl.empty:
            allb = dfl[dfl["Sinyal"] == "BUY"]
            kuat = allb[allb["Kualitas"] == "KUAT"]
            lmh = allb[allb["Kualitas"] == "LEMAH"]
            c1, c2, c3 = st.columns(3)
            c1.metric("BUY total", len(allb))
            c2.metric("KUAT (layak)", len(kuat))
            c3.metric("LEMAH", len(lmh))

            st.markdown("### 🟢 Sinyal BUY — Layak Eksekusi")
            if kuat.empty:
                st.info("Tidak ada sinyal BUY yang memenuhi semua kriteria kualitas.")
            elif view == "Kartu (HP)":
                cards(kuat.sort_values("Skor", ascending=False))
            else:
                st.dataframe(
                    kuat.sort_values("Skor", ascending=False)[
                        ["Ticker", "Nama", "Votes", "Close", "SL", "Target",
                         "ROE", "PER", "Return%", "WinRate%", "Sharpe", "LikuiditasM", "Skor"]
                    ],
                    width="stretch", hide_index=True
                )

            if not lmh.empty:
                with st.expander(f"⚠️ Sinyal BUY LEMAH ({len(lmh)} saham)"):
                    if view == "Kartu (HP)":
                        cards(lmh.sort_values("Skor", ascending=False))
                    else:
                        st.dataframe(
                            lmh.sort_values("Skor", ascending=False)[
                                ["Ticker", "Nama", "Votes", "Close", "KualitasAlasan",
                                 "Return%", "WinRate%", "Sharpe", "Skor"]
                            ],
                            width="stretch", hide_index=True
                        )

            st.markdown("### 📊 Semua Saham Lolos Filter (BUY di atas)")
            dfl_sorted = dfl.copy()
            dfl_sorted["SignalRank"] = dfl_sorted["Sinyal"].map({"BUY": 0, "HOLD": 1, "SELL": 2}).fillna(3)
            dfl_sorted["QualityRank"] = dfl_sorted["Kualitas"].map({"KUAT": 0, "LEMAH": 1, "TIDAK LAYAK": 2}).fillna(3)
            dfl_sorted = dfl_sorted.sort_values(
                ["SignalRank", "QualityRank", "Skor"], ascending=[True, True, False]
            )
            cols_all = ["Ticker", "Nama", "Sinyal", "Votes", "Close", "ROE", "DER", "PER",
                        "Return%", "WinRate%", "Sharpe", "LikuiditasM", "Kualitas", "Skor"]
            if view == "Kartu (HP)":
                cards(dfl_sorted)
            else:
                st.dataframe(dfl_sorted[cols_all], width="stretch", hide_index=True)

        if not dfg.empty:
            with st.expander(f"❌ Tidak Lolos Filter / No Data ({len(dfg)} saham)"):
                if view == "Kartu (HP)":
                    cards(dfg.sort_values("Ticker"), show_st=True)
                else:
                    st.dataframe(
                        dfg[["Ticker", "Nama", "Sinyal", "ROE", "DER", "PER",
                             "StatusFilter", "Alasan"]],
                        width="stretch", hide_index=True
                    )
with tab2:
    st.subheader("Walk-Forward Validation")
    trm = st.number_input("Train (bulan)",6,24,12,key="trm")
    tem = st.number_input("Test (bulan)",1,6,3,key="tem")
    if st.button("🔁 Jalankan Walk-Forward", type="primary", key="run2"):
        with st.spinner("Mengambil data 5 tahun..."): data_wf,_ = load_all("5y")
        if len(data_wf) < 5: st.error("Data tidak cukup.")
        else:
            wf = walk_fwd(data_wf, trm, tem)
            if wf.empty: st.warning("Tidak ada window.")
            else:
                st.dataframe(wf, width="stretch", hide_index=True)
                c1,c2 = st.columns(2)
                c1.metric("OOS mean return", f"{wf['OOS Return%'].mean():+.1f}%")
                c2.metric("OOS mean Sharpe", f"{wf['OOS Sharpe'].mean():.2f}")
                fig = go.Figure(go.Bar(x=wf["Window"].astype(str), y=wf["OOS Return%"], marker_color=["#2E86AB" if v>0 else "#D64545" for v in wf["OOS Return%"]]))
                fig.update_layout(height=300, margin=dict(l=0,r=0,t=30,b=0), yaxis_title="Return OOS (%)")
                st.plotly_chart(fig, width="stretch")
                st.download_button("⬇️ Download CSV", wf.to_csv(index=False).encode("utf-8"), "walk_forward.csv","text/csv")

with tab3:
    st.subheader("Backtest Portofolio")
    per = st.selectbox("Periode",["6 bulan","1 tahun","2 tahun"], index=1, key="pfp")
    if st.button("💼 Jalankan Portofolio", type="primary", key="run3"):
        end = pd.Timestamp.today()
        start = end - (pd.DateOffset(months=6) if per=="6 bulan" else pd.DateOffset(years=1) if per=="1 tahun" else pd.DateOffset(years=2))
        with st.spinner("Mengambil data 5 tahun..."): data_pf,_ = load_all("5y")
        pf = portfolio(data_pf, start, end, maxpos, tm, sm)
        if pf is None: st.error("Data tidak cukup.")
        else:
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Return portofolio", f"{pf['total_return']*100:+.1f}%")
            c2.metric("Benchmark", f"{pf['benchmark_bh']*100:+.1f}%")
            c3.metric("Excess", f"{pf['excess_return']*100:+.1f}%")
            c4.metric("MaxDD", f"{pf['max_drawdown']*100:.1f}%")
            c5,c6,c7 = st.columns(3)
            c5.metric("Trades", pf["num_trades"]); c6.metric("WinRate", f"{pf['win_rate']*100:.1f}%"); c7.metric("Sharpe", f"{pf['sharpe']:.2f}")
            st.caption(f"Benchmark: {pf['benchmark_name']}")
            eq = pf["equity"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines", name="Portofolio", line=dict(color="#2E86AB", width=2)))
            if pf["benchmark_series"] is not None:
                fig.add_trace(go.Scatter(x=pf["benchmark_series"].index, y=pf["benchmark_series"].values, mode="lines", name=pf["benchmark_name"], line=dict(color="#999", width=1.5, dash="dash")))
            else:
                fig.add_trace(go.Scatter(x=eq.index, y=eq.iloc[0]*(1+np.linspace(0,pf["benchmark_bh"],len(eq))), mode="lines", name=pf["benchmark_name"], line=dict(color="#999", width=1.5, dash="dash")))
            fig.update_layout(height=350, margin=dict(l=0,r=0,t=30,b=0), yaxis_title="Modal (Rp)", hovermode="x unified")
            st.plotly_chart(fig, width="stretch")
            if not pf["trade_log"].empty:
                st.markdown("### 📋 Log Trade")
                st.dataframe(pf["trade_log"], width="stretch", hide_index=True)
                st.download_button("⬇️ Download Log Trade", pf["trade_log"].to_csv(index=False).encode("utf-8"), "portfolio_trades.csv","text/csv")

st.divider()
st.caption("⚠️ Alat bantu analisis, bukan rekomendasi investasi. Backtest ≠ prediksi.")
