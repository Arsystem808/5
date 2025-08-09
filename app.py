
import streamlit as st
from openai import OpenAI
import pandas as pd, numpy as np, requests, pathlib, os, sys, random
from datetime import datetime

st.set_page_config(page_title="CapIntel AI (GPT-5 • Alpha Vantage V5)", layout="centered")
st.title("CapIntel AI (GPT-5 • Alpha Vantage V5)")

ROOT = pathlib.Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Sidebar: diagnostics + CSV upload + API key ----------
with st.sidebar:
    st.header("Диагностика")
    st.write("Папка:", str(ROOT))
    st.write("Данные:", str(DATA_DIR))
    st.write("CSV:", ", ".join(p.name for p in DATA_DIR.glob("*.csv")) or "нет")
    key_av = st.secrets.get("ALPHAVANTAGE_API_KEY", os.getenv("ALPHAVANTAGE_API_KEY", "demo"))
    st.write("Alpha Vantage ключ:", "demo (только MSFT/FX)" if key_av=="demo" else "установлен")
    st.write("Python:", sys.version.split()[0])
    st.markdown("---")
    st.subheader("Загрузить CSV")
    st.caption("Формат: Date,Open,High,Low,Close. Имя файла: TICKER.csv (QQQ.csv и т.д.)")
    files = st.file_uploader("Перетащи сюда файлы", type=["csv"], accept_multiple_files=True)
    if files:
        saved=[]
        for f in files:
            name = f.name.strip().upper()
            (DATA_DIR / name).write_bytes(f.read())
            saved.append(name)
        if saved:
            st.success("Загружены: " + ", ".join(saved))
            st.caption("Нажми «Проанализировать» заново.")

def normalize_ticker(raw: str) -> str:
    RU2EN = str.maketrans({"е":"e","Е":"E","о":"o","О":"O","р":"p","Р":"P","с":"s","С":"S",
                           "а":"a","А":"A","х":"x","Х":"X","у":"y","У":"Y","к":"k","К":"K",
                           "м":"m","М":"M","т":"t","Т":"T","н":"h","Н":"H","в":"b","В":"B",
                           "ь":"","Ь":"","ъ":"","Ъ":"","й":"q","Й":"Q"})
    raw = (raw or "").strip()
    raw = "".join(ch for ch in raw if ch.isalnum() or ch in (".","-","_"))
    raw = raw.translate(RU2EN)
    return raw.upper()

raw_ticker = st.text_input("Введите тикер (QQQ, AMD, AAPL, MSFT для demo):")
ticker = normalize_ticker(raw_ticker)
horizon_choice = st.selectbox("Горизонт:", ["Авто (ИИ выберет)", "Трейд (1-5 дней)", "Среднесрок (1-4 недели)", "Долгосрок (1-6 месяцев)"])
go = st.button("Проанализировать")

def _local_csv(t):
    p = DATA_DIR / f"{t}.csv"
    if not p.exists(): return pd.DataFrame()
    try:
        df = pd.read_csv(p, parse_dates=[0], index_col=0)
        return df[["Open","High","Low","Close"]].dropna(how="all")
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=180)
def alpha_daily(t, api_key):
    url = "https://www.alphavantage.co/query"
    params = {"function":"TIME_SERIES_DAILY_ADJUSTED","symbol":t,"outputsize":"compact","apikey":api_key}
    r = requests.get(url, params=params, timeout=15)
    j = r.json()
    key = "Time Series (Daily)"
    if key not in j: return pd.DataFrame()
    records=[]
    for d,vals in j[key].items():
        records.append([pd.to_datetime(d), float(vals["1. open"]), float(vals["2. high"]), float(vals["3. low"]), float(vals["4. close"])])
    df = pd.DataFrame(records, columns=["Date","Open","High","Low","Close"]).sort_values("Date").set_index("Date")
    return df

@st.cache_data(ttl=180)
def alpha_intraday(t, api_key, interval="60min"):
    url = "https://www.alphavantage.co/query"
    params = {"function":"TIME_SERIES_INTRADAY","symbol":t,"interval":interval,"outputsize":"compact","apikey":api_key}
    r = requests.get(url, params=params, timeout=15)
    j = r.json()
    key = f"Time Series ({interval})"
    if key not in j: return pd.DataFrame()
    records=[]
    for d,vals in j[key].items():
        records.append([pd.to_datetime(d), float(vals["1. open"]), float(vals["2. high"]), float(vals["3. low"]), float(vals["4. close"])])
    df = pd.DataFrame(records, columns=["Date","Open","High","Low","Close"]).sort_values("Date").set_index("Date")
    return df

def load_history_anyway(t, horizon):
    # 1) Local CSV first
    df = _local_csv(t)
    if not df.empty: return df, "Local CSV"

    api_key = st.secrets.get("ALPHAVANTAGE_API_KEY", os.getenv("ALPHAVANTAGE_API_KEY", "demo"))
    # 2) Alpha Vantage
    try:
        if horizon == "Трейд (1-5 дней)":
            df = alpha_intraday(t, api_key, "60min")
            if df.empty:
                df = alpha_daily(t, api_key)
        else:
            df = alpha_daily(t, api_key)
        if not df.empty: return df, ("AlphaVantage (demo)" if api_key=="demo" else "AlphaVantage")
    except Exception:
        pass

    # 3) Synthetic last resort
    rng = np.random.default_rng(abs(hash(t)) % (2**32))
    dates = pd.bdate_range(end=datetime.utcnow().date(), periods=420)
    rets = rng.normal(0, 0.01, size=len(dates))
    prices = 200 * np.exp(np.cumsum(rets))
    close = pd.Series(prices, index=dates)
    open_ = close.shift(1).fillna(close.iloc[0] * (1 - 0.003))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0005, 0.02, len(dates)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0005, 0.02, len(dates)))
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close})
    return df, "Synthetic"

def atr(df: pd.DataFrame, period: int = 14) -> float:
    hi = df["High"]; lo = df["Low"]; cl = df["Close"]
    tr = pd.concat([(hi - lo), (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    v = tr.rolling(period).mean().dropna()
    return float(v.iloc[-1]) if len(v)>0 else float(tr.mean())

def fib_pivots_from_prev(H, L, C):
    P = (H + L + C) / 3.0
    R = (H - L)
    R1 = P + 0.382 * R
    R2 = P + 0.618 * R
    R3 = P + 1.000 * R
    S1 = P - 0.382 * R
    S2 = P - 0.618 * R
    S3 = P - 1.000 * R
    return P, R1, R2, R3, S1, S2, S3

def prev_period_hlc(df: pd.DataFrame, period: str):
    if period == "day":
        prev = df.iloc[-2]
    elif period == "week":
        prev = df.resample("W").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif period == "month":
        prev = df.resample("M").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif period == "year":
        prev = df.resample("Y").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    else:
        prev = df.iloc[-2]
    return float(prev["High"]), float(prev["Low"]), float(prev["Close"])

def pick_targets(direction, piv, horizon, price_now):
    P,R1,R2,R3,S1,S2,S3 = piv
    width = abs((R1 - P)) + abs((P - S1))
    if width == 0: width = abs(R3 - S3) if (R3 and S3) else max(1.0, P*0.05)
    width /= 2.0
    ext_up1 = P + 1.272*width; ext_up2 = P + 1.618*width
    ext_dn1 = P - 1.272*width; ext_dn2 = P - 1.618*width
    if direction=="LONG":
        cands = sorted({x for x in [R1,R2,R3,ext_up1,ext_up2] if x and x>price_now})
    else:
        cands = sorted({x for x in [S1,S2,S3,ext_dn1,ext_dn2] if x and x<price_now}, reverse=True)
    need = {"Трейд (1-5 дней)":0.012,"Среднесрок (1-4 недели)":0.06,"Долгосрок (1-6 месяцев)":0.12}[horizon]
    use = [x for x in cands if abs(x-price_now)/max(price_now,1e-6) >= need] or cands
    if not use: return None, None
    return (use[0], use[1] if len(use)>1 else use[0])

def make_plan(price_now, horizon, piv, df):
    P,R1,R2,R3,S1,S2,S3 = piv
    ha = ((df["Open"]+df["High"]+df["Low"]+df["Close"])/4.0).diff()
    exp1 = df["Close"].ewm(span=12, adjust=False).mean()
    exp2 = df["Close"].ewm(span=26, adjust=False).mean()
    macd = exp1-exp2; signal = macd.ewm(span=9, adjust=False).mean()
    mh = macd - signal
    def streak(s):
        s = np.sign(s.dropna()); 
        if len(s)==0: return 0
        last = s.iloc[-1]; k=0
        for v in reversed(s.values):
            if v==last and v!=0: k+=1
            else: break
        return int(k*(1 if last>0 else -1))
    ha_len = streak(ha); macd_len = streak(mh)
    overext = (horizon!="Трейд (1-5 дней)" and ha_len>=4 and macd_len>=4 and price_now>=R1)
    atr_k = {"Трейд (1-5 дней)":1.0,"Среднесрок (1-4 недели)":1.7,"Долгосрок (1-6 месяцев)":2.3}[horizon]
    curr_atr = atr(df)

    if overext or price_now>=R2:
        base="SHORT"; entry=max(R2, price_now); tp1,tp2=pick_targets("SHORT",piv,horizon,price_now); sl=entry+atr_k*curr_atr
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv,horizon,price_now); alt_sl=alt_entry-atr_k*curr_atr
    elif price_now<=S2:
        base="LONG"; entry=min(P, price_now); tp1,tp2=pick_targets("LONG",piv,horizon,price_now); sl=entry-atr_k*curr_atr
        alt="SHORT"; alt_entry=max(R2,price_now); alt_t1,alt_t2=pick_targets("SHORT",piv,horizon,price_now); alt_sl=alt_entry+atr_k*curr_atr
    else:
        base="WAIT"; entry=tp1=tp2=sl=None
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv,horizon,price_now); alt_sl=alt_entry-atr_k*curr_atr

    r = {"base_action":base, "entry":entry, "tp1":tp1, "tp2":tp2, "sl":sl,
         "alt_action":alt, "alt_entry":alt_entry, "alt_tp1":alt_t1, "alt_tp2":alt_t2, "alt_sl":alt_sl}
    for k in list(r):
        if isinstance(r[k], float): r[k] = round(r[k],2)
    return r

def auto_horizon(df):
    # простая эвристика: если вола последние 20д высокая — трейд; если цена у экстремумов за год — долгосрок, иначе среднесрок
    if len(df) < 60: return "Среднесрок (1-4 недели)", "данных мало"
    year = df.tail(252)
    rng = year["Close"].max() - year["Close"].min()
    pos = (df["Close"].iloc[-1] - year["Close"].min()) / max(rng,1e-6)
    vol = (df["Close"].pct_change().tail(20).std())
    if pos>0.9 or pos<0.1:
        return "Долгосрок (1-6 месяцев)", "близко к краю годового диапазона"
    if vol>0.02:
        return "Трейд (1-5 дней)", "волатильность повышена"
    return "Среднесрок (1-4 недели)", "умеренная волатильность"

if go and ticker:
    with st.spinner("Подгружаем данные..."):
        df, source = load_history_anyway(ticker, horizon_choice if horizon_choice!="Авто (ИИ выберет)" else "Среднесрок (1-4 недели)")
        if df is None or df.empty:
            st.error("Нет данных по тикеру."); st.stop()
        if horizon_choice=="Авто (ИИ выберет)":
            hz, reason = auto_horizon(df)
        else:
            hz, reason = horizon_choice, ""
        st.caption(f"Источник данных: **{source}** | строк: {len(df)} | период: {df.index.min().date()} → {df.index.max().date()}")
        if reason: st.info(f"Автовыбор горизонта: **{hz}** ({reason})")

    price = float(df["Close"].iloc[-1])
    scale_period = "week" if hz=="Трейд (1-5 дней)" else ("month" if hz=="Среднесрок (1-4 недели)" else "year")
    try:
        H,L,C = prev_period_hlc(df, scale_period)
    except Exception:
        # если что-то не так с ресемплингом — fallback к последним барам
        H,L,C = float(df["High"].iloc[-20:].max()), float(df["Low"].iloc[-20:].min()), float(df["Close"].iloc[-2])
    piv = fib_pivots_from_prev(H,L,C)
    plan = make_plan(price, hz, piv, df)

    # --------- Text generation (GPT-5 or fallback) ---------
    def v(x): return "" if x in (None, "None") else str(x)
    main_label = "WAIT" if plan["base_action"]=="WAIT" else ("Лонг" if plan["base_action"]=="LONG" else "Шорт")
    alt_label  = "лонг" if plan["alt_action"]=="LONG" else "шорт"
    user_text = f"""
Результат анализа: {ticker} — {hz}

Видится мне, что рынок слегка вымотан последним движением — ходы становятся короче.

Рекомендация: {main_label}
{"→ Вход сейчас не даёт преимущества — ждём область возобновления спроса." if plan['base_action']=="WAIT" else ""}
{"→ Лонг: набор от " + v(plan['entry']) + ", ориентиры " + v(plan['tp1']) + " / " + v(plan['tp2']) + ", защита " + v(plan['sl']) + "." if plan['base_action']=="LONG" else ""}
{"→ Шорт: работа от " + v(plan['entry']) + ", цели " + v(plan['tp1']) + " / " + v(plan['tp2']) + ", защита выше " + v(plan['sl']) + "." if plan['base_action']=="SHORT" else ""}

Альтернатива: {alt_label}
→ вход около {v(plan['alt_entry'])}, цели {v(plan['alt_tp1'])} / {v(plan['alt_tp2'])}, защита {v(plan['alt_sl'])}.

Что дальше: если начнётся сброс — логично увидеть возврат к промежуточным уровням; при сохранении давления вверх — посмотрим верхние ориентиры.
"""
    api_key_openai = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY"))
    if api_key_openai:
        try:
            client = OpenAI(api_key=api_key_openai)
            system = "Пиши как опытный трейдер Арсен; без раскрытия методик, только цены и действия."
            resp = client.chat.completions.create(
                model="gpt-5",
                messages=[{"role":"system","content":system},{"role":"user","content":user_text}],
                max_completion_tokens=700
            )
            text = resp.choices[0].message.content.strip()
        except Exception as e:
            text = user_text + f"\n\n(локальный текст, ошибка генерации: {e})"
    else:
        text = user_text

    st.markdown(f"### {ticker} — текущая цена: ${round(price,2)}")
    st.markdown("### Результат:")
    st.write(text)
