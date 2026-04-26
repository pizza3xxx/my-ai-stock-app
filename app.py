import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import warnings
import re

warnings.filterwarnings('ignore')

# --- 1. 系統設定與標題 ---
st.set_page_config(page_title="AI龍頭動能監控 PRO", page_icon="🔥", layout="wide")
st.title("👑 無敵投顧：AI 核心龍頭動能監控 (名稱強化版)")

# 內建名稱對照表 (針對紅燈顯示)
STOCK_NAMES = {
    "2330": "台積電", "2382": "廣達", "3231": "緯創", "2317": "鴻海",
    "3017": "奇鋐", "3324": "雙鴻", "2383": "台光電", "2368": "金像電",
    "3661": "世芯-KY", "3443": "創意", "3374": "精材", "2301": "光寶科",
    "6488": "環球晶", "2337": "旺宏", "2344": "華邦電", "2408": "南亞科"
}

# --- 2. 側邊欄設定 ---
st.sidebar.header("⚙️ 監視器設定")
default_list = "2330 台積電\n2382 廣達\n3374 精材\n2301 光寶科\n6488 環球晶"
user_input = st.sidebar.text_area("📝 輸入代號 (可隨意輸入數字)", default_list, height=250)
run_button = st.sidebar.button("🚀 執行動能掃描", type="primary", use_container_width=True)

# --- 3. 核心運算邏輯 ---
if run_button:
    stock_codes = re.findall(r'\d+', user_input)
            
    if not stock_codes:
        st.warning("請確保左側清單中包含股票代號！")
    else:
        with st.spinner("正在辨識市場、調閱名稱並計算動能數據..."):
            results = []
            for code in stock_codes:
                try:
                    df = yf.download(f"{code}.TW", period="6mo", progress=False)
                    if df.empty:
                        df = yf.download(f"{code}.TWO", period="6mo", progress=False)
                    
                    if df.empty or len(df) < 20: continue
                    
                    close_px = df['Close'].squeeze()
                    volume = df['Volume'].squeeze()
                    df['MA5'] = close_px.rolling(window=5).mean()
                    df['MA10'] = close_px.rolling(window=10).mean()
                    df['MA20'] = close_px.rolling(window=20).mean()
                    df['Vol_MA5'] = volume.rolling(window=5).mean()
                    
                    curr_p = float(close_px.iloc[-1])
                    curr_ma5, curr_ma10, curr_ma20 = float(df['MA5'].iloc[-1]), float(df['MA10'].iloc[-1]), float(df['MA20'].iloc[-1])
                    prev_ma20 = float(df['MA20'].iloc[-2])
                    curr_vol, prev_vol, curr_vol_ma5 = float(volume.iloc[-1]), float(volume.iloc[-2]), float(df['Vol_MA5'].iloc[-1])
                    
                    # 判斷邏輯
                    breakout_ma = (curr_p > curr_ma5) and (curr_p > curr_ma10) and (curr_p > curr_ma20)
                    ma20_up = curr_ma20 >= prev_ma20
                    attack_vol = (curr_vol > curr_vol_ma5) and (curr_vol > prev_vol)
                    
                    # 獲取名稱 (如果在對照表則顯示名稱，否則顯示代號)
                    name_display = STOCK_NAMES.get(code, f"個股 {code}")
                    
                    if breakout_ma and ma20_up and attack_vol:
                        status, color, sort_idx = "🚀 動能點火 (即將發動)", "🔴", 1
                    elif breakout_ma and ma20_up:
                        status, color, sort_idx = "🔥 均線多頭 (緩步推升)", "🟠", 2
                    elif curr_p > curr_ma20:
                        status, color, sort_idx = "🐢 站上月線 (量能不足)", "🟡", 3
                    else:
                        status, color, sort_idx = "🧊 月線之下 (弱勢整理)", "⚪", 4
                        
                    results.append({
                        "燈號": color, "代號/名稱": name_display if color == "🔴" else code,
                        "收盤價": round(curr_p, 1), "月線": round(curr_ma20, 1), 
                        "狀態": status, "df": df, "sort": sort_idx
                    })
                except: pass
            
            if results:
                st.subheader("📊 AI 龍頭動能總表")
                res_df = pd.DataFrame(results).sort_values('sort').drop(columns=['sort', 'df'])
                st.table(res_df) # 使用 table 顯示更清晰
                
                # --- 燈號意思說明 (新增) ---
                st.markdown("""
                **💡 燈號說明：**
                🔴 **動能點火**：站上短中月所有均線 + 成交量放大（攻擊訊號） | 
                🟠 **均線多頭**：均線多排站穩中 | 
                🟡 **站上月線**：股價止跌，等待量能 | 
                ⚪ **月線之下**：弱勢不宜進場
                """)
                
                st.divider()
                st.subheader("🎯 重點追蹤圖表")
                
                strong_stocks = [r for r in results if r['燈號'] in ["🔴", "🟠"]]
                if not strong_stocks:
                    st.info("目前無符合強勢發動訊號標的。")
                else:
                    cols = st.columns(2)
                    for i, item in enumerate(strong_stocks):
                        fig = go.Figure()
                        fig.add_trace(go.Candlestick(x=item['df'].index, open=item['df']['Open'].squeeze(), high=item['df']['High'].squeeze(), low=item['df']['Low'].squeeze(), close=item['df']['Close'].squeeze(), name='K線'))
                        fig.add_trace(go.Scatter(x=item['df'].index, y=item['df']['MA20'], line=dict(color='orange', width=2), name='月線'))
                        fig.update_layout(title=f"{item['燈號']} {item['代號/名稱']} - {item['狀態']}", xaxis_rangeslider_visible=False, height=350)
                        cols[i % 2].plotly_chart(fig, use_container_width=True)