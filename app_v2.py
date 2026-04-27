"""無敵投顧 AI 監控站 — Taiwan Stock AI Monitoring Dashboard."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import db
import scheduler

ALERTS_FILE = Path("data/alerts.json")

DEFAULT_TICKERS = ["0050", "2330", "2317", "2356", "3374", "8027"]

TW_NAME_MAP = {
    "0050": "元大台灣50",
    "2330": "台積電",
    "2317": "鴻海",
    "2356": "英業達",
    "3374": "精材",
    "8027": "鈦昇",
}

# 市場別：TW = 上市（TWSE），TWO = 上櫃（TPEx）。預設標的逐一對應，未列出之純數字代號預設視為上市。
TICKER_MARKET_MAP: dict[str, str] = {
    "0050": "TW",   # 上市 ETF（元大台灣50）
    "2330": "TW",   # 上市（台積電）
    "2317": "TW",   # 上市（鴻海）
    "2356": "TW",   # 上市（英業達）
    "3374": "TWO",  # 上櫃（精材，TPEx）
    "8027": "TWO",  # 上櫃（鈦昇，TPEx）
}

st.set_page_config(
    page_title="無敵投顧 AI 監控站",
    page_icon="📈",
    layout="wide",
)


# ---------- Helpers ----------

def to_yf_symbol(code: str) -> str:
    """Convert Taiwan stock code to yfinance symbol.

    規則：
      - 已含 `.` 的代號（例如 2330.TW、8027.TWO）直接沿用
      - 已知代號從 `TICKER_MARKET_MAP` 查詢市場別（TW=上市、TWO=上櫃）
      - 純數字代號預設視為上市，加上 `.TW`
      - 非數字代號（例如 AAPL、MSFT）視為外國股票，原樣回傳
    """
    code = code.strip().upper()
    if "." in code:
        return code
    if code in TICKER_MARKET_MAP:
        return f"{code}.{TICKER_MARKET_MAP[code]}"
    if code.isdigit():
        return f"{code}.TW"
    return code


def display_name(code: str) -> str:
    code = code.strip()
    name = TW_NAME_MAP.get(code, "")
    return f"{code} {name}".strip()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_history(symbol: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """Fetch OHLCV history for a yfinance symbol."""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval, auto_adjust=False)
        if df.empty:
            return pd.DataFrame()
        df = df.rename_axis("Date").reset_index()
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_quote(symbol: str) -> dict[str, Any]:
    """Fetch latest quote-like info using fast_info when possible."""
    try:
        t = yf.Ticker(symbol)
        fi = getattr(t, "fast_info", None)
        last = float(fi["last_price"]) if fi and "last_price" in fi else None
        prev = float(fi["previous_close"]) if fi and "previous_close" in fi else None
        if last is None or prev is None:
            df = t.history(period="5d")
            if df.empty:
                return {}
            last = float(df["Close"].iloc[-1])
            prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else last
        change = last - prev
        pct = (change / prev * 100) if prev else 0.0
        return {"last": last, "prev": prev, "change": change, "pct": pct}
    except Exception:
        return {}


# ---------- Strategies ----------

def momentum_breakout(df: pd.DataFrame, lookback: int = 20, vol_mult: float = 1.5) -> dict[str, Any]:
    """動能突破：最新收盤價突破 lookback 日高點 + 量能放大。

    回傳 dict 包含 triggered (bool), reason, price, breakout_high, vol_ratio.
    """
    if df.empty or len(df) < lookback + 5:
        return {"triggered": False, "reason": "資料不足"}

    recent = df.iloc[-1]
    prior = df.iloc[-(lookback + 1):-1]  # 過去 lookback 日

    breakout_high = float(prior["High"].max())
    last_close = float(recent["Close"])
    last_vol = float(recent["Volume"])
    avg_vol = float(prior["Volume"].mean())

    vol_ratio = (last_vol / avg_vol) if avg_vol > 0 else 0.0
    price_break = last_close > breakout_high
    vol_break = vol_ratio >= vol_mult

    triggered = bool(price_break and vol_break)
    reason_parts = []
    reason_parts.append(f"收盤 {last_close:.2f} {'>' if price_break else '≤'} {lookback}日高 {breakout_high:.2f}")
    reason_parts.append(f"量能比 {vol_ratio:.2f}x ({'達' if vol_break else '未達'} {vol_mult}x)")

    return {
        "triggered": triggered,
        "reason": " ｜ ".join(reason_parts),
        "price": last_close,
        "breakout_high": breakout_high,
        "vol_ratio": vol_ratio,
        "score": (last_close / breakout_high - 1) * 100 if breakout_high else 0.0,
    }


def volume_shrink_pullback(
    df: pd.DataFrame,
    ma_window: int = 20,
    pullback_days: int = 5,
    vol_shrink_ratio: float = 0.7,
) -> dict[str, Any]:
    """量縮回測雷達：均線之上的回測，且回測期間量能萎縮，視為健康整理。

    條件：
      1) 收盤價站上 MA(ma_window)
      2) 過去 pullback_days 日內，至少有一天回測到接近 MA（≤ MA*1.03）
      3) 回測期間平均量能 < 之前 ma_window 日均量 * vol_shrink_ratio
    """
    if df.empty or len(df) < ma_window + pullback_days + 5:
        return {"triggered": False, "reason": "資料不足"}

    df = df.copy()
    df["MA"] = df["Close"].rolling(ma_window).mean()
    df = df.dropna()
    if len(df) < pullback_days + 5:
        return {"triggered": False, "reason": "資料不足"}

    last = df.iloc[-1]
    last_close = float(last["Close"])
    last_ma = float(last["MA"])
    above_ma = last_close >= last_ma

    recent = df.iloc[-pullback_days:]
    base = df.iloc[-(pullback_days + ma_window):-pullback_days]

    touched_ma = bool((recent["Low"] <= recent["MA"] * 1.03).any())

    recent_vol = float(recent["Volume"].mean())
    base_vol = float(base["Volume"].mean()) if not base.empty else 0.0
    vol_ratio = (recent_vol / base_vol) if base_vol > 0 else 0.0
    vol_shrunk = vol_ratio <= vol_shrink_ratio

    triggered = bool(above_ma and touched_ma and vol_shrunk)

    reason_parts = [
        f"收盤 {last_close:.2f} {'≥' if above_ma else '<'} MA{ma_window} {last_ma:.2f}",
        f"近{pullback_days}日{'有' if touched_ma else '未'}回測 MA",
        f"量縮比 {vol_ratio:.2f} ({'達標' if vol_shrunk else '未達標'} ≤ {vol_shrink_ratio})",
    ]

    return {
        "triggered": triggered,
        "reason": " ｜ ".join(reason_parts),
        "price": last_close,
        "ma": last_ma,
        "vol_ratio": vol_ratio,
        "score": -vol_ratio,
    }


# ---------- Charts ----------

def candlestick_chart(df: pd.DataFrame, title: str, ma_windows: tuple[int, ...] = (5, 20, 60)) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="K線",
        increasing_line_color="#ef4444",
        decreasing_line_color="#10b981",
    ))
    for w in ma_windows:
        if len(df) >= w:
            fig.add_trace(go.Scatter(
                x=df["Date"], y=df["Close"].rolling(w).mean(),
                mode="lines", name=f"MA{w}", line=dict(width=1.2),
            ))
    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def volume_bar(df: pd.DataFrame) -> go.Figure:
    colors = np.where(df["Close"] >= df["Open"], "#ef4444", "#10b981")
    fig = go.Figure(go.Bar(x=df["Date"], y=df["Volume"], marker_color=colors, name="成交量"))
    fig.update_layout(
        height=180,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        yaxis_title="量",
    )
    return fig


def pro_candlestick_chart(
    df: pd.DataFrame,
    title: str,
    zones: list[dict[str, Any]] | None = None,
    current_price: float | None = None,
    ma_windows: tuple[int, ...] = (5, 20, 60, 120),
    height: int = 640,
) -> go.Figure:
    """專業互動 K 線圖：K 線 + 多條均線 + 三大進場區間水平面 + 成交量子圖 + 跨軸十字線。"""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.78, 0.22], vertical_spacing=0.04,
    )

    open_, high_, low_, close_ = df["Open"], df["High"], df["Low"], df["Close"]
    prev_close = close_.shift(1)
    chg_pct = ((close_ - prev_close) / prev_close * 100).fillna(0)
    amp_pct = ((high_ - low_) / open_.replace(0, pd.NA) * 100).fillna(0)
    customdata = np.stack([open_, high_, low_, close_, df["Volume"], chg_pct, amp_pct], axis=-1)

    fig.add_trace(
        go.Candlestick(
            x=df["Date"], open=open_, high=high_, low=low_, close=close_,
            name="K線",
            increasing_line_color="#ef4444", decreasing_line_color="#10b981",
            increasing_fillcolor="#ef4444", decreasing_fillcolor="#10b981",
            customdata=customdata,
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>"
                "開:%{customdata[0]:.2f}　高:%{customdata[1]:.2f}<br>"
                "低:%{customdata[2]:.2f}　收:%{customdata[3]:.2f}<br>"
                "量:%{customdata[4]:,.0f}　漲跌:%{customdata[5]:+.2f}%<br>"
                "振幅:%{customdata[6]:.2f}%<extra></extra>"
            ),
        ),
        row=1, col=1,
    )

    palette = {5: "#fbbf24", 20: "#3b82f6", 60: "#a855f7", 120: "#06b6d4"}
    for w in ma_windows:
        if len(df) >= w:
            ma = close_.rolling(w).mean()
            fig.add_trace(
                go.Scatter(
                    x=df["Date"], y=ma, mode="lines",
                    name=f"MA{w}", line=dict(width=1.4, color=palette.get(w, "#9ca3af")),
                    hovertemplate=f"MA{w}: %{{y:.2f}}<extra></extra>",
                ),
                row=1, col=1,
            )

    if zones:
        x0, x1 = df["Date"].iloc[0], df["Date"].iloc[-1]
        for z in zones:
            fig.add_hrect(
                y0=z["low"], y1=z["high"],
                line_width=0, fillcolor=z["color"], opacity=0.13,
                row=1, col=1,
            )
            for y_val, lbl in [(z["low"], "下緣"), (z["high"], "上緣")]:
                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1], y=[y_val, y_val],
                        mode="lines",
                        line=dict(color=z["color"], width=1, dash="dash"),
                        name=f"{z['emoji']} {z['name']} {lbl}",
                        hovertemplate=(
                            f"<b>{z['emoji']} {z['name']}（{lbl}）</b><br>"
                            f"價位 %{{y:.2f}}<br>"
                            f"區間：{z['low']:.2f} ~ {z['high']:.2f}<extra></extra>"
                        ),
                        showlegend=False,
                        opacity=0.85,
                    ),
                    row=1, col=1,
                )
            mid = (z["low"] + z["high"]) / 2
            fig.add_annotation(
                x=x1, y=z["high"], xref="x", yref="y",
                text=f"{z['emoji']} {z['name']}　{z['low']:.2f}~{z['high']:.2f}",
                showarrow=False, xanchor="right", yanchor="bottom",
                font=dict(size=11, color=z["color"]),
                bgcolor="rgba(255,255,255,0.85)", borderpad=2,
                row=1, col=1,
            )

    if current_price is not None:
        fig.add_hline(
            y=current_price, line_color="#111827", line_width=1.4, line_dash="dot",
            annotation_text=f"現價 {current_price:.2f}", annotation_position="top right",
            row=1, col=1,
        )

    vol_colors = np.where(close_ >= open_, "#ef4444", "#10b981")
    fig.add_trace(
        go.Bar(
            x=df["Date"], y=df["Volume"], marker_color=vol_colors, name="成交量",
            hovertemplate="量: %{y:,.0f}<extra></extra>",
        ),
        row=2, col=1,
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        plot_bgcolor="white",
        dragmode="pan",
    )
    fig.update_xaxes(
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikedash="dot", spikecolor="#9ca3af", spikethickness=1,
        rangebreaks=[dict(bounds=["sat", "mon"])],
        showgrid=True, gridcolor="#f1f5f9",
    )
    fig.update_yaxes(
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikedash="dot", spikecolor="#9ca3af", spikethickness=1,
        showgrid=True, gridcolor="#f1f5f9",
    )
    fig.update_yaxes(title_text="價格", row=1, col=1)
    fig.update_yaxes(title_text="量", row=2, col=1)
    return fig


# ---------- Notifications ----------

def send_discord_webhook(url: str, message: str) -> tuple[bool, str]:
    """Send notification to a Discord webhook."""
    if not url:
        return False, "未設定 Discord Webhook URL"
    try:
        r = requests.post(url, json={"content": message}, timeout=10)
        if r.status_code in (200, 201, 202, 204):
            return True, f"Discord 通知已送出 (HTTP {r.status_code})"
        return False, f"Discord 失敗 HTTP {r.status_code}: {r.text[:120]}"
    except Exception as e:
        return False, f"Discord 錯誤: {e}"


def send_line_message(token: str, target_id: str, message: str) -> tuple[bool, str]:
    """Send a push message via LINE Messaging API.

    需要：
      - Channel Access Token（LINE Developers → Messaging API channel）
      - Target ID（User ID / Group ID / Room ID）
    """
    if not token:
        return False, "未設定 LINE Channel Access Token"
    if not target_id:
        return False, "未設定 LINE Target ID（User/Group/Room ID）"
    try:
        r = requests.post(
            "https://api.line.me/v2/bot/message/push",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json={
                "to": target_id,
                "messages": [{"type": "text", "text": message[:4900]}],
            },
            timeout=10,
        )
        if r.status_code == 200:
            return True, "LINE 通知已送出 (HTTP 200)"
        return False, f"LINE 失敗 HTTP {r.status_code}: {r.text[:160]}"
    except Exception as e:
        return False, f"LINE 錯誤: {e}"


# ---------- Smart Strategy Analysis ----------

def smart_strategy_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """根據技術面計算三種進場區間：進攻 / 防守 / 甜蜜。"""
    if df.empty or len(df) < 65:
        return {"error": "資料不足，至少需要 65 個交易日才能完整計算（建議選擇 1y 以上區間）"}

    close = float(df["Close"].iloc[-1])
    high_20 = float(df["High"].tail(20).max())
    ma20 = float(df["Close"].tail(20).mean())
    ma60 = float(df["Close"].tail(60).mean())

    # 半年線（120 日）— 若資料不足，回退到全期均值
    if len(df) >= 120:
        ma120 = float(df["Close"].tail(120).mean())
    else:
        ma120 = float(df["Close"].mean())

    # 前期支撐：過去 60~120 日的最低點（排除最近 5 日防止剛跌破誤判）
    lookback_window = df.iloc[-min(len(df), 120):-5] if len(df) > 10 else df
    prior_support = float(lookback_window["Low"].min()) if not lookback_window.empty else float(df["Low"].min())

    # 強勢進攻：壓力位附近（近 20 日高）
    aggressive_low = high_20 * 0.99
    aggressive_high = high_20 * 1.02

    # 穩健防守：MA20 ~ MA60 區間
    defense_low = min(ma20, ma60) * 0.99
    defense_high = max(ma20, ma60) * 1.01

    # 絕對甜蜜：MA120 與前期支撐之間
    sweet_low_raw = min(prior_support, ma120 * 0.97)
    sweet_high_raw = max(prior_support, ma120 * 1.02)
    sweet_low = min(sweet_low_raw, sweet_high_raw)
    sweet_high = max(sweet_low_raw, sweet_high_raw)

    zones = [
        {
            "key": "aggressive",
            "name": "強勢進攻點",
            "low": aggressive_low,
            "high": aggressive_high,
            "logic": (
                f"近 20 日最高價 {high_20:.2f}（壓力位） × ±1~2%。"
                f"當價格站上此區，視為突破壓力、動能轉強。"
            ),
            "action": "🚀 右側突破追擊　·　分批小量試單，務必設停損",
            "color": "#ef4444",
            "bg": "#fee2e2",
            "emoji": "🔴",
            "tag": "ATTACK",
        },
        {
            "key": "defense",
            "name": "穩健防守點",
            "low": defense_low,
            "high": defense_high,
            "logic": (
                f"月線 MA20 = {ma20:.2f}，季線 MA60 = {ma60:.2f}。"
                f"中期均線是多頭整理的天然支撐區，回測不破代表趨勢健康。"
            ),
            "action": "🎯 分批進場　·　等量縮回測站穩，可拉高持股比例",
            "color": "#3b82f6",
            "bg": "#dbeafe",
            "emoji": "🔵",
            "tag": "DEFENSE",
        },
        {
            "key": "sweet",
            "name": "絕對甜蜜點",
            "low": sweet_low,
            "high": sweet_high,
            "logic": (
                f"半年線 MA120 = {ma120:.2f}，前期支撐低點 = {prior_support:.2f}。"
                f"深度回測到此價值區，通常代表悲觀情緒已釋放、賠率最高的長線買點。"
            ),
            "action": "💎 重押價值買進　·　長線分批佈局，耐心等待趨勢反轉",
            "color": "#10b981",
            "bg": "#d1fae5",
            "emoji": "🟢",
            "tag": "SWEET",
        },
    ]

    for z in zones:
        z["in_zone"] = bool(z["low"] <= close <= z["high"])
        z["distance_pct"] = ((close - (z["low"] + z["high"]) / 2) / ((z["low"] + z["high"]) / 2)) * 100

    return {
        "current_price": close,
        "high_20": high_20,
        "ma20": ma20,
        "ma60": ma60,
        "ma120": ma120,
        "prior_support": prior_support,
        "zones": zones,
    }


def render_strategy_dashboard(code: str, df: pd.DataFrame) -> None:
    result = smart_strategy_analysis(df)
    if "error" in result:
        st.error(result["error"])
        return

    price = result["current_price"]
    zones = result["zones"]

    # ---- Top: current price ----
    st.markdown(f"### {display_name(code)}　現價 **{price:.2f}**")

    # ---- Traffic light indicators ----
    st.markdown("#### 🚦 進場區間燈號")
    light_cols = st.columns(3)
    for col, z in zip(light_cols, zones):
        with col:
            if z["in_zone"]:
                col.markdown(
                    f"""
                    <div style="border:3px solid {z['color']}; background:{z['bg']};
                                border-radius:14px; padding:18px; text-align:center;
                                box-shadow:0 0 18px {z['color']}88;">
                      <div style="font-size:38px;line-height:1;">{z['emoji']}</div>
                      <div style="font-size:18px;font-weight:700;color:{z['color']};margin-top:6px;">
                        {z['name']}
                      </div>
                      <div style="font-size:13px;color:#374151;margin-top:6px;">
                        ✨ 現價 <b>{price:.2f}</b> 已進入區間
                      </div>
                      <div style="font-size:12px;color:#6b7280;margin-top:2px;">
                        {z['low']:.2f} ~ {z['high']:.2f}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                col.markdown(
                    f"""
                    <div style="border:1px dashed #d1d5db; border-radius:14px;
                                padding:18px; text-align:center; opacity:0.6;">
                      <div style="font-size:38px;line-height:1;filter:grayscale(40%);">⚪️</div>
                      <div style="font-size:18px;font-weight:600;color:#6b7280;margin-top:6px;">
                        {z['name']}
                      </div>
                      <div style="font-size:12px;color:#9ca3af;margin-top:6px;">
                        {z['low']:.2f} ~ {z['high']:.2f}
                      </div>
                      <div style="font-size:11px;color:#9ca3af;margin-top:2px;">
                        距區間中心 {z['distance_pct']:+.2f}%
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    in_any = [z for z in zones if z["in_zone"]]
    if in_any:
        names = "、".join(z["name"] for z in in_any)
        st.success(f"🎉 機會來了！目前股價已落入：**{names}**　請參考下方建議動作。")
    else:
        st.info("⏳ 目前股價不在三大進場區間，建議耐心等待。")

    # ---- Strategy table ----
    st.markdown("#### 📊 智能策略分析表")
    table_rows = [
        {
            "買點類型": f"{z['emoji']} {z['name']}",
            "價格區間": f"{z['low']:.2f} ~ {z['high']:.2f}",
            "技術運算邏輯": z["logic"],
            "建議動作": z["action"],
            "現價在區間？": "✅ 是" if z["in_zone"] else "—",
        }
        for z in zones
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # ---- Pro Chart with zones overlay ----
    st.markdown("#### 📈 專業互動 K 線圖（含三大進場區間）")
    st.caption(
        "💡 滑鼠懸停可看完整 OHLC / 量 / 漲跌幅 / 振幅；按住拖曳可平移、滾輪可縮放、"
        "雙擊還原；右上角圖例可隱藏特定均線或區間邊界。"
    )
    pro_fig = pro_candlestick_chart(
        df.tail(220), title=display_name(code),
        zones=zones, current_price=price,
    )
    st.plotly_chart(pro_fig, use_container_width=True)

    with st.expander("🔧 計算明細"):
        st.markdown(f"""
        - 近 20 日最高價：**{result['high_20']:.2f}**
        - 月線 MA20：**{result['ma20']:.2f}**
        - 季線 MA60：**{result['ma60']:.2f}**
        - 半年線 MA120：**{result['ma120']:.2f}**
        - 前期支撐（過去 ~120 日最低，排除最近 5 日）：**{result['prior_support']:.2f}**
        """)


# ---------- Alerts ----------

def load_alerts() -> list[dict[str, Any]]:
    if not ALERTS_FILE.exists():
        return []
    try:
        with ALERTS_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return []
    except Exception:
        return []


def save_alerts(alerts: list[dict[str, Any]]) -> None:
    ALERTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with ALERTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(alerts, f, ensure_ascii=False, indent=2)


def add_alert(code: str, above: float | None, below: float | None, note: str, owner: str) -> dict[str, Any]:
    alerts = load_alerts()
    new = {
        "id": uuid.uuid4().hex[:8],
        "code": code.strip().upper(),
        "above": above,
        "below": below,
        "note": note.strip(),
        "owner": owner.strip() or "—",
        "active": True,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "last_triggered": None,
    }
    alerts.append(new)
    save_alerts(alerts)
    return new


def update_alert(alert_id: str, **fields: Any) -> None:
    alerts = load_alerts()
    for a in alerts:
        if a.get("id") == alert_id:
            a.update(fields)
            break
    save_alerts(alerts)


def delete_alert(alert_id: str) -> None:
    alerts = [a for a in load_alerts() if a.get("id") != alert_id]
    save_alerts(alerts)


def evaluate_alerts() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check all active alerts. Return (triggered, all_with_price)."""
    alerts = load_alerts()
    triggered: list[dict[str, Any]] = []
    annotated: list[dict[str, Any]] = []

    # Group by symbol to minimize fetches
    symbols = sorted({to_yf_symbol(a["code"]) for a in alerts if a.get("active", True)})
    quotes: dict[str, dict[str, Any]] = {}
    for sym in symbols:
        quotes[sym] = fetch_quote(sym)

    for a in alerts:
        sym = to_yf_symbol(a["code"])
        q = quotes.get(sym, {})
        last = q.get("last")
        row = {**a, "last": last}
        hits: list[str] = []
        if a.get("active", True) and last is not None:
            if a.get("above") is not None and last >= float(a["above"]):
                hits.append(f"突破 {a['above']:.2f}（現價 {last:.2f}）")
            if a.get("below") is not None and last <= float(a["below"]):
                hits.append(f"跌破 {a['below']:.2f}（現價 {last:.2f}）")
        row["hits"] = hits
        annotated.append(row)
        if hits:
            triggered.append(row)
    return triggered, annotated


def format_alert_message(triggered: list[dict[str, Any]]) -> str:
    if not triggered:
        return "【無敵投顧 AI 監控站】個股警報：本次無觸發。"
    lines = ["【無敵投顧 AI 監控站】個股警報觸發！"]
    for t in triggered:
        head = f"• {display_name(t['code'])}"
        if t.get("owner") and t["owner"] != "—":
            head += f"（訂閱者：{t['owner']}）"
        lines.append(head)
        for h in t.get("hits", []):
            lines.append(f"   - {h}")
        if t.get("note"):
            lines.append(f"   - 備註：{t['note']}")
    return "\n".join(lines)


def send_all_notifications(message: str) -> list[tuple[str, bool, str]]:
    """Send to every configured channel; return (channel, ok, info) per attempt."""
    results: list[tuple[str, bool, str]] = []
    discord_url = st.session_state.get("discord_webhook_url", "")
    line_token = st.session_state.get("line_channel_token", "")
    line_target = st.session_state.get("line_target_id", "")

    if discord_url:
        ok, info = send_discord_webhook(discord_url, message)
        results.append(("Discord", ok, info))
    if line_token and line_target:
        ok, info = send_line_message(line_token, line_target, message)
        results.append(("LINE", ok, info))

    if not results:
        results.append(("—", False, "尚未設定任何通知管道，請至『⚙️ 設定』頁面填寫"))
    return results


# ---------- Sidebar ----------

st.sidebar.title("⚙️ 設定")

raw_tickers = db.get_watchlist_codes()

st.sidebar.markdown(f"**📋 追蹤清單（{len(raw_tickers)} 檔）**")
if raw_tickers:
    st.sidebar.caption("　·　".join(f"{c} {display_name(c)}" if display_name(c) != c else c for c in raw_tickers))
else:
    st.sidebar.warning("追蹤清單為空，請至『⚙️ 設定 → 追蹤清單管理』加入股票")
st.sidebar.caption("👉 新增 / 刪除請至『⚙️ 設定』分頁的『追蹤清單管理』區塊（永久存於 SQLite）")

st.sidebar.markdown("---")
st.sidebar.markdown("**動能突破參數**")
mb_lookback = st.sidebar.slider("回看天數（突破高點）", 5, 60, 20)
mb_vol_mult = st.sidebar.slider("量能放大倍數", 1.0, 4.0, 1.5, 0.1)

st.sidebar.markdown("**量縮回測參數**")
vp_ma = st.sidebar.slider("均線天數", 5, 60, 20)
vp_pullback = st.sidebar.slider("回測觀察天數", 3, 15, 5)
vp_vol_ratio = st.sidebar.slider("量縮比上限", 0.3, 1.0, 0.7, 0.05)

st.sidebar.markdown("---")
period_choice = st.sidebar.selectbox("資料區間", ["3mo", "6mo", "1y", "2y"], index=1)
st.sidebar.caption("🔔 通知管道請至上方『⚙️ 設定』分頁填寫")

# Initialize notification settings — order: ENV var > DB-stored > empty
def _init_cred(state_key: str, env_key: str, db_key: str) -> None:
    if state_key not in st.session_state:
        st.session_state[state_key] = (
            os.getenv(env_key) or db.get_setting(db_key, "")
        )


_init_cred("discord_webhook_url", "DISCORD_WEBHOOK_URL", "discord_webhook_url")
_init_cred("line_channel_token", "LINE_CHANNEL_ACCESS_TOKEN", "line_channel_token")
_init_cred("line_target_id", "LINE_TARGET_ID", "line_target_id")


# ---------- Bulk scan & LINE push (registered with the background scheduler) ----------

def _build_summary_message(rows: list[dict[str, Any]], when_str: str, source: str) -> str:
    if not rows:
        return f"📈【無敵投顧 AI 監控站｜{when_str}｜{source}】\n本次掃描無新觸發訊號。"
    lines = [f"📈【無敵投顧 AI 監控站｜{when_str}｜{source}】", "以下標的已亮起進場訊號："]
    for r in rows:
        lines.append("")
        lines.append(f"• {r['code']} {r['name']}　現價 {r['price']:.2f}")
        for sig in r["signals"]:
            lines.append(f"   - {sig}")
    lines.append("")
    lines.append("（每檔同一訊號每日僅推播一次，可至設定頁重置）")
    return "\n".join(lines)


def bulk_scan_and_notify(force_send: bool = False) -> dict[str, Any]:
    """掃描追蹤清單，把『動能突破』或『進入甜蜜區』的標的彙整成一則 LINE / Discord 訊息推播。

    force_send=True：忽略當日去重，每次都會把所有觸發列出來推送（適合 UI 手動測試）
    force_send=False：自動排程使用，每檔每訊號每日只推播一次
    """
    codes = db.get_watchlist_codes()
    if not codes:
        info = "watchlist empty"
        db.log_scan(0, 0, False, info)
        return {"info": info, "scanned": 0, "triggered": 0, "sent": False}

    new_signals: list[tuple[str, str]] = []  # (code, signal_key)
    triggered_rows: list[dict[str, Any]] = []

    for code in codes:
        sym = to_yf_symbol(code)
        df_scan = fetch_history(sym, period="1y")
        if df_scan.empty:
            continue
        strat = smart_strategy_analysis(df_scan)
        if "error" in strat:
            continue
        mb_r = momentum_breakout(df_scan, lookback=20, vol_mult=1.5)

        sweet = next(z for z in strat["zones"] if z["key"] == "sweet")

        signals: list[str] = []
        if mb_r.get("triggered") and (force_send or not db.has_sent_today(code, "momentum_breakout")):
            signals.append(f"🚀 動能突破（量比 {mb_r.get('vol_ratio', 0):.2f}x，突破 20 日高 {mb_r.get('breakout_high', 0):.2f}）")
            new_signals.append((code, "momentum_breakout"))
        if sweet["in_zone"] and (force_send or not db.has_sent_today(code, "sweet_zone")):
            signals.append(f"🟢 進入甜蜜區（區間 {sweet['low']:.2f} ~ {sweet['high']:.2f}）")
            new_signals.append((code, "sweet_zone"))

        if signals:
            triggered_rows.append({
                "code": code,
                "name": display_name(code),
                "price": strat["current_price"],
                "signals": signals,
            })

    when_str = datetime.now(scheduler.TW_TZ).strftime("%Y-%m-%d %H:%M")
    source = "🤖 自動排程" if not force_send else "🖐 手動觸發"

    if not triggered_rows:
        info = f"scanned {len(codes)}, no new signals"
        db.log_scan(len(codes), 0, False, info)
        return {"info": info, "scanned": len(codes), "triggered": 0, "sent": False}

    message = _build_summary_message(triggered_rows, when_str, source)

    line_token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN") or db.get_setting("line_channel_token", "")
    line_target = os.getenv("LINE_TARGET_ID") or db.get_setting("line_target_id", "")
    discord_url = os.getenv("DISCORD_WEBHOOK_URL") or db.get_setting("discord_webhook_url", "")

    sent_results: list[str] = []
    any_ok = False
    if line_token and line_target:
        ok, info_line = send_line_message(line_token, line_target, message)
        sent_results.append(f"LINE:{'OK' if ok else 'FAIL'}")
        any_ok = any_ok or ok
    else:
        sent_results.append("LINE:no-creds")
    if discord_url:
        ok, info_dc = send_discord_webhook(discord_url, message)
        sent_results.append(f"Discord:{'OK' if ok else 'FAIL'}")
        any_ok = any_ok or ok

    if any_ok and not force_send:
        for code, sig in new_signals:
            db.mark_sent(code, sig)

    summary = f"scanned {len(codes)}, triggered {len(new_signals)}; " + " ".join(sent_results)
    db.log_scan(len(codes), len(new_signals), any_ok, summary)
    return {
        "info": summary, "scanned": len(codes),
        "triggered": len(new_signals), "sent": any_ok,
        "message": message, "rows": triggered_rows,
    }


# Register the scan callable with the scheduler and start the background thread
scheduler.set_scan_callable(bulk_scan_and_notify)
scheduler.start_scheduler()


# ---------- Header ----------

st.title("📈 無敵投顧 AI 監控站")
st.caption(f"資料更新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}　·　資料來源：Yahoo Finance（延遲約 15 分鐘）")

tab_monitor, tab_search, tab_strategy, tab_alerts, tab_settings, tab_about = st.tabs(
    ["📡 即時監控", "🔍 個股搜尋", "🧠 智能策略", "🚨 警報訂閱", "⚙️ 設定", "ℹ️ 關於"]
)


# ---------- Tab: Monitor ----------

with tab_monitor:
    if st.button("🔄 重新整理資料", use_container_width=False):
        st.cache_data.clear()
        st.rerun()

    st.subheader("快照看板")
    cols = st.columns(min(len(raw_tickers), 6) or 1)
    for i, code in enumerate(raw_tickers):
        sym = to_yf_symbol(code)
        q = fetch_quote(sym)
        with cols[i % len(cols)]:
            if q:
                st.metric(
                    label=display_name(code),
                    value=f"{q['last']:.2f}",
                    delta=f"{q['change']:+.2f} ({q['pct']:+.2f}%)",
                )
            else:
                st.metric(label=display_name(code), value="—", delta="無資料")

    st.markdown("---")

    breakout_hits: list[dict[str, Any]] = []
    pullback_hits: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    progress = st.progress(0.0, text="掃描中…")
    for i, code in enumerate(raw_tickers):
        sym = to_yf_symbol(code)
        df = fetch_history(sym, period=period_choice)
        if df.empty:
            rows.append({"代號": code, "名稱": TW_NAME_MAP.get(code, ""), "狀態": "無資料"})
            progress.progress((i + 1) / max(len(raw_tickers), 1))
            continue

        mb = momentum_breakout(df, lookback=mb_lookback, vol_mult=mb_vol_mult)
        vp = volume_shrink_pullback(df, ma_window=vp_ma, pullback_days=vp_pullback, vol_shrink_ratio=vp_vol_ratio)

        if mb["triggered"]:
            breakout_hits.append({"code": code, "sym": sym, "df": df, **mb})
        if vp["triggered"]:
            pullback_hits.append({"code": code, "sym": sym, "df": df, **vp})

        last = df.iloc[-1]
        rows.append({
            "代號": code,
            "名稱": TW_NAME_MAP.get(code, ""),
            "收盤": round(float(last["Close"]), 2),
            "量(張)": int(float(last["Volume"]) / 1000),
            "動能突破": "✅" if mb["triggered"] else "—",
            "量縮回測": "✅" if vp["triggered"] else "—",
            "突破說明": mb.get("reason", ""),
            "回測說明": vp.get("reason", ""),
        })
        progress.progress((i + 1) / max(len(raw_tickers), 1))

    progress.empty()

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("🚀 動能突破監控")
        st.caption(f"條件：收盤突破過去 {mb_lookback} 日高，且成交量 ≥ 均量 × {mb_vol_mult}")
        if breakout_hits:
            for hit in sorted(breakout_hits, key=lambda x: x["score"], reverse=True):
                with st.container(border=True):
                    st.markdown(f"**{display_name(hit['code'])}**　突破強度 {hit['score']:+.2f}%")
                    st.caption(hit["reason"])
                    st.plotly_chart(
                        candlestick_chart(hit["df"].tail(80), display_name(hit["code"])),
                        use_container_width=True,
                        key=f"mb_{hit['code']}",
                    )
        else:
            st.info("目前無符合動能突破條件的標的。")

    with c2:
        st.subheader("🎯 量縮回測雷達")
        st.caption(f"條件：站上 MA{vp_ma}、近 {vp_pullback} 日回測 MA、量能萎縮至 ≤ {vp_vol_ratio}x")
        if pullback_hits:
            for hit in sorted(pullback_hits, key=lambda x: x["vol_ratio"]):
                with st.container(border=True):
                    st.markdown(f"**{display_name(hit['code'])}**　量縮比 {hit['vol_ratio']:.2f}x")
                    st.caption(hit["reason"])
                    st.plotly_chart(
                        candlestick_chart(hit["df"].tail(80), display_name(hit["code"])),
                        use_container_width=True,
                        key=f"vp_{hit['code']}",
                    )
        else:
            st.info("目前無符合量縮回測條件的標的。")

    st.markdown("---")
    st.subheader("📋 全部標的總表")
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🔔 發送訊號通知")
    discord_ready = bool(st.session_state.get("discord_webhook_url"))
    line_ready = bool(st.session_state.get("line_channel_token") and st.session_state.get("line_target_id"))
    status_bits = []
    status_bits.append(f"Discord：{'✅ 已設定' if discord_ready else '⚪️ 未設定'}")
    status_bits.append(f"LINE：{'✅ 已設定' if line_ready else '⚪️ 未設定'}")
    st.caption("　｜　".join(status_bits) + "　（管道請至『⚙️ 設定』頁面填寫）")

    note_cols = st.columns([3, 1])
    with note_cols[0]:
        default_msg_lines = ["【無敵投顧 AI 監控站】訊號通知"]
        if breakout_hits:
            default_msg_lines.append("\n🚀 動能突破：")
            for h in breakout_hits:
                default_msg_lines.append(f"  • {display_name(h['code'])} 收 {h['price']:.2f}（突破強度 {h['score']:+.2f}%）")
        if pullback_hits:
            default_msg_lines.append("\n🎯 量縮回測：")
            for h in pullback_hits:
                default_msg_lines.append(f"  • {display_name(h['code'])} 收 {h['price']:.2f}（量縮 {h['vol_ratio']:.2f}x）")
        if not breakout_hits and not pullback_hits:
            default_msg_lines.append("\n本次掃描無觸發訊號。")
        msg = st.text_area("通知內容", value="\n".join(default_msg_lines), height=180)
    with note_cols[1]:
        st.write("")
        st.write("")
        send_disabled = not (discord_ready or line_ready)
        if st.button(
            "📤 立刻送出",
            type="primary",
            use_container_width=True,
            disabled=send_disabled,
            help="請先到『⚙️ 設定』填寫至少一個通知管道" if send_disabled else None,
        ):
            results = send_all_notifications(msg)
            for channel, ok, info in results:
                (st.success if ok else st.error)(f"[{channel}] {info}")


# ---------- Tab: Search ----------

with tab_search:
    st.subheader("🔍 個股代號查詢")
    st.caption("輸入台股代號（例如 2330、0050），或加上 .TW/.TWO 直接查詢其它市場。")

    sc1, sc2 = st.columns([3, 1])
    with sc1:
        query = st.text_input("股票代號", value="2330", key="search_input")
    with sc2:
        search_period = st.selectbox("區間", ["3mo", "6mo", "1y", "2y", "5y"], index=2, key="search_period")

    if query:
        sym = to_yf_symbol(query)
        df = fetch_history(sym, period=search_period)
        if df.empty:
            st.error(f"找不到 {sym} 的資料，請確認代號是否正確。")
        else:
            q = fetch_quote(sym)
            mc1, mc2, mc3, mc4 = st.columns(4)
            if q:
                mc1.metric("最新價", f"{q['last']:.2f}", f"{q['change']:+.2f} ({q['pct']:+.2f}%)")
            mc2.metric(f"{search_period} 高", f"{df['High'].max():.2f}")
            mc3.metric(f"{search_period} 低", f"{df['Low'].min():.2f}")
            mc4.metric("近5日均量(張)", f"{int(df['Volume'].tail(5).mean() / 1000):,}")

            mb = momentum_breakout(df, lookback=mb_lookback, vol_mult=mb_vol_mult)
            vp = volume_shrink_pullback(df, ma_window=vp_ma, pullback_days=vp_pullback, vol_shrink_ratio=vp_vol_ratio)

            sig_cols = st.columns(2)
            with sig_cols[0]:
                with st.container(border=True):
                    st.markdown(f"### 動能突破：{'✅ 觸發' if mb['triggered'] else '⏸ 未觸發'}")
                    st.caption(mb.get("reason", ""))
            with sig_cols[1]:
                with st.container(border=True):
                    st.markdown(f"### 量縮回測：{'✅ 觸發' if vp['triggered'] else '⏸ 未觸發'}")
                    st.caption(vp.get("reason", ""))

            st.plotly_chart(candlestick_chart(df, f"{display_name(query)} K線圖"), use_container_width=True)
            st.plotly_chart(volume_bar(df.tail(120)), use_container_width=True)

            with st.expander("查看歷史資料"):
                st.dataframe(
                    df[["Date", "Open", "High", "Low", "Close", "Volume"]].tail(60).iloc[::-1],
                    use_container_width=True, hide_index=True,
                )


# ---------- Tab: Smart Strategy ----------

with tab_strategy:
    st.subheader("🧠 AI 智能策略分析儀表板")
    st.caption(
        "上半部會把左側追蹤清單一次跑過全部策略；下半部可針對單一個股做深度分析。"
    )

    # ============================================================
    # 🔭 追蹤清單批量掃描
    # ============================================================
    st.markdown("### 🔭 追蹤清單批量掃描總覽")
    st.caption(
        "一鍵跑過清單裡的每一檔股票，列出哪些已亮起『動能突破 🚀』、進入『量縮回測 🎯』，"
        "以及落在三大買點區間（進攻 🔴 / 防守 🔵 / 甜蜜 🟢）。"
    )

    scan_c1, scan_c2 = st.columns([1, 3])
    with scan_c1:
        bulk_period = st.selectbox(
            "掃描區間", ["6mo", "1y", "2y"], index=1, key="bulk_period",
            help="建議 1 年以上，才足以計算 MA120 半年線",
        )
    with scan_c2:
        st.write("")
        run_bulk = st.button("🚀 開始掃描追蹤清單", type="primary", use_container_width=True)

    if run_bulk:
        scan_rows: list[dict[str, Any]] = []
        scan_details: list[dict[str, Any]] = []
        scan_progress = st.progress(0.0, text="掃描中…")
        for i, code in enumerate(raw_tickers):
            sym = to_yf_symbol(code)
            df_scan = fetch_history(sym, period=bulk_period)
            if df_scan.empty:
                scan_rows.append({
                    "代號": code, "名稱": display_name(code), "現價": None,
                    "🔴 進攻": "—", "🔵 防守": "—", "🟢 甜蜜": "—",
                    "🚀 動能突破": "—", "🎯 量縮回測": "—", "備註": "無資料",
                })
                scan_progress.progress((i + 1) / max(len(raw_tickers), 1), text=f"{code} 無資料")
                continue

            strat = smart_strategy_analysis(df_scan)
            mb_r = momentum_breakout(df_scan, lookback=mb_lookback, vol_mult=mb_vol_mult)
            vp_r = volume_shrink_pullback(df_scan, ma_window=vp_ma, pullback_days=vp_pullback, vol_shrink_ratio=vp_vol_ratio)

            if "error" in strat:
                scan_rows.append({
                    "代號": code, "名稱": display_name(code), "現價": None,
                    "🔴 進攻": "—", "🔵 防守": "—", "🟢 甜蜜": "—",
                    "🚀 動能突破": "✅" if mb_r.get("triggered") else "—",
                    "🎯 量縮回測": "✅" if vp_r.get("triggered") else "—",
                    "備註": strat["error"],
                })
                scan_progress.progress((i + 1) / max(len(raw_tickers), 1), text=f"{code} 資料不足")
                continue

            zones_by_key = {z["key"]: z for z in strat["zones"]}
            agg, dfn, swt = zones_by_key["aggressive"], zones_by_key["defense"], zones_by_key["sweet"]

            def fmt_zone(z: dict[str, Any]) -> str:
                if z["in_zone"]:
                    return "🟢 已亮燈"
                dist = z["distance_pct"]
                arrow = "↓" if dist > 0 else "↑"
                return f"{arrow}{abs(dist):.1f}%"

            scan_rows.append({
                "代號": code,
                "名稱": display_name(code),
                "現價": round(strat["current_price"], 2),
                "🔴 進攻": fmt_zone(agg),
                "🔵 防守": fmt_zone(dfn),
                "🟢 甜蜜": fmt_zone(swt),
                "🚀 動能突破": "✅ 觸發" if mb_r.get("triggered") else "—",
                "🎯 量縮回測": "✅ 觸發" if vp_r.get("triggered") else "—",
                "備註": "",
            })
            scan_details.append({
                "code": code, "sym": sym, "strat": strat,
                "mb": mb_r, "vp": vp_r,
                "any_signal": (
                    agg["in_zone"] or dfn["in_zone"] or swt["in_zone"]
                    or mb_r.get("triggered") or vp_r.get("triggered")
                ),
            })
            scan_progress.progress((i + 1) / max(len(raw_tickers), 1), text=f"{code} 完成")

        scan_progress.empty()

        # ---- Summary metrics ----
        n_attack = sum(1 for d in scan_details if d["strat"]["zones"][0]["in_zone"])
        n_defense = sum(1 for d in scan_details if d["strat"]["zones"][1]["in_zone"])
        n_sweet = sum(1 for d in scan_details if d["strat"]["zones"][2]["in_zone"])
        n_mb = sum(1 for d in scan_details if d["mb"].get("triggered"))
        n_vp = sum(1 for d in scan_details if d["vp"].get("triggered"))

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("掃描檔數", len(raw_tickers))
        m2.metric("🚀 動能突破", n_mb)
        m3.metric("🎯 量縮回測", n_vp)
        m4.metric("🔴 進攻區", n_attack)
        m5.metric("🔵 防守區", n_defense)
        m6.metric("🟢 甜蜜區", n_sweet)

        # ---- Overview table ----
        st.markdown("#### 📋 總覽明細")
        df_scan_table = pd.DataFrame(scan_rows)
        st.dataframe(df_scan_table, use_container_width=True, hide_index=True)

        st.caption(
            "ℹ️ 進攻 / 防守 / 甜蜜欄位顯示『現價距買點中心的距離』；正號（↓）代表現價在區間下方需要拉回，"
            "負號（↑）代表現價在區間上方需要回檔，『🟢 已亮燈』則代表現價已落入該區間。"
        )

        # ---- Highlight cards: any stock with at least one active signal ----
        active = [d for d in scan_details if d["any_signal"]]
        if active:
            st.markdown("#### 🔥 已觸發訊號的標的")
            for d in active:
                strat, mb_r, vp_r = d["strat"], d["mb"], d["vp"]
                zones = strat["zones"]
                lit_tags = []
                if mb_r.get("triggered"):
                    lit_tags.append(f"🚀 動能突破（量比 {mb_r.get('vol_ratio', 0):.2f}x）")
                if vp_r.get("triggered"):
                    lit_tags.append(f"🎯 量縮回測（量比 {vp_r.get('vol_ratio', 0):.2f}）")
                for z in zones:
                    if z["in_zone"]:
                        lit_tags.append(f"{z['emoji']} {z['name']}（{z['low']:.2f}–{z['high']:.2f}）")

                with st.expander(
                    f"**{d['code']} {display_name(d['code'])}**　現價 {strat['current_price']:.2f}　"
                    f"｜　{' ｜ '.join(lit_tags)}",
                    expanded=False,
                ):
                    st.write(f"- 🚀 動能突破：{mb_r.get('reason', '—')}")
                    st.write(f"- 🎯 量縮回測：{vp_r.get('reason', '—')}")
                    for z in zones:
                        flag = "🟢 已落入" if z["in_zone"] else f"距區間中心 {z['distance_pct']:+.2f}%"
                        st.write(
                            f"- {z['emoji']} {z['name']}：{z['low']:.2f} ~ {z['high']:.2f}　|　{flag}"
                        )
        else:
            st.info("目前清單中沒有任何標的觸發策略訊號。可調整左側參數，或等待下次掃描。")

    st.markdown("---")

    # ============================================================
    # 🔍 個股深度分析
    # ============================================================
    st.markdown("### 🔍 個股深度分析")
    st.caption(
        "輸入任何股票代號，系統會自動計算三大買點區間（強勢進攻 / 穩健防守 / 絕對甜蜜），"
        "並在現價落入區間時亮起對應燈號。"
    )

    sg_c1, sg_c2 = st.columns([3, 1])
    with sg_c1:
        sg_query = st.text_input(
            "股票代號", value="2330", key="strategy_input",
            placeholder="例如 2330、0050、AAPL（外國股自動沿用）",
        )
    with sg_c2:
        sg_period = st.selectbox(
            "分析區間", ["6mo", "1y", "2y", "5y"], index=1, key="strategy_period",
            help="建議至少 1 年，才能完整計算半年線（MA120）",
        )

    if sg_query:
        sg_sym = to_yf_symbol(sg_query)
        with st.spinner(f"分析 {sg_sym} 中…"):
            sg_df = fetch_history(sg_sym, period=sg_period)
        if sg_df.empty:
            st.error(f"找不到 {sg_sym} 的資料，請確認代號是否正確。")
        else:
            render_strategy_dashboard(sg_query, sg_df)


# ---------- Tab: Alerts ----------

with tab_alerts:
    st.subheader("🚨 個別股票警報訂閱")
    st.caption(
        "為任何股票設定『突破價』或『跌破價』，按下『立刻檢查』就會即時掃描所有警報，"
        "並把觸發的訊號送到你在『⚙️ 設定』中啟用的通知管道。警報會永久保留在伺服器，"
        "重新整理後仍然存在。"
    )

    # ---- Add new alert ----
    with st.expander("➕ 新增警報", expanded=not load_alerts()):
        with st.form("add_alert_form", clear_on_submit=True):
            ac1, ac2, ac3 = st.columns([1.2, 1, 1])
            with ac1:
                new_code = st.text_input("股票代號", placeholder="例如 2330", key="new_alert_code")
                new_owner = st.text_input("訂閱者（可選）", placeholder="例如 小明", key="new_alert_owner")
            with ac2:
                use_above = st.checkbox("設定突破價（≥）", value=True, key="use_above")
                new_above = st.number_input(
                    "突破價",
                    min_value=0.0, value=0.0, step=0.5, format="%.2f",
                    key="new_alert_above", disabled=not use_above,
                )
            with ac3:
                use_below = st.checkbox("設定跌破價（≤）", value=False, key="use_below")
                new_below = st.number_input(
                    "跌破價",
                    min_value=0.0, value=0.0, step=0.5, format="%.2f",
                    key="new_alert_below", disabled=not use_below,
                )
            new_note = st.text_input("備註（可選）", placeholder="例如：跌破停損出場", key="new_alert_note")
            submitted = st.form_submit_button("✅ 建立警報", type="primary")
            if submitted:
                code_clean = new_code.strip()
                if not code_clean:
                    st.error("請輸入股票代號")
                elif not (use_above or use_below):
                    st.error("請至少勾選一種觸發條件")
                elif use_above and new_above <= 0 and use_below and new_below <= 0:
                    st.error("請輸入有效的觸發價")
                else:
                    above_v = float(new_above) if use_above and new_above > 0 else None
                    below_v = float(new_below) if use_below and new_below > 0 else None
                    add_alert(code_clean, above_v, below_v, new_note, new_owner)
                    st.success(f"已建立 {code_clean} 警報")
                    st.rerun()

    # ---- Active alerts ----
    alerts = load_alerts()
    st.markdown(f"### 📋 目前警報（{len(alerts)} 筆）")

    if not alerts:
        st.info("還沒有任何警報，請在上方『新增警報』中建立第一筆。")
    else:
        if st.button("🔍 立刻檢查所有警報", type="primary"):
            st.cache_data.clear()
            triggered, _ = evaluate_alerts()
            if triggered:
                st.success(f"觸發 {len(triggered)} 筆警報，正在送出通知…")
                msg = format_alert_message(triggered)
                results = send_all_notifications(msg)
                for ch, ok, info in results:
                    (st.success if ok else st.warning)(f"[{ch}] {info}")
                # mark last_triggered
                now_iso = datetime.now().isoformat(timespec="seconds")
                for t in triggered:
                    update_alert(t["id"], last_triggered=now_iso)
                with st.expander("觸發詳情", expanded=True):
                    st.code(msg, language=None)
            else:
                st.info("目前沒有警報觸發。")

        st.markdown("---")
        _, annotated = evaluate_alerts()
        for a in annotated:
            with st.container(border=True):
                hc1, hc2, hc3, hc4, hc5 = st.columns([2, 1.2, 1.2, 1.2, 1])
                with hc1:
                    title = f"**{display_name(a['code'])}**"
                    if a.get("owner") and a["owner"] != "—":
                        title += f"　·　訂閱者：{a['owner']}"
                    st.markdown(title)
                    sub = []
                    if a.get("note"):
                        sub.append(f"📝 {a['note']}")
                    sub.append(f"🆔 {a['id']}　建立於 {a['created_at']}")
                    if a.get("last_triggered"):
                        sub.append(f"上次觸發：{a['last_triggered']}")
                    st.caption("　·　".join(sub))
                with hc2:
                    last = a.get("last")
                    st.metric("現價", f"{last:.2f}" if last is not None else "—")
                with hc3:
                    above = a.get("above")
                    st.metric("突破價 ≥", f"{above:.2f}" if above is not None else "—")
                with hc4:
                    below = a.get("below")
                    st.metric("跌破價 ≤", f"{below:.2f}" if below is not None else "—")
                with hc5:
                    if a.get("hits"):
                        st.markdown("### 🔔")
                        st.caption("已觸發")
                    elif not a.get("active", True):
                        st.markdown("### ⏸")
                        st.caption("暫停")
                    else:
                        st.markdown("### 👀")
                        st.caption("監控中")

                bc1, bc2, _ = st.columns([1, 1, 6])
                with bc1:
                    new_state = not a.get("active", True)
                    label = "▶️ 啟用" if not a.get("active", True) else "⏸ 暫停"
                    if st.button(label, key=f"toggle_{a['id']}", use_container_width=True):
                        update_alert(a["id"], active=new_state)
                        st.rerun()
                with bc2:
                    if st.button("🗑 刪除", key=f"del_{a['id']}", use_container_width=True):
                        delete_alert(a["id"])
                        st.rerun()

                if a.get("hits"):
                    for h in a["hits"]:
                        st.error(f"⚠️ {h}")


# ---------- Tab: Settings ----------

with tab_settings:
    # ============================================================
    # 📋 追蹤清單管理（永久存於 SQLite）
    # ============================================================
    st.subheader("📋 追蹤清單管理")
    st.caption(
        "追蹤清單存放於本地 SQLite 資料庫（`data/app.db`），新增 / 刪除即時生效，重啟也不會消失。"
        "上市股票自動加 `.TW`、上櫃股票請輸入 `代號.TWO`（例如 `8027.TWO`）。"
    )

    current_wl = db.get_watchlist()
    wl_codes = [w["code"] for w in current_wl]

    def _market_kind(code: str) -> str:
        sym = to_yf_symbol(code)
        if sym.endswith(".TWO"):
            return "TWO"
        if sym.endswith(".TW"):
            return "TW"
        return "OTHER"

    n_tw = sum(1 for c in wl_codes if _market_kind(c) == "TW")
    n_two = sum(1 for c in wl_codes if _market_kind(c) == "TWO")
    n_other = sum(1 for c in wl_codes if _market_kind(c) == "OTHER")
    wl_top = st.columns([1, 1, 1, 1])
    wl_top[0].metric("目前追蹤", f"{len(wl_codes)} 檔")
    wl_top[1].metric("上市 .TW", n_tw)
    wl_top[2].metric("上櫃 .TWO", n_two)
    wl_top[3].metric("其他 / 海外", n_other)

    with st.container(border=True):
        st.markdown("##### ➕ 新增追蹤標的")
        add_c1, add_c2, add_c3 = st.columns([2, 3, 1])
        new_code = add_c1.text_input(
            "股票代號", key="wl_new_code", placeholder="例如 2330、8027.TWO、AAPL",
            help="台股純數字代號可直接輸入（自動套用市場別）；上櫃股票請帶 `.TWO`；外國股原樣保留。",
        )
        new_note = add_c2.text_input("備註（可留白）", key="wl_new_note", placeholder="例如『核心持股』")
        add_c3.write("")
        if add_c3.button("加入清單", type="primary", use_container_width=True):
            if new_code.strip():
                ok, msg = db.add_to_watchlist(new_code.strip(), note=new_note.strip())
                (st.success if ok else st.warning)(msg)
                if ok:
                    st.session_state.pop("wl_new_code", None)
                    st.session_state.pop("wl_new_note", None)
                    st.rerun()
            else:
                st.warning("請先輸入股票代號")

        st.markdown("##### 🗑 目前清單（按下『刪除』即移除）")
        if not current_wl:
            st.info("尚未加入任何標的，請先新增。")
        else:
            for w in current_wl:
                row = st.columns([1.2, 2, 3, 1])
                row[0].markdown(f"**`{w['code']}`**")
                row[1].markdown(display_name(w["code"]))
                row[2].markdown(w.get("note", "") or "—")
                if row[3].button("🗑 刪除", key=f"wl_del_{w['code']}", use_container_width=True):
                    if db.remove_from_watchlist(w["code"]):
                        st.success(f"已移除 {w['code']}")
                        st.rerun()

        st.markdown("##### 📥 批量匯入（一次貼多檔，逗號或換行分隔）")
        bulk_c1, bulk_c2 = st.columns([4, 1])
        bulk_text = bulk_c1.text_area(
            "貼上代號清單", key="wl_bulk", height=80,
            placeholder="例如：2454, 2603, 6505.TWO\n或一行一個",
        )
        bulk_c2.write("")
        bulk_c2.write("")
        if bulk_c2.button("📥 全部加入", use_container_width=True):
            tokens = [t.strip().upper() for t in bulk_text.replace("\n", ",").split(",") if t.strip()]
            added, skipped = 0, 0
            for tk in tokens:
                ok, _ = db.add_to_watchlist(tk)
                if ok:
                    added += 1
                else:
                    skipped += 1
            st.success(f"批量匯入完成：新增 {added} 檔，重複略過 {skipped} 檔")
            if added:
                st.session_state.pop("wl_bulk", None)
                st.rerun()

    st.markdown("---")

    # ============================================================
    # 🤖 全天候背景巡邏排程器
    # ============================================================
    st.subheader("🤖 全天候背景巡邏排程器")
    st.caption(
        "伺服器內建一條 daemon 背景執行緒，**即使你關掉瀏覽器分頁，它仍會持續執行**。"
        "在台股開盤時段（週一~週五 09:00–13:30 台北時間）每隔指定分鐘掃描一次清單，"
        "把『動能突破 🚀』與『進入甜蜜區 🟢』的標的彙整成一則 LINE 訊息推播。"
    )

    sch_status = scheduler.get_status()

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("執行緒", "🟢 運作中" if sch_status["alive"] else "🔴 已停止")
    sc2.metric("市場狀態", "📈 開盤中" if sch_status["market_open"] else "⏸ 收盤")
    sc3.metric("台北時間", sch_status["now_taipei"][-8:])
    sc4.metric("上次執行", sch_status["last_run"][-8:] if sch_status["last_run"] != "—" else "—")

    with st.container(border=True):
        ctrl_c1, ctrl_c2 = st.columns([1, 2])
        sched_enabled = ctrl_c1.toggle(
            "啟用自動排程", value=scheduler.is_enabled(), key="sched_enabled_toggle",
            help="關閉後背景執行緒仍存活，但會跳過所有掃描動作",
        )
        if sched_enabled != scheduler.is_enabled():
            scheduler.set_enabled(sched_enabled)
            st.toast(f"排程已{'啟用' if sched_enabled else '停用'}")

        sched_interval = ctrl_c2.slider(
            "掃描間隔（分鐘）", min_value=5, max_value=60,
            value=scheduler.get_interval_minutes(), step=5,
            key="sched_interval_slider",
            help="間隔太短會頻繁打 Yahoo Finance，建議 10~15 分鐘",
        )
        if sched_interval != scheduler.get_interval_minutes():
            scheduler.set_interval(sched_interval)

        st.markdown(
            f"**最後一次執行**：`{sch_status['last_type']}`　·　"
            f"`{sch_status['last_run']}`<br>"
            f"**結果**：{sch_status['last_info']}",
            unsafe_allow_html=True,
        )

        run_c1, run_c2 = st.columns(2)
        if run_c1.button("🚀 立即執行掃描＋推播", type="primary", use_container_width=True,
                         help="立刻執行一次完整掃描，無視開盤時段與當日去重，會把所有亮燈標的全部推播一次"):
            with st.spinner("掃描中…"):
                result = scheduler.run_scan_now(force_send=True)
            if result.get("ok"):
                st.success(f"✅ 完成：{result.get('info')}")
                if result.get("rows"):
                    st.markdown("##### 📨 已彙整推播的訊號：")
                    for r in result["rows"]:
                        st.markdown(f"**{r['code']} {r['name']}**　現價 {r['price']:.2f}")
                        for sig in r["signals"]:
                            st.markdown(f"　- {sig}")
                    with st.expander("📄 完整推播訊息原文"):
                        st.code(result.get("message", ""), language="text")
                else:
                    st.info("本次掃描沒有任何標的觸發『動能突破』或『進入甜蜜區』。")
            else:
                st.error(f"❌ 失敗：{result.get('info')}")

        if run_c2.button("♻️ 重置今日推播去重", use_container_width=True,
                         help="刪除今天已記錄的推播紀錄，下次排程或手動執行會把所有亮燈再推一次"):
            n = db.reset_today_dedup()
            st.success(f"已清除今日 {n} 筆去重紀錄")

    with st.expander("📜 最近 20 次背景掃描紀錄"):
        scans = db.get_recent_scans(limit=20)
        if scans:
            st.dataframe(pd.DataFrame(scans), use_container_width=True, hide_index=True)
        else:
            st.caption("（尚無紀錄）")

    with st.expander("📜 最近 50 筆推播紀錄（每檔每訊號每日只算一次）"):
        notifs = db.get_recent_notifications(limit=50)
        if notifs:
            st.dataframe(pd.DataFrame(notifs), use_container_width=True, hide_index=True)
        else:
            st.caption("（尚無紀錄）")

    st.info(
        "💡 **想要 24/7 真正不間斷？** 目前背景排程在 Streamlit 程式內以 daemon 執行緒運行，"
        "Replit 工作區持續開著時會一直跑。若要關掉電腦也持續監控，請使用 Replit 的『Deploy → "
        "Reserved VM』把這個 app 部署成常駐服務。"
    )

    st.markdown("---")

    # ============================================================
    # 通知管道設定
    # ============================================================
    st.subheader("⚙️ 通知管道設定")
    st.caption(
        "金鑰會自動儲存到本地 SQLite，背景排程也會直接讀取（背景執行緒看不到 session_state）。"
        "你也可以改用環境變數 `DISCORD_WEBHOOK_URL` / `LINE_CHANNEL_ACCESS_TOKEN` / `LINE_TARGET_ID`，環境變數優先。"
    )

    st.markdown("### 💬 Discord Webhook")
    with st.container(border=True):
        st.markdown(
            "**取得方式**：Discord 伺服器 → 編輯頻道 → 整合 → 建立 Webhook → 複製 Webhook URL。"
        )
        st.text_input(
            "Discord Webhook URL",
            key="discord_webhook_url",
            type="password",
            placeholder="https://discord.com/api/webhooks/xxx/yyy",
            help="貼上 Discord Webhook 的完整網址。修改後會自動寫入 SQLite。",
            on_change=lambda: db.set_setting("discord_webhook_url", st.session_state.get("discord_webhook_url", "")),
        )
        dc_col1, dc_col2 = st.columns([1, 3])
        with dc_col1:
            if st.button("🧪 測試 Discord", use_container_width=True, key="test_discord"):
                ok, info = send_discord_webhook(
                    st.session_state.get("discord_webhook_url", ""),
                    "【無敵投顧 AI 監控站】Discord 連線測試成功 ✅",
                )
                (st.success if ok else st.error)(info)
        with dc_col2:
            if st.session_state.get("discord_webhook_url"):
                st.success("已填寫 Discord Webhook")
            else:
                st.info("尚未填寫")

    st.markdown("### 💚 LINE Messaging API")
    with st.container(border=True):
        st.markdown(
            "**取得方式**：[LINE Developers Console](https://developers.line.biz/console/) → "
            "建立 Provider → 建立 **Messaging API** Channel → "
            "在『Messaging API』分頁取得 **Channel Access Token**，"
            "並把 Bot 加入要接收訊息的個人 / 群組以取得 **Target ID**。"
        )
        st.caption(
            "ℹ️ LINE Notify 已於 2025/3/31 停止服務，Messaging API 是官方推薦的接替方案。"
        )
        st.text_input(
            "LINE Channel Access Token",
            key="line_channel_token",
            type="password",
            placeholder="貼上長條的 Channel Access Token",
            help="修改後會自動寫入 SQLite，背景排程才看得到。",
            on_change=lambda: db.set_setting("line_channel_token", st.session_state.get("line_channel_token", "")),
        )
        st.text_input(
            "Target ID（User ID / Group ID / Room ID）",
            key="line_target_id",
            placeholder="例如 Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            help="要接收推播的對象 ID。個人為 U 開頭、群組為 C 開頭、聊天室為 R 開頭。修改後會自動寫入 SQLite。",
            on_change=lambda: db.set_setting("line_target_id", st.session_state.get("line_target_id", "")),
        )
        ln_col1, ln_col2 = st.columns([1, 3])
        with ln_col1:
            if st.button("🧪 測試 LINE", use_container_width=True, key="test_line"):
                ok, info = send_line_message(
                    st.session_state.get("line_channel_token", ""),
                    st.session_state.get("line_target_id", ""),
                    "【無敵投顧 AI 監控站】LINE 連線測試成功 ✅",
                )
                (st.success if ok else st.error)(info)
        with ln_col2:
            if st.session_state.get("line_channel_token") and st.session_state.get("line_target_id"):
                st.success("已填寫 LINE Token 與 Target ID")
            elif st.session_state.get("line_channel_token") or st.session_state.get("line_target_id"):
                st.warning("Token 與 Target ID 都填寫後才能送出")
            else:
                st.info("尚未填寫")

    st.markdown("---")
    st.subheader("📤 通知測試")
    test_msg = st.text_area(
        "測試訊息內容",
        value="【無敵投顧 AI 監控站】這是一則測試通知 🚀",
        height=100,
    )
    if st.button("送出測試訊息到所有已設定管道", type="primary"):
        for channel, ok, info in send_all_notifications(test_msg):
            (st.success if ok else st.error)(f"[{channel}] {info}")

    st.markdown("---")
    st.caption(
        "💡 進階：也可以透過環境變數預設這些值 — "
        "`DISCORD_WEBHOOK_URL`、`LINE_CHANNEL_ACCESS_TOKEN`、`LINE_TARGET_ID`。"
    )


# ---------- Tab: About ----------

with tab_about:
    st.markdown("""
### 關於本站

**無敵投顧 AI 監控站** 是一個用來監控台股訊號的個人工具，內建兩大選股策略：

#### 🚀 動能突破監控
當個股**收盤價突破過去 N 日高點**，且**成交量明顯放大**（預設 ≥ 均量 1.5 倍）時觸發。
適合捕捉趨勢起漲、籌碼歸隊的進場時點。

#### 🎯 量縮回測雷達
當個股**站上中期均線**、近期**回測均線**附近，且**量能明顯萎縮**時觸發。
適合在多頭趨勢中尋找「健康整理、再起攻擊」的低風險買點。

#### 🔔 通知功能
原本要使用的 **LINE Notify 已於 2025/3/31 停止服務**。
本站改用兩種替代方案，可同時或擇一啟用：

- **💬 Discord Webhook**：在 Discord 伺服器頻道建立 Webhook，貼上網址即可
- **💚 LINE Messaging API**：到 LINE Developers Console 建立 Messaging API Channel，
  填入 Channel Access Token 與目標 ID（個人 / 群組 / 聊天室）。

請至『⚙️ 設定』分頁填寫對應金鑰，每個瀏覽器分頁的設定彼此獨立。
也可以透過環境變數 `DISCORD_WEBHOOK_URL`、`LINE_CHANNEL_ACCESS_TOKEN`、`LINE_TARGET_ID` 預設。

#### ⚠️ 免責聲明
本工具僅作為**個人研究與交易訊號輔助**，所有資料來自 Yahoo Finance（可能有 15 分鐘延遲），
**不構成任何投資建議**。投資前請自行判斷與承擔風險。
""")
