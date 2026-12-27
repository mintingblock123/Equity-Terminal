
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Equity Terminal",
    page_icon="📈",
    layout="wide"
)

st.sidebar.title("📈 Equity Terminal")

page = st.sidebar.radio(
    "Navigation",
    [
        "Market Overview",
        "Company Analysis",
        "Industry Analysis",
        "Stock Comparison",
        "Risk Analysis"
    ],
    label_visibility="visible"
)


# =====================================================
# 2. LOAD AND CLEAN DATA
# =====================================================

# =====================================================
# 2. LOAD AND CLEAN DATA
# =====================================================

@st.cache_data(ttl=300)
def get_data():

    data = pd.read_csv("stock_data.csv")
    data = pd.read_csv("stock_data.csv")

    data = data.rename(columns={
    "trade_date": "Date",
    "ticker": "Symbol",
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "volume": "Volume"
    })

    # Clean column names
    data.columns = (
        data.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    if data.empty:
        return data

    required_columns = [
        "Date", "Symbol", "Open", "High",
        "Low", "Close", "Volume"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}. "
            f"Available columns: {data.columns.tolist()}"
        )

    # Clean symbols
    data["Symbol"] = (
        data["Symbol"].astype("string").str.strip()
        .str.replace(".NS", "", regex=False)
        .str.replace(".N", "", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace("^", "", regex=False)
    )

    # Convert data types
    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )

    numeric_columns = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    # Remove invalid records
    data = data.dropna(
        subset=["Date", "Symbol", "Close"]
    )

    data = data[
        (data["Symbol"] != "") &
        (data["Close"] > 0)
    ]

    # Remove duplicate company-date records
    data = data.drop_duplicates(
        subset=["Symbol", "Date"],
        keep="last"
    )

    data = data.sort_values(
        ["Symbol", "Date"]
    ).reset_index(drop=True)

    return data


@st.cache_data(ttl=300)
def get_company_master():

    master = pd.read_csv("company_list.csv")

    master.columns = master.columns.astype(str).str.strip()

    master["symbol"] = (
        master["symbol"].astype(str)
        .str.strip()
        .str.replace(".NS", "", regex=False)
        .str.replace(".N", "", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace("^", "", regex=False)
    )

    return master


try:
    sql_df = get_data()
    company_master = get_company_master()

except Exception as e:
    st.error(f"Unable to load CSV data: {e}")
    st.stop()


if sql_df.empty:
    st.error("No valid stock data found in CSV.")
    st.stop()


companies = sorted(
    sql_df["Symbol"].dropna().unique().tolist()
)
# =====================================================
# 3. MARKET OVERVIEW
# =====================================================


# ====================================================
# 1. MARKET OVERVIEW
# ====================================================

if page == "Market Overview":

    st.title("Market Overview")
    st.caption("Universe breadth, equal-weight performance, NIFTY 50 and industry composition.")

    # ---------------- DATE FILTER ----------------

    all_dates = sql_df["Date"].dropna()

    min_date = all_dates.min().date()
    max_date = all_dates.max().date()

    col1, col2 = st.columns([2, 1])

    with col1:
        date_range = st.date_input(
            "Analysis Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

    with col2:
        mover_count = st.slider(
            "Top / Bottom Movers Count",
            min_value=3,
            max_value=10,
            value=5
        )

    if len(date_range) != 2:
        st.info("Select both start and end dates.")
        st.stop()

    start_date, end_date = date_range

    # ---------------- DATA PREPARATION ----------------

    market_df = sql_df.copy()

    market_df = market_df[
        (market_df["Date"].dt.date >= start_date) &
        (market_df["Date"].dt.date <= end_date)
    ].copy()

    # Identify NIFTY 50
    benchmark_symbols = ["NSEI", "NIFTY50", "NIFTY"]

    nifty_df = market_df[
        market_df["Symbol"].isin(benchmark_symbols)
    ].copy()

    # Exclude benchmark from company universe
    company_df = market_df[
        ~market_df["Symbol"].isin(benchmark_symbols)
    ].copy()

    # Calculate company period returns
    company_returns = (
        company_df.sort_values("Date")
        .groupby("Symbol")
        .agg(
            First_Close=("Close", "first"),
            Latest_Close=("Close", "last")
        )
        .reset_index()
    )

    company_returns["Total Return"] = (
        (company_returns["Latest_Close"] /
         company_returns["First_Close"]) - 1
    ) * 100

    company_returns = company_returns.replace(
        [float("inf"), float("-inf")], pd.NA
    ).dropna(subset=["Total Return"])

    company_returns = company_returns[
        company_returns["First_Close"] > 0
    ]

    # Latest daily returns
    daily_data = company_df.sort_values(
        ["Symbol", "Date"]
    ).copy()

    daily_data["Daily Return"] = (
        daily_data.groupby("Symbol")["Close"].pct_change() * 100
    )

    latest = (
        daily_data.groupby("Symbol", group_keys=False)
        .tail(1)
        .dropna(subset=["Daily Return"])
    )

    # ---------------- INDUSTRY DATA ----------------

    industry_master = company_master.copy()

    industry_master["symbol"] = (
        industry_master["symbol"].astype(str).str.strip()
    )

    industry_df = company_returns.merge(
        industry_master,
        left_on="Symbol",
        right_on="symbol",
        how="left"
    )

    industry_df["industry_type"] = (
        industry_df["industry_type"].fillna("Unclassified")
    )

    # ---------------- KPI CALCULATIONS ----------------

    total_companies = company_returns["Symbol"].nunique()

    avg_return = company_returns["Total Return"].mean()

    top_performer = company_returns.loc[
        company_returns["Total Return"].idxmax()
    ]

    worst_performer = company_returns.loc[
        company_returns["Total Return"].idxmin()
    ]

    nifty_return = None

    if not nifty_df.empty:
        nifty_df = nifty_df.sort_values("Date")
        first_nifty = nifty_df["Close"].iloc[0]
        last_nifty = nifty_df["Close"].iloc[-1]

        if first_nifty > 0:
            nifty_return = (
                (last_nifty / first_nifty) - 1
            ) * 100

    # ---------------- KPI DISPLAY ----------------

    st.divider()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Listed Companies",
        total_companies
    )

    c2.metric(
        "Average Universe Return",
        f"{avg_return:.2f}%"
    )

    c3.metric(
        "NIFTY 50 Return",
        f"{nifty_return:.2f}%" if nifty_return is not None else "N/A"
    )

    c4.metric(
        "Top Performer",
        top_performer["Symbol"],
        f"{top_performer['Total Return']:.2f}%"
    )

    c5.metric(
        "Worst Performer",
        worst_performer["Symbol"],
        f"{worst_performer['Total Return']:.2f}%"
    )

    # ---------------- MARKET TREND ----------------

    st.divider()

    st.subheader("Market Trend & Sector Composition")

    # Rebase each company to 100
    company_df = company_df.sort_values(
        ["Symbol", "Date"]
    ).copy()

    company_df["Rebased Price"] = (
        company_df["Close"] /
        company_df.groupby("Symbol")["Close"].transform("first")
    ) * 100

    universe_index = (
        company_df.groupby("Date")["Rebased Price"]
        .mean()
        .reset_index()
    )

    fig_market = go.Figure()

    fig_market.add_trace(go.Scatter(
        x=universe_index["Date"],
        y=universe_index["Rebased Price"],
        name="Equal-Weight Universe",
        mode="lines",
        line=dict(color="#22D3EE", width=2.5)
    ))

    # Rebase NIFTY 50 to 100
    if not nifty_df.empty:
        nifty_df = nifty_df.sort_values("Date").copy()

        nifty_df["Rebased Price"] = (
            nifty_df["Close"] / nifty_df["Close"].iloc[0]
        ) * 100

        fig_market.add_trace(go.Scatter(
            x=nifty_df["Date"],
            y=nifty_df["Rebased Price"],
            name="NIFTY 50",
            mode="lines",
            line=dict(color="#F59E0B", width=2, dash="dash")
        ))

    fig_market.add_hline(
        y=100,
        line_dash="dot",
        line_color="gray"
    )

    fig_market.update_layout(
        title="Market Performance (Rebased = 100)",
        template="plotly_dark",
        height=420,
        hovermode="x unified",
        yaxis_title="Index Level (Base 100)",
        xaxis_title="",
        legend=dict(orientation="h", y=1.1)
    )

    # ---------------- INDUSTRY DISTRIBUTION ----------------

    industry_counts = (
        industry_df.groupby("industry_type")["Symbol"]
        .nunique()
        .reset_index(name="Companies")
    )

    fig_industry = px.pie(
        industry_counts,
        names="industry_type",
        values="Companies",
        hole=0.55,
        title="Industry Distribution"
    )

    fig_industry.update_traces(
        textposition="outside",
        textinfo="value+percent"
    )

    fig_industry.update_layout(
        template="plotly_dark",
        height=420,
        showlegend=True
    )

    col1, col2 = st.columns([1.5, 1])

    with col1:
        st.plotly_chart(
            fig_market,
            use_container_width=True
        )

    with col2:
        st.plotly_chart(
            fig_industry,
            use_container_width=True
        )

    # ---------------- TOP / BOTTOM PERFORMERS ----------------

    st.divider()
    st.subheader("Top & Bottom Performers")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Top Performers")

        top_stocks = company_returns.nlargest(
            mover_count, "Total Return"
        ).sort_values("Total Return")

        fig_top = px.bar(
            top_stocks,
            x="Total Return",
            y="Symbol",
            orientation="h",
            text="Total Return",
            color="Total Return",
            color_continuous_scale="Greens"
        )

        fig_top.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig_top.update_layout(
            template="plotly_dark",
            showlegend=False,
            coloraxis_showscale=False,
            height=400
        )

        st.plotly_chart(fig_top, use_container_width=True)

    with col2:
        st.markdown("#### Bottom Performers")

        bottom_stocks = company_returns.nsmallest(
            mover_count, "Total Return"
        ).sort_values("Total Return", ascending=False)

        fig_bottom = px.bar(
            bottom_stocks,
            x="Total Return",
            y="Symbol",
            orientation="h",
            text="Total Return",
            color="Total Return",
            color_continuous_scale="Reds_r"
        )

        fig_bottom.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig_bottom.update_layout(
            template="plotly_dark",
            showlegend=False,
            coloraxis_showscale=False,
            height=400
        )

        st.plotly_chart(fig_bottom, use_container_width=True)

    # ---------------- INDUSTRY PERFORMANCE ----------------

    st.divider()
    st.subheader("Industry Performance")

    industry_returns = (
        industry_df.groupby("industry_type")["Total Return"]
        .mean()
        .reset_index()
        .sort_values("Total Return")
    )

    fig_sector = px.bar(
        industry_returns,
        x="Total Return",
        y="industry_type",
        orientation="h",
        text="Total Return",
        color="Total Return",
        color_continuous_scale="RdYlGn"
    )

    fig_sector.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig_sector.update_layout(
        template="plotly_dark",
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title="Average Company Return (%)",
        yaxis_title=""
    )

    st.plotly_chart(fig_sector, use_container_width=True)

    # ---------------- DATA TABLE ----------------

    with st.expander("View Market Data"):
        st.dataframe(
            company_returns.sort_values(
                "Total Return", ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 4. COMPANY ANALYSIS
# =====================================================
elif page == "Company Analysis":
    st.title("Company Analysis")
    st.caption("Interactive stock price, OHLC, moving averages and volume analysis.")

# Top filters
    col1, col2, col3, col4 = st.columns([2, 1.5, 0.7, 0.7])

    with col1:
        selected_company = st.selectbox(
        "Select Company / Symbol",
        companies,
        key="analysis_company"
    )

    with col2:
        date_range = st.date_input(
        "Date Range Filter",
        value=(sql_df["Date"].min().date(),
               sql_df["Date"].max().date())
    )

    with col3:
        show_ma20 = st.checkbox("MA 20", value=True)

    with col4:
        show_ma50 = st.checkbox("MA 50", value=True)

# Filter selected company
    df = sql_df[
    sql_df["Symbol"] == selected_company
    ].copy()

    df = df.sort_values("Date")

# Apply date filter
    if len(date_range) == 2:
        start_date, end_date = date_range

        df = df[
        (df["Date"].dt.date >= start_date) &
        (df["Date"].dt.date <= end_date)
        ].copy()

    # ---------------- CALCULATIONS ----------------

    # Daily returns
    df["Daily Returns"] = (
        df["Close"].pct_change() * 100
    )

    # Moving averages
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA200"] = df["Close"].rolling(200).mean()

    # RSI
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain.div(avg_loss.replace(0, np.nan))

    df["RSI"] = 100 - (100 / (1 + rs))

    # Handle periods with gains but no losses
    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "RSI"
    ] = 50

    # Volume calculations
    df["Average Volume"] = df["Volume"].rolling(20).mean()
    df["Price Change"] = df["Close"].diff()

    df["Volume Color"] = np.where(
        df["Price Change"] >= 0,
        "Green",
        "Red"
    )

    # ---------------- COMPANY OVERVIEW ----------------

    st.title("Company Analysis")
    st.subheader(selected_company)

    # ---------------- COMPANY KPI CARDS ----------------

    latest = df.iloc[-1]

    period_high = df["High"].max()
    period_low = df["Low"].min()

    ma20_value = df["Close"].rolling(20).mean().iloc[-1]
    ma50_value = df["Close"].rolling(50).mean().iloc[-1]

    avg_volume = df["Volume"].mean()

    previous_close = df["Close"].iloc[-2] if len(df) >= 2 else latest["Close"]

    daily_return = (
        (latest["Close"] / previous_close) - 1
        ) * 100

    st.divider()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
    "Latest Close",
    f"₹{latest['Close']:,.2f}",
    f"{daily_return:+.2f}%"
)

    c2.metric(
    "Period High",
    f"₹{period_high:,.2f}"
)

    c3.metric(
    "20-Day MA",
    f"₹{ma20_value:,.2f}"
)

    c4.metric(
    "50-Day MA",
    f"₹{ma50_value:,.2f}"
)

    c5.metric(
    "Average Daily Volume",
    f"{avg_volume/100000:.2f} L"
)

    # ---------------- HISTORIC PRICE ----------------
   
# ---------------- PRICE ANALYSIS ----------------

    st.divider()
    st.subheader("Price Analysis")

    chart_type = st.radio(
    "Chart Type",
    ["Candlestick Chart", "Line Chart"],
    horizontal=True
)

    fig = go.Figure()

    if chart_type == "Candlestick Chart":

    # Closing price
        fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="OHLC",
        increasing_line_color="#10B981",
        decreasing_line_color="#EF4444"
    ))

    else:

    # line chart
        fig.add_trace(go.Scatter(
        x=df["Date"],
        y=df["Close"],
        name="Closing Price",
        mode="lines",
        line=dict(color="#22D3EE", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(34,211,238,0.07)"
        
    ))

# Moving Average 20
    if show_ma20:
        fig.add_trace(go.Scatter(
        x=df["Date"],
        y=df["Close"].rolling(20).mean(),
        name="MA 20",
        mode="lines",
        line=dict(color="#F59E0B", width=2)
    ))

# Moving Average 50
    if show_ma50:
        fig.add_trace(go.Scatter(
        x=df["Date"],
        y=df["Close"].rolling(50).mean(),
        name="MA 50",
        mode="lines",
        line=dict(color="#818CF8", width=2, dash="dash")
    ))

    fig.update_layout(
    template="plotly_dark",
    height=500,
    hovermode="x unified",
    xaxis_title="",
    yaxis_title="Price (₹)",
    legend=dict(
        orientation="h",
        y=1.12,
        x=1,
        xanchor="right"
    ),
    margin=dict(t=65, b=30),
    xaxis_rangeslider_visible=False
)

    st.plotly_chart(fig, use_container_width=True)



# ---------------- CANDLESTICK STATISTICS ----------------

    st.divider()

# Intraday range percentage
    df["Intraday Range"] = (
    (df["High"] - df["Low"]) / df["Open"]
) * 100

# Open to Close percentage change
    df["Open Close Change"] = (
    (df["Close"] - df["Open"]) / df["Open"]
) * 100

# Bullish and bearish sessions
    bullish_sessions = (df["Close"] > df["Open"]).sum()
    bearish_sessions = (df["Close"] < df["Open"]).sum()

# Average statistics
    avg_intraday_range = df["Intraday Range"].mean()
    avg_open_close = df["Open Close Change"].abs().mean()

# Display metrics
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
    "Avg Intraday Range",
    f"{avg_intraday_range:.2f}%"
)

    c2.metric(
    "Bullish Sessions (C > O)",
    f"{bullish_sessions}"
)

    c3.metric(
    "Bearish Sessions (C < O)",
    f"{bearish_sessions}"
)

    c4.metric(
    "Avg |Open → Close|",
    f"{avg_open_close:.2f}%"
)


    # ---------------- DAILY RETURNS AND VOLUME ----------------

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Daily % Change")

        returns_df = df.dropna(
            subset=["Daily Returns"]
        ).copy()

        returns_df["Color"] = np.where(
            returns_df["Daily Returns"] >= 0,
            "Green",
            "Red"
        )

        fig_returns = px.bar(
            returns_df,
            x="Date",
            y="Daily Returns",
            color="Color",
            color_discrete_map={
                "Green": "green",
                "Red": "red"
            }
        )

        fig_returns.update_layout(
            xaxis_title="Date",
            yaxis_title="Daily Return (%)",
            showlegend=False
        )

        st.plotly_chart(
            fig_returns,
            use_container_width=True
        )

    with col2:

        st.subheader("Trading Volume")

        fig_volume = go.Figure()

        fig_volume.add_trace(go.Bar(
            x=df["Date"],
            y=df["Volume"],
            name="Daily Volume",
            marker_color=df["Volume Color"].map({
                "Green": "green",
                "Red": "red"
            })
        ))

        fig_volume.add_trace(go.Scatter(
            x=df["Date"],
            y=df["Average Volume"],
            name="20-Day Average",
            mode="lines"
        ))

        fig_volume.update_layout(
            title="Daily Trading Volume vs Average Volume",
            xaxis_title="Date",
            yaxis_title="Volume",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_volume,
            use_container_width=True
        )



    # ---------------- RSI ----------------

    st.divider()
    st.subheader("RSI Analysis")

    fig_rsi = px.line(
        df,
        x="Date",
        y="RSI",
        title="Relative Strength Index"
    )

    fig_rsi.add_hline(
        y=70,
        line_dash="dash",
        line_color="red",
        annotation_text="Overbought"
    )

    fig_rsi.add_hline(
        y=30,
        line_dash="dash",
        line_color="green",
        annotation_text="Oversold"
    )

    fig_rsi.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig_rsi,
        use_container_width=True
    )

    # ---------------- COMPANY DATA DOWNLOAD ----------------

    st.divider()

    st.download_button(
        "Download Company Data",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_company}_analysis.csv",
        mime="text/csv"
    )


# =====================================================
# 5. INDUSTRY ANALYSIS
# =====================================================


# ====================================================
# 3. INDUSTRY ANALYSIS
# ====================================================

elif page == "Industry Analysis":

    st.title("Industry Analysis")
    st.caption("Industry-wise performance, returns and risk comparison.")

    # ---------------- LOAD COMPANY MASTER ----------------

    industry_master = company_master.copy()

    # Normalize symbols in master table
    industry_master["symbol"] = (
        industry_master["symbol"]
        .astype(str)
        .str.replace(".NS", "", regex=False)
        .str.replace(".N", "", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace("^", "", regex=False)
        .str.strip()
    )

    # Merge stock data with industry classification
    industry_df = sql_df.merge(
        industry_master,
        left_on="Symbol",
        right_on="symbol",
        how="inner"
    )

    if industry_df.empty:
        st.error("No matching companies found. Check symbols in company_list.")
        st.stop()

    industry_df = industry_df.sort_values(
        ["Symbol", "Date"]
    ).copy()

    # ---------------- CALCULATE RETURNS ----------------

    industry_df["Daily Return"] = (
        industry_df.groupby("Symbol")["Close"]
        .pct_change() * 100
    )

    company_performance = (
        industry_df.groupby(
            ["industry_type", "Symbol", "company_name"]
        )
        .agg(
            First_Close=("Close", "first"),
            Latest_Close=("Close", "last"),
            Total_Volume=("Volume", "mean"),
            Daily_Return=("Daily Return", "last"),
            Volatility=("Daily Return", "std")
        )
        .reset_index()
    )

    company_performance["Total Return"] = (
        (company_performance["Latest_Close"] /
         company_performance["First_Close"]) - 1
    ) * 100

    company_performance["Annualized Volatility"] = (
        company_performance["Volatility"] * (252 ** 0.5)
    )

    # ---------------- INDUSTRY SUMMARY ----------------

    industry_summary = (
        company_performance.groupby("industry_type")
        .agg(
            Companies=("Symbol", "nunique"),
            Average_Return=("Total Return", "mean"),
            Average_Volatility=("Annualized Volatility", "mean")
        )
        .reset_index()
    )

    # ---------------- KPI CARDS ----------------

    best_industry = industry_summary.loc[
        industry_summary["Average_Return"].idxmax()
    ]

    worst_industry = industry_summary.loc[
        industry_summary["Average_Return"].idxmin()
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Industries",
        industry_summary["industry_type"].nunique()
    )

    c2.metric(
        "Companies Covered",
        company_performance["Symbol"].nunique()
    )

    c3.metric(
        "Best Performing Industry",
        best_industry["industry_type"],
        f"{best_industry['Average_Return']:.2f}%"
    )

    c4.metric(
        "Worst Performing Industry",
        worst_industry["industry_type"],
        f"{worst_industry['Average_Return']:.2f}%"
    )

    # ---------------- INDUSTRY DISTRIBUTION ----------------

    st.divider()
    st.subheader("Industry Distribution")

    col1, col2 = st.columns(2)

    with col1:
        fig_pie = px.pie(
            industry_summary,
            names="industry_type",
            values="Companies",
            hole=0.55
        )

        fig_pie.update_layout(
            template="plotly_dark",
            title="Companies by Industry"
        )

        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_bar = px.bar(
            industry_summary.sort_values("Average_Return"),
            x="Average_Return",
            y="industry_type",
            orientation="h",
            color="Average_Return",
            color_continuous_scale="RdYlGn",
            text="Average_Return"
        )

        fig_bar.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig_bar.update_layout(
            template="plotly_dark",
            title="Industry Returns",
            xaxis_title="Average Total Return (%)",
            yaxis_title="",
            coloraxis_showscale=False
        )

        st.plotly_chart(fig_bar, use_container_width=True)

    # ---------------- INDUSTRY DEEP DIVE ----------------

    st.divider()
    st.subheader("Industry Deep Dive")

    selected_industry = st.selectbox(
        "Select Industry",
        sorted(industry_summary["industry_type"].dropna().unique())
    )

    selected_df = company_performance[
        company_performance["industry_type"] == selected_industry
    ].copy()

    fig_company = px.bar(
        selected_df.sort_values("Total Return"),
        x="Total Return",
        y="Symbol",
        orientation="h",
        color="Total Return",
        color_continuous_scale="RdYlGn",
        text="Total Return"
    )

    fig_company.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig_company.update_layout(
        template="plotly_dark",
        title=f"{selected_industry} - Company Performance",
        xaxis_title="Total Return (%)",
        yaxis_title="",
        coloraxis_showscale=False
    )

    st.plotly_chart(fig_company, use_container_width=True)

    # ---------------- INDUSTRY DATA TABLE ----------------

    st.divider()
    st.subheader("Industry Comparison Table")

    st.dataframe(
        industry_summary.sort_values(
            "Average_Return", ascending=False
        ).round(2),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Company Performance Details")

    st.dataframe(
        selected_df[
            [
                "Symbol",
                "company_name",
                "Total Return",
                "Daily_Return",
                "Annualized Volatility"
            ]
        ].round(2),
        use_container_width=True,
        hide_index=True
    )


    # ---------------- COMPANY DETAILS ----------------

    st.subheader("Company Performance Details")

    st.dataframe(
        selected_df[
        [
            "Symbol",
            "company_name",
            "Total Return",
            "Daily_Return",
            "Annualized Volatility"
        ]
    ].round(2),
    use_container_width=True,
    hide_index=True
)


# =====================================================
# 6. STOCK COMPARISON
# =====================================================

elif page == "Stock Comparison":

    st.title("Stock Comparison")

    selected_companies = st.multiselect(
        "Select Companies to Compare",
        companies,
        default=companies[:min(3, len(companies))]
    )

    if len(selected_companies) < 2:

        st.warning("Select at least two companies to compare.")

    else:

        comparison_df = sql_df[
            sql_df["Symbol"].isin(selected_companies)
        ].copy()

        comparison_df = comparison_df.sort_values("Date")

        # Normalize prices to a base of 100
        comparison_df["Indexed Price"] = (
            comparison_df["Close"] /
            comparison_df.groupby("Symbol")["Close"].transform("first")
        ) * 100

        st.subheader("Normalized Stock Price Comparison")

        fig_comparison = px.line(
            comparison_df,
            x="Date",
            y="Indexed Price",
            color="Symbol",
            title="Stock Performance (Base = 100)"
        )

        fig_comparison.update_layout(
            xaxis_title="Date",
            yaxis_title="Indexed Price",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_comparison,
            use_container_width=True
        )

        # Compare overall returns
        comparison_summary = (
            comparison_df.groupby("Symbol")
            .agg(
                First_Price=("Close", "first"),
                Latest_Price=("Close", "last")
            )
            .reset_index()
        )

        comparison_summary["Total Return (%)"] = (
            (
                comparison_summary["Latest_Price"] /
                comparison_summary["First_Price"]
            ) - 1
        ) * 100

        st.subheader("Overall Performance")

        st.dataframe(
            comparison_summary.sort_values(
                "Total Return (%)",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )



# 7. RISK ANALYSIS



# ====================================================
# 7. RISK ANALYSIS
# ====================================================

elif page == "Risk Analysis":

    st.title("Risk Analysis")
    st.caption("Volatility, drawdown, risk-adjusted returns and portfolio risk.")

    # ---------------- DATE FILTER ----------------

    col1, col2 = st.columns([2, 1])

    with col1:
        risk_dates = st.date_input(
            "Analysis Date Range",
            value=(
                sql_df["Date"].min().date(),
                sql_df["Date"].max().date()
            ),
            key="risk_dates"
        )

    with col2:
        risk_free_rate = st.number_input(
            "Annual Risk-Free Rate (%)",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.5
        )

    if len(risk_dates) != 2:
        st.info("Select both dates.")
        st.stop()

    start_date, end_date = risk_dates

    risk_df = sql_df[
        (sql_df["Date"].dt.date >= start_date) &
        (sql_df["Date"].dt.date <= end_date)
    ].copy()

    risk_df = risk_df.sort_values(
        ["Symbol", "Date"]
    )

    # ---------------- IDENTIFY BENCHMARK ----------------

    benchmark_symbols = ["NSEI", "NIFTY50", "NIFTY"]

    nifty_df = risk_df[
        risk_df["Symbol"].isin(benchmark_symbols)
    ].copy()

    stock_df = risk_df[
        ~risk_df["Symbol"].isin(benchmark_symbols)
    ].copy()

    if stock_df.empty:
        st.warning("No company data available for this date range.")
        st.stop()

    # ---------------- INDUSTRY MAPPING ----------------

    industry_master = company_master.copy()

    industry_master["symbol"] = (
        industry_master["symbol"]
        .astype(str)
        .str.strip()
        .str.replace(".NS", "", regex=False)
        .str.replace(".N", "", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace("^", "", regex=False)
    )

    # ---------------- DAILY RETURNS ----------------

    stock_df["Daily Return"] = (
        stock_df.groupby("Symbol")["Close"]
        .pct_change() * 100
    )

    stock_df["Running Peak"] = (
        stock_df.groupby("Symbol")["Close"].cummax()
    )

    stock_df["Drawdown"] = (
        (stock_df["Close"] / stock_df["Running Peak"]) - 1
    ) * 100

    # ---------------- COMPANY RISK METRICS ----------------

    risk_records = []

    for symbol, group in stock_df.groupby("Symbol"):

        group = group.sort_values("Date")

        returns = group["Daily Return"].dropna()

        if len(returns) < 2:
            continue

        daily_vol = returns.std()
        annual_vol = daily_vol * np.sqrt(252)

        total_return = (
            (group["Close"].iloc[-1] /
             group["Close"].iloc[0]) - 1
        ) * 100

        max_drawdown = group["Drawdown"].min()

        # Sharpe Ratio
        daily_rf = risk_free_rate / 252

        excess_returns = returns - daily_rf

        sharpe = (
            excess_returns.mean() / daily_vol * np.sqrt(252)
            if daily_vol > 0 else np.nan
        )

        # Sortino Ratio
        downside_returns = np.minimum(
            returns - daily_rf, 0
        )

        downside_deviation = np.sqrt(
            np.mean(downside_returns ** 2)
        )

        sortino = (
            (returns.mean() - daily_rf) /
            downside_deviation * np.sqrt(252)
            if downside_deviation > 0 else np.nan
        )

        # Value at Risk and Conditional VaR
        var_95 = returns.quantile(0.05)

        cvar_95 = returns[
            returns <= var_95
        ].mean()

        # Bullish sessions
        positive_days = (returns > 0).sum()

        win_rate = (
            positive_days / len(returns)
        ) * 100

        # Average volume
        avg_volume = group["Volume"].mean()

        risk_records.append({
            "Symbol": symbol,
            "Total Return": total_return,
            "Daily Volatility": daily_vol,
            "Annualized Volatility": annual_vol,
            "Maximum Drawdown": max_drawdown,
            "Sharpe Ratio": sharpe,
            "Sortino Ratio": sortino,
            "VaR 95%": var_95,
            "CVaR 95%": cvar_95,
            "Win Rate": win_rate,
            "Average Volume": avg_volume
        })

    risk_summary = pd.DataFrame(risk_records)

    if risk_summary.empty:
        st.warning("Not enough historical data to calculate risk.")
        st.stop()

    # ---------------- INDUSTRY MAPPING ----------------

    risk_summary = risk_summary.merge(
        industry_master[
            ["symbol", "industry_type", "company_name"]
        ],
        left_on="Symbol",
        right_on="symbol",
        how="left"
    )

    risk_summary["industry_type"] = (
        risk_summary["industry_type"].fillna("Unclassified")
    )

    # ---------------- KPI CARDS ----------------

    st.divider()
    st.subheader("Risk Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Companies Analysed",
        risk_summary["Symbol"].nunique()
    )

    c2.metric(
        "Average Annual Volatility",
        f"{risk_summary['Annualized Volatility'].mean():.2f}%"
    )

    c3.metric(
        "Highest Volatility",
        f"{risk_summary['Annualized Volatility'].max():.2f}%"
    )

    c4.metric(
        "Average Max Drawdown",
        f"{risk_summary['Maximum Drawdown'].mean():.2f}%"
    )

    c5.metric(
        "Average Sharpe Ratio",
        f"{risk_summary['Sharpe Ratio'].mean():.2f}"
    )

    # ---------------- VOLATILITY & DRAWDOWN ----------------

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Annualized Volatility by Company")

        volatility_df = risk_summary.sort_values(
            "Annualized Volatility"
        )

        fig_vol = px.bar(
            volatility_df,
            x="Annualized Volatility",
            y="Symbol",
            orientation="h",
            text="Annualized Volatility",
            color="Annualized Volatility",
            color_continuous_scale="YlOrRd"
        )

        fig_vol.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig_vol.update_layout(
            template="plotly_dark",
            height=500,
            showlegend=False,
            coloraxis_showscale=False,
            yaxis_title=""
        )

        st.plotly_chart(
            fig_vol,
            use_container_width=True
        )

    with col2:

        st.subheader("Maximum Drawdown by Company")

        drawdown_df = risk_summary.sort_values(
            "Maximum Drawdown",
            ascending=False
        )

        fig_dd = px.bar(
            drawdown_df,
            x="Maximum Drawdown",
            y="Symbol",
            orientation="h",
            text="Maximum Drawdown",
            color="Maximum Drawdown",
            color_continuous_scale="Reds_r"
        )

        fig_dd.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig_dd.update_layout(
            template="plotly_dark",
            height=500,
            showlegend=False,
            coloraxis_showscale=False,
            yaxis_title=""
        )

        st.plotly_chart(
            fig_dd,
            use_container_width=True
        )

    # ---------------- RISK VS RETURN FRONTIER ----------------

    st.divider()
    st.subheader("Risk vs. Return Frontier — All Active Companies")

    fig_frontier = px.scatter(
        risk_summary,
        x="Annualized Volatility",
        y="Total Return",
        color="industry_type",
        size="Average Volume",
        hover_name="Symbol",
        hover_data={
            "Sharpe Ratio": ":.2f",
            "Maximum Drawdown": ":.2f",
            "Total Return": ":.2f",
            "Annualized Volatility": ":.2f"
        },
        title="Risk vs Return"
    )

    fig_frontier.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    fig_frontier.update_layout(
        template="plotly_dark",
        height=550,
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Total Return (%)"
    )

    st.plotly_chart(
        fig_frontier,
        use_container_width=True
    )


    # ---------------- COMPANY DEEP DIVE ----------------

    st.divider()
    st.subheader("Individual Company Risk Analysis")

    selected_risk_company = st.selectbox(
        "Select Company for Detailed Risk Analysis",
        sorted(risk_summary["Symbol"].unique()),
        key="risk_detail_company"
    )

    detail_df = stock_df[
        stock_df["Symbol"] == selected_risk_company
    ].copy()

    detail_df = detail_df.sort_values("Date")

    detail_df["Rolling Volatility"] = (
        detail_df["Daily Return"]
        .rolling(20)
        .std() * np.sqrt(252)
    )

    detail_df["Cumulative Return"] = (
        (1 + detail_df["Daily Return"].fillna(0) / 100)
        .cumprod()
    )

    detail_df["Running Return Peak"] = (
        detail_df["Cumulative Return"].cummax()
    )

    detail_df["Drawdown"] = (
        (detail_df["Cumulative Return"] /
         detail_df["Running Return Peak"]) - 1
    ) * 100

    col1, col2 = st.columns(2)

    with col1:

        fig_rolling = px.line(
            detail_df,
            x="Date",
            y="Rolling Volatility",
            title="20-Day Rolling Annualized Volatility"
        )

        fig_rolling.update_layout(
            template="plotly_dark",
            yaxis_title="Volatility (%)"
        )

        st.plotly_chart(
            fig_rolling,
            use_container_width=True
        )

    with col2:

        fig_drawdown = px.area(
            detail_df,
            x="Date",
            y="Drawdown",
            title="Historical Drawdown"
        )

        fig_drawdown.update_layout(
            template="plotly_dark",
            yaxis_title="Drawdown (%)"
        )

        st.plotly_chart(
            fig_drawdown,
            use_container_width=True
        )

    # ---------------- DAILY RETURN DISTRIBUTION ----------------

    fig_distribution = px.histogram(
        detail_df.dropna(subset=["Daily Return"]),
        x="Daily Return",
        nbins=40,
        title=f"{selected_risk_company} - Daily Return Distribution"
    )

    fig_distribution.add_vline(
        x=detail_df["Daily Return"].quantile(0.05),
        line_dash="dash",
        line_color="red",
        annotation_text="5% VaR"
    )

    fig_distribution.update_layout(
        template="plotly_dark",
        xaxis_title="Daily Return (%)",
        yaxis_title="Frequency"
    )

    st.plotly_chart(
        fig_distribution,
        use_container_width=True
    )

    # ---------------- COMPLETE RISK TABLE ----------------

    st.divider()
    st.subheader("Company Risk Metrics")

    st.dataframe(
        risk_summary[
            [
                "Symbol",
                "industry_type",
                "Total Return",
                "Annualized Volatility",
                "Maximum Drawdown",
                "Sharpe Ratio",
                "Sortino Ratio",
                "VaR 95%",
                "CVaR 95%",
                "Win Rate"
            ]
        ].round(2).sort_values(
            "Sharpe Ratio",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    # ---------------- DOWNLOAD ----------------

    st.download_button(
        "Download Risk Analysis",
        data=risk_summary.to_csv(index=False).encode("utf-8"),
        file_name="company_risk_analysis.csv",
        mime="text/csv"
    )

