# utils/data_fetcher.py
import os
import requests
import yfinance as yf
import pandas as pd
import time
import numpy as np
from FinMind.data import DataLoader
from datetime import datetime, timedelta, timezone

# ==============================================================================
# 📌 錢塘潮選股系統 - 指標規格註冊表 (Indicator Spec Registry)
# ==============================================================================
# 設計說明：
# 1. 字典 Key：資料庫/預處理產出的英文原名 (如 'close', 'taiex_EMA60_slope')
# 2. 字典 Value：二元組 Tuple (中文欄位名稱, 小數位數精度)
#    - 精度為 None : 原樣輸出 (適用於日期、股票代號、名稱、分類標籤)
#    - 精度為 0    : 格式化為整數 int (適用於成交張數、張數增減、打底天數)
#    - 精度為 2    : 浮點數保留 2 位小數 (適用於價格、金額、乖離率、百分比)
#    - 精度為 4    : 浮點數保留 4 位小數 (適用於 OLS 斜率、均線斜率)
# ==============================================================================

# ------------------------------------------------------------------------------
# 【類別 A1】：個股FinMind 原生價量籌碼 (API Direct), 100% 對應資料庫原始 API 欄位
# ------------------------------------------------------------------------------
FINMIND_SPECS = {
    # --- 個股基礎資訊與當日價量 ---
    "date": ("日期", None),
    "stock_id": ("股票代號", None),
    "open": ("開盤價", 2),
    "max": ("最高價", 2),
    "min": ("最低價", 2),
    "close": ("今日收盤", 2),
    "spread": ("漲跌價差", 2),
    "change_pct": ("當日漲跌幅(%)", 2),
    "Trading_Volume": ("成交股數", 0),
    "Trading_money": ("成交金額", 0),
    "Trading_turnover": ("成交筆數", 0),
    
    # --- 當日三大法人買賣超 (原生 API 股數/張數) ---
    "Foreign_Investor": ("外資買超(股)", 0),
    "Investment_Trust": ("投信買超(股)", 0),
    "Dealer_self": ("自營商買超(股)", 0),
    "Foreign_Dealer_Self": ("外資自營商買超(股)", 0),
    "Dealer_Hedging": ("自營商避險買超(股)", 0),
    
    # --- 當日信用交易餘額 (原生 API 張數) ---
    "MarginPurchaseTodayBalance": ("融資餘額(張)", 0),
    "ShortSaleTodayBalance": ("融券餘額(張)", 0),
}

# ------------------------------------------------------------------------------
# 【類別 A2】：大盤風控與環境位階規格註冊表 (統一以 taiex_ 為 Key 前綴)
# ------------------------------------------------------------------------------
MARKET_SPECS = {
    # --- 大盤當日指數與漲跌幅 ---
    "taiex_close": ("大盤收盤價", 2),
    "taiex_change_pct": ("大盤當日漲跌幅(%)", 2),
    
    # --- 大盤各均線乖離率 ---
    "taiex_ma20_bias_pct": ("大盤月線乖離率(%)", 2),
    "taiex_ma60_bias_pct": ("大盤季線乖離率(%)", 2),
    "market_ma60_bias": ("大盤季線乖離率(%)", 2),     # 簡稱相容
    "taiex_ema60_bias_pct": ("大盤EMA60乖離率(%)", 2),
    "taiex_ma240_bias_pct": ("大盤年線乖離率(%)", 2),
    "market_ma240_bias": ("大盤年線乖離率(%)", 2),    # 簡稱相容
    "taiex_ma60_ma240_bias_pct": ("大盤季線與年線乖離率(%)", 2),
    
    # --- 🌟 最高層級大盤風控開關：EMA60 季線斜率 (保留 4 位小數) ---
    "taiex_EMA60_slope": ("大盤EMA60斜率", 4),
    
    # --- 大盤 MA 與 EMA 均線指數 ---
    "taiex_MA20": ("大盤MA20月線", 2),
    "taiex_MA60": ("大盤MA60季線", 2),
    "taiex_MA120": ("大盤MA120半年線", 2),
    "taiex_MA240": ("大盤MA240年線", 2),
    "taiex_EMA20": ("大盤EMA20", 2),
    "taiex_EMA60": ("大盤EMA60", 2),
    "taiex_EMA120": ("大盤EMA120", 2),
    "taiex_EMA240": ("大盤EMA240", 2),
    
    # --- 大盤位階狀態標記 ---
    "taiex_status": ("大盤位階標記", None),   # 如 '大盤>MA60'
    "market_status": ("大盤位階", None),      # 簡稱相容
}

def fetch_and_process_market_data(
    api_client, start_date: str, end_date: str, stock_id: str = "TAIEX"
) -> pd.DataFrame:
  """擷取大盤 (TAIEX) 歷史數據並計算多週期 EMA 與 MA (SMA) 均線，回傳 pd.DataFrame。

  支援 FinMind DataLoader (taiwan_stock_daily) 及通用 API 介面。
  """
  # 優先呼叫 FinMind DataLoader 的原生 API 方法 taiwan_stock_daily
  df_market = api_client.taiwan_stock_daily(
      stock_id=stock_id, start_date=start_date, end_date=end_date
  )

  if df_market is None or df_market.empty:
    raise ValueError(
        f"無法擷取大盤代號 [{stock_id}] 的資料，請檢查 API 狀態或日期區間。"
    )

  df = df_market.copy()

  # 確保按日期升冪排序
  df["date"] = pd.to_datetime(df["date"])
  df = df.sort_values("date").reset_index(drop=True)

  # 確保數值型別正確
  df["taiex_close"] = df["close"].astype(float)

  # =========================================================================
  # 1. 原始計算：多週期大盤趨勢 EMA 均線 (20, 60, 120, 240 日)
  # =========================================================================
  df["taiex_EMA20"] = df["taiex_close"].ewm(span=20, adjust=False).mean()
  df["taiex_EMA60"] = df["taiex_close"].ewm(span=60, adjust=False).mean()
  df["taiex_EMA120"] = df["taiex_close"].ewm(span=120, adjust=False).mean()
  df["taiex_EMA240"] = df["taiex_close"].ewm(span=240, adjust=False).mean()

  df["taiex_EMA60_slope"] = df["taiex_EMA60"].diff(5)
  df["taiex_EMA60_slope_pct"] = df["taiex_EMA60"].diff(5) / df["taiex_EMA60"] * 100.0  # %/5日

  # =========================================================================
  # 🌟 2. 長線回測新增大盤指標 (全數附加於原始 EMA 計算後方)
  # =========================================================================
  # (1) 簡單移動平均線 (SMA: MA20, MA60, MA120, MA240)
  df["taiex_MA20"] = df["taiex_close"].rolling(window=20, min_periods=1).mean()
  df["taiex_MA60"] = df["taiex_close"].rolling(window=60, min_periods=1).mean()
  df["taiex_MA120"] = df["taiex_close"].rolling(window=120, min_periods=1).mean()
  df["taiex_MA240"] = df["taiex_close"].rolling(window=240, min_periods=1).mean()

  # (2) 大盤當日漲跌幅 (%)
  df["taiex_change_pct"] = df["taiex_close"].pct_change() * 100.0

  # (3) 大盤月線 (MA20) 乖離率 (%)
  df["taiex_ma20_bias_pct"] = ((df["taiex_close"] - df["taiex_MA20"]) / df["taiex_MA20"]) * 100.0
 
  # (3) 大盤季線 (MA60 & EMA60) 乖離率 (%)
  df["taiex_ma60_bias_pct"] = ((df["taiex_close"] - df["taiex_MA60"]) / df["taiex_MA60"]) * 100.0
  df["taiex_ema60_bias_pct"] = (
      (df["taiex_close"] - df["taiex_EMA60"]) / df["taiex_EMA60"]
  ) * 100.0

  # (3) 大盤年線 (MA240) 乖離率 (%)
  df["taiex_ma240_bias_pct"] = ((df["taiex_close"] - df["taiex_MA240"]) / df["taiex_MA240"]) * 100.0

  # (3) 大盤季線（MA60）與年線 (MA240) 乖離率 (%)
  df["taiex_ma60_ma240_bias_pct"] = ((df["taiex_MA60"] - df["taiex_MA240"]) / df["taiex_MA240"]) * 100.0


  # 計算大盤 52 週最高價與大盤 52 週位階 (%)
  df["taiex_high_52w"] = (
    df["taiex_close"].rolling(window=240, min_periods=30).max()
  )

  
  df["taiex_dist_to_52w_high_pct"] = (
    (df["taiex_close"] - df["taiex_high_52w"])
    / df["taiex_high_52w"]
  ) * 100.0

  print(f"df['taiex_high_52w'] : {df['taiex_high_52w'].iloc[0]} | df['taiex_dist_to_52w_high_pct'] : {df['taiex_dist_to_52w_high_pct'].iloc[0]}")
    

  return df


# =============================================================================
# 2. 資料結構轉換函數 (DataFrame -> 秒查 Dictionary)
# =============================================================================
def build_market_dict(df_market_processed: pd.DataFrame) -> dict:
  """將計算完成的大盤 DataFrame 轉換為以 'YYYY-MM-DD' 為 Key 的秒查字典。"""
  df = df_market_processed.copy()
  df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")

  # 🌟 包含原始 EMA 欄位，並擴充 SMA MA、當日漲跌幅與季線乖離率
  target_cols = [
      "taiex_ma20_bias_pct",
      "taiex_ma60_bias_pct",
      "taiex_ma240_bias_pct",
      "taiex_ma60_ma240_bias_pct"
  ]


  target_cols = [
    "taiex_close",                # 大盤收盤價
    "taiex_change_pct",           # 大盤當日漲跌幅 (%)
    "taiex_EMA60_slope",          # 大盤 EMA60 季線斜率 (5日差值/OLS)
    "taiex_EMA60_slope_pct",      # 大盤 EMA60 季線斜率 (%/5日)
    "taiex_ema60_bias_pct",       # 大盤 EMA60 季線乖離率 (%)
      
    "taiex_EMA20",                # 大盤 EMA20 指數平滑均線
    "taiex_EMA60",                # 大盤 EMA60 指數平滑季線
    "taiex_EMA120",               # 大盤 EMA120 指數平滑半年線
    "taiex_EMA240",               # 大盤 EMA240 指數平滑年線
    "taiex_MA20",                 # 大盤 MA20 算術平均月線
    "taiex_MA60",                 # 大盤 MA60 算術平均季線
    "taiex_MA120",                # 大盤 MA120 算術平均半年線
    "taiex_MA240",                # 大盤 MA240 算術平均年線

    "taiex_ma20_bias_pct",        # 大盤月線 (20日) 乖離率 (%)
    "taiex_ma60_bias_pct",        # 大盤季線 (60日) 乖離率 (%)
    "taiex_ma240_bias_pct",       # 大盤年線 (240日) 乖離率 (%)
    "taiex_ma60_ma240_bias_pct",  # 大盤季線與年線乖離率 (%)
    "taiex_high_52w",             # 大盤52周高點
    "taiex_dist_to_52w_high_pct", # 大盤距52周高點 (%)
]
    
  # 轉為字典結構以利 O(1) 複雜度查詢
  return df.set_index("date_str")[target_cols].to_dict(orient="index")

# =============================================================================
# 3. 高階封裝函數 (主程式直接呼叫此函數即可，一步到位)
# =============================================================================
def fetch_market_ema_dict(api_client, start_date: str, end_date: str, stock_id: str = "TAIEX") -> dict:
    """
    主程式對接專用高階介面：
    內部自動呼叫 fetch_and_process_market_data 與 build_market_dict，
    一步到位直接回傳大盤快查字典。
    """
    df_market = fetch_and_process_market_data(api_client=api_client, start_date=start_date, end_date=end_date, stock_id=stock_id)
    market_dict = build_market_dict(df_market)
    return market_dict

def fm_dataloader_for_institutional_investors():    
    
    print("📡 fm_dataloader_for_institutional_investors (FINMIND_ACCESS_TOKEN_SHANGKUO0224)-----------------------")
    finmindtoken = os.getenv("FINMIND_ACCESS_TOKEN_SHANGKUO0224")    
    dl = DataLoader(token=finmindtoken)    
    return dl

def fm_dataloader_for_margin_purchase_short_sale():
    
    print("📡 fm_dataloader_for_margin_purchase_short_sale (FINMIND_ACCESS_TOKEN_0927)-----------------------")
    finmindtoken = os.getenv("FINMIND_ACCESS_TOKEN_0927")    
    dl = DataLoader(token=finmindtoken)    
    return dl


def get_stock_name_dict():
    """獲取全市場基本資訊名稱字典"""
    finmindtoken = os.getenv("FINMIND_ACCESS_TOKEN")    
    dl = DataLoader(token=finmindtoken)
    df_info = dl.taiwan_stock_info()
    return dict(zip(df_info['stock_id'], df_info['stock_name'])), dl

def fm_fetch_all_stocks_old(dl, stock_ids: list, start_date: str, end_date: str) -> pd.DataFrame:
    """抓取 FinMind 還原 K 線資料 (taiwan_stock_price_adj)"""
    all_data = []
    print(f"📡 串聯抓取 {len(stock_ids)} 檔股票之還原 K 線資料...")
    
    for sid in stock_ids:
        try:
            df = dl.taiwan_stock_price_adj(stock_id=sid, start_date=start_date, end_date=end_date)
            if df is None or df.empty:
                df = dl.taiwan_stock_daily(stock_id=sid, start_date=start_date, end_date=end_date)
                print(f"sid:{sid} fm  taiwan_stock_daily--非還原K線------------------------------------")
            else:
                print(f"sid:{sid} fm  taiwan_stock_daily--還原K線------------------------------------")
                
            if df is not None and not df.empty:
                all_data.append(df)
            time.sleep(1.0)
        except Exception as e:
            print(f"⚠️ 抓取 {sid} 還原 K 線失敗: {e}")
            continue
            
    if not all_data:
        return pd.DataFrame()
        
    return pd.concat(all_data, ignore_index=True)

def fetch_finmind_chips(
    stock_ids: list, start_date: str, end_date: str
) -> pd.DataFrame:
    """抓取 FinMind 三大法人與融資融券籌碼資料
    【優化版】將兩個籌碼資料的迴圈完全分開，避免交替請求與頻率限制
    """
    print("📡 正在透過 FinMind「分階段」抓取籌碼與信用交易資料...")

    dl_inst = fm_dataloader_for_institutional_investors()

    inst_records = []
    margin_records = []

    # --- 階段一：專心用 dl_inst 抓取所有股票的三大法人資料 ---
    print(f"👉 階段一：開始抓取 {len(stock_ids)} 檔股票的三大法人資料...")
    for idx, sid in enumerate(stock_ids):
        try:
            df_inst = dl_inst.taiwan_stock_institutional_investors(
                stock_id=sid, start_date=start_date, end_date=end_date
            )
            
            if df_inst is not None and not df_inst.empty:
                # 計算買賣差額 (buy - sell)
                df_inst["net_buy"] = df_inst["buy"] - df_inst["sell"]

                # 以 FinMind 的 name 欄位作為 Pivot Columns
                df_pivot = df_inst.pivot(
                    index="date", columns="name", values="net_buy"
                ).fillna(0)

                # 提取 FinMind 原生法人欄位
                trust_net = df_pivot.get("Investment_Trust", pd.Series(0, index=df_pivot.index))
                dealer_self = df_pivot.get("Dealer_self", pd.Series(0, index=df_pivot.index))

                # 計算主力淨買賣
                df_pivot["major_net"] = trust_net + dealer_self

                df_chip = df_pivot.reset_index()
                df_chip["stock_id"] = sid
                inst_records.append(df_chip)

            # 拉長間隔，保護 Token 與 IP 頻率
            time.sleep(1.0)

        except Exception as e:
            print(f"⚠️ [法人] 抓取 {sid} 失敗: {e}")
            continue

    # 取得環境變數
    #event_name = os.environ.get("GITHUB_EVENT_NAME")

    #抓取股票數量太多時, 增加抓取時間間隔
    if len(stock_ids) > 110 : 
        time.sleep(60*60.0)

    # 判斷是否為排程
    #if event_name == "schedule":
    #    print("排程啟動")
    #    time.sleep(60*60.0)
    #else:    
    #    print("非排程啟動")
    
    # --- 階段二：專心用 dl_margin 抓取所有股票的融資融券資料 ---
    print(f"👉 階段二：開始抓取 {len(stock_ids)} 檔股票的融資融券資料...")

    dl_margin = fm_dataloader_for_margin_purchase_short_sale()
    
    for idx, sid in enumerate(stock_ids):
        try:
            df_margin = dl_margin.taiwan_stock_margin_purchase_short_sale(
                stock_id=sid, start_date=start_date, end_date=end_date
            )

            if df_margin is not None and not df_margin.empty:
                df_margin_sub = df_margin[[
                    "date",
                    "MarginPurchaseTodayBalance",
                    "ShortSaleTodayBalance",
                    "MarginPurchaseLimit",  # 👈 新增融資限額
                    "ShortSaleLimit",  # 👈 新增融券限額
                ]].copy()
                df_margin_sub["stock_id"] = sid
                margin_records.append(df_margin_sub)

            # 拉長間隔，保護 Token 與 IP 頻率
            time.sleep(1.0)

        except Exception as e:
            print(f"⚠️ [融資融券] 抓取 {sid} 失敗: {e}")
            continue

    # --- 階段三：在本地透過 Pandas 將兩者進行安全合併 ---
    print("🔗 正在彙整與合併法人及信用交易資料...")
    
    df_inst_all = pd.concat(inst_records, ignore_index=True) if inst_records else pd.DataFrame()
    df_margin_all = pd.concat(margin_records, ignore_index=True) if margin_records else pd.DataFrame()

    required_cols = [
        "date",
        "stock_id",
        "Foreign_Investor",
        "Investment_Trust",
        "Dealer_self",
        "major_net",
        "MarginPurchaseTodayBalance",
        "ShortSaleTodayBalance",
        "MarginPurchaseLimit",  # 👈 新增
        "ShortSaleLimit",  # 👈 新增
        "broker_diff",  # 分點預留欄位
    ]

    if not df_inst_all.empty and not df_margin_all.empty:
        result_df = pd.merge(
            df_inst_all, df_margin_all, on=["stock_id", "date"], how="outer"
        )
    elif not df_inst_all.empty:
        result_df = df_inst_all
    elif not df_margin_all.empty:
        result_df = df_margin_all
    else:
        result_df = pd.DataFrame(columns=required_cols)

    # 若某些欄位在某些日期/股票完全沒出現，補 np.nan
    for col in required_cols:
        if col not in result_df.columns:
            result_df[col] = np.nan

    return result_df

def fetch_finmind_chips_old(
    stock_ids: list, start_date: str, end_date: str
) -> pd.DataFrame:
    """抓取 FinMind 三大法人與融資融券籌碼資料
    欄位名稱完全沿用 FinMind 原始名稱與格式
    """
    chip_records = []
    print("📡 正在透過 FinMind 抓取籌碼與信用交易資料...")

    dl_inst = fm_dataloader_for_institutional_investors()
    dl_margin = fm_dataloader_for_margin_purchase_short_sale()

    for sid in stock_ids:
        try:
            df_inst = dl_inst.taiwan_stock_institutional_investors(
                stock_id=sid, start_date=start_date, end_date=end_date
            )
            df_margin = dl_margin.taiwan_stock_margin_purchase_short_sale(
                stock_id=sid, start_date=start_date, end_date=end_date
            )

            df_chip = pd.DataFrame()
            df_margin_sub = pd.DataFrame()

            # --- 1. 處理三大法人資料（保留 FinMind 原始名稱） ---
            if df_inst is not None and not df_inst.empty:
                # 計算買賣差額 (buy - sell)
                df_inst["net_buy"] = df_inst["buy"] - df_inst["sell"]

                # 以 FinMind 的 name 欄位作為 Pivot Columns
                df_pivot = df_inst.pivot(
                    index="date", columns="name", values="net_buy"
                ).fillna(0)

                # 提取 FinMind 原生法人欄位
                #外資
                foreign_net = df_pivot.get(
                    "Foreign_Investor", pd.Series(0, index=df_pivot.index)
                )
                
                #外資自營商
                foreign_dealer_self = df_pivot.get(
                    "Foreign_Dealer_Self", pd.Series(0, index=df_pivot.index)
                )

                #投信
                trust_net = df_pivot.get(
                    "Investment_Trust", pd.Series(0, index=df_pivot.index)
                )

                #自營商
                dealer_self = df_pivot.get(
                    "Dealer_self", pd.Series(0, index=df_pivot.index)
                )

                #自營商避險
                dealer_hedging = df_pivot.get(
                    "Dealer_Hedging", pd.Series(0, index=df_pivot.index)
                )

                # 計算主力淨買賣（投信 + 自營商自行買賣）這個地方未來要再仔細討論
                df_pivot["major_net"] = trust_net + dealer_self

                df_chip = df_pivot.reset_index()

            # --- 2. 處理融資融券資料（完全保留 FinMind 原始欄位名） ---
            if df_margin is not None and not df_margin.empty:
                # 僅擷取日期與 FinMind 原始信用交易欄位
                df_margin_sub = df_margin[[
                    "date",
                    "MarginPurchaseTodayBalance",
                    "ShortSaleTodayBalance",
                ]].copy()

            # --- 2.5 安全合併法人與信用交易資料 ---
            if not df_chip.empty and not df_margin_sub.empty:
                df_merged = pd.merge(
                    df_chip, df_margin_sub, on="date", how="outer"
                )
            elif not df_chip.empty:
                df_merged = df_chip
            elif not df_margin_sub.empty:
                df_merged = df_margin_sub
            else:
                df_merged = pd.DataFrame()

            # --- 3. 綁定股票代號並存入結果 ---
            if not df_merged.empty:
                df_merged["stock_id"] = sid
                chip_records.append(df_merged)

            time.sleep(0.3)

        except Exception as e:
            print(f"⚠️ 抓取 {sid} 籌碼失敗: {e}")
            continue

    # --- 4. 彙整 DataFrame 與補齊必要欄位（沿用 FinMind 欄位名） ---
    # 這裡包含 FinMind 原生法人名稱與信用交易名稱
    required_cols = [
        "date",
        "stock_id",
        "Foreign_Investor",
        "Investment_Trust",
        "Dealer_self",
        "major_net",
        "MarginPurchaseTodayBalance",
        "ShortSaleTodayBalance",
        "broker_diff",  # 分點預留欄位
    ]

    if chip_records:
        result_df = pd.concat(chip_records, ignore_index=True) if hasattr(pd, 'concat') else pd.concat(chip_records, ignore_index=True)

        # 若某些欄位在某些日期/股票完全沒出現，補 np.nan
        for col in required_cols:
            if col not in result_df.columns:
                result_df[col] = np.nan

        return result_df

    # 若完全無資料，回傳帶有 FinMind 原生欄位結構的空 DataFrame
    return pd.DataFrame(columns=required_cols)

def fm_get_complete_stock_data(dl, stock_records: list, start_date: str, end_date: str) -> pd.DataFrame:
    """
    🌟 高階包裝函數（頂級混合架構）：
    1. 價格與還原 K 線：使用 yfinance (auto_adjust=True) 取得還原價，成交量命名為 yf_volume。
    2. FinMind 補充數據：保留 Trading_Volume，並抓取 Trading_money、Trading_turnover 與 spread。
    3. 籌碼資料：抓取三大法人與融資融券籌碼。
    4. 整合合併與檢核：結合後自動交叉比對 yf_volume 與 Trading_Volume，若差異太大則輸出警告。
    """
    print(f"📡 正在取得共 {len(stock_records)} 檔股票的混合版完整數據（yfinance 還原價 + FinMind 籌碼）...")

    # 直接組合出帶後綴的 yfinance 代號清單 (例如 ['3880.TW', '3529.TWO'])
    yf_tickers = [f"{sid}.{info['yf_suffix']}" for sid, info in stock_records.items()]
    
    # 1. 抓取還原 K 線價格資料 (由 yfinance 負責)
    df_yf = yf_fetch_all_stocks(yf_tickers, start_date, end_date)
    
    if df_yf.empty:
        print("❌ 無法取得 yfinance 價格資料")
        return pd.DataFrame()

    # 將 yfinance 原本的成交量欄位改名為 yf_volume
    for col_candidate in ['Trading_Volume', 'volume']:
        if col_candidate in df_yf.columns:
            df_yf.rename(columns={col_candidate: 'yf_volume'}, inplace=True)
            break

    # 2. 提煉純數字代號串列與 Log 標籤
    stock_ids = list(stock_records.keys())
    
    # 2. 抓取 FinMind 的日成交資訊（保留原始大寫的 Trading_Volume、Trading_money 等）
    fm_daily_records = []
    print("📡 正在透過 FinMind 補充取得 Trading_Volume、Trading_money、Trading_turnover 與 spread 資料...")
    for sid in stock_ids:
        try:
            df_m = dl.taiwan_stock_daily(stock_id=sid, start_date=start_date, end_date=end_date)
            if df_m is not None and not df_m.empty:
                keep_cols = ['date', 'stock_id', 'Trading_Volume', 'Trading_money', 'spread', 'Trading_turnover']
                actual_cols = [c for c in keep_cols if c in df_m.columns]
                
                df_sub = df_m[actual_cols].copy()
                fm_daily_records.append(df_sub)
            time.sleep(0.3)
        except Exception as e:
            print(f"⚠️ 補充抓取 {sid} FinMind 日成交欄位失敗: {e}")
            continue

    df_fm_daily = pd.concat(fm_daily_records, ignore_index=True) if fm_daily_records else pd.DataFrame()
    
    # 3. 抓取三大法人與融資融券籌碼
    df_chips = fetch_finmind_chips(stock_ids, start_date, end_date)

    # 4. 統一日期格式以便後續順利 merge
    df_yf['date'] = pd.to_datetime(df_yf['date']).dt.strftime('%Y-%m-%d')
    if not df_fm_daily.empty:
        df_fm_daily['date'] = pd.to_datetime(df_fm_daily['date']).dt.strftime('%Y-%m-%d')
    if not df_chips.empty:
        df_chips['date'] = pd.to_datetime(df_chips['date']).dt.strftime('%Y-%m-%d')

    # 5. 逐步合併：以 yfinance 價格為基底，併入 FinMind 的 Trading_Volume、金額、週轉率與籌碼
    all_df = df_yf.copy()
    
    if not df_fm_daily.empty:
        #all_df = pd.merge(all_df, df_fm_daily, on=['stock_id', 'date'], how='right')
        all_df = pd.merge(all_df, df_fm_daily, on=['stock_id', 'date'], how='left')
        
    if not df_chips.empty:
        #all_df = pd.merge(all_df, df_chips, on=['stock_id', 'date'], how='right')
        all_df = pd.merge(all_df, df_chips, on=['stock_id', 'date'], how='left')

    # 2. 找出 Trading_Volume 為 NaN 的列 (颱風假或個股停牌/缺檔)
    """
    nan_rows = all_df[all_df['Trading_Volume'].isna()]
    if not nan_rows.empty:
        # 印出警示 log，確保開發者知道哪些日期被剔除了 (避免 API 漏抓被默默吃掉)
        print(f"⚠️ 自動剔除 {len(nan_rows)} 筆無成交量/休市日資料 (例如: {nan_rows['date'].tolist()[:3]})")
    """
    
    # 3. 執行剔除，保持資料純淨
    all_df = all_df.dropna(subset=['close', 'Trading_Volume']).reset_index(drop=True)

    # 6. 🌟 交叉比對成交量：檢查 yf_volume 與 FinMind Trading_Volume 差異是否過大
    if 'yf_volume' in all_df.columns and 'Trading_Volume' in all_df.columns:
        valid_subset = all_df.dropna(subset=['yf_volume', 'Trading_Volume'])
        if not valid_subset.empty:
            diff = (valid_subset['yf_volume'] - valid_subset['Trading_Volume']).abs()
            # 避免分母為 0，將 0 替換為 1 計算相對誤差
            safe_fm_vol = valid_subset['Trading_Volume'].replace(0, 1)
            rel_diff = diff / safe_fm_vol
            
            # 定義門檻：相對誤差 > 5% 且絕對差 > 1,000 股（避免因微小四捨五入誤報）
            mismatch_mask = (rel_diff > 0.05) & (diff > 1000)
            mismatch_count = mismatch_mask.sum()
            
            if mismatch_count > 0:
                print(f"⚠️ 【警告】發現 {mismatch_count} 筆資料的 yf_volume 與 FinMind Trading_Volume 差異太大！")
                mismatch_samples = valid_subset[mismatch_mask][['date', 'stock_id', 'yf_volume', 'Trading_Volume']].head(3)
                print(f"🔍 異常資料範例：\n{mismatch_samples.to_string(index=False)}")
            else:
                print("✅ 成交量交叉驗證通過：yfinance 與 FinMind 數據高度吻合。")

    return all_df

def fm_get_complete_stock_data_old(dl, stock_ids: list, start_date: str, end_date: str) -> pd.DataFrame:
    """
    🌟 高階包裝函數：統一取得 FinMind 還原 K 線 + 籌碼資料並自動合併
    """
    # 1. 抓取 K 線
    #df_daily = fm_fetch_all_stocks(dl, stock_ids, start_date, end_date) 無法抓取還原資料表
    df_daily = yf_fetch_all_stocks(stock_ids, start_date, end_date)
    
    
    if df_daily.empty:
        return pd.DataFrame()

    # 2. 抓取籌碼
    df_chips = fetch_finmind_chips(stock_ids, start_date, end_date)

    # 3. 合併資料
    if not df_chips.empty:
        all_df = pd.merge(df_daily, df_chips, on=['stock_id', 'date'], how='left')
    else:
        all_df = df_daily

    return all_df

def yf_fetch_monitor_stocks(monitor_stocks, days_before=365, days_after=548):
    """
    接收 monitor_stocks (字典列表)，針對每一筆資料的股票代號與觸發日期，
    自動計算「觸發日期前 days_before 天」到「觸發日期後 days_after 天」的交易資料並進行下載與合併。
    
    :param monitor_stocks: list, 包含股票代號與觸發日期的字典列表
    :param days_before: int, 觸發日期往前推的天數 (預設 365 天，即 1 年)
    :param days_after: int, 觸發日期往後推的天數 (預設 548 天，即約 1 年半)
    """
    all_data = []
    
    print(f"📡 準備處理共 {len(monitor_stocks)} 筆監控股票與觸發日期區間...")
    
    for idx, item in enumerate(monitor_stocks):
        sid = item['代號']
        trigger_date_str = item['觸發日期'] # 格式例如 '2020/5/14'
        
        # 1. 將觸發日期字串轉為 datetime 物件
        trigger_dt = datetime.strptime(trigger_date_str.replace('-', '/'), '%Y/%m/%d')
        
        # 2. 依照傳入的變數計算前後區間天數
        start_dt = trigger_dt - timedelta(days=days_before)
        end_dt = trigger_dt + timedelta(days=days_after)
        
        start_date = start_dt.strftime('%Y-%m-%d')
        # 因為 yfinance 結束日期不包含當天，故需將 end_date 再加 1 天
        end_date_plus_one = (end_dt + timedelta(days=1)).strftime('%Y-%m-%d')
        
        # 3. 處理台股代號後綴
        if str(sid).startswith("^") or "." in str(sid):
            ticker_id = str(sid)
        else:
            ticker_id = f"{sid}.TW"
            
        try:
            # 4. 下載指定區間的股票資料
            df = yf.download(ticker_id, start=start_date, end=end_date_plus_one, progress=False, multi_level_index=False, auto_adjust=True)
            
            if not df.empty:
                df = df.reset_index()
                
                # 附加識別欄位：股票代號與對應的觸發日期
                df['stock_id'] = sid
                df['trigger_date'] = trigger_date_str
                df['name'] = item['名稱'] 
                
                # 5. 欄位名稱標準化
                df.columns = [col.lower().replace(' ', '_') for col in df.columns]
                if 'volume' in df.columns:
                    df.rename(columns={'volume': 'Trading_Volume'}, inplace=True)
                if 'high' in df.columns:
                    df.rename(columns={'high': 'max'}, inplace=True)
                if 'low' in df.columns:
                    df.rename(columns={'low': 'min'}, inplace=True)
                    
                all_data.append(df)
            
            # 避免請求過於頻繁
            time.sleep(1)
            
        except Exception as e:
            print(f"⚠️ 抓取 {ticker_id} (觸發日期: {trigger_date_str}) 失敗: {e}")
            continue
            
    if not all_data:
        print("❌ 未抓取到任何資料")
        return pd.DataFrame()
        
    # 合併所有資料並重置 index
    final_df = pd.concat(all_data, ignore_index=True)
    return final_df


def get_fm_trading_days(start_str, end_str):
    """透過 FinMind API 批次取得指定區間內的台股交易日清單，回傳 Set 集合"""
    url = "https://api.finmindtrade.com/api/v4/data"
    parameters = {
        "dataset": "TaiwanStockTradingDate",
        "start_date": start_str,
        "end_date": end_str,
    }
    
    token = os.getenv("FINMIND_TOKEN")
    if token:
        parameters["token"] = token
        
    try:
        response = requests.get(url, params=parameters)
        result = response.json()
        if result.get("status") == 200 and result.get("data"):
            df_dates = pd.DataFrame(result["data"])
            if 'date' in df_dates.columns:
                return set(pd.to_datetime(df_dates['date']).dt.strftime("%Y-%m-%d"))
    except Exception as e:
        print(f"⚠️ 取得 FinMind 交易日清單失敗: {e}")
        
    return set()

def yf_fetch_all_stocks(ticker_list: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    使用 yfinance 批次抓取 K 線資料
    
    :param ticker_list: list[str], 帶有後綴的 Ticker 清單 (例如 ['[已移除可疑連結]', '6138.TWO', '^TWII'])
    :return: pd.DataFrame, 其 df['stock_id'] 欄位已自動去除後綴，還原為純數字代號 (如 '2377', '6138', '^TWII')
    """
    all_data = []
    print(f"📡 正在抓取 {len(ticker_list)} 檔標的數據...")

    # yfinance 下載 end 日期預設不包含當天，需推延 1 天
    end_date_plus_one = (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

    for ticker in ticker_list:
        ticker = str(ticker).strip()
        if not ticker:
            continue

        try:
            # 直接呼叫匯入的 download 函式
            df = yf.download(
                ticker,
                start=start_date,
                end=end_date_plus_one,
                progress=False,
                multi_level_index=False,
                auto_adjust=True
            )

            if not df.empty:
                df.index = df.index.strftime('%Y-%m-%d')
                df = df.reset_index()

                # 寫回 DataFrame 時去除後綴：'6138.TWO' -> '6138'；大盤 '^TWII' 則保持原樣
                clean_id = ticker if ticker.startswith("^") else ticker.split('.')[0]
                df['stock_id'] = clean_id

                # 欄位名稱標準化
                df.columns = [col.lower().replace(' ', '_') for col in df.columns]
                df.rename(columns={
                    'volume': 'Trading_Volume',
                    'high': 'max',
                    'low': 'min'
                }, inplace=True)

                all_data.append(df)

            time.sleep(1)

        except Exception as e:
            print(f"⚠️ 抓取 {ticker} 失敗: {e}")
            continue

    if not all_data:
        print("❌ 未抓取到任何歷史數據！")
        return pd.DataFrame()

    return pd.concat(all_data, ignore_index=True)


def yf_fetch_all_stocks_old(stock_ids, start_date, end_date):
    """
    將原有的 FinMind 邏輯改為使用 yfinance 取得台股資料
    
    :param stock_ids: list, 例如 ['2330.TW', '2454.TW'] 或 ['2330', '2454']
    :param start_date: str, 格式 'YYYY-MM-DD'
    :param end_date: str, 格式 'YYYY-MM-DD'
    """
    all_data = []
    
    print(f"📡 正在透過 yfinance 抓取 {len(stock_ids)} 檔股票...")
  
    for sid in stock_ids:
        # 自動補齊台股後綴 (若使用者只輸入 2330)
        #ticker_id = f"{sid}.TW" if "." not in str(sid) else sid

        # 🌟 修正：如果是以 '^' 開頭的指數（如 '^TWII'），或是已經帶有 '.' 的代號，就不加 '.TW'
        if str(sid).startswith("^") or "." in str(sid):
            ticker_id = str(sid)
        else:
            ticker_id = f"{sid}.TW"
               
        try:
            # yfinance 下載資料
            # auto_adjust=True 會自動處理除權息調整價

            #因為yfinance抓資料時, 只會抓到end_date的前一天, 故傳入的end_date必須加1天, 再傳入download
            end_date_plus_one = (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d") 
            
            df = yf.download(ticker_id, start=start_date, end=end_date_plus_one, progress=False, multi_level_index=False, auto_adjust=True)
     
            if not df.empty:
                
                df.index = df.index.strftime('%Y-%m-%d') # 先把 Index 轉成字串
                                
                if end_date in df.index:
                    print(f"---{ticker_id} 在 {end_date} 的完整資料 ---")
                    #print(df.loc[end_date])  # 此時 loc[end_date] 還是有效的！
                else:
                    print(f"找不到 {end_date}")
                
                # 重整格式：yfinance 預設 index 是 Date，轉換成欄位方便合併
                df = df.reset_index()          
                
                # 加入股票代碼欄位以便後續辨識
                #df['stock_id'] = sid

                # 修正後：自動將 sid 或 ticker_id 切掉 .TW / .TWO 後綴
                df['stock_id'] = str(sid).split('.')[0]
                
                # 統一欄位名稱為小寫 (符合原本 FinMind 習慣，自由選用)
                df.columns = [col.lower().replace(' ', '_') for col in df.columns]
                df.rename(columns={'volume': 'Trading_Volume'}, inplace=True)
                df.rename(columns={'high': 'max'}, inplace=True)
                df.rename(columns={'low': 'min'}, inplace=True)
        
                all_data.append(df)
            
            # 延遲避免請求過於頻繁
            time.sleep(2)

            #print(f"-----------{df}----------------")
            
        except Exception as e:
            print(f"⚠️ 抓取 {ticker_id} 失敗: {e}")
            continue
            
    if not all_data:
        print("❌ 未抓取到任何資料")
        return pd.DataFrame()
        
    # 合併所有資料並重置 index
    final_df = pd.concat(all_data, ignore_index=True)
    return final_df

def fm_fetch_all_stocks(dl, stock_ids, start_date, end_date):
    all_data = []
    
    print(f"串聯抓取 {len(stock_ids)} 檔股票...")
    
    for sid in stock_ids:
        try:
            # 逐一抓取
            df = dl.taiwan_stock_daily(stock_id=sid, start_date=start_date, end_date=end_date)
            
            if df is not None and not df.empty:
                all_data.append(df)
            
            # 重要：如果您沒有 Token，建議加上微小延遲避免被封鎖
            time.sleep(0.5) 
            
        except Exception as e:
            print(f"⚠️ 抓取 {sid} 失敗: {e}")
            continue
            
    if not all_data:
        return pd.DataFrame()
        
    # 一次性垂直合併所有 Dataframe
    return pd.concat(all_data, ignore_index=True)

def fetch_finmind_chips_suspend(dl, stock_ids: list, start_date: str, end_date: str) -> pd.DataFrame:
    """抓取 FinMind 三大法人、融資融券與分點買賣家數差資料"""
    #沒有抓分點買賣資料的權限, 故只能停用
    chip_records = []
    print(f"📡 正在透過 FinMind 抓取籌碼、信用交易與分點資料...")

    for sid in stock_ids:
        try:
            # 1. 抓取三大法人與融資融券 (可傳入日期區間)
            df_inst = dl.taiwan_stock_institutional_investors(stock_id=sid, start_date=start_date, end_date=end_date)
            df_margin = dl.taiwan_stock_margin_purchase_short_sale(stock_id=sid, start_date=start_date, end_date=end_date)

            df_chip = pd.DataFrame()

            if df_inst is not None and not df_inst.empty:
                df_foreign = df_inst[df_inst['name'].str.contains('Foreign', case=False, na=False)]
                
                #df_foreign_net = df_foreign.groupby('date')['buy'].sum() - df_foreign.groupby('date')['sell'].sum()
                #df_major_net = df_inst.groupby('date')['buy'].sum() - df_inst.groupby('date')['sell'].sum()
                # 轉為張數計算 (除以 1000)
                df_foreign_net = (df_foreign.groupby('date')['buy'].sum() - df_foreign.groupby('date')['sell'].sum()) / 1000
                df_major_net = (df_inst.groupby('date')['buy'].sum() - df_inst.groupby('date')['sell'].sum()) / 1000

                df_chip = pd.DataFrame({
                    'foreign_net': df_foreign_net,
                    'major_net': df_major_net
                }).reset_index()

            if df_margin is not None and not df_margin.empty:
                df_margin_sub = df_margin[['date', 'MarginPurchaseTodayBalance', 'ShortSaleTodayBalance']].copy()
                df_margin_sub.rename(columns={
                    'MarginPurchaseTodayBalance': 'margin_balance',
                    'ShortSaleTodayBalance': 'short_balance'
                }, inplace=True)

                if df_chip.empty:
                    df_chip = df_margin_sub
                else:
                    df_chip = pd.merge(df_chip, df_margin_sub, on='date', how='outer')

            # 2. 抓取最新一日分點明細計算買賣家數差 (使用單日參數 date=end_date)
            df_chip['broker_diff'] = 0  # 預設為 0
            try:
                # 🌟 正確傳入單日參數 date=end_date
                df_broker = dl.taiwan_stock_trading_daily_report(stock_id=sid, date=end_date)
                
                if df_broker is not None and not df_broker.empty:
                    # 判斷欄位名稱 (FinMind 分點欄位通常為 buy/sell 或 buy_volume/sell_volume)
                    buy_col = 'buy' if 'buy' in df_broker.columns else ('buy_volume' if 'buy_volume' in df_broker.columns else None)
                    sell_col = 'sell' if 'sell' in df_broker.columns else ('sell_volume' if 'sell_volume' in df_broker.columns else None)

                    if buy_col and sell_col:
                        buy_brokers = (df_broker[buy_col] > 0).sum()
                        sell_brokers = (df_broker[sell_col] > 0).sum()
                        broker_diff = buy_brokers - sell_brokers

                        # 將最新一天的 broker_diff 填入 df_chip 當天紀錄中
                        df_chip.loc[df_chip['date'] == end_date, 'broker_diff'] = broker_diff
                else:
                    print(f"⚠️ [Fallback] 股票 {sid} 於 {end_date} 無分點日報 (可能未開盤或資料未更新)，'broker_diff' 保持 0")

            except Exception as e_broker:
                print(f"⚠️ [Fallback 觸發] 股票 {sid} 抓取分點日報失敗 (原因: {e_broker})，'broker_diff' 自動降級填補 0")

            # 3. 彙整單檔籌碼紀錄
            if not df_chip.empty:
                df_chip['stock_id'] = sid
                chip_records.append(df_chip)

            time.sleep(0.3)

        except Exception as e:
            print(f"⚠️ 抓取 {sid} 籌碼失敗: {e}")
            continue

    if chip_records:
        return pd.concat(chip_records, ignore_index=True)
    return pd.DataFrame()




def fetch_finmind_chips_old(dl, stock_ids: list, start_date: str, end_date: str) -> pd.DataFrame:
    """抓取 FinMind 三大法人與融資融券籌碼資料，並標準化錢塘潮相關指標
    未來若有分點資料, 則修改此處
    """
    chip_records = []
    print(f"📡 正在透過 FinMind 抓取籌碼與信用交易資料...")

    for sid in stock_ids:
        try:
            df_inst = dl.taiwan_stock_institutional_investors(stock_id=sid, start_date=start_date, end_date=end_date)
            df_margin = dl.taiwan_stock_margin_purchase_short_sale(stock_id=sid, start_date=start_date, end_date=end_date)

            df_chip = pd.DataFrame()

            # --- 1. 處理三大法人資料 ---
            if df_inst is not None and not df_inst.empty:
                # 轉置計算各類別的淨買賣股數  (buy - sell) 
                df_inst['net_lots'] = df_inst['buy'] - df_inst['sell']
                df_pivot = df_inst.pivot(index='date', columns='name', values='net_lots').fillna(0)

                # 精準抓取正統外資
                df_foreign_net = df_pivot.get('Foreign_Investor', pd.Series(0, index=df_pivot.index))

                # 錢塘潮擬真主力：外資 + 投信 + 自營商(自行買賣)，排除 Dealer_Hedging(避險)
                df_trust_net = df_pivot.get('Investment_Trust', pd.Series(0, index=df_pivot.index))
                df_dealer_self = df_pivot.get('Dealer_self', pd.Series(0, index=df_pivot.index))
                
                df_major_net = df_foreign_net + df_trust_net + df_dealer_self

                df_chip = pd.DataFrame({
                    'foreign_net': df_foreign_net,
                    'trust_net': df_trust_net,      # 順便保留投信數據，供備援條件使用
                    'major_net': df_major_net
                }).reset_index()

            # --- 2. 處理融資融券資料 ---
            if df_margin is not None and not df_margin.empty:
                # 僅抽取日期、融資餘額、融券餘額 (保留原欄位名稱)
                df_margin_sub = df_margin[['date', 'MarginPurchaseTodayBalance', 'ShortSaleTodayBalance']].copy()

            if df_chip.empty:
                df_chip = df_margin_sub
            else:
                df_chip = pd.merge(df_chip, df_margin_sub, on='date', how='outer')

            # --- 3. 綁定股票代號並存入結果 ---
            if not df_chip.empty:
                df_chip['stock_id'] = sid
                chip_records.append(df_chip)

            time.sleep(0.3)

        except Exception as e:
            print(f"⚠️ 抓取 {sid} 籌碼失敗: {e}")
            continue

    # --- 4. 彙整 DataFrame 與補齊策略必要欄位 ---
    if chip_records:
        result_df = pd.concat(chip_records, ignore_index=True)
        
        # 確保所有策略必備欄位均存在，無分點/無資料時給予 np.nan（嚴禁補 0）
        required_cols = ['foreign_net', 'trust_net', 'major_net', 'margin_balance', 'short_balance', 'broker_diff']
        for col in required_cols:
            if col not in result_df.columns:
                result_df[col] = np.nan

        return result_df

    # 若完全無資料，回傳帶有標準欄位的空 DataFrame
    empty_cols = ['date', 'stock_id', 'foreign_net', 'trust_net', 'major_net', 'margin_balance', 'short_balance', 'broker_diff']
    return pd.DataFrame(columns=empty_cols)
