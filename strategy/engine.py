#strategy/engine.py
#回測策略引擎
import traceback  # 🌟 補上這個匯入，防止崩潰
import sys
import inspect
import pandas as pd
import numpy as np
from strategy.config import BUY_PARAM_PROFILES
from scipy.stats import linregress

# 1. 自 data_fetcher 匯入 A1 (個股價量籌碼) 與 A2 (大盤風控) 的規格註冊表
from utils.data_fetcher import FINMIND_SPECS, MARKET_SPECS

# ==============================================================================
# 📌 錢塘潮選股系統 - 萬能指標規格與自動轉譯引擎 (Indicator Spec Registry Engine)
# ==============================================================================
# 運作原理說明：
# 1. 字典二元組 Tuple 格式：(中文欄位名稱, 小數點精確度)
#    - None : 原樣輸出 (適用於日期、股票代號、名稱、選股池分類標籤)
#    - 0    : 格式化為整數 int (適用於成交張數、張數增減、打底天數)
#    - 2    : 浮點數保留 2 位小數 (適用於價格、金額、乖離率、百分比)
#    - 4    : 浮點數保留 4 位小數 (適用於 OLS 斜率、均線斜率)
#
# 2. 自動放行與轉譯機制：
#    - 英文 Key ➔ 自動對照 TOTAL_SPECS 進行「提取 ➔ 轉型格式化 ➔ 翻譯成中文標頭」。
#    - 中文 Key ➔ 策略回傳原生的中文說明 (如 "選股公式"、"操作建議")，自動原樣寫入。
#
# 3. 模組分工說明：
#    - FINMIND_SPECS (A1) & MARKET_SPECS (A2) 來自 utils/data_fetcher.py
#    - TECHNICAL_SPECS (B) 於本檔 (strategy/engine.py) 定義
#    - TOTAL_SPECS 融合前述三者，為全系統單點維護的 Master 總對照表
# ==============================================================================

# ------------------------------------------------------------------------------
# 【類別 B】：預處理技術指標、Tbase 起漲特徵與 K 線型態規格註冊表
# ------------------------------------------------------------------------------
TECHNICAL_SPECS = {
    # --- B1. Tbase 發動日定位與觀察期特徵 ---
    "tbase_date": ("Tbase發動日期", None),   # 訊號起漲觸發日
    "t0_date": ("Tbase發動日期", None),      # 別名相容
    "tbase_close": ("Tbase收盤價", 2),       # 起漲日收盤價
    "t0_close": ("Tbase收盤價", 2),          # 別名相容
    "tbase_volume_lots": ("Tbase成交量(張)", 0),
    "t0_vol_lots": ("Tbase成交量(張)", 0),
    "delay_days": ("右側觀察天數", 0),       # Tbase 觀察延遲天數
    "is_resonance": ("量價共振標記", None),   # 量價共振 Bool
    "vol_price_resonance": ("量價共振標記", None),
    
    # --- B2. 輕鬆線、均線與扣抵位階 (價格/乖離率保留2位，斜率保留4位) ---
    "easy_line": ("輕鬆線價格", 2),
    "easy_buy": ("輕鬆買進快線", 2),
    "easy_sell": ("輕鬆賣出慢線", 2),
    "easy_line_bias": ("輕鬆線乖離率(%)", 2),
    "easy_bias": ("輕鬆線乖離率(%)", 2),     # 別名相容
    "easy_line_slope": ("輕鬆線OLS斜率", 4), # OLS 迴歸斜率 (4位精度)
    "easy_ols_slope": ("輕鬆線OLS斜率", 4),  # 別名相容
    "MA5": ("MA5日線", 2),
    "MA10": ("MA10日線", 2),
    "MA20": ("MA20月線", 2),
    "MA60": ("MA60季線", 2),
    "MA120": ("MA120半年線", 2),
    "MA240": ("MA240年線", 2),
    "EMA5": ("EMA5", 2),
    "EMA10": ("EMA10", 2),
    "EMA20": ("EMA20", 2),
    "EMA60": ("EMA60", 2),
    "EMA120": ("EMA120", 2),
    "EMA240": ("EMA240", 2),
    "ma60_bias": ("季線乖離率(%)", 2),
    "ma60_deduct_bias": ("季線扣抵位置(%)", 2),
    "ma60_slope": ("MA60斜率", 4),
    "ma240_bias": ("年線乖離率(%)", 2),
    "ma240_bias_pct": ("年線乖離率(%)", 2),
    "ma240_deduct_bias": ("年線扣抵位置(%)", 2),
    "ma240_slope": ("MA240斜率", 4),
    "is_bull_alignment": ("均線多頭排列", None),
    "ma_tangle_ratio": ("均線糾結度(%)", 2),
    
    # --- B3. K 線型態、均量斜率、KD & MACD 動能 ---
    "body_ratio": ("實體K棒比例(%)", 2),
    "body_ratio_pct": ("實體K棒比例(%)", 2),
    "upper_shadow_ratio": ("上影線比例(%)", 2),
    "upper_shadow_pct": ("上影線比例(%)", 2),
    "is_red_k": ("是否紅K", None),
    "K": ("K值", 2),
    "D": ("D值", 2),
    "dif": ("MACD快線(DIF)", 2),
    "dem": ("MACD慢線(DEM)", 2),
    "osc": ("MACD柱狀體", 2),
    "macd_osc": ("MACD柱狀體", 2),
    "OSC": ("MACD柱狀體", 2),
    "shares_per_trans": ("單筆均張(SPT)", 2), # 大戶籌碼指標
    "vol_ma5_prior": ("前5日均量(張)", 0),
    "vol_ma5": ("前5日均量(張)", 0),
    "vol_ma20_prior": ("前20日均量(張)", 0),
    "vol_ma20": ("前20日均量(張)", 0),
    "vol_ma5_slope_prior_pct": ("前5日均量斜率(%/日)", 2),
    "vol_ma20_slope_prior_pct": ("前5日均量斜率(%/日)", 2),
    "vol_ma5_slope_prior_lots": ("前5日均量斜率(張/日)", 0),
    "vol_ma20_slope_prior_lots": ("前20日均量斜率(張/日)", 0),
    
    # --- B4. 52 週位階、打底天數與策略發動標籤 ---
    "dist_to_52w_high_pct": ("距52週高點(%)", 2),
    "dist_52w_high_val": ("距52週高點(%)", 2),
    "dist_52w_high": ("距52週高點(%)", 2),
    "high_52w": ("52週最高價", 2),
    "low_52w": ("52週最低價", 2),
    "base_consolidation_days": ("打底沉澱天數", 0),
    "base_days": ("打底天數", 0),
    "is_ols_exempt": ("飆股豁免啟動", None),
    "ols_exempt_flag": ("飆股豁免啟動", None),
    "vol_surge_ratio": ("量能爆發倍數", 2),
    "vol_ratio": ("量能爆發倍數", 2),
    "trigger_mode": ("觸發模式", None),
    "mode": ("觸發模式", None),
    "turnover": ("成交金額(億元)", 2),
    "turnover_amount_100m": ("成交金額(億元)", 2),
    "daily_amount_100m": ("成交金額(億元)", 2),
}

# ==============================================================================
# 🌟 全域 Master 總規格對照表 (融合 A1 個股 + A2 大盤 + B 技術面)
# 說明：後續選股引擎將直接使用 TOTAL_SPECS 進行自動欄位提煉與中文化轉譯。
# ==============================================================================
TOTAL_SPECS = {
    **FINMIND_SPECS,
    **MARKET_SPECS,
    **TECHNICAL_SPECS,
}

def _preprocess_technical_indicators(df_single: pd.DataFrame) -> pd.DataFrame:
  """內部輔助函式：針對 FinMind 格式計算技術指標（正宗錢塘潮輕鬆線）、20日均量與成交金額"""
  if df_single is None or df_single.empty:
    return df_single

  df = df_single.copy()

  # =========================================================================
  # 1. 輕鬆線指標計算（更新為錢塘潮正宗演算法）
  # =========================================================================
  # 計算加權價格 Typical Price (FinMind 的最高價為 'max'，最低價為 'min')
  price_weighted = (df['max'] + df['min'] + df['close'] * 2) / 4

  # (1) 輕鬆 B (easy_buy): 短線攻擊快線 - 加權價格 6 EMA
  df['easy_buy'] = price_weighted.ewm(span=6, adjust=False).mean()

  # (2) 輕鬆 S (easy_sell): 長線確認慢線 - 加權價格 24 EMA
  df['easy_sell'] = price_weighted.ewm(span=24, adjust=False).mean()

  # (3) 輕鬆線 (easy_line): 主趨勢濾網線 - 收盤價 12/6 二次平滑 (Double EMA)
  ema_12 = df['close'].ewm(span=12, adjust=False, min_periods=12).mean()
  df['easy_line'] = ema_12.ewm(span=6, adjust=False, min_periods=6).mean()

  # =========================================================================
  # 2. 9日 KD 指標計算 (使用 FinMind 專用欄位：min / max)
  # =========================================================================
  """
  low_min = df['min'].rolling(9).min()
  high_max = df['max'].rolling(9).max()

  denom = high_max - low_min
  denom = denom.replace(0, np.nan)

  rsv = (df['close'] - low_min) / denom * 100
  rsv = rsv.fillna(50)  # 漲跌停無振幅時分母為 0，以 50 替代
  """

  # 2. 9日 KD 指標計算 (未滿 9 天設為 NaN，移除 fillna(50))
  low_min = df['min'].rolling(9, min_periods=9).min()
  high_max = df['max'].rolling(9, min_periods=9).max()
  denom = (high_max - low_min).replace(0, np.nan)
  rsv = (df['close'] - low_min) / denom * 100.0  # 保持 NaN，不使用 fillna(50)

  # 3. 符合台股標準 KD 遞迴算式 (1/3 平滑, adjust=False)
  df['K'] = rsv.ewm(com=2, adjust=False, min_periods=3).mean()
  df['D'] = df['K'].ewm(com=2, adjust=False, min_periods=3).mean()    

  # =========================================================================
  # 4. 第二類策略專用：20日均量與成交金額防線 (使用 FinMind 的 Trading_Volume)
  # =========================================================================
  df['volume_20_ma'] = df['Trading_Volume'].rolling(20).mean()

  # 計算成交金額（若 FinMind 每日股價沒有直接給 amount，用 close * Trading_Volume 計算）
  #df['trading_amount'] = df['close'] * df['Trading_Volume']
  df['trading_amount'] = df['Trading_money']

  # =========================================================================
  # 5. 計算單筆均張 (SPT = (Trading_Volume / 1000) / Trading_turnover)
  # =========================================================================
  if 'Trading_Volume' in df.columns and 'Trading_turnover' in df.columns:
    # 防呆：避免成交筆數為 0 導致除以零
    turnover_safe = df['Trading_turnover'].replace(0, np.nan)
    df['shares_per_trans'] = (df['Trading_Volume'] / 1000) / turnover_safe
    # ❌ 刪除：df['shares_per_trans'] = df['shares_per_trans'].fillna(0)
    # 🟢 保持 NaN 自然傳遞，資料缺失時 Fail-Closed 否決

  # =========================================================================
  # 6. 指數移動平均線計算 (EMA5, EMA10, EMA20, EMA60, EMA120, EMA240)
  # =========================================================================
  df['EMA5'] = df['close'].ewm(span=5, adjust=False, min_periods=5).mean()
  df['EMA10'] = df['close'].ewm(span=10, adjust=False, min_periods=10).mean()
  df['EMA20'] = df['close'].ewm(span=20, adjust=False, min_periods=20).mean()
  df['EMA60'] = df['close'].ewm(span=60, adjust=False, min_periods=60).mean()
  df['EMA120'] = df['close'].ewm(span=120, adjust=False, min_periods=120).mean()
  df['EMA240'] = df['close'].ewm(span=240, adjust=False, min_periods=240).mean()

  # =========================================================================
  # 7. 長線回測新增評估指標 (全數附加於原始程式後方)
  # =========================================================================
  # (1) 輕鬆線動能：乖離率(%) 與 5日 OLS 斜率
  
  df['easy_line_bias'] = (
      (df['close'] - df['easy_line']) / df['easy_line']
  ) * 100

  def _calc_slope_5(series):
    if len(series) < 5 or series.isna().any():
      return 0.0
    x = np.arange(len(series))
    res = linregress(x, series.values)
    return res.slope

  """
  df['easy_line_slope'] = (
      df['easy_line']
      .rolling(window=5, min_periods=5)
      .apply(_calc_slope_5, raw=False)
  )
  """

  # (1) 輕鬆線動能：乖離率(%) 與 5日 OLS 斜率正規化(%/日)
  raw_easy_slope = (
      df['easy_line']
      .rolling(window=5, min_periods=5)
      .apply(_calc_slope_5, raw=False)
  )
  df['easy_line_slope_raw'] = raw_easy_slope  # 保留金額斜率備查
  df['easy_line_slope'] = (
      raw_easy_slope / df['easy_line']
  ) * 100.0  # 正規化為 %/日

  # (2) 簡單移動平均線 (SMA: MA5, MA10, MA20, MA60, MA120, MA240)
  df['MA5'] = df['close'].rolling(window=5, min_periods=5).mean()
  df['MA10'] = df['close'].rolling(window=10, min_periods=10).mean()
  df['MA20'] = df['close'].rolling(window=20, min_periods=20).mean()
  df['MA60'] = df['close'].rolling(window=60, min_periods=60).mean()
  df['MA120'] = df['close'].rolling(window=120, min_periods=120).mean()
  df['MA240'] = df['close'].rolling(window=240, min_periods=240).mean()

  # 季線與年線乖離率 (%)
  df['ma60_bias'] = ((df['close'] - df['MA60']) / df['MA60']) * 100
  df['ma240_bias'] = ((df['close'] - df['MA240']) / df['MA240']) * 100

  # 計算 MA60 與 MA240 近 20 日 OLS 斜率
  def _calc_slope_20(series):
    if len(series) < 20 or series.isna().any():
      return 0.0
    x = np.arange(len(series))
    res = linregress(x, series.values)
    return res.slope

  # 計算 MA60 與 MA240 近 20 日 OLS 斜率並正規化
  raw_ma60_slope = (
      df['MA60']
      .rolling(window=20, min_periods=20)
      .apply(_calc_slope_20, raw=False)
  )
  df['ma60_slope_raw'] = raw_ma60_slope  # 保留金額斜率 (元/日)
  df['ma60_slope'] = (raw_ma60_slope / df['MA60']) * 100.0  # 正規化為 %/日

  raw_ma240_slope = (
      df['MA240']
      .rolling(window=20, min_periods=20)
      .apply(_calc_slope_20, raw=False)
  )
  df['ma240_slope_raw'] = raw_ma240_slope  # 保留金額斜率 (元/日)
  df['ma240_slope'] = (raw_ma240_slope / df['MA240']) * 100.0  # 正規化為 %/日
    
  """
  df['ma60_slope'] = (
      df['MA60']
      .rolling(window=20, min_periods=20)
      .apply(_calc_slope_20, raw=False)
  )
  df['ma240_slope'] = (
      df['MA240']
      .rolling(window=20, min_periods=20)
      .apply(_calc_slope_20, raw=False)
  )
  """

  # 季線 (MA60) 與年線 (MA240) 扣抵位置 % [(目前收盤價 - 扣抵價) / 扣抵價 * 100]
  close_shift60 = df['close'].shift(60)
  close_shift240 = df['close'].shift(240)
  df['ma60_deduct_bias'] = (
      (df['close'] - close_shift60) / close_shift60
  ) * 100
  df['ma240_deduct_bias'] = (
      (df['close'] - close_shift240) / close_shift240
  ) * 100

  # 均線多頭排列布林標記 (MA5 > MA20 > MA60 > MA240)
  df['is_bull_alignment'] = (
      (df['MA5'] > df['MA20'])
      & (df['MA20'] > df['MA60'])
      & (df['MA60'] > df['MA240'])
  )

  # 均線糾結度 (MA5, MA20, MA60, MA240 標準差 / 均值 %)
  ma_matrix = df[['MA5', 'MA20', 'MA60', 'MA240']]
  ma_std = ma_matrix.std(axis=1)
  ma_mean = ma_matrix.mean(axis=1)
  df['ma_tangle_ratio'] = (ma_std / ma_mean) * 100

  # (3) 觸發當日 K 線型態特徵 (純 FinMind 標準欄位: open, max, min, close)
  high_low_range = (df['max'] - df['min']).replace(0, np.nan)
  body = (df['close'] - df['open']).abs()
  upper_shadow = df['max'] - df[['open', 'close']].max(axis=1)

  #df['body_ratio'] = ((body / high_low_range) * 100.0).fillna(0.0)
  #df['upper_shadow_ratio'] = ((upper_shadow / high_low_range) * 100.0).fillna(0.0)

  df['body_ratio'] = ((body / high_low_range) * 100.0)
  df['upper_shadow_ratio'] = ((upper_shadow / high_low_range) * 100.0)
  df['is_red_k'] = df['close'] >= df['open']
  
  # (4) 成交量能與金額擴充
  df['vol_ma5'] = df['Trading_Volume'].rolling(5).mean()
  df['amount_100m'] = df['trading_amount'] / 100000000.0

  # (5) 長線 52 週 (240日) 位階與打底沉澱天數
  df['high_52w'] = df['max'].rolling(window=240, min_periods=240).max()
  df['low_52w'] = df['min'].rolling(window=240, min_periods=240).min()
  df['dist_to_52w_high_pct'] = (
      (df['close'] - df['high_52w']) / df['high_52w']
  ) * 100

  # 打底沉澱天數：近 60 日內，收盤價在輕鬆線 ±5% 範圍內的總天數
  in_consolidation = (df['close'] >= df['easy_line'] * 0.95) & (
      df['close'] <= df['easy_line'] * 1.05
  )
  df['base_consolidation_days'] = (
      in_consolidation.astype(int).rolling(window=60, min_periods=1).sum()
  )

  # =========================================================================
  # 7. 三大法人與信用交易籌碼預處理 (極簡防衛架構, 直接採用 FinMind 原生欄位，單位: 股)
  # =========================================================================
  # 1. 三大法人 (流量)：先補 0.0 再計算近 5 日滾動累計 (單位: 股)
  if "Foreign_Investor" in df.columns:
    df["foreign_5d_shares_sum"] = (
      df["Foreign_Investor"].fillna(0.0).rolling(5, min_periods=5).sum()
    )
    df["trust_5d_shares_sum"] = (
      df["Investment_Trust"].fillna(0.0).rolling(5, min_periods=5).sum()
    )
    df["major_5d_shares_sum"] = (
      df["major_net"].fillna(0.0).rolling(5, min_periods=5).sum()
    )

  # =========================================================================
  # 信用交易與自適應衍生指標預處理區塊 (strategy/engine.py)
  # =========================================================================

  # -------------------------------------------------------------------------
  # 【階段 1】🛡️ 基礎防護護城河：初始化原始信用欄位
  # 目的：防止早期歷史資料或未開放信用交易個股（FinMind 未回傳欄位時）引發 KeyError 崩潰
  # -------------------------------------------------------------------------
  for col in [
      "MarginPurchaseTodayBalance",  # 融資今日餘額(張)
      "MarginPurchaseLimit",  # 融資限額(張)
      "ShortSaleTodayBalance",  # 融券今日餘額(張)
      "ShortSaleLimit",  # 融券限額(張)
  ]:
    # 檢查當前股票 DataFrame 是否缺少此欄位
    if col not in df.columns:
      # 若 API 完全沒回傳該欄位，強制先在 df 建立此 Column 並統一補上 NaN (無資料)
      df[col] = np.nan

  # -------------------------------------------------------------------------
  # 【階段 2】數據連續性與平滑處理 (前向填補 ffill + 當日增減計算)
  # 目的：還原真實持倉存量，避免單日 API 漏抓造成 diff() 算式產生虛假暴增/暴跌
  # -------------------------------------------------------------------------
  # 1. 融資餘額：先用前一天餘額補齊單日缺漏 (ffill)，若最開頭完全沒資料才補 0.0
  df["MarginPurchaseTodayBalance"] = (
      df["MarginPurchaseTodayBalance"].ffill().fillna(0.0)
  )

  # 2. 融券餘額：作法同上，確保時間序列平滑連續
  df["ShortSaleTodayBalance"] = (
      df["ShortSaleTodayBalance"].ffill().fillna(0.0)
  )

  # 3. 融資/融券限額：進行前向填補 (ffill)，防止中途交易日限額短暫變成 NaN
  df["MarginPurchaseLimit"] = df["MarginPurchaseLimit"].ffill()
  df["ShortSaleLimit"] = df["ShortSaleLimit"].ffill()

  # 4. 計算融資當日增減張數 (今日餘額 - 昨日餘額)
  df["margin_diff_shares"] = (
      df["MarginPurchaseTodayBalance"].diff().fillna(0.0)
  )

  # 5. 計算融券當日增減張數 (今日餘額 - 昨日餘額)
  df["short_diff_shares"] = df["ShortSaleTodayBalance"].diff().fillna(0.0)


  # -------------------------------------------------------------------------
  # 【階段 3】全向量化計算 3 大自適應衍生指標 (採用 np.where 三相邏輯)
  # 邏輯分工：有額度算 % / 無資格記 0.0% (避雷自動放行) / 真正缺資料維護 NaN
  # -------------------------------------------------------------------------

  # (1) 動態融資使用率 (%) = (融資餘額 / 融資限額) * 100
  df["margin_usage_pct"] = np.where(
      df["MarginPurchaseLimit"] > 0,
      # 條件 1：有融資限額 (Limit > 0) ➔ 正常算出精準融資使用率百分比
      (df["MarginPurchaseTodayBalance"] / df["MarginPurchaseLimit"]) * 100.0,
      np.where(
          df["MarginPurchaseLimit"] == 0,
          # 條件 2：無融資資格 (Limit == 0) ➔ 標記為 0.0% (讓風控條件 <=30% 放行現股飆股)
          0.0,
          # 條件 3：真正資料缺失 (Limit 為 NaN) ➔ 維持 NaN (保持 NA 自然傳遞)
          np.nan,
      ),
  )

  # (2) 動態融券使用率 (%) = (融券餘額 / 融券限額) * 100
  df["short_usage_pct"] = np.where(
      df["ShortSaleLimit"] > 0,
      # 條件 1：有融券限額 (Limit > 0) ➔ 正常算出精準融券使用率百分比
      (df["ShortSaleTodayBalance"] / df["ShortSaleLimit"]) * 100.0,
      np.where(
          df["ShortSaleLimit"] == 0,
          # 條件 2：無融券資格 (Limit == 0) ➔ 標記為 0.0% (代表零空頭放空壓力)
          0.0,
          # 條件 3：真正資料缺失 ➔ 維持 NaN
          np.nan,
      ),
  )

  # (3) 券資比 (%) = (融券餘額 / 融資餘額) * 100
  df["margin_short_ratio"] = np.where(
      df["MarginPurchaseTodayBalance"] > 0,
      # 條件 1：有融資餘額 (Balance > 0) ➔ 正常算出精準券資比 (%)
      (df["ShortSaleTodayBalance"] / df["MarginPurchaseTodayBalance"]) * 100.0,
      np.where(
          df["MarginPurchaseTodayBalance"] == 0,
          # 條件 2：無融資餘額/無資格 (Balance == 0) ➔ 標記為 0.0% (非軋空結構)
          0.0,
          # 條件 3：真正資料缺失 ➔ 維持 NaN
          np.nan,
      ),
  )

  # 3. 除錯印出 (此時 100% 安全，絕對不會再爆 KeyError)
  #print(f"df['margin_usage_pct']:\n{df['margin_usage_pct']}\n")
  #print(f"df['margin_short_ratio']:\n{df['margin_short_ratio']}\n")
  

  # 🌟 新增：全量計算 MACD (12, 26, 9) 指標
  """
  exp1 = df['close'].ewm(span=12, adjust=False).mean()
  exp2 = df['close'].ewm(span=26, adjust=False).mean()
  df['dif'] = exp1 - exp2
  df['dem'] = df['dif'].ewm(span=9, adjust=False).mean()
  df['osc'] = (df['dif'] - df['dem']) * 2.0  # MACD 柱狀體
  """

  # 3. MACD 指標 (26日暖機期前傳回 NaN)
  exp1 = df['close'].ewm(span=12, adjust=False, min_periods=26).mean()
  exp2 = df['close'].ewm(span=26, adjust=False, min_periods=26).mean()
  df['dif'] = exp1 - exp2
  df['dem'] = df['dif'].ewm(span=9, adjust=False, min_periods=9).mean()
  df['osc'] = (df['dif'] - df['dem']) * 2.0

  # 1. 截至昨日之 5 日與 20 日均量 (單位：股數)
  df['vol_ma5_prior'] = df['Trading_Volume'].shift(1).rolling(5, min_periods=5).mean()
  df['vol_ma20_prior'] = df['Trading_Volume'].shift(1).rolling(20, min_periods=20).mean()

  # 2. 截至昨日 5 日 20 日均量線之 OLS 斜率
  df['vol_ma5_slope_prior'] = df['vol_ma5_prior'].rolling(window=5, min_periods=5).apply(_calc_slope_5, raw=False)
  df['vol_ma20_slope_prior'] = df['vol_ma20_prior'].rolling(window=20, min_periods=20).apply(_calc_slope_20, raw=False)

  # 1. 均量相對斜率 (%/日) - 供策略核心邏輯過濾使用
  raw_slope_prior_5 = df['vol_ma5_prior'].rolling(window=5, min_periods=5).apply(_calc_slope_5, raw=False)
  df['vol_ma5_slope_prior_pct'] = np.where(df['vol_ma5_prior'] > 0, (raw_slope_prior_5 / df['vol_ma5_prior']) * 100.0, 0.0)
  raw_slope_prior_20 = df['vol_ma20_prior'].rolling(window=20, min_periods=20).apply(_calc_slope_20, raw=False)
  df['vol_ma20_slope_prior_pct'] = np.where(df['vol_ma20_prior'] > 0, (raw_slope_prior_20 / df['vol_ma20_prior']) * 100.0, 0.0)

  # 2. 均量張數斜率 (張/日) - 供視覺化報表輔助參考
  df['vol_ma5_slope_prior_lots'] = raw_slope_prior_5 / 1000.0
  df['vol_ma20_slope_prior_lots'] = raw_slope_prior_20 / 1000.0

  # 3. T-1~T-3 甩轎期最大成交量  
  df['vol_shakeout_max'] = df['Trading_Volume'].shift(1).rolling(3, min_periods=1).max()

  # -----------------------------------------------------------------------------
  # 1. ATR 14日平均真實波幅 (全向量化，瞬間完成)
  # -----------------------------------------------------------------------------
  """
  high_low = df['max'] - df['min']
  high_close_prev = (df['max'] - df['close'].shift(1)).abs()
  low_close_prev = (df['min'] - df['close'].shift(1)).abs()
  tr = np.maximum(high_low, np.maximum(high_close_prev, low_close_prev))
  df['atr14'] = tr.ewm(span=14, adjust=False).mean()
  df['atr14_pct'] = (df['atr14'] / df['close']) * 100.0  # ATR 波動度 %
  """
  tr = np.maximum(
      high_low,
      np.maximum(
          (df['max'] - df['close'].shift(1)).abs(),
          (df['min'] - df['close'].shift(1)).abs(),
      ),
  )
  df['atr14'] = tr.ewm(span=14, adjust=False, min_periods=14).mean()
  df['atr14_pct'] = (df['atr14'] / df['close']) * 100.0

  # -----------------------------------------------------------------------------
  # 2. 布林通道擠壓度 (Bollinger Bandwidth %，全向量化)
  # -----------------------------------------------------------------------------
  ma20 = df['close'].rolling(20).mean()
  std20 = df['close'].rolling(20).std()
  df['bb_upper'] = ma20 + 2 * std20
  df['bb_lower'] = ma20 - 2 * std20
  df['bb_bandwidth'] = (
      (df['bb_upper'] - df['bb_lower']) / ma20
  ) * 100.0  # 通道擠壓度

  # -----------------------------------------------------------------------------
  # 3. 爆量 Z 分數 (Volume Z-Score，全向量化)
  # -----------------------------------------------------------------------------
  vol_mean20 = df['Trading_Volume'].rolling(20).mean()
  vol_std20 = df['Trading_Volume'].rolling(20).std()

  # 【新增】找出 vol_std20 為 NA 的位置並直接印出對應的 20 日 Trading_Volume
  """
  na_mask = vol_std20.isna()
  if na_mask.any():
      # 取得 NA 資料列的位置索引 (0-based integer index)
      na_positions = np.where(na_mask)[0]
        
      # 彈性取得股票名稱
      stock_id = df_single['stock_id'].iloc[0] if 'stock_id' in df_single.columns else "未知"
      stock_name = df_single['name'].iloc[0] if 'name' in df_single.columns else ""

      print(f"⚠️ [{stock_id} {stock_name}] 共偵測到 {len(na_positions)} 筆 vol_std20 為 NA，詳細成交量如下：")

      for pos in na_positions:
          target_date = df_single['date'].iloc[pos]
            
          # 往回取 20 個交易日 (若前置資料不足 20 天，則從第 0 天開始取)
          start_pos = max(0, pos - 19)
          window_df = df_single.iloc[start_pos : pos + 1][['date', 'Trading_Volume']]
            
          print(f"\n📌 異常發生日: {target_date} (視窗內共 {len(window_df)} 天資料)：")
          print(window_df.to_string(index=False))
  """
   
  df['vol_zscore'] = (
      df['Trading_Volume'] - vol_mean20
  ) / vol_std20.replace(0, np.nan)

  # -----------------------------------------------------------------------------
  # 4. 當日 VWAP (成交量加權平均價，全向量化)
  # -----------------------------------------------------------------------------
  """
  typical_price = (df['close'] + df['max'] + df['min']) / 3.0
  df['vwap'] = (
      typical_price * df['Trading_Volume']
  ).cumsum() / df['Trading_Volume'].cumsum()
  df['vwap_bias'] = (
      (df['close'] - df['vwap']) / df['vwap']
  ) * 100.0  # VWAP 乖離率 %
  """
  # -----------------------------------------------------------------------------
  # 4. 20日滾動 VWAP (依據指標 v2 規範修正)
  # -----------------------------------------------------------------------------
  typical_price = (df['close'] + df['max'] + df['min']) / 3.0
  tp_vol = typical_price * df['Trading_Volume']
  df['vwap'] = (
      tp_vol.rolling(20).sum() / df['Trading_Volume'].rolling(20).sum()
  )
  df['vwap_bias'] = (
      (df['close'] - df['vwap']) / df['vwap']
  ) * 100.0  # VWAP 乖離率 %
    
  return df

def preprocess_all_technical_indicators(global_df: pd.DataFrame) -> pd.DataFrame:
    """
    【全域預處理入口】資料抓取完成後呼叫，一次性預先算好所有股票的技術指標 (KD, 輕鬆線, 20日均量, 成交金額)
    """
    if global_df.empty:
        return global_df

    processed_dfs = []
    # 確保以 FinMind 的 stock_id 進行群組與排序
    for sid, group_df in global_df.groupby('stock_id'):
        sorted_group = group_df.sort_values('date').copy()
        processed_group = _preprocess_technical_indicators(sorted_group)
        processed_dfs.append(processed_group)

    return pd.concat(processed_dfs, ignore_index=True)

def scan_single_stock(
    df_single: pd.DataFrame,
    func_list: list,
    param_profiles: dict = BUY_PARAM_PROFILES,
    market_info: dict = None
) -> list:
    """
    【核心底層】單一股票的監控策略檢測元件
    預設輸入的 df_single 已經過全域預處理（含技術指標）
    """
    if len(df_single) < 5:
        return []

    latest_row = df_single.iloc[-1]
    stock_id = str(latest_row.get("stock_id"))

    # 1. 取得股票分類字串
    category = str(latest_row.get("category", "")).strip()

    # 2. 檢查 PARAM_PROFILES 的 Key 是否包含在 category 字串中
    matched_key = next((k for k in param_profiles if k in category), None)

    # 3. 若完全沒有配對到任何已知分類，直接拋出例外中斷
    if not matched_key:
        raise ValueError(
            f"❌ [設定檔錯誤] 股票分類 '{category}' 未包含任何定義於 PARAM_PROFILES 中的分類！"
            f"(目前可用的分類: {list(param_profiles.keys())})"
        )

    profile = param_profiles[matched_key].copy()
    profile["category"] = category
    
    """
    # 🌟 直接從 Dataframe 拿 category，不必由外圍傳入
    category = str(latest_row.get("category", "MID100")).strip()

    if category not in param_profiles:
        raise ValueError(f"❌ [設定檔錯誤] 類別 '{category}' 未定義於 PARAM_PROFILES 中！")

    profile = param_profiles[category].copy()

    """
    
    hits = []
    for run_func in func_list:
        try:
            sig_params = inspect.signature(run_func).parameters
        
            if 'profile' in sig_params and 'market_info' not in sig_params:
                is_hit, info = run_func(df_single, profile=profile)
            elif 'market_info' in sig_params:
                is_hit, info = run_func(df_single, market_info=market_info)      
            else:
                is_hit, info = run_func(df_single)

            if is_hit:
                res_info = info if isinstance(info, dict) else {"detail": str(info)}
                res_info["選股策略"] = run_func.__name__
                
                #res_info["category"] = category
                
                hits.append(res_info)
        except Exception as strat_err:
            # 🌟 內層防線：策略層級隔離機制
            print(f"⚠️ [策略獨立跳過] 股票: {stock_id} | 策略: {run_func.__name__} 執行異常: {strat_err}")
              
            # 🌟 1. 印出完整 Traceback
            traceback.print_exc()

            # 🌟 2. 強制 Flushing！確保訊息在進程結束前完全刷到控制台
            sys.stdout.flush()
            sys.stderr.flush()
            print("❌" * 35 + "\n")
            continue
  
    return hits

