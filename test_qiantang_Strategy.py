#test_qiantang_Strategy.py
"""
錢塘潮選股系統 - 多方選股策略指定天期區間歷史掃描 (含未來前瞻與極值績效追蹤 + 大盤趨勢濾網)
說明：
1. 結合 FinMind 台股官方交易日曆，非開盤日直接跳過不計算。
2. 整合大盤 (TAIEX) EMA60 (季線) 趨勢防線，當大盤修正或處於空頭 (Close <= EMA60) 時，啟動避險機制暫停當日選股。
3. 自動計算觸發後 T+3/T+5/T+10/T+20 報酬率與未來 1 年內最高/最低極值報酬，支援 Excel 與 CSV 輸出。
"""
import os
import sys
import math
import numpy as np
import pandas as pd
import traceback

from datetime import datetime, timedelta, timezone

# 1. 匯入核心執行引擎與預處理
from strategy.engine import scan_single_stock, preprocess_all_technical_indicators
from strategy.config import BUY_PARAM_PROFILES
#from monitor.engine import preprocess_all_technical_indicators

from utils.analytics import PULLBACK_LIMIT_PCT

# 2. 匯入 7 大多方選股策略與優化策略
from strategy.qiantang_strategies import (
    st_qiantang_f1_spt_growth_1210_3,
    st_qiantang_f1_spt_growth_1210_2,
    st_qiantang_f1_spt_growth_1210_1,
    st_qiantang_f1_spt_growth_1210,
    st_qiantang_f1_spt_growth_1209,
    st_qiantang_f1_spt_growth_1208_2,
    st_qiantang_f1_spt_growth_1208_1,
    st_qiantang_f1_spt_growth_1208,
    st_qiantang_f1_spt_growth,      # 筆張現形
    st_qiantang_f1_spt_growth_20261121,
    st_qiantang_f1_spt_growth_20261125, #雙軌策略
    st_qiantang_f1_spt_growth_20261127, #雙軌策略優化
    st_qiantang_f1_spt_growth_20261125_tbase3, #st_qiantang_f1_spt_growth_20261125策略直接加上Tbase+3右側確認
    st_qiantang_f1_spt_growth_20261125_tbase3_v2, #st_qiantang_f1_spt_growth_20261125策略用MID100股票池回測, 重新依照回測資料進行優化, 並增加Tbase+3右側確認機制, 
                                                #直接由st_qiantang_f1_spt_growth_20261125策略直接進行優化
    st_qiantang_f1_spt_growth_20261202,
    st_qiantang_f1_spt_growth_20261202_1,
    st_qiantang_f1_spt_growth_1205,

    st_qiantang_f2_volume_breakout, # 出量上輕
    st_qiantang_f2_volume_breakout_20261130_v3,
    st_qiantang_f2_volume_breakout_20261130_v4,
    st_qiantang_f2_volume_breakout_20261130_v5,
    st_qiantang_f2_volume_breakout_20261130_v6,
    st_qiantang_f2_volume_breakout_20261130_v7,
    st_qiantang_f2_volume_breakout_MID100,
    st_qiantang_f2_volume_breakout_MID100_1,
    st_qiantang_f2_volume_breakout_MID100_2,

    st_qiantang_f2_volume_breakout_20260930,
    st_qiantang_f2_volume_breakout_1206,
    st_qiantang_f2_volume_breakout_1206_1,
    st_qiantang_f2_volume_breakout_1207,
    st_qiantang_f2_volume_breakout_1207_1,
    st_qiantang_f2_volume_breakout_1208,
    st_qiantang_f2_volume_breakout_1208_1,
    st_qiantang_f2_volume_breakout_1209,
    

    #st_qiantang_f2_volume_breakout_20260930_3,
    #st_qiantang_f2_volume_breakout_20260930_2,
    #st_qiantang_f2_volume_breakout_20260930_1,    
    #st_qiantang_f2_volume_breakout_1127,
    #st_qiantang_f2_volume_breakout_1128, #從st_qiantang_f2_volume_breakout重新優化
    #st_qiantang_f2_volume_breakout_20261130, #依照Gemini的實戰判斷決策樹總結開發的新策略    
    #st_qiantang_f2_volume_breakout_20261130_v2,

    st_qiantang_f3_after_shakeout,  # 洗盤後
    st_qiantang_f3_after_shakeout_mid100, #MID100專用策略
    st_qiantang_f3_after_shakeout_TW50, #TW50專用策略
    st_qiantang_f3_after_shakeout_20261001,
    st_qiantang_f3_after_shakeout_20261001_1_1_5,  #重新回到st_qiantang_f3_after_shakeout_20261001_1_1_2 失敗, CAT1/3一起都砍
    st_qiantang_f3_after_shakeout_1102,
    st_qiantang_f3_after_shakeout_1102_1,
    st_qiantang_f3_after_shakeout_mid100_1106,
    st_qiantang_f3_after_shakeout_mid100_1108,
    st_qiantang_f3_after_shakeout_TW50_1106,
    st_qiantang_f3_after_shakeout_icdesign_1106,
    st_qiantang_f3_after_shakeout_ICDesign_1109,
    
    #st_qiantang_f3_after_shakeout_20261001_1,
    #st_qiantang_f3_after_shakeout_20261001_1_1,
    #st_qiantang_f3_after_shakeout20261001_1_2,
    #st_qiantang_f3_after_shakeout_20261001_1_3,   
    #st_qiantang_f3_after_shakeout_20261001_1_3_1,
    #st_qiantang_f3_after_shakeout_20261001_1_3_2,
    #st_qiantang_f3_after_shakeout_20261017_1,
    #st_qiantang_f3_after_shakeout_20261018_1,
    #st_qiantang_f3_after_shakeout_20261020_1,
    #st_qiantang_f3_after_shakeout_20261020_2,
    #st_qiantang_f3_after_shakeout_20261020_3,
    #st_qiantang_f3_after_shakeout_20261001_1_1_1, #MACD精進版
    
    #st_qiantang_f3_after_shakeout_20261001_1_1_2, #大盤年線過熱過濾, ols斜率>1.0強勢股豁免
    #st_qiantang_f3_after_shakeout_20261001_1_1_3, #終極精準降噪旗艦版, 失敗
    #st_qiantang_f3_after_shakeout_20261001_1_1_4,  #終極精準降噪旗艦版, 失敗    
    #st_qiantang_f3_after_shakeout_20261022_1_1_6, #從st_qiantang_f3_after_shakeout_20261001_1_1_2修改, 籌碼共振與高位強勢旗艦版
    #st_qiantang_f3_after_shakeout_20261023, #20261020_1（強勢高位+T+3） 與 1_1_5（黃金雙防線版） 融合版
    #st_qiantang_f3_after_shakeout_20261029,
    #st_qiantang_f3_after_shakeout_20261029_1,
    #st_qiantang_f3_after_shakeout_20261030,
    #st_qiantang_f3_after_shakeout_20261030_1,
    #st_qiantang_f3_after_shakeout_20261030_new,
    #st_qiantang_f3_after_shakeout_20261030_1_new,
    #st_qiantang_f3_after_shakeout_1029_1_old, #AI原始版
    #st_qiantang_f3_after_shakeout_1029_1_1,
    #st_qiantang_f3_after_shakeout_1029_1_1_1,
    #st_qiantang_f3_after_shakeout_1029_1_2,
    #st_qiantang_f3_after_shakeout_1101, #st_qiantang_f3_after_shakeout_1029_1_1策略的後續改進版本, 放棄

    

    st_qiantang_f4_strong_rise,     # 強力上
    st_qiantang_f5_major_buy_easy,  # 主外上輕
    st_qiantang_f6_flower,          # 一朵花
    st_qiantang_f7_super_stock,     # 飆股
)

# 3. 匯入資料抓取與工具庫 (含大盤 EMA 快查工具)
from utils import (
    archive_and_cleanup,
    fm_get_complete_stock_data,
    get_stock_name_dict,
    parse_monitor_stocks,
    #parse_stock_ids,
    get_fm_trading_days,
    calculate_forward_horizon_returns,  # 前瞻固定天數報酬
    calculate_one_year_extremes,        # 一年內最高與最低極值報酬
    load_stocks_from_csv,
    fetch_market_ema_dict,               # 🌟 大盤數據與 EMA 秒查字典工具
    #generate_qiantang_wave_charts, #  🌟 直接從子模組匯入，避開 utils/__init__.py 的影響, 免得導致執行時, 不繪圖但還要花很多時間載入中文字型   
    #parse_stock_dict,
    parse_and_validate_stocks,
    calculate_wave_dedup_info,
    send_line_message,
    send_email_with_attachment,
)

# =====================================================================
# 🎛 多方策略測試控制面板 (指定天期區間)
# =====================================================================
# 💡 目前僅單獨測試：st_qiantang_f3_after_shakeout_20261001_1

TEST_QIANTANG_STRATEGY = [
    st_qiantang_f1_spt_growth_1210_3,
    st_qiantang_f1_spt_growth_1210_2,
    st_qiantang_f1_spt_growth_1210_1,
    st_qiantang_f1_spt_growth_1210,
    st_qiantang_f1_spt_growth_1209,
    st_qiantang_f1_spt_growth_1208_2,
    #st_qiantang_f1_spt_growth_1208_1,
    
    #st_qiantang_f1_spt_growth_1208,
    #st_qiantang_f1_spt_growth,      # F1: 筆張現形
    #st_qiantang_f1_spt_growth_20261125, #雙軌策略, 修改為delay_days方式執行雙軌策略
    #st_qiantang_f1_spt_growth_20261127, #雙軌策略優化    
    #st_qiantang_f1_spt_growth_20261125_tbase3, #Tbase+3右側確認
    #st_qiantang_f1_spt_growth_20261125_tbase3_v2, #st_qiantang_f1_spt_growth_20261125策略用MID100股票池回測, 重新依照回測資料進行優化, 並增加Tbase+3右側確認機制, 
                                                #直接由st_qiantang_f1_spt_growth_20261125策略直接進行優化
    #st_qiantang_f1_spt_growth_20261202,
    #st_qiantang_f1_spt_growth_20261202_1,
    #st_qiantang_f1_spt_growth_1205,
    
    #st_qiantang_f1_spt_growth_20261121,


    #出量上輕目前值得參考的策略
    #%st_qiantang_f2_volume_breakout_20260930,
    #%st_qiantang_f2_volume_breakout_1207_1, #從20260930重新優化, 不是從1207_1開始
    #%st_qiantang_f2_volume_breakout_1208,
    #%st_qiantang_f2_volume_breakout_1208_1,
    #%st_qiantang_f2_volume_breakout_1209,
    #st_qiantang_f2_volume_breakout, # F2: 出量上輕

    #st_qiantang_f2_volume_breakout_1206,
    #st_qiantang_f2_volume_breakout_1206_1,
    #st_qiantang_f2_volume_breakout_1207,
    

    
    #st_qiantang_f2_volume_breakout_20261130_v3,
    #st_qiantang_f2_volume_breakout_20261130_v4,
    #st_qiantang_f2_volume_breakout_20261130_v5,
    #st_qiantang_f2_volume_breakout_20261130_v6,
    #st_qiantang_f2_volume_breakout_20261130_v7,
    #st_qiantang_f2_volume_breakout_MID100,
    #st_qiantang_f2_volume_breakout_MID100_1,
    #st_qiantang_f2_volume_breakout_MID100_2,
    #st_qiantang_f2_volume_breakout_20260930_3,
    #st_qiantang_f2_volume_breakout_20260930_2,
    #st_qiantang_f2_volume_breakout_20260930_1,
    #st_qiantang_f2_volume_breakout_1127, #優化T-2, 刪除CAT 3股, 失敗
    #st_qiantang_f2_volume_breakout_1128, #從st_qiantang_f2_volume_breakout重新優化T-2, 刪除CAT 3股
    #st_qiantang_f2_volume_breakout_20261130, #依照Gemini的實戰判斷決策樹總結開發的新策略
    #st_qiantang_f2_volume_breakout_20261130_v2,    


    
    #st_qiantang_f3_after_shakeout,  # F3: 洗盤後    
    #st_qiantang_f3_after_shakeout_mid100, #MID100專用策略
    #st_qiantang_f3_after_shakeout_TW50, #TW50專用策略
    #st_qiantang_f3_after_shakeout_ICDesign_1109, #ICDesign策略效果不佳, 暫停開發
    
    #st_qiantang_f3_after_shakeout_20261020_2,
    #st_qiantang_f3_after_shakeout_20261020_3,
    #st_qiantang_f3_after_shakeout_20261020_1,
    #st_qiantang_f3_after_shakeout_20261018_1,
    #st_qiantang_f3_after_shakeout_20261017_1,
    #st_qiantang_f3_after_shakeout_20261001_1_3_2, # F3: 洗盤後優化版 (唯一開啟)
    #st_qiantang_f3_after_shakeout_20261001_1_1_1, #MACD精進版
    #st_qiantang_f3_after_shakeout_20261001_1_1_2, #大盤年線過熱過濾, ols斜率>1.0強勢股豁免
    #st_qiantang_f3_after_shakeout_20261001_1_1_3, #終極精準降噪旗艦版
    #st_qiantang_f3_after_shakeout_20261001_1_1_4,  #終極精準降噪旗艦版, 修正版
    #st_qiantang_f3_after_shakeout_20261022_1_1_6, #從st_qiantang_f3_after_shakeout_20261001_1_1_2修改, 籌碼共振與高位強勢旗艦版
    #st_qiantang_f3_after_shakeout_20261030,
    #st_qiantang_f3_after_shakeout_20261030_1,
    #st_qiantang_f3_after_shakeout_20261030_new,
    #st_qiantang_f3_after_shakeout_20261030_1_new,
    #st_qiantang_f3_after_shakeout_1029_1_old,
    #st_qiantang_f3_after_shakeout_1029_1_1_1,
    #st_qiantang_f3_after_shakeout_1029_1_2,
    #st_qiantang_f3_after_shakeout_20261029_1,
    #$t_qiantang_f3_after_shakeout_20261029,
    #st_qiantang_f3_after_shakeout_1101,
    #$st_qiantang_f3_after_shakeout_mid100_1106,
    #st_qiantang_f3_after_shakeout_icdesign_1106,

    #$st_qiantang_f3_after_shakeout_mid100_1108,
    #$st_qiantang_f3_after_shakeout_TW50_1106,
    
    #$st_qiantang_f3_after_shakeout_1102_1, # MID100 TW50共同策略
    #$st_qiantang_f3_after_shakeout_20261001_1_1_5,  ## TW50共同策略, 重新回到st_qiantang_f3_after_shakeout_20261001_1_1_2
    
    #$st_qiantang_f3_after_shakeout_20261023, #20261020_1（強勢高位+T+3） 與 1_1_5（黃金雙防線版） 融合版
    #$st_qiantang_f3_after_shakeout_1029_1_1, #1029、1030、1101、1102系列最佳版本, 回測資料20261101_1857
    #$st_qiantang_f3_after_shakeout_1102, #1029、1030、1101、1102系列最佳版本, 回測資料20261101_1857

    
    #st_qiantang_f3_after_shakeout_20261001_1,
    #st_qiantang_f3_after_shakeout_20261001_1_1,
    #st_qiantang_f3_after_shakeout20261001_1_2,
    #st_qiantang_f3_after_shakeout_20261001_1_3,       
    #st_qiantang_f3_after_shakeout_20261001_1_3_1,
   
    # st_qiantang_f4_strong_rise,     # F4: 強力上
    # st_qiantang_f5_major_buy_easy,  # F5: 主外上輕
    # st_qiantang_f6_flower,          # F6: 一朵花
    # st_qiantang_f7_super_stock,     # F7: 飆股

]

CHOSEN_SOURCE = "fm"


TEST_START_DATE = "2015-01-01"  # 測試起始日期 (YYYY-MM-DD) 預設 2015-01-01
TEST_END_DATE = "2018-12-31"    # 測試結束日期 (YYYY-MM-DD) 2025-9-30   2019-12-31

"""
TEST_START_DATE = "2020-01-01"  # 測試起始日期 (YYYY-MM-DD) 預設 2015-01-01
TEST_END_DATE = "2025-09-30"    # 測試結束日期 (YYYY-MM-DD) 2025-9-30   2019-12-31


TEST_START_DATE = "2015-01-01"  # 測試起始日期 (YYYY-MM-DD) 預設 2015-01-01
TEST_END_DATE = "2025-09-30"    # 測試結束日期 (YYYY-MM-DD) 2025-9-30   2019-12-31
"""

DAYS_BEFORE = 400               # 歷史技術指標計算緩衝天數, 配合某些策略要T+N日, 故從365天向前增加至400

# 🌟 大盤趨勢濾網控制開關
USE_MARKET_FILTER = True        # 是否啟用大盤趨勢濾網 (True: 啟用防守 / False: 關閉防守)
MARKET_FILTER_KEY = "EMA60"     # 大盤門檻指標 (預設季線 EMA60)

# ==============================================================================
# 🎛 走勢圖繪製控制開關
# ==============================================================================
GENERATE_WAVE_CHARTS = False  # 選股完成後是否自動繪製波段 K 線走勢圖

# 🌟 檔案輸出控制開關
EXPORT_EXCEL = True            # 是否輸出與上傳 Excel 報告
EXPORT_CSV = True               # 是否輸出與上傳綜合儀表板 CSV 檔

# 模式 A：CSV 檔案載入模式
STOCK_MODE = "csv"

#STOCK_INPUT = "data/TestData/qiantang_ICDesign_test.csv,data/TestData/qiantang_mid100_test.csv,data/TestData/qiantang_tw50_test.csv"
#STOCK_INPUT = "data/TestData/qiantang_ICDesign_hot.csv,data/TestData/qiantang_mid100_hot.csv,data/TestData/qiantang_tw50_hot.csv"
#STOCK_INPUT = "data/TestData/qiantang_mid100_test.csv"
#STOCK_INPUT = "data/TestData/qiantang_mid100_hot.csv"
#STOCK_INPUT = "data/TestData/MID100_43.csv"
#STOCK_INPUT = "data/TestData/qiantang_ICDesign_hot.csv"
#STOCK_INPUT = os.getenv("STOCK_FILES", "data/MID100.csv")
#STOCK_INPUT = "data/TestData/qiantang_mid100_hot.csv"
#STOCK_INPUT = "data/ICDesignList.csv,data/MID100.csv,data/TW50.csv"
STOCK_INPUT = "data/TW50.csv"
#STOCK_INPUT = "data/TestData/qiantang_tw50_test.csv"
#STOCK_INPUT = "data/MID100.csv"
#STOCK_INPUT = "data/ICDesignList.csv"


#STOCK_MODE = 'noncsv' 
"""
STOCK_INPUT = {
    "3661": {"yf_suffix": "TW", "name": "世芯-KY", "category": "ICDesign", "market": "上市", "note": "ASIC晶片設計服務與矽智財"},
    "3035": {"yf_suffix": "TW", "name": "智原", "category": "ICDesign", "market": "上市", "note": "ASIC晶片設計服務與矽智財"},
    "3529": {"yf_suffix": "TWO", "name": "力旺", "category": "ICDesign", "market": "上櫃", "note": "ASIC晶片設計服務與矽智財"},
    "6643": {"yf_suffix": "TWO", "name": "M31", "category": "ICDesign", "market": "上櫃", "note": "ASIC晶片設計服務與矽智財"},
}
"""

# -----------------------------------------------------------------
# 型態安全工具函式 (攔截 NaN，自動補 0 維持整數欄位)
# -----------------------------------------------------------------
def safe_lots_from_shares(val) -> int:
  """三大法人專用：原生為「股」，除以 1000 轉為「張」"""
  if pd.isna(val) or val is None:
    return 0
  return int(round(float(val) / 1000.0))

def safe_lots_from_lots(val) -> int:
  """信用交易專用：原生即為「張」，不除以 1000"""
  if pd.isna(val) or val is None:
    return 0
  return int(round(float(val)))

def safe_round(val, decimals=2):
  """安全四捨五入輔助函式

  :param val: 欲處理的數值 (可為 int, float, str, None, np.nan, pd.NA)
  :param decimals: 欲保留的小數位數 (預設 2 位)
  :return: 成功轉型則傳回 round 後的 float，缺失值或轉型失敗則安全傳回 np.nan
  """
  # 1. 攔截 Pandas/NumPy 的缺失值 (NaN, pd.NA) 與 Python 的 None
  if pd.isna(val) or val is None:
    return np.nan

  try:
    # 2. 嘗試轉型為浮點數
    val_float = float(val)

    # 3. 檢查轉型後是否為 inf (無窮大) 或 nan
    if math.isnan(val_float) or math.isinf(val_float):
      return np.nan

    # 4. 安全執行四捨五入
    return round(val_float, decimals)

  except (ValueError, TypeError):
    # 5. 若傳入無法轉型的字串 (如 "N/A", "無法計算")，安全返回 np.nan
    return np.nan

def scan_qiantang_strategy_day(
    day_str: str,
    all_df_slice: pd.DataFrame,
    global_df: pd.DataFrame,
    stocks_dict: dict[str, dict],
    strategies: list,
    profiles_map: dict = BUY_PARAM_PROFILES,
    market_info: dict = None,  # 🌟傳入大盤指定日期的資料
    #market_dict: dict = None,  # 🌟 新增：傳入大盤資料秒查字典
) -> list:
  """單日個股選股掃描核心，並於觸發時附加全方位技術面、大盤環境、前瞻與極值績效"""
  day_hits = []
  error_logs = []  # 收集當天所有異常
    
  # 1. 直接對全市場 K 線依 stock_id 分組
  grouped = all_df_slice.groupby("stock_id")

  for stock_id, group_df in grouped:
    sid = str(stock_id)

    # 2. 快速過濾與查詢監控股票資訊
    if sid not in stocks_dict:
      continue

    stock_info = stocks_dict[sid]
    stock_name = stock_info.get("name", "未知股票")
    stock_cat = stock_info.get("category", "MID100")

    df_single = group_df.sort_values("date").copy()
    if df_single.empty or len(df_single) < 5:
      continue

    df_single["category"] = stock_cat  # 將股票池分類直接加入df_single
      
    # 4. 查閱當日大盤環境數據
    #m_info = market_dict.get(day_str, {}) if market_dict else {}

    funcname = sys._getframe().f_code.co_name
    if not market_info:
        print(f"\n\n{funcname} [{sid}] {stock_name} ({stock_cat}) {day_str} 日無大盤資料終止" )
      
    print(f"{funcname} [{sid}] {stock_name} ({stock_cat}) 開始掃描************************************" )
    try:
        # 執行當日單一股票掃描
        hits = scan_single_stock(
            df_single=df_single,
            func_list=strategies,
            param_profiles=profiles_map,
            market_info=market_info,
        )

        #print(f"{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) 掃描結束  len(hits) : {len(hits)}************************************" )
      
        if hits:
          # 取得觸發當日 (Day T) 的預處理資料列
          latest_row = df_single.iloc[-1]
          close_price = round(float(latest_row["close"]), 2)
          vol_today = float(latest_row.get("Trading_Volume", 0))
          vol_lots = int(vol_today / 1000)
          amount_100m = round(float(vol_today * close_price / 100_000_000.0), 2)

          # 5. 計算第二類：前瞻天數報酬 (T+3, T+5, T+10, T+20, T+60, T+120, T+240)
          fwd_perf = calculate_forward_horizon_returns(
              stock_id=sid, trigger_date_str=day_str, global_df=global_df
          )

          # 6. 計算第二類：未來 1 年內最高/最低極值與軌跡風險 (MAE/MFE/登頂天數/Cat標籤)
          extreme_perf = calculate_one_year_extremes(
              stock_id=sid, trigger_date_str=day_str, global_df=global_df
          )   

      
        
          for hit in hits:
              # =================================================================
              # 📌 1. 基本資訊：實盤建倉買進日 (Day 0) 基礎標籤
              # =================================================================
              strat_func_name = hit.get("strategy_name", hit.get("選股策略", ""))
              formula_label = hit.get("選股策略", strat_func_name if strat_func_name else "未知策略")

              #print(f"{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) 掃描結束  hit : {hit}************************************" )
          
              try:
                delay_days_val = int(hit.get("delay_days", 0))
              except (ValueError, TypeError):
                delay_days_val = 0

              # 精準定位 Tbase 發動日相對資料列 (-1 - delay_days)
              t0_pos = -(1 + delay_days_val)
              if len(df_single) >= abs(t0_pos):
                row_t0 = df_single.iloc[t0_pos]
              else:
                row_t0 = latest_row

              hit_record = {
                "日期": day_str,              # 實盤建倉買進日 (Confirmation Date)
                "股票代號": sid,
                "名稱": stock_name,
                "選股池分類": stock_cat,
                "今日收盤": close_price,      # 實際買進成本價
                "今日成交量(張)": vol_lots,
                "成交金額(億元)": amount_100m,
                "選股策略": hit.get("選股策略", "未知策略"),  # 🌟 顯式寫入，防止 KeyError
              }

              # =================================================================
              # 🌟 2. 策略動態回傳資料 (Strategy Hits) ➔ 【移至大盤資料之前】
              # =================================================================
              # 自動透傳策略內部的自訂診斷指標（如：'所屬軌道'、'Tbase+3觀察期報酬'、'飆股豁免啟動' 等）
              # 既可保持 100% 欄位無損輸出，又不會覆蓋基本資訊

              #if delay_days_val > 0: 
              #  hit_record["右側觀察天數"] = delay_days_val
          
              for key, value in hit.items():
                if key in ["strategy_name", "選股策略"]:
                    continue  # 忽略已顯式處理或廢棄的欄位                
                if key not in hit_record:
                    hit_record[key] = value

              # =================================================================
              # 🛡️ 3. 大盤環境資訊 (Market Environment Info)
              # =================================================================
              if market_info and isinstance(market_info, dict):
                m_close = float(market_info.get("taiex_close", 0))
                m_ma60 = float(market_info.get("taiex_MA60", 0))

                hit_record.update({
                    "大盤收盤": m_close,
                    "大盤位階": ("大盤>MA60" if (m_close > 0 and m_ma60 > 0 and m_close > m_ma60) else "大盤<=MA60"),
                    "大盤當日漲跌幅(%)": round(float(market_info.get("taiex_change_pct")), 2),
                    "大盤EMA60斜率(5日差值/OLS)": round(float(market_info.get("taiex_EMA60_slope")), 4),
                    "大盤EMA60乖離率(%)": round(float(market_info.get("taiex_ema60_bias_pct")), 2),
                    "大盤月線乖離率(%)": round(float(market_info.get("taiex_ma20_bias_pct")), 2),
                    "大盤季線乖離率(%)": round(float(market_info.get("taiex_ma60_bias_pct")), 2),
                    "大盤年線乖離率(%)": round(float(market_info.get("taiex_ma240_bias_pct")), 2),
                    "大盤季線與年線乖離率(%)": round(float(market_info.get("taiex_ma60_ma240_bias_pct")), 2),
                    "大盤距52周高點(%)": round(float(market_info.get("taiex_dist_to_52w_high_pct")), 2),
                })
              
              #print(f"{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) delay_days_val : {delay_days_val}")
          
              # =================================================================
              # 🧬 欄位 4: T0 / Tbase 發動日技術面與籌碼基因特徵 (根據 row_t0 提取)
              # -------------------------------------------------------------
              # 🌟 判斷是否有 delay_days 機制，動態為發動日特徵加上 "Tbase" 前綴
              print(f"row_t0.get('Trading_Volume', 0) : {row_t0.get('Trading_Volume')}, 日期: {day_str}, 股票代號 : {sid}, t0_pos : {t0_pos}")
          
              vol_t0_lots = int(round(float(row_t0.get("Trading_Volume")) / 1000.0))
              #prefix = "Tbase" if delay_days_val > 0 else ""
              prefix = ""

              # 1. 當存在 delay_days 時，補上 Tbase 基礎發動日資訊 (日期/收盤/成交量)
              if delay_days_val > 0:
                  vol_t0_lots = int(round(float(row_t0.get('Trading_Volume')) / 1000.0))
                  hit_record.update({
                      "Tbase發動日期": str(row_t0.get('date', day_str)),
                      "Tbase收盤價": round(float(row_t0.get('close', close_price)), 2),
                      "Tbase成交量(張)": vol_t0_lots,
                  })

              # 2. 寫入 Tbase 發動日特徵 (全數統一加上 f"{prefix}..." 前綴)
              t0_features = {
                  # K 線型態、KD值與MACD
                  f"{prefix}實體K棒比例(%)": round(float(row_t0.get('body_ratio')), 2),
                  f"{prefix}上影線比例(%)": round(float(row_t0.get('upper_shadow_ratio')), 2),
                  f"{prefix}是否紅K": bool(row_t0.get('is_red_k')),                  
                  f"{prefix}K值": round(float(row_t0.get('K')), 2),
                  f"{prefix}D值": round(float(row_t0.get('D')), 2),
                  f"{prefix}MACD快線(DIF)": round(float(row_t0.get('dif')), 2),
                  f"{prefix}MACD慢線(DEM)": round(float(row_t0.get('dem')), 2),
                  f"{prefix}MACD柱狀體": round(float(row_t0.get('osc')), 2),
                  
                  f"{prefix}距52週高點(%)": round(float(row_t0['dist_to_52w_high_pct']), 2),
                  f"{prefix}52週高點": round(float(row_t0['high_52w']), 2),
                  f"{prefix}52週低點": round(float(row_t0['low_52w']), 2),
                  f"{prefix}打底沉澱天數": int(row_t0.get('base_consolidation_days')),
                  
                  # 均線與動能特徵
                  f"{prefix}單筆均張(SPT)": round(float(row_t0.get("shares_per_trans")), 2),
                  f"{prefix}成交筆數": int(row_t0.get("Trading_turnover")),
                  f"{prefix}前5日均量(張)": int(round(float(row_t0.get("vol_ma5_prior")) / 1000.0)),
                  f"{prefix}前20日均量(張)": int(round(float(row_t0.get("vol_ma20_prior")) / 1000.0)),
                  f"{prefix}前5日均量斜率(%/日)": round(float(row_t0.get("vol_ma5_slope_prior_pct")), 2),
                  f"{prefix}前20日均量斜率(%/日)": round(float(row_t0.get("vol_ma20_slope_prior_pct")), 2),
                  f"{prefix}前5日均量斜率(張/日)": round(float(row_t0.get("vol_ma5_slope_prior_lots")), 1),
                  f"{prefix}前20日均量斜率(張/日)": round(float(row_t0.get("vol_ma20_slope_prior_lots")), 1),
                  
                  # 輕鬆線與均線位階 (帶新股 N/A 安全護城河)                  
                  f"{prefix}輕鬆線價格": round(float(row_t0.get("easy_line")), 2),
                  f"{prefix}輕鬆買進快線": round(float(row_t0.get("easy_buy")), 2),
                  f"{prefix}輕鬆賣出慢線": round(float(row_t0.get("easy_sell")), 2),                  
                  f"{prefix}輕鬆線乖離率(%)": round(float(row_t0.get('easy_line_bias')), 2),
                  f"{prefix}輕鬆線OLS斜率": round(float(row_t0.get('easy_line_slope')), 4),
                  
                  f"{prefix}MA60季線": round(float(row_t0.get("MA60")), 2),
                  f"{prefix}MA60斜率": round(float(row_t0.get("ma60_slope")), 4),   
                  f"{prefix}季線乖離率(%)": round(float(row_t0.get("ma60_bias")), 2),
                  f"{prefix}季線扣抵位置(%)": round(float(row_t0.get("ma60_deduct_bias")), 2),
                  
                  f"{prefix}MA240年線": round(float(row_t0["MA240"]), 2),
                  f"{prefix}MA240斜率": round(float(row_t0["ma240_slope"]), 4),
                  f"{prefix}年線乖離率(%)": round(float(row_t0["ma240_bias"]), 2),
                  f"{prefix}年線扣抵位置(%)": round(float(row_t0["ma240_deduct_bias"]), 2),
                                    
                  f"{prefix}均線多頭排列": bool(row_t0["is_bull_alignment"]),
                  f"{prefix}均線糾結度(%)": round(float(row_t0["ma_tangle_ratio"]), 2),
                  f"{prefix}T-1~T-3甩轎期最大成交量": round(float(row_t0["vol_shakeout_max"]), 2),

                  # 籌碼特徵
                  f"{prefix}外資買超(張)": safe_lots_from_shares(row_t0['Foreign_Investor']),
                  f"{prefix}投信買超(張)": safe_lots_from_shares(row_t0['Investment_Trust']),
                  f"{prefix}自營商買超(張)": safe_lots_from_shares(row_t0["Dealer_self"]),
                  f"{prefix}主力買超(張)": safe_lots_from_shares(row_t0['major_net']),
                  f"{prefix}外資近5日累計(張)": safe_lots_from_shares(row_t0['foreign_5d_shares_sum']),
                  f"{prefix}投信近5日累計(張)": safe_lots_from_shares(row_t0['trust_5d_shares_sum']),
                  f"{prefix}主力近5日累計(張)": safe_lots_from_shares(row_t0['major_5d_shares_sum']),

                  # ---  融資融券資料
                  f"{prefix}融資餘額(張)": safe_lots_from_lots(row_t0["MarginPurchaseTodayBalance"]),
                  f"{prefix}融資當日增減(張)": safe_lots_from_lots(row_t0['margin_diff_shares']),
                  f"{prefix}融資限額(張)": safe_lots_from_lots(row_t0["MarginPurchaseLimit"]),
                  f"{prefix}融資使用率(%)": safe_round(float(row_t0["margin_usage_pct"]), 2),                  
                  f"{prefix}融券餘額(張)": safe_lots_from_lots(row_t0["ShortSaleTodayBalance"]),
                  f"{prefix}融券當日增減(張)": safe_lots_from_lots(row_t0["short_diff_shares"]),
                  f"{prefix}融券限額(張)": safe_lots_from_lots(row_t0["ShortSaleLimit"]),
                  f"{prefix}融券使用率(%)": safe_round(float(row_t0["short_usage_pct"]), 2),  
                  
                  f"{prefix}券資比(%)": safe_round(float(row_t0["margin_short_ratio"]), 2),        
                  
                  # --- 🌟 新增：進階波動度、通道與當日微觀指標 (從 row_t0 提取) ---
                  f"{prefix}14日ATR波幅": round(float(row_t0["atr14"]), 2),
                  f"{prefix}14日ATR波動率(%)": round(float(row_t0["atr14_pct"]), 2),
                  f"{prefix}布林通道擠壓度(%)": round(float(row_t0["bb_bandwidth"]), 2),
                  f"{prefix}爆量Z分數": round(float(row_t0["vol_zscore"]), 2),
                  f"{prefix}VWAP價格": round(float(row_t0["vwap"]), 2),
                  f"{prefix}VWAP乖離率(%)": round(float(row_t0["vwap_bias"]), 2),
              }

              hit_record.update(t0_features)
          
              # =================================================================
              # ⏱️ 5. 前瞻與極值績效統計 (Performance Metrics)
              #=================================================================
              hit_record.update(fwd_perf)      # 寫入 T+1 ~ T+240 天期報酬率
              hit_record.update(extreme_perf)  # 寫入 MFE / MAE / 1Y極值與 Cat 走勢標籤

              day_hits.append(hit_record)
    except Exception as e:
        # 攔截該檔股票當天發生的任何例外    
        err_msg = f"⚠️ [股票掃描跳過] 股票: {stock_name}({str(stock_id)}) | 日期: {day_str}\n   錯誤類型: {type(e).__name__} - {e}\n"
        print(err_msg)
        error_logs.append(err_msg)
        traceback.print_exc()
        continue
        
    # 3. 🟢 當日所有股票掃描結束後，若有累積異常，直接呼叫 send_email_with_attachment 寄出一封總結信
  if error_logs:
      summary_body = f"【{day_str} [{funcname}] 策略歷史掃描異常數據彙整】\n\n"
      summary_body += f"當日共有 {len(error_logs)} 檔個股在掃描或欄位轉換時發生例外，系統已自動跳過並完成歷史掃描：\n\n"
      summary_body += "\n".join(error_logs)
      summary_body += "\n\n(此為系統自動發送之當日彙整報告)"

      try:
          send_email_with_attachment(
              file_paths=None,  # 🟢 傳入 None，直接作為純文字 Email 發送
              subject=f"⚠️ [數據異常彙整告警] {day_str} 共 {len(error_logs)} 筆資料例外",
              body=summary_body
          )
          print(f"📧 已成功寄出當日異常彙整通知信 (共彙整 {len(error_logs)} 筆異常)")
      except Exception as mail_err:
          print(f"❌ 彙整告警 Email 發送失敗: {mail_err}")
          
  return day_hits

def scan_qiantang_strategy_day_old(
    day_str: str,
    all_df_slice: pd.DataFrame,
    global_df: pd.DataFrame,
    stocks_dict: dict[str, dict],
    strategies: list,
    profiles_map: dict = BUY_PARAM_PROFILES,
    market_info: dict = None,  # 🌟傳入大盤指定日期的資料
    #market_dict: dict = None,  # 🌟 新增：傳入大盤資料秒查字典
) -> list:
  """單日個股選股掃描核心，並於觸發時附加全方位技術面、大盤環境、前瞻與極值績效"""
  day_hits = []

    
  # 1. 直接對全市場 K 線依 stock_id 分組
  grouped = all_df_slice.groupby("stock_id")

  for stock_id, group_df in grouped:
    sid = str(stock_id)

    # 2. 快速過濾與查詢監控股票資訊
    if sid not in stocks_dict:
      continue

    stock_info = stocks_dict[sid]
    stock_name = stock_info.get("name", "未知股票")
    stock_cat = stock_info.get("category", "MID100")

    df_single = group_df.sort_values("date").copy()
    if df_single.empty or len(df_single) < 5:
      continue

    df_single["category"] = stock_cat  # 將股票池分類直接加入df_single
      
    # 4. 查閱當日大盤環境數據
    #m_info = market_dict.get(day_str, {}) if market_dict else {}
    if not market_info:
        print(f"\n\n{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) {day_str} 日無大盤資料終止" )
      
    #print(f"{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) 開始掃描************************************" )
    try:
        # 執行當日單一股票掃描
        hits = scan_single_stock(
            df_single=df_single,
            func_list=strategies,
            param_profiles=profiles_map,
            market_info=market_info,
        )
    except Exception as e:
        # 攔截該檔股票當天發生的任何例外    
        print(f'⚠️ [股票掃描跳過] 股票代號: {str(stock_id)} | 日期: {day_str} | 錯誤: {e}')
        traceback.print_exc()    
        continue

    print(f"{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) 掃描結束  len(hits) : {len(hits)}************************************" )
      
    if hits:
      # 取得觸發當日 (Day T) 的預處理資料列
      latest_row = df_single.iloc[-1]
      close_price = round(float(latest_row["close"]), 2)
      vol_today = float(latest_row.get("Trading_Volume", 0))
      vol_lots = int(vol_today / 1000)
      amount_100m = round(float(vol_today * close_price / 100_000_000.0), 2)

      # 5. 計算第二類：前瞻天數報酬 (T+3, T+5, T+10, T+20, T+60, T+120, T+240)
      fwd_perf = calculate_forward_horizon_returns(
          stock_id=sid, trigger_date_str=day_str, global_df=global_df
      )

      # 6. 計算第二類：未來 1 年內最高/最低極值與軌跡風險 (MAE/MFE/登頂天數/Cat標籤)
      extreme_perf = calculate_one_year_extremes(
          stock_id=sid, trigger_date_str=day_str, global_df=global_df
      )   

      
        
      for hit in hits:
          # =================================================================
          # 📌 1. 基本資訊：實盤建倉買進日 (Day 0) 基礎標籤
          # =================================================================
          strat_func_name = hit.get("strategy_name", hit.get("選股策略", ""))
          formula_label = hit.get("選股策略", strat_func_name if strat_func_name else "未知策略")

          #print(f"{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) 掃描結束  hit : {hit}************************************" )
          
          try:
            delay_days_val = int(hit.get("delay_days", 0))
          except (ValueError, TypeError):
            delay_days_val = 0

          # 精準定位 Tbase 發動日相對資料列 (-1 - delay_days)
          t0_pos = -(1 + delay_days_val)
          if len(df_single) >= abs(t0_pos):
            row_t0 = df_single.iloc[t0_pos]
          else:
            row_t0 = latest_row

          hit_record = {
            "日期": day_str,              # 實盤建倉買進日 (Confirmation Date)
            "股票代號": sid,
            "名稱": stock_name,
            "選股池分類": stock_cat,
            "今日收盤": close_price,      # 實際買進成本價
            "今日成交量(張)": vol_lots,
            "成交金額(億元)": amount_100m,
            "選股策略": hit.get("選股策略", "未知策略"),  # 🌟 顯式寫入，防止 KeyError
          }

          # =================================================================
          # 🌟 2. 策略動態回傳資料 (Strategy Hits) ➔ 【移至大盤資料之前】
          # =================================================================
          # 自動透傳策略內部的自訂診斷指標（如：'所屬軌道'、'Tbase+3觀察期報酬'、'飆股豁免啟動' 等）
          # 既可保持 100% 欄位無損輸出，又不會覆蓋基本資訊

          #if delay_days_val > 0: 
          #  hit_record["右側觀察天數"] = delay_days_val
          
          for key, value in hit.items():
            if key in ["strategy_name", "選股策略"]:
                continue  # 忽略已顯式處理或廢棄的欄位                
            if key not in hit_record:
                hit_record[key] = value

          # =================================================================
          # 🛡️ 3. 大盤環境資訊 (Market Environment Info)
          # =================================================================
          if market_info and isinstance(market_info, dict):
            m_close = float(market_info.get("taiex_close", 0))
            m_ma60 = float(market_info.get("taiex_MA60", 0))

            hit_record.update({
                "大盤收盤": m_close,
                "大盤位階": ("大盤>MA60" if (m_close > 0 and m_ma60 > 0 and m_close > m_ma60) else "大盤<=MA60"),
                "大盤當日漲跌幅(%)": round(float(market_info.get("taiex_change_pct", 0)), 2),
                "大盤EMA60斜率(5日差值/OLS)": round(float(market_info.get("taiex_EMA60_slope", 0)), 4),
                "大盤EMA60月乖離率(%)": round(float(market_info.get("taiex_ema60_bias_pct", 0)), 2),
                "大盤月線乖離率(%)": round(float(market_info.get("taiex_ma20_bias_pct", 0)), 2),
                "大盤季線乖離率(%)": round(float(market_info.get("taiex_ma60_bias_pct", 0)), 2),
                "大盤年線乖離率(%)": round(float(market_info.get("taiex_ma240_bias_pct", 0)), 2),
                "大盤季線與年線乖離率(%)": round(float(market_info.get("taiex_ma60_ma240_bias_pct", 0)), 2),
            })

          #print(f"{sys._getframe().f_code.co_name} [{sid}] {stock_name} ({stock_cat}) delay_days_val : {delay_days_val}")
          
          # =================================================================
          # 🧬 欄位 4: T0 / Tbase 發動日技術面與籌碼基因特徵 (根據 row_t0 提取)
          # -------------------------------------------------------------
          # 🌟 判斷是否有 delay_days 機制，動態為發動日特徵加上 "Tbase" 前綴
          print(f"row_t0.get('Trading_Volume', 0) : {row_t0.get('Trading_Volume', 0.0)}, 日期: {day_str}, 股票代號 : {sid}, t0_pos : {t0_pos}")
          
          vol_t0_lots = int(round(float(row_t0.get("Trading_Volume", 0.0)) / 1000.0))
          prefix = "Tbase " if delay_days_val > 0 else ""

          # 1. 當存在 delay_days 時，補上 Tbase 基礎發動日資訊 (日期/收盤/成交量)
          if delay_days_val > 0:
              vol_t0_lots = int(round(float(row_t0.get('Trading_Volume', 0)) / 1000.0))
              hit_record.update({
                  "Tbase發動日期": str(row_t0.get('date', day_str)),
                  "Tbase收盤價": round(float(row_t0.get('close', close_price)), 2),
                  "Tbase成交量(張)": vol_t0_lots,
              })

          # 2. 寫入 Tbase 發動日特徵 (全數統一加上 f"{prefix}..." 前綴)
          t0_features = {
              # K 線型態與特徵
              f"{prefix}實體K棒比例(%)": round(float(row_t0.get('body_ratio', 0)), 2),
              f"{prefix}上影線比例(%)": round(float(row_t0.get('upper_shadow_ratio', 0)), 2),
              f"{prefix}是否紅K": bool(row_t0.get('is_red_k', True)),
              f"{prefix}距52週高點(%)": (
                  round(float(row_t0['dist_to_52w_high_pct']), 2)
                  if ('dist_to_52w_high_pct' in row_t0 and pd.notnull(row_t0['dist_to_52w_high_pct']))
                  else "N/A"
              ),
              f"{prefix}打底沉澱天數": int(row_t0.get('base_consolidation_days', 0)),
              # 均線與動能特徵
              f"{prefix}單筆均張(SPT)": round(float(row_t0.get('shares_per_trans', 0)), 2),
              f"{prefix}輕鬆線乖離率(%)": round(float(row_t0.get('easy_line_bias', 0)), 2),
              f"{prefix}輕鬆線OLS斜率": round(float(row_t0.get('easy_line_slope', 0)), 4),
              f"{prefix}季線乖離率(%)": round(float(row_t0.get('ma60_bias', 0)), 2),
              f"{prefix}年線乖離率(%)": (
                  round(float(row_t0['ma240_bias']), 2)
                  if ('ma240_bias' in row_t0 and pd.notnull(row_t0['ma240_bias']))
                  else "N/A"
              ),
              f"{prefix}年線扣抵位置(%)": (
                  round(float(row_t0['ma240_deduct_bias']), 2)
                  if ('ma240_deduct_bias' in row_t0 and pd.notnull(row_t0['ma240_deduct_bias']))
                  else "N/A"
              ),
              f"{prefix}均線多頭排列": bool(row_t0.get('is_bull_alignment', False)),
              f"{prefix}均線糾結度(%)": (
                  round(float(row_t0['ma_tangle_ratio']), 2)
                  if ('ma_tangle_ratio' in row_t0 and pd.notnull(row_t0['ma_tangle_ratio']))
                  else "N/A"
              ),
              # 籌碼特徵
              f"{prefix}外資買超(張)": safe_lots_from_shares(row_t0.get('Foreign_Investor')),
              f"{prefix}投信買超(張)": safe_lots_from_shares(row_t0.get('Investment_Trust')),
              f"{prefix}主力買超(張)": safe_lots_from_shares(row_t0.get('major_net')),
              f"{prefix}外資近5日累計(張)": safe_lots_from_shares(row_t0.get('foreign_5d_shares_sum')),
              f"{prefix}投信近5日累計(張)": safe_lots_from_shares(row_t0.get('trust_5d_shares_sum')),
              f"{prefix}主力近5日累計(張)": safe_lots_from_shares(row_t0.get('major_5d_shares_sum')),
              f"{prefix}融資當日增減(張)": safe_lots_from_shares(row_t0.get('margin_diff_shares')),
          }

          hit_record.update(t0_features)
          
          """
          hit_record.update({        
            # K線型態與特徵
            "實體K棒比例(%)": round(float(row_t0.get("body_ratio", 0)), 2),
            "上影線比例(%)": round(float(row_t0.get("upper_shadow_ratio", 0)), 2),
            "是否紅K": bool(row_t0.get("is_red_k", True)),
            "距52週高點(%)": round(float(row_t0["dist_to_52w_high_pct"]), 2) if ("dist_to_52w_high_pct" in row_t0 and pd.notnull(row_t0["dist_to_52w_high_pct"])) else "N/A",
            "打底沉澱天數": int(row_t0.get("base_consolidation_days", 0)),
            
            # 均量與動能
            "單筆均張(SPT)": round(float(row_t0.get("shares_per_trans", 0)), 2),
            "前5日均量(張)": int(round(float(row_t0.get("vol_ma5_prior", row_t0.get("vol_ma5", 0))) / 1000.0)),
            "前20日均量(張)": int(round(float(row_t0.get("vol_ma20_prior", row_t0.get("vol_ma20", 0))) / 1000.0)),
            "前5日均量斜率(%/日)": round(float(row_t0.get("vol_ma5_slope_prior_pct", 0)), 2),
            "前20日均量斜率(%/日)": round(float(row_t0.get("vol_ma20_slope_prior_pct", 0)), 2),
            "前5日均量斜率(張/日)": round(float(row_t0.get("vol_ma5_slope_prior_lots", 0)), 1),
            "前20日均量斜率(張/日)": round(float(row_t0.get("vol_ma20_slope_prior_lots", 0)), 1),
        
            # 輕鬆線與均線位階 (帶新股 N/A 安全護城河)
            "輕鬆線價格": round(float(row_t0.get("easy_line", 0)), 2),
            "輕鬆線乖離率(%)": round(float(row_t0.get("easy_line_bias", 0)), 2),
            "輕鬆線OLS斜率": round(float(row_t0.get("easy_line_slope", 0)), 4),
            "MA60季線": round(float(row_t0.get("MA60", 0)), 2),
            "MA60斜率": round(float(row_t0.get("ma60_slope", 0)), 4),
            "季線乖離率(%)": round(float(row_t0.get("ma60_bias", 0)), 2),
            "季線扣抵位置(%)": round(float(row_t0.get("ma60_deduct_bias", 0)), 2),
            "MA240年線": round(float(row_t0["MA240"]), 2) if ("MA240" in row_t0 and pd.notnull(row_t0["MA240"])) else "N/A",
            "MA240斜率": round(float(row_t0.get("ma240_slope", 0)), 4),
            "年線乖離率(%)": round(float(row_t0["ma240_bias"]), 2) if ("ma240_bias" in row_t0 and pd.notnull(row_t0["ma240_bias"])) else "N/A",
            "年線扣抵位置(%)": round(float(row_t0["ma240_deduct_bias"]), 2) if ("ma240_deduct_bias" in row_t0 and pd.notnull(row_t0["ma240_deduct_bias"])) else "N/A",
            "均線多頭排列": bool(row_t0.get("is_bull_alignment", False)),
            "均線糾結度(%)": round(float(row_t0["ma_tangle_ratio"]), 2) if ("ma_tangle_ratio" in row_t0 and pd.notnull(row_t0["ma_tangle_ratio"])) else "N/A",
          
            # 籌碼特徵 (以 safe_lots 防護安全寫入)
            "外資買超(張)": safe_lots_from_shares(row_t0.get("Foreign_Investor")),
            "投信買超(張)": safe_lots_from_shares(row_t0.get("Investment_Trust")),
            "自營商買超(張)": safe_lots_from_shares(row_t0.get("Dealer_self")),
            "主力買超(張)": safe_lots_from_shares(row_t0.get("major_net")),
            "外資近5日累計(張)": safe_lots_from_shares(row_t0.get("foreign_5d_shares_sum")),
            "投信近5日累計(張)": safe_lots_from_shares(row_t0.get("trust_5d_shares_sum")),
            "主力近5日累計(張)": safe_lots_from_shares(row_t0.get("major_5d_shares_sum")),
            "融資餘額(張)": safe_lots_from_lots(row_t0.get("MarginPurchaseTodayBalance")),
            "融資當日增減(張)": safe_lots_from_lots(row_t0.get("margin_diff_shares")),
            "融券餘額(張)": safe_lots_from_lots(row_t0.get("ShortSaleTodayBalance")),
            "融券當日增減(張)": safe_lots_from_lots(row_t0.get("short_diff_shares")),
          })
          """

          # =================================================================
          # ⏱️ 5. 前瞻與極值績效統計 (Performance Metrics)
          # =================================================================
          hit_record.update(fwd_perf)      # 寫入 T+1 ~ T+240 天期報酬率
          hit_record.update(extreme_perf)  # 寫入 MFE / MAE / 1Y極值與 Cat 走勢標籤

          day_hits.append(hit_record)
          
    """
    if hits:
      # 取得觸發當日 (Day T) 的預處理資料列
      latest_row = df_single.iloc[-1]
      close_price = round(float(latest_row["close"]), 2)
      vol_today = float(latest_row.get("Trading_Volume", 0))
      vol_lots = int(vol_today / 1000)
      amount_100m = round(float(vol_today * close_price / 100_000_000.0), 2)

      # 4. 查閱當日大盤環境數據
      #m_info = market_dict.get(day_str, {}) if market_dict else {}
      m_close = float(market_info.get("taiex_close"))
      m_ma60 = float(market_info.get("taiex_MA60"))

      # 5. 計算第二類：前瞻天數報酬 (T+3, T+5, T+10, T+20, T+60, T+120, T+240)
      fwd_perf = calculate_forward_horizon_returns(
          stock_id=sid, trigger_date_str=day_str, global_df=global_df
      )

      # 6. 計算第二類：未來 1 年內最高/最低極值與軌跡風險 (MAE/MFE/登頂天數/Cat標籤)
      extreme_perf = calculate_one_year_extremes(
          stock_id=sid, trigger_date_str=day_str, global_df=global_df
      )

      for hit in hits:
          strat_func_name = hit.get("strategy_name", "")
          formula_label = hit.get("選股公式", strat_func_name)
          delay_days_val = hit.get("delay_days", 0)  # 若無 delay_days 則預設為 0

          # 依 delay_days 動能精準定位 Tbase 發動日相對資料列 (-1 - delay_days)
          if len(df_single) >= (1 + delay_days_val):
              t0_pos = -(1 + delay_days_val)
              row_t0 = df_single.iloc[t0_pos]
          else:
              row_t0 = latest_row

          # =================================================================
          # 📌 第一部分：買進日資訊 (Entry Date — 實盤下單 Day 0)
          # =================================================================
          hit_record = {
              "日期": day_str,  # 實盤建倉買進日 (Tbase + delay_days)
              "股票代號": sid,
              "名稱": stock_name,
              "選股池分類": stock_cat,
              "今日收盤": close_price,  # 實際買進成本價
              "今日成交量(張)": vol_lots,
              "成交金額(億元)": amount_100m,
              "選股公式": formula_label,
              "strategy_name": strat_func_name,
              "操作建議": hit.get("操作建議", hit.get("detail", "")),
              # 建倉日大盤環境
              "大盤位階": ("大盤>MA60" if m_close > m_ma60 else "大盤<=MA60"),
              "大盤當日漲跌幅(%)": round(float(market_info.get("taiex_change_pct", 0)), 2),
              "大盤月線乖離率(%)": round(float(market_info.get("taiex_ma20_bias_pct", 0)), 2),
              "大盤季線乖離率(%)": round(float(market_info.get("taiex_ma60_bias_pct", 0)), 2),
              "大盤年線乖離率(%)": round(float(market_info.get("taiex_ma240_bias_pct", 0)), 2),
              "大盤季線與年線乖離率(%)": round(float(market_info.get("taiex_ma60_ma240_bias_pct", 0)), 2),
          }

          # =================================================================
          # 🎯 第二部分：訊號觸發日資料 (Signal Trigger Date — Tbase 起漲基因)
          # =================================================================
          # 寫入右側觀察指標
          formal_ret_key = f"Tbase+{delay_days_val}觀察期報酬"
          hit_record["右側觀察天數"] = delay_days_val
          hit_record[formal_ret_key] = hit.get(formal_ret_key, hit.get(f"T+{delay_days_val}觀察期報酬", "N/A"))



          # 讀取 Tbase 發動當天的特徵指標
          vol_t0_lots = int(round(float(row_t0.get("Trading_Volume", 0)) / 1000.0))
          hit_record.update({
              "Tbase發動日期": str(row_t0.get("date", day_str)),
              "Tbase收盤價": round(float(row_t0.get("close", close_price)), 2),
              "Tbase成交量(張)": vol_t0_lots,
              f"{prefix}單筆均張(SPT)": round(float(row_t0.get("shares_per_trans", 0)), 2),
              "前5日均量(張)": int(round(float(row_t0.get("vol_ma5_prior", row_t0.get("vol_ma5", 0))) / 1000.0)),
              "前20日均量(張)": int(round(float(row_t0.get("vol_ma20_prior", row_t0.get("vol_ma20", 0))) / 1000.0)),
              "前5日均量斜率(%/日)": round(float(row_t0.get("vol_ma5_slope_prior_pct", 0)), 2),
              "前20日均量斜率(%/日)": round(float(row_t0.get("vol_ma20_slope_prior_pct", 0)), 2),
              "前5日均量斜率(張/日)": round(float(row_t0.get("vol_ma5_slope_prior_lots", 0)), 1),
              "前20日均量斜率(張/日)": round(float(row_t0.get("vol_ma20_slope_prior_lots", 0)), 1),
              "量價共振標記": bool(hit.get("量價共振標記", False)),
              # 輕鬆線動能 (Tbase)
              "輕鬆線價格": round(float(row_t0.get("easy_line", 0)), 2),
              "輕鬆線乖離率(%)": round(float(row_t0.get("easy_line_bias", 0)), 2),
              "輕鬆線OLS斜率": round(float(row_t0.get("easy_line_slope", 0)), 4),
              # 均線位階與扣抵 (Tbase)
              "MA60季線": round(float(row_t0.get("MA60", 0)), 2),
              "季線乖離率(%)": round(float(row_t0.get("ma60_bias", 0)), 2),
              "季線扣抵位置(%)": round(float(row_t0.get("ma60_deduct_bias", 0)), 2),
              "MA240年線": (
                  round(float(row_t0["MA240"]), 2)
                      if ("MA240" in row_t0 and pd.notnull(row_t0["MA240"]))
                      else "N/A"
              ),
              "年線乖離率(%)": (
                  round(float(row_t0["ma240_bias"]), 2)
                      if ("ma240_bias" in row_t0 and pd.notnull(row_t0["ma240_bias"]))
                      else "N/A"
              ),
              "年線扣抵位置(%)": (
                  round(float(row_t0["ma240_deduct_bias"]), 2)
                      if ("ma240_deduct_bias" in row_t0 and pd.notnull(row_t0["ma240_deduct_bias"]))
                      else "N/A"
              ),
              "MA60斜率": round(float(row_t0.get("ma60_slope", 0)), 4),
              "MA240斜率": round(float(row_t0.get("ma240_slope", 0)), 4),
              "均線多頭排列": bool(row_t0.get("is_bull_alignment", False)),
              "均線糾結度(%)": (
                  round(float(row_t0["ma_tangle_ratio"]), 2)
                      if ("ma_tangle_ratio" in row_t0 and pd.notnull(row_t0["ma_tangle_ratio"]))
                      else "N/A"
              ),
              # K線型態與特徵 (Tbase)
              "實體K棒比例(%)": round(float(row_t0.get("body_ratio", 0)), 2),
              "上影線比例(%)": round(float(row_t0.get("upper_shadow_ratio", 0)), 2),
              "是否紅K": bool(row_t0.get("is_red_k", True)),
              "距52週高點(%)": (
                  round(float(row_t0["dist_to_52w_high_pct"]), 2)
                      if ("dist_to_52w_high_pct" in row_t0 and pd.notnull(row_t0["dist_to_52w_high_pct"]))
                      else "N/A"
              ),
              "打底沉澱天數": int(row_t0.get("base_consolidation_days", 0)),
              # 籌碼特徵 (Tbase 發動日動態)
              "外資買超(張)": safe_lots_from_shares(row_t0.get("Foreign_Investor")),
              "投信買超(張)": safe_lots_from_shares(row_t0.get("Investment_Trust")),
              "自營商買超(張)": safe_lots_from_shares(row_t0.get("Dealer_self")),
              "主力買超(張)": safe_lots_from_shares(row_t0.get("major_net")),
              "外資近5日累計(張)": safe_lots_from_shares(row_t0.get("foreign_5d_shares_sum")),
              "投信近5日累計(張)": safe_lots_from_shares(row_t0.get("trust_5d_shares_sum")),
              "主力近5日累計(張)": safe_lots_from_shares(row_t0.get("major_5d_shares_sum")),
              "融資餘額(張)": safe_lots_from_lots(row_t0.get("MarginPurchaseTodayBalance")),
              "融資當日增減(張)": safe_lots_from_lots(row_t0.get("margin_diff_shares")),
              "融券餘額(張)": safe_lots_from_lots(row_t0.get("ShortSaleTodayBalance")),
              "融券當日增減(張)": safe_lots_from_lots(row_t0.get("short_diff_shares")),
          })

          # =================================================================
          # ⏱️ 第三部分：績效統計 (Performance Metrics — 建倉後持續追蹤)
          # =================================================================
          hit_record.update(fwd_perf)      # 寫入 T+1 ~ T+240 天期報酬率
          hit_record.update(extreme_perf)  # 寫入 MFE / MAE / 1Y極值與 Cat 走勢標籤

          day_hits.append(hit_record)
    """
  return day_hits

def run_qiantang_strategy_range_scan(
    source=CHOSEN_SOURCE,
    stock_mode=STOCK_MODE,
    stock_data=STOCK_INPUT,
    strategies=TEST_QIANTANG_STRATEGY,
    start_date_str=TEST_START_DATE,
    end_date_str=TEST_END_DATE,
):
  """執行錢塘潮多方選股指定天期歷史掃描並產出報表 (含全方位買進特徵與後續軌跡分析)"""
  tz_tw = timezone(timedelta(hours=8))
  start_date = datetime.strptime(start_date_str, "%Y-%m-%d").replace(
      tzinfo=tz_tw
  )
  end_date = datetime.strptime(end_date_str, "%Y-%m-%d").replace(
      tzinfo=tz_tw
  )

  if end_date < start_date:
    raise ValueError("❌ 結束日期不能小於開始日期！")

  if not strategies:
    raise ValueError("❌ [錯誤] 未指定 TEST_QIANTANG_STRATEGY 策略清單！")

  # 1. 解析與驗證監控股票清單
  stock_records = parse_and_validate_stocks(
      stock_mode=stock_mode, stock_data=stock_data
  )

  if not stock_records:
    print(f"❌ [錯誤] 無法解析股票清單 ({stock_data})。")
    return

  stock_ids = list(stock_records.keys())

  print(
      f"🧪 [測試啟動] 錢塘潮多方策略歷史掃描 ({start_date_str} ~"
      f" {end_date_str})"
  )
  print(f"📡 監控數量：{len(stock_ids)} 檔個股 ({stock_ids})\n")

  # 2. 準備歷史數據抓取區間 (含前推緩衝天數與未來 1 年極值區間)
  fetch_start_str = (start_date - timedelta(days=DAYS_BEFORE)).strftime(
      "%Y-%m-%d"
  )
  fetch_end_str = (end_date + timedelta(days=365)).strftime("%Y-%m-%d")

  print(
      "📡 正在向 FinMind/yfinance 批量抓取歷史與未來 K 線資料"
      f" ({fetch_start_str} ~ {fetch_end_str})..."
  )
  stock_name_dict, dl = get_stock_name_dict()

  global_df = fm_get_complete_stock_data(
      dl, stock_records, fetch_start_str, fetch_end_str
  )
  if global_df.empty:
    print("❌ [錯誤] 數據抓取為空，結束執行。")
    return

  # 3. 全域個股指標預處理 (計算輕鬆線動能、SMA/EMA、扣抵位置、K線型態、打底天數等)
  print("⚡ 正在執行全域技術面與籌碼替代指標預處理...")
  global_df = preprocess_all_technical_indicators(global_df)
  print("✅ 全域指標預處理完成！\n")

  # 4. 取得大盤 (TAIEX) 均線/漲跌幅秒查字典與台股官方交易日曆
  print("📡 正在擷取大盤 (TAIEX) 均線數據與官方交易日曆...")
  market_dict = fetch_market_ema_dict(dl, fetch_start_str, fetch_end_str)
  trading_days_set = get_fm_trading_days(fetch_start_str, fetch_end_str)

  if trading_days_set:
    print(
        f"✅ 成功載入 FinMind 交易日清單，共 {len(trading_days_set)} 個交易日。"
    )
  else:
    print("⚠ 無法取得 FinMind 交易日，將自動退回僅過濾週末機制。")

  print("✅ 大盤均線字典與交易日曆準備完畢！\n")

  # 5. 逐日推進監控掃描迴圈
  #results_by_formula = {strat.__name__: [] for strat in strategies}

  results_by_strat = {}
  
  all_hits_list = []
  current_day = start_date

  while current_day <= end_date:
    day_str = current_day.strftime("%Y-%m-%d")


    # =================================================================
    # 🛑 關卡 1：台股交易日過濾 (非開盤日直接秒過)
    # =================================================================
    if trading_days_set:
      if day_str not in trading_days_set:
        print(f"{sys._getframe().f_code.co_name}  [✕] 🛑 {day_str} 日, 非交易日 ➔ 直接中斷當日掃描！")
        current_day += timedelta(days=1)
        continue
    else:
      if current_day.weekday() >= 5:
        print(f"{sys._getframe().f_code.co_name}  [✕] 🛑 {day_str} 日, 非交易日(週六、日) ➔ 直接中斷當日掃描！")
        current_day += timedelta(days=1)
        continue

        # =================================================================
    # 🛡 關卡 2：大盤趨勢第一道防線 (雙重確認：價格 > EMA60 且 斜率 > 0)
    # =================================================================

    market_info = market_dict.get(day_str)
    if not market_info:
       print(f"{sys._getframe().f_code.co_name}  [✕] 🛑 {day_str} 日, 無大盤風控資料 ➔ 直接中斷當日掃描！")
       current_day += timedelta(days=1)
       continue

    print(f"\n\n{sys._getframe().f_code.co_name}  [✓] 🛡️ {day_str} 日, 有大盤風控資料 ➔ 執行掃描！")
    
    """
    if USE_MARKET_FILTER:
        market_info = market_dict.get(day_str)
        if market_info:
            m_close = market_info.get("close", 0)
            m_ema = market_info.get(MARKET_FILTER_KEY, 0)
            m_slope = market_info.get("EMA60_slope", 0)  # 🌟 1. 取出大盤 EMA60 斜率    
            print(f"EMA60_slope : {m_slope}\n")
            # 🌟 2. 雙重防線：當大盤 <= EMA60 季線 或 斜率 <= 0 (走平/向下) 時，當天跳過不選股
            if m_close <= m_ema or m_slope <= 0:
                current_day += timedelta(days=1)
                continue
    """
      
    """
    # =================================================================
    # 🛡 關卡 2：大盤趨勢第一道防線 (當日大盤未站上趨勢防線則暫停選股)
    # =================================================================
      if USE_MARKET_FILTER:
      market_info = market_dict.get(day_str)
      if market_info:
        m_close = market_info.get("close", 0)
        m_ema = market_info.get(MARKET_FILTER_KEY, 0)

        # 當大盤收盤價 <= 防守線時，當天直接跳過不選股
        if m_close <= m_ema:
          current_day += timedelta(days=1)
          continue
    """
    # =================================================================
    # 🎯 階段 3：切割截至當日為止的歷史數據並執行選股
    # =================================================================
    day_data_cutoff = current_day.replace(hour=23, minute=59, second=59)
    all_df_slice = global_df[
        global_df["date"] <= day_data_cutoff.strftime("%Y-%m-%d")
    ].copy()

    if all_df_slice.empty:
      current_day += timedelta(days=1)
      continue

    # 執行當日選股掃描 (🌟 補傳入 market_dict 供大盤特徵寫入)
    day_hits = scan_qiantang_strategy_day(
        day_str=day_str,
        all_df_slice=all_df_slice,
        global_df=global_df,
        stocks_dict=stock_records,
        strategies=strategies,
        profiles_map=BUY_PARAM_PROFILES,
        market_info=market_info,
    )

    if day_hits:
      print(
          f"⚡ [{day_str}] 選股掃描完成，共觸發 {len(day_hits)} 筆訊號。"
      )
      for record in day_hits:
        all_hits_list.append(record)

        # 🌟 2. 動態建 Key 寫入 results_by_strat
        s_name = record["選股策略"]
        if s_name not in results_by_strat:
            results_by_strat[s_name] = []
            
        results_by_strat[s_name].append(record)
          
        """
        s_name = record["選股策略"]
        if s_name in results_by_formula:
          results_by_formula[s_name].append(record)
        """
     
    current_day += timedelta(days=1)

  # =====================================================================
  # 6. 彙整數據與產出報表 (全動態繼承所有分析欄位)
  # =====================================================================  
  tw_time = datetime.now(tz_tw)
  current_time_str = tw_time.strftime("%Y%m%d_%H%M")

  # 🌟 核心修改：針對「各個別策略」獨立執行波段去重與標記
  for strat_name, data_list in results_by_strat.items():
      if data_list:
          print(f"🔄 正在對個別策略 [{strat_name}] 進行波段 First Trigger 去重與標記...")
          results_by_strat[strat_name] = calculate_wave_dedup_info(data_list)

  """
  for strat in strategies:
      func_name = strat.__name__
      if func_name in results_by_formula and results_by_formula[func_name]:
          print(f"🔄 正在對個別策略 [{func_name}] 進行波段 First Trigger 去重與標記...")
          # 傳入該策略獨立的選股串列，產出專屬的波段群組編號與首發標籤
          results_by_formula[func_name] = calculate_wave_dedup_info(results_by_formula[func_name])
  """
    
  file_name = f"錢塘潮選股歷史報告_含績效分析_{start_date_str}_to_{end_date_str}_{current_time_str}.xlsx"
  file_path = os.path.abspath(file_name)

  # 🌟 全動態多策略去重與合併：完整保留 hit_record 裡所有的 30+ 個特徵欄位
  dashboard_dict = {}
  for hit in all_hits_list:
    key = (hit["日期"], hit["股票代號"])
    if key not in dashboard_dict:
      item = hit.copy()
      item["符合公式清單"] = [hit["選股策略"]]
      dashboard_dict[key] = item
    else:
      dashboard_dict[key]["符合公式清單"].append(hit["選股策略"])

  dashboard_rows = []
  for item in dashboard_dict.values():
    formulas = list(set(item["符合公式清單"]))
    row_data = item.copy()
    row_data["符合公式總數"] = len(formulas)
    row_data["符合公式明細"] = "、".join(formulas)
    row_data.pop("選股策略", None)  # 移除單一公式欄位，改用明細欄位代替
    dashboard_rows.append(row_data)

  dashboard_df = (
      pd.DataFrame(dashboard_rows).sort_values(
          by=["日期", "符合公式總數"], ascending=[False, False]
      )
      if dashboard_rows
      else pd.DataFrame()
  )

  # 條件式輸出 Excel 報表
  if EXPORT_EXCEL:
    
    # 🌟 防呆檢查：若區間內無任何策略觸發，安全結束
    if not all_hits_list:
        print("ℹ️ [提示] 該天期區間內無任何策略觸發符合條件之個股，安全結束報表匯出與後續作業。")
        return
        
    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        # Sheet 1: 綜合強勢股儀表板
        
        # 直接進行 Dashboard 彙整與 Excel 匯出
        print(f"📊 開始彙整策略觸發結果，共 {len(all_hits_list)} 筆觸發紀錄...")
        
        dashboard_df.to_excel(writer, sheet_name="🎯 綜合強勢股儀表板", index=False)

        # Sheet 2~N: 個別策略詳細結果 (依 results_by_strat 動態開頁)
        for strat_name, data_list in results_by_strat.items():
            if data_list:
                sheet_df = pd.DataFrame(data_list)
                
                # 🌟 3. 取後 31 個字元切片，防止工作表名稱過長報錯
                safe_sheet_name = str(strat_name)[-31:]
                
                sheet_df.to_excel(writer, sheet_name=safe_sheet_name, index=False)

        """
      dashboard_df.to_excel(
          writer, sheet_name="🎯 區間綜合強勢股儀表板", index=False
      )

      for strat in strategies:
        func_name = strat.__name__
        data_list = results_by_formula.get(func_name, [])
        sheet_df = pd.DataFrame(data_list)
        if sheet_df.empty:
          sheet_df = pd.DataFrame()
        else:
          sheet_df = sheet_df.drop(
              columns=["strategy_name"], errors="ignore"
          )
        
        sheet_label = (
            data_list[0].get("選股公式", func_name) if data_list else func_name
        )
        sheet_df.to_excel(writer, sheet_name=sheet_label, index=False)
        """

    print(
        "\n🎉 區間掃描完成！包含績效分析之終極選股 Excel 報告已成功匯出至：【"
        f"{file_path}】"
    )
  else:
    print("\nℹ [提示] EXPORT_EXCEL 為 False，已略過 Excel 報表的本地產出。")

  # =====================================================================
  # 🌟 檔案輸出控制與資料夾建立 (CSV 儀表板與單策略檔匯出)
  # =====================================================================
  csv_file_path = None
  strat_tag = (
      "_".join([s.__name__ for s in strategies]) if strategies else "qiantang"
  )

  # =====================================================================
  # 🌟 統一定義輸出資料夾名稱與絕對路徑 (供 CSV、Excel 與繪圖模組共用)
  # =====================================================================
  mkt_tag = "大盤濾網" if USE_MARKET_FILTER else "無大盤濾網"

  sub_folder_name = f"qiantang_test_report/{start_date_str}_to_{end_date_str}_{current_time_str}_{mkt_tag}_{PULLBACK_LIMIT_PCT}"
    
  output_dir = os.path.abspath(os.path.join("data", sub_folder_name))
  os.makedirs(output_dir, exist_ok=True)
    
  if EXPORT_CSV:
    # 1. 建立輸出資料夾

    # 2. 輸出綜合儀表板 CSV 檔
    csv_file_name = (
        f"dashboard_summary_{start_date_str}_to_{end_date_str}_{current_time_str}.csv"
    )
    csv_file_path = os.path.join(output_dir, csv_file_name)
    dashboard_df.to_csv(csv_file_path, index=False, encoding="utf-8-sig")

    # 寫入頂部 Meta 標頭資訊
    with open(csv_file_path, "r", encoding="utf-8-sig") as f:
      original_content = f.read()

    with open(csv_file_path, "w", encoding="utf-8-sig") as f:
      f.write(f"策略程式: ,{strat_tag}, Stock Data:,{stock_data}, 大盤濾網: {USE_MARKET_FILTER}\n")
      f.write(original_content)

    print(f"📊 綜合儀表板 CSV 檔已成功匯出至：【{csv_file_path}】")

    # 3. 將各策略獨立輸出為專屬 CSV 檔
    """
    for strat in strategies:
      func_name = strat.__name__
      data_list = results_by_strat.get(func_name, [])
      sheet_df = pd.DataFrame(data_list)

      if sheet_df.empty:
        sheet_df = pd.DataFrame()
      
      else:
        sheet_df = sheet_df.drop(
            columns=["strategy_name"], errors="ignore"
          )
      """
    for strat_name, data_list in results_by_strat.items():
      if data_list:
        sheet_df = pd.DataFrame(data_list)
        sheet_df = sheet_df.drop(columns=["strategy_name"], errors="ignore")
          
        strat_csv_name = (
          f"{strat_name}_{start_date_str}_to_{end_date_str}_{current_time_str}.csv"
        )
        strat_csv_path = os.path.join(output_dir, strat_csv_name)
        sheet_df.to_csv(strat_csv_path, index=False, encoding="utf-8-sig")

        with open(strat_csv_path, "r", encoding="utf-8-sig") as f:
          strat_orig_content = f.read()

        with open(strat_csv_path, "w", encoding="utf-8-sig") as f:
          f.write(f"策略公式: ,{strat_name}, Stock Data:,{stock_data}, 大盤濾網: {USE_MARKET_FILTER}\n")
          f.write(strat_orig_content)

        print(f"📁 單獨策略 CSV 檔 [{strat_name}] 已成功匯出至：【{strat_csv_path}】")
  else:
    print("ℹ [提示] EXPORT_CSV 為 False，已略過 CSV 檔的本地產出。")

  # =====================================================================
  # 8. 自動備份至 NAS 伺服器
  # =====================================================================
  if os.getenv("NAS_SFTP_PATH"):
    if EXPORT_EXCEL and os.path.exists(file_path):
      remote_excel_path = (
          f"{os.getenv('NAS_SFTP_PATH')}/{sub_folder_name}/{file_name}"
      )
      try:
        archive_and_cleanup(file_path, remote_excel_path)
        print(f"📦 Excel 報告已備份至 NAS：{remote_excel_path}")
      except Exception as e:
        print(f"⚠ Excel NAS 備份失敗: {e}")

    if EXPORT_CSV:
      if csv_file_path and os.path.exists(csv_file_path):
        remote_csv_path = (
            f"{os.getenv('NAS_SFTP_PATH')}/{sub_folder_name}/{csv_file_name}"
        )
        try:
          archive_and_cleanup(csv_file_path, remote_csv_path)
          print(
              "📦 綜合儀表板 CSV 已成功備份至 NAS"
              f" 並清理本地：{remote_csv_path}"
          )
        except Exception as e:
          print(f"⚠ 綜合儀表板 CSV NAS 備份失敗: {e}")

      for strat_name in results_by_strat.keys():
        strat_csv_name = (f"{strat_name}_{start_date_str}_to_{end_date_str}_{current_time_str}.csv")
        strat_csv_path = os.path.join(output_dir, strat_csv_name)

        if os.path.exists(strat_csv_path):
          remote_strat_csv_path = (
              f"{os.getenv('NAS_SFTP_PATH')}/{sub_folder_name}/{strat_csv_name}"
          )
          try:
            archive_and_cleanup(strat_csv_path, remote_strat_csv_path)
            print(
                f"📦 單獨策略 CSV [{strat_name}]"
                f" 已成功備份至 NAS：{remote_strat_csv_path}"
            )
          except Exception as e:
            print(f"⚠ 單獨策略 CSV [{strat_name}] NAS 備份失敗: {e}")

  # ==============================================================================
  # SECTION 7. 自動繪製股票波段 K 線走勢圖 (Wave Charts Generation)
  # ==============================================================================
  if GENERATE_WAVE_CHARTS and not dashboard_df.empty:
    # 🌟 直接從子模組匯入，避開 utils/__init__.py 的影響
    from utils.wave_chart_generator import generate_qiantang_wave_charts

    # 🌟 核心修改：繪圖前，直接為跨策略的 dashboard_df 補上波段去重編號
    dashboard_records = calculate_wave_dedup_info(dashboard_df.to_dict('records'))
    dashboard_df = pd.DataFrame(dashboard_records)
    
    wave_output_dir = os.path.join(output_dir, "dashboard_wave_plots")
    print("\n📈 正在根據波段規則繪製股票 K 線走勢圖...")

    nas_path = (
        f"{os.getenv('NAS_SFTP_PATH').rstrip('/')}/{sub_folder_name}"
        if os.getenv("NAS_SFTP_PATH")
        else None
    )

    plot_files = generate_qiantang_wave_charts(
        dashboard_df=dashboard_df,
        global_df=global_df,
        output_dir=wave_output_dir,
        nas_sftp_path=nas_path,
    )

    print(
        f"✅ 成功產出 {len(plot_files)} 張波段走勢圖，儲存於:"
        f" {wave_output_dir}"
    )

if __name__ == "__main__":

    try:
        print("test_qiantang_Strategy.py 啟動掃描...")
        run_qiantang_strategy_range_scan()
    except Exception as e:
        print(f"\n❌ [系統致命錯誤強制攔截]: {e}")
        traceback.print_exc()
        # 強制刷新輸出緩衝區，確保日誌不被吞掉
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(1)
        
    #print("test_qiantang_Strategy.py")
    #run_qiantang_strategy_range_scan()
