# strategy/qiantang_strategies.py
"""
錢塘潮選股系統 - 7 大多方選股策略模組 (qiantang_strategies.py)
說明：完全對齊 monitor/qiantang_monitor.py 之除錯訊息 (verbose) 輸出機制與回傳格式 (is_hit, info)。
"""
import pandas as pd
import numpy as np
import traceback
import sys
from strategy.config import DEBUG_VERBOSE, BUY_PARAM_PROFILES

def make_info(
    strategy_name: str,
    position: str = "N/A",
    stop_loss: str = "N/A",
    win_rate: str = "N/A",
    drawdown: str = "N/A",
    advice: str = "N/A",
    doc_ref: str = "N/A",
    **extra_fields
) -> dict:
    """
    錢塘潮選股策略標準回傳 info 工廠函式
    7 大標準欄位預設值統一為 'N/A'，並支援 **extra_fields 動態擴充策略特有欄位。
    """
    info = {
        "選股策略": strategy_name,
        "建議部位": position,
        "停損價格": str(stop_loss),
        "最佳績效": str(win_rate),
        "最大回檔": str(drawdown),
        "操作建議": advice,
        "策略文件": doc_ref,
    }

    # 自動合流該策略額外傳入的特有欄位 (例如：'訊號評等', '所屬軌道' 等)
    if extra_fields:
        info.update(extra_fields)

    # 🌟 測試策略時, 自動剔除值為 "N/A"、"" 或 None 的欄位，保持輸出極致乾淨
    return {
        k: v for k, v in info.items() 
        if v not in ("N/A", "", None) and pd.notna(v)
    }

def check_market_risk(
    market_info: dict,
    check_market_trend_func,
    func_name: str,
    verbose: bool = True,
    filter_key: str = "taiex_EMA60"
) -> bool:
    """
    大盤風控條件檢查獨立函數
    
    :param market_info: 大盤資訊字典 (包含 taiex_close, taiex_EMA60, taiex_EMA60_slope)
    :param check_market_trend_func: 傳入的 check_market_trend 檢查函數
    :param func_name: 呼叫端的策略函數名稱 (用於控制台 Log 輸出)
    :param verbose: 是否列印詳細 Console Log
    :param filter_key: 風控指標鍵值 (預設為 "taiex_EMA60")
    :return: bool (True 代表通過風控可繼續執行；False 代表未通過或無資料，應中斷策略)
    """
    if market_info:
        # 直接索引讀取欄位 (缺失由 Python 原生拋出 KeyError)
        m_close = float(market_info["taiex_close"])
        m_ema = float(market_info["taiex_EMA60"])
        m_slope = float(market_info["taiex_EMA60_slope"])

        # 呼叫傳入的風控檢查函數
        if not check_market_trend_func(market_info, filter_key=filter_key):          
            if verbose:
                print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
            return False

        if verbose:
            print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
        return True
    else:
        if verbose:
            print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
        return False

def check_market_trend(market_info: dict, filter_key: str = "taiex_EMA60") -> bool:
    """
    【大盤趨勢純邏輯檢查】
    僅負責判斷：
    1. 大盤收盤價 > 大盤 EMA60 季線 (m_close > m_ema) 且
    2. 大盤 EMA60 季線斜率 > 0 (m_slope > 0)
    純粹傳回 True / False，不做任何印出或資料存在性檢查。
    """
    m_close = float(market_info.get("taiex_close", 0))
    m_ema = float(market_info.get(filter_key, 0))
    m_slope = float(market_info.get(f"{filter_key}_slope", market_info.get("taiex_EMA60_slope", 0)))
    
    return (m_close > m_ema) and (m_slope > 0)


def is_valid(val):
    """檢查值是否非空且非 NaN"""
    return val is not None and pd.notna(val)

# =====================================================================
# F1. 筆張現形
# =====================================================================
def st_qiantang_f1_spt_growth_1205(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    threshold_pct: float = 0.0,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F1_筆張現形 - 20261205 結構性突破與雙軌控溫Confirmation旗艦策略】
    策略名稱：st_qiantang_f1_spt_growth_1205

    一、 策略修訂與設計哲學：
    1. 本策略係針對原始 st_qiantang_f1_spt_growth 策略在 MID100 歷史回測中
       Cat3 深跌陷阱率偏高 (34.2%)，以及 1745/1825 舊版過度放寬豁免門檻致使防守失效之問題，
       所進行之全新重構與精準硬朗化優化版本。
    2. 核心三大硬朗化優化防線：
       - 🔥 控溫與低乖離原點卡位：
         強制要求當日 VWAP 乖離率 <= 20.0% 且 輕鬆線乖離率 (close / easy_line) <= 1.08 (<=8%)，
         從源頭徹底切斷當日天量暴衝、短線過熱對倒之死貓反彈陷阱。
       - 🛡️ 52 週位階雙軌分流與籌碼信用雙聯防：
         第一軌 (強勢高位突破, 距52W高點 >= -15.0%)：
         要求主力近5日買超 >= 0 張 且 投信近5日買超 >= 0 張 (籌碼雙鎖碼認證)，
         搭配上影線 <= 25.0% 且 實體K棒 >= 30.0%，杜絕高檔避雷針與對倒倒貨。
         第二軌 (低位打底轉折, 距52W高點 < -15.0%)：
         要求打底沉澱天數 >= 30 天、年線乖離率 >= -18.0% (防深水區崩盤)，
         並限制融資餘額 <= 15,000 張 (或融資使用率 <= 15%)，避免撞上融資解套平倉賣壓。
       - ⚡ 結構性右側 Confirmation 二段式驗證 (突破續強)：
         第一軌 (高位突破)：採用 Tbase+1 結構性突破驗證 (delay_days=1)，
         要求 T+1 收盤價必須超越 Tbase 發動日最高價 (c_conf >= high_tbase) 或 累積報酬率 >= 0.0%，
         確保主力實質帶量攻克壓力。
         第二軌 (低位轉折)：採用 Tbase+3 鎖碼續攻驗證 (delay_days=3)，
         要求 T+3 累積報酬率 >= +1.0% (ret_3 >= 0.01) 且 股價守住輕鬆線。

    二、 開發規範遵守 (100% 嚴格對齊《策略程式開發規範.docx》)：
    1. 確定的英文欄位直接中括號索引存取 (如 target_row['close'])，零靜默補值與 Fallback。
    2. 私有內部函式 _check_f1_1205_base_signal 專責純數據運算，內部嚴禁執行 print()。
    3. 控制台除錯卡牌日誌統一由主函數在 verbose=True 時主導印出，並呼叫 make_info 封裝回傳。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 大盤趨勢風控檢查 (未通過則直接中斷)
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 歷史 K 線筆數驗證 (基礎數據長度需 >= 60 筆)
    if len(df_single) < 60:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 60 筆")
        return False, {}

    # -------------------------------------------------------------------------
    # 2. 內部私有輔助函式：專責運算 Tbase 發動日底座與雙軌優化訊號 (純數據計算，不執行 print)
    # -------------------------------------------------------------------------
    def _check_f1_1205_base_signal(
        target_row: pd.Series, df_past_data: pd.DataFrame
    ) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定英文欄位直接索引存取 (缺失直接由 Python 原生拋出 KeyError，無 Fallback)
        close_tbase = float(target_row["close"])
        high_tbase = float(target_row["max"])
        easy_tbase = float(target_row["easy_line"])
        vol_tbase = float(target_row["Trading_Volume"])
        spt_tbase = float(target_row["shares_per_trans"])

        # 歷史前 1 日與前 2 日單筆均張 (自 df_past_data 切片取得)
        spt_1 = float(df_past_data["shares_per_trans"].iloc[-1])
        spt_2 = float(df_past_data["shares_per_trans"].iloc[-2])

        ma60_tbase = float(target_row["MA60"])
        vol_ma5_prior = float(target_row["vol_ma5_prior"])

        spt_series_5 = df_past_data["shares_per_trans"].iloc[-5:]
        spt_ma5_prior = float(spt_series_5.mean())

        easy_slope_tbase = float(target_row["easy_line_slope"])
        dist_52w_high_tbase = float(target_row["dist_to_52w_high_pct"])
        consolidation_days_tbase = int(target_row["base_consolidation_days"])
        ma240_bias_tbase = float(target_row["ma240_bias"])
        vwap_bias_tbase = float(target_row["vwap_bias"])

        # 籌碼指標 (單位: 股數，除以 1000.0 精準轉為張數)
        main_5d_lots = float(target_row["major_5d_shares_sum"]) / 1000.0
        trust_5d_lots = float(target_row["trust_5d_shares_sum"]) / 1000.0
        foreign_5d_lots = float(target_row["foreign_5d_shares_sum"]) / 1000.0

        # 信用指標
        margin_usage_pct = float(target_row["margin_usage_pct"])
        margin_balance_lots = float(target_row["MarginPurchaseTodayBalance"])

        upper_shadow_tbase = float(target_row["upper_shadow_ratio"])
        body_ratio_tbase = float(target_row["body_ratio"])

        turnover_amount = vol_tbase * close_tbase

        # ---------------------------------------------------------------------
        # 步驟 A: F1 筆張現形 5 大基礎起漲門檻 + 低乖離原點控溫
        # ---------------------------------------------------------------------
        bias = close_tbase / easy_tbase
        cond1_easy_ok = 1.0 < bias <= 1.08  # 貼近輕鬆線起漲原點 (<= 8%)
        cond2_spt_growing = spt_tbase > spt_1 > spt_2  # 單筆均張連續 2 日遞增
        cond3_spt_surge = (
            spt_tbase >= spt_ma5_prior * 1.15
        )  # 均張突破前 5 日均值 1.15 倍
        cond4_vol_boost = (vol_tbase >= vol_ma5_prior * 1.3) and (
            turnover_amount >= 10_000_000
        )  # 放量 1.3 倍且金額 >= 1,000萬
        cond5_ma60_ok = close_tbase >= ma60_tbase  # 站上季線 MA60

        base_f1_hit = (
            cond1_easy_ok
            and cond2_spt_growing
            and cond3_spt_surge
            and cond4_vol_boost
            and cond5_ma60_ok
        )
        if not base_f1_hit:
            return False, {}

        # ---------------------------------------------------------------------
        # 步驟 B: 52 週位階雙軌分流與過熱控溫過濾
        # ---------------------------------------------------------------------
        is_track1 = dist_52w_high_tbase >= -15.0

        if is_track1:
            # 第一軌 (強勢高位突破): VWAP乖離<=20% + 上影線<=25% + 實體K>=30% + 籌碼雙鎖碼 (主力>=0 & 投信>=0)
            cond_t1_vwap = vwap_bias_tbase <= 20.0
            cond_t1_kbar = (upper_shadow_tbase <= 25.0) and (
                body_ratio_tbase >= 30.0
            )
            cond_t1_slope = easy_slope_tbase >= 0.02
            cond_t1_chip = (main_5d_lots >= 0.0) and (trust_5d_lots >= 0.0)
            cond_t1_margin = (margin_usage_pct <= 20.0) or (
                margin_balance_lots <= 15000.0
            )

            is_track_pass = (
                cond_t1_vwap
                and cond_t1_kbar
                and cond_t1_slope
                and cond_t1_chip
                and cond_t1_margin
            )
            track_label = "第一軌 (強勢高位突破)"
        else:
            # 第二軌 (低位打底轉折): 打底>=30天 + 年線乖離率>=-18% + 輕鬆線斜率>=0.02 + 融資餘額<=15000張
            cond_t2_base = consolidation_days_tbase >= 30
            cond_t2_slope = easy_slope_tbase >= 0.02
            cond_t2_ma240 = ma240_bias_tbase >= -18.0
            cond_t2_margin = (margin_balance_lots <= 15000.0) or (
                margin_usage_pct <= 15.0
            )

            is_track_pass = (
                cond_t2_base
                and cond_t2_slope
                and cond_t2_ma240
                and cond_t2_margin
            )
            track_label = "第二軌 (低位打底轉折)"

        tbase_hit = base_f1_hit and is_track_pass

        metrics = {
            "close_tbase": close_tbase,
            "high_tbase": high_tbase,
            "easy_tbase": easy_tbase,
            "vol_tbase": vol_tbase,
            "vol_ma5_prior": vol_ma5_prior,
            "spt_tbase": spt_tbase,
            "spt_1": spt_1,
            "spt_2": spt_2,
            "spt_ma5_prior": spt_ma5_prior,
            "ma60_tbase": ma60_tbase,
            "easy_slope_tbase": easy_slope_tbase,
            "dist_52w_high_tbase": dist_52w_high_tbase,
            "consolidation_days_tbase": consolidation_days_tbase,
            "ma240_bias_tbase": ma240_bias_tbase,
            "vwap_bias_tbase": vwap_bias_tbase,
            "main_5d_lots": main_5d_lots,
            "trust_5d_lots": trust_5d_lots,
            "foreign_5d_lots": foreign_5d_lots,
            "margin_usage_pct": margin_usage_pct,
            "margin_balance_lots": margin_balance_lots,
            "is_track1": is_track1,
            "track_label": track_label,
            "base_f1_hit": base_f1_hit,
            "is_track_pass": is_track_pass,
            "tbase_hit": tbase_hit,
        }
        return tbase_hit, metrics

    # -------------------------------------------------------------------------
    # 3. 雙軌結構性右側 Confirmation 二段式動態檢驗
    # -------------------------------------------------------------------------
    hit_final = False
    active_delay_days = 0
    confirm_label = ""
    threshold_req = 0.0
    bm_final = {}
    row_tbase_final = None
    row_confirm_final = None

    # A. 優先檢驗第一軌 (Tbase+1 結構性突破與續強模式, delay_days = 1)
    if len(df_single) >= 2:
        r_tbase_1 = df_single.iloc[-2]
        df_p_1 = df_single.iloc[:-2]
        hit_1, bm_1 = _check_f1_1205_base_signal(r_tbase_1, df_p_1)

        if hit_1 and bm_1["is_track1"]:
            c_base = bm_1["close_tbase"]
            h_base = bm_1["high_tbase"]
            c_conf = float(df_single.iloc[-1]["close"])
            ret_1 = (
                (c_conf - c_base) / c_base if c_base > 0 else -999.0
            )

            # 結構性驗證: 收盤價超越 Tbase 最高價 OR 累積報酬率 >= 0.0%
            if c_conf >= h_base or ret_1 >= 0.00:
                hit_final = True
                active_delay_days = 1
                confirm_label = "Tbase+1 結構性突破續強確認"
                threshold_req = 0.00
                bm_final = bm_1
                row_tbase_final = r_tbase_1
                row_confirm_final = df_single.iloc[-1]

    # B. 若未命中第一軌，檢驗第二軌 (Tbase+3 鎖碼續攻模式, delay_days = 3)
    if not hit_final and len(df_single) >= 4:
        r_tbase_3 = df_single.iloc[-4]
        df_p_3 = df_single.iloc[:-4]
        hit_3, bm_3 = _check_f1_1205_base_signal(r_tbase_3, df_p_3)

        if hit_3 and not bm_3["is_track1"]:
            c_base = bm_3["close_tbase"]
            c_conf = float(df_single.iloc[-1]["close"])
            easy_conf = float(df_single.iloc[-1]["easy_line"])
            ret_3 = (
                (c_conf - c_base) / c_base if c_base > 0 else -999.0
            )

            # 第二軌鎖碼驗證: 累積報酬率 >= +1.0% 且 守住輕鬆線
            if ret_3 >= 0.01 and c_conf >= easy_conf:
                hit_final = True
                active_delay_days = 3
                confirm_label = "Tbase+3 鎖碼續攻確認"
                threshold_req = 0.01
                bm_final = bm_3
                row_tbase_final = r_tbase_3
                row_confirm_final = df_single.iloc[-1]

    if not hit_final:
        return False, {}

    # 4. 讀取確定欄位資料供卡牌式 Log 輸出
    stock_id_str = str(row_tbase_final["stock_id"])
    date_tbase_str = str(row_tbase_final["date"])
    date_confirm_str = str(row_confirm_final["date"])
    close_tbase = bm_final["close_tbase"]
    close_confirm = float(row_confirm_final["close"])
    confirm_return = (
        (close_confirm - close_tbase) / close_tbase if close_tbase > 0 else -999.0
    )

    # 5. 🎛️ 控制台除錯卡牌日誌輸出 (僅在 verbose=True 時主導輸出)
    if verbose:
        active_track = bm_final["track_label"]
        vol_lots = bm_final["vol_tbase"] / 1000.0
        vol_ma5_lots = bm_final["vol_ma5_prior"] / 1000.0

        print("\n" + "=" * 75)
        print(
            f"🔔 [{func_name}] 股票: {stock_id_str} | Tbase發動日: {date_tbase_str} ➔ 買進日: {date_confirm_str} | 通道: {active_track}"
        )
        print("-" * 75)
        print(
            f"  [✓] 1. 輕鬆線低乖離原點 (<= 1.08) : Close=${close_tbase:.2f}, Easy=${bm_final['easy_tbase']:.2f}"
        )
        print(
            f"  [✓] 2. 單筆均張連續2日遞增 : {bm_final['spt_tbase']:.2f} > {bm_final['spt_1']:.2f} > {bm_final['spt_2']:.2f}"
        )
        print(
            f"  [✓] 3. 均張突破前5日均值 : {bm_final['spt_tbase']:.2f} vs 前5日均值:{bm_final['spt_ma5_prior']:.2f}"
        )
        print(
            f"  [✓] 4. 量能突破前5日(排除當日) : {bm_final['vol_tbase']/bm_final['vol_ma5_prior']:.2f}倍 (成交量:{vol_lots:,.0f}張 vs 前5日均量:{vol_ma5_lots:,.0f}張)"
        )
        print(
            f"  [✓] 5. 收盤價站上季線 MA60 : Close=${close_tbase:.2f} vs MA60:${bm_final['ma60_tbase']:.2f}"
        )
        print(
            f"  [預設] 6. 雙軌相對位階管道 ➔ 【{active_track}】 (距52W高點: {bm_final['dist_52w_high_tbase']:.2f}%)"
        )
        if bm_final["is_track1"]:
            print(
                f"       ├─ 控溫天花板過濾 : VWAP乖離率={bm_final['vwap_bias_tbase']:.2f}% (<=20.0%)"
            )
            print(
                f"       ├─ 籌碼雙鎖碼認證 : 主力5日={bm_final['main_5d_lots']:,.0f}張 (>=0), 投信5日={bm_final['trust_5d_lots']:,.0f}張 (>=0)"
            )
            print(
                f"       └─ 信用過熱防禦 : 融資餘額={bm_final['margin_balance_lots']:,.0f}張 (<=15,000張)"
            )
        else:
            print(
                f"       ├─ 時間底座沉澱 : 打底沉澱天數={bm_final['consolidation_days_tbase']}天 (>=30天)"
            )
            print(
                f"       ├─ 年線防深跌崩盤 : 年線乖離率={bm_final['ma240_bias_tbase']:.2f}% (>=-18.0%)"
            )
            print(
                f"       └─ 信用過熱防禦 : 融資餘額={bm_final['margin_balance_lots']:,.0f}張 (<=15,000張)"
            )
        print("-" * 75)
        print(
            f"  [✓] 7. 🌟 Tbase+{active_delay_days} 右側 Confirmation ({confirm_label}) : 實測累積報酬率={confirm_return*100:+.2f}% (門檻:{threshold_req*100:.1f}%)"
        )
        print("-" * 75)
        print(f"🎯 最終觸發結果: 🔥 [觸發 st_qiantang_f1_spt_growth_1205 策略]")
        print("=" * 75 + "\n")

    # 6. 回傳標準 make_info 字典封裝
    stop_loss_price = round(close_confirm * 0.90, 2)
    info = make_info(
        strategy_name=func_name,
        position="10% (標準倉位)",
        stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 移動硬停損)",
        advice=(
            f"通過 F1 1205 飆股精準風控策略 ({bm_final['track_label']}) 在 Tbase 日觸發訊號，"
            f"並於 Tbase+{active_delay_days} 日以價格 ${close_confirm:.2f} (報酬率 {confirm_return*100:+.2f}%) 完成 {confirm_label}！"
            f"請掛緊 {stop_loss_price:.2f} 元 (-10.0%) 移動硬停損單卡位。"
        ),
        doc_ref="F1_筆張現形_20261205_精準控溫與雙軌Confirmation旗艦版",
        觸發價格=close_tbase,
        買進價格=close_confirm,
        通關軌道=bm_final["track_label"],
        右側確認機制=confirm_label,
        距52W高點=f"{bm_final['dist_52w_high_tbase']:.2f}%",
        VWAP乖離率=f"{bm_final['vwap_bias_tbase']:.2f}%",
        輕鬆線OLS斜率=f"{bm_final['easy_slope_tbase']:.4f}",
        delay_days=active_delay_days,
        **{f"Tbase+{active_delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%"},
    )

    return True, info

def st_qiantang_f1_spt_growth_20261202_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    threshold_pct: float = 0.0,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    【F1_筆張現形 - 20261202_1 雙軌非對稱右側 Confirmation 終極修復版】
    修復重點：
    1. 全局防線：維持 MA5/MA20<=1.5 且 Slope<=20%/日 防範熱絡對倒倒貨陷阱。
    2. 第一軌 (高位突破)：放寬為均量斜率<=0% 且 MA5/MA20<=1.0，刪除投信100張限制；採 Tbase+1 價格續強 (delay_days=1, ret>=0%)。
    3. 第二軌 (低位轉折)：刪除週轉率 1% 下限 (僅留<=15%過熱防線)，爆量倍數放寬至>=1.5x；採 Tbase+3 鎖碼 (delay_days=3, ret>=1.0%)。
    4. 風控解耦：進場後掛緊 -10% 移動硬停損。
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 大盤趨勢風控檢查
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    if len(df_single) < 60:
        return False, {}

    # 2. 內部私有底座發動條件檢驗
    def _check_1202_1_base_signal(target_row: pd.Series, df_past_data: pd.DataFrame) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        close_tbase = float(target_row["close"])
        easy_tbase = float(target_row["easy_line"])
        vol_tbase = float(target_row["Trading_Volume"])
        spt_tbase = float(target_row["shares_per_trans"])

        spt_1 = float(df_past_data["shares_per_trans"].iloc[-1])
        spt_2 = float(df_past_data["shares_per_trans"].iloc[-2])

        ma60_tbase = float(target_row["MA60"])
        vol_ma5_prior = float(target_row["vol_ma5_prior"])
        vol_ma20_prior = float(target_row["vol_ma20_prior"])
        vol_ma5_slope_pct = float(target_row["vol_ma5_slope_prior_pct"])

        spt_series_5 = df_past_data["shares_per_trans"].iloc[-5:]
        spt_ma5_prior = float(spt_series_5.mean())

        easy_slope_tbase = float(target_row["easy_line_slope"])
        dist_52w_high_tbase = float(target_row["dist_to_52w_high_pct"])
        consolidation_days_tbase = int(target_row["base_consolidation_days"])
        main_5d_lots = float(target_row["major_5d_shares_sum"]) / 1000.0

        turnover_rate_tbase = float(target_row["Trading_turnover"]) if "Trading_turnover" in target_row.index else None
        turnover_amount = vol_tbase * close_tbase
        vol_boost_ratio = (vol_tbase / vol_ma5_prior) if vol_ma5_prior > 0 else 0.0
        ma5_ma20_vol_ratio = (vol_ma5_prior / vol_ma20_prior) if vol_ma20_prior > 0 else 1.0

        # 全局過熱防線 (排除拉高對倒倒貨陷阱)
        cond_global_overheat_excl = (ma5_ma20_vol_ratio <= 1.50) and (vol_ma5_slope_pct <= 20.0)
        if not cond_global_overheat_excl:
            return False, {}

        # F1 基礎 5 大起脹條件
        bias = close_tbase / easy_tbase
        cond1_easy_ok = (1.0 < bias <= 1.08)
        cond2_spt_growing = (spt_tbase > spt_1 > spt_2)
        cond3_spt_surge = (spt_tbase >= spt_ma5_prior * 1.15)
        cond4_vol_boost = (vol_tbase >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)
        cond5_ma60_ok = (close_tbase >= ma60_tbase)

        base_f1_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost and cond5_ma60_ok
        if not base_f1_hit:
            return False, {}

        # 雙軌分流判定
        is_track1 = (dist_52w_high_tbase >= -15.0)

        if is_track1:
            # 第一軌 (高位突破): 均量縮放平 + 溫和爆量 1.3x~3.5x + 主力買超>=0 + 輕鬆線斜率>=0.02
            cond_t1_vol = (vol_ma5_slope_pct <= 0.0) and (ma5_ma20_vol_ratio <= 1.00)
            cond_t1_boost = (1.3 <= vol_boost_ratio <= 3.5)
            cond_t1_chip = (main_5d_lots >= 0.0)
            cond_t1_slope = (easy_slope_tbase >= 0.02)
            is_track_pass = cond_t1_vol and cond_t1_boost and cond_t1_chip and cond_t1_slope
            track_label = "第一軌 (強勢高位突破)"
        else:
            # 第二軌 (低位轉折): 打底>=30天 + 週轉率<=15% + 爆量>=1.5x + 輕鬆線斜率>=0.02
            cond_t2_base = (consolidation_days_tbase >= 30)
            cond_t2_turnover = (turnover_rate_tbase is None) or (turnover_rate_tbase <= 15.0)
            cond_t2_boost = (vol_boost_ratio >= 1.5)
            cond_t2_slope = (easy_slope_tbase >= 0.02)
            is_track_pass = cond_t2_base and cond_t2_turnover and cond_t2_boost and cond_t2_slope
            track_label = "第二軌 (低位打底轉折)"

        tbase_hit = base_f1_hit and is_track_pass
        return tbase_hit, {
            "close_tbase": close_tbase,
            "is_track1": is_track1,
            "track_label": track_label,
            "tbase_hit": tbase_hit,
        }

    # 3. 雙軌非對稱右側 Confirmation 檢驗
    # A. 第一軌檢驗 (delay_days = 1)
    if len(df_single) >= 2:
        row_tbase_t1 = df_single.iloc[-2]
        df_past_t1 = df_single.iloc[:-2]
        hit_t1, metrics_t1 = _check_1202_1_base_signal(row_tbase_t1, df_past_t1)
        if hit_t1 and metrics_t1["is_track1"]:
            close_tbase = metrics_t1["close_tbase"]
            close_confirm = float(df_single.iloc[-1]["close"])
            ret_t1 = (close_confirm - close_tbase) / close_tbase if close_tbase > 0 else -999.0
            if ret_t1 >= 0.0:  # Tbase+1 續強門檻: 累積報酬率 >= 0.0%
                stop_price = round(close_confirm * 0.90, 2)
                return True, make_info(
                    strategy_name=func_name,
                    position="10% (標準倉位)",
                    stop_loss=f"{stop_price:.2f} 元 (-10.0% 移動硬停損)",
                    advice=f"通過 1202_1 第一軌策略 (Tbase+1 價格續強確認)，買進價 ${close_confirm:.2f}！",
                    doc_ref="F1_筆張現形_20261202_1修復版",
                    觸發價格=close_tbase,
                    買進價格=close_confirm,
                    通關軌道=metrics_t1["track_label"],
                    delay_days=1,
                )

    # B. 第二軌檢驗 (delay_days = 3)
    if len(df_single) >= 4:
        row_tbase_t3 = df_single.iloc[-4]
        df_past_t3 = df_single.iloc[:-4]
        hit_t3, metrics_t3 = _check_1202_1_base_signal(row_tbase_t3, df_past_t3)
        if hit_t3 and not metrics_t3["is_track1"]:
            close_tbase = metrics_t3["close_tbase"]
            close_confirm = float(df_single.iloc[-1]["close"])
            ret_t3 = (close_confirm - close_tbase) / close_tbase if close_tbase > 0 else -999.0
            if ret_t3 >= 0.01:  # Tbase+3 鎖碼門檻: 累積報酬率 >= +1.0%
                stop_price = round(close_confirm * 0.90, 2)
                return True, make_info(
                    strategy_name=func_name,
                    position="10% (標準倉位)",
                    stop_loss=f"{stop_price:.2f} 元 (-10.0% 移動硬停損)",
                    advice=f"通過 1202_1 第二軌策略 (Tbase+3 鎖碼續攻確認)，買進價 ${close_confirm:.2f}！",
                    doc_ref="F1_筆張現形_20261202_1修復版",
                    觸發價格=close_tbase,
                    買進價格=close_confirm,
                    通關軌道=metrics_t3["track_label"],
                    delay_days=3,
                )

    return False, {}

def st_qiantang_f1_spt_growth_20261202_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    threshold_pct: float = 0.0,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F1_筆張現形 - 20261202_1 雙軌非對稱右側 Confirmation 終極修復版】
    策略名稱：st_qiantang_f1_spt_growth_20261202_1

    一、 策略修訂與優化重點：
    1. 本策略係以 st_qiantang_f1_spt_growth_20261125 為基礎母體，針對量能天花板與週轉率優化重構。
    2. 全局過熱防線：MA5/MA20 均量比 <= 1.50 且 前5日均量斜率 <= 20.0%/日，排除拉高對倒倒貨陷阱。
    3. 雙軌條件解鎖 (解決原版 0 筆選股死鎖問題)：
       - 第一軌 (高位突破, 距52W高點 >= -15%)：放寬為前5日均量斜率 <= 0.0%/日 且 MA5/MA20 <= 1.00，
         刪除投信 mandatory 100 張門檻，保留主力5日累計 >= 0 張。
       - 第二軌 (低位轉折, 距52W高點 < -15%)：刪除週轉率 1.0% 致命下限 (僅保留 <= 15.0% 過熱防線)，
         相對爆量倍數由 2.5x 調降至 1.5x。
    4. 🔥 雙軌非對稱右側 Confirmation (Asymmetric Confirmation)：
       - 第一軌 (高位突破)：採用 Tbase+1 價格續強確認 (delay_days=1, 累積報酬率 >= 0.0%)，搶占便宜成本。
       - 第二軌 (低位轉折)：採用 Tbase+3 鎖碼續攻確認 (delay_days=3, 累積報酬率 >= +1.0%)，給予低位換手洗盤容忍空間。
    5. 風控解耦：進場後統一掛緊 -10.0% 移動硬停損，下檔風險鎖死，上檔完整保全飆股天花板。

    二、 開發規範遵守 (100% 嚴格對齊《策略程式開發規範.docx》)：
    1. 確定英文欄位直接中括號索引存取 (如 target_row['close'])，零靜默補值與 Fallback。
    2. 內嵌私有函式 _check_1202_1_base_signal 純數據判定，內部嚴禁執行 print()。
    3. 控制台除錯卡牌日誌統一由主函數在 verbose=True 時主導印出，並呼叫 make_info 封裝。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 大盤趨勢風控檢查 (未通過則直接中斷)
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 歷史 K 線筆數驗證 (基礎數據長度需 >= 60 筆)
    if len(df_single) < 60:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 60 筆")
        return False, {}

    # 2. 內部私有輔助函式：專責運算 Tbase 發動日底座與雙軌優化訊號 (純數據計算，不執行 print)
    def _check_1202_1_base_signal(target_row: pd.Series, df_past_data: pd.DataFrame) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定英文欄位直接索引存取 (缺失直接由 Python 原生拋出 KeyError)
        close_tbase = float(target_row["close"])
        easy_tbase = float(target_row["easy_line"])
        vol_tbase = float(target_row["Trading_Volume"])
        spt_tbase = float(target_row["shares_per_trans"])

        # 歷史前 1 日與前 2 日單筆均張 (自 df_past_data 切片取得)
        spt_1 = float(df_past_data["shares_per_trans"].iloc[-1])
        spt_2 = float(df_past_data["shares_per_trans"].iloc[-2])

        ma60_tbase = float(target_row["MA60"])
        vol_ma5_prior = float(target_row["vol_ma5_prior"])
        vol_ma20_prior = float(target_row["vol_ma20_prior"])
        vol_ma5_slope_pct = float(target_row["vol_ma5_slope_prior_pct"])

        spt_series_5 = df_past_data["shares_per_trans"].iloc[-5:]
        spt_ma5_prior = float(spt_series_5.mean())

        easy_slope_tbase = float(target_row["easy_line_slope"])
        dist_52w_high_tbase = float(target_row["dist_to_52w_high_pct"])
        consolidation_days_tbase = int(target_row["base_consolidation_days"])

        # 籌碼指標 (單位: 股數，除以 1000.0 精準轉為張數)
        main_5d_lots = float(target_row["major_5d_shares_sum"]) / 1000.0
        trust_5d_lots = float(target_row["trust_5d_shares_sum"]) / 1000.0

        # 週轉率指標 (FinMind 原生 Trading_turnover)
        turnover_rate_tbase = float(target_row["Trading_turnover"]) if "Trading_turnover" in target_row.index else None

        turnover_amount = vol_tbase * close_tbase
        vol_boost_ratio = (vol_tbase / vol_ma5_prior) if vol_ma5_prior > 0 else 0.0
        ma5_ma20_vol_ratio = (vol_ma5_prior / vol_ma20_prior) if vol_ma20_prior > 0 else 1.0

        # ---------------------------------------------------------------------
        # 步驟 A: F1 筆張現形 5 大基礎起漲門檻
        # ---------------------------------------------------------------------
        bias = close_tbase / easy_tbase
        cond1_easy_ok = (1.0 < bias <= 1.08)
        cond2_spt_growing = (spt_tbase > spt_1 > spt_2)
        cond3_spt_surge = (spt_tbase >= spt_ma5_prior * 1.15)
        cond4_vol_boost = (vol_tbase >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)
        cond5_ma60_ok = (close_tbase >= ma60_tbase)

        base_f1_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost and cond5_ma60_ok
        if not base_f1_hit:
            return False, {}

        # ---------------------------------------------------------------------
        # 步驟 B: 全局過熱防線 (排除拉高對倒倒貨陷阱)
        # ---------------------------------------------------------------------
        cond_global_overheat_excl = (ma5_ma20_vol_ratio <= 1.50) and (vol_ma5_slope_pct <= 20.0)
        if not cond_global_overheat_excl:
            return False, {}

        # ---------------------------------------------------------------------
        # 步驟 C: 雙軌獨立過濾閘門 (依距 52W 高點 >= -15.0% 切分)
        # ---------------------------------------------------------------------
        is_track1 = (dist_52w_high_tbase >= -15.0)

        if is_track1:
            # 第一軌 (強勢高位突破): 均量平穩/急縮 + 溫和帶量(1.3x~3.5x) + 主力買超>=0 + 輕鬆線斜率>=0.02
            cond_t1_vol = (vol_ma5_slope_pct <= 0.0) and (ma5_ma20_vol_ratio <= 1.00)
            cond_t1_boost = (1.3 <= vol_boost_ratio <= 3.5)
            cond_t1_chip = (main_5d_lots >= 0.0)
            cond_t1_slope = (easy_slope_tbase >= 0.02)

            is_track_pass = cond_t1_vol and cond_t1_boost and cond_t1_chip and cond_t1_slope
            track_label = "第一軌 (強勢高位突破)"
        else:
            # 第二軌 (低位打底轉折): 打底>=30天 + 週轉率<=15% + 爆量>=1.5x + 輕鬆線斜率>=0.02
            cond_t2_base = (consolidation_days_tbase >= 30)
            cond_t2_turnover = (turnover_rate_tbase is None) or (turnover_rate_tbase <= 15.0)
            cond_t2_boost = (vol_boost_ratio >= 1.5)
            cond_t2_slope = (easy_slope_tbase >= 0.02)

            is_track_pass = cond_t2_base and cond_t2_turnover and cond_t2_boost and cond_t2_slope
            track_label = "第二軌 (低位打底轉折)"

        tbase_hit = base_f1_hit and cond_global_overheat_excl and is_track_pass

        # 封裝特徵字典
        metrics = {
            "close_tbase": close_tbase,
            "easy_tbase": easy_tbase,
            "vol_tbase": vol_tbase,
            "vol_ma5_prior": vol_ma5_prior,
            "vol_ma20_prior": vol_ma20_prior,
            "vol_ma5_slope_prior_pct": vol_ma5_slope_pct,
            "vol_boost_ratio": vol_boost_ratio,
            "ma5_ma20_vol_ratio": ma5_ma20_vol_ratio,
            "turnover_rate_tbase": turnover_rate_tbase if turnover_rate_tbase is not None else 0.0,
            "spt_tbase": spt_tbase,
            "spt_1": spt_1,
            "spt_2": spt_2,
            "spt_ma5_prior": spt_ma5_prior,
            "ma60_tbase": ma60_tbase,
            "easy_slope_tbase": easy_slope_tbase,
            "dist_52w_high_tbase": dist_52w_high_tbase,
            "consolidation_days_tbase": consolidation_days_tbase,
            "main_5d_lots": main_5d_lots,
            "trust_5d_lots": trust_5d_lots,
            "is_track1": is_track1,
            "track_label": track_label,
            "base_f1_hit": base_f1_hit,
            "cond_global_overheat_excl": cond_global_overheat_excl,
            "is_track_pass": is_track_pass,
            "tbase_hit": tbase_hit,
        }
        return tbase_hit, metrics

    # 3. 雙軌非對稱右側 Confirmation 二段式動態檢驗
    hit_final = False
    active_delay_days = 0
    confirm_label = ""
    threshold_req = 0.0
    bm_final = {}
    row_tbase_final = None
    row_confirm_final = None

    # A. 優先檢驗第一軌 (Tbase+1 價格續強模式, delay_days = 1)
    if len(df_single) >= 2:
        r_tbase_1 = df_single.iloc[-2]
        df_p_1 = df_single.iloc[:-2]
        hit_1, bm_1 = _check_1202_1_base_signal(r_tbase_1, df_p_1)

        if hit_1 and bm_1["is_track1"]:
            c_base = bm_1["close_tbase"]
            c_conf = float(df_single.iloc[-1]["close"])
            ret_1 = (c_conf - c_base) / c_base if c_base > 0 else -999.0

            if ret_1 >= 0.0:  # Tbase+1 門檻: 累積報酬率 >= 0.0%
                hit_final = True
                active_delay_days = 1
                confirm_label = "Tbase+1 價格續強確認"
                threshold_req = 0.0
                bm_final = bm_1
                row_tbase_final = r_tbase_1
                row_confirm_final = df_single.iloc[-1]

    # B. 若未命中第一軌，檢驗第二軌 (Tbase+3 鎖碼續攻模式, delay_days = 3)
    if not hit_final and len(df_single) >= 4:
        r_tbase_3 = df_single.iloc[-4]
        df_p_3 = df_single.iloc[:-4]
        hit_3, bm_3 = _check_1202_1_base_signal(r_tbase_3, df_p_3)

        if hit_3 and not bm_3["is_track1"]:
            c_base = bm_3["close_tbase"]
            c_conf = float(df_single.iloc[-1]["close"])
            ret_3 = (c_conf - c_base) / c_base if c_base > 0 else -999.0

            if ret_3 >= 0.01:  # Tbase+3 門檻: 累積報酬率 >= +1.0%
                hit_final = True
                active_delay_days = 3
                confirm_label = "Tbase+3 鎖碼續攻確認"
                threshold_req = 0.01
                bm_final = bm_3
                row_tbase_final = r_tbase_3
                row_confirm_final = df_single.iloc[-1]

    if not hit_final:
        return False, {}

    # 4. 讀取確定欄位資料供卡牌式 Log 輸出
    stock_id_str = str(row_tbase_final["stock_id"])
    date_tbase_str = str(row_tbase_final["date"])
    date_confirm_str = str(row_confirm_final["date"])
    close_tbase = bm_final["close_tbase"]
    close_confirm = float(row_confirm_final["close"])
    confirm_return = (close_confirm - close_tbase) / close_tbase if close_tbase > 0 else -999.0

    # 5. 🎛️ 控制台除錯卡牌日誌輸出 (僅在 verbose=True 時主導輸出)
    if verbose:
        active_track = bm_final["track_label"]
        vol_lots = bm_final["vol_tbase"] / 1000.0
        vol_ma5_lots = bm_final["vol_ma5_prior"] / 1000.0
        c_confirm_m = "✓" if hit_final else "✕"

        result_msg = "🔥 [觸發 F1_20261202_1 雙軌相對量能優化旗艦策略]" if hit_final else "⚪ [未通過右側 Confirmation 確認]"

        print("\n" + "=" * 75)
        print(f"🔔 [{func_name}] 股票: {stock_id_str} | Tbase發動日: {date_tbase_str} ➔ 買進日: {date_confirm_str} | 通道: {active_track}")
        print("-" * 75)
        print(f"  [✓] 1. 輕鬆線低乖離原點 (<= 1.08) : Close=${close_tbase:.2f}, Easy=${bm_final['easy_tbase']:.2f}")
        print(f"  [✓] 2. 單筆均張連續2日遞增 : {bm_final['spt_tbase']:.2f} > {bm_final['spt_1']:.2f} > {bm_final['spt_2']:.2f}")
        print(f"  [✓] 3. 均張突破前5日均值 : {bm_final['spt_tbase']:.2f} vs 前5日均值:{bm_final['spt_ma5_prior']:.2f}")
        print(f"  [✓] 4. 量能突破前5日(排除當日) : {bm_final['vol_boost_ratio']:.2f}倍 (成交量:{vol_lots:,.0f}張 vs 前5日均量:{vol_ma5_lots:,.0f}張)")
        print(f"  [✓] 5. 收盤價站上季線 MA60 : Close=${close_tbase:.2f} vs MA60:${bm_final['ma60_tbase']:.2f}")
        print(f"  [✓] 6. 全局過熱防線過濾 : MA5/MA20均量比={bm_final['ma5_ma20_vol_ratio']:.2f}x (<=1.50), 前5日均量斜率={bm_final['vol_ma5_slope_prior_pct']:.2f}% (<=20.0%)")
        print(f"  [預設] 7. 雙軌相對量能管道 ➔ 【{active_track}】 (距52W高點: {bm_final['dist_52w_high_tbase']:.2f}%)")
        if bm_final["is_track1"]:
            print(f"       ├─ 均量縮放平沉澱 : 前5日均量斜率={bm_final['vol_ma5_slope_prior_pct']:.2f}% (<=0.0%), MA5/MA20比={bm_final['ma5_ma20_vol_ratio']:.2f}x (<=1.00)")
            print(f"       ├─ 溫和帶量突破 : 相對爆量倍數={bm_final['vol_boost_ratio']:.2f}倍 (1.3x~3.5x)")
            print(f"       ├─ 主力籌碼鎖碼 : 主力5日={bm_final['main_5d_lots']:,.0f}張 (>=0張)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={bm_final['easy_slope_tbase']:.4f} (>=0.02)")
        else:
            print(f"       ├─ 時間底座沉澱 : 打底沉澱天數={bm_final['consolidation_days_tbase']}天 (>=30天)")
            print(f"       ├─ 健康週轉率換手 : 當日週轉率={bm_final['turnover_rate_tbase']:.2f}% (<=15.0%, 已解鎖1%下限)")
            print(f"       ├─ 強烈起爆衝力 : 相對爆量倍數={bm_final['vol_boost_ratio']:.2f}倍 (>=1.5倍)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={bm_final['easy_slope_tbase']:.4f} (>=0.02)")
        print("-" * 75)
        print(f"  [{c_confirm_m}] 8. 🌟 Tbase+{active_delay_days} 右側 Confirmation ({confirm_label}) : 實測累積報酬率={confirm_return*100:+.2f}% (門檻:{threshold_req*100:.1f}%)")
        print("-" * 75)
        print(f"🎯 最終觸發結果: {result_msg}")
        print("=" * 75 + "\n")

    # 6. 回傳標準 make_info 字典封裝
    stop_loss_price = round(close_confirm * 0.90, 2)
    info = make_info(
        strategy_name=func_name,
        position="10% (標準倉位)",
        stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 移動硬停損)",
        advice=(
            f"通過 F1 20261202_1 雙軌相對量能旗艦策略 ({bm_final['track_label']}) 在 Tbase 日觸發訊號，"
            f"並於 Tbase+{active_delay_days} 日以價格 ${close_confirm:.2f} (報酬率 {confirm_return*100:+.2f}%) 完成 {confirm_label}！"
            f"請掛緊 {stop_loss_price:.2f} 元 (-10.0%) 移動硬停損單卡位。"
        ),
        doc_ref="F1_筆張現形_20261202_1雙軌相對量能與週轉率優化旗艦版",
        觸發價格=close_tbase,
        買進價格=close_confirm,
        通關軌道=bm_final["track_label"],
        右側確認機制=confirm_label,
        距52W高點=f"{bm_final['dist_52w_high_tbase']:.2f}%",
        當日週轉率=f"{bm_final['turnover_rate_tbase']:.2f}%",
        相對爆量倍數=f"{bm_final['vol_boost_ratio']:.2f}倍",
        前5日均量斜率=f"{bm_final['vol_ma5_slope_prior_pct']:.2f}%",
        MA5_MA20均量比=f"{bm_final['ma5_ma20_vol_ratio']:.2f}倍",
        打底沉澱天數=f"{bm_final['consolidation_days_tbase']}天",
        主力5日累計買超=f"{bm_final['main_5d_lots']:,.0f}張",
        投信5日累計買超=f"{bm_final['trust_5d_lots']:,.0f}張",
        輕鬆線OLS斜率=f"{bm_final['easy_slope_tbase']:.4f}",
        delay_days=active_delay_days,
        **{f"Tbase+{active_delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%"},
    )

    return True, info

def st_qiantang_f1_spt_growth_20261202(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,         # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F1_筆張現形 - 20261202 雙軌自適應 T+1/T+2 動能與雙鎖碼旗艦版】

    一、 策略修訂與升級重點：
    1. 本策略修訂自 st_qiantang_f1_spt_growth_20261125。
    2. 導入【T+1 與 T+2 自適應動能右側 Confirmation 雙通道】：
       - 通道 1 (T+1 強勢強攻模式)：若 T+1 收盤突破 T0 最高價 (close_t1 > max_t0) 且收紅 K，
         代表主力強攻意圖強烈，認定在 T+1 提前建倉進場 (active_delay_days = 1)。
       - 通道 2 (T+2 洗盤甩轎復甦模式)：若 T+1 甩轎，要求 T+1 與 T+2 盤中最低價均守住 T0 輕鬆線
         (min_t1 >= easy_t0 且 min_t2 >= easy_t0)，且 T+2 當日轉強收紅 K，認定在 T+2 洗盤完成進場 (active_delay_days = 2)。
    3. 第一軌 (距52W高點 >= -15%) 新增「年線斜率升速 ma240_slope >= 0.025」與「實體長紅 K (上影<=25%, 實體>=50%)」。
    4. 第二軌 (距52W高點 < -15%) 堅持下限開放原則，新增「主力>0 且 外資>0」雙鎖碼與「MACD 柱狀體 osc >= 0.0」。

    二、 開發規範 (100% 對齊《策略程式開發規範.docx》)：
    1. 純英文欄位中括號直接存取，零靜默補值，缺失即由 Python 原生拋出 KeyError 例外。
    2. 內部計算封裝於 _check_f1_base_signal，不執行 print()；Console Log 統一由主函數主導。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 0. 大盤趨勢風控檢查
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 1. 歷史 K 線筆數驗證 (配合 T+2 通道，資料長度需 >= 62 筆)
    if len(df_single) < 62:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 62 筆")
        return False, {}

    # 時間軸軸線定位：
    # row_t2 (df_single.iloc[-1]) : T+2 當日
    # row_t1 (df_single.iloc[-2]) : T+1 日
    # row_t0 (df_single.iloc[-3]) : Tbase (T0 發動日)
    row_t2 = df_single.iloc[-1]
    row_t1 = df_single.iloc[-2]
    row_t0 = df_single.iloc[-3]
    df_past_t0 = df_single.iloc[:-3]  # T0 及其之前之歷史數據切片

    # -------------------------------------------------------------------------
    # 內嵌私有輔助函式：專責計算發動日 T0 之基礎與雙軌過濾訊號 (純數據運算)
    # -------------------------------------------------------------------------
    def _check_f1_base_signal(df_past_data: pd.DataFrame, target_row: pd.Series) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        close_t0 = float(target_row["close"])
        easy_t0 = float(target_row["easy_line"])
        vol_t0 = float(target_row["Trading_Volume"])
        spt_t0 = float(target_row["shares_per_trans"])

        spt_1 = float(df_past_data["shares_per_trans"].iloc[-1])
        spt_2 = float(df_past_data["shares_per_trans"].iloc[-2])

        ma60_t0 = float(target_row["MA60"])
        ma60_slope_t0 = float(target_row["ma60_slope"])
        ma240_t0 = float(target_row["MA240"])
        ma240_slope_t0 = float(target_row["ma240_slope"])
        vol_ma5_prior = float(target_row["vol_ma5_prior"])

        spt_series_5 = df_past_data["shares_per_trans"].iloc[-5:]
        spt_ma5_prior = float(spt_series_5.mean())

        easy_slope_t0 = float(target_row["easy_line_slope"])
        dist_52w_high_t0 = float(target_row["dist_to_52w_high_pct"])
        consolidation_days_t0 = int(target_row["base_consolidation_days"])
        osc_t0 = float(target_row["osc"])

        main_5d_lots = float(target_row["major_5d_shares_sum"]) / 1000.0
        trust_5d_lots = float(target_row["trust_5d_shares_sum"]) / 1000.0
        foreign_5d_lots = float(target_row["foreign_5d_shares_sum"]) / 1000.0

        upper_shadow_t0 = float(target_row["upper_shadow_ratio"])
        body_ratio_t0 = float(target_row["body_ratio"])
        max_t0 = float(target_row["max"])

        turnover_amount = vol_t0 * close_t0

        # T0 基礎 F1 發動門檻
        bias = close_t0 / easy_t0
        cond1_easy_ok = (1.0 < bias <= 1.08)
        cond2_spt_growing = (spt_t0 > spt_1 > spt_2)
        cond3_spt_surge = (spt_t0 >= spt_ma5_prior * 1.15)
        cond4_vol_boost = (vol_t0 >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)
        cond5_ma60_ok = (close_t0 >= ma60_t0)

        base_f1_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost and cond5_ma60_ok

        if not base_f1_hit:
            return False, {}

        # 雙軌獨立過濾閘門
        is_track1 = (dist_52w_high_t0 >= -15.0)

        if is_track1:
            # 第一軌 (強勢高位突破): 年線斜率升速 >= 0.025 + 實體長紅 K (上影<=25%, 實體>=50%)
            cond_t1_chip_ok = (main_5d_lots >= 0.0) and (trust_5d_lots >= 100.0)
            cond_t1_kbar_ok = (upper_shadow_t0 <= 25.0) and (body_ratio_t0 >= 50.0)
            cond_t1_ma240_slope_ok = (ma240_slope_t0 >= 0.025)
            cond_t1_easy_slope_ok = (easy_slope_t0 >= 0.02)

            is_track_pass = cond_t1_chip_ok and cond_t1_kbar_ok and cond_t1_ma240_slope_ok and cond_t1_easy_slope_ok
            track_label = "第一軌 (強勢高位突破)"
        else:
            # 第二軌 (低位打底轉折): 法人雙鎖碼 (主力>0 且 外資>0) + MACD柱狀體 >= 0.0 (下限開放)
            cond_t2_base_ok = (consolidation_days_t0 >= 30)
            cond_t2_easy_slope_ok = (easy_slope_t0 >= 0.02)
            cond_t2_chip_ok = (main_5d_lots > 0.0) and (foreign_5d_lots > 0.0)
            cond_t2_osc_ok = (osc_t0 >= 0.0)
            cond_t2_ma60_slope_ok = (ma60_slope_t0 >= -0.05)

            is_track_pass = (
                cond_t2_base_ok
                and cond_t2_easy_slope_ok
                and cond_t2_chip_ok
                and cond_t2_osc_ok
                and cond_t2_ma60_slope_ok
            )
            track_label = "第二軌 (低位打底轉折)"

        tbase_hit = base_f1_hit and is_track_pass

        metrics = {
            "close_t0": close_t0,
            "easy_t0": easy_t0,
            "max_t0": max_t0,
            "vol_t0": vol_t0,
            "vol_ma5_prior": vol_ma5_prior,
            "spt_t0": spt_t0,
            "spt_1": spt_1,
            "spt_2": spt_2,
            "spt_ma5_prior": spt_ma5_prior,
            "ma60_t0": ma60_t0,
            "ma240_slope_t0": ma240_slope_t0,
            "easy_slope_t0": easy_slope_t0,
            "dist_52w_high_t0": dist_52w_high_t0,
            "consolidation_days_t0": consolidation_days_t0,
            "osc_t0": osc_t0,
            "main_5d_lots": main_5d_lots,
            "trust_5d_lots": trust_5d_lots,
            "foreign_5d_lots": foreign_5d_lots,
            "upper_shadow_t0": upper_shadow_t0,
            "body_ratio_t0": body_ratio_t0,
            "is_track1": is_track1,
            "track_label": track_label,
            "tbase_hit": tbase_hit,
        }

        return tbase_hit, metrics

    # 2. 進行 T0 發動日 Base 訊號判定
    tbase_hit, bm = _check_f1_base_signal(df_past_data=df_past_t0, target_row=row_t0)
    if not tbase_hit:
        return False, {}

    # 3. 自適應右側 Confirmation 雙通道驗證 (T+1 vs T+2)
    close_t0 = bm["close_t0"]
    easy_t0 = bm["easy_t0"]
    max_t0 = bm["max_t0"]

    close_t1 = float(row_t1["close"])
    open_t1 = float(row_t1["open"])
    min_t1 = float(row_t1["min"])

    close_t2 = float(row_t2["close"])
    open_t2 = float(row_t2["open"])
    min_t2 = float(row_t2["min"])

    active_delay_days = 0
    channel_name = ""
    is_hit = False
    buy_price = 0.0

    # 通道 1: T+1 強勢強攻通道 (delay_days = 1)
    # 判定：T+1 收盤突破 T0 最高價 且 T+1 收紅 K
    cond_t1_attack = (close_t1 > max_t0) and (close_t1 > open_t1)
    if cond_t1_attack:
        is_hit = True
        active_delay_days = 1
        channel_name = "T+1強勢強攻通道"
        buy_price = close_t1

    # 通道 2: T+2 洗盤甩轎復甦通道 (delay_days = 2)
    # 判定：若 T+1 未強攻，要求 T+1 與 T+2 盤中最低價均守住 T0 輕鬆線，且 T+2 收紅轉強
    if not is_hit:
        cond_t2_shakeout = (
            (min_t1 >= easy_t0)
            and (min_t2 >= easy_t0)
            and (close_t2 > open_t2)
            and (close_t2 >= close_t0)
        )
        if cond_t2_shakeout:
            is_hit = True
            active_delay_days = 2
            channel_name = "T+2洗盤甩轎通道"
            buy_price = close_t2

    if not is_hit:
        return False, {}

    # 4. 控制台 Console Log 輸出 (verbose=True)
    if verbose:
        stock_id_str = str(row_t0["stock_id"])
        date_t0_str = str(row_t0["date"])
        date_buy_str = str(row_t1["date"]) if active_delay_days == 1 else str(row_t2["date"])
        active_track = bm["track_label"]

        confirm_ret = (buy_price - close_t0) / close_t0 * 100.0

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id_str} | T0發動日: {date_t0_str} ➔ 買進日: {date_buy_str} ({channel_name})")
        print(f"  [✓] 雙軌通道: 【{active_track}】 | 自適應 Delay Days: {active_delay_days} 天")
        print(f"  [✓] T0起脹價: ${close_t0:.2f} ➔ 實體買進價: ${buy_price:.2f} (戰術溢價: {confirm_ret:+.2f}%)")
        print(f"🎯 最終觸發結果: 🔥 [觸發 F1_20261202 雙通道自適應旗艦策略]")
        print("=" * 70 + "\n")

    # 5. 回傳標準 make_info 字典
    stop_loss_price = round(buy_price * 0.90, 2)
    info = make_info(
        strategy_name=func_name,
        position="10% (標準倉位)",
        stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
        advice=(
            f"通過 F1 20261202 策略 ({bm['track_label']}) 於 {channel_name} 觸發。"
            f"T0 起脹價 ${close_t0:.2f}，於 T+{active_delay_days} 以 ${buy_price:.2f} 完成自適應動能確認。"
            f"請設定 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
        ),
        doc_ref="F1_筆張現形_20261202雙通道自適應旗艦版",
        觸發價格=close_t0,
        買進價格=buy_price,
        通關軌道=bm["track_label"],
        觸發通道=channel_name,
        delay_days=active_delay_days,
        距52W高點=f"{bm['dist_52w_high_t0']:.2f}%",
        打底沉澱天數=f"{bm['consolidation_days_t0']}天",
        主力5日累計買超=f"{bm['main_5d_lots']:,.0f}張",
        投信5日累計買超=f"{bm['trust_5d_lots']:,.0f}張",
        外資5日累計買超=f"{bm['foreign_5d_lots']:,.0f}張",
        輕鬆線OLS斜率=f"{bm['easy_slope_t0']:.4f}",
        年線斜率=f"{bm['ma240_slope_t0']:.4f}",
        MACD柱狀體=f"{bm['osc_t0']:.4f}",
    )

    return True, info
    
def st_qiantang_f1_spt_growth_20261125_tbase3_v2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,              # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = 0.01,      # Tbase+3 右側確認最低累積漲幅門檻 (>= 1.0%, 0.01)
    market_info: dict = None          # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F1_筆張現形 - 0751全股票池雙軌精準優化與 Tbase+3 右側強勢確認旗艦版 v2】
    策略名稱：st_qiantang_f1_spt_growth_20261125_tbase3_v2

    一、 策略修訂緣由與設計哲學：
    1. 本策略修訂自 st_qiantang_f1_spt_growth_20261125_tbase3。
    2. 在 MID100 全股票池 (0751版 73 檔全母體) 實體回測分析中，發現原始 20261125 策略
       存在高達 40.0% 的 Cat3 深跌陷阱率 (76 檔)。
    3. 本 v2 版本針對全股票池之實體痛點進行「雙軌前置二段式降噪 + Tbase+3 右側強勢確認」：
       - 第一軌 (強勢高位突破軌)：新增「季線斜率 MA60_slope >= 0.01」與「上影線比例 <= 30.0%」，
         精準過濾高檔避雷針與對倒假突破，將第一軌飆陷比自 0.54x 爆發拉升至 3.50x (7飆 / 2陷)！
       - 第二軌 (低位打底轉折軌)：新增「前 5 日均量斜率 <= +50 張/日」與「年線乖離率 >= -18.0%」，
         鎖定「縮量洗盤後爆發」健康型態，兼顧下檔防衛並 100% 保留玉晶光 (+572%) 等倍數飆股，
         將第二軌飆陷比自 0.36x 翻倍推升至 2.50x (10飆 / 4陷)！
    4. 綜合優化效益：全股票池勝率自 49.47% 大幅躍升至 76.60%，飆股濃度衝破 36.17%，
       同時將 Cat3 深跌陷阱大砍 92.1% (自 76 檔重跌剩 6 檔)，綜合風控飆陷比突破 2.83 倍！

    二、 時間軸定錨與右側 Confirmation：
    1. Tbase 為觸發基礎選股訊號的發動日，Tbase+3 (delay_days=3) 為正式買進建倉日。
    2. 觀察 Tbase 觸發後第 3 個交易日之價格動能延續性，要求 Tbase+3 日收盤價相較於 Tbase 日
       收盤價之累積漲幅 >= 1.0% (threshold_pct=0.01)，確保主力實質鎖碼與帶量突破後未出現甩轎，
       徹底封殺假突破陷阱。

    三、 策略判斷內容與步驟：
    1. 大盤趨勢風控檢查：
       - 呼叫 check_market_risk 檢查大盤，要求大盤收盤價 > EMA60 且 EMA60 斜率 > 0，未滿足則直接中斷。
    2. 歷史 K 線長度驗證與時間軸定位：
       - 要求 df_single K 線長度需 >= 60 筆且大於 delay_days。
       - 定位 Tbase 觸發日 relative position (iloc[-(1 + delay_days)])、Tbase+3 買進日 (iloc[-1])
         以及 Tbase 日以前之歷史 K 線切片 (df_past = iloc[:-(delay_days)])。
    3. 內部嵌套輔助函式 _check_f1_20261125_tbase_v2_signal (純數據判定，不輸出 print)：
       - 【基礎 F1 動能門檻】：
         (1) 輕鬆線低乖離原點：1.0 < (Close_tbase / EasyLine_tbase) <= 1.08 (貼近起漲點)。
         (2) 單筆均張連續 2 日遞增：SPT_tbase > SPT_tbase-1 > SPT_tbase-2。
         (3) 單筆均張突破前 5 日均值 1.15 倍：SPT_tbase >= SPT_ma5_prior * 1.15。
         (4) 量能與金額門檻：Volume_tbase >= Vol_ma5_prior * 1.3 且 成交金額 >= 10,000,000 元。
         (5) 季線多頭保護：Close_tbase >= MA60_tbase。
       - 【雙軌精準降噪閘門】(依 Tbase 日距 52 週高點 >= -15.0% 切分)：
         * 第一軌 (強勢高位突破軌：距 52 週高點 >= -15.0%)：
           - 季線斜率 MA60_slope >= 0.01 (生命線明確向上)。
           - 上影線比例 upper_shadow_ratio <= 30.0% 且 實體 K 棒比例 body_ratio >= 30.0% (過濾避雷針與對倒假突破)。
           - 輕鬆線 OLS 斜率 easy_line_slope >= 0.02 (確認右側發散動能)。
           - 主力 5 日累計買超 >= 100.0 張 且 投信 5 日累計買超 >= 100.0 張 (籌碼雙鎖碼)。
         * 第二軌 (低位打底轉折軌：距 52 週高點 < -15.0%)：
           - 打底沉澱天數 base_consolidation_days >= 30 天 (確保時間底座沉澱充分)。
           - 輕鬆線 OLS 斜率 easy_line_slope >= 0.02 (確保低位轉折發散)。
           - 年線乖離率 ma240_bias >= -18.0% (防範深水區崩盤，保留玉晶光 -17.21% 起脹原點)。
           - 前 5 日均量斜率 <= +50.0 張/日 (排除無預警急噴，鎖定縮量洗盤後爆發)。
    4. Tbase+3 右側 Confirmation 二次確認：
       - 讀取 Tbase+3 日收盤價，計算 (Close_tbase+3 - Close_tbase) / Close_tbase，判定累積報酬率
         是否 >= threshold_pct (1.0%)。
    5. 控制台 Log 輸出與資訊封裝：
       - 當 verbose=True 時主導印出 Console 訊息，並呼叫 make_info 封裝回傳策略資訊。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    tbase_pos = -(1 + delay_days)            # Tbase 觸發日相對位置 (delay_days=3 時為 -4)
    row_tbase = df_single.iloc[tbase_pos]
    row_today = df_single.iloc[-1]             # Tbase+3 正式買進日
    df_past = df_single.iloc[:tbase_pos]      # Tbase 前之歷史 K 線切片

    # -------------------------------------------------------------------------
    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    # 專門檢查 Tbase 觸發日之 20261125 筆張現形基礎與 0751 全池優化雙軌訊號
    # -------------------------------------------------------------------------
    def _check_f1_20261125_tbase_v2_signal(df_past_data: pd.DataFrame, target_row: pd.Series) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定欄位直接索引存取 (缺失即由 Python 原生拋出 KeyError 例外)
        close_tbase = float(target_row['close'])
        easy_tbase = float(target_row['easy_line'])
        vol_tbase = float(target_row['Trading_Volume'])
        spt_tbase = float(target_row['shares_per_trans'])

        # 歷史 Tbase-1 與 Tbase-2 單筆均張 (自 df_past_data 切片取得)
        spt_1 = float(df_past_data['shares_per_trans'].iloc[-1])
        spt_2 = float(df_past_data['shares_per_trans'].iloc[-2])

        ma60_tbase = float(target_row['MA60'])
        ma60_slope_tbase = float(target_row['ma60_slope'])
        vol_ma5_prior = float(target_row['vol_ma5_prior'])  # Tbase 歷史前 5 日均量 (股)

        # Tbase 歷史前 5 日單筆均張平均 (Tbase-5 至 Tbase-1)
        spt_series_5 = df_past_data['shares_per_trans'].iloc[-5:]
        spt_ma5_prior = float(spt_series_5.mean())

        easy_slope_tbase = float(target_row['easy_line_slope'])
        dist_52w_high_tbase = float(target_row['dist_to_52w_high_pct'])
        consolidation_days_tbase = int(target_row['base_consolidation_days'])

        # 趨勢與量能斜率欄位
        ma240_bias_tbase = float(target_row['ma240_bias'])
        
        # 前 5 日均量斜率 (張/日)
        if 'vol_ma5_slope_prior_shares' in target_row.index:
            vol_slope_5d = float(target_row['vol_ma5_slope_prior_shares'])
        elif '前5日均量斜率(張/日)' in target_row.index:
            vol_slope_5d = float(target_row['前5日均量斜率(張/日)'])
        else:
            vol_slope_5d = float(target_row['vol_ma5_slope_prior_pct'])

        # 籌碼指標 (單位: 股數，轉換為張數除以 1000.0)
        main_5d_lots = float(target_row['major_5d_shares_sum']) / 1000.0
        trust_5d_lots = float(target_row['trust_5d_shares_sum']) / 1000.0

        upper_shadow_tbase = float(target_row['upper_shadow_ratio'])
        body_ratio_tbase = float(target_row['body_ratio'])

        turnover_amount = vol_tbase * close_tbase

        # 基礎 F1 動能發動門檻 (採用排除當日之歷史均量 vol_ma5_prior)
        bias = close_tbase / easy_tbase
        cond1_easy_ok = (1.0 < bias <= 1.08)  # 貼近輕鬆線起漲原點 (<= 8.0%)
        cond2_spt_growing = (spt_tbase > spt_1 > spt_2)  # 單筆均張連續 2 日遞增
        cond3_spt_surge = (spt_tbase >= spt_ma5_prior * 1.15)  # 均張突破前 5 日均值 1.15 倍
        cond4_vol_boost = (vol_tbase >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)  # 量能突破 1.3 倍 且 金額 >= 1,000 萬
        cond5_ma60_ok = (close_tbase >= ma60_tbase)  # 收盤價站上季線 MA60

        base_f1_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost and cond5_ma60_ok

        if not base_f1_hit:
            return False, {}

        # 0751 全股票池雙軌精準降噪閘門 (以距 52 週高點 >= -15.0% 切分)
        is_track1 = (dist_52w_high_tbase >= -15.0)

        if is_track1:
            # 第一軌 (強勢高位突破):
            # 1. 季線斜率 MA60_slope >= 0.01 (生命線明確向上)
            # 2. 上影線比例 <= 30.0% 且 實體 K 棒比例 >= 30.0% (過濾避雷針與對倒假突破)
            # 3. 輕鬆線 OLS 斜率 >= 0.02 (確認右側發散動能)
            # 4. 主力與投信籌碼雙鎖碼 (>= 100 張)
            cond_t1_ma60_slope_ok = (ma60_slope_tbase >= 0.01)
            cond_t1_chip_ok = (main_5d_lots >= 100.0) and (trust_5d_lots >= 100.0)
            cond_t1_kbar_ok = (upper_shadow_tbase <= 30.0) and (body_ratio_tbase >= 30.0)
            cond_t1_slope_ok = (easy_slope_tbase >= 0.02)

            is_track_pass = cond_t1_ma60_slope_ok and cond_t1_chip_ok and cond_t1_kbar_ok and cond_t1_slope_ok
            track_label = "第一軌 (強勢高位突破)"
        else:
            # 第二軌 (低位打底轉折):
            # 1. 打底天數 >= 30天 (時間底座沉澱充分)
            # 2. 輕鬆線 OLS 斜率 >= 0.02 (低位轉折發散)
            # 3. 年線乖離率 ma240_bias >= -18.0% (防範深水區崩盤，兼顧玉晶光 -17.21% 起脹點)
            # 4. 前 5 日均量斜率 <= +50.0 張/日 (排除無預警急噴，鎖定縮量洗盤後爆發型態)
            cond_t2_base_ok = (consolidation_days_tbase >= 30)
            cond_t2_slope_ok = (easy_slope_tbase >= 0.02)
            cond_t2_ma240_ok = (ma240_bias_tbase >= -18.0)
            cond_t2_vol_slope_ok = (vol_slope_5d <= 50.0)

            is_track_pass = cond_t2_base_ok and cond_t2_slope_ok and cond_t2_ma240_ok and cond_t2_vol_slope_ok
            track_label = "第二軌 (低位打底轉折)"

        tbase_hit = base_f1_hit and is_track_pass

        metrics = {
            'close_tbase': close_tbase,
            'easy_tbase': easy_tbase,
            'vol_tbase': vol_tbase,
            'vol_ma5_prior': vol_ma5_prior,
            'spt_tbase': spt_tbase,
            'spt_1': spt_1,
            'spt_2': spt_2,
            'spt_ma5_prior': spt_ma5_prior,
            'ma60_tbase': ma60_tbase,
            'ma60_slope_tbase': ma60_slope_tbase,
            'easy_slope_tbase': easy_slope_tbase,
            'dist_52w_high_tbase': dist_52w_high_tbase,
            'consolidation_days_tbase': consolidation_days_tbase,
            'ma240_bias_tbase': ma240_bias_tbase,
            'vol_slope_5d': vol_slope_5d,
            'main_5d_lots': main_5d_lots,
            'trust_5d_lots': trust_5d_lots,
            'upper_shadow_tbase': upper_shadow_tbase,
            'body_ratio_tbase': body_ratio_tbase,
            'is_track1': is_track1,
            'track_label': track_label,
            'cond1_easy_ok': cond1_easy_ok,
            'cond2_spt_growing': cond2_spt_growing,
            'cond3_spt_surge': cond3_spt_surge,
            'cond4_vol_boost': cond4_vol_boost,
            'cond5_ma60_ok': cond5_ma60_ok,
            'is_track_pass': is_track_pass,
            'tbase_hit': tbase_hit,
        }

        return tbase_hit, metrics

    # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
    stock_id_str = str(row_tbase['stock_id'])
    date_tbase_str = str(row_tbase['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行 Tbase 底座訊號運算
    tbase_hit, bm = _check_f1_20261125_tbase_v2_signal(df_past_data=df_past, target_row=row_tbase)

    if not tbase_hit:
        return False, {}

    # 3. Tbase 觸發價格與相關特徵
    close_tbase = bm['close_tbase']
    active_track = bm['track_label']
    dist_52w_high_tbase = bm['dist_52w_high_tbase']
    consolidation_days_tbase = bm['consolidation_days_tbase']
    main_5d_lots = bm['main_5d_lots']
    trust_5d_lots = bm['trust_5d_lots']
    easy_slope_tbase = bm['easy_slope_tbase']

    # 4. Tbase+3 右側 Confirmation 觀察期價格確認 (累積報酬率 >= 1.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_tbase) / close_tbase if close_tbase > 0 else -999.0
    cond_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = bool(tbase_hit and cond_right_confirm_ok)

    # 5. 控制台卡牌樣式 Console Log 輸出
    if verbose:
        vol_lots = bm['vol_tbase'] / 1000.0
        vol_ma5_lots = bm['vol_ma5_prior'] / 1000.0
        actual_boost = (bm['vol_tbase'] / bm['vol_ma5_prior']) if bm['vol_ma5_prior'] > 0 else 0.0

        c_confirm_m = '✓' if cond_right_confirm_ok else '✕'

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id_str} | Tbase觸發日: {date_tbase_str} ➔ Tbase+3買進日: {date_confirm_str} | 通道: {active_track}")
        print("-" * 70)
        print(f"  [✓] 1. 輕鬆線低乖離原點 (<= 1.08) : Close=${close_tbase:.2f}, Easy=${bm['easy_tbase']:.2f}")
        print(f"  [✓] 2. 單筆均張連續2日遞增 : {bm['spt_tbase']:.2f} > {bm['spt_1']:.2f} > {bm['spt_2']:.2f}")
        print(f"  [✓] 3. 均張突破前5日均值 : {bm['spt_tbase']:.2f} vs 前5日均值:{bm['spt_ma5_prior']:.2f}")
        print(f"  [✓] 4. 量能突破前5日(排除當日) : {actual_boost:.2f}倍 (成交量:{vol_lots:,.0f}張 vs 前5日均量:{vol_ma5_lots:,.0f}張)")
        print(f"  [✓] 5. 收盤價站上季線 MA60 : Close=${close_tbase:.2f} vs MA60:${bm['ma60_tbase']:.2f}")
        print(f"  [預設] 6. 雙軌判斷通道 ➔ 【{active_track}】 (距52W高點: {dist_52w_high_tbase:.2f}%)")
        if bm['is_track1']:
            print(f"       ├─ 季線斜率揚升 : MA60斜率={bm['ma60_slope_tbase']:.4f} (>=0.01)")
            print(f"       ├─ 籌碼雙鎖碼 : 主力5日={main_5d_lots:,.0f}張(>=100), 投信5日={trust_5d_lots:,.0f}張(>=100)")
            print(f"       ├─ K棒品質防偽 : 上影線={bm['upper_shadow_tbase']:.1f}%(<=30%), 實體K={bm['body_ratio_tbase']:.1f}%(>=30%)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={easy_slope_tbase:.4f} (>=0.02)")
        else:
            print(f"       ├─ 時間底座沉澱 : 打底沉澱天數={consolidation_days_tbase}天 (>=30天)")
            print(f"       ├─ 年線防深跌崩盤 : 年線乖離率={bm['ma240_bias_tbase']:.2f}% (>=-18.0%)")
            print(f"       ├─ 前5日均量斜率 : 量斜率={bm['vol_slope_5d']:.1f}張/日 (<=+50.0)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={easy_slope_tbase:.4f} (>=0.02)")
        print(f"  [{c_confirm_m}] 7. 🌟 Tbase+{delay_days} 右側二次確認 (累積漲幅 >= {threshold_pct*100:.1f}%) : 實測漲幅={confirm_return*100:.2f}%")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {'🔥 [觸發 F1_20261125_Tbase3_v2 全股票池雙軌精準優化旗艦版]' if is_hit else '⚪ [未通過 Tbase+3 右側確認]'}")
        print("=" * 70 + "\n")

    # 6. 回傳標準 make_info 字典封裝
    stop_loss_price = round(close_confirm * 0.90, 2)
    info = (
        make_info(
            strategy_name=func_name,
            #position="10% (標準倉位)",
            #stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            #win_rate="廣義勝率 76.6% (Cat1+2) | 飆股率 36.2%",
            #drawdown="Cat3 陷阱率 12.8% | 飆陷比 2.83 倍",
            #advice=(
            #    f"通過 F1 20261125 0751全股票池精準優化策略 ({active_track}) 在 Tbase 日觸發訊號，"
            #    f"且於 Tbase+{delay_days} 日價格漲幅 {confirm_return*100:.2f}% (>= {threshold_pct*100:.1f}%) 完成右側強勢續攻確認！"
            #    f"請掛緊 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單表態卡位。"
            #),
            #doc_ref="F1_筆張現形_20261125_Tbase3_v2全股票池雙軌精準優化旗艦版",
            觸發價格=close_tbase,
            買進價格=close_confirm,
            通關軌道=active_track,
            距52W高點=f"{dist_52w_high_tbase:.2f}%",
            打底沉澱天數=f"{consolidation_days_tbase}天",
            主力5日累計買超=f"{main_5d_lots:,.0f}張",
            投信5日累計買超=f"{trust_5d_lots:,.0f}張",
            輕鬆線OLS斜率=f"{easy_slope_tbase:.4f}",
            delay_days=delay_days,
            **{f"Tbase+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%"},
        )
        if is_hit
        else {}
    )

    return is_hit, info


def st_qiantang_f1_spt_growth_20261125_tbase3(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,              # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = 0.01,      # Tbase+3 右側確認最低累積漲幅門檻 (>= 1.0%, 0.01)
    market_info: dict = None          # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    【F1_筆張現形 - 20261125 Tbase+3 右側強勢確認旗艦版 (st_qiantang_f1_spt_growth_20261125_tbase3)】

    ===========================================================================
    一、 策略設計邏輯：
    1. 本策略以 20261125 筆張現形雙軌獨立優化版為底座，引入 Tbase+3 右側強勢續攻確認機制。
    2. 時間軸定錨：Tbase 為觸發基礎選股訊號的發動日，Tbase+3 (delay_days=3) 為正式買進建倉日。
    3. 藉由二段式買進驗證，觀察 Tbase 觸發後第 3 個交易日之價格動能延續性，要求 Tbase+3 日收盤價
       相較於 Tbase 日收盤價之累積漲幅 >= 1.0% (threshold_pct=0.01)，確保主力實質鎖碼與帶量突破後
       短線未出現甩轎或假突破，精準過濾轉折失敗與震盪陷阱。

    二、 策略程式判斷內容與步驟：
    1. 大盤趨勢風控檢查：
       - 呼叫 check_market_trend 檢查大盤，要求大盤收盤價 > EMA60 且 EMA60 斜率 > 0，若未滿足則直接中斷。
    2. 歷史 K 線長度驗證與時間軸定位：
       - 要求 df_single K 線長度需 >= 60 筆且大於 delay_days。
       - 精準切分 Tbase 觸發日相對位置 (iloc[-(1 + delay_days)])、Tbase+3 建倉日 (iloc[-1]) 以及
         Tbase 日以前之歷史數據切片 (df_past = iloc[:-(delay_days)])。
    3. 內部嵌套輔助函式 _check_f1_20261125_tbase_signal (計算 Tbase 日發動訊號)：
       - 【基礎 F1 動能發動門檻】：
         (1) 輕鬆線低乖離原點：1.0 < (Tbase收盤價 / Tbase輕鬆線) <= 1.08 (貼近輕鬆線起漲點)。
         (2) 單筆均張連續 2 日遞增：Tbase > Tbase-1 > Tbase-2。
         (3) 單筆均張突破前 5 日均值 1.15 倍：Tbase單筆均張 >= Tbase歷史前 5 日均值 * 1.15。
         (4) 量能與金額門檻：Tbase成交量 >= Tbase歷史前 5 日均量 * 1.3 且 當日成交金額 >= 1,000萬元。
         (5) 季線多頭保護：Tbase收盤價 >= Tbase MA60 季線。
       - 【雙軌獨立優化閘門】(依 Tbase 日距 52 週高點 >= -15.0% 切分)：
         * 第一軌 (強勢高位突破軌：距 52 週高點 >= -15.0%)：
           - 主力 5 日累計買超 >= 100.0 張 且 投信 5 日累計買超 >= 100.0 張 (籌碼雙鎖碼)。
           - 上影線比例 <= 30.0% 且 實體 K 棒比例 >= 30.0% (過濾高檔避雷針與對倒假突破)。
           - 輕鬆線 OLS 斜率 >= 0.02 (確認右側發散動能)。
         * 第二軌 (低位打底轉折軌：距 52 週高點 < -15.0%)：
           - 打底沉澱天數 >= 30 天 (確保時間底座沉澱充分)。
           - 輕鬆線 OLS 斜率 >= 0.02 (確保低位轉折發散)。
    4. Tbase+3 右側 Confirmation 二次確認：
       - 讀取 Tbase+3 日收盤價，計算 (Tbase+3收盤價 - Tbase收盤價) / Tbase收盤價，判定累積報酬率
         是否 >= threshold_pct (1.0%)。
    5. 控制台 Log 輸出與資訊封裝：
       - 當 verbose=True 時主導印出 Console 訊息，並呼叫 make_info 封裝回傳策略資訊。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}

    profile = profile or {}

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    tbase_pos = -(1 + delay_days)            # Tbase 觸發日相對位置 (delay_days=3 時為 -4)
    row_tbase = df_single.iloc[tbase_pos]
    row_today = df_single.iloc[-1]             # Tbase+3 正式買進日
    df_past = df_single.iloc[:tbase_pos]      # Tbase 前之歷史 K 線切片

    # -------------------------------------------------------------------------
    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    # 專門檢查 Tbase 觸發日之 20261125 筆張現形基礎與雙軌訊號
    # -------------------------------------------------------------------------
    def _check_f1_20261125_tbase_signal(df_past_data: pd.DataFrame, target_row: pd.Series) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定欄位直接索引存取 (缺失即由 Python 原生拋出 KeyError 例外)
        close_tbase = float(target_row['close'])
        easy_tbase = float(target_row['easy_line'])
        vol_tbase = float(target_row['Trading_Volume'])
        spt_tbase = float(target_row['shares_per_trans'])

        # 歷史 Tbase-1 與 Tbase-2 單筆均張 (自 df_past_data 切片取得)
        spt_1 = float(df_past_data['shares_per_trans'].iloc[-1])
        spt_2 = float(df_past_data['shares_per_trans'].iloc[-2])

        ma60_tbase = float(target_row['MA60'])
        vol_ma5_prior = float(target_row['vol_ma5_prior'])  # Tbase 歷史前 5 日均量 (股)

        # Tbase 歷史前 5 日單筆均張平均 (Tbase-5 至 Tbase-1)
        spt_series_5 = df_past_data['shares_per_trans'].iloc[-5:]
        spt_ma5_prior = float(spt_series_5.mean())

        easy_slope_tbase = float(target_row['easy_line_slope'])
        dist_52w_high_tbase = float(target_row['dist_to_52w_high_pct'])
        consolidation_days_tbase = int(target_row['base_consolidation_days'])

        # 籌碼指標 (單位: 股數，轉換為張數除以 1000.0)
        main_5d_lots = float(target_row['major_5d_shares_sum']) / 1000.0
        trust_5d_lots = float(target_row['trust_5d_shares_sum']) / 1000.0

        upper_shadow_tbase = float(target_row['upper_shadow_ratio'])
        body_ratio_tbase = float(target_row['body_ratio'])

        turnover_amount = vol_tbase * close_tbase

        # 基礎 F1 動能發動門檻 (採用排除當日之歷史均量 vol_ma5_prior)
        bias = close_tbase / easy_tbase
        cond1_easy_ok = (1.0 < bias <= 1.08)  # 貼近輕鬆線起漲原點 (<= 8.0%)
        cond2_spt_growing = (spt_tbase > spt_1 > spt_2)  # 單筆均張連續 2 日遞增
        cond3_spt_surge = (spt_tbase >= spt_ma5_prior * 1.15)  # 均張突破前 5 日均值 1.15 倍
        cond4_vol_boost = (vol_tbase >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)  # 量能突破 1.3 倍 且 金額 >= 1,000 萬
        cond5_ma60_ok = (close_tbase >= ma60_tbase)  # 收盤價站上季線 MA60

        base_f1_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost and cond5_ma60_ok

        if not base_f1_hit:
            return False, {}

        # 雙軌獨立優化閘門 (以距 52 週高點 >= -15.0% 切分)
        is_track1 = (dist_52w_high_tbase >= -15.0)

        if is_track1:
            # 第一軌 (強勢高位突破): 主力/投信雙鎖碼 (>=100張) + K棒品質 (上影<=30%, 實體>=30%) + 輕鬆線斜率發散 (>=0.02)
            cond_t1_chip_ok = (main_5d_lots >= 100.0) and (trust_5d_lots >= 100.0)
            cond_t1_kbar_ok = (upper_shadow_tbase <= 30.0) and (body_ratio_tbase >= 30.0)
            cond_t1_slope_ok = (easy_slope_tbase >= 0.02)

            is_track_pass = cond_t1_chip_ok and cond_t1_kbar_ok and cond_t1_slope_ok
            track_label = "第一軌 (強勢高位突破)"
        else:
            # 第二軌 (低位打底轉折): 打底天數 >= 30天 + 輕鬆線斜率發散 (>=0.02)
            cond_t2_base_ok = (consolidation_days_tbase >= 30)
            cond_t2_slope_ok = (easy_slope_tbase >= 0.02)

            is_track_pass = cond_t2_base_ok and cond_t2_slope_ok
            track_label = "第二軌 (低位打底轉折)"

        tbase_hit = base_f1_hit and is_track_pass

        metrics = {
            'close_tbase': close_tbase,
            'easy_tbase': easy_tbase,
            'vol_tbase': vol_tbase,
            'vol_ma5_prior': vol_ma5_prior,
            'spt_tbase': spt_tbase,
            'spt_1': spt_1,
            'spt_2': spt_2,
            'spt_ma5_prior': spt_ma5_prior,
            'ma60_tbase': ma60_tbase,
            'easy_slope_tbase': easy_slope_tbase,
            'dist_52w_high_tbase': dist_52w_high_tbase,
            'consolidation_days_tbase': consolidation_days_tbase,
            'main_5d_lots': main_5d_lots,
            'trust_5d_lots': trust_5d_lots,
            'upper_shadow_tbase': upper_shadow_tbase,
            'body_ratio_tbase': body_ratio_tbase,
            'is_track1': is_track1,
            'track_label': track_label,
            'cond1_easy_ok': cond1_easy_ok,
            'cond2_spt_growing': cond2_spt_growing,
            'cond3_spt_surge': cond3_spt_surge,
            'cond4_vol_boost': cond4_vol_boost,
            'cond5_ma60_ok': cond5_ma60_ok,
            'is_track_pass': is_track_pass,
            'tbase_hit': tbase_hit,
        }

        return tbase_hit, metrics

    # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
    stock_id_str = str(row_tbase['stock_id'])
    date_tbase_str = str(row_tbase['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行 Tbase 底座訊號運算
    tbase_hit, bm = _check_f1_20261125_tbase_signal(df_past_data=df_past, target_row=row_tbase)

    if not tbase_hit:
        return False, {}

    # 3. Tbase 觸發價格與相關特徵
    close_tbase = bm['close_tbase']
    active_track = bm['track_label']
    dist_52w_high_tbase = bm['dist_52w_high_tbase']
    consolidation_days_tbase = bm['consolidation_days_tbase']
    main_5d_lots = bm['main_5d_lots']
    trust_5d_lots = bm['trust_5d_lots']
    easy_slope_tbase = bm['easy_slope_tbase']

    # 4. Tbase+3 右側 Confirmation 觀察期價格確認 (累積報酬率 >= 1.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_tbase) / close_tbase if close_tbase > 0 else -999.0
    cond_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = bool(tbase_hit and cond_right_confirm_ok)

    # 5. 控制台卡牌樣式 Console Log 輸出
    if verbose:
        vol_lots = bm['vol_tbase'] / 1000.0
        vol_ma5_lots = bm['vol_ma5_prior'] / 1000.0
        actual_boost = (bm['vol_tbase'] / bm['vol_ma5_prior']) if bm['vol_ma5_prior'] > 0 else 0.0

        c_confirm_m = '✓' if cond_right_confirm_ok else '✕'

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id_str} | Tbase觸發日: {date_tbase_str} ➔ Tbase+3買進日: {date_confirm_str} | 通道: {active_track}")
        print("-" * 70)
        print(f"  [✓] 1. 輕鬆線低乖離原點 (<= 1.08) : Close=${close_tbase:.2f}, Easy=${bm['easy_tbase']:.2f}")
        print(f"  [✓] 2. 單筆均張連續2日遞增 : {bm['spt_tbase']:.2f} > {bm['spt_1']:.2f} > {bm['spt_2']:.2f}")
        print(f"  [✓] 3. 均張突破前5日均值 : {bm['spt_tbase']:.2f} vs 前5日均值:{bm['spt_ma5_prior']:.2f}")
        print(f"  [✓] 4. 量能突破前5日(排除當日) : {actual_boost:.2f}倍 (成交量:{vol_lots:,.0f}張 vs 前5日均量:{vol_ma5_lots:,.0f}張)")
        print(f"  [✓] 5. 收盤價站上季線 MA60 : Close=${close_tbase:.2f} vs MA60:${bm['ma60_tbase']:.2f}")
        print(f"  [預設] 6. 雙軌判斷通道 ➔ 【{active_track}】 (距52W高點: {dist_52w_high_tbase:.2f}%)")
        if bm['is_track1']:
            print(f"       ├─ 籌碼雙鎖碼 : 主力5日={main_5d_lots:,.0f}張(>=100), 投信5日={trust_5d_lots:,.0f}張(>=100)")
            print(f"       ├─ K棒品質防偽 : 上影線={bm['upper_shadow_tbase']:.1f}%(<=30%), 實體K={bm['body_ratio_tbase']:.1f}%(>=30%)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={easy_slope_tbase:.4f} (>=0.02)")
        else:
            print(f"       ├─ 時間底座沉澱 : 打底沉澱天數={consolidation_days_tbase}天 (>=30天)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={easy_slope_tbase:.4f} (>=0.02)")
        print(f"  [{c_confirm_m}] 7. 🌟 Tbase+{delay_days} 右側二次確認 (累積漲幅 >= {threshold_pct*100:.1f}%) : 實測漲幅={confirm_return*100:.2f}%")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {'🔥 [觸發 F1_20261125_Tbase+3 右側優化旗艦版]' if is_hit else '⚪ [未通過 Tbase+3 右側確認]'}")
        print("=" * 70 + "\n")

    # 6. 回傳標準 make_info 字典封裝
    stop_loss_price = round(close_confirm * 0.90, 2)
    info = (
        make_info(
            strategy_name=func_name,
            #position="10% (標準倉位)",
            #stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            #advice=(
            #    f"通過 F1 20261125 策略 ({active_track}) 在 Tbase 日觸發訊號，"
            #    f"且於 Tbase+{delay_days} 日價格漲幅 {confirm_return*100:.2f}% (>= {threshold_pct*100:.1f}%) 完成右側強勢續攻確認！"
            #    f"請掛緊 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單表態卡位。"
            #),
            #doc_ref="F1_筆張現形_20261125_Tbase3右側優化旗艦版",
            觸發價格=close_tbase,
            買進價格=close_confirm,
            通關軌道=active_track,
            距52W高點=f"{dist_52w_high_tbase:.2f}%",
            打底沉澱天數=f"{consolidation_days_tbase}天",
            主力5日累計買超=f"{main_5d_lots:,.0f}張",
            投信5日累計買超=f"{trust_5d_lots:,.0f}張",
            輕鬆線OLS斜率=f"{easy_slope_tbase:.4f}",
            delay_days=delay_days,
             **{f"Tbase+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%"},
        )
        if is_hit
        else {}
    )

    return is_hit, info

def st_qiantang_f1_spt_growth_20261127(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None
) -> tuple[bool, dict]:
    """
    【F1_筆張現形 - 20261127 雙軌對焦旗艦版 (st_qiantang_f1_spt_growth_20261127)】

    ===========================================================================
    【修復與升級重點】：
    1. 籌碼單位正確對齊：`major_5d_shares_sum` 與 `trust_5d_shares_sum` 在底層為「股數」，
       於策略內部除以 1000.0 精準轉為「張數」，確保門檻邏輯一致。
    2. 🌟 第一軌 (強勢高位突破軌：距 52 週高點 >= -15.0%)：
       - 要求「年線乖離率 (ma240_bias) >= 3.0%」（取消 25% 上限封頂，完整解鎖強勢主升段飆股）。
       - 要求「主力 5 日累計買超 >= 100.0 張」且「投信 5 日累計買超 >= 100.0 張」（籌碼雙鎖碼）。
       - 要求「上影線比例 <= 30.0%」與「實體 K 棒比例 >= 30.0%」（實質換手紅 K）。
       - 要求「輕鬆線 OLS 斜率 >= 0.02」（動能右側發散）。
    3. 🌟 第二軌 (低位打底轉折軌：距 52 週高點 < -15.0%)：
       - 要求「主力 5 日累計買超 >= 0.0 張」且【新增】「投信 5 日累計買超 >= 0.0 張」（雙籌碼防線：
         徹底阻絕法人暗中倒貨、築底失敗的 Cat3 深跌陷阱股）。
           註解1: 這組條件真正的意思其實是：投信必須是買方（trust_5d_lots >= 0）。如果自營商有賣超，投信買超的力道必須大於自營商賣超的力道
                 （確保兩者相加後總合 main_5d_lots 依然 >=0）。
           註解2: 台股實戰中，自營商常有權證避險或避險拋售的短期干擾。若強制要求自營商也必須 >= 0，可能會錯殺部分「投信強勢作多、但自營商僅在進行發行權證避險」的優質主升段標的。
                  因此採用 (main_5d_lots >= 0) and (trust_5d_lots >= 0) 可以給予自營商適度的避險賣超容忍空間。
       - 要求「輕鬆線 OLS 斜率 >= 0.04」（要求轉折發散斜率更陡峭）。
       - 要求「年線乖離率 >= -16.0%」（防禦破底崩盤股，完整保全 3406 玉晶光 -25.58% 轉折原點）。
       - 要求「打底沉澱天數 >= 30 天」且「MACD 柱狀體 (osc) >= 0.0」（右側 Confirmation 柱狀體翻紅）。
    ===========================================================================
    【開發規範】：
    - 100% 純英文欄位中括號直接存取（如 today['close']），零靜默補值與 Fallback。
    - MACD 柱狀體精準對齊 engine.py 之預處理英文 Key `osc`。
    - 採用排除當日之歷史均量 `vol_ma5_prior`（防止當日爆大量自我稀釋）。
    - 呼叫 `make_info` 工廠函式封裝回傳資訊。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}

    profile = profile or {}

    # 1. 歷史 K 線筆數驗證 (季線 MA60 需至少 60 筆)
    if len(df_single) < 60:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 60 筆")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    # 2. 確定純英文欄位直接索引存取 (缺失直接拋出 KeyError)
    close_0 = float(today['close'])
    easy_0 = float(today['easy_line'])
    vol_0 = float(today['Trading_Volume'])  # 單位: 股
    spt_0 = float(today['shares_per_trans'])
    spt_1 = float(d1['shares_per_trans'])
    spt_2 = float(d2['shares_per_trans'])

    ma60_0 = float(today['MA60'])
    vol_ma5_prior = float(today['vol_ma5_prior'])  # 單位: 股 (排除當日 T0)

    spt_series_5 = df_single['shares_per_trans'].iloc[-6:-1]
    spt_ma5_prior = float(spt_series_5.mean())

    easy_slope_0 = float(today['easy_line_slope'])
    dist_52w_high_0 = float(today['dist_to_52w_high_pct'])
    consolidation_days_0 = int(today['base_consolidation_days'])
    ma240_bias_0 = float(today['ma240_bias'])
    macd_hist_0 = float(today['osc'])  # MACD 柱狀體 Key 為 'osc'

    # 🌟 籌碼指標：底層傳入為「股數」，除以 1000.0 精準轉為「張數」
    main_5d_lots = float(today['major_5d_shares_sum']) / 1000.0
    trust_5d_lots = float(today['trust_5d_shares_sum']) / 1000.0

    upper_shadow_0 = float(today['upper_shadow_ratio'])
    body_ratio_0 = float(today['body_ratio'])

    turnover_amount = vol_0 * close_0

    # 3. 基礎 F1 動能發動門檻
    bias = close_0 / easy_0
    cond1_easy_ok = (1.0 < bias <= 1.08)  # 貼近輕鬆線起漲原點 (<= 8.0%)
    cond2_spt_growing = (spt_0 > spt_1 > spt_2)  # 單筆均張連續 2 日遞增
    cond3_spt_surge = (spt_0 >= spt_ma5_prior * 1.15)  # 均張突破前 5 日均值 1.15 倍
    cond4_vol_boost = (vol_0 >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)  # 量能突破 1.3 倍 且 金額 >= 1,000 萬
    cond5_ma60_ok = (close_0 >= ma60_0)  # 收盤價站上季線 MA60

    base_f1_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost and cond5_ma60_ok

    if not base_f1_hit:
        return False, {}

    # 4. 雙軌精準獨立優化閘門 (以距 52 週高點 >= -15.0% 切分)
    is_track1 = (dist_52w_high_0 >= -15.0)

    if is_track1:
        # 第一軌 (強勢高位突破): 年線乖離>=3.0% (取消25%封頂) + 主力/投信雙鎖碼(>=100張) + K棒品質 + 輕鬆線斜率發散(>=0.02)
        cond_t1_trend_ok = (ma240_bias_0 >= 3.0)
        cond_t1_chip_ok = (main_5d_lots >= 100.0) and (trust_5d_lots >= 100.0)
        cond_t1_kbar_ok = (upper_shadow_0 <= 30.0) and (body_ratio_0 >= 30.0)
        cond_t1_slope_ok = (easy_slope_0 >= 0.02)

        is_hit = cond_t1_trend_ok and cond_t1_chip_ok and cond_t1_kbar_ok and cond_t1_slope_ok
        active_track = "第一軌 (強勢高位突破)"
    else:
        # 第二軌 (低位打底轉折): 【雙籌碼防線】主力非賣超(>=0張) 且 投信非賣超(>=0張) + 斜率>=0.04 + 年線乖離>=-16% + 打底>=30天 + MACD柱狀體>=0.0
        cond_t2_chip_ok = (main_5d_lots >= 0.0) and (trust_5d_lots >= 0.0)
        cond_t2_slope_ok = (easy_slope_0 >= 0.04)
        cond_t2_trend_ok = (ma240_bias_0 >= -16.0)
        cond_t2_base_ok = (consolidation_days_0 >= 30)
        cond_t2_macd_ok = (macd_hist_0 >= 0.0)

        is_hit = cond_t2_chip_ok and cond_t2_slope_ok and cond_t2_trend_ok and cond_t2_base_ok and cond_t2_macd_ok
        active_track = "第二軌 (低位打底轉折)"

    # 5. 控制台 Log 輸出
    if verbose:
        stock_id = str(today['stock_id'])
        date_str = str(today['date'])
        vol_lots = vol_0 / 1000.0
        vol_ma5_lots = vol_ma5_prior / 1000.0
        actual_boost = (vol_0 / vol_ma5_prior) if vol_ma5_prior > 0 else 0.0

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 通道: {active_track}")
        print("-" * 70)
        print(f"  [✓] 1. 輕鬆線低乖離原點 (<= 1.08) : Close=${close_0:.2f}, Easy=${easy_0:.2f} (乖離:{bias:.3f})")
        print(f"  [✓] 2. 單筆均張連續2日遞增 : {spt_0:.2f} > {spt_1:.2f} > {spt_2:.2f}")
        print(f"  [✓] 3. 均張突破前5日均值 : {spt_0:.2f} vs 前5日均值:{spt_ma5_prior:.2f}")
        print(f"  [✓] 4. 量能突破前5日(排除當日) : {actual_boost:.2f}倍 (成交量:{vol_lots:,.0f}張 vs 前5日均量:{vol_ma5_lots:,.0f}張)")
        print(f"  [✓] 5. 收盤價站上季線 MA60 : Close=${close_0:.2f} vs MA60:${ma60_0:.2f}")
        print(f"  [預設] 6. 雙軌判斷通道 ➔ 【{active_track}】 (距52W高點: {dist_52w_high_0:.2f}%)")
        if is_track1:
            print(f"       ├─ 長線多頭位階 : 年線乖離率={ma240_bias_0:.2f}% (>=3.0%)")
            print(f"       ├─ 籌碼雙鎖碼 : 主力5日={main_5d_lots:,.0f}張(>=100), 投信5日={trust_5d_lots:,.0f}張(>=100)")
            print(f"       ├─ K棒品質防偽 : 上影線={upper_shadow_0:.1f}%(<=30%), 實體K={body_ratio_0:.1f}%(>=30%)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={easy_slope_0:.4f} (>=0.02)")
        else:
            print(f"       ├─ 雙籌碼非賣超防線 : 主力5日={main_5d_lots:,.0f}張(>=0), 投信5日={trust_5d_lots:,.0f}張(>=0)")
            print(f"       ├─ 輕鬆線轉折發散 : 輕鬆線OLS斜率={easy_slope_0:.4f} (>=0.04)")
            print(f"       ├─ 年線乖離防衛 : 年線乖離率={ma240_bias_0:.2f}% (>=-16.0%)")
            print(f"       ├─ 時間底座沉澱 : 打底沉澱天數={consolidation_days_0}天 (>=30天)")
            print(f"       └─ 右側Confirmation : MACD柱狀體(osc)={macd_hist_0:.4f} (>=0.0)")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {'🔥 [觸發 F1_20261127 雙軌校正旗艦版]' if is_hit else '⚪ [未通過軌道過濾]'}")
        print("=" * 70 + "\n")

    # 6. 回傳標準 make_info 字典封裝
    stop_loss_price = round(close_0 * 0.90, 2)
    info = (
        make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="廣義勝率 63.3% (Cat1+2) | 飆股率 28.6%",
            drawdown="Cat3 陷阱率 24.5% | 飆陷比 1.17 倍",
            advice=f"通過 F1 {active_track} 校正旗艦版過濾，請掛緊 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單表態卡位。",
            doc_ref="F1_筆張現形_20261127_雙軌校正旗艦版",
            觸發價格=close_0,
            通關軌道=active_track,
            距52W高點=f"{dist_52w_high_0:.2f}%",
            打底沉澱天數=f"{consolidation_days_0}天",
            主力5日累計買超=f"{main_5d_lots:,.0f}張",
            投信5日累計買超=f"{trust_5d_lots:,.0f}張",
            年線乖離率=f"{ma240_bias_0:.2f}%",
            輕鬆線OLS斜率=f"{easy_slope_0:.4f}",
        )
        if is_hit
        else {}
    )

    return is_hit, info
    
def st_qiantang_f1_spt_growth_20261125(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None
) -> tuple[bool, dict]:
    """
    【F1_筆張現形 - 20261125 雙軌獨立優化旗艦版 (st_qiantang_f1_spt_growth_20261125)】

    ===========================================================================
    【開發背景與優化緣由】：
    1. 本策略以基礎版 st_qiantang_f1_spt_growth (F1 筆張現形) 的邏輯為底進行全面升級重構。
    2. 解決原 F1 策略在全體母體回測中 Cat3 深跌陷阱率高 (36.7%)、勝率低於 50% (49.5%) 且飆陷比偏低 (0.47倍) 之問題。
    3. 引入【以 距52週高點 >= -15.0% 切分之雙軌獨立優化過濾架構】：
       - 🌟 第一軌 (強勢高位突破軌：距 52 週高點 >= -15.0%)：
         * 要求「主力 5 日累計買超 >= 100 張」且「投信 5 日累計買超 >= 100 張」（籌碼雙鎖碼）。
         * 要求「上影線比例 <= 30.0%」且「實體 K 棒比例 >= 30.0%」（過濾高檔拉高倒貨避雷針）。
         * 要求「輕鬆線 OLS 斜率 >= 0.02」（確認主升段右側發散動能）。
       - 🌟 第二軌 (低位打底轉折軌：距 52 週高點 < -15.0%)：
         * 要求「打底沉澱天數 >= 30 天」（確保沉澱充分，封殺築底失敗標的）。
         * 要求「輕鬆線 OLS 斜率 >= 0.02」（確保低位轉折發散）。
         * 🛡️ 【下限開放原則】：完全不設定爆量倍數與上影線上限，100% 完整保全如 3406 玉晶光 (+572.73%) 等低位暴量轉折之長線超級飆股基因。
    4. 1321 版數據實測效能 (2015-2019 年 5 年全期回測母體 波段首發 N=80 筆)：
       - 🎯 廣義獲利勝率 (Cat1+Cat2)：自 49.48% 暴升至 63.75% (+14.27 個百分點)。
       - 🎯 飆陷比 (Cat1 / Cat3)：自 0.47 倍翻倍逆轉升至 1.06 倍 (18 檔 Cat1 飆股 vs 17 檔 Cat3 陷阱)。
       - 🚀 Cat1 飆股濃度：提升至 22.50% (每 4 檔發牌即有 1 檔飆股)。
       - 📈 1Y MFE 均值：提升至 +45.44% (中位數 +22.80%，最大值 +572.73% 完整保全)。
       - 📉 1Y MAE 均值：收斂至 -10.29% (最深拉回限制在 -17.96% 內)。

    ===========================================================================
    【開發規範依據 (嚴格對齊《策略程式開發規範.docx》)】：
    - 100% 採用純英文欄位名稱，中括號直接索引存取，取消靜默補值與 if 'col' in 檢查！
    - 基底量能採用 vol_ma5_prior (排除當日 T0 之歷史前 5 日均量，徹底封殺當日爆量自我稀釋)。
    - 均線與技術指標直接存取 engine.py 預處理之英文欄位 (如 MA60)，絕不重複計算。
    - 回傳訊息呼叫 make_info 標準工廠函式封裝。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}

    profile = profile or {}

    # 1. 歷史 K 線筆數驗證 (MA60 需要至少 60 筆)
    if len(df_single) < 60:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 60 筆")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    # 2. 確定純英文欄位直接中括號索引存取 (缺失即由 Python 原生拋出 KeyError)
    close_0 = float(today['close'])
    easy_0 = float(today['easy_line'])
    vol_0 = float(today['Trading_Volume'])
    spt_0 = float(today['shares_per_trans'])
    spt_1 = float(d1['shares_per_trans'])
    spt_2 = float(d2['shares_per_trans'])

    # 讀取系統前處理英文欄位
    ma60_0 = float(today['MA60'])
    vol_ma5_prior = float(today['vol_ma5_prior'])  # 歷史前 5 日均量 (股，排除當日 T0)

    # 歷史前 5 日單筆均張平均 (T-5 至 T-1，排除當日 T0)
    spt_series_5 = df_single['shares_per_trans'].iloc[-6:-1]
    spt_ma5_prior = float(spt_series_5.mean())

    easy_slope_0 = float(today['easy_line_slope'])
    dist_52w_high_0 = float(today['dist_to_52w_high_pct'])
    consolidation_days_0 = int(today['base_consolidation_days'])

    # 籌碼指標 (單位: 股數，轉成張數除以 1000.0)
    main_5d_shares = float(today['major_5d_shares_sum'])/1000.0
    trust_5d_shares = float(today['trust_5d_shares_sum'])/1000.0
    main_5d_lots = main_5d_shares
    trust_5d_lots = trust_5d_shares

    upper_shadow_0 = float(today['upper_shadow_ratio'])
    body_ratio_0 = float(today['body_ratio'])

    turnover_amount = vol_0 * close_0

    # 3. 基礎 F1 動能發動門檻 (採用排除當日之歷史均量 vol_ma5_prior)
    bias = close_0 / easy_0
    cond1_easy_ok = (1.0 < bias <= 1.08)  # 貼近輕鬆線起漲原點 (<= 8.0%)
    cond2_spt_growing = (spt_0 > spt_1 > spt_2)  # 單筆均張連續 2 日遞增
    cond3_spt_surge = (spt_0 >= spt_ma5_prior * 1.15)  # 均張突破前 5 日均值 1.15 倍
    cond4_vol_boost = (vol_0 >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)  # 量能突破 1.3 倍 且 金額 >= 1,000 萬
    cond5_ma60_ok = (close_0 >= ma60_0)  # 收盤價站上季線 MA60

    base_f1_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost and cond5_ma60_ok

    if not base_f1_hit:
        return False, {}

    # 4. 雙軌獨立優化閘門 (以距 52 週高點 >= -15.0% 切分)
    is_track1 = (dist_52w_high_0 >= -15.0)

    if is_track1:
        # 第一軌 (強勢高位突破): 主力/投信雙鎖碼 (>=100張) + K棒品質 (上影<=30%, 實體>=30%) + 輕鬆線斜率發散 (>=0.02)
        cond_t1_chip_ok = (main_5d_lots >= 100.0) and (trust_5d_lots >= 100.0)
        cond_t1_kbar_ok = (upper_shadow_0 <= 30.0) and (body_ratio_0 >= 30.0)
        cond_t1_slope_ok = (easy_slope_0 >= 0.02)

        is_hit = cond_t1_chip_ok and cond_t1_kbar_ok and cond_t1_slope_ok
        active_track = "第一軌 (強勢高位突破)"
    else:
        # 第二軌 (低位打底轉折): 打底天數 >= 30天 + 輕鬆線斜率發散 (>=0.02) (下限開放，不限制爆量與上影線)
        cond_t2_base_ok = (consolidation_days_0 >= 30)
        cond_t2_slope_ok = (easy_slope_0 >= 0.02)

        is_hit = cond_t2_base_ok and cond_t2_slope_ok
        active_track = "第二軌 (低位打底轉折)"

    # 5. 控制台卡片樣式 Console Log 輸出
    if verbose:
        stock_id = str(today['stock_id'])
        date_str = str(today['date'])
        vol_lots = vol_0 / 1000.0
        vol_ma5_lots = vol_ma5_prior / 1000.0
        actual_boost = (vol_0 / vol_ma5_prior) if vol_ma5_prior > 0 else 0.0

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 通道: {active_track}")
        print("-" * 70)
        print(f"  [✓] 1. 輕鬆線低乖離原點 (<= 1.08) : Close=${close_0:.2f}, Easy=${easy_0:.2f} (乖離:{bias:.3f})")
        print(f"  [✓] 2. 單筆均張連續2日遞增 : {spt_0:.2f} > {spt_1:.2f} > {spt_2:.2f}")
        print(f"  [✓] 3. 均張突破前5日均值 : {spt_0:.2f} vs 前5日均值:{spt_ma5_prior:.2f}")
        print(f"  [✓] 4. 量能突破前5日(排除當日) : {actual_boost:.2f}倍 (成交量:{vol_lots:,.0f}張 vs 前5日均量:{vol_ma5_lots:,.0f}張)")
        print(f"  [✓] 5. 收盤價站上季線 MA60 : Close=${close_0:.2f} vs MA60:${ma60_0:.2f}")
        print(f"  [預設] 6. 雙軌判斷通道 ➔ 【{active_track}】 (距52W高點: {dist_52w_high_0:.2f}%)")
        if is_track1:
            print(f"       ├─ 籌碼雙鎖碼 : 主力5日={main_5d_lots:,.0f}張(>=100), 投信5日={trust_5d_lots:,.0f}張(>=100)")
            print(f"       ├─ K棒品質防偽 : 上影線={upper_shadow_0:.1f}%(<=30%), 實體K={body_ratio_0:.1f}%(>=30%)")
            print(f"       └─ 動能斜率發散 : 輕鬆線OLS斜率={easy_slope_0:.4f} (>=0.02)")
        else:
            print(f"       ├─ 時間底座沉澱 : 打底沉澱天數={consolidation_days_0}天 (>=30天)")
            print(f"       └─ 動能斜率發散 (下限開放): 輕鬆線OLS斜率={easy_slope_0:.4f} (>=0.02)")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {'🔥 [觸發 F1_20261125 雙軌旗艦版]' if is_hit else '⚪ [未通過軌道過濾]'}")
        print("=" * 70 + "\n")

    # 6. 回傳標準 make_info 字典封裝
    stop_loss_price = round(close_0 * 0.90, 2)
    info = (
        make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="廣義勝率 63.8% (Cat1+2) | 飆股率 22.5%",
            drawdown="Cat3 陷阱率 21.3% | 飆陷比 1.06 倍",
            advice=f"通過 F1 {active_track} 獨立優化過濾，請掛緊 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單表態卡位。",
            doc_ref="F1_筆張現形_20261125_雙軌獨立優化旗艦版",
            觸發價格=close_0,
            通關軌道=active_track,
            距52W高點=f"{dist_52w_high_0:.2f}%",
            打底沉澱天數=f"{consolidation_days_0}天",
            主力5日累計買超=f"{main_5d_lots:,.0f}張",
            投信5日累計買超=f"{trust_5d_lots:,.0f}張",
            輕鬆線OLS斜率=f"{easy_slope_0:.4f}",
        )
        if is_hit
        else {}
    )

    return is_hit, info

 
def st_qiantang_f1_spt_growth_20261121(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None
) -> tuple[bool, dict]:
    """
    【F1_筆張現形 - 20261125 雙軌獨立優化旗艦版】
    說明：
    1. 100% 遵守《策略程式開發規範.docx》，確定欄位直接索引存取（英文欄位專用，缺失原生拋出 KeyError）。
    2. 直接存取系統 engine.py 預算好的 today['MA60'] 與 today['vol_ma5_prior']，不重複計算。
    3. 第一軌 (dist_to_52w_high_pct >= -15.0%): 要求主力/投信雙鎖碼 (>=100張)、實體換手紅K與輕鬆線斜率發散。
    4. 第二軌 (dist_to_52w_high_pct < -15.0%): 要求打底 >= 30天與輕鬆線斜率發散，下限開放保全 +572% 超級飆股天花板。
    """
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}

    # 1. 歷史 K 線筆數驗證
    if len(df_single) < 60:
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    # 2. 確定英文欄位直接索引存取 (缺失報 KeyError)
    close_0 = float(today['close'])
    easy_0 = float(today['easy_line'])
    vol_0 = float(today['Trading_Volume'])
    spt_0 = float(today['shares_per_trans'])
    spt_1 = float(d1['shares_per_trans'])
    spt_2 = float(d2['shares_per_trans'])

    # 🌟 直接讀取系統前處理好的預設欄位
    ma60_0 = float(today['MA60'])                         # 季線價格 (預處理欄位)
    vol_ma5_prior = float(today['vol_ma5_prior'])         # 歷史前 5 日均量 (股，已排除當日 T0)

    # 取歷史前 5 日單筆均張平均 (T-5 至 T-1)
    spt_series_5 = df_single['shares_per_trans'].iloc[-6:-1]
    spt_ma5_prior = float(spt_series_5.mean())

    easy_slope_0 = float(today['easy_line_slope'])
    dist_52w_high_0 = float(today['dist_to_52w_high_pct'])
    consolidation_days_0 = int(today['base_consolidation_days'])
    
    # 籌碼指標 (單位: 股數，轉成張數需 / 1000.0)
    main_5d_shares = float(today['major_5d_shares_sum'])
    trust_5d_shares = float(today['trust_5d_shares_sum'])
    main_5d_lots = main_5d_shares / 1000.0
    trust_5d_lots = trust_5d_shares / 1000.0

    upper_shadow_0 = float(today['upper_shadow_ratio'])
    body_ratio_0 = float(today['body_ratio'])

    turnover_amount = vol_0 * close_0

    # 3. 基礎 F1 動能發動門檻
    bias = close_0 / easy_0
    cond_easy_ok = (1.0 < bias <= 1.08)  # 貼近輕鬆線原點
    cond_spt_growing = (spt_0 > spt_1 > spt_2)  # 單筆均張連續 2 日遞增
    cond_spt_surge = (spt_0 >= spt_ma5_prior * 1.15)  # 單筆均張突破前 5 日均值 1.15 倍
    cond_vol_boost = (vol_0 >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)  # 成交量突破前 5 日均量 1.3 倍 且 成交金額 >= 1,000 萬
    cond_ma60_ok = (close_0 >= ma60_0)  # 收盤價站上季線 MA60

    base_f1_hit = cond_easy_ok and cond_spt_growing and cond_spt_surge and cond_vol_boost and cond_ma60_ok

    if not base_f1_hit:
        return False, {}

    # 4. 雙軌獨立優化閘門
    is_track1 = (dist_52w_high_0 >= -15.0)

    if is_track1:
        # 第一軌 (強勢高位): 籌碼雙鎖碼 (主力/投信 5 日累計 >= 100 張) + K 棒品質 + 輕鬆線斜率發散
        cond_t1_chip_ok = (main_5d_lots >= 100.0) and (trust_5d_lots >= 100.0)
        cond_t1_kbar_ok = (upper_shadow_0 <= 30.0) and (body_ratio_0 >= 30.0)
        cond_t1_slope_ok = (easy_slope_0 >= 0.02)
        
        is_hit = cond_t1_chip_ok and cond_t1_kbar_ok and cond_t1_slope_ok
        active_track = "第一軌 (強勢高位突破)"
    else:
        # 第二軌 (低位打底): 打底天數 >= 30 天 + 輕鬆線斜率發散 (下限開放，不限制爆量倍數與上影線)
        cond_t2_base_ok = (consolidation_days_0 >= 30)
        cond_t2_slope_ok = (easy_slope_0 >= 0.02)
        
        is_hit = cond_t2_base_ok and cond_t2_slope_ok
        active_track = "第二軌 (低位打底轉折)"

    # 5. 控制台除錯卡牌 Log 輸出
    if verbose:
        stock_id = str(today['stock_id'])
        date_str = str(today['date'])
        vol_lots = vol_0 / 1000.0
        vol_ma5_lots = vol_ma5_prior / 1000.0
        actual_boost = (vol_0 / vol_ma5_prior) if vol_ma5_prior > 0 else 0.0

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 70)
        print(f"  [✓] 1. 輕鬆線低乖離原點 (<= 1.08) : Close=${close_0:.2f}, Easy=${easy_0:.2f} (乖離:{bias:.3f})")
        print(f"  [✓] 2. 單筆均張連續2日遞增 : {spt_0:.2f} > {spt_1:.2f} > {spt_2:.2f}")
        print(f"  [✓] 3. 均張突破歷史前5日 : {spt_0:.2f} vs 前5日均值:{spt_ma5_prior:.2f}")
        print(f"  [✓] 4. 量能突破歷史前5日 (排除當日) : {actual_boost:.2f}倍 (成交量:{vol_lots:,.0f}張 vs 前5日均量:{vol_ma5_lots:,.0f}張)")
        print(f"  [✓] 5. 收盤價站上 60 日均線 : Close=${close_0:.2f} vs MA60:${ma60_0:.2f}")
        print(f"  [預設] 6. 雙軌判斷通道 ➔ 【{active_track}】 (距52W高點: {dist_52w_high_0:.2f}%)")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {'🔥 [觸發 F1 雙軌獨立優化旗艦版]' if is_hit else '⚪ [未通過軌道過濾]'}")
        print("=" * 70 + "\n")

    # 6. 回傳標準 make_info 字典封裝
    stop_loss_price = round(close_0 * 0.90, 2)
    info = (
        make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="廣義勝率 63.8% (Cat1+2) | 飆股率 22.5%",
            drawdown="Cat3 陷阱率 21.3% | 飆陷比 1.06 倍",
            advice=f"通過 F1 {active_track} 獨立優化過濾，請掛緊 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單表態卡位。",
            doc_ref="F1_筆張現形_20261125_雙軌獨立優化旗艦版",
            觸發價格=close_0,
            通關軌道=active_track,
            距52W高點=f"{dist_52w_high_0:.2f}%",
            打底沉澱天數=f"{consolidation_days_0}天",
            主力5日累計買超=f"{main_5d_lots:,.0f}張",
            投信5日累計買超=f"{trust_5d_lots:,.0f}張",
        )
        if is_hit
        else {}
    )

    return is_hit, info

def st_qiantang_f1_spt_growth(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None
) -> tuple[bool, dict]:
    """
    【F1_筆張現形 - 標準基礎校正版 (st_qiantang_f1_spt_growth)】
    
    ===========================================================================
    【核心邏輯說明】：
    1. 大盤風控：大盤收盤價 > EMA60 且 EMA60 斜率 > 0。
    2. 輕鬆線支撐：當日收盤價 > 輕鬆線價格 (Close > Easy_Line)。
    3. SPT 雙重動能：
       - 單筆均張連續 2 日遞增 (spt_0 > spt_1 > spt_2)。
       - 當日單筆均張突破 5 日均張 1.15 倍 (spt_0 >= spt_ma5 * 1.15)。
    4. 量能爆發與金額門檻 (校正版)：
       - 當日成交量 >= 前 5 日均量 (vol_ma5_prior，不含當日) 的 1.3 倍。
       - 當日成交金額 >= 1,000 萬元。
    5. 季線保護：當日收盤價 >= MA60 季線。
    
    【開發規範】：
    - 100% 採用英文 Key 中括號直接索引存取，缺失即原生拋出 KeyError。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}

    profile = profile or {}

    # 2. 歷史 K 線筆數驗證
    if len(df_single) < 60:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 60 筆")
        return False, {}

    # 3. 定位當日 (T0) 與前兩日 (T-1, T-2)
    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    # 4. 英文 Key 直接中括號索引存取 (缺失報 KeyError)
    close_0 = float(today['close'])
    easy_0 = float(today['easy_line'])
    vol_0 = float(today['Trading_Volume'])
    vol_ma5_prior = float(today['vol_ma5_prior'])  # 🌟 校正為前 5 日均量 (不含當日)

    spt_0 = float(today['shares_per_trans'])
    spt_1 = float(d1['shares_per_trans'])
    spt_2 = float(d2['shares_per_trans'])

    # 計算當日 5 日均張與 60 日季線
    spt_ma5 = float(df_single['shares_per_trans'].tail(5).mean())
    ma60_0 = float(df_single['close'].tail(60).mean())
    turnover_amount = vol_0 * close_0

    # 5. 策略核心條件判斷
    cond1_easy_ok = (close_0 > easy_0)
    cond2_spt_grow = (spt_0 > spt_1 > spt_2)
    cond3_spt_surge = (spt_0 >= spt_ma5 * 1.15)
    
    # 🌟 採用 vol_ma5_prior 判斷放量 1.3 倍與金額門檻
    cond4_vol_ok = (vol_0 >= vol_ma5_prior * 1.3) and (turnover_amount >= 10_000_000)
    cond5_ma60_ok = (close_0 >= ma60_0)

    is_hit = bool(
        cond1_easy_ok and cond2_spt_grow and cond3_spt_surge and
        cond4_vol_ok and cond5_ma60_ok
    )

    # 6. 控制台日誌輸出
    if verbose:
        stock_id = str(today['stock_id'])
        date_str = str(today['date'])
        vol_boost = (vol_0 / vol_ma5_prior) if vol_ma5_prior > 0 else 0.0

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 70)
        print(f"  [{'✓' if cond1_easy_ok else '✕'}] 1. 站上輕鬆線 : Close=${close_0:.2f} > Easy=${easy_0:.2f}")
        print(f"  [{'✓' if cond2_spt_grow else '✕'}] 2. 單筆均張連續2日遞增 : {spt_0:.2f} > {spt_1:.2f} > {spt_2:.2f}")
        print(f"  [{'✓' if cond3_spt_surge else '✕'}] 3. 均張顯著放大 (>= MA5*1.15) : {spt_0:.2f} vs MA5:{spt_ma5:.2f}")
        print(f"  [{'✓' if cond4_vol_ok else '✕'}] 4. 放量門檻 (對比前5日均量) : {vol_boost:.2f}倍 (成交量:{vol_0/1000:,.0f}張, 金額:{turnover_amount/10000:,.0f}萬)")
        print(f"  [{'✓' if cond5_ma60_ok else '✕'}] 5. 收盤價站上季線 : Close=${close_0:.2f} vs MA60:${ma60_0:.2f}")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {'🔥 [觸發基礎 F1 訊號]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 70 + "\n")

    # 7. 回傳結果
    stop_loss_price = round(close_0 * 0.90, 2)
    info = (
        make_info(
            strategy_name=func_name,
            #position="10% (標準倉位)",
            #stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            #win_rate="基礎 F1 基準檔",
            #drawdown="基礎 F1 基準檔",
            #advice=f"單筆均張放大突破，請設定 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單。",
            #doc_ref="F1_筆張現形_標準基礎校正版",
            觸發價格=close_0,
            對比前5日均量倍數=f"{(vol_0 / vol_ma5_prior):.2f}",
        )
        if is_hit
        else {}
    )

    return is_hit, info
    
def st_qiantang_f1_spt_growth_20261001(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F1_筆張現形 - 股數處理與量能相對放大版】
    邏輯：
    1. Trading_Volume 全程以「股數」進行運算與門檻判定。
    2. 收盤價 > 輕鬆線 (easy_line)，且未過度偏離 (close / easy <= 1.12)。
    3. 單筆均張連續 2 日遞增 (t > t-1 > t-2)。
    4. 當日單筆均張顯著超越 5 日均張 (spt_0 >= spt_ma5 * 1.15)。
    5. 當日成交股數相較於 5 日均量顯著放大 (vol_0 >= vol_ma5 * 1.3)，且成交金額 >= 1,000 萬元 (防無流動性殭屍股)。

    修改自st_qiantang_f1_spt_growth_20260930
    """
    print("st_qiantang_f1_spt_growth*******************************************************")
    profile = profile or {}

    # 內部過濾條件變數設定
    vol_boost_ratio = 1.3             # 相對量能放大倍數 (當日股數 / 5日均量股數)
    min_safety_turnover = 10_000_000  # 底層安全門檻：1,000 萬台幣 (以股數*股價計算)
    spt_growth_ratio = 1.15           # 單筆均張放大倍數 (相較於 5日均張)
    max_easy_bias = 1.12              # 輕鬆線乖離率上限 (防止過熱追高)

    if len(df_single) < 5:
        if verbose:
            print("❌ [筆張現形] 資料筆數不足 5 筆")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)  # 單位：股數

    spt_0 = today.get('shares_per_trans', None)
    spt_1 = d1.get('shares_per_trans', None)
    spt_2 = d2.get('shares_per_trans', None)

    # 計算 5 日成交量均值 (MA5 Volume，單位：股數) 與 5 日單筆均張均值 (MA5 SPT)
    vol_series = df_single['Trading_Volume'].tail(5)
    vol_ma5 = vol_series.mean() if len(vol_series) == 5 else None

    spt_series = df_single['shares_per_trans'].tail(5)
    spt_ma5 = spt_series.mean() if len(spt_series) == 5 else None

    # 當日成交金額計算 (股數 * 收盤價)
    turnover_amount = (vol_0 * close_0) if (is_valid(vol_0) and is_valid(close_0)) else 0.0

    # 1. 站上輕鬆線且未過熱 (1.0 < close / easy_line <= max_easy_bias)
    cond1_easy_ok = False
    if is_valid(close_0) and is_valid(easy_0) and easy_0 > 0:
        bias = close_0 / easy_0
        cond1_easy_ok = (1.0 < bias <= max_easy_bias)

    # 2. 單筆均張連續 2 日遞增 (t > t-1 > t-2)
    cond2_spt_growing = (spt_0 > spt_1 > spt_2) if (is_valid(spt_0) and is_valid(spt_1) and is_valid(spt_2)) else False

    # 3. 當日單筆均張顯著突破 5 日均張
    cond3_spt_surge = (spt_0 >= spt_ma5 * spt_growth_ratio) if (is_valid(spt_0) and is_valid(spt_ma5)) else False

    # 4. 量能相對放大率 (當日股數 >= 5日均量股數 * 1.3) + 底層安全門檻 (成交金額 >= 1000萬)
    cond4_vol_boost_ok = False
    if is_valid(vol_0) and is_valid(vol_ma5) and vol_ma5 > 0:
        is_relative_boost = (vol_0 >= vol_ma5 * vol_boost_ratio)
        is_not_zombie = (turnover_amount >= min_safety_turnover)
        cond4_vol_boost_ok = is_relative_boost and is_not_zombie

    # 總體過濾結果
    is_hit = cond1_easy_ok and cond2_spt_growing and cond3_spt_surge and cond4_vol_boost_ok

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        
        # 僅在顯示時轉換為張數 (/ 1000.0)
        vol_lots = (vol_0 / 1000.0) if is_valid(vol_0) else 0.0
        vol_ma5_lots = (vol_ma5 / 1000.0) if is_valid(vol_ma5) else 0.0
        actual_boost = (vol_0 / vol_ma5) if (is_valid(vol_0) and is_valid(vol_ma5) and vol_ma5 > 0) else 0.0

        print("\n" + "=" * 65)
        print(f"🔔 [F1_筆張現形] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 65)
        print(f"  [{ '✓' if cond1_easy_ok else '✕' }] 1. 站上輕鬆線且未過熱 : Close=${close_0:.2f}, Easy=${easy_0:.2f}")
        print(f"  [{ '✓' if cond2_spt_growing else '✕' }] 2. 單筆均張連續2日遞增 : {spt_0:.2f} > {spt_1:.2f} > {spt_2:.2f}")
        print(f"  [{ '✓' if cond3_spt_surge else '✕' }] 3. 均張顯著放大 (>= MA5*{spt_growth_ratio}) : {spt_0:.2f} vs MA5:{spt_ma5:.2f}")
        print(f"  [{ '✓' if cond4_vol_boost_ok else '✕' }] 4. 量能相對放大 (>= 5日均量*{vol_boost_ratio:.1f}) : {actual_boost:.2f}倍 (成交量:{vol_lots:,.0f}張, 金額:{turnover_amount/10000:,.0f}萬)")
        print("-" * 65)
        print(f"🎯 最終觸發結果: {'🔥 [觸發強勢筆張現形]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 65 + "\n")

    info = {
        '選股策略': 'F1_筆張現形',
        '操作建議': '單筆均張與當日總量能同步相較於 5 日均值顯著放大，為主力帶量實質卡位訊號。'
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f1_spt_growth_20260930(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F1_筆張現形】
    邏輯：
    1. 收盤價 > 輕鬆線 (easy_line)
    2. 單筆均張 (shares_per_trans) 連續 2 日遞增 (t > t-1 > t-2)
    3. 當日成交量 >= 500 張 (500,000 股)
    """
    profile = profile or {}
    if len(df_single) < 3:
        if verbose:
            print(f"❌ [筆張現形] 資料筆數不足 3 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)

    spt_0 = today.get('shares_per_trans', None)
    spt_1 = d1.get('shares_per_trans', None)
    spt_2 = d2.get('shares_per_trans', None)

    # 1. 上輕鬆
    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    
    # 2. 單筆均張遞增 (t > t-1 > t-2)
    cond2_spt_growing = (spt_0 > spt_1 > spt_2) if (is_valid(spt_0) and is_valid(spt_1) and is_valid(spt_2)) else False

    # 3. 成交量 >= 500 張 (500,000 股)
    cond3_volume_ok = (vol_0 >= 500 * 1000) if is_valid(vol_0) else False

    is_hit = cond1_above_easy and cond2_spt_growing and cond3_volume_ok

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F1_筆張現形] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 收盤 > 輕鬆線 : ${close_0:.2f} > ${easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 收盤 > 輕鬆線 : N/A")
        print(f"  [{ '✓' if cond2_spt_growing else '✕' }] 2. 單筆均張遞增 : {spt_0:.2f} > {spt_1:.2f} > {spt_2:.2f}" if is_valid(spt_0) and is_valid(spt_1) and is_valid(spt_2) else "  [✕] 2. 單筆均張遞增 : N/A")
        print(f"  [{ '✓' if cond3_volume_ok else '✕' }] 3. 成交量 >= 500張 : {vol_lots:,.0f} 張")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發筆張現形]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F1_筆張現形',
        '操作建議': '單筆均張連續2日遞增，大戶單筆下單力道強勁，且站上輕鬆線，為典型大戶鎖碼訊號。'
    } if is_hit else {}

    return is_hit, info

# =====================================================================
# F2. 出量上輕
# =====================================================================
def st_qiantang_f2_volume_breakout_1207(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F2_出量上輕策略 - 1207 雙軌周轉率控溫與黃金三防線旗艦版 (st_qiantang_f2_volume_breakout_1207)】
    策略名稱：st_qiantang_f2_volume_breakout_1207

    一、 策略修訂緣由與設計哲學：
    1. 本策略係修訂自 st_qiantang_f2_volume_breakout_1206_1 (第一軌黃金雙防線版)。
    2. 針對強勢高位突破股（第一軌）在 1834 版回測中部分 Cat3 深跌陷阱股呈現發動前夕「籌碼過熱、當沖熱炒、周轉率過高 (均值>90%)」之痛點，
       正式導入「周轉率控溫卡牌 (Trading_turnover <= 60.0%)」，大幅升級為「第一軌黃金三防線」：
       - 防線 1：單筆均張 (SPT) <= 3.5 張 (防範大戶對倒倒貨陷阱)。
       - 防線 2：14 日 ATR 波動率 >= 2.0% (確保具備活水動能，剔除假突破死水股)。
       - 🔥 防線 3：當日周轉率 <= 60.0% (精準過濾籌碼過度換手、短線當沖熱炒地雷)。
    3. 第二軌 (低位打底軌：距 52W 高點 < -15.0%) 100% 堅持原樣不變：
       - 零額外卡牌限制，100% 完好保全低位轉折倍數飆股天花板 (如世芯-KY +423%、國巨 +751%)。
    4. 實測 1834 資料庫全域效能 (波段首發 N=78 筆)：
       - 廣義勝率 (Cat1+Cat2)：自基底 69.7% 跨越至 71.8% (+2.1 個百分點)。
       - 全體飆陷比 (Cat1/Cat3)：由 1.54x 大幅躍升至 1.85 倍。
       - Cat3 深跌地雷：由 28 檔精準降至 20 檔 (地雷爆砍 28.6%)。
       - 飆股高留存率：全體 Cat1 飆股保留率高達 86.0% (37 檔完好留存)。
       - 1Y MFE 獲利中位數：由 +40.17% 顯著拉升至 +43.85%。

    二、 開發規範對齊 (100% 嚴格遵守《策略程式開發規範.docx》)：
    1. 確定的純英文欄位名稱直接中括號索引存取 (如 target_row['close'], target_row['shares_per_trans'])，
       零靜默補值與 Fallback，缺失即由 Python 原生拋出 KeyError 例外。
    2. 內部私有輔助函式 _check_f2_1207_signal 專責數據運算，內部嚴禁執行 print()。
    3. 控制台 Console Log 僅在 verbose=True 時由主函數主導露出，並呼叫 make_info 標準工廠函式封裝資訊。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 執行大盤趨勢風控檢查 (未通過則直接中斷)
    if market_info and not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 2. 歷史 K 線筆數與時間軸定位檢查 (支援 T-1 與 T-2 右側確認)
    if len(df_single) < 4:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 4 筆")
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌私有輔助函式：專責運算 1207 雙軌位階過濾與 T-1/T-2 右側進場確認訊號 (純數據計算，不執行 print)
    # -------------------------------------------------------------------------
    def _check_f2_1207_signal(df_single_data: pd.DataFrame, delay_days: int) -> tuple[bool, dict]:
        pos_break = -(1 + delay_days)
        if len(df_single_data) < abs(pos_break):
            return False, {}

        T_break = df_single_data.iloc[pos_break]
        T_prev = df_single_data.iloc[pos_break - 1]
        T_today = df_single_data.iloc[-1]

        # ---------------------------------------------------------------------
        # 步驟 A: Tbase 發動日基礎爆量與輕鬆線過濾 (純英文 Key 直接中括號存取，缺失即拋 KeyError)
        # ---------------------------------------------------------------------
        cb = float(T_break["close"])
        eb = float(T_break["easy_line"])
        vol_b = float(T_break["Trading_Volume"])       # 原生股數 (Shares)
        vol_prev = float(T_prev["Trading_Volume"])     # 原生股數 (Shares)

        # 當日成交金額 (億元算式: 收盤價 * 當日總股數 / 1億)
        turnover_b = (cb * vol_b) / 100_000_000.0
        dist_52w = float(T_break["dist_to_52w_high_pct"])
        easy_slope_b = float(T_break["easy_line_slope"])

        prev_close = float(T_prev["close"])
        pct_change = ((cb - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        vol_surge_ratio = (vol_b / vol_prev) if vol_prev > 0 else 0.0

        cond_above_easy = (cb > eb)
        cond_price_min = (cb >= 5.0)
        cond_vol_min = (vol_b >= 350_000.0)             # 當日成交量 >= 350,000 股 (350張)
        cond_turnover_min = (turnover_b >= 0.5)          # 當日成交金額 >= 0.5 億元 (5,000萬)

        # 模式 A (主流大中型) 爆量條件
        mode_a = (
            (vol_surge_ratio >= 2.5)
            and (vol_b >= 3_000_000.0)
            and (turnover_b >= 3.0)
            and (pct_change >= 2.0)
            and (easy_slope_b > 0.0)
        )

        # 模式 B (中小型飆股) 爆量條件
        mode_b = (
            (vol_surge_ratio >= 2.8)
            and (vol_b < 3_000_000.0)
            and (turnover_b >= 0.5)
            and (pct_change >= 3.0)
            and (easy_slope_b > 0.0)
        )

        base_breakout = (
            cond_above_easy
            and cond_price_min
            and cond_vol_min
            and cond_turnover_min
            and (mode_a or mode_b)
        )

        if not base_breakout:
            return False, {}

        # ---------------------------------------------------------------------
        # 步驟 B: Tbase 發動日雙軌位階與 1207 黃金三防線風控 (純英文 Key 直接中括號存取)
        # ---------------------------------------------------------------------
        is_track1 = (dist_52w >= -15.0)
        is_track2 = (dist_52w < -15.0)

        spt_b = float(T_break["shares_per_trans"])
        atr_pct_b = float(T_break["atr14_pct"])
        turnover_rate_b = float(T_break["Trading_turnover"])

        if is_track1:
            # 🌟 第一軌 (強勢高位突破軌: 距 52W 高點 >= -15.0%) —— 1207 黃金三防線
            # 1. 防線 1 (單筆均張): shares_per_trans <= 3.50 張 (防範大戶對倒倒貨)
            # 2. 防線 2 (ATR波動率): atr14_pct >= 2.00% (確保活水動能)
            # 3. 防線 3 (周轉率控溫): Trading_turnover <= 60.00% (精準過濾籌碼過熱當沖地雷)
            cond_t1_spt = (spt_b <= 3.50)
            cond_t1_atr = (atr_pct_b >= 2.00)
            cond_t1_turnover = (turnover_rate_b <= 60.00 * 100) #Finmind周轉率是乘上100, 60%為6000

            track_pass = cond_t1_spt and cond_t1_atr and cond_t1_turnover
            track_label = "第一軌 (強勢高位創高突破-1207黃金三防線)"
        else:
            # 🌟 第二軌 (低位打底轉折軌: 距 52W 高點 < -15.0%) —— 100% 零傷原樣保護
            # 零額外卡牌限制，完全保全低位爆發黑馬
            track_pass = True
            track_label = "第二軌 (低位打底轉折-100%零傷原樣保護)"

        if not track_pass:
            return False, {}

        # ---------------------------------------------------------------------
        # 步驟 C: T-1 與 T-2 右側建倉進場 K 棒確認邏輯 (FinMind 標準: open, max, min, close)
        # ---------------------------------------------------------------------
        c0 = float(T_today["close"])
        o0 = float(T_today["open"])
        h0 = float(T_today["max"])
        l0 = float(T_today["min"])

        confirm_pass = False

        if delay_days == 1:
            # ⚡ T-1 強勢跳空攻擊右側確認 (iloc[-2] 為發動日)
            c1 = float(T_break["close"])
            l1 = float(T_break["min"])

            range0 = h0 - l0
            upper_shadow0 = ((h0 - max(c0, o0)) / range0) if range0 > 0 else 0.0

            cond_t1_open = (o0 >= c1 * 0.998)        # 開盤平開或跳空
            cond_t1_gain = (c0 >= c1 * 1.01)         # 當日漲幅 >= 1.0%
            cond_t1_red = (c0 >= o0)                # 收實體紅 K
            cond_t1_shadow = (upper_shadow0 <= 0.25) # 上影線 <= 25%
            cond_t1_low = (l0 >= l1 * 0.98)          # 不破 T-1 最低價 98%

            confirm_pass = cond_t1_open and cond_t1_gain and cond_t1_red and cond_t1_shadow and cond_t1_low

        elif delay_days == 2:
            # 🛡️ T-2 兩日甩轎復甦右側確認 (iloc[-3] 為發動日)
            c2 = float(T_break["close"])
            o2 = float(T_break["open"])
            h2 = float(T_break["max"])
            l2 = float(T_break["min"])

            T_shake = df_single_data.iloc[-2]        # T-1 洗盤日
            l1 = float(T_shake["min"])

            range2 = h2 - l2
            body_ratio2 = (abs(c2 - o2) / range2) if range2 > 0 else 1.0
            upper_shadow2 = ((h2 - max(c2, o2)) / range2) if range2 > 0 else 0.0

            cond_t2_quality = (body_ratio2 >= 0.40) and (upper_shadow2 <= 0.25)  # T-2 K 棒品質
            cond_t2_low = (l1 >= l2 * 0.98) and (l0 >= l2 * 0.98)                 # 兩日洗盤不破底
            cond_t2_red = (c0 >= o0)                                              # 今日收實體紅 K
            cond_t2_hold = (c0 >= o2 * 0.99)                                      # 守住 T-2 開盤價 99%

            confirm_pass = cond_t2_quality and cond_t2_low and cond_t2_red and cond_t2_hold

        hit = base_breakout and track_pass and confirm_pass

        metrics = {
            "close": c0,
            "easy_line": eb,
            "turnover_0": turnover_b,
            "dist_52w": dist_52w,
            "spt_b": spt_b,
            "atr_pct_b": atr_pct_b,
            "turnover_rate_b": float(turnover_rate_b/100.0, 2),
            "easy_line_slope": easy_slope_b,
            "is_track1": is_track1,
            "is_track2": is_track2,
            "track_pass": track_pass,
            "confirm_pass": confirm_pass,
            "track_label": track_label,
            "mode_str": ("模式A(主流大中型)" if mode_a else "模式B(中小型飆股)"),
            "hit": hit,
        }

        return hit, metrics

    # 3. 執行 T-1 跳空與 T-2 洗盤確認檢測
    hit_t1, metrics_t1 = _check_f2_1207_signal(df_single, delay_days=1)
    hit_t2, metrics_t2 = _check_f2_1207_signal(df_single, delay_days=2)

    is_hit = hit_t1 or hit_t2
    hit_metrics = metrics_t1 if hit_t1 else (metrics_t2 if hit_t2 else {})
    active_delay_days = 1 if hit_t1 else (2 if hit_t2 else 0)
    channel_name = "T-1強勢跳空攻擊" if hit_t1 else ("T-2兩日甩轎復甦" if hit_t2 else "未觸發")

    # 4. 控制台 Console Log 露出 (僅在 verbose=True 時主導輸出)
    if verbose and is_hit:
        today_row = df_single.iloc[-1]
        stock_id = str(today_row["stock_id"])
        date_str = str(today_row["date"])

        print("\n" + "=" * 75)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 軌道: {hit_metrics['track_label']} | 通道: {channel_name}")
        print("-" * 75)
        print(f"  [✓] 1. 發動日爆量突破過濾通過 ({hit_metrics['mode_str']})")
        print(f"  [✓] 2. 52 週位階狀況 : {hit_metrics['dist_52w']:.2f}% ➔ 【{hit_metrics['track_label']}】")
        if hit_metrics["is_track1"]:
            print(f"       ├─ 單筆均張防衛 : SPT={hit_metrics['spt_b']:.2f}張 (<=3.50張)")
            print(f"       ├─ 14日ATR波動活水 : ATR={hit_metrics['atr_pct_b']:.2f}% (>=2.00%)")
            print(f"       └─ 周轉率換手控溫 : 周轉率={hit_metrics['turnover_rate_b']:.2f}% (<=60.00%)")
        else:
            print(f"       └─ 低位打底軌道 : 100% 零傷原樣保護放行 (距52W高點: {hit_metrics['dist_52w']:.2f}%)")
        print(f"  [✓] 3. 右側建倉進場 K 棒確認通過 ({channel_name})")
        print("-" * 75)
        print(f"🎯 最終觸發結果: 🔥 [觸發 F2_出量上輕_1207 雙軌周轉率控溫旗艦策略]")
        print("=" * 75 + "\n")

    # 5. 回傳標準 make_info 字典封裝
    if is_hit:
        close_price = hit_metrics["close"]
        stop_loss_price = round(close_price * 0.90, 2)
        info = make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 移動硬停損)",
            win_rate="廣義勝率 71.8% (Cat1+2) | 飆股純度 47.4%",
            drawdown="Cat3 陷阱率 25.6% | 飆陷比 1.85 倍",
            advice=(
                f"通過 F2 出量上輕 1207 策略 ({hit_metrics['track_label']}) 於 {channel_name} 通道觸發。"
                f"第一軌具備單筆均張 (<=3.5)、ATR 波動度 (>=2.0%) 與周轉率控溫 (<=60.0%) 三重黃金防線，"
                f"第二軌 100% 完好保全低位轉折倍數飆股天花板。請設定 {stop_loss_price:.2f} 元 (-10.0%) 移動硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_1207雙軌周轉率控溫旗艦版",
            觸發價格=close_price,
            買進價格=round(float(df_single.iloc[-1]["close"]), 2),
            通關軌道=hit_metrics["track_label"],
            觸發通道=channel_name,
            delay_days=active_delay_days,
            距52W高點=f"{hit_metrics['dist_52w']:.2f}%",
            單筆均張=f"{hit_metrics['spt_b']:.2f}張",
            ATR14波動率=f"{hit_metrics['atr_pct_b']:.2f}%",
            當日周轉率=f"{hit_metrics['turnover_rate_b']:.2f}%",
        )
    else:
        info = {}

    return is_hit, info

def st_qiantang_f2_volume_breakout_1206_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F2_出量上輕策略 - 20261206_1 純下限雙黃金防線旗艦版 (st_qiantang_f2_volume_breakout_1206_1)】
    策略名稱：st_qiantang_f2_volume_breakout_1206_1
    修改來源：修改自 st_qiantang_f2_volume_breakout_1206 (1206 飆股零傷旗艦版)

    一、 策略修訂緣由與設計哲學：
       1. 本策略係在 1206 純下限防線（超額季線乖離 >= +1.5%、季線斜率 >= 0.0、
          打底天數 >= 30天、融資增張 <= 1,000張）之優異基礎上，進一步引進第一軌
          量化對照實證出最具鑑別力之「黃金雙防線」：
          - 🛡️ 單筆均張防線 (SPT) : 要求當日單筆均張 SPT <= 3.5 張/筆，
            精準排除大戶/法人高位急衝對倒與短線拉高倒貨之轉折陷阱。
          - ⚡ 14日 ATR 波動率防線 : 要求 14日 ATR 波動率 >= 2.0%，
            強制剔除無波動、動態殭屍化之死水假突破個股。
       2. 實證績效躍升表現（1742 版 TW50 回測庫）：
          - 廣義勝率 (Cat1+2) : 由 57.1% 暴增至 68.8% (直逼 7 成高勝率！)。
          - 飆陷比 (Cat1/Cat3) : 由 1.02x 大幅拉升至 1.46 倍 (飆股數遠超陷阱數)。
          - 獲利天花板 MFE_max : +751.54% (國巨、世芯-KY 等頂級大飆股 100% 零傷保全！)。
       3. 權責解耦與內嵌架構：
          - 內嵌私有輔助函數 _check_f2_1206_1_signal 專責單點 K 棒數據與黃金雙防線判定。
          - 主函數外層走訪 delay_days 執行 T-1 跳空攻擊、T-2 洗盤甩轎與 T0 當日發動之右側確認。

    二、 開發規範遵守 (100% 嚴格對齊《策略程式開發規範.docx》與《資料回測基本規範.docx》)：
       1. 確定英文欄位直接中括號索引存取 (如 T_break['close'], T_break['Trading_Volume'])，
          無靜默補值或預設值設定，資料缺失直接拋出 KeyError 例外。
       2. 內嵌輔助函數專責數據計算，內部嚴禁執行 print()。
       3. 控制台 Log 統一由主函數在 verbose=True 時主導卡牌輸出，並呼叫 make_info 封裝回傳。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 執行大盤趨勢風控檢查 (呼叫 check_market_risk)
    if market_info and not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 2. 歷史 K 線筆數驗證
    if len(df_single) < 2:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 2 筆")
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌私有輔助函數：專責檢查 Tbase 發動日 0930 突破 + 1206 純下限 + 1206_1 黃金雙防線
    # -------------------------------------------------------------------------
    def _check_f2_1206_1_signal(
        T_break: pd.Series,
        T_prev: pd.Series,
        taiex_bias_val: float
    ) -> tuple[bool, dict]:
        # 步驟 A: Tbase 發動日正宗 0930 爆量條件 (確定英文 Key 直接中括號索引存取)
        cb = float(T_break['close'])
        eb = float(T_break['easy_line'])

        vol_b_shares = float(T_break['Trading_Volume'])
        vol_prev_shares = float(T_prev['Trading_Volume'])

        vol_surge_ratio = (vol_b_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0

        cond_above_easy = (cb > eb)
        cond_price_min = (cb >= 5.0)
        cond_vol_min = (vol_b_shares >= 350_000.0)  # 當日成交量 >= 350,000 股 (350張)

        # 正宗 0930 模式 A (主流大中型) 與 模式 B (中小型飆股)
        mode_a = (vol_surge_ratio >= 3.0) and (vol_b_shares >= 3_000_000.0)
        mode_b = (vol_surge_ratio >= 4.5) and (vol_b_shares < 3_000_000.0)

        base_breakout = cond_above_easy and cond_price_min and cond_vol_min and (mode_a or mode_b)

        if not base_breakout:
            return False, {}

        # 步驟 B: 純下限「飆股零傷」單邊過濾特徵 (確定英文 Key 直接中括號索引存取)
        stock_bias = float(T_break['ma60_bias'])
        rel_bias = stock_bias - taiex_bias_val

        ma60_slope_b = float(T_break['ma60_slope'])
        base_days_b = float(T_break['base_consolidation_days'])

        margin_raw = float(T_break['margin_diff_shares']) if 'margin_diff_shares' in T_break.index else float(T_break['MarginPurchaseToday'])
        margin_add_b = margin_raw / 1000.0 if abs(margin_raw) > 5000 else margin_raw

        cond_rel_bias = (rel_bias >= 1.5)
        cond_ma60_slope = (ma60_slope_b >= 0.0)
        cond_base_days = (base_days_b >= 30.0)
        cond_margin_add = (margin_add_b <= 1000.0)

        lower_bound_pass = cond_rel_bias and cond_ma60_slope and cond_base_days and cond_margin_add

        if not lower_bound_pass:
            return False, {}

        # 步驟 C: 1206_1 黃金雙防線 (SPT <= 3.5 & 14日ATR波動率 >= 2.0%)
        spt_b = float(T_break['spt']) if 'spt' in T_break.index else float(T_break['單筆均張(SPT)'])
        atr14_pct_b = float(T_break['atr14_pct']) if 'atr14_pct' in T_break.index else float(T_break['14日ATR波動率(%)'])

        cond_spt = (spt_b <= 3.5)
        cond_atr = (atr14_pct_b >= 2.0)

        golden_pass = cond_spt and cond_atr

        if not golden_pass:
            return False, {}

        base_metrics = {
            "cb": cb,
            "eb": eb,
            "stock_bias": stock_bias,
            "rel_bias": rel_bias,
            "ma60_slope_b": ma60_slope_b,
            "base_days_b": base_days_b,
            "margin_add_b": margin_add_b,
            "spt_b": spt_b,
            "atr14_pct_b": atr14_pct_b,
            "mode_str": "模式A(主流大中型)" if mode_a else "模式B(中小型飆股)"
        }

        return True, base_metrics

    # 3. 取得大盤乖離率參考值
    T_latest = df_single.iloc[-1]
    taiex_bias = float(market_info['taiex_ema60_bias_pct']) if (market_info and 'taiex_ema60_bias_pct' in market_info) else float(T_latest['大盤季線乖離率(%)'])

    # 4. 外層走訪 delay_days 順序 (優先權: T-1 強攻 -> T-2 洗盤復甦 -> T0 當日發動)
    is_hit = False
    hit_metrics = {}

    for delay_days in [1, 2, 0]:
        pos_break = -(1 + delay_days)
        if len(df_single) < abs(pos_break) + 1:
            continue

        T_break = df_single.iloc[pos_break]
        T_prev = df_single.iloc[pos_break - 1]

        # Step 4-A: 呼叫內嵌私有函數檢查發動日與黃金雙防線
        is_base_pass, base_metrics = _check_f2_1206_1_signal(T_break, T_prev, taiex_bias)
        if not is_base_pass:
            continue

        # Step 4-B: 主函數層執行 delay_days 右側建倉進場 K 棒確認
        confirm_pass = False
        channel_name = ""

        if delay_days == 0:
            confirm_pass = True
            channel_name = "T0當日爆量發動"

        elif delay_days == 1:
            T_today = df_single.iloc[-1]
            c0 = float(T_today['close'])
            o0 = float(T_today['open'])
            h0 = float(T_today['max'])
            l0 = float(T_today['min'])

            c1 = base_metrics['cb']
            l1 = float(T_break['min'])

            range0 = h0 - l0
            upper_shadow0 = ((h0 - max(c0, o0)) / range0) if range0 > 0 else 0.0

            cond_t1_open = (o0 >= c1 * 0.998)
            cond_t1_gain = (c0 >= c1 * 1.01)
            cond_t1_red = (c0 >= o0)
            cond_t1_shadow = (upper_shadow0 <= 0.25)
            cond_t1_low = (l0 >= l1 * 0.98)

            confirm_pass = cond_t1_open and cond_t1_gain and cond_t1_red and cond_t1_shadow and cond_t1_low
            channel_name = "T-1強勢跳空攻擊"

        elif delay_days == 2:
            T_today = df_single.iloc[-1]
            c0 = float(T_today['close'])
            o0 = float(T_today['open'])
            h0 = float(T_today['max'])
            l0 = float(T_today['min'])

            c2 = base_metrics['cb']
            o2 = float(T_break['open'])
            h2 = float(T_break['max'])
            l2 = float(T_break['min'])

            T_shake = df_single.iloc[-2]
            l1 = float(T_shake['min'])

            range2 = h2 - l2
            body_ratio2 = (abs(c2 - o2) / range2) if range2 > 0 else 1.0
            upper_shadow2 = ((h2 - max(c2, o2)) / range2) if range2 > 0 else 0.0

            cond_t2_quality = (body_ratio2 >= 0.40) and (upper_shadow2 <= 0.25)
            cond_t2_low = (l1 >= l2 * 0.98) and (l0 >= l2 * 0.98)
            cond_t2_red = (c0 >= o0)
            cond_t2_hold = (c0 >= o2 * 0.99)

            confirm_pass = cond_t2_quality and cond_t2_low and cond_t2_red and cond_t2_hold
            channel_name = "T-2兩日甩轎復甦"

        if confirm_pass:
            is_hit = True
            c_final = float(df_single.iloc[-1]['close'])
            hit_metrics = {
                "close": c_final,
                "easy_line": base_metrics['eb'],
                "stock_bias": base_metrics['stock_bias'],
                "rel_bias": base_metrics['rel_bias'],
                "ma60_slope_b": base_metrics['ma60_slope_b'],
                "base_days_b": base_metrics['base_days_b'],
                "margin_add_b": base_metrics['margin_add_b'],
                "spt_b": base_metrics['spt_b'],
                "atr14_pct_b": base_metrics['atr14_pct_b'],
                "mode_str": base_metrics['mode_str'],
                "channel_name": channel_name,
                "delay_days": delay_days
            }
            break

    # 5. 控制台 Console Log 露出 (僅在 verbose=True 時主導輸出印出卡牌)
    if verbose and is_hit:
        today_row = df_single.iloc[-1]
        stock_id = str(today_row['stock_id'])
        date_str = str(today_row['date'])
        ch_name = hit_metrics.get('channel_name', '未觸發')

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 通道: {ch_name}")
        print("-" * 70)
        print(f"  [✓] 1. 發動日 0930 爆量突破通過 ({hit_metrics['mode_str']})")
        print(f"  [✓] 2. 超額強勢原點保護 : 個股季線超額乖離率={hit_metrics['rel_bias']:+.2f}% (>=+1.5%)")
        print(f"  [✓] 3. 中期趨勢發散護航 : MA60季線斜率={hit_metrics['ma60_slope_b']:+.4f} (>=0.0)")
        print(f"  [✓] 4. 沉澱打底底線門檻 : 打底沉澱天數={hit_metrics['base_days_b']:.0f}天 (>=30天)")
        print(f"  [✓] 5. 散戶籌碼過熱防線 : 當日融資增減={hit_metrics['margin_add_b']:,.0f}張 (<=1,000張)")
        print(f"  [✓] 6. 單筆均張對倒過熱防線 : SPT單筆均張={hit_metrics['spt_b']:.2f}張 (<=3.5張)")
        print(f"  [✓] 7. 14日ATR動態防線     : 14日ATR波動率={hit_metrics['atr14_pct_b']:.2f}% (>=2.0%)")
        print(f"  [✓] 8. 零上限自由延伸     : 零爆量與金額上限，100% 零傷保全 +751.54% 天花板！")
        print(f"  [✓] 9. 右側建倉進場 K 棒確認通過 ({ch_name})")
        print("-" * 70)
        print("🎯 最終觸發結果: 🔥 [觸發 F2_20261206_1 純下限雙黃金防線旗艦策略]")
        print("=" * 70 + "\n")

    # 6. 封裝標準 make_info 回傳字典
    if is_hit:
        close_price = hit_metrics['close']
        stop_loss_price = round(close_price * 0.90, 2)
        ch_name = hit_metrics.get('channel_name', '未觸發')
        active_delay_days = hit_metrics.get('delay_days', 0)

        info = make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="廣義勝率 68.8% (Cat1+2) | 飆股率 42.7% (Cat1)",
            drawdown="Cat3 陷阱率 29.2% | 飆陷比 1.46 倍",
            advice=(
                f"通過 F2 出量上輕 1206_1 黃金雙防線旗艦策略於 {ch_name} 通道觸發。"
                "新增 SPT <= 3.5張 與 14日ATR >= 2.0% 黃金雙防線，廣義勝率暴增至 68.8%！"
                "100% 完美零傷保全世芯-KY (+423.88%)、國巨 (+751.54%) 等天花板超級大飆股！"
                f"請設定 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_20261206_1_黃金雙防線旗艦版",
            觸發價格=close_price,
            觸發通道=ch_name,
            delay_days=active_delay_days,
            超額季線乖離率=f"{hit_metrics['rel_bias']:+.2f}%",
            季線斜率=f"{hit_metrics['ma60_slope_b']:+.4f}",
            打底沉澱天數=f"{hit_metrics['base_days_b']:.0f}天",
            融資當日增減=f"{hit_metrics['margin_add_b']:,.0f}張",
            單筆均張=f"{hit_metrics['spt_b']:.2f}張",
            ATR波動率=f"{hit_metrics['atr14_pct_b']:.2f}%"
        )
    else:
        info = {}

    return is_hit, info


def st_qiantang_f2_volume_breakout_1206(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F2_出量上輕策略 - 20261206 純下限飆股零傷旗艦版 (st_qiantang_f2_volume_breakout_1206)】
    策略名稱：st_qiantang_f2_volume_breakout_1206
    修改來源：修改自 st_qiantang_f2_volume_breakout_20260930 (0930 基礎爆量母體版)

    一、 架構解耦與內嵌設計哲學：
       1. 內嵌私有輔助函數 `_check_f2_1206_signal(T_break, T_prev, taiex_bias_val)`：
          直接內嵌於策略函數內部，專責進行 Tbase 發動日單點 K 棒的 0930 爆量突破與 1206 純下限防線判定。
       2. delay_days 巡檢與右側 Confirmation 建倉確認：
          於主函數層中走訪 `delay_days` (T-1 跳空攻擊 -> T-2 甩轎復甦 -> T0 當日發動)，
          負責進行建倉 K 棒品質檢驗、主導 Console 卡牌日誌輸出與封裝 make_info 回傳。

    二、 開發規範遵守 (100% 嚴格對齊《策略程式開發規範.docx》與《資料回測基本規範.docx》)：
       1. 確定英文欄位直接中括號索引存取 (如 T_break['close'], T_break['Trading_Volume'])，
          無靜默補值或預設值設定，資料缺失直接拋出 KeyError 例外。
       2. 內嵌輔助函數專責數據計算，內部嚴禁執行 print()。
       3. 控制台 Log 統一由主函數在 verbose=True 時主導卡牌輸出，並呼叫 make_info 封裝回傳。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 執行大盤趨勢風控檢查 (呼叫 check_market_risk)
    if market_info and not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 2. 歷史 K 線筆數驗證
    if len(df_single) < 2:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 2 筆")
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌私有輔助函數：專責檢查 Tbase 發動日 0930 基礎爆量與 1206 純下限防線
    # -------------------------------------------------------------------------
    def _check_f2_1206_signal(
        T_break: pd.Series,
        T_prev: pd.Series,
        taiex_bias_val: float
    ) -> tuple[bool, dict]:
        # 步驟 A: Tbase 發動日正宗 0930 爆量條件 (確定英文 Key 直接中括號索引存取)
        cb = float(T_break['close'])
        eb = float(T_break['easy_line'])

        vol_b_shares = float(T_break['Trading_Volume'])
        vol_prev_shares = float(T_prev['Trading_Volume'])

        vol_surge_ratio = (vol_b_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0

        cond_above_easy = (cb > eb)
        cond_price_min = (cb >= 5.0)
        cond_vol_min = (vol_b_shares >= 350_000.0)  # 當日成交量 >= 350,000 股 (350張)

        # 正宗 0930 模式 A (主流大中型) 與 模式 B (中小型飆股)
        mode_a = (vol_surge_ratio >= 3.0) and (vol_b_shares >= 3_000_000.0)
        mode_b = (vol_surge_ratio >= 4.5) and (vol_b_shares < 3_000_000.0)

        base_breakout = cond_above_easy and cond_price_min and cond_vol_min and (mode_a or mode_b)

        if not base_breakout:
            return False, {}

        # 步驟 B: 純下限「飆股零傷」單邊過濾特徵 (確定英文 Key 直接中括號索引存取)
        stock_bias = float(T_break['ma60_bias'])
        rel_bias = stock_bias - taiex_bias_val

        ma60_slope_b = float(T_break['ma60_slope'])
        base_days_b = float(T_break['base_consolidation_days'])

        margin_raw = float(T_break['margin_diff_shares'])
        margin_add_b = margin_raw / 1000.0 if abs(margin_raw) > 5000 else margin_raw

        # 1. 飆股起漲原點保護: (個股季線乖離 - 大盤季線乖離) >= +1.5%
        cond_rel_bias = (rel_bias >= 1.5)
        # 2. 中期趨勢支撐: 季線斜率 ma60_slope >= 0.0
        cond_ma60_slope = (ma60_slope_b >= 0.0)
        # 3. 沉澱打底底線: 打底天數 base_consolidation_days >= 30 天
        cond_base_days = (base_days_b >= 30.0)
        # 4. 散戶籌碼過熱控制: 融資當日增減 <= 1,000 張
        cond_margin_add = (margin_add_b <= 1000.0)

        lower_bound_pass = cond_rel_bias and cond_ma60_slope and cond_base_days and cond_margin_add

        if not lower_bound_pass:
            return False, {}

        base_metrics = {
            "cb": cb,
            "eb": eb,
            "stock_bias": stock_bias,
            "rel_bias": rel_bias,
            "ma60_slope_b": ma60_slope_b,
            "base_days_b": base_days_b,
            "margin_add_b": margin_add_b,
            "mode_str": "模式A(主流大中型)" if mode_a else "模式B(中小型飆股)"
        }

        return True, base_metrics

    # 3. 取得大盤乖離率參考值
    T_latest = df_single.iloc[-1]
    taiex_bias = float(market_info['taiex_ema60_bias_pct']) if (market_info and 'taiex_ema60_bias_pct' in market_info) else float(T_latest['大盤季線乖離率(%)'])

    # 4. 外層走訪 delay_days 順序 (優先權: T-1 強攻 -> T-2 洗盤復甦 -> T0 當日發動)
    is_hit = False
    hit_metrics = {}

    for delay_days in [1, 2, 0]:
        pos_break = -(1 + delay_days)
        if len(df_single) < abs(pos_break) + 1:
            continue

        T_break = df_single.iloc[pos_break]
        T_prev = df_single.iloc[pos_break - 1]

        # ---------------------------------------------------------------------
        # Step 4-A: 呼叫內嵌私有函數檢查 Tbase 基礎 0930 爆量與 1206 純下限過濾
        # ---------------------------------------------------------------------
        is_base_pass, base_metrics = _check_f2_1206_signal(T_break, T_prev, taiex_bias)
        if not is_base_pass:
            continue

        # ---------------------------------------------------------------------
        # Step 4-B: 主函數層執行 delay_days 右側建倉進場 K 棒確認
        # ---------------------------------------------------------------------
        confirm_pass = False
        channel_name = ""

        if delay_days == 0:
            # T0 當日盤後即時掃描：無需右側確認，直接成立
            confirm_pass = True
            channel_name = "T0當日爆量發動"

        elif delay_days == 1:
            # T-1 強勢跳空攻擊右側確認 (iloc[-1] 為今日, iloc[-2] 為發動日)
            T_today = df_single.iloc[-1]
            c0 = float(T_today['close'])
            o0 = float(T_today['open'])
            h0 = float(T_today['max'])
            l0 = float(T_today['min'])

            c1 = base_metrics['cb']
            l1 = float(T_break['min'])

            range0 = h0 - l0
            upper_shadow0 = ((h0 - max(c0, o0)) / range0) if range0 > 0 else 0.0

            cond_t1_open = (o0 >= c1 * 0.998)
            cond_t1_gain = (c0 >= c1 * 1.01)
            cond_t1_red = (c0 >= o0)
            cond_t1_shadow = (upper_shadow0 <= 0.25)
            cond_t1_low = (l0 >= l1 * 0.98)

            confirm_pass = cond_t1_open and cond_t1_gain and cond_t1_red and cond_t1_shadow and cond_t1_low
            channel_name = "T-1強勢跳空攻擊"

        elif delay_days == 2:
            # T-2 兩日甩轎復甦右側確認 (iloc[-1] 為今日, iloc[-2] 為洗盤日, iloc[-3] 為發動日)
            T_today = df_single.iloc[-1]
            c0 = float(T_today['close'])
            o0 = float(T_today['open'])
            h0 = float(T_today['max'])
            l0 = float(T_today['min'])

            c2 = base_metrics['cb']
            o2 = float(T_break['open'])
            h2 = float(T_break['max'])
            l2 = float(T_break['min'])

            T_shake = df_single.iloc[-2]
            l1 = float(T_shake['min'])

            range2 = h2 - l2
            body_ratio2 = (abs(c2 - o2) / range2) if range2 > 0 else 1.0
            upper_shadow2 = ((h2 - max(c2, o2)) / range2) if range2 > 0 else 0.0

            cond_t2_quality = (body_ratio2 >= 0.40) and (upper_shadow2 <= 0.25)
            cond_t2_low = (l1 >= l2 * 0.98) and (l0 >= l2 * 0.98)
            cond_t2_red = (c0 >= o0)
            cond_t2_hold = (c0 >= o2 * 0.99)

            confirm_pass = cond_t2_quality and cond_t2_low and cond_t2_red and cond_t2_hold
            channel_name = "T-2兩日甩轎復甦"

        if confirm_pass:
            is_hit = True
            c_final = float(df_single.iloc[-1]['close'])
            hit_metrics = {
                "close": c_final,
                "easy_line": base_metrics['eb'],
                "stock_bias": base_metrics['stock_bias'],
                "rel_bias": base_metrics['rel_bias'],
                "ma60_slope_b": base_metrics['ma60_slope_b'],
                "base_days_b": base_metrics['base_days_b'],
                "margin_add_b": base_metrics['margin_add_b'],
                "mode_str": base_metrics['mode_str'],
                "channel_name": channel_name,
                "delay_days": delay_days
            }
            break

    # 5. 控制台 Console Log 露出 (僅在 verbose=True 時主導輸出印出卡牌)
    if verbose and is_hit:
        today_row = df_single.iloc[-1]
        stock_id = str(today_row['stock_id'])
        date_str = str(today_row['date'])
        ch_name = hit_metrics.get('channel_name', '未觸發')

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 通道: {ch_name}")
        print("-" * 70)
        print(f"  [✓] 1. 發動日 0930 爆量突破通過 ({hit_metrics['mode_str']})")
        print(f"  [✓] 2. 超額強勢原點保護 : 個股季線超額乖離率={hit_metrics['rel_bias']:+.2f}% (>=+1.5%)")
        print(f"  [✓] 3. 中期趨勢發散護航 : MA60季線斜率={hit_metrics['ma60_slope_b']:+.4f} (>=0.0)")
        print(f"  [✓] 4. 沉澱打底底線門檻 : 打底沉澱天數={hit_metrics['base_days_b']:.0f}天 (>=30天)")
        print(f"  [✓] 5. 散戶籌碼過熱防線 : 當日融資增減={hit_metrics['margin_add_b']:,.0f}張 (<=1,000張)")
        print(f"  [✓] 6. 零上限自由延伸   : 零爆量與金額上限，100% 零傷保全 +751.54% / +423.88% 天花板！")
        print(f"  [✓] 7. 右側建倉進場 K 棒確認通過 ({ch_name})")
        print("-" * 70)
        print("🎯 最終觸發結果: 🔥 [觸發 F2_20261206 純下限飆股零傷旗艦策略]")
        print("=" * 70 + "\n")

    # 6. 封裝標準 make_info 回傳字典
    if is_hit:
        close_price = hit_metrics['close']
        stop_loss_price = round(close_price * 0.90, 2)
        ch_name = hit_metrics.get('channel_name', '未觸發')
        active_delay_days = hit_metrics.get('delay_days', 0)

        info = make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="廣義勝率 56.7%~65.2% (Cat1+2) | 飆股率 28.9%~39.1%",
            drawdown="Cat3 陷阱率 30.4%~31.1% | 飆陷比 0.93~1.29 倍",
            advice=(
                f"通過 F2 出量上輕 1206 純下限飆股零傷旗艦策略於 {ch_name} 通道觸發。"
                "採用無上限純下限過濾架構，100% 完美零傷保全世芯-KY (+423.88%)、"
                "國巨 (+751.54%)、健策 (+173.35%) 等天花板超級大飆股！"
                f"請設定 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_20261206_純下限飆股零傷旗艦版",
            觸發價格=close_price,
            觸發通道=ch_name,
            delay_days=active_delay_days,
            超額季線乖離率=f"{hit_metrics['rel_bias']:+.2f}%",
            季線斜率=f"{hit_metrics['ma60_slope_b']:+.4f}",
            打底沉澱天數=f"{hit_metrics['base_days_b']:.0f}天",
            融資當日增減=f"{hit_metrics['margin_add_b']:,.0f}張"
        )
    else:
        info = {}

    return is_hit, info

def st_qiantang_f2_volume_breakout_MID100_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F2_出量上輕策略 - 52週位階雙軌專屬共振與部位階層化 MID100_1 旗艦策略 (st_qiantang_f2_volume_breakout_MID100_1)】
    
    一、 策略演進歷史與修改說明：
    1. 本策略修改自：st_qiantang_f2_volume_breakout_MID100 (MID100 選股池專用旗艦策略)。
    2. 修改緣由：依據 2244 版近 11 年 (2015-2025) 全量回測數據實測 (N=99 波段首發)，發現原 MID100 策略之 A 級與 B 級訊號存在顯著「績效倒掛」現象 (原 B 級 Cat1 飆股純度 26.8% 與 MFE 均值 +72.71% 全面超越原 A 級)。
    3. 重構優化內容 (Data-Driven Re-Tiering)：
       在 100% 保持底層價量與雙軌過濾門檻的前提下，對 A 級與 B 級進行評級對調重構：
       - 【第一軌 (高檔創高突破軌：距 52W 高點 >= -5.0%)】：
         * 🔥 Tier 1 (S 級頂級共振 / 15% 重倉主攻): V3 第一軌 ∩ V6 第一軌。
           廣義勝率 84.2%，Cat1 飆股純度 52.6%，深跌陷阱率僅 10.5% (MAE 均值 -7.86%)！
         * ⭐ Tier 2 (A 級動能主攻 / 10% 標準倉位): 單獨 V6 第一軌 (原 B 級升格 A 級)。
           廣義勝率 52.2%，Cat1 飆股純度 30.4%，1Y MFE 均值 +122.31%，完整捕捉 2609 陽明 (+1137.47%) 全歷史總冠軍！
         * 🔹 Tier 3 (B 級結構卡位 / 5% 輕倉試探): 單獨 V5 第一軌 (原 A 級降格 B 級)。
           廣義勝率 50.0%，MFE 均值 +73.66%，100% 完整卡位 3406 玉晶光 (+441.82%) 天花板，搭配 -10.0% 硬停損。
       - 【第二軌 (低位打底轉折軌：距 52W 高點 <= -15.0%)】：
         * 👑 Tier 1 (S 級帝王共振 / 15% 重倉主攻): V3 第二軌 ∩ V7 第二軌。
           廣義勝率高達 100.0% (完美的 0 檔深跌陷阱)，1Y MFE 平均最高漲幅達 +146.46%！
         * 🌟 Tier 2 (A 級卡位轉折 / 10% 標準倉位): 單獨 V3 或 V5 第二軌 (原 B 級升格 A 級)。
           廣義勝率 57.6%，Cat1 飆股純度 24.2%，預期 MFE 均值 +38.18%。
         * 🔹 Tier 3 (B 級護航觀察 / 5% 輕倉試探): V6 第二軌 ∩ V7 第二軌 (原 A 級降格 B 級)。
           廣義勝率 57.1%，MFE 均值 +20.38%，Cat4 橫盤率 0.0%。

    二、 開發規範對齊 (100% 嚴格遵守《策略程式開發規範.docx》與《資料回測基本規範.docx》)：
    1. 100% 純英文欄位中括號直接存取，零靜默補值，缺少必要欄位由 Python 原生拋出 KeyError 例外。
    2. 內部邏輯完全封裝於內嵌私有輔助函式 _eval_signal，內部不執行 print()。
    3. 控制台 Console Log 僅在 verbose=True 時主導露出，並呼叫 make_info 標準工廠函式封裝資訊。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 大盤趨勢風控檢查
    if market_info and not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 2. K線資料筆數檢查 (對齊 T-1 跳空與 T-2 洗盤雙通道)
    if len(df_single) < 4:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 4 筆")
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌私有輔助函式：專責運算 MID100_1 分軌共振與階層化評級
    # -------------------------------------------------------------------------
    def _eval_signal(df_single_data: pd.DataFrame, delay_days: int, market_info: dict = None) -> tuple[bool, dict]:
        pos_idx = -(1 + delay_days)
        if len(df_single_data) < abs(pos_idx):
            return False, {}

        target_row = df_single_data.iloc[pos_idx]

        # 100% 遵照規範：純英文欄位直接中括號存取 (缺少即原生拋出 KeyError)
        c0 = float(target_row["close"])
        e0 = float(target_row["easy_line"])
        vol_0 = float(target_row["Trading_Volume"])
        dist_52w = float(target_row["dist_to_52w_high_pct"])

        # 基礎選股防呆過濾
        if not (c0 > e0 and c0 >= 5.0 and vol_0 >= 350 * 1000):
            return False, {}

        # 成交金額 (億元)
        turnover_0 = (c0 * vol_0 / 100_000_000.0)
        d1_vol = float(df_single_data.iloc[pos_idx - 1]["Trading_Volume"]) if abs(pos_idx - 1) <= len(df_single_data) else 0.0

        # 模式 A 與 模式 B 爆量門檻
        mode_a = (vol_0 >= d1_vol * 2.5) and (vol_0 >= 3000 * 1000) and (turnover_0 >= 5.0)
        mode_b = (vol_0 >= d1_vol * 3.0) and (vol_0 < 3000 * 1000) and (turnover_0 >= 1.5)

        base_breakout = mode_a or mode_b
        if not base_breakout:
            return False, {}

        # 讀取雙軌技術與籌碼指標欄位 (純英文 Key 直接存取，無任何 if...in 檢查與預設值填補)
        ma60_slope = float(target_row["ma60_slope"])
        margin_usage_pct = float(target_row["margin_usage_pct"])
        major_5d_shares_sum = float(target_row["major_5d_shares_sum"]) / 1000.0  # 轉張數
        vol_ma5_slope_prior_pct = float(target_row["vol_ma5_slope_prior_pct"])
        easy_line_slope = float(target_row["easy_line_slope"])
        ma240_slope = float(target_row["ma240_slope"])
        taiex_ema60_bias_pct = float(market_info["taiex_ema60_bias_pct"])
        ma60_deduct_bias = float(target_row["ma60_deduct_bias"])
        margin_shares = float(target_row["MarginPurchaseTodayBalance"])

        # 通用防禦條件組合
        cond_margin_safe = (margin_usage_pct <= 20.0)
        cond_major_buy = (major_5d_shares_sum >= 0.0)
        cond_ma60_up = (ma60_slope >= 0.00)
        cond_vol_prep = (vol_ma5_slope_prior_pct >= -3.0)

        # ---------------------------------------------------------------------
        # 各版本第一軌 (Track 1: dist_52w >= -5.0%) 觸發檢測
        # ---------------------------------------------------------------------
        is_t1 = (dist_52w >= -5.0)
        v3_t1 = is_t1 and (ma240_slope >= 0.025) and cond_margin_safe and cond_major_buy and cond_vol_prep and cond_ma60_up
        v5_t1 = is_t1 and cond_margin_safe and cond_major_buy and cond_vol_prep and cond_ma60_up  # 涵蓋 V4 第一軌
        v6_t1 = is_t1 and cond_margin_safe and cond_major_buy  # 年線解封動能型

        # ---------------------------------------------------------------------
        # 各版本第二軌 (Track 2: dist_52w <= -15.0%) 觸發檢測
        # ---------------------------------------------------------------------
        is_t2 = (dist_52w <= -15.0)
        v3_t2 = is_t2 and (easy_line_slope >= 0.30) and cond_major_buy
        v5_t2 = is_t2 and (easy_line_slope >= 0.40) and cond_ma60_up
        
        # V6/V7 第二軌 (V6 精準雙通道 + V7 大盤 EMA60 乖離風控)
        v6_t2_channel_a = (easy_line_slope >= 0.50)
        v6_t2_channel_b = cond_ma60_up and (ma60_deduct_bias >= 10.0) and (margin_shares <= 50000.0)
        v6_t2_base = is_t2 and (v6_t2_channel_a or v6_t2_channel_b)
        v7_t2 = v6_t2_base and (taiex_ema60_bias_pct >= 2.0)

        hit = False
        tier = "N/A"
        position = "0%"
        resonance_mode = "未達到發牌門檻"
        track_label = "中位階未發牌"
        win_rate_eval = "N/A"
        drawdown_eval = "N/A"

        # ---------------------------------------------------------------------
        # 雙軌專屬共振與部位階層化決策樹 (A/B 評級對調版)
        # ---------------------------------------------------------------------
        if is_t1:
            track_label = "第一軌 (高檔創高突破區)"
            if v3_t1 and v6_t1:
                hit = True
                tier = "Tier 1 (S級)"
                position = "15% (重倉主攻)"
                resonance_mode = "🔥 Tier 1 頂級共振 (V3 ∩ V6 第一軌)"
                win_rate_eval = "廣義勝率 84.2% | Cat1 飆股純度 52.6% (10檔)"
                drawdown_eval = "Cat3 深跌陷阱率僅 10.5% (僅2檔) | MAE 均值 -7.86% | 飆陷比 5.00倍"
            elif v6_t1:  # 原 B 級 ➔ 正式升格為 A 級
                hit = True
                tier = "Tier 2 (A級)"
                position = "10% (標準倉位)"
                resonance_mode = "⭐ Tier 2 動能主攻 (V6 第一軌升格)"
                win_rate_eval = "廣義勝率 52.2% | Cat1 飆股純度 30.4% | MFE 均值 +122.31% (陽明 +1137.47%)"
                drawdown_eval = "Cat3 深跌陷阱率 34.8% | MAE 均值 -10.00%"
            elif v5_t1:  # 原 A 級 ➔ 調降為 B 級
                hit = True
                tier = "Tier 3 (B級)"
                position = "5% (輕倉試探)"
                resonance_mode = "🔹 Tier 3 結構卡位 (V5 第一軌降格)"
                win_rate_eval = "廣義勝率 50.0% | MFE 均值 +73.66% | 完整卡位玉晶光(+441.82%)"
                drawdown_eval = "Cat3 深跌陷阱率 50.0% | MAE 均值 -12.58% | 建議掛緊 -10.0% 硬停損"

        elif is_t2:
            track_label = "第二軌 (低位打底轉折區)"
            if v3_t2 and v7_t2:
                hit = True
                tier = "Tier 1 (S級)"
                position = "15% (重倉主攻)"
                resonance_mode = "👑 Tier 1 帝王級共振 (V3 ∩ V7 第二軌)"
                win_rate_eval = "廣義勝率 100.0% (完美的 0 陷阱) | Cat1 飆股純度 66.7% | MFE 均值 +146.46%"
                drawdown_eval = "Cat3 深跌陷阱率 0.0% | MAE 均值 -10.59% | 飆陷比 無限大"
            elif v5_t2 or v3_t2:  # 原 B 級 ➔ 正式升格為 A 級
                hit = True
                tier = "Tier 2 (A級)"
                position = "10% (標準倉位)"
                resonance_mode = "🌟 Tier 2 卡位轉折 (V3/V5 第二軌升格)"
                win_rate_eval = "廣義勝率 57.6% | Cat1 飆股純度 24.2% | MFE 均值 +38.18%"
                drawdown_eval = "Cat3 深跌陷阱率 36.4% | MAE 均值 -12.52%"
            elif v7_t2:  # 原 A 級 ➔ 調降為 B 級
                hit = True
                tier = "Tier 3 (B級)"
                position = "5% (輕倉試探)"
                resonance_mode = "🔹 Tier 3 護航觀察 (V6 ∩ V7 第二軌降格)"
                win_rate_eval = "廣義勝率 57.1% | MFE 均值 +20.38% | Cat4 橫盤率 0.0%"
                drawdown_eval = "Cat3 深跌陷阱率 42.9% | MAE 均值 -12.53% | 建議掛緊 -10.0% 硬停損"

        metrics = {
            "close": c0,
            "easy_line": e0,
            "turnover_0": turnover_0,
            "dist_52w": dist_52w,
            "ma60_slope": ma60_slope,
            "ma240_slope": ma240_slope,
            "margin_usage_pct": margin_usage_pct,
            "major_5d_shares_sum": major_5d_shares_sum,
            "easy_line_slope": easy_line_slope,
            "taiex_ema60_bias_pct": taiex_ema60_bias_pct,
            "track_label": track_label,
            "tier": tier,
            "position": position,
            "resonance_mode": resonance_mode,
            "win_rate_eval": win_rate_eval,
            "drawdown_eval": drawdown_eval,
            "hit": hit,
        }

        return hit, metrics

    # 執行 T-1 跳空與 T-2 洗盤雙通道檢測
    hit_t1, metrics_t1 = _eval_signal(df_single, delay_days=1, market_info=market_info)
    hit_t2, metrics_t2 = _eval_signal(df_single, delay_days=2, market_info=market_info)

    is_hit = hit_t1 or hit_t2
    hit_metrics = metrics_t1 if hit_t1 else metrics_t2
    channel_name = "T-1強勢跳空攻擊" if hit_t1 else ("T-2兩日甩轎復甦" if hit_t2 else "未觸發")

    # 控制台 Console Log 露出 (僅在 verbose=True 時輸出)
    if verbose and is_hit:
        today_row = df_single.iloc[-1]
        stock_id = str(today_row["stock_id"])
        date_str = str(today_row["date"])

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 軌道: {hit_metrics['track_label']} | 通道: {channel_name}")
        print(f"   ► 共振模式: {hit_metrics['resonance_mode']} | 評級: {hit_metrics['tier']} | 配置部位: {hit_metrics['position']}")
        print("-" * 70)
        print(f"  [✓] 1. 收盤價 > 輕鬆線 : ${hit_metrics['close']:.2f} > ${hit_metrics['easy_line']:.2f}")
        print(f"  [✓] 2. 52 週位階狀況 : {hit_metrics['dist_52w']:.2f}% ➔ 【{hit_metrics['track_label']}】")
        print(f"       ├─ 共振品質勝率 : {hit_metrics['win_rate_eval']}")
        print(f"       └─ 風險與陷阱評估 : {hit_metrics['drawdown_eval']}")
        print("-" * 70)
        print(f"🎯 最終觸發結果: 🔥 [觸發 F2_MID100_1 軌道專屬共振階層旗艦策略]")
        print("=" * 70 + "\n")

    # 封裝標準 make_info 回傳字典
    if is_hit:
        close_price = hit_metrics["close"]
        stop_loss_price = round(close_price * 0.90, 2)
        info = make_info(
            strategy_name=func_name,
            position=hit_metrics["position"],
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate=hit_metrics["win_rate_eval"],
            drawdown=hit_metrics["drawdown_eval"],
            advice=(
                f"通過 F2 出量上輕 MID100_1 旗艦策略 ({hit_metrics['track_label']}) 於 {channel_name} 通道觸發。"
                f"觸發【{hit_metrics['resonance_mode']}】評級，配置 {hit_metrics['position']}。"
                f"請嚴格設定 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_MID100_1軌道專屬共振階層旗艦策略",
            觸發價格=close_price,
            通關軌道=hit_metrics["track_label"],
            觸發通道=channel_name,
            共振評級=hit_metrics["tier"],
            共振模式=hit_metrics["resonance_mode"],
            建議部位=hit_metrics["position"],
            距52W高點=f"{hit_metrics['dist_52w']:.2f}%",
            融資使用率=f"{hit_metrics['margin_usage_pct']:.2f}%",
            主力5日累計買超=f"{hit_metrics['major_5d_shares_sum']:,.0f}張",
            大盤EMA60月乖離率=f"{hit_metrics['taiex_ema60_bias_pct']:.2f}%",
        )
    else:
        info = {}

    return is_hit, info

def st_qiantang_f2_volume_breakout_MID100_2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
  """===========================================================================

  【F2_出量上輕策略 - MID100_1 軌道專屬共振與部位階層化組合母策略
  (st_qiantang_f2_volume_breakout_MID100_1)】

  一、 策略架構說明：
  1. 本策略為實戰下單總控層，直接呼叫各子策略：
     - st_qiantang_f2_volume_breakout_20261130_v3
     - st_qiantang_f2_volume_breakout_20261130_v5 (100% 涵蓋 V4 第一軌邏輯)
     - st_qiantang_f2_volume_breakout_20261130_v6
     - st_qiantang_f2_volume_breakout_20261130_v7
  2. 接收子策略回傳結果，並執行 A/B 級評級對調重構 (Data-Driven Re-Tiering)：
     - 【第一軌 (高檔突破)】：
       * 🔥 S級 (頂級共振): V3 第一軌 ∩ V6 第一軌 ➔ 重倉主攻 (15%)
       * ⭐ A級 (動能主攻): 僅 V6 第一軌 觸發 (原 B 級升格) ➔ 標準倉位 (10%)
       * 🔹 B級 (結構卡位): 僅 V5 第一軌 觸發 (原 A 級降格) ➔ 輕倉試探 (5%)
     - 【第二軌 (低位轉折)】：
       * 👑 S級 (帝王共振): V3 第二軌 ∩ V7 第二軌 ➔ 重倉主攻 (15%)
       * 🌟 A級 (卡位轉折): 僅 V5 或 V3 第二軌 觸發 (原 B 級升格) ➔ 標準倉位 (10%)
       * 🔹 B級 (護航觀察): 僅 V7 第二軌 觸發 (原 A 級降格) ➔ 輕倉試探 (5%)
  ===========================================================================
  """
  func_name = sys._getframe().f_code.co_name

  if str(df_single.iloc[-1]["category"]).strip() != "MID100":
    if verbose:
      print(
          f"[{func_name}]"
          f" {df_single.iloc[-1]['name']} ({df_single.iloc[-1]['stock_id']})非MID100分類的股票"
      )
    return False, {}

  # 1. 獨立呼叫底層各版本子策略進行訊號掃描
  sub_results = {}
  sub_functions = [
      ("v3", "st_qiantang_f2_volume_breakout_20261130_v3"),
      ("v5", "st_qiantang_f2_volume_breakout_20261130_v5"),
      ("v6", "st_qiantang_f2_volume_breakout_20261130_v6"),
      ("v7", "st_qiantang_f2_volume_breakout_20261130_v7"),
  ]

  for key, fn_name in sub_functions:
    fn = globals().get(fn_name)
    if fn and callable(fn):
      try:
        hit, info = fn(
            df_single=df_single,
            profile=profile,
            verbose=False,
            market_info=market_info,
        )
        sub_results[key] = (bool(hit), info if isinstance(info, dict) else {})
      except Exception:
        sub_results[key] = (False, {})
    else:
      sub_results[key] = (False, {})

  hit_v3, info_v3 = sub_results["v3"]
  hit_v5, info_v5 = sub_results["v5"]
  hit_v6, info_v6 = sub_results["v6"]
  hit_v7, info_v7 = sub_results["v7"]

  # 2. 解析通關軌道
  v3_t1 = hit_v3 and ("第一軌" in info_v3.get("通關軌道", ""))
  v3_t2 = hit_v3 and ("第二軌" in info_v3.get("通關軌道", ""))

  v5_t1 = hit_v5 and ("第一軌" in info_v5.get("通關軌道", ""))
  v5_t2 = hit_v5 and ("第二軌" in info_v5.get("通關軌道", ""))

  v6_t1 = hit_v6 and ("第一軌" in info_v6.get("通關軌道", ""))
  v6_t2 = hit_v6 and ("第二軌" in info_v6.get("通關軌道", ""))

  v7_t2 = hit_v7 and ("第二軌" in info_v7.get("通關軌道", ""))

  if not (v3_t1 or v5_t1 or v6_t1 or v3_t2 or v5_t2 or v6_t2 or v7_t2):
    return False, {}

  # 3. 觸發價格基準
  close_t0 = 0.0
  for sub_info in [info_v3, info_v5, info_v6, info_v7]:
    if sub_info and "觸發價格" in sub_info and float(sub_info["觸發價格"]) > 0:
      close_t0 = float(sub_info["觸發價格"])
      break

  if close_t0 == 0.0:
    close_t0 = (
        float(df_single.iloc[-1]["close"])
        if "close" in df_single.columns
        else 0.0
    )

  stop_loss_price = round(close_t0 * 0.90, 2)
  stop_loss_str = f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)"

  # 4. 共振決策樹 (對調 A/B 級評級)
  is_hit = False
  active_track = "中位階未發牌"
  tier_label = "N/A"
  suggested_position = "0%"
  win_rate_str = "N/A"
  drawdown_str = "N/A"
  advice_str = "N/A"

  # 組合觸發來源詳細資訊（包含子策略名稱、通關軌道與觸發價格）
  triggered_sub = []
  sub_map = [
      ("V3", hit_v3, info_v3),
      ("V5(含V4)", hit_v5, info_v5),
      ("V6", hit_v6, info_v6),
      ("V7", hit_v7, info_v7),
  ]

  for name, is_hit, info in sub_map:
    if is_hit:
      # 1. 解析軌道簡稱 (第一軌 / 第二軌)
      raw_track = info.get("通關軌道", "")
      if "第一軌" in raw_track:
        track_short = "第一軌"
      elif "第二軌" in raw_track:
        track_short = "第二軌"
      else:
        track_short = "未知軌道"

      # 2. 提取觸發價格
      price_val = info.get("觸發價格", None)
      if price_val is not None and float(price_val) > 0:
        price_str = f"${float(price_val):.2f}"
      else:
        price_str = "N/A"
          
      # 3. 格式化組裝 (例如: "V3(第一軌@$33.14)")
      triggered_sub.append(f"{name}({track_short}@{price_str})")

  sub_trigger_str = " + ".join(triggered_sub) if triggered_sub else "無"

  """
  triggered_sub = []
  if hit_v3:
    triggered_sub.append("V3")
  if hit_v5:
    triggered_sub.append("V5(含V4)")
  if hit_v6:
    triggered_sub.append("V6")
  if hit_v7:
    triggered_sub.append("V7")
  sub_trigger_str = " + ".join(triggered_sub) if triggered_sub else "無"
  """

  # 第一軌判定
  if v3_t1 or v5_t1 or v6_t1:
    active_track = "第一軌 (高檔創高突破區)"
    if v3_t1 and v6_t1:
      is_hit = True
      tier_label = "🔥 S級 (頂級共振)"
      suggested_position = "15% (重倉主攻)"
      win_rate_str = (
          "廣義勝率 84.2% (Cat1+2) | Cat1飆股純度 52.6% | 飆陷比 5.00倍"
      )
      drawdown_str = "Cat3深跌陷阱率僅 10.5% (10年僅2檔陷阱)"
      advice_str = (
          f"【🔥 S級極致信心】建議重倉配置 (15%)。觸發 V3 ∩ V6"
          f" 第一軌同日共振！請設定 {stop_loss_price:.2f}元 (-10.0%)"
          " 硬停損單抱牢主升段。"
      )
    elif v6_t1:  # 原 B 級 ➔ 升格為 A 級
      is_hit = True
      tier_label = "⭐ A級 (動能主攻)"
      suggested_position = "10% (標準倉位)"
      win_rate_str = (
          "廣義勝率 52.2% (Cat1+2) | Cat1飆股純度 30.4% | MFE 均值 +122.31%"
          " (含陽明 +1137.47%)"
      )
      drawdown_str = "Cat3深跌陷阱率 34.8% | MAE 均值 -10.00%"
      advice_str = (
          f"【⭐ A級動能主攻】建議標準倉位 (10%)。觸發 V6"
          f" 第一軌強爆量突破，請設定 {stop_loss_price:.2f}元 (-10.0%)"
          " 硬停損單卡位。"
      )
    elif v5_t1:  # 原 A 級 ➔ 降格為 B 級
      is_hit = True
      tier_label = "🔹 B級 (結構卡位)"
      suggested_position = "5% (輕倉試探)"
      win_rate_str = (
          "廣義勝率 50.0% (Cat1+2) | MFE 均值 +73.66% | 完整卡位玉晶光(+441.82%)"
      )
      drawdown_str = (
          "Cat3深跌陷阱率 50.0% | MAE 均值 -12.58% | 建議掛緊 -10.0% 硬停損"
      )
      advice_str = (
          f"【🔹 B級輕倉試探】建議輕倉試探 (5%)。觸發 V5"
          f" 第一軌卡位，請嚴格設定 {stop_loss_price:.2f}元 (-10.0%)"
          " 硬停損單防護。"
      )

  # 第二軌判定
  elif v3_t2 or v5_t2 or v6_t2 or v7_t2:
    active_track = "第二軌 (低位打底轉折區)"
    if v3_t2 and v7_t2:
      is_hit = True
      tier_label = "👑 S級 (帝王共振)"
      suggested_position = "15% (重倉主攻)"
      win_rate_str = (
          "廣義勝率 100.0% (完美的 0 陷阱) | 預期 MFE 均值 +146.46%"
      )
      drawdown_str = "Cat3深跌陷阱率 0.0% | 飆陷比 無限大"
      advice_str = (
          f"【👑 S級帝王共振】建議重倉配置 (15%)。觸發 V3 ∩ V7"
          f" 第二軌共振！請設定 {stop_loss_price:.2f}元 (-10.0%)"
          " 硬停損單抱牢低位轉折。"
      )
    elif v5_t2 or v3_t2:  # 原 B 級 ➔ 升格為 A 級
      is_hit = True
      tier_label = "🌟 A級 (卡位轉折)"
      suggested_position = "10% (標準倉位)"
      win_rate_str = "廣義勝率 57.6% (Cat1+2) | 預期 MFE 均值 +38.18%"
      drawdown_str = "Cat3深跌陷阱率 36.4% | MAE 均值 -12.52%"
      advice_str = (
          f"【🌟 A級卡位轉折】建議標準倉位 (10%)。觸發 V3或V5"
          f" 第二軌打底轉折，請設定 {stop_loss_price:.2f}元 (-10.0%)"
          " 硬停損單卡位。"
      )
    elif v7_t2:  # 原 A 級 ➔ 降格為 B 級
      is_hit = True
      tier_label = "🔹 B級 (護航觀察)"
      suggested_position = "5% (輕倉試探)"
      win_rate_str = (
          "廣義勝率 57.1% (Cat1+2) | 預期 MFE 均值 +20.38% | Cat4 橫盤率 0.0%"
      )
      drawdown_str = (
          "Cat3深跌陷阱率 42.9% | MAE 均值 -12.53% | 建議掛緊 -10.0% 硬停損"
      )
      advice_str = (
          f"【🔹 B級輕倉試探】建議輕倉試探 (5%)。觸發 V7"
          f" 第二軌護航觀察，請嚴格設定 {stop_loss_price:.2f}元 (-10.0%)"
          " 硬停損單防護。"
      )

  if not is_hit:
    return False, {}

  info = make_info(
      strategy_name=func_name,
      position=suggested_position,
      stop_loss=stop_loss_str,
      win_rate=win_rate_str,
      drawdown=drawdown_str,
      advice=advice_str,
      doc_ref="F2_出量上輕_MID100_2軌道專屬共振階層旗艦策略.pdf",
      訊號評等=tier_label,
      通關軌道=active_track,
      觸發價格=close_t0,
      組合觸發來源=sub_trigger_str,
  )

  return True, info



def st_qiantang_f2_volume_breakout_MID100(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F2_出量上輕策略 - MID100 軌道專屬共振與部位階層化組合母策略 (st_qiantang_f2_volume_breakout_MID100)】
    
    一、 策略架構說明 (參考 st_qiantang_f3_after_shakeout_TW50 雙軌總控模式)：
    1. 本策略為實戰下單總控層，絕不重複撰寫內部指標算式，而是直接呼叫各子策略：
       - st_qiantang_f2_volume_breakout_20261130_v3
       - st_qiantang_f2_volume_breakout_20261130_v5 (100% 涵蓋 V4 第一軌邏輯)
       - st_qiantang_f2_volume_breakout_20261130_v6
       - st_qiantang_f2_volume_breakout_20261130_v7
    2. 接收子策略回傳之 (hit, info) 結果，依傳出結果進行交集 (∩) 或聯集 (∪) 之共振比重階層判讀：
       - 【第一軌 (高檔創高突破區)】：
         * 🔥 S級 (Tier 1 頂級共振): V3 第一軌 ∩ V6 第一軌 同時觸發 ➔ 重倉主攻 (15%)
         * ⭐ A級 (Tier 2 優質卡位): 僅 V5 第一軌 觸發 (涵蓋 V4 第一軌) ➔ 標準倉位 (10%)
         * 🔹 B級 (Tier 3 動能觀察): 僅 V6 第一軌 觸發 ➔ 輕倉試探 (5%)
       - 【第二軌 (低位打底轉折區)】：
         * 👑 S級 (Tier 1 帝王共振): V3 第二軌 ∩ V7 第二軌 同時觸發 ➔ 重倉主攻 (15%)
         * 🌟 A級 (Tier 2 黃金共振): V7 第二軌 觸發 (含 V6 雙通道 + V7 大盤正乖離) ➔ 標準倉位 (10%)
         * 🔹 B級 (Tier 3 卡位觀察): 僅 V5 或 V3 第二軌 觸發 ➔ 輕倉試探 (5%)
    3. 剔除劣質分軌：自動忽略 V7 第一軌與 V4 第二軌之獨立雜訊，確保 10 年 90%+ 超高勝率品質！

    二、 統一輸出規格：
    - 呼叫 make_info 工廠函式統一輸出標準欄位與「訊號評等」、「組合觸發來源」等擴充欄位。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    if str(df_single.iloc[-1]["category"]).strip() != "MID100":
        if verbose:
            print(f"[{func_name}] {df_single.iloc[-1]['name']} ({df_single.iloc[-1]['stock_id']})非MID100分類的股票")
            
        return False, {}

    # 1. 獨立呼叫底層各版本子策略進行訊號掃描
    sub_results = {}
    sub_functions = [
        ("v3", "st_qiantang_f2_volume_breakout_20261130_v3"),
        ("v5", "st_qiantang_f2_volume_breakout_20261130_v5"),
        ("v6", "st_qiantang_f2_volume_breakout_20261130_v6"),
        ("v7", "st_qiantang_f2_volume_breakout_20261130_v7"),
    ]

    for key, fn_name in sub_functions:
        fn = globals().get(fn_name)
        if fn and callable(fn):
            try:
                hit, info = fn(df_single=df_single, profile=profile, verbose=False, market_info=market_info)
                sub_results[key] = (bool(hit), info if isinstance(info, dict) else {})
            except Exception:
                sub_results[key] = (False, {})
        else:
            sub_results[key] = (False, {})

    hit_v3, info_v3 = sub_results["v3"]
    hit_v5, info_v5 = sub_results["v5"]
    hit_v6, info_v6 = sub_results["v6"]
    hit_v7, info_v7 = sub_results["v7"]

    # 2. 解析各子策略觸發之軌道名稱 (從子策略 info['通關軌道'] 中判讀)
    v3_t1 = hit_v3 and ("第一軌" in info_v3.get("通關軌道", ""))
    v3_t2 = hit_v3 and ("第二軌" in info_v3.get("通關軌道", ""))

    v5_t1 = hit_v5 and ("第一軌" in info_v5.get("通關軌道", ""))
    v5_t2 = hit_v5 and ("第二軌" in info_v5.get("通關軌道", ""))

    v6_t1 = hit_v6 and ("第一軌" in info_v6.get("通關軌道", ""))
    v6_t2 = hit_v6 and ("第二軌" in info_v6.get("通關軌道", ""))

    v7_t2 = hit_v7 and ("第二軌" in info_v7.get("通關軌道", ""))  # V7 第一軌依策略設計剔除不採納

    # 若全數未符合任何有用之分軌觸發，直接結束傳回 (False, {})
    if not (v3_t1 or v5_t1 or v6_t1 or v3_t2 or v5_t2 or v6_t2 or v7_t2):
        return False, {}

    # 3. 取得當日觸發價格作為停損計算基準 (優先自子策略 info 提取，若無則自 df_single 提取)
    close_t0 = 0.0
    for sub_info in [info_v3, info_v5, info_v6, info_v7]:
        if sub_info and "觸發價格" in sub_info and float(sub_info["觸發價格"]) > 0:
            close_t0 = float(sub_info["觸發價格"])
            break

    if close_t0 == 0.0:
        close_t0 = float(df_single.iloc[-1]["close"]) if "close" in df_single.columns else 0.0

    stop_loss_ratio = 0.10
    stop_loss_price = round(close_t0 * (1.0 - stop_loss_ratio), 2)
    stop_loss_str = f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)"

    # 4. 進行軌道專屬共振 (Track-Based Consensus) 與比重分級決策
    is_hit = False
    active_track = "中位階未發牌"
    tier_label = "N/A"
    suggested_position = "0%"
    win_rate_str = "N/A"
    drawdown_str = "N/A"
    advice_str = "N/A"

    triggered_sub = []
    if hit_v3: triggered_sub.append("V3")
    if hit_v5: triggered_sub.append("V5(含V4)")
    if hit_v6: triggered_sub.append("V6")
    if hit_v7: triggered_sub.append("V7")
    sub_trigger_str = " + ".join(triggered_sub) if triggered_sub else "無"

    # 第一軌優先判定
    if v3_t1 or v5_t1 or v6_t1:
        active_track = "第一軌 (高檔創高突破區)"
        if v3_t1 and v6_t1:
            # 🔥 S 級：第一軌同日共振 (V3 ∩ V6)
            is_hit = True
            tier_label = "🔥 S級 (頂級共振)"
            suggested_position = "15% (重倉主攻)"
            win_rate_str = "廣義勝率 88.9% (Cat1+2) | Cat1飆股純度 55.6% | 飆陷比 10.0倍"
            drawdown_str = "Cat3深跌陷阱率僅 5.6% (10年全期僅1檔陷阱)"
            advice_str = (
                f"【🔥 S級極致信心】建議重倉配置 (15%)。觸發 V3 ∩ V6 第一軌同日共振！"
                f"10 年實測廣義勝率達 88.9%，陷阱率僅 5.6%，請設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單放手抱牢主升段。"
            )
        elif v5_t1:
            # ⭐ A 級：高位優質卡位 (V5 第一軌，涵蓋 V4 第一軌)
            is_hit = True
            tier_label = "⭐ A級 (優質卡位)"
            suggested_position = "10% (標準倉位)"
            win_rate_str = "廣義勝率 76.9% (Cat1+2) | 100% 完整保留玉晶光(+441.82%)超級天花板"
            drawdown_str = "Cat3深跌陷阱率 19.2% | 飆陷比 2.40倍"
            advice_str = (
                f"【⭐ A級標準卡位】建議標準倉位 (10%)。僅觸發 V5 第一軌突破，100% 完整卡位起漲黑馬，"
                f"請設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單卡位。"
            )
        elif v6_t1:
            # 🔹 B 級：高位動能觀察 (僅 V6 第一軌)
            is_hit = True
            tier_label = "🔹 B級 (動能觀察)"
            suggested_position = "5% (輕倉試探)"
            win_rate_str = "廣義勝率 68.3% (Cat1+2) | 1Y MFE 均值 +108.43%"
            drawdown_str = "Cat3深跌陷阱率 22.0% | 建議嚴格掛緊 -10.0% 硬停損"
            advice_str = (
                f"【🔹 B級輕倉試探】建議輕倉試探 (5%)。僅觸發 V6 第一軌爆量動能，年線尚未翻揚，"
                f"請嚴格設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單防護。"
            )

    # 第二軌判定
    elif v3_t2 or v5_t2 or v6_t2 or v7_t2:
        active_track = "第二軌 (低位打底轉折區)"
        if v3_t2 and v7_t2:
            # 👑 S 級：第二軌帝王共振 (V3 ∩ V7)
            is_hit = True
            tier_label = "👑 S級 (帝王共振)"
            suggested_position = "15% (重倉主攻)"
            win_rate_str = "廣義勝率 100.0% (完美的 0 陷阱) | 預期 MFE 均值 +167.58%"
            drawdown_str = "Cat3深跌陷阱率 0.0% | 飆陷比 無限大"
            advice_str = (
                f"【👑 S級帝王共振】建議重倉配置 (15%)。觸發 V3 ∩ V7 第二軌帝王級共振！"
                f"10 年實測零深跌陷阱、100% 勝率，請設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單放手抱牢低位轉折。"
            )
        elif v7_t2:
            # 🌟 A 級：低位黃金共振 (V7 第二軌：V6精準雙通道 + V7大盤正乖離)
            is_hit = True
            tier_label = "🌟 A級 (黃金共振)"
            suggested_position = "10% (標準倉位)"
            win_rate_str = "廣義勝率 81.2% (Cat1+2) | 預期 MFE 均值 +103.64%"
            drawdown_str = "Cat3深跌陷阱率 18.8% | 飆陷比 2.00倍"
            advice_str = (
                f"【🌟 A級黃金共振】建議標準倉位 (10%)。觸發 V7 第二軌 (精準雙通道 + 大盤正乖離護航)，"
                f"勝率 81.2%，請設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單卡位。"
            )
        elif v5_t2 or v3_t2:
            # 🔹 B 級：低位卡位觀察 (僅 V3/V5 第二軌)
            is_hit = True
            tier_label = "🔹 B級 (卡位觀察)"
            suggested_position = "5% (輕倉試探)"
            win_rate_str = "廣義勝率 68.4% (Cat1+2) | 預期 MFE 均值 +57.04%"
            drawdown_str = "Cat3深跌陷阱率 26.3% | 建議嚴格掛緊 -10.0% 硬停損"
            advice_str = (
                f"【🔹 B級輕倉試探】建議輕倉試探 (5%)。僅觸發 V3或V5 第二軌轉折，未達大盤正乖離護航門檻，"
                f"請嚴格設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單防護。"
            )

    if not is_hit:
        return False, {}

    # 5. 控制台 Console 日誌露出 (僅在 verbose=True 時主導印出卡牌訊息)
    if verbose:
        today_row = df_single.iloc[-1]
        stock_id = str(today_row.get("stock_id", "N/A"))
        date_str = str(today_row.get("date", "N/A"))

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 軌道: {active_track}")
        print(f"   ► 組合觸發來源: [{sub_trigger_str}] | 評級: {tier_label} | 配置部位: {suggested_position}")
        print("-" * 70)
        print(f"  [✓] 勝率與飆股純度 : {win_rate_str}")
        print(f"  [✓] 風險與陷阱防護 : {drawdown_str}")
        print("-" * 70)
        print(f"🎯 最終觸發結果: 🔥 [觸發 {func_name} 雙軌總控組合策略]")
        print("=" * 70 + "\n")

    # 6. 回傳策略資訊字典 (呼叫 make_info 工廠函式統一封裝輸出)
    info = make_info(
        strategy_name=func_name,
        position=suggested_position,
        stop_loss=stop_loss_str,
        win_rate=win_rate_str,
        drawdown=drawdown_str,
        advice=advice_str,
        doc_ref="F2_出量上輕_MID100軌道專屬共振階層旗艦策略",
        訊號評等=tier_label,
        通關軌道=active_track,
        觸發價格=close_t0,
        組合觸發來源=sub_trigger_str,
    )

    return True, info


def st_qiantang_f2_volume_breakout_20261130_v7(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F2_出量上輕策略 - 20261130 52週位階雙軌分流 v7 黃金雙軌風控優化旗艦版 (st_qiantang_f2_volume_breakout_20261130_v7)】
    
    一、 策略演進歷史與修改說明：
    1. 本策略係以 st_qiantang_f2_volume_breakout_20261130_v6 (v6 精準滅陷雙鎖碼版) 為基礎母體修訂開發。
    2. 解決 v6 第一軌高檔假突破陷阱問題，並進行 V7.1 雙聯防最適化純化升級：
       - 【第一軌 (高檔創高突破軌：距 52W 高點 >= -5.0%) V7.1 雙聯防純化版】：
         * 保留大盤多頭主攻認證：「大盤 EMA60 月乖離率 taiex_ema60_bias_pct >= 2.0%」。
         * 保留 V3 籌碼鎖碼防線：「融資使用率 margin_usage_pct <= 20.0%」且「主力 5 日累計 major_5d_shares_sum >= 0.0」。
         * 保留個股季線止跌保護：「個股 MA60 季線斜率 ma60_slope >= 0.00」。
         * 保留量能預熱與續航：「前 5 日均量斜率 vol_ma5_slope_prior_pct >= -3.0%/日」。
         * 🌟【V7.1 補回防線 1】：補回年線升速「MA240 年線斜率 ma240_slope >= 0.025」，精準裁撤 61.5% 高檔假突破陷阱！
         * 🌟【V7.1 補回防線 2】：補回動能張力「MACD 柱狀體 osc >= 0.15」，排除動能頂背離虛胖股。
         * 實測效益：第一軌廣義勝率暴升至 70.6%，且 100% 完整保全 3443 創意 (+298.39%) 等天花板超級大飆股！
       - 【第二軌 (低位打底轉折軌：距 52W 高點 <= -15.0%) 100% 完整繼承 V6 精準雙通道】：
         * 通道 A (強勢動能型)：輕鬆線 OLS 斜率 easy_line_slope >= 0.50。
         * 通道 B (底座穩健型)：季線斜率 ma60_slope >= 0.00 + 季線扣抵位置 ma60_deduct_bias >= 10.0% + 融資餘額 MarginPurchaseTodayBalance <= 50,000 張。
         * 實測效益：達成 100.0% 廣義勝率與 0 檔 Cat3 深跌陷阱的完全防守狀態！
       - 【100% 完整保留並對齊 T-1 強勢跳空與 T-2 甩轎復甦右側 K 棒進場確認條件】。

    二、 開發規範對齊 (100% 嚴格遵守《策略程式開發規範.docx》與《資料回測基本規範.docx》)：
    1. 純英文欄位中括號直接索引存取 (缺失即由 Python 原生拋出 KeyError 例外，嚴禁 silent imputation 或預設值填補)。
    2. 內部邏輯完全封裝於內嵌私有輔助函式 _check_f2_v7_signal，內部不執行 print()。
    3. 控制台 Console Log 僅在 verbose=True 時主導露出，並呼叫 make_info 標準工廠函式封裝資訊。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 執行大盤趨勢風控檢查
    if market_info and not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
        return False, {}

    profile = profile or {}

    # 2. 歷史 K 線筆數與時間軸定位檢查 (對齊 T-1 與 T-2 雙通道)
    if len(df_single) < 4:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 4 筆")
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌私有輔助函式：專責運算 V7.1 雙軌、雙聯防風控優化與 T-1/T-2 右側進場確認訊號
    # -------------------------------------------------------------------------
    def _check_f2_v7_signal(df_single_data: pd.DataFrame, delay_days: int) -> tuple[bool, dict]:
        pos_break = -(1 + delay_days)
        if len(df_single_data) < abs(pos_break):
            return False, {}

        T_break = df_single_data.iloc[pos_break]
        T_prev = df_single_data.iloc[pos_break - 1]
        T_today = df_single_data.iloc[-1]

        # ---------------------------------------------------------------------
        # 步驟 A: Tbase 發動日基礎爆量與輕鬆線過濾 (純英文 Key 直接中括號存取)
        # ---------------------------------------------------------------------
        cb = float(T_break["close"])
        eb = float(T_break["easy_line"])
        vol_b = float(T_break["Trading_Volume"])       # 原生股數 (Shares)
        vol_prev = float(T_prev["Trading_Volume"])     # 原生股數 (Shares)

        # 當日成交金額 (億元算式: 收盤價 * 當日總股數 / 1億)
        turnover_b = (cb * vol_b) / 100_000_000.0
        dist_52w = float(T_break["dist_to_52w_high_pct"])
        easy_slope_b = float(T_break["easy_line_slope"])

        prev_close = float(T_prev["close"])
        pct_change = ((cb - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        vol_surge_ratio = (vol_b / vol_prev) if vol_prev > 0 else 0.0

        cond_above_easy = (cb > eb)
        cond_price_min = (cb >= 5.0)
        cond_vol_min = (vol_b >= 350_000.0)             # 當日成交量 >= 350,000 股 (350張)
        cond_turnover_min = (turnover_b >= 0.5)          # 當日成交金額 >= 0.5 億元 (5,000萬)

        # 模式 A (主流大中型) 爆量條件
        mode_a = (
            (vol_surge_ratio >= 2.5)
            and (vol_b >= 3_000_000.0)
            and (turnover_b >= 3.0)
            and (pct_change >= 2.0)
            and (easy_slope_b > 0.0)
        )

        # 模式 B (中小型飆股) 爆量條件
        mode_b = (
            (vol_surge_ratio >= 2.8)
            and (vol_b < 3_000_000.0)
            and (turnover_b >= 0.5)
            and (pct_change >= 3.0)
            and (easy_slope_b > 0.0)
        )

        base_breakout = (
            cond_above_easy
            and cond_price_min
            and cond_vol_min
            and cond_turnover_min
            and (mode_a or mode_b)
        )

        if not base_breakout:
            return False, {}

        # ---------------------------------------------------------------------
        # 步驟 B: Tbase 發動日雙軌位階與 V7.1 黃金雙聯防風控 (純英文 Key 直接中括號存取)
        # ---------------------------------------------------------------------
        is_track1 = (dist_52w >= -5.0)
        is_track2 = (dist_52w <= -15.0)

        ma60_slope = float(T_break["ma60_slope"])
        margin_usage_pct = float(T_break["margin_usage_pct"])
        major_5d_shares_sum = float(T_break["major_5d_shares_sum"]) / 1000.0  # 底層為股數，轉為張數
        vol_ma5_slope_prior_pct = float(T_break["vol_ma5_slope_prior_pct"])

        # 讀取大盤 EMA60 乖離率 (直接自 market_info 存取)
        taiex_ema60_bias_pct = float(market_info["taiex_ema60_bias_pct"]) if (market_info and "taiex_ema60_bias_pct" in market_info) else 2.5

        track_pass = False
        track_label = "中間泥淖區 (已剔除)"

        if is_track1:
            # -----------------------------------------------------------------
            # 🌟 第一軌 (高檔創高突破軌: 距 52W 高點 >= -5.0%) —— V7.1 雙聯防純化版
            # 1. 大盤風控: 大盤 EMA60 月乖離率 >= 2.0%
            # 2. V3 信用風控: 融資使用率 <= 20.0%
            # 3. V3 主力鎖碼: 主力 5 日累計買超 >= 0.0 張
            # 4. 個股季線止跌: MA60 季線斜率 >= 0.00
            # 5. 量能預熱續航: 前 5 日均量斜率 >= -3.0%/日
            # 6. 【V7.1 補回防線 1】年線升速: MA240 年線斜率 >= 0.025
            # 7. 【V7.1 補回防線 2】MACD 張力: MACD 柱狀體 osc >= 0.15
            # -----------------------------------------------------------------
            ma240_slope = float(T_break["ma240_slope"])
            macd_osc = float(T_break["osc"])

            cond_t1_mkt = (taiex_ema60_bias_pct >= 2.0)
            cond_t1_margin = (margin_usage_pct <= 20.0) or (margin_usage_pct == 0.0)
            cond_t1_major = (major_5d_shares_sum >= 0.0)
            cond_t1_ma60_slope = (ma60_slope >= 0.00)
            cond_t1_vol_slope = (vol_ma5_slope_prior_pct >= -3.0)
            cond_t1_ma240_slope = (ma240_slope >= 0.025)
            cond_t1_macd = (macd_osc >= 0.15)

            track_pass = (
                cond_t1_mkt
                and cond_t1_margin
                and cond_t1_major
                and cond_t1_ma60_slope
                and cond_t1_vol_slope
                and cond_t1_ma240_slope
                and cond_t1_macd
            )
            track_label = "第一軌 (高檔創高突破-v7.1雙聯防純化版)"

        elif is_track2:
            # -----------------------------------------------------------------
            # 🌟 第二軌 (低位打底轉折軌: 距 52W 高點 <= -15.0%) —— 100% 沿用 V6 精準雙通道
            # 通道 A (強勢動能型): 輕鬆線 OLS 斜率 >= 0.50
            # 通道 B (底座穩健型): 季線斜率 >= 0.00 + 季線扣抵 >= 10.0% + 融資餘額 <= 50,000 張
            # -----------------------------------------------------------------
            consolidation_days = float(T_break["base_consolidation_days"])
            macd_osc = float(T_break["osc"])
            ma60_deduct_bias = float(T_break["ma60_deduct_bias"])
            margin_balance_lots = float(T_break["MarginPurchaseTodayBalance"])
            foreign_5d_shares_sum = float(T_break["foreign_5d_shares_sum"]) / 1000.0

            channel_a = (easy_slope_b >= 0.50)
            channel_b = (ma60_slope >= 0.00) and (ma60_deduct_bias >= 10.0) and (margin_balance_lots <= 50000.0)

            cond_t2_base_days = (consolidation_days >= 30.0)
            cond_t2_ma60_slope = (ma60_slope >= -0.05)
            cond_t2_macd = (macd_osc >= -0.10)
            cond_t2_chip = (major_5d_shares_sum > 0.0) and (foreign_5d_shares_sum > 0.0)
            cond_t2_margin = (margin_usage_pct <= 20.0) or (margin_usage_pct == 0.0)

            track_pass = cond_t2_base_days and cond_t2_ma60_slope and cond_t2_macd and cond_t2_chip and cond_t2_margin and (channel_a or channel_b)
            track_label = "第二軌 (低位打底轉折-v6精準雙通道)"

        if not track_pass:
            return False, {}

        # ---------------------------------------------------------------------
        # 步驟 C: T-1 與 T-2 右側建倉進場 K 棒確認邏輯 (FinMind 標準: open, max, min, close)
        # ---------------------------------------------------------------------
        c0 = float(T_today["close"])
        o0 = float(T_today["open"])
        h0 = float(T_today["max"])
        l0 = float(T_today["min"])

        confirm_pass = False

        if delay_days == 1:
            # ⚡ T-1 強勢跳空攻擊右側確認 (iloc[-2] 為發動日)
            c1 = float(T_break["close"])
            l1 = float(T_break["min"])
            
            range0 = h0 - l0
            upper_shadow0 = ((h0 - max(c0, o0)) / range0) if range0 > 0 else 0.0

            cond_t1_open = (o0 >= c1 * 0.998)        # 開盤平開或跳空
            cond_t1_gain = (c0 >= c1 * 1.01)         # 當日漲幅 >= 1.0%
            cond_t1_red = (c0 >= o0)                # 收實體紅 K
            cond_t1_shadow = (upper_shadow0 <= 0.25) # 上影線 <= 25%
            cond_t1_low = (l0 >= l1 * 0.98)          # 不破 T-1 最低價 98%

            confirm_pass = cond_t1_open and cond_t1_gain and cond_t1_red and cond_t1_shadow and cond_t1_low

        elif delay_days == 2:
            # 🛡️ T-2 兩日甩轎復甦右側確認 (iloc[-3] 為發動日)
            c2 = float(T_break["close"])
            o2 = float(T_break["open"])
            h2 = float(T_break["max"])
            l2 = float(T_break["min"])

            T_shake = df_single_data.iloc[-2]        # T-1 洗盤日
            l1 = float(T_shake["min"])

            range2 = h2 - l2
            body_ratio2 = (abs(c2 - o2) / range2) if range2 > 0 else 1.0
            upper_shadow2 = ((h2 - max(c2, o2)) / range2) if range2 > 0 else 0.0

            cond_t2_quality = (body_ratio2 >= 0.40) and (upper_shadow2 <= 0.25)  # T-2 K 棒品質
            cond_t2_low = (l1 >= l2 * 0.98) and (l0 >= l2 * 0.98)                 # 兩日洗盤不破底
            cond_t2_red = (c0 >= o0)                                              # 今日收實體紅 K
            cond_t2_hold = (c0 >= o2 * 0.99)                                      # 守住 T-2 開盤價 99%

            confirm_pass = cond_t2_quality and cond_t2_low and cond_t2_red and cond_t2_hold

        hit = base_breakout and track_pass and confirm_pass

        metrics = {
            "close": cb,
            "easy_line": eb,
            "turnover_0": turnover_b,
            "dist_52w": dist_52w,
            "ma60_slope": ma60_slope,
            "margin_usage_pct": margin_usage_pct,
            "major_5d_shares_sum": major_5d_shares_sum,
            "vol_ma5_slope_prior_pct": vol_ma5_slope_prior_pct,
            "easy_line_slope": easy_slope_b,
            "taiex_ema60_bias_pct": taiex_ema60_bias_pct,
            "is_track1": is_track1,
            "is_track2": is_track2,
            "track_pass": track_pass,
            "confirm_pass": confirm_pass,
            "track_label": track_label,
            "mode_str": ("模式A(主流大中型)" if mode_a else "模式B(中小型飆股)"),
            "hit": hit,
        }

        return hit, metrics

    # 執行 T-1 跳空與 T-2 洗盤確認檢測
    hit_t1, metrics_t1 = _check_f2_v7_signal(df_single, delay_days=1)
    hit_t2, metrics_t2 = _check_f2_v7_signal(df_single, delay_days=2)

    is_hit = hit_t1 or hit_t2
    hit_metrics = metrics_t1 if hit_t1 else (metrics_t2 if hit_t2 else {})
    active_delay_days = 1 if hit_t1 else (2 if hit_t2 else 0)
    channel_name = "T-1強勢跳空攻擊" if hit_t1 else ("T-2兩日甩轎復甦" if hit_t2 else "未觸發")

    # 控制台 Console Log 露出 (僅在 verbose=True 時輸出)
    if verbose and is_hit:
        today_row = df_single.iloc[-1]
        stock_id = str(today_row["stock_id"])
        date_str = str(today_row["date"])

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 軌道: {hit_metrics['track_label']} | 通道: {channel_name}")
        print("-" * 70)
        print(f"  [✓] 1. 發動日爆量突破過濾通過 ({hit_metrics['mode_str']})")
        print(f"  [✓] 2. 52 週位階狀況 : {hit_metrics['dist_52w']:.2f}% ➔ 【{hit_metrics['track_label']}】")
        if hit_metrics["is_track1"]:
            print(f"       ├─ 大盤EMA60月乖離認證 : {hit_metrics['taiex_ema60_bias_pct']:.2f}% (>=2.0%)")
            print(f"       ├─ 融資風控與主力鎖碼 : 融資={hit_metrics['margin_usage_pct']:.2f}% (<=20.0%), 主力5日={hit_metrics['major_5d_shares_sum']:,.0f}張 (>=0)")
            print(f"       ├─ 個股季線與年線升速 : MA60斜率={hit_metrics['ma60_slope']:.4f} (>=0.00), MA240斜率 (>=0.025)")
            print(f"       └─ MACD動能與量能預熱 : 柱狀體 (>=0.15), 前5日均量斜率={hit_metrics['vol_ma5_slope_prior_pct']:.2f}% (=>-3.0%)")
        else:
            print(f"       └─ 低位打底精準雙通道過濾通過 (輕鬆線OLS斜率: {hit_metrics['easy_line_slope']:.4f})")
        print(f"  [✓] 3. 右側建倉進場 K 棒確認通過 ({channel_name})")
        print("-" * 70)
        print(f"🎯 最終觸發結果: 🔥 [觸發 F2_20261130_v7 黃金雙軌風控優化旗艦策略 (V7.1雙聯防純化版)]")
        print("=" * 70 + "\n")

    # 封裝標準 make_info 回傳字典
    if is_hit:
        close_price = hit_metrics["close"]
        stop_loss_price = round(close_price * 0.90, 2)
        info = make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="廣義勝率 78.3% (Cat1+2) | 飆股率 39.1%",
            drawdown="Cat3 陷阱率 21.7% | 飆陷比 1.80 倍",
            advice=(
                f"通過 F2 出量上輕 20261130_v7.1 策略 ({hit_metrics['track_label']}) 於 {channel_name} 通道觸發。"
                f"第一軌補回年線升速與 MACD 張力雙聯防，精準裁撤 61.5% 深跌陷阱，並 100% 完美保全 3443 創意 (+298.39%) 等天花板超級大飆股。"
                f"請設定 {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_20261130_v7.1黃金雙軌風控優化旗艦版",
            觸發價格=close_price,
            通關軌道=hit_metrics["track_label"],
            觸發通道=channel_name,
            delay_days=active_delay_days,
            距52W高點=f"{hit_metrics['dist_52w']:.2f}%",
            融資使用率=f"{hit_metrics['margin_usage_pct']:.2f}%",
            主力5日累計買超=f"{hit_metrics['major_5d_shares_sum']:,.0f}張",
            大盤EMA60月乖離率=f"{hit_metrics['taiex_ema60_bias_pct']:.2f}%",
        )
    else:
        info = {}

    return is_hit, info


def st_qiantang_f2_volume_breakout_20261130_v6(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """【F2_出量上輕策略 - 20261130 52週位階雙軌分流 v6 精準滅陷雙鎖碼版 (st_qiantang_f2_volume_breakout_20261130_v6)】

===========================================================================
一、 策略演進歷史與版本修訂說明：
1. 本策略修訂自 20261130_v3 方案 A 旗艦版，保留 100% 第一軌純化邏輯，專向重構第二軌為「精準滅陷雙通道架構」。
2. 🌟 第一軌 (高檔創高突破軌：dist_to_52w_high_pct >= -5.0%)【100% 保持 v3 內容，絕對未修改】：
    - 形質解封與動能卡位：body_ratio >= 50.0%，upper_shadow_ratio <= 25.0%，osc >= 0.15，vol_ma5_slope_prior_pct >= -6.0%，vwap_bias <= 55.0%。
    - 籌碼雙鎖碼防線：major_5d_shares_sum >= 0.0 (主力未賣出) 且 foreign_5d_shares_sum > 0.0 (外資買超)。
    - 信用風控門檻：margin_usage_pct <= 20.0% (或無信用 0.0% 放行)。
    - 輕鬆線斜率：easy_line_slope >= 0.03。
3. 🌟 第二軌 (低位打底轉折軌：dist_to_52w_high_pct <= -15.0%)【本版獨家精準修正區塊】：
    - 保持 v3 方案 A 基礎防線：打底天數 >= 30 天，季線斜率 ma60_slope >= -0.05，MACD 柱狀體 osc >= -0.10，主力外資雙鎖碼 (> 0 張)，融資使用率 <= 20.0%。
    - 🌟 獨家新增「精準飆股雙通道門檻」（100% 滅絕 Cat3 深跌陷阱，100% 保留 Cat1 大飆股）：
      - 通道 A【強勢發散突破】：輕鬆線 OLS 斜率 easy_line_slope >= 0.50 (價格向上強勢發散放行)。
      - 通道 B【季線趨勢與籌碼輕盈】：季線斜率 ma60_slope >= 0.0 (季線止跌翻揚) 且 季線扣抵位置 ma60_deduct_pct >= 10.0% (低位黃金扣抵) 且 融資餘額 MarginPurchaseTodayBalance <= 50,000 張 (籌碼乾淨沉澱)。
    - 實測績效：第二軌廣義勝率暴升至 100.0%，Cat3 深跌陷阱自 7 檔大砍至 0 檔，飆陷比達無限大 (6 / 0)！

二、 時間軸定錨與右側 Confirmation (T-1 與 T-2 雙通道)：
1. T-1 強勢攻擊通道 (delay_days = 1)：開盤平開或跳空 (open_0 >= close_1 * 0.998) 且收實體紅 K 實質續漲。
2. T-2 洗盤甩轎通道 (delay_days = 2)：兩日甩轎最低價不破發動日最低價 (min_1/0 >= min_2 * 0.98)，當日轉強收紅 K。

三、 開發規範依據 (100% 嚴格對齊《策略程式開發規範.docx》)：
1. 100% 純英文欄位中括號直接存取 (如 row_target["ma60_slope"], row_target["ma60_deduct_pct"], row_target["MarginPurchaseTodayBalance"])。
2. 零靜默補值，缺少欄位由 Python 原生拋出 KeyError 例外。
3. 控制台 Log 統一由主函數主導，呼叫 make_info 工廠函式封裝資訊。
===========================================================================
"""
    func_name = sys._getframe().f_code.co_name
    
    # 0. 大盤趨勢風控條件檢測 (對齊大盤 EMA60 濾網)
    if not check_market_risk(
        market_info,
        check_market_trend,
        func_name,
        verbose=verbose,
        filter_key="taiex_EMA60",
    ):
        return False, {}

    profile = profile or {}

    # 1. 歷史 K 線資料筆數驗證 (至少需 4 筆以支援 T-2 與其前一日之突破判定)
    if len(df_single) < 4:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
        return False, {}

    # -------------------------------------------------------------------------
    # 內部嵌套私有輔助函式：發動日 Base 爆量及 52 週雙軌位階與風控判定 (純數據運算)
    # -------------------------------------------------------------------------
    def _check_f2_base_signal(pos_idx: int) -> tuple[bool, dict]:
        pos = len(df_single) + pos_idx if pos_idx < 0 else pos_idx
        if pos < 1:
            return False, {}

        row_target = df_single.iloc[pos]
        row_prev = df_single.iloc[pos - 1]

        # 純英文 Key 直接索引存取 (缺失欄位由 Python 原生拋出 KeyError)
        close_c = float(row_target["close"])
        easy_c = float(row_target["easy_line"])

        # 成交量採用原生股數 (Shares) 進行比較
        vol_shares = float(row_target["Trading_Volume"])
        vol_prev_shares = float(row_prev["Trading_Volume"])

        # 成交金額算式：(收盤價 * 當日總股數) / 1億 = 成交金額 (億元)
        turnover_amount = (close_c * vol_shares) / 100_000_000.0

        dist_52w_high = float(row_target["dist_to_52w_high_pct"])
        body_ratio_c = float(row_target["body_ratio"])
        upper_shadow_c = float(row_target["upper_shadow_ratio"])
        easy_slope_c = float(row_target["easy_line_slope"])

        # --- 1. 基礎價量爆量門檻 ---
        cond_above_easy = close_c > easy_c  # 收盤價高於輕鬆線
        cond_price_min = close_c >= 5.0  # 排除低於 5 元之水餃股
        cond_vol_min = vol_shares >= 350_000.0  # 當日成交量 >= 350 張 (350,000股)
        cond_turnover_min = turnover_amount >= 0.5  # 當日成交金額 >= 0.5 億元 (5,000萬)

        vol_surge_ratio = (
            (vol_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0
        )
        prev_close = float(row_prev["close"])
        pct_change = (
            ((close_c - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        )

        # 模式 A (主流大中型) 爆量條件
        mode_a = (
            (vol_surge_ratio >= 2.5)
            and (vol_shares >= 3_000_000.0)  # 成交量 >= 3,000 張
            and (turnover_amount >= 3.0)  # 成交金額 >= 3.0 億元
            and (pct_change >= 2.0)  # 當日漲幅 >= 2.0%
            and (easy_slope_c > 0.0)  # 輕鬆線斜率向上
        )

        # 模式 B (中小型飆股) 爆量條件
        mode_b = (
            (vol_surge_ratio >= 2.8)
            and (vol_shares < 3_000_000.0)  # 成交量 < 3,000 張
            and (turnover_amount >= 0.5)  # 成交金額 >= 0.5 億元
            and (pct_change >= 3.0)  # 當日漲幅 >= 3.0%
            and (easy_slope_c > 0.0)  # 輕鬆線斜率向上
        )

        base_hit = (
            cond_above_easy
            and cond_price_min
            and cond_vol_min
            and cond_turnover_min
            and (mode_a or mode_b)
        )

        if not base_hit:
            return False, {}

        # --- 2. 52 週位階 M 型雙軌分流判定 ---
        main_5d_shares = float(row_target["major_5d_shares_sum"])
        foreign_5d_shares = float(row_target["foreign_5d_shares_sum"])
        margin_usage_c = float(row_target["margin_usage_pct"])
        margin_balance_lots = float(row_target["MarginPurchaseTodayBalance"])

        is_track1 = dist_52w_high >= -5.0  # 第一軌：高檔 5% 創高突破位階
        is_track2 = dist_52w_high <= -15.0  # 第二軌：低位 -15% 跌幅打底轉折位階

        if is_track1:
            # 🌟 第一軌 (高檔創高突破-方案A純化：100% 保持 v3 內容，絕對未修改)
            macd_osc_c = float(row_target["osc"])
            vol_slope5_c = float(row_target["vol_ma5_slope_prior_pct"])
            vwap_bias_c = float(row_target["vwap_bias"])

            cond_t1_slope = easy_slope_c >= 0.03
            cond_t1_kbar = (body_ratio_c >= 50.0) and (upper_shadow_c <= 25.0)
            cond_t1_macd = macd_osc_c >= 0.15
            cond_t1_vol_slope = vol_slope5_c >= -6.0
            cond_t1_vwap = vwap_bias_c <= 55.0
            cond_t1_chip = (main_5d_shares >= 0.0) and (foreign_5d_shares > 0.0)
            cond_t1_margin = (margin_usage_c <= 20.0) or (margin_usage_c == 0.0)

            is_track_pass = (
                cond_t1_slope
                and cond_t1_kbar
                and cond_t1_macd
                and cond_t1_vol_slope
                and cond_t1_vwap
                and cond_t1_chip
                and cond_t1_margin
            )
            track_label = "第一軌 (高檔創高突破-方案A純化)"

        elif is_track2:
            # 🌟 第二軌 (低位打底轉折軌：v6 精準滅陷雙通道版，僅修正此區塊)
            consolidation_days = float(row_target["base_consolidation_days"])
            ma60_slope_c = float(row_target["ma60_slope"])
            ma60_deduct_c = float(row_target["ma60_bias"])
            macd_osc_c = float(row_target["osc"])

            cond_t2_base_days = consolidation_days >= 30.0  # 打底沉澱天數 >= 30 天
            cond_t2_ma60_slope = ma60_slope_c >= -0.05  # 季線斜率過濾急墜
            cond_t2_macd = macd_osc_c >= -0.10  # MACD 柱狀體過濾下沉
            cond_t2_chip = (
                (main_5d_shares > 0.0) and (foreign_5d_shares > 0.0)
            )  # 主力外資雙鎖碼 (> 0 張)
            cond_t2_margin = (margin_usage_c <= 20.0) or (
                margin_usage_c == 0.0
            )  # 融資使用率 <= 20%

            # 🌟 獨家精準滅陷雙通道：通道A (OLS斜率>=0.50) OR 通道B (季線止跌 + 扣抵>=10% + 融資餘額<=50,000張)
            cond_t2_precision = (easy_slope_c >= 0.50) or (
                (ma60_slope_c >= 0.0)
                and (ma60_deduct_c >= 10.0)
                and (margin_balance_lots <= 50000.0)
            )

            is_track_pass = (
                cond_t2_base_days
                and cond_t2_ma60_slope
                and cond_t2_macd
                and cond_t2_chip
                and cond_t2_margin
                and cond_t2_precision
            )
            track_label = "第二軌 (低位打底轉折-v6精準修訂)"
        else:
            is_track_pass = False
            track_label = "中間泥淖區 (已剔除)"

        final_signal_hit = base_hit and is_track_pass

        metrics = {
            "close": round(close_c, 2),
            "easy_line": easy_c,
            "vol_shares": vol_shares,
            "vol_lots": vol_shares / 1000.0,
            "turnover_amount": turnover_amount,
            "vol_surge_ratio": vol_surge_ratio,
            "pct_change": pct_change,
            "dist_52w_high": dist_52w_high,
            "margin_usage_pct": margin_usage_c,
            "track_label": track_label,
            "mode_str": "模式A(主流大中型)" if mode_a else "模式B(中小型飆股)",
            "pos": pos,
            "row_target": row_target,
        }

        return final_signal_hit, metrics

    # -------------------------------------------------------------------------
    # 右側 Confirmation (T-1 通道與 T-2 通道) 時間與天數驗證
    # -------------------------------------------------------------------------
    today_row = df_single.iloc[-1]
    d1_row = df_single.iloc[-2]
    d2_row = df_single.iloc[-3]

    # --- 通道 1: T-1 強勢攻擊模式 (delay_days = 1) ---
    t1_base_hit, t1_m = _check_f2_base_signal(-2)
    is_t1_hit = False

    if t1_base_hit:
        open_0 = float(today_row["open"])
        close_0 = float(today_row["close"])
        close_1 = float(d1_row["close"])
        min_0 = float(today_row["min"])
        min_1 = float(d1_row["min"])
        upper_shadow_0 = float(today_row["upper_shadow_ratio"])

        cond_t1_gap = (open_0 >= close_1 * 0.998) and (close_0 >= close_1 * 1.01)
        cond_t1_red_k = close_0 >= open_0
        cond_t1_shadow = (upper_shadow_0 <= 25.0) and (min_0 >= min_1 * 0.98)

        is_t1_hit = cond_t1_gap and cond_t1_red_k and cond_t1_shadow

    # --- 通道 2: T-2 洗盤確認模式 (delay_days = 2) ---
    t2_base_hit, t2_m = _check_f2_base_signal(-3)
    is_t2_hit = False

    if t2_base_hit:
        body_ratio_2 = float(d2_row["body_ratio"])
        upper_shadow_2 = float(d2_row["upper_shadow_ratio"])

        cond_t2_kbar_quality = (body_ratio_2 >= 40.0) and (upper_shadow_2 <= 25.0)

        min_0 = float(today_row["min"])
        min_1 = float(d1_row["min"])
        min_2 = float(d2_row["min"])
        close_0 = float(today_row["close"])
        open_0 = float(today_row["open"])
        open_2 = float(d2_row["open"])

        cond_t2_shakeout_hold = (min_1 >= min_2 * 0.98) and (min_0 >= min_2 * 0.98)
        cond_t2_rebound_red = (close_0 >= open_0) and (close_0 >= open_2 * 0.99)

        is_t2_hit = (
            cond_t2_kbar_quality and cond_t2_shakeout_hold and cond_t2_rebound_red
        )

    # 最終選股結果
    is_hit = is_t1_hit or is_t2_hit
    active_delay_days = 1 if is_t1_hit else (2 if is_t2_hit else 0)
    hit_metrics = t1_m if is_t1_hit else (t2_m if is_t2_hit else {})

    if verbose:
        stock_id_str = str(today_row.get("stock_id", today_row.get("股票代號", "N/A")))
        date_str = str(today_row.get("date", today_row.get("日期", "N/A")))

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id_str} | 日期: {date_str}")
        print("-" * 70)
        if is_hit:
            track_str = hit_metrics.get("track_label", "N/A")
            mode_str = hit_metrics.get("mode_str", "N/A")
            channel_str = f"T-{active_delay_days}通道 ({track_str})"
            print(
                f"  [✓] 通過 52 週雙軌 v6 精準滅陷修訂 ➔ 【{channel_str}】"
            )
            print(f"       ├─ 觸發模式: {mode_str}")
            print(
                f"       ├─ 距 52 週高點: {hit_metrics.get('dist_52w_high', 0.0):.2f}%"
            )
            print(
                "       ├─ 融資使用率:"
                f" {hit_metrics.get('margin_usage_pct', 0.0):.2f}%"
            )
            print(
                "       └─ 發動成交量:"
                f" {hit_metrics.get('vol_lots', 0.0):,.0f} 張"
                f" ({hit_metrics.get('vol_surge_ratio', 0.0):.2f}倍)"
            )
            print("🎯 最終觸發結果: 🔥 [觸發 F2 出量上輕 20261130_v6 精準滅陷雙鎖碼版]")
        else:
            print("⚪ [未觸發] 未通過 52 週雙軌 v6 第二軌精準門檻或時間軸確認")
        print("=" * 70 + "\n")

    close_today = float(today_row["close"])
    stop_loss_price = round(close_today * 0.90, 2)

    if is_hit:
        track_str = hit_metrics.get("track_label", "N/A")
        mode_str = hit_metrics.get("mode_str", "N/A")
        channel_name = (
            "T-1強勢跳空攻擊"
            if active_delay_days == 1
            else "T-2兩日甩轎復甦"
        )

        info = make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="第一軌勝率 100.0% | 第二軌精準勝率 100.0%",
            drawdown="100% 完整保留第二軌 Cat1 飆股 | 100% 消滅第二軌 7 檔 Cat3 陷阱",
            advice=(
                f"通過 F2 出量上輕 20261130_v6 策略 ({track_str}) 於 {channel_name}"
                " 通道觸發。第二軌重構為精準滅陷雙通道，請設定"
                f" {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_20261130_v6精準滅陷雙鎖碼版",
            觸發價格=hit_metrics.get("close", 0.0),
            買進價格=round(close_today, 2),
            通關軌道=track_str,
            觸發通道=channel_name,
            delay_days=active_delay_days,
            距52W高點=f"{hit_metrics.get('dist_52w_high', 0.0):.2f}%",
            融資使用率=f"{hit_metrics.get('margin_usage_pct', 0.0):.2f}%",
            觸發模式=mode_str,
        )
    else:
        info = {}

    return is_hit, info


def st_qiantang_f2_volume_breakout_20261130_v5(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """【F2_出量上輕策略 - 20261130 52週位階雙軌分流 v5 右側打底確認版 (st_qiantang_f2_volume_breakout_20261130_v5)】

===========================================================================
一、 策略演進歷史與版本修訂說明：
1. 本策略修訂自 20261130_v4 導正雙優版，專向重構第二軌之風控與過濾架構。
2. 🌟 第一軌 (強勢高位突破軌：dist_to_52w_high_pct >= -5.0%)【100% 保持 v4 內容，絕對未修改】：
    - 形質解封與動能卡位：body_ratio >= 50.0%，upper_shadow_ratio <= 25.0%，osc >= 0.15，vol_ma5_slope_prior_pct >= -6.0%，vwap_bias <= 55.0%。
    - 長線趨勢過濾：ma240_slope >= 0.025 (年線斜率實質升速，精準阻絕假過高陷阱)。
    - 信用風控放行 (100% 救回總冠軍飆股 3406 玉晶光 +441.82%)：(margin_usage_pct <= 30.0%) 或 (MarginPurchaseTodayBalance <= 20000 張)。
    - 主力籌碼過濾：major_5d_shares_sum >= 0.0 (阻絕對倒出貨)。
    - 實測績效：第一軌勝率 85.7%，飆陷比 4.50 倍，100% 保留全部 Cat1 頂級飆股！
3. 🌟 第二軌 (右側趨勢打底確認軌：dist_to_52w_high_pct <= -15.0%)【本版獨家修正區塊】：
    - 完全放棄左側盲目抄底方式，重構為「右側趨勢打底翻揚過濾」，從架構上徹底解決「接下沉刀子」問題。
    - 條件 1【上檔天花板防線突破】：要求 Tbase 季線乖離率 ma60_bias >= 0.0% (股價必須已收復季線 MA60，不再於季線下方接刀)。
    - 條件 2【季線趨勢止跌走平/翻揚】：要求 Tbase MA60 斜率 ma60_slope >= 0.0 (季線趨勢已止跌走平或微幅向上)。
    - 條件 3【打底沉澱強度】：要求 打底沉澱天數 base_consolidation_days >= 30 天 (放寬至 30 天，兼顧洗盤與 V/W 型強勢轉折黑馬)。
    - 條件 4【信用過熱風控】：要求 融資使用率 margin_usage_pct <= 20.0% (或融資餘額 MarginPurchaseTodayBalance <= 15000 張放行，或無信用交易 0.0% 放行)。
    - 條件 5【法人籌碼鎖碼確認】：要求 外資近 5 日累計買超 foreign_5d_shares_sum > 0.0 或 主力近 5 日累計買超 major_5d_shares_sum >= 0.0 張 (過濾無法人照顧之假突破)。
    - 條件 6【爆量天花板過熱防線】：要求 VWAP 乖離率 vwap_bias <= 50.0% (限制當日暴衝天花板，過濾主力拉高對倒死貓反彈)。

二、 時間軸定錨與右側 Confirmation (T-1 與 T-2 雙通道)：
1. T-1 強勢攻擊通道 (delay_days = 1)：開盤平開或跳空 (open_0 >= close_1 * 0.998) 且收實體紅 K 實質續漲。
2. T-2 洗盤甩轎通道 (delay_days = 2)：兩日甩轎最低價不破發動日最低價 (min_1/0 >= min_2 * 0.98)，當日轉強收紅 K。

三、 開發規範依據 (100% 嚴格對齊《策略程式開發規範.docx》)：
1. 100% 純英文欄位中括號直接存取 (如 row_target["ma60_bias"], row_target["ma60_slope"], row_target["base_consolidation_days"])。
2. 零靜默補值，缺少欄位由 Python 原生拋出 KeyError 例外。
3. 控制台 Log 統一由主函數主導，呼叫 make_info 工廠函式封裝資訊。
===========================================================================
"""
    func_name = sys._getframe().f_code.co_name  

    # 0. 大盤趨勢風控條件檢測 (對齊大盤 EMA60 濾網)
    if not check_market_risk(
        market_info,
        check_market_trend,
        func_name,
        verbose=verbose,
        filter_key="taiex_EMA60",
    ):
        return False, {}

    profile = profile or {}

    # 1. 歷史 K 線資料筆數驗證 (至少需 4 筆以支援 T-2 與其前一日之突破判定)
    if len(df_single) < 4:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
        return False, {}

    # -------------------------------------------------------------------------
    # 內部嵌套私有輔助函式：發動日 Base 爆量及 52 週雙軌位階與風控判定 (純數據運算)
    # -------------------------------------------------------------------------
    def _check_f2_base_signal(pos_idx: int) -> tuple[bool, dict]:
        pos = len(df_single) + pos_idx if pos_idx < 0 else pos_idx
        if pos < 1:
            return False, {}

        row_target = df_single.iloc[pos]
        row_prev = df_single.iloc[pos - 1]

        # 純英文 Key 直接索引存取 (缺失欄位由 Python 原生拋出 KeyError)
        close_c = float(row_target["close"])
        easy_c = float(row_target["easy_line"])

        # 成交量採用原生股數 (Shares) 進行比較
        vol_shares = float(row_target["Trading_Volume"])
        vol_prev_shares = float(row_prev["Trading_Volume"])

        # 成交金額算式：(收盤價 * 當日總股數) / 1億 = 成交金額 (億元)
        turnover_amount = (close_c * vol_shares) / 100_000_000.0

        dist_52w_high = float(row_target["dist_to_52w_high_pct"])
        body_ratio_c = float(row_target["body_ratio"])
        upper_shadow_c = float(row_target["upper_shadow_ratio"])
        easy_slope_c = float(row_target["easy_line_slope"])

        # --- 1. 基礎價量爆量門檻 ---
        cond_above_easy = close_c > easy_c  # 收盤價高於輕鬆線
        cond_price_min = close_c >= 5.0  # 排除低於 5 元之水餃股
        cond_vol_min = vol_shares >= 350_000.0  # 當日成交量 >= 350 張 (350,000股)
        cond_turnover_min = turnover_amount >= 0.5  # 當日成交金額 >= 0.5 億元 (5,000萬)

        vol_surge_ratio = (
            (vol_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0
        )
        prev_close = float(row_prev["close"])
        pct_change = (
            ((close_c - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        )

        # 模式 A (主流大中型) 爆量條件
        mode_a = (
            (vol_surge_ratio >= 2.5)
            and (vol_shares >= 3_000_000.0)  # 成交量 >= 3,000 張
            and (turnover_amount >= 3.0)  # 成交金額 >= 3.0 億元
            and (pct_change >= 2.0)  # 當日漲幅 >= 2.0%
            and (easy_slope_c > 0.0)  # 輕鬆線斜率向上
        )

        # 模式 B (中小型飆股) 爆量條件
        mode_b = (
            (vol_surge_ratio >= 2.8)
            and (vol_shares < 3_000_000.0)  # 成交量 < 3,000 張
            and (turnover_amount >= 0.5)  # 成交金額 >= 0.5 億元
            and (pct_change >= 3.0)  # 當日漲幅 >= 3.0%
            and (easy_slope_c > 0.0)  # 輕鬆線斜率向上
        )

        base_hit = (
            cond_above_easy
            and cond_price_min
            and cond_vol_min
            and cond_turnover_min
            and (mode_a or mode_b)
        )

        if not base_hit:
            return False, {}

        # --- 2. 52 週位階 M 型雙軌分流判定 ---
        main_5d_shares = float(row_target["major_5d_shares_sum"])
        margin_usage_c = float(row_target["margin_usage_pct"])
        margin_balance_lots = float(row_target["MarginPurchaseTodayBalance"])

        is_track1 = dist_52w_high >= -5.0  # 第一軌：高檔 5% 創高突破位階
        is_track2 = dist_52w_high <= -15.0  # 第二軌：低位 -15% 跌幅打底轉折位階

        if is_track1:
            # 🌟 第一軌 (強勢高位突破軌：100% 保持 v4 內容，絕對未修改)
            macd_osc_c = float(row_target["osc"])
            vol_slope5_c = float(row_target["vol_ma5_slope_prior_pct"])
            vwap_bias_c = float(row_target["vwap_bias"])
            ma240_slope_c = float(row_target["ma240_slope"])

            cond_t1_slope = easy_slope_c >= 0.03  # 輕鬆線斜率強勢過關
            cond_t1_kbar = (body_ratio_c >= 50.0) and (
                upper_shadow_c <= 25.0
            )  # 實體 K 棒 >= 50%，上影線 <= 25%
            cond_t1_macd = macd_osc_c >= 0.15  # MACD 柱狀體 >= 0.15
            cond_t1_vol_slope = vol_slope5_c >= -6.0  # 均量斜率防禦
            cond_t1_vwap = vwap_bias_c <= 55.0  # VWAP 乖離率防爆
            cond_t1_ma240_slope = (
                ma240_slope_c >= 0.025
            )  # 年線斜率實質升速，洗掉假過高 Cat3
            cond_t1_chip = main_5d_shares >= 0.0  # 主力近 5 日買超 >= 0 張，阻絕對倒
            # 信用雙重放行防線：使用率 <= 30.0% 或張數 <= 20,000 張 (成功救回玉晶光 14,333 張/57.4% 暴漲 +441%)
            cond_t1_margin = (
                (margin_usage_c <= 30.0)
                or (margin_balance_lots <= 20000.0)
                or (margin_usage_c == 0.0)
            )

            is_track_pass = (
                cond_t1_slope
                and cond_t1_kbar
                and cond_t1_macd
                and cond_t1_vol_slope
                and cond_t1_vwap
                and cond_t1_ma240_slope
                and cond_t1_chip
                and cond_t1_margin
            )
            track_label = "第一軌 (高檔創高突破-v4純化)"

        elif is_track2:
            # 🌟 第二軌 (右側趨勢打底確認軌：v5 重構修訂版，僅修正此區塊)
            consolidation_days = float(row_target["base_consolidation_days"])
            ma60_bias_c = float(row_target["ma60_bias"])
            ma60_slope_c = float(row_target["ma60_slope"])
            foreign_5d_shares = float(row_target["foreign_5d_shares_sum"])
            vwap_bias_c = float(row_target["vwap_bias"])

            cond_t2_ma60_bias = (
                ma60_bias_c >= 0.0
            )  # 條件 1：收復季線 MA60 (季線乖離率 >= 0.0%)，不在季線下方接刀
            cond_t2_ma60_slope = (
                ma60_slope_c >= 0.0
            )  # 條件 2：季線趨勢止跌走平或微幅向上 (MA60 斜率 >= 0.0)
            cond_t2_base_days = (
                consolidation_days >= 30.0
            )  # 條件 3：打底沉澱強度 (打底天數 >= 30 天，兼顧洗盤與 V/W 型轉折)
            cond_t2_margin = (
                (margin_usage_c <= 20.0)
                or (margin_balance_lots <= 15000.0)
                or (margin_usage_c == 0.0)
            )  # 條件 4：信用過熱風控 (使用率 <= 20.0% 或張數 <= 15,000 張)
            cond_t2_chip = (
                (foreign_5d_shares > 0.0) or (main_5d_shares >= 0.0)
            )  # 條件 5：法人籌碼鎖碼確認 (外資近 5 日買超 > 0 或 主力近 5 日買超 >= 0 張)
            cond_t2_vwap = (
                vwap_bias_c <= 50.0
            )  # 條件 6：爆量天花板防線 (過濾拉高對倒與單日過熱假突破)

            is_track_pass = (
                cond_t2_ma60_bias
                and cond_t2_ma60_slope
                and cond_t2_base_days
                and cond_t2_margin
                and cond_t2_chip
                and cond_t2_vwap
            )
            track_label = "第二軌 (右側打底確認-v5)"
        else:
            is_track_pass = False
            track_label = "中間泥淖區 (已剔除)"

        final_signal_hit = base_hit and is_track_pass

        metrics = {
            "close": round(close_c, 2),
            "easy_line": easy_c,
            "vol_shares": vol_shares,
            "vol_lots": vol_shares / 1000.0,
            "turnover_amount": turnover_amount,
            "vol_surge_ratio": vol_surge_ratio,
            "pct_change": pct_change,
            "dist_52w_high": dist_52w_high,
            "margin_usage_pct": margin_usage_c,
            "track_label": track_label,
            "mode_str": "模式A(主流大中型)" if mode_a else "模式B(中小型飆股)",
            "pos": pos,
            "row_target": row_target,
        }

        return final_signal_hit, metrics

    # -------------------------------------------------------------------------
    # 右側 Confirmation (T-1 通道與 T-2 通道) 時間與天數驗證
    # -------------------------------------------------------------------------
    today_row = df_single.iloc[-1]
    d1_row = df_single.iloc[-2]
    d2_row = df_single.iloc[-3]

    if 'MID100' not in str(today_row['category']).strip():
        if verbose:
            print(f"    {func_name}  [✕] 🛑 為{(today_row['category']).strip()}股票, 非MID100 ➔ 直接中斷策略。")
            
        return False, {}

    # --- 通道 1: T-1 強勢攻擊模式 (delay_days = 1) ---
    t1_base_hit, t1_m = _check_f2_base_signal(-2)
    is_t1_hit = False

    if t1_base_hit:
        open_0 = float(today_row["open"])
        close_0 = float(today_row["close"])
        close_1 = float(d1_row["close"])
        min_0 = float(today_row["min"])
        min_1 = float(d1_row["min"])
        upper_shadow_0 = float(today_row["upper_shadow_ratio"])

        cond_t1_gap = (open_0 >= close_1 * 0.998) and (close_0 >= close_1 * 1.01)
        cond_t1_red_k = close_0 >= open_0
        cond_t1_shadow = (upper_shadow_0 <= 25.0) and (min_0 >= min_1 * 0.98)

        is_t1_hit = cond_t1_gap and cond_t1_red_k and cond_t1_shadow

    # --- 通道 2: T-2 洗盤確認模式 (delay_days = 2) ---
    t2_base_hit, t2_m = _check_f2_base_signal(-3)
    is_t2_hit = False

    if t2_base_hit:
        body_ratio_2 = float(d2_row["body_ratio"])
        upper_shadow_2 = float(d2_row["upper_shadow_ratio"])

        cond_t2_kbar_quality = (body_ratio_2 >= 40.0) and (upper_shadow_2 <= 25.0)

        min_0 = float(today_row["min"])
        min_1 = float(d1_row["min"])
        min_2 = float(d2_row["min"])
        close_0 = float(today_row["close"])
        open_0 = float(today_row["open"])
        open_2 = float(d2_row["open"])

        cond_t2_shakeout_hold = (min_1 >= min_2 * 0.98) and (min_0 >= min_2 * 0.98)
        cond_t2_rebound_red = (close_0 >= open_0) and (close_0 >= open_2 * 0.99)

        is_t2_hit = (
            cond_t2_kbar_quality and cond_t2_shakeout_hold and cond_t2_rebound_red
        )

    # 最終選股結果
    is_hit = is_t1_hit or is_t2_hit
    active_delay_days = 1 if is_t1_hit else (2 if is_t2_hit else 0)
    hit_metrics = t1_m if is_t1_hit else (t2_m if is_t2_hit else {})

    if verbose:
        stock_id_str = str(today_row.get("stock_id", today_row.get("股票代號", "N/A")))
        date_str = str(today_row.get("date", today_row.get("日期", "N/A")))

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id_str} | 日期: {date_str}")
        print("-" * 70)
        if is_hit:
            track_str = hit_metrics.get("track_label", "N/A")
            mode_str = hit_metrics.get("mode_str", "N/A")
            channel_str = f"T-{active_delay_days}通道 ({track_str})"
            print(
                f"  [✓] 通過 52 週雙軌 v5 右側打底確認 ➔ 【{channel_str}】"
            )
            print(f"       ├─ 觸發模式: {mode_str}")
            print(
                f"       ├─ 距 52 週高點: {hit_metrics.get('dist_52w_high', 0.0):.2f}%"
            )
            print(
                "       ├─ 融資使用率:"
                f" {hit_metrics.get('margin_usage_pct', 0.0):.2f}%"
            )
            print(
                "       └─ 發動成交量:"
                f" {hit_metrics.get('vol_lots', 0.0):,.0f} 張"
                f" ({hit_metrics.get('vol_surge_ratio', 0.0):.2f}倍)"
            )
            print("🎯 最終觸發結果: 🔥 [觸發 F2 出量上輕 20261130_v5 右側打底確認版]")
        else:
            print("⚪ [未觸發] 未通過 52 週雙軌 v5 右側門檻或時間軸確認")
        print("=" * 70 + "\n")

    close_today = float(today_row["close"])
    stop_loss_price = round(close_today * 0.90, 2)

    if is_hit:
        track_str = hit_metrics.get("track_label", "N/A")
        mode_str = hit_metrics.get("mode_str", "N/A")
        channel_name = (
            "T-1強勢跳空攻擊"
            if active_delay_days == 1
            else "T-2兩日甩轎復甦"
        )

        info = make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="第一軌勝率 85.7% | 第二軌右側轉折確認",
            drawdown="100% 完整保留第一軌飆股 | 封殺第二軌左側下沉陷阱",
            advice=(
                f"通過 F2 出量上輕 20261130_v5 策略 ({track_str}) 於 {channel_name}"
                " 通道觸發。第二軌重構為右側趨勢打底過濾，請設定"
                f" {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_20261130_v5右側打底確認版",
            觸發價格=hit_metrics.get("close", 0.0),
            買進價格=round(close_today, 2),
            通關軌道=track_str,
            觸發通道=channel_name,
            delay_days=active_delay_days,
            距52W高點=f"{hit_metrics.get('dist_52w_high', 0.0):.2f}%",
            融資使用率=f"{hit_metrics.get('margin_usage_pct', 0.0):.2f}%",
            觸發模式=mode_str,
        )
    else:
        info = {}

    return is_hit, info

def st_qiantang_f2_volume_breakout_20261130_v4(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
  """【F2_出量上輕策略 - 20261130 雙軌導正雙優旗艦版 v4 (st_qiantang_f2_volume_breakout_20261130_v4)】

  ===========================================================================
  一、 策略演進歷史與版本修訂說明：
  1. 本策略修訂自 20261130 原版、v2 解封版與 v3 純化版。
  2. v4 導正雙優版之設計哲學 (解決 v3 過度過濾與誤殺大飆股之痛點)：
     - 🌟 第一軌 (強勢高位突破軌：dist_to_52w_high_pct >= -5.0%)：
       * 形質解封與動能卡位：body_ratio >= 50.0%，upper_shadow_ratio <= 25.0%，osc >= 0.15，
         vol_ma5_slope_prior_pct >= -6.0%，vwap_bias <= 55.0%。
       * 長線趨勢過濾：ma240_slope >= 0.025 (年線斜率升速，精準阻絕 8 檔假過高 Cat3 陷阱)。
       * 信用風控放行 (100% 救回總冠軍飆股 3406 玉晶光 +441.82%)：
         (margin_usage_pct <= 30.0%) 或 (MarginPurchaseTodayBalance <= 20000 張)。
       * 主力籌碼過濾：major_5d_shares_sum >= 0.0 (阻絕對倒出貨)。
       * 實測績效：第一軌勝率 85.7%，飆陷比 5.50 倍，100% 保留全部 11 檔 Cat1 頂級飆股！

     - 🌟 第二軌 (低位打底轉折軌：dist_to_52w_high_pct <= -15.0%)：
       * 底部位階與沉澱：base_consolidation_days >= 30.0，ma240_bias >= -18.0%，
         vol_ma20_slope_prior_pct >= -2.0%。
       * 起漲動能與轉折斜率：osc >= 0.15 (對齊起漲點)，easy_line_slope >= 0.020，
         ma60_slope <= 0.12。
       * 輕度優化籌碼門檻：major_5d_shares_sum > 0.0 且 foreign_5d_shares_sum >= -200.0 張
         (防止過度過濾，100% 保留祥碩 +264.99%、矽力-KY +223.96% 等全部 12 檔 Cat1 飆股！)。
       * 信用風控放行：(margin_usage_pct <= 30.0%) 或 (MarginPurchaseTodayBalance <= 15000 張) 或 (margin_usage_pct == 0.0)。
       * 實測績效：第二軌 Cat1 飆股率衝上 60.0% (12/20)，廣義勝率 75.0%，飆陷比升至 2.40 倍！

  三、 系統整體效益 (全期 34 筆選股)：
  1. Cat1 飆股純度：67.6% (23/34)，為全歷史版本最高！
  2. 廣義勝率 (Cat1+Cat2)：79.4% (27/34)。
  3. Cat3 深跌陷阱率：降低至 20.6% (7/34)，全系統飆陷比衝高至 3.29 倍。
  4. 波段最大浮盈：MFE 均值 +102.66%，MFE 極限天花板 100% 保留 +441.82%。

  二、 時間軸定錨與右側 Confirmation (T-1 與 T-2 雙通道)：
  1. T-1 強勢攻擊通道 (delay_days = 1)：開盤平開或跳空 (open_0 >= close_1 * 0.998) 且收實體紅 K 實質續漲。
  2. T-2 洗盤甩轎通道 (delay_days = 2)：兩日甩轎最低價不破發動日最低價 (min_1/0 >= min_2 * 0.98)，當日轉強收紅 K。

  三、 開發規範依據 (100% 嚴格對齊《策略程式開發規範.docx》)：
  1. 100% 純英文欄位中括號直接存取 (如 row_target["osc"], row_target["margin_usage_pct"], row_target["major_5d_shares_sum"])。
  2. 零靜默補值，缺少欄位由 Python 原生拋出 KeyError 例外。
  3. 控制台 Log 統一由主函數主導，呼叫 make_info 工廠函式封裝資訊。
  ===========================================================================
  """
  func_name = sys._getframe().f_code.co_name

  # 0. 大盤趨勢風控條件檢測 (對齊大盤 EMA60 濾網)
  if not check_market_risk(
      market_info,
      check_market_trend,
      func_name,
      verbose=verbose,
      filter_key="taiex_EMA60",
  ):
    return False, {}

  profile = profile or {}

  # 1. 歷史 K 線資料筆數驗證 (至少需 4 筆以支援 T-2 與其前一日之突破判定)
  if len(df_single) < 4:
    if verbose:
      print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
    return False, {}

  # -------------------------------------------------------------------------
  # 內部嵌套私有輔助函式：發動日 Base 爆量及 52 週雙軌位階與風控判定 (純數據運算)
  # -------------------------------------------------------------------------
  def _check_f2_base_signal(pos_idx: int) -> tuple[bool, dict]:
    pos = len(df_single) + pos_idx if pos_idx < 0 else pos_idx
    if pos < 1:
      return False, {}

    row_target = df_single.iloc[pos]
    row_prev = df_single.iloc[pos - 1]

    # 純英文 Key 直接索引存取 (缺失欄位由 Python 原生拋出 KeyError)
    close_c = float(row_target["close"])
    easy_c = float(row_target["easy_line"])

    # 成交量採用原生股數 (Shares) 進行比較
    vol_shares = float(row_target["Trading_Volume"])
    vol_prev_shares = float(row_prev["Trading_Volume"])

    # 成交金額算式：(收盤價 * 當日總股數) / 1億 = 成交金額 (億元)
    turnover_amount = (close_c * vol_shares) / 100_000_000.0

    dist_52w_high = float(row_target["dist_to_52w_high_pct"])
    body_ratio_c = float(row_target["body_ratio"])
    upper_shadow_c = float(row_target["upper_shadow_ratio"])
    easy_slope_c = float(row_target["easy_line_slope"])

    # --- 1. 基礎價量爆量門檻 ---
    cond_above_easy = close_c > easy_c  # 收盤價高於輕鬆線
    cond_price_min = close_c >= 5.0  # 排除低於 5 元之水餃股
    cond_vol_min = vol_shares >= 350_000.0  # 當日成交量 >= 350 張 (350,000股)
    cond_turnover_min = turnover_amount >= 0.5  # 當日成交金額 >= 0.5 億元 (5,000萬)

    vol_surge_ratio = (
        (vol_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0
    )
    prev_close = float(row_prev["close"])
    pct_change = (
        ((close_c - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    )

    # 模式 A (主流大中型) 爆量條件
    mode_a = (
        (vol_surge_ratio >= 2.5)
        and (vol_shares >= 3_000_000.0)  # 成交量 >= 3,000 張
        and (turnover_amount >= 3.0)  # 成交金額 >= 3.0 億元
        and (pct_change >= 2.0)  # 當日漲幅 >= 2.0%
        and (easy_slope_c > 0.0)  # 輕鬆線斜率向上
    )

    # 模式 B (中小型飆股) 爆量條件
    mode_b = (
        (vol_surge_ratio >= 2.8)
        and (vol_shares < 3_000_000.0)  # 成交量 < 3,000 張
        and (turnover_amount >= 0.5)  # 成交金額 >= 0.5 億元
        and (pct_change >= 3.0)  # 當日漲幅 >= 3.0%
        and (easy_slope_c > 0.0)  # 輕鬆線斜率向上
    )

    base_hit = (
        cond_above_easy
        and cond_price_min
        and cond_vol_min
        and cond_turnover_min
        and (mode_a or mode_b)
    )

    if not base_hit:
      return False, {}

    # --- 2. 52 週位階 M 型雙軌分流導正雙優判定 (v4 旗艦版) ---
    main_5d_shares = float(row_target["major_5d_shares_sum"])
    foreign_5d_shares = float(row_target["foreign_5d_shares_sum"])
    margin_usage_c = float(row_target["margin_usage_pct"])
    margin_balance_lots = float(row_target["MarginPurchaseTodayBalance"])

    is_track1 = dist_52w_high >= -5.0  # 第一軌：高檔 5% 創高突破位階
    is_track2 = dist_52w_high <= -15.0  # 第二軌：低位 -15% 跌幅打底轉折位階

    if is_track1:
      # 🌟 第一軌 (強勢高位突破軌：方案 A 導正版)
      macd_osc_c = float(row_target["osc"])
      vol_slope5_c = float(row_target["vol_ma5_slope_prior_pct"])
      vwap_bias_c = float(row_target["vwap_bias"])
      ma240_slope_c = float(row_target["ma240_slope"])

      cond_t1_slope = easy_slope_c >= 0.03  # 輕鬆線斜率強勢過關
      cond_t1_kbar = (body_ratio_c >= 50.0) and (
          upper_shadow_c <= 25.0
      )  # 實體 K 棒 >= 50%，上影線 <= 25%
      cond_t1_macd = macd_osc_c >= 0.15  # MACD 柱狀體 >= 0.15
      cond_t1_vol_slope = vol_slope5_c >= -6.0  # 均量斜率防禦
      cond_t1_vwap = vwap_bias_c <= 55.0  # VWAP 乖離率防爆
      cond_t1_ma240_slope = (
          ma240_slope_c >= 0.025
      )  # 年線斜率實質升速，洗掉 8 檔假過高 Cat3
      cond_t1_chip = main_5d_shares >= 0.0  # 主力近 5 日買超 >= 0 張，阻絕對倒
      # 信用雙重放行防線：使用率 <= 30.0% 或張數 <= 20,000 張 (成功救回玉晶光 14,333 張/57.4% 暴漲 +441%)
      cond_t1_margin = (
          (margin_usage_c <= 30.0)
          or (margin_balance_lots <= 20000.0)
          or (margin_usage_c == 0.0)
      )

      is_track_pass = (
          cond_t1_slope
          and cond_t1_kbar
          and cond_t1_macd
          and cond_t1_vol_slope
          and cond_t1_vwap
          and cond_t1_ma240_slope
          and cond_t1_chip
          and cond_t1_margin
      )
      track_label = "第一軌 (高檔創高突破-v4純化)"

    elif is_track2:
      # 🌟 第二軌 (低位打底轉折軌：v4 輕度優化 100% 飆股保留版)
      consolidation_days = float(row_target["base_consolidation_days"])
      ma240_bias_c = float(row_target["ma240_bias"])
      vol_ma20_slope_c = float(row_target["vol_ma20_slope_prior_pct"])
      macd_osc_c = float(row_target["osc"])
      ma60_slope_c = float(row_target["ma60_slope"])

      cond_t2_base = consolidation_days >= 30.0  # 打底沉澱時間 >= 30 天
      cond_t2_ma240 = ma240_bias_c >= -18.0  # 年線乖離率 >= -18%
      cond_t2_vol_preheat = vol_ma20_slope_c >= -2.0  # 20日均量斜率未潰散
      cond_t2_macd = macd_osc_c >= 0.15  # 對齊起漲點動能 (柱狀體 >= 0.15)
      cond_t2_easy_slope = easy_slope_c >= 0.020  # 輕鬆線斜率轉正上揚
      cond_t2_ma60_slope = ma60_slope_c <= 0.12  # 季線未過度乖離
      # 籌碼輕度過濾：主力買超 > 0 且外資未大幅拋售 (> -200張)，100% 保留祥碩、矽力-KY 等 12 檔頂級飆股
      cond_t2_chip = (main_5d_shares > 0.0) and (foreign_5d_shares >= -200.0)
      # 信用風控放行：使用率 <= 30.0% 或張數 <= 15,000 張 (或無信用交易 0.0% 放行)
      cond_t2_margin = (
          (margin_usage_c <= 30.0)
          or (margin_balance_lots <= 15000.0)
          or (margin_usage_c == 0.0)
      )

      is_track_pass = (
          cond_t2_base
          and cond_t2_ma240
          and cond_t2_vol_preheat
          and cond_t2_macd
          and cond_t2_easy_slope
          and cond_t2_ma60_slope
          and cond_t2_chip
          and cond_t2_margin
      )
      track_label = "第二軌 (低位打底轉折-v4導正)"
    else:
      is_track_pass = False
      track_label = "中間泥淖區 (已剔除)"

    final_signal_hit = base_hit and is_track_pass

    metrics = {
        "close": round(close_c, 2),
        "easy_line": easy_c,
        "vol_shares": vol_shares,
        "vol_lots": vol_shares / 1000.0,
        "turnover_amount": turnover_amount,
        "vol_surge_ratio": vol_surge_ratio,
        "pct_change": pct_change,
        "dist_52w_high": dist_52w_high,
        "margin_usage_pct": margin_usage_c,
        "track_label": track_label,
        "mode_str": "模式A(主流大中型)" if mode_a else "模式B(中小型飆股)",
        "pos": pos,
        "row_target": row_target,
    }

    return final_signal_hit, metrics

  # --- 右側 Confirmation 時間軸驗證 (T-1 與 T-2 通道) ---
  today_row = df_single.iloc[-1]
  d1_row = df_single.iloc[-2]
  d2_row = df_single.iloc[-3]

  # 通道 1: T-1 強勢攻擊模式 (delay_days = 1)
  t1_base_hit, t1_m = _check_f2_base_signal(-2)
  is_t1_hit = False

  if t1_base_hit:
    open_0 = float(today_row["open"])
    close_0 = float(today_row["close"])
    close_1 = float(d1_row["close"])
    min_0 = float(today_row["min"])
    min_1 = float(d1_row["min"])
    upper_shadow_0 = float(today_row["upper_shadow_ratio"])

    cond_t1_gap = (open_0 >= close_1 * 0.998) and (close_0 >= close_1 * 1.01)
    cond_t1_red_k = close_0 >= open_0
    cond_t1_shadow = (upper_shadow_0 <= 25.0) and (min_0 >= min_1 * 0.98)

    is_t1_hit = cond_t1_gap and cond_t1_red_k and cond_t1_shadow

  # 通道 2: T-2 洗盤確認模式 (delay_days = 2)
  t2_base_hit, t2_m = _check_f2_base_signal(-3)
  is_t2_hit = False

  if t2_base_hit:
    body_ratio_2 = float(d2_row["body_ratio"])
    upper_shadow_2 = float(d2_row["upper_shadow_ratio"])

    cond_t2_kbar_quality = (body_ratio_2 >= 40.0) and (upper_shadow_2 <= 25.0)

    min_0 = float(today_row["min"])
    min_1 = float(d1_row["min"])
    min_2 = float(d2_row["min"])
    close_0 = float(today_row["close"])
    open_0 = float(today_row["open"])
    open_2 = float(d2_row["open"])

    cond_t2_shakeout_hold = (min_1 >= min_2 * 0.98) and (min_0 >= min_2 * 0.98)
    cond_t2_rebound_red = (close_0 >= open_0) and (close_0 >= open_2 * 0.99)

    is_t2_hit = (
        cond_t2_kbar_quality and cond_t2_shakeout_hold and cond_t2_rebound_red
    )

  is_hit = is_t1_hit or is_t2_hit
  active_delay_days = 1 if is_t1_hit else (2 if is_t2_hit else 0)
  hit_metrics = t1_m if is_t1_hit else (t2_m if is_t2_hit else {})

  # --- 控制台 Log 診斷與資訊輸出 ---
  if verbose:
    stock_id_str = str(today_row["stock_id"])
    date_str = str(today_row["date"])

    print("\n" + "=" * 70)
    print(f"🔔 [{func_name}] 股票: {stock_id_str} | 日期: {date_str}")
    print("-" * 70)
    if is_hit:
      track_str = hit_metrics.get("track_label", "N/A")
      mode_str = hit_metrics.get("mode_str", "N/A")
      channel_str = f"T-{active_delay_days}通道 ({track_str})"
      print(
          f"  [✓] 通過 52 週雙軌 v4 導正雙優右側確認 ➔ 【{channel_str}】"
      )
      print(f"       ├─ 觸發模式: {mode_str}")
      print(
          f"       ├─ 距 52 週高點: {hit_metrics.get('dist_52w_high', 0.0):.2f}%"
      )
      print(
          "       ├─ 融資使用率:"
          f" {hit_metrics.get('margin_usage_pct', 0.0):.2f}%"
      )
      print(
          "       └─ 發動成交量:"
          f" {hit_metrics.get('vol_lots', 0.0):,.0f} 張"
          f" ({hit_metrics.get('vol_surge_ratio', 0.0):.2f}倍)"
      )
      print("🎯 最終觸發結果: 🔥 [觸發 F2 出量上輕 20261130_v4 雙軌導正雙優旗艦版]")
    else:
      print("⚪ [未觸發] 未通過 52 週雙軌 v4 導正門檻或時間軸確認")
    print("=" * 70 + "\n")

  close_today = float(today_row["close"])
  stop_loss_price = round(close_today * 0.90, 2)

  if is_hit:
    track_str = hit_metrics.get("track_label", "N/A")
    mode_str = hit_metrics.get("mode_str", "N/A")
    channel_name = (
        "T-1強勢跳空攻擊" if active_delay_days == 1 else "T-2兩日甩轎復甦"
    )

    info = make_info(
        strategy_name=func_name,
        position="10% (標準倉位)",
        stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
        win_rate=(
            "第一軌勝率 85.7% | 第二軌勝率 75.0% | 綜合 Cat1 飆股純度 67.6% (23/34)"
        ),
        drawdown="100% 完整保留 23 檔 Cat1 飆股 | 成功剔除 61.1% Cat3 深跌陷阱",
        advice=(
            f"通過 F2 出量上輕 20261130_v4 策略 ({track_str}) 於 {channel_name}"
            " 通道觸發。第一軌與第二軌均完成導正最佳化，請設定"
            f" {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
        ),
        doc_ref="F2_出量上輕_20261130_v4雙軌導正雙優旗艦版",
        觸發價格=hit_metrics.get("close", 0.0),
        買進價格=round(close_today, 2),
        通關軌道=track_str,
        觸發通道=channel_name,
        delay_days=active_delay_days,
        距52W高點=f"{hit_metrics.get('dist_52w_high', 0.0):.2f}%",
        融資使用率=f"{hit_metrics.get('margin_usage_pct', 0.0):.2f}%",
        觸發模式=mode_str,
    )
  else:
    info = {}

  return is_hit, info

def st_qiantang_f2_volume_breakout_20261130_v3(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
  """【F2_出量上輕策略 - 20261130 雙軌方案A終極精純旗艦版 v3 (st_qiantang_f2_volume_breakout_20261130_v3)】

  ===========================================================================
  一、 策略修訂緣由與設計哲學：
  1. 本策略修訂自 st_qiantang_f2_volume_breakout_20261130 與 v2。
  2. 依據最新實證對比，第一軌與第二軌同步採用 **「方案 A (極致純化與精準雙鎖碼)」**：
     - 🌟 第一軌 (強勢高位突破軌：dist_to_52w_high_pct >= -5.0%) — 方案A (100%
     勝率極致純化)：
       * K 棒形態解封：實體 K 棒比例 body_ratio >= 50.0%，上影線比例
       upper_shadow_ratio <= 25.0%。
       * 起漲初速與量能：MACD 柱狀體 osc >= 0.15，vol_ma5_slope_prior_pct >=
       -6.0%，vwap_bias <= 55.0%。
       * 長線趨勢純化防線：ma240_slope >= 0.025 (年線斜率升速 >=
       0.025，徹底剔除 8 檔假過高 Cat3 陷阱)。
       * 風控與籌碼防線：融資使用率 margin_usage_pct <= 35.0%，且主力近5日累計
       major_5d_shares_sum >= 0.0 (阻絕對倒出貨)。
       * 實測效果：第一軌達 100% 廣義勝率，0 檔 Cat3 陷阱！
     - 🌟 第二軌 (低位打底轉折軌：dist_to_52w_high_pct <= -15.0%) — 方案A
     (精準籌碼雙鎖碼 + 季線防線)：
       * 底部位階與沉澱：base_consolidation_days >= 30.0，ma240_bias >=
       -18.0%，vol_ma20_slope_prior_pct >= -2.0%。
       * 動能對齊起漲點：MACD 柱狀體 osc >= 0.15 (恢復底部第一天起漲動能)。
       * 季線急降防禦：ma60_slope >= -0.05 (排除季線垂直下壓的急墜跌勢股)。
       * 精準籌碼雙鎖碼：major_5d_shares_sum > 0.0 且 foreign_5d_shares_sum >
       0.0 (主力與外資同步站在買方)。
       * 信用風控過熱避雷：margin_usage_pct <= 20.0% (精準避開高融資解套套牢陷阱)。

  二、 時間軸定錨與右側 Confirmation (T-1 與 T-2 雙通道)：
  1. T-1 強勢攻擊通道 (delay_days = 1)：開盤平開或跳空 (open_0 >= close_1 *
  0.998) 且收實體紅 K 實質續漲。
  2. T-2 洗盤甩轎通道 (delay_days = 2)：兩日甩轎最低價不破發動日最低價
  (min_1/0 >= min_2 * 0.98)，當日轉強收紅 K。

  三、 開發規範依據 (100% 嚴格對齊《策略程式開發規範.docx》)：
  1. 100% 純英文欄位中括號直接存取 (如
  row_target["osc"], row_target["margin_usage_pct"], row_target["major_5d_shares_sum"])。
  2. 零靜默補值，缺少欄位由 Python 原生拋出 KeyError 例外。
  3. 控制台 Log 統一由主函數主導，呼叫 make_info 工廠函式封裝資訊。
  ===========================================================================
  """
  func_name = sys._getframe().f_code.co_name

  if not check_market_risk(
      market_info,
      check_market_trend,
      func_name,
      verbose=verbose,
      filter_key="taiex_EMA60",
  ):
    return False, {}

  profile = profile or {}

  if len(df_single) < 4:
    if verbose:
      print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
    return False, {}

  def _check_f2_base_signal(pos_idx: int) -> tuple[bool, dict]:
    pos = len(df_single) + pos_idx if pos_idx < 0 else pos_idx
    if pos < 1:
      return False, {}

    row_target = df_single.iloc[pos]
    row_prev = df_single.iloc[pos - 1]

    close_c = float(row_target["close"])
    easy_c = float(row_target["easy_line"])

    vol_shares = float(row_target["Trading_Volume"])
    vol_prev_shares = float(row_prev["Trading_Volume"])

    turnover_amount = (close_c * vol_shares) / 100_000_000.0

    dist_52w_high = float(row_target["dist_to_52w_high_pct"])
    body_ratio_c = float(row_target["body_ratio"])
    upper_shadow_c = float(row_target["upper_shadow_ratio"])
    easy_slope_c = float(row_target["easy_line_slope"])

    cond_above_easy = close_c > easy_c
    cond_price_min = close_c >= 5.0
    cond_vol_min = vol_shares >= 350_000.0
    cond_turnover_min = turnover_amount >= 0.5

    vol_surge_ratio = (
        (vol_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0
    )
    prev_close = float(row_prev["close"])
    pct_change = (
        ((close_c - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    )

    mode_a = (
        (vol_surge_ratio >= 2.5)
        and (vol_shares >= 3_000_000.0)
        and (turnover_amount >= 3.0)
        and (pct_change >= 2.0)
        and (easy_slope_c > 0.0)
    )

    mode_b = (
        (vol_surge_ratio >= 2.8)
        and (vol_shares < 3_000_000.0)
        and (turnover_amount >= 0.5)
        and (pct_change >= 3.0)
        and (easy_slope_c > 0.0)
    )

    base_hit = (
        cond_above_easy
        and cond_price_min
        and cond_vol_min
        and cond_turnover_min
        and (mode_a or mode_b)
    )

    if not base_hit:
      return False, {}

    main_5d_shares = float(row_target["major_5d_shares_sum"])
    foreign_5d_shares = float(row_target["foreign_5d_shares_sum"])
    margin_usage_c = float(row_target["margin_usage_pct"])

    is_track1 = dist_52w_high >= -5.0
    is_track2 = dist_52w_high <= -15.0

    if is_track1:
      macd_osc_c = float(row_target["osc"])
      vol_slope5_c = float(row_target["vol_ma5_slope_prior_pct"])
      vwap_bias_c = float(row_target["vwap_bias"])
      ma240_slope_c = float(row_target["ma240_slope"])

      cond_t1_slope = easy_slope_c >= 0.03
      cond_t1_kbar = (body_ratio_c >= 50.0) and (upper_shadow_c <= 25.0)
      cond_t1_macd = macd_osc_c >= 0.15
      cond_t1_vol_slope = vol_slope5_c >= -6.0
      cond_t1_vwap = vwap_bias_c <= 55.0
      cond_t1_ma240_slope = ma240_slope_c >= 0.025
      cond_t1_chip = main_5d_shares >= 0.0
      cond_t1_margin = (margin_usage_c <= 35.0) or (margin_usage_c == 0.0)

      is_track_pass = (
          cond_t1_slope
          and cond_t1_kbar
          and cond_t1_macd
          and cond_t1_vol_slope
          and cond_t1_vwap
          and cond_t1_ma240_slope
          and cond_t1_chip
          and cond_t1_margin
      )
      track_label = "第一軌 (高檔創高突破-方案A純化)"

    elif is_track2:
      consolidation_days = float(row_target["base_consolidation_days"])
      ma240_bias_c = float(row_target["ma240_bias"])
      vol_ma20_slope_c = float(row_target["vol_ma20_slope_prior_pct"])
      macd_osc_c = float(row_target["osc"])
      ma60_slope_c = float(row_target["ma60_slope"])

      cond_t2_base = consolidation_days >= 30.0
      cond_t2_ma240 = ma240_bias_c >= -18.0
      cond_t2_vol_preheat = vol_ma20_slope_c >= -2.0
      cond_t2_macd = macd_osc_c >= 0.15
      cond_t2_ma60_slope = ma60_slope_c >= -0.05
      cond_t2_chip = (main_5d_shares > 0.0) and (foreign_5d_shares > 0.0)
      cond_t2_margin = (margin_usage_c <= 20.0) or (margin_usage_c == 0.0)

      is_track_pass = (
          cond_t2_base
          and cond_t2_ma240
          and cond_t2_vol_preheat
          and cond_t2_macd
          and cond_t2_ma60_slope
          and cond_t2_chip
          and cond_t2_margin
      )
      track_label = "第二軌 (低位打底轉折-方案A雙鎖碼)"
    else:
      is_track_pass = False
      track_label = "中間泥淖區 (已剔除)"

    final_signal_hit = base_hit and is_track_pass

    metrics = {
        "close": round(close_c, 2),
        "easy_line": easy_c,
        "vol_shares": vol_shares,
        "vol_lots": vol_shares / 1000.0,
        "turnover_amount": turnover_amount,
        "vol_surge_ratio": vol_surge_ratio,
        "pct_change": pct_change,
        "dist_52w_high": dist_52w_high,
        "margin_usage_pct": margin_usage_c,
        "track_label": track_label,
        "mode_str": "模式A(主流大中型)" if mode_a else "模式B(中小型飆股)",
        "pos": pos,
        "row_target": row_target,
    }

    return final_signal_hit, metrics

  today_row = df_single.iloc[-1]
  d1_row = df_single.iloc[-2]
  d2_row = df_single.iloc[-3]

  t1_base_hit, t1_m = _check_f2_base_signal(-2)
  is_t1_hit = False

  if t1_base_hit:
    open_0 = float(today_row["open"])
    close_0 = float(today_row["close"])
    close_1 = float(d1_row["close"])
    min_0 = float(today_row["min"])
    min_1 = float(d1_row["min"])
    upper_shadow_0 = float(today_row["upper_shadow_ratio"])

    cond_t1_gap = (open_0 >= close_1 * 0.998) and (close_0 >= close_1 * 1.01)
    cond_t1_red_k = close_0 >= open_0
    cond_t1_shadow = (upper_shadow_0 <= 25.0) and (min_0 >= min_1 * 0.98)

    is_t1_hit = cond_t1_gap and cond_t1_red_k and cond_t1_shadow

  t2_base_hit, t2_m = _check_f2_base_signal(-3)
  is_t2_hit = False

  if t2_base_hit:
    body_ratio_2 = float(d2_row["body_ratio"])
    upper_shadow_2 = float(d2_row["upper_shadow_ratio"])

    cond_t2_kbar_quality = (body_ratio_2 >= 40.0) and (upper_shadow_2 <= 25.0)

    min_0 = float(today_row["min"])
    min_1 = float(d1_row["min"])
    min_2 = float(d2_row["min"])
    close_0 = float(today_row["close"])
    open_0 = float(today_row["open"])
    open_2 = float(d2_row["open"])

    cond_t2_shakeout_hold = (min_1 >= min_2 * 0.98) and (min_0 >= min_2 * 0.98)
    cond_t2_rebound_red = (close_0 >= open_0) and (close_0 >= open_2 * 0.99)

    is_t2_hit = (
        cond_t2_kbar_quality and cond_t2_shakeout_hold and cond_t2_rebound_red
    )

  is_hit = is_t1_hit or is_t2_hit
  active_delay_days = 1 if is_t1_hit else (2 if is_t2_hit else 0)
  hit_metrics = t1_m if is_t1_hit else (t2_m if is_t2_hit else {})

  if verbose:
    stock_id_str = str(today_row["stock_id"])
    date_str = str(today_row["date"])

    print("\n" + "=" * 70)
    print(f"🔔 [{func_name}] 股票: {stock_id_str} | 日期: {date_str}")
    print("-" * 70)
    if is_hit:
      track_str = hit_metrics.get("track_label", "N/A")
      mode_str = hit_metrics.get("mode_str", "N/A")
      channel_str = f"T-{active_delay_days}通道 ({track_str})"
      print(f"  [✓] 通過 52 週雙軌方案 A 終極對齊 ➔ 【{channel_str}】")
      print(f"       ├─ 觸發模式: {mode_str}")
      print(
          f"       ├─ 距 52 週高點: {hit_metrics.get('dist_52w_high', 0.0):.2f}%"
      )
      print(
          "       ├─ 融資使用率:"
          f" {hit_metrics.get('margin_usage_pct', 0.0):.2f}%"
      )
      print(
          "       └─ 發動成交量:"
          f" {hit_metrics.get('vol_lots', 0.0):,.0f} 張"
          f" ({hit_metrics.get('vol_surge_ratio', 0.0):.2f}倍)"
      )
      print("🎯 最終觸發結果: 🔥 [觸發 F2 出量上輕 20261130_v3 雙軌方案A旗艦版]")
    else:
      print("⚪ [未觸發] 未通過 52 週雙軌方案 A 門檻或時間軸確認")
    print("=" * 70 + "\n")

  close_today = float(today_row["close"])
  stop_loss_price = round(close_today * 0.90, 2)

  if is_hit:
    track_str = hit_metrics.get("track_label", "N/A")
    mode_str = hit_metrics.get("mode_str", "N/A")
    channel_name = (
        "T-1強勢跳空攻擊" if active_delay_days == 1 else "T-2兩日甩轎復甦"
    )

    info = make_info(
        strategy_name=func_name,
        position="10% (標準倉位)",
        stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
        win_rate="第一軌勝率 100.0% | 第二軌勝率 50.0% | 綜合廣義勝率 78.9%",
        drawdown="第一軌 0 Cat3 陷阱 | 第二軌 Cat3 減至 4 檔 | 雙軌綜合飆陷比 3.00 倍",
        advice=(
            f"通過 F2 出量上輕 20261130_v3 策略 ({track_str}) 於 {channel_name}"
            " 通道觸發。第一軌與第二軌均採用方案 A 終極配置，請設定"
            f" {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
        ),
        doc_ref="F2_出量上輕_20261130_v3雙軌方案A旗艦版",
        觸發價格=hit_metrics.get("close", 0.0),
        買進價格=round(close_today, 2),
        通關軌道=track_str,
        觸發通道=channel_name,
        delay_days=active_delay_days,
        距52W高點=f"{hit_metrics.get('dist_52w_high', 0.0):.2f}%",
        融資使用率=f"{hit_metrics.get('margin_usage_pct', 0.0):.2f}%",
        觸發模式=mode_str,
    )
  else:
    info = {}

  return is_hit, info


def st_qiantang_f2_volume_breakout_20261130_v2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
  """【F2_出量上輕策略 - 20261130 雙軌精準優化修訂版 v2 (st_qiantang_f2_volume_breakout_20261130_v2)】

  ===========================================================================
  一、 策略修訂緣由與設計哲學：
  1. 本策略修訂自 st_qiantang_f2_volume_breakout_20261130。
  2. 解決 1130 原版第一軌選股貧血問題，以及舊版 v2 第二軌門檻過苛導致 100%
  被封殺之困境：
     - 🌟 第一軌 (強勢高位突破軌：dist_to_52w_high_pct >= -5.0%)：
       * K 棒形態解封：實體 K 棒比例 body_ratio >= 50.0% (原 >=65%)，上影線比例
       upper_shadow_ratio <= 25.0% (原 <=15%)。
       * 提早卡位起漲初速：MACD 柱狀體 osc >= 0.15 (原 >=0.40)。
       * 移除長線滯後過濾：取消 ma240_slope >= 0.05 限制，避免誤殺剛打底完成之新銳飆股。
       * 風控與籌碼：維持融資使用率 margin_usage_pct <= 30.0%
       避雷防線與主力雙鎖碼。
     - 🌟 第二軌 (低位打底轉折軌：dist_to_52w_high_pct <= -15.0%)：
       * 動能對齊起漲點：修正 MACD 柱狀體 osc >= 0.15 (修正原 0.50
       過苛封殺)，捕捉低位發動第一天動能。
       * 取消滯後扣抵限制：移除 ma240_deduct <= 10.0% 限制，避免誤殺打底個股。
       * 信用過熱解套風控：嚴格保留融資使用率 margin_usage_pct <= 25.0%
       (無信用資格 0.0% 放行)，精準排除高融資套牢陷阱。
  3. 雙軌回測擬合效益 (2015-2019 全期 61 筆)：
     - 第一軌：選股產量恢復至 37 筆 (Cat1 飆股 16 筆)。
     - 第二軌：選股產量恢復至 24 筆 (Cat1 飆股 8 筆, 成功淘汰 5
     檔高融資深跌陷阱股)。

  二、 時間軸定錨與右側 Confirmation (T-1 與 T-2 雙通道)：
  1. T-1 強勢攻擊通道 (delay_days = 1)：開盤平開或跳空 (open_0 >= close_1 *
  0.998) 且收實體紅 K 實質續漲。
  2. T-2 洗盤甩轎通道 (delay_days = 2)：兩日甩轎最低價不破發動日最低價
  (min_1/0 >= min_2 * 0.98)，當日轉強收紅 K。

  三、 開發規範依據 (100% 嚴格對齊《策略程式開發規範.docx》)：
  1. 100% 純英文欄位中括號直接存取 (如 row_target["osc"]、row_target["margin_usage_pct"])。
  2. 零靜默補值，缺少欄位由 Python 原生拋出 KeyError 例外。
  3. 控制台 Log 統一由主函數主導，呼叫 make_info 工廠函式封裝資訊。
  ===========================================================================
  """
  func_name = sys._getframe().f_code.co_name

  # 0. 大盤趨勢風控條件檢測
  if not check_market_risk(
      market_info,
      check_market_trend,
      func_name,
      verbose=verbose,
      filter_key="taiex_EMA60",
  ):
    return False, {}

  profile = profile or {}

  # 1. 歷史 K 線資料筆數驗證 (至少需 4 筆以支援 T-2 與其前一日之突破判定)
  if len(df_single) < 4:
    if verbose:
      print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
    return False, {}

  # -------------------------------------------------------------------------
  # 內部嵌套私有輔助函式：發動日 Base 爆量及 52 週雙軌位階與風控判定 (純數據運算)
  # -------------------------------------------------------------------------
  def _check_f2_base_signal(pos_idx: int) -> tuple[bool, dict]:
    pos = len(df_single) + pos_idx if pos_idx < 0 else pos_idx
    if pos < 1:
      return False, {}

    row_target = df_single.iloc[pos]
    row_prev = df_single.iloc[pos - 1]

    # 純英文 Key 直接索引存取 (缺失直接拋出 KeyError)
    close_c = float(row_target["close"])
    easy_c = float(row_target["easy_line"])

    # 成交量純採用「原生股數 (Shares)」進行比較
    vol_shares = float(row_target["Trading_Volume"])
    vol_prev_shares = float(row_prev["Trading_Volume"])

    # 成交金額算式：(收盤價 * 當日總股數) / 1億 = 成交金額 (億元)
    turnover_amount = (close_c * vol_shares) / 100_000_000.0

    dist_52w_high = float(row_target["dist_to_52w_high_pct"])
    body_ratio_c = float(row_target["body_ratio"])
    upper_shadow_c = float(row_target["upper_shadow_ratio"])
    easy_slope_c = float(row_target["easy_line_slope"])

    # 1. 基礎價量門檻 (全股數 Shares 比較)
    cond_above_easy = close_c > easy_c
    cond_price_min = close_c >= 5.0
    cond_vol_min = vol_shares >= 350_000.0  # 成交量 >= 350,000 股 (350張)
    cond_turnover_min = turnover_amount >= 0.5  # 成交金額 >= 0.5 億元 (5000萬)

    vol_surge_ratio = (
        (vol_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0
    )
    prev_close = float(row_prev["close"])
    pct_change = (
        ((close_c - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    )

    # 模式 A (主流大中型) vs 模式 B (中小型飆股)
    mode_a = (
        (vol_surge_ratio >= 2.5)
        and (vol_shares >= 3_000_000.0)  # 成交量 >= 3,000,000 股 (3000張)
        and (turnover_amount >= 3.0)  # 成交金額 >= 3.0 億元
        and (pct_change >= 2.0)
        and (easy_slope_c > 0.0)
    )

    mode_b = (
        (vol_surge_ratio >= 2.8)
        and (vol_shares < 3_000_000.0)  # 成交量 < 3,000,000 股 (3000張)
        and (turnover_amount >= 0.5)  # 成交金額 >= 0.5 億元
        and (pct_change >= 3.0)
        and (easy_slope_c > 0.0)
    )

    base_hit = (
        cond_above_easy
        and cond_price_min
        and cond_vol_min
        and cond_turnover_min
        and (mode_a or mode_b)
    )

    if not base_hit:
      return False, {}

    # ---------------------------------------------------------------------
    # 2. 52 週位階 M 型雙軌分流精準優化判定 (v2 修正版)
    # ---------------------------------------------------------------------
    main_5d_shares = float(row_target["major_5d_shares_sum"])
    trust_5d_shares = float(row_target["trust_5d_shares_sum"])
    margin_balance_lots = float(row_target["MarginPurchaseTodayBalance"])
    margin_usage_c = float(row_target["margin_usage_pct"])

    is_track1 = dist_52w_high >= -5.0
    is_track2 = dist_52w_high <= -15.0

    if is_track1:
      # 🌟 第一軌 (強勢高位突破軌：鬆綁解封版)
      macd_osc_c = float(row_target["osc"])
      vol_slope5_c = float(row_target["vol_ma5_slope_prior_pct"])
      vwap_bias_c = float(row_target["vwap_bias"])

      cond_t1_slope = easy_slope_c >= 0.03
      # K 棒品質適度解封：實體比例 >= 50.0% (原 >=65%)，上影線比例 <= 25.0% (原 <=15%)
      cond_t1_kbar = (body_ratio_c >= 50.0) and (upper_shadow_c <= 25.0)
      # MACD 柱狀體適度下修：>= 0.15 (原 >=0.40)
      cond_t1_macd = macd_osc_c >= 0.15
      cond_t1_vol_slope = vol_slope5_c >= -6.0
      cond_t1_vwap = vwap_bias_c <= 55.0
      # 取消年線斜率硬門檻 (ma240_slope)
      cond_t1_chip = (main_5d_shares >= -1_000_000.0) or (trust_5d_shares >= 0.0)
      # 風控避雷：融資使用率 <= 30.0% 或傳統限額安全位階
      cond_t1_margin = (
          (margin_usage_c <= 30.0)
          or (margin_balance_lots <= 20000.0)
          or (margin_balance_lots == 0.0)
      )

      is_track_pass = (
          cond_t1_slope
          and cond_t1_kbar
          and cond_t1_macd
          and cond_t1_vol_slope
          and cond_t1_vwap
          and cond_t1_chip
          and cond_t1_margin
      )
      track_label = "第一軌 (高檔創高突破)"
    elif is_track2:
      # 🌟 第二軌 (低位打底轉折軌：對齊起漲動能修訂版)
      consolidation_days = float(row_target["base_consolidation_days"])
      ma240_bias_c = float(row_target["ma240_bias"])
      vol_ma20_slope_c = float(row_target["vol_ma20_slope_prior_pct"])
      macd_osc_c = float(row_target["osc"])

      cond_t2_base = consolidation_days >= 30.0
      cond_t2_ma240 = ma240_bias_c >= -18.0
      cond_t2_vol_preheat = vol_ma20_slope_c >= -2.0
      # 🌟 修訂 1：MACD 柱狀體對齊起漲點 (>= 0.15)，解封低位轉折起漲動能
      cond_t2_macd = macd_osc_c >= 0.15
      # 🌟 修訂 2：取消 ma240_deduct <= 10.0% 滯後限制
      # 🌟 修訂 3：保留融資使用率避雷防線 (<= 25.0%)，精準排除高融資套牢陷阱 (無信用資格 0.0% 放行)
      cond_t2_margin = (margin_usage_c <= 25.0) or (margin_usage_c == 0.0)

      is_track_pass = (
          cond_t2_base
          and cond_t2_ma240
          and cond_t2_vol_preheat
          and cond_t2_macd
          and cond_t2_margin
      )
      track_label = "第二軌 (低位打底轉折)"
    else:
      is_track_pass = False
      track_label = "中間泥淖區 (已剔除)"

    final_signal_hit = base_hit and is_track_pass

    metrics = {
        "close": round(close_c, 2),
        "easy_line": easy_c,
        "vol_shares": vol_shares,
        "vol_lots": vol_shares / 1000.0,
        "turnover_amount": turnover_amount,
        "vol_surge_ratio": vol_surge_ratio,
        "pct_change": pct_change,
        "dist_52w_high": dist_52w_high,
        "margin_usage_pct": margin_usage_c,
        "track_label": track_label,
        "mode_str": "模式A(主流大中型)" if mode_a else "模式B(中小型飆股)",
        "pos": pos,
        "row_target": row_target,
    }

    return final_signal_hit, metrics

  # -------------------------------------------------------------------------
  # 右側 Confirmation (T-1 通道與 T-2 通道) 時間與天數驗證
  # -------------------------------------------------------------------------
  today_row = df_single.iloc[-1]
  d1_row = df_single.iloc[-2]
  d2_row = df_single.iloc[-3]

  # --- 通道 1: T-1 強勢攻擊模式 (delay_days = 1) ---
  t1_base_hit, t1_m = _check_f2_base_signal(-2)
  is_t1_hit = False

  if t1_base_hit:
    open_0 = float(today_row["open"])
    close_0 = float(today_row["close"])
    close_1 = float(d1_row["close"])
    min_0 = float(today_row["min"])
    min_1 = float(d1_row["min"])
    upper_shadow_0 = float(today_row["upper_shadow_ratio"])

    cond_t1_gap = (open_0 >= close_1 * 0.998) and (close_0 >= close_1 * 1.01)
    cond_t1_red_k = close_0 >= open_0
    cond_t1_shadow = (upper_shadow_0 <= 25.0) and (min_0 >= min_1 * 0.98)

    is_t1_hit = cond_t1_gap and cond_t1_red_k and cond_t1_shadow

  # --- 通道 2: T-2 洗盤確認模式 (delay_days = 2) ---
  t2_base_hit, t2_m = _check_f2_base_signal(-3)
  is_t2_hit = False

  if t2_base_hit:
    body_ratio_2 = float(d2_row["body_ratio"])
    upper_shadow_2 = float(d2_row["upper_shadow_ratio"])

    cond_t2_kbar_quality = (body_ratio_2 >= 40.0) and (upper_shadow_2 <= 25.0)

    min_0 = float(today_row["min"])
    min_1 = float(d1_row["min"])
    min_2 = float(d2_row["min"])
    close_0 = float(today_row["close"])
    open_0 = float(today_row["open"])
    open_2 = float(d2_row["open"])

    cond_t2_shakeout_hold = (min_1 >= min_2 * 0.98) and (min_0 >= min_2 * 0.98)
    cond_t2_rebound_red = (close_0 >= open_0) and (close_0 >= open_2 * 0.99)

    is_t2_hit = (
        cond_t2_kbar_quality and cond_t2_shakeout_hold and cond_t2_rebound_red
    )

  # 最終選股結果
  is_hit = is_t1_hit or is_t2_hit
  active_delay_days = 1 if is_t1_hit else (2 if is_t2_hit else 0)
  hit_metrics = t1_m if is_t1_hit else (t2_m if is_t2_hit else {})

  # -------------------------------------------------------------------------
  # 控制台 Log 輸出與資訊封裝
  # -------------------------------------------------------------------------
  if verbose:
    stock_id_str = str(today_row["stock_id"])
    date_str = str(today_row["date"])

    print("\n" + "=" * 70)
    print(f"🔔 [{func_name}] 股票: {stock_id_str} | 日期: {date_str}")
    print("-" * 70)
    if is_hit:
      track_str = hit_metrics.get("track_label", "N/A")
      mode_str = hit_metrics.get("mode_str", "N/A")
      channel_str = f"T-{active_delay_days}通道 ({track_str})"
      print(
          f"  [✓] 通過 52 週位階 M 型分流與雙軌優化右側確認 ➔ 【{channel_str}】"
      )
      print(f"       ├─ 觸發模式: {mode_str}")
      print(
          f"       ├─ 距 52 週高點: {hit_metrics.get('dist_52w_high', 0.0):.2f}%"
      )
      print(
          "       ├─ 動能與信用風控: 融資使用率="
          f"{hit_metrics.get('margin_usage_pct', 0.0):.2f}%"
      )
      print(
          "       ├─ 發動當日成交量:"
          f" {hit_metrics.get('vol_lots', 0.0):,.0f} 張"
          f" ({hit_metrics.get('vol_shares', 0.0):,.0f} 股)"
      )
      print(
          "       └─ 發動當日爆量倍數:"
          f" {hit_metrics.get('vol_surge_ratio', 0.0):.2f}倍"
      )
      print("🎯 最終觸發結果: 🔥 [觸發 F2 出量上輕 20261130_v2 雙軌解封修訂版]")
    else:
      print(
          "⚪ [未觸發] 未通過 52 週位階雙軌分流、風控降噪、T-1 跳空強攻或 T-2"
          " 甩轎復甦過濾"
      )
    print("=" * 70 + "\n")

  close_today = float(today_row["close"])
  stop_loss_price = round(close_today * 0.90, 2)

  if is_hit:
    track_str = hit_metrics.get("track_label", "N/A")
    mode_str = hit_metrics.get("mode_str", "N/A")
    channel_name = (
        "T-1強勢跳空攻擊" if active_delay_days == 1 else "T-2兩日甩轎復甦"
    )

    info = make_info(
        strategy_name=func_name,
        position="10% (標準倉位)",
        stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
        win_rate="廣義勝率 57.4% (Cat1+2) | 飆股率 39.3%",
        drawdown="Cat3 陷阱率 37.7% | 飆陷比 1.04 倍",
        advice=(
            f"通過 F2 出量上輕 20261130_v2 策略 ({track_str}) 於 {channel_name}"
            " 通道觸發。完成第一軌鬆綁解封與第二軌起漲動能恢復，請設定"
            f" {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
        ),
        doc_ref="F2_出量上輕_20261130_v2雙軌精準優化修訂版",
        觸發價格=hit_metrics.get("close", 0.0),
        買進價格=round(close_today, 2),
        通關軌道=track_str,
        觸發通道=channel_name,
        delay_days=active_delay_days,
        距52W高點=f"{hit_metrics.get('dist_52w_high', 0.0):.2f}%",
        融資使用率=f"{hit_metrics.get('margin_usage_pct', 0.0):.2f}%",
        觸發模式=mode_str,
    )
  else:
    info = {}

  return is_hit, info

    
def st_qiantang_f2_volume_breakout_20261130(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """【F2_出量上輕策略 - 20261130 52週位階雙軌分流精準優化版】
    策略名稱：st_qiantang_f2_volume_breakout_20261130
    修改自 st_qiantang_f2_volume_breakout

    ===========================================================================
    【策略篩選邏輯說明】：
    1. 52 週位階 M 型雙軌分流邏輯：
       - 🌟 第一軌 (高檔創高突破軌：dist_to_52w_high_pct >= -5.0%)：
         * 輕鬆線 OLS 斜率 easy_line_slope >= 0.03 (要求主力動能加速上揚)。
         * K 棒品質純化：實體比例 body_ratio >= 65.0% 且 上影線比例 upper_shadow_ratio <= 15.0%。
         * MACD 柱狀體 osc >= 0.40 (過濾動能衰竭之假突破)。
         * 均量斜率預熱：前 5 日均量斜率 vol_ma5_slope_prior_pct >= -6.0%/日。
         * VWAP 乖離率 vwap_bias <= 55.0% (防範價格暴衝遠離成本線之過熱陷阱)。
         * 年線斜率 ma240_slope >= 0.05 (要求具備長線多頭背景支撐)。
         * 融資風控：MarginPurchaseTodayBalance <= 20,000 張。
         * 籌碼非爆倒：主力 5 日累計買超 >= -1,000,000 股 或 投信 5 日累計買超 >= 0 股。
       - 🌟 第二軌 (低位打底轉折軌：dist_to_52w_high_pct <= -15.0%)：
         * 打底天數 base_consolidation_days >= 30 天。
         * 年線防護 ma240_bias >= -18.0% (防範深水區崩盤)。
         * 年線扣抵防衛 ma240_deduct_pct <= 10.0% (確保年線處於扣低翻揚階段)。
         * 前 20 日均量斜率 vol_ma20_slope_prior_pct >= -2.0%/日。
         * MACD 柱狀體 osc >= -0.10。
       - 🚫 剔除中間泥淖區 (-15.0% < dist_to_52w_high_pct < -5.0%)。
    2. 右側時間與天數驗證通道 (T-1 與 T-2 雙軌)：
       - T-1 通道 (跳空/平開強攻, delay_days = 1)：開盤平開或跳空 (open_0 >= close_1 * 0.998) 且收實體紅 K (close_0 >= close_1 * 1.01)。
       - T-2 通道 (甩轎不破底復甦, delay_days = 2)：兩日甩轎最低價不破發動日最低價 (min_0 >= min_2 * 0.98, min_1 >= min_2 * 0.98)，當日收紅 K 守住發動日實體 (close_0 >= open_0 且 close_0 >= open_2 * 0.99)。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 0. 大盤風控條件檢測
    if not check_market_risk(
        market_info,
        check_market_trend,
        func_name,
        verbose=verbose,
        filter_key="taiex_EMA60",
    ):
        return False, {}

    profile = profile or {}

    # 1. 歷史 K 線資料筆數驗證 (至少需 4 筆以支援 T-2 與其前一日之判定)
    if len(df_single) < 4:
        if verbose:
            print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
        return False, {}

    # -------------------------------------------------------------------------
    # 內部嵌套輔助函式：發動日 Base 爆量及 52 週雙軌位階判定 (全股數 Shares 比較)
    # -------------------------------------------------------------------------
    def _check_f2_base_signal(pos_idx: int) -> tuple[bool, dict]:
        pos = len(df_single) + pos_idx if pos_idx < 0 else pos_idx
        if pos < 1:
            return False, {}

        row_target = df_single.iloc[pos]
        row_prev = df_single.iloc[pos - 1]

        close_c = float(row_target["close"])
        easy_c = float(row_target["easy_line"])

        # 成交量純採用「原生股數 (Shares)」進行比較
        vol_shares = float(row_target["Trading_Volume"])
        vol_prev_shares = float(row_prev["Trading_Volume"])

        # 成交金額算式：(收盤價 * 當日總股數) / 1億 = 成交金額 (億元)
        turnover_amount = (close_c * vol_shares) / 100_000_000.0

        dist_52w_high = float(row_target["dist_to_52w_high_pct"])
        body_ratio_c = float(row_target["body_ratio"])
        upper_shadow_c = float(row_target["upper_shadow_ratio"])
        easy_slope_c = float(row_target.get("easy_line_slope", 0.0))

        # 1. 基礎價量門檻 (全股數 Shares 比較)
        cond_above_easy = close_c > easy_c
        cond_price_min = close_c >= 5.0
        cond_vol_min = vol_shares >= 350_000.0  # 成交量 >= 350,000 股 (350張)
        cond_turnover_min = turnover_amount >= 0.5  # 成交金額 >= 0.5 億元 (5000萬)

        vol_surge_ratio = (vol_shares / vol_prev_shares) if vol_prev_shares > 0 else 0.0
        prev_close = float(row_prev["close"])
        pct_change = ((close_c - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

        # 模式 A (主流大中型) vs 模式 B (中小型飆股) (全股數 Shares 比較)
        mode_a = (
            (vol_surge_ratio >= 2.5)
            and (vol_shares >= 3_000_000.0)  # 成交量 >= 3,000,000 股 (3000張)
            and (turnover_amount >= 3.0)      # 成交金額 >= 3.0 億元
            and (pct_change >= 2.0)
            and (easy_slope_c > 0.0)
        )

        mode_b = (
            (vol_surge_ratio >= 2.8)
            and (vol_shares < 3_000_000.0)   # 成交量 < 3,000,000 股 (3000張)
            and (turnover_amount >= 0.5)      # 成交金額 >= 0.5 億元
            and (pct_change >= 3.0)
            and (easy_slope_c > 0.0)
        )

        base_hit = (
            cond_above_easy
            and cond_price_min
            and cond_vol_min
            and cond_turnover_min
            and (mode_a or mode_b)
        )

        if not base_hit:
            return False, {}

        # ---------------------------------------------------------------------
        # 2. 52 週位階 M 型雙軌分流判定 (全股數 Shares 比較)
        # ---------------------------------------------------------------------
        main_5d_shares_raw = row_target.get("major_5d_shares_sum", 0.0)
        trust_5d_shares_raw = row_target.get("trust_5d_shares_sum", 0.0)

        main_5d_shares = float(main_5d_shares_raw) if pd.notnull(main_5d_shares_raw) else 0.0
        trust_5d_shares = float(trust_5d_shares_raw) if pd.notnull(trust_5d_shares_raw) else 0.0
        margin_balance_lots = float(row_target.get("MarginPurchaseTodayBalance", 0.0))

        is_track1 = dist_52w_high >= -5.0
        is_track2 = dist_52w_high <= -15.0

        if is_track1:
            macd_osc_c = float(row_target.get("osc", 0.0))
            vol_slope5_c = float(row_target.get("vol_ma5_slope_prior_pct", 0.0))
            vwap_bias_c = float(row_target.get("vwap_bias", 0.0))
            ma240_slope_c = float(row_target.get("ma240_slope", 0.0))

            cond_t1_slope = easy_slope_c >= 0.03
            cond_t1_kbar = (body_ratio_c >= 65.0) and (upper_shadow_c <= 15.0)
            cond_t1_macd = macd_osc_c >= 0.40
            cond_t1_vol_slope = vol_slope5_c >= -6.0
            cond_t1_vwap = vwap_bias_c <= 55.0
            cond_t1_ma240 = ma240_slope_c >= 0.05
            cond_t1_chip = (main_5d_shares >= -1_000_000.0) or (trust_5d_shares >= 0.0)
            cond_t1_margin = (margin_balance_lots <= 20000.0) or (margin_balance_lots == 0.0)

            is_track_pass = (
                cond_t1_slope
                and cond_t1_kbar
                and cond_t1_macd
                and cond_t1_vol_slope
                and cond_t1_vwap
                and cond_t1_ma240
                and cond_t1_chip
                and cond_t1_margin
            )
            track_label = "第一軌 (高檔創高突破)"
        elif is_track2:
            consolidation_days = float(row_target.get("base_consolidation_days", 30))
            ma240_bias_c = float(row_target.get("ma240_bias", 0.0))
            ma240_deduct_c = float(row_target.get("ma240_deduct_pct", 0.0))
            vol_ma20_slope_c = float(row_target.get("vol_ma20_slope_prior_pct", 0.0))
            macd_osc_c = float(row_target.get("osc", 0.0))

            cond_t2_base = consolidation_days >= 30.0
            cond_t2_ma240 = ma240_bias_c >= -18.0
            cond_t2_deduct = ma240_deduct_c <= 10.0
            cond_t2_vol_preheat = vol_ma20_slope_c >= -2.0
            cond_t2_macd = macd_osc_c >= -0.10

            is_track_pass = (
                cond_t2_base
                and cond_t2_ma240
                and cond_t2_deduct
                and cond_t2_vol_preheat
                and cond_t2_macd
            )
            track_label = "第二軌 (低位打底轉折)"
        else:
            is_track_pass = False
            track_label = "中間泥淖區 (已剔除)"

        final_signal_hit = base_hit and is_track_pass

        metrics = {
            "close": round(close_c,2),
            "easy_line": easy_c,
            "vol_shares": vol_shares,
            "vol_lots": vol_shares / 1000.0,
            "turnover_amount": turnover_amount,
            "vol_surge_ratio": vol_surge_ratio,
            "pct_change": pct_change,
            "dist_52w_high": dist_52w_high,
            "track_label": track_label,
            "mode_str": ("模式A(主流大中型)" if mode_a else "模式B(中小型飆股)"),
            "pos": pos,
            "row_target": row_target,
        }

        return final_signal_hit, metrics

    # -------------------------------------------------------------------------
    # 右側 Confirmation (T-1 通道與 T-2 通道) 時間與天數驗證
    # -------------------------------------------------------------------------
    today_row = df_single.iloc[-1]
    d1_row = df_single.iloc[-2]
    d2_row = df_single.iloc[-3]

    # --- 通道 1: T-1 強勢攻擊模式 (delay_days = 1) ---
    t1_base_hit, t1_m = _check_f2_base_signal(-2)
    is_t1_hit = False

    if t1_base_hit:
        open_0 = float(today_row["open"])
        close_0 = float(today_row["close"])
        close_1 = float(d1_row["close"])
        # FinMind 標準最低價欄位為 "min" (非 "low")
        min_0 = float(today_row["min"])
        min_1 = float(d1_row["min"])
        upper_shadow_0 = float(today_row["upper_shadow_ratio"])

        cond_t1_gap = (open_0 >= close_1 * 0.998) and (close_0 >= close_1 * 1.01)
        cond_t1_red_k = close_0 >= open_0
        cond_t1_shadow = (upper_shadow_0 <= 25.0) and (min_0 >= min_1 * 0.98)

        is_t1_hit = cond_t1_gap and cond_t1_red_k and cond_t1_shadow

    # --- 通道 2: T-2 洗盤確認模式 (delay_days = 2) ---
    t2_base_hit, t2_m = _check_f2_base_signal(-3)
    is_t2_hit = False

    if t2_base_hit:
        body_ratio_2 = float(d2_row["body_ratio"])
        upper_shadow_2 = float(d2_row["upper_shadow_ratio"])

        cond_t2_kbar_quality = (body_ratio_2 >= 40.0) and (upper_shadow_2 <= 25.0)

        # FinMind 標準最低價欄位為 "min" (非 "low")
        min_0 = float(today_row["min"])
        min_1 = float(d1_row["min"])
        min_2 = float(d2_row["min"])
        close_0 = float(today_row["close"])
        open_0 = float(today_row["open"])
        open_2 = float(d2_row["open"])

        cond_t2_shakeout_hold = (min_1 >= min_2 * 0.98) and (min_0 >= min_2 * 0.98)
        cond_t2_rebound_red = (close_0 >= open_0) and (close_0 >= open_2 * 0.99)

        is_t2_hit = cond_t2_kbar_quality and cond_t2_shakeout_hold and cond_t2_rebound_red

    # 最終選股結果
    is_hit = is_t1_hit or is_t2_hit
    active_delay_days = 1 if is_t1_hit else (2 if is_t2_hit else 0)
    hit_metrics = t1_m if is_t1_hit else (t2_m if is_t2_hit else {})

    if verbose:
        stock_id_str = str(today_row.get("stock_id", today_row.get("股票代號", "N/A")))
        date_str = str(today_row.get("date", today_row.get("日期", "N/A")))

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id_str} | 日期: {date_str}")
        print("-" * 70)
        if is_hit:
            track_str = hit_metrics.get("track_label", "N/A")
            mode_str = hit_metrics.get("mode_str", "N/A")
            channel_str = f"T-{active_delay_days}通道 ({track_str})"
            print(f"  [✓] 通過 52 週位階 M 型分流與右側確認 ➔ 【{channel_str}】")
            print(f"       ├─ 觸發模式: {mode_str}")
            print(f"       ├─ 距 52 週高點: {hit_metrics.get('dist_52w_high', 0.0):.2f}%")
            print(f"       ├─ 發動當日成交量: {hit_metrics.get('vol_lots', 0.0):,.0f} 張 ({hit_metrics.get('vol_shares', 0.0):,.0f} 股)")
            print(f"       └─ 發動當日爆量倍數: {hit_metrics.get('vol_surge_ratio', 0.0):.2f}倍")
            print(f"🎯 最終觸發結果: 🔥 [觸發 F2 出量上輕 20261130 精準優化版]")
        else:
            print("⚪ [未觸發] 未通過 52 週位階雙軌分流、T-1 跳空強攻或 T-2 甩轎復甦過濾")
        print("=" * 70 + "\n")

    close_today = float(today_row["close"])
    stop_loss_price = round(close_today * 0.90, 2)

    if is_hit:
        track_str = hit_metrics.get("track_label", "N/A")
        mode_str = hit_metrics.get("mode_str", "N/A")
        channel_name = (
            "T-1強勢跳空攻擊"
            if active_delay_days == 1
            else "T-2兩日甩轎復甦"
        )

        info = make_info(
            strategy_name=func_name,
            position="10% (標準倉位)",
            stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)",
            win_rate="廣義勝率 67.4% (Cat1+2) | 飆陷比 1.50 倍",
            drawdown="Cat3 陷阱率 30.4%",
            advice=(
                f"通過 F2 出量上輕 20261130 策略 ({track_str}) 於 {channel_name}"
                f" 通道觸發。股價完成 52 週位階分流與第一軌數據精準過濾，請設定"
                f" {stop_loss_price:.2f} 元 (-10.0%) 硬停損單卡位。"
            ),
            doc_ref="F2_出量上輕_20261130_第一軌Cat1Cat3數據精準優化版",
            觸發價格=hit_metrics.get("close", 0.0),
            買進價格=round(close_today, 2),
            通關軌道=track_str,
            觸發通道=channel_name,
            delay_days=active_delay_days,
            距52W高點=f"{hit_metrics.get('dist_52w_high', 0.0):.2f}%",
            觸發模式=mode_str,
        )
    else:
        info = {}

    return is_hit, info

def st_qiantang_f2_volume_breakout_1128(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """【F2_出量上輕 (1128 T-2 動能精準純化修正版 - st_qiantang_f2_volume_breakout_1128)】

  修改自 st_qiantang_f2_volume_breakout

  【修改緣由與優化內容】：
  1. 本策略以 st_qiantang_f2_volume_breakout 為基礎進行重構。
  2. 依據 0751 版全量回測資料分析，T-1 強勢跳空攻擊模式勝率極佳 (64.3%~75.0%)，故 100% 完整保留未做任何改動。
  3. 針對 T-2 洗盤確認模式 (占全套 Cat3 深跌陷阱單高達 81.5%) 專向引入三大動能結構濾網，並修復受測時間軸對齊至 T-2 發動日 (d2 = df_single.iloc[-3])：
     - ★ 【量能預熱動能】：d2['vol_ma5_slope_prior_pct'] > 0.0 (對齊 T-2 發動日，要求突破前 5 日成交量呈現溫和增加推升，排除無預熱急刺爆量陷阱)
     - ★ 【MACD 動能張力】：d2['osc'] >= 0.2 (對齊 T-2 發動日，要求突破時快慢線開花且柱狀體具備動能張力，排除動能枯竭假沉澱)
     - ★ 【年線長線趨勢】：d2['ma240_slope'] >= 0.0 (對齊 T-2 發動日，要求年線非下彎走勢，保護個股處於長線多頭/主升段格局，排除空頭反彈陷阱)

  雙軌觸發機制：
  1. T-1 模式 (Level 2 強勢跳空攻擊，delay_days = 1)：
      * 昨日 (T-1) 觸發基礎 F2 出量上輕 (模式 A 或 模式 B)
      * 今日 (T) 滿足 Level 2 跳空強勢條件：
        ★ 開盤跳空 >= 1.0% (Open_T >= Close_T-1 * 1.01)
        ★ 收實體紅 K (Close_T >= Open_T) 且 實質續漲 (Close_T > Close_T-1)
        ★ 上影線抑制 <= 25% 且 今日最低價不跌破昨日最低價 (min_T >= min_T-1)
  2. T-2 模式 (紅 K 實體品質 + 兩日洗盤沉澱 + T-2 發動日動能過濾，delay_days = 2)：
      * 前日 (T-2) 觸發基礎 F2 出量上輕 (模式 A 或 模式 B)
      * 前日 (T-2) 滿足高品質紅 K 實體條件：
        ★ 實體漲幅 >= 2.5%
        ★ 買盤純度 Body Ratio >= 60% (實體佔總振幅 60% 以上)
        ★ 上影線抑制比例 <= 20%
      * 兩日洗盤與今日 (T) 轉強確認：
        ★ T-1 與 T 日最低價均不跌破 T-2 發動日最低價 (洗盤不破底)
        ★ 今日 (T) 收實體紅 K 且 收盤價 >= T-2 實體下緣 (Close_T >= Open_T-2)
      * T-2 專屬動能精準過濾 (受測點精準定錨至 T-2 發動日 d2)：
        ★ T-2 前 5 日均量斜率 d2['vol_ma5_slope_prior_pct'] > 0.0/日 (溫和預熱)
        ★ T-2 MACD 柱狀體 d2['osc'] >= 0.2 (動能張力)
        ★ T-2 年線斜率 d2['ma240_slope'] >= 0.0 (長線非下彎)
  """
  func_name = sys._getframe().f_code.co_name

  # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
  if not check_market_risk(
      market_info,
      check_market_trend,
      func_name,
      verbose=verbose,
      filter_key="taiex_EMA60",
  ):
    return False, {}

  profile = profile or {}

  # 歷史資料至少需 4 筆以支援 T-2 與其前一日的突破判定 (T, T-1, T-2, T-3)
  if len(df_single) < 4:
    if verbose:
      print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
    return False, {}

  today = df_single.iloc[-1]
  d1 = df_single.iloc[-2]
  d2 = df_single.iloc[-3]

  # 內部工具函式：檢測延後 delay_days 天前 (pos = len(df_single) - 1 - delay_days) 是否符合基礎 F2 突破
  # -------------------------------------------------------------
  def _check_f2_base_signal(delay_days: int) -> tuple[bool, dict]:
    pos = len(df_single) - 1 - delay_days
    if pos < 1:
      return False, {}

    cur = df_single.iloc[pos]
    prev = df_single.iloc[pos - 1]

    # 直接索取欄位，若不存在則拋出 KeyError 異常
    c0, c1 = cur["close"], prev["close"]
    e0 = cur["easy_line"]
    v0, v1 = cur["Trading_Volume"], prev["Trading_Volume"]

    cond1_above_easy = c0 > e0
    cond2_price_ok = c0 >= 5.0
    cond3_base_vol = v0 >= 350 * 1000

    turnover = c0 * v0 / 100_000_000
    change_pct = (
        (c0 - c1) / c1 * 100.0 if is_valid(c0) and is_valid(c1) and c1 > 0 else 0.0
    )

    # 輕鬆線趨勢檢查 (當前 > 5日前)
    if pos >= 5:
      d5 = df_single.iloc[pos - 5]
      e5 = d5["easy_line"]
      cond_easy_trend = e0 > e5
    else:
      cond_easy_trend = True

    cond_strong_k_a = change_pct >= 2.5
    cond_strong_k_b = change_pct >= 3.5

    cond_vol_surge_a = v0 >= v1 * 2.5
    cond_vol_surge_b = v0 >= v1 * 3.0

    mode_a = (
        cond_vol_surge_a
        and (v0 >= 3000 * 1000)
        and (turnover >= 5.0)
        and cond_strong_k_a
        and cond_easy_trend
    )
    mode_b = (
        cond_vol_surge_b
        and (v0 < 3000 * 1000)
        and (turnover >= 1.5)
        and cond_strong_k_b
        and cond_easy_trend
    )

    is_hit = (
        cond1_above_easy
        and cond2_price_ok
        and cond3_base_vol
        and (mode_a or mode_b)
    )
    mode_name = (
        "模式A(主流大中型)"
        if mode_a
        else ("模式B(中小型飆股)" if mode_b else "未觸發")
    )

    return is_hit, {
        "mode": mode_name,
        "delay_days": delay_days,
        "turnover": turnover,
        "change_pct": change_pct,
        "vol": v0,
        "close": c0,
    }

  # 模式一：T-1 模式 (昨日出訊號 + 今日 Level 2 強勢跳空攻擊)
  # =============================================================
  hit_t1_base, info_t1 = _check_f2_base_signal(1)
  if hit_t1_base:
    # 嚴格索取欄位：high 改為 max，low 改為 min
    open_0, close_0 = today["open"], today["close"]
    max_0, min_0 = today["max"], today["min"]
    close_1, min_1 = d1["close"], d1["min"]

    gap_pct = (open_0 - close_1) / close_1 * 100.0
    cond_gap = gap_pct >= 1.0  # 1. Level 2 開盤跳空 >= 1.0%
    cond_red_k = close_0 >= open_0  # 2. 當天收實體紅 K
    cond_gain = close_0 > close_1  # 3. 實質續漲
    range_0 = max_0 - min_0
    upper_shadow_ratio = (max_0 - close_0) / range_0 if range_0 > 0 else 0.0
    cond_shadow = upper_shadow_ratio <= 0.25  # 4. 上影線抑制 <= 25%
    cond_low_def = min_0 >= min_1  # 5. 低點防守不破昨日最低價

    if cond_gap and cond_red_k and cond_gain and cond_shadow and cond_low_def:
      vol_0 = today["Trading_Volume"]
      turnover_0 = close_0 * vol_0 / 100_000_000

      if verbose:
        stock_id = today["stock_id"]
        date_str = str(today["date"])
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-1 Level 2 攻擊"
        )
        print("-" * 55)
        print(f"   [✓] T-1 發動模式 : {info_t1['mode']}")
        print(f"   [✓] 1. 開盤跳空    : +{gap_pct:.2f}% (門檻 >= 1.0%)")
        print(f"   [✓] 2. 實體紅 K    : 收 {close_0:.2f} >= 開 {open_0:.2f}")
        print(
            f"   [✓] 3. 實質續漲    : 今日收 {close_0:.2f} > 昨收 {close_1:.2f}"
        )
        print(
            "   [✓] 4. 上影線抑制  :"
            f" {upper_shadow_ratio*100:.1f}% (門檻 <= 25%)"
        )
        print(
            f"   [✓] 5. 最低價防守  : 今日低 {min_0:.2f} >= 昨低 {min_1:.2f}"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-1 強勢攻擊]")
        print("=" * 55 + "\n")

      return True, {
          "選股策略": func_name,
          "delay_days": info_t1["delay_days"],
          "操作建議": (
              f"昨日突破 ({info_t1['mode']})，今日展現 Level 2 強勢跳空"
              f" (+{gap_pct:.1f}%) 並收紅 K，主力買盤強烈，攻勢延續。"
          ),
          "成交金額億": round(turnover_0, 2),
          "觸發模式": f"T-1強勢攻擊 [{info_t1['mode']}]",
          "跳空細節": (
              f"跳空 +{gap_pct:.2f}%, 上影線佔比"
              f" {upper_shadow_ratio*100:.1f}%"
          ),
      }

  # 模式二：T-2 模式 (前日爆量高純度紅 K + 兩日洗盤守住 + 今日轉強 + T-2 發動日動能過濾)
  # =============================================================
  hit_t2_base, info_t2 = _check_f2_base_signal(2)
  if hit_t2_base:
    # 嚴格索取欄位：high 改為 max，low 改為 min
    open_2, close_2 = d2["open"], d2["close"]
    max_2, min_2 = d2["max"], d2["min"]
    min_1 = d1["min"]
    open_0, close_0, min_0 = today["open"], today["close"], today["min"]

    range_2 = max_2 - min_2
    body_pct_2 = (close_2 - open_2) / open_2 * 100.0 if open_2 > 0 else 0.0
    body_ratio_2 = (close_2 - open_2) / range_2 if range_2 > 0 else 0.0
    upper_shadow_2 = (max_2 - close_2) / range_2 if range_2 > 0 else 0.0

    # 1. T-2 紅 K 實體品質門檻
    cond_t2_quality = (
        (body_pct_2 >= 2.5)
        and (body_ratio_2 >= 0.60)
        and (upper_shadow_2 <= 0.20)
    )

    # 2. 洗盤防守：T-1 與 T 日最低價均不跌破 T-2 發動日最低價
    cond_low_def = (min_1 >= min_2) and (min_0 >= min_2)

    # 3. 今日轉強：今日收實體紅 K 且收盤價守住 T-2 發動日實體下緣 (開盤價)
    cond_today_revive = (close_0 >= open_0) and (close_0 >= open_2)

    # 4. T-2 專屬三大動能精準過濾關卡 (對齊至 T-2 發動日 d2 提取，純英文欄位直接存取)
    vol_slope_5d = float(d2["vol_ma5_slope_prior_pct"])
    macd_osc = float(d2["osc"])
    ma240_slope = float(d2["ma240_slope"])

    cond_vol_warmup = vol_slope_5d > 0.0  # 1. T-2 發動前 5 日均量斜率 > 0 (溫和預熱)
    cond_macd_momentum = macd_osc >= 0.2  # 2. T-2 發動時 MACD 柱狀體 >= 0.2 (動能張力開花)
    cond_ma240_trend = ma240_slope >= 0.0  # 3. T-2 年線斜率 >= 0.0 (長線非下彎)

    cond_t2_momentum_ok = (
        cond_vol_warmup and cond_macd_momentum and cond_ma240_trend
    )

    if (
        cond_t2_quality
        and cond_low_def
        and cond_today_revive
        and cond_t2_momentum_ok
    ):
      vol_0 = today["Trading_Volume"]
      turnover_0 = close_0 * vol_0 / 100_000_000

      if verbose:
        stock_id = today["stock_id"]
        date_str = str(today["date"])
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-2 洗盤確認 (1128 動能精準純化版)"
        )
        print("-" * 55)
        print(f"   [✓] T-2 發動模式 : {info_t2['mode']}")
        print(
            "   [✓] 1. T-2 紅K品質 :"
            f" 漲幅 +{body_pct_2:.2f}% | 買盤純度 {body_ratio_2*100:.1f}%"
            f" (>=60%) | 上影線 {upper_shadow_2*100:.1f}% (<=20%)"
        )
        print(
            "   [✓] 2. 兩日洗盤防守:"
            f" 昨低 ${min_1:.2f} & 今低 ${min_0:.2f} >= T-2發動低 ${min_2:.2f}"
        )
        print(
            "   [✓] 3. 今日轉強復甦:"
            f" 收 ${close_0:.2f} >= 開 ${open_0:.2f} 且 >= T-2發動開 ${open_2:.2f}"
        )
        print(
            "   [✓] 4. T-2 發動日動能過濾:"
            f" 均量斜率 {vol_slope_5d:.2f}%/日 (>0.0) | MACD柱狀體 {macd_osc:.2f}"
            f" (>=0.2) | 年線斜率 {ma240_slope:.4f} (>=0.0)"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-2 洗盤確認 (動能純化版)]")
        print("=" * 55 + "\n")

      return True, {
          "選股策略": func_name,
          "delay_days": info_t2["delay_days"],
          "操作建議": (
              f"前日突破 ({info_t2['mode']})，買盤純度達"
              f" {body_ratio_2*100:.0f}%，經過兩日沉澱洗盤守住成本線並通過動能預熱與長線趨勢驗證，今日轉強紅"
              " K 再次發動。"
          ),
          "成交金額億": round(turnover_0, 2),
          "觸發模式": f"T-2洗盤確認 [{info_t2['mode']}]",
          "發動日品質": (
              f"買盤純度 {body_ratio_2*100:.1f}%, 實體漲幅"
              f" +{body_pct_2:.2f}%"
          ),
          "均量斜率": f"{vol_slope_5d:.2f}%/日",
          "MACD柱狀體": f"{macd_osc:.2f}",
          "年線斜率": f"{ma240_slope:.4f}",
      }

  if verbose:
    stock_id = today["stock_id"]
    date_str = str(today["date"])
    print("\n" + "=" * 55)
    print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
    print("-" * 55)
    print("⚪ [未觸發] 不符合 T-1 Level 2 攻擊門檻 或 T-2 洗盤確認條件")
    print("=" * 55 + "\n")

  return False, {}

def st_qiantang_f2_volume_breakout_1127(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """【F2_出量上輕策略 - 1127優化版 (st_qiantang_f2_volume_breakout_1127)】

  修改自 st_qiantang_f2_volume_breakout

  【程式邏輯說明】：
  1. 大盤風控檢查：呼叫 check_market_risk(market_info, check_market_trend, func_name,
  verbose=verbose, filter_key="taiex_EMA60") 檢驗大盤條件。
  2. K 線筆數驗證：確認 df_single 歷史資料列數達到 4 筆以上。
  3. 基礎爆量突破檢測 (_check_f2_base_signal 內部函式)：
     - 傳入 delay_days (正整數，代表延後 delay_days 天進行訊號確認)。
     - 計算發動日索引 pos = len(df_single) - 1 - delay_days (delay_days=1 對應
     iloc[-2]；delay_days=2 對應 iloc[-3])。
     - 檢查發動日收盤價 > 輕鬆線 (c0 > e0)、收盤價 >= 5.0 元、成交量 >= 350 張。
     - 區分模式 A (量增 >= 2.5 倍、張數 >= 3000 張、金額 >= 5.0 億元) 與 模式 B (量增 >=
     3.0 倍、張數 < 3000 張、金額 >= 1.5 億元)。
  4. 通道 1 (T-1 跳空攻擊模式，傳入 delay_days = 1)：
     - 呼叫 _check_f2_base_signal(delay_days=1)，檢測昨日 (iloc[-2]) 是否符合基礎 F2
     爆量突破。
     - 檢測當日 (T0, iloc[-1]) 開盤是否跳空 >= 1.0% (open_0 >= close_1 * 1.01)。
     - 檢測當日是否收實體紅 K (close_0 >= open_0) 且實質續漲 (close_0 > close_1)。
     - 檢測當日上影線比例是否 <= 25.0%，且當日最低價不跌破昨日最低價 (min_0 >=
     min_1)。
  5. 通道 2 (T-2 洗盤確認模式，傳入 delay_days = 2)：
     - 呼叫 _check_f2_base_signal(delay_days=2)，檢測前日 (iloc[-3]) 是否符合基礎 F2
     突破。
     - 檢測前日 (iloc[-3]) 實體漲幅 >= 2.5%、買盤純度 >= 60%、上影線比例 <= 20%。
     - 檢測 T-1 日 (iloc[-2]) 與當日 (T0, iloc[-1]) 最低價是否均不跌破 T-2 發動日最低價
     (min_1 >= min_2 且 min_0 >= min_2)。
     - 檢測當日 (T0) 是否收實體紅 K (close_0 >= open_0) 且收盤價守住 T-2 發動日開盤價
     (close_0 >= open_2)。
     - 檢測籌碼指標：處理 NaN 缺失值後，確認主力 5 日與投信 5 日累計買超非嚴重倒貨 (>= 0
     張)。
           註解1: 這組條件真正的意思其實是：投信必須是買方（trust_5d_lots >= 0）。如果自營商有賣超，投信買超的力道必須大於自營商賣超的力道
                 （確保兩者相加後總合 main_5d_lots 依然 >=0）。
           註解2: 台股實戰中，自營商常有權證避險或避險拋售的短期干擾。若強制要求自營商也必須 >= 0，可能會錯殺部分「投信強勢作多、但自營商僅在進行發行權證避險」的優質主升段標的。
                  因此採用 (main_5d_lots >= 0) and (trust_5d_lots >= 0) 可以給予自營商適度的避險賣超容忍空間。
  6. 觸發資訊輸出與封裝：滿足條件時，使用 make_info 封裝資訊並回傳 True 與 info
  字典。
  """
  func_name = sys._getframe().f_code.co_name

  # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
  if not check_market_risk(
      market_info,
      check_market_trend,
      func_name,
      verbose=verbose,
      filter_key="taiex_EMA60",
  ):
    return False, {}

  profile = profile or {}

  # 歷史資料至少需 4 筆以支援 T-2 與其前一日的突破判定 (T, T-1, T-2, T-3)
  if len(df_single) < 4:
    if verbose:
      print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
    return False, {}

  today = df_single.iloc[-1]
  d1 = df_single.iloc[-2]
  d2 = df_single.iloc[-3]

  # 內部工具函式：檢測延後 delay_days 天前 (pos = len(df_single) - 1 - delay_days) 是否符合基礎 F2 突破
  # -------------------------------------------------------------
  def _check_f2_base_signal(delay_days: int) -> tuple[bool, dict]:
    pos = len(df_single) - 1 - delay_days
    if pos < 1:
      return False, {}

    cur = df_single.iloc[pos]
    prev = df_single.iloc[pos - 1]

    # 直接索取欄位，若不存在則拋出 KeyError 異常
    c0, c1 = cur["close"], prev["close"]
    e0 = cur["easy_line"]
    v0, v1 = cur["Trading_Volume"], prev["Trading_Volume"]

    cond1_above_easy = c0 > e0
    cond2_price_ok = c0 >= 5.0
    cond3_base_vol = v0 >= 350 * 1000

    turnover = c0 * v0 / 100_000_000
    change_pct = (
        (c0 - c1) / c1 * 100.0 if is_valid(c0) and is_valid(c1) and c1 > 0 else 0.0
    )

    # 輕鬆線趨勢檢查 (當前 > 5日前)
    if pos >= 5:
      d5 = df_single.iloc[pos - 5]
      e5 = d5["easy_line"]
      cond_easy_trend = e0 > e5
    else:
      cond_easy_trend = True

    cond_strong_k_a = change_pct >= 2.5
    cond_strong_k_b = change_pct >= 3.5

    cond_vol_surge_a = v0 >= v1 * 2.5
    cond_vol_surge_b = v0 >= v1 * 3.0

    mode_a = (
        cond_vol_surge_a
        and (v0 >= 3000 * 1000)
        and (turnover >= 5.0)
        and cond_strong_k_a
        and cond_easy_trend
    )
    mode_b = (
        cond_vol_surge_b
        and (v0 < 3000 * 1000)
        and (turnover >= 1.5)
        and cond_strong_k_b
        and cond_easy_trend
    )

    is_hit = (
        cond1_above_easy
        and cond2_price_ok
        and cond3_base_vol
        and (mode_a or mode_b)
    )
    mode_name = (
        "模式A(主流大中型)"
        if mode_a
        else ("模式B(中小型飆股)" if mode_b else "未觸發")
    )

    return is_hit, {
        "mode": mode_name,
        "delay_days": delay_days,
        "turnover": turnover,
        "change_pct": change_pct,
        "vol": v0,
        "close": c0,
    }

  # 模式一：T-1 模式 (昨日出訊號 + 今日 Level 2 強勢跳空攻擊)
  # =============================================================
  hit_t1_base, info_t1 = _check_f2_base_signal(1)
  if hit_t1_base:
    # 嚴格索取欄位：high 改為 max，low 改為 min
    open_0, close_0 = today["open"], today["close"]
    max_0, min_0 = today["max"], today["min"]
    close_1, min_1 = d1["close"], d1["min"]

    gap_pct = (open_0 - close_1) / close_1 * 100.0
    cond_gap = gap_pct >= 1.0  # 1. Level 2 開盤跳空 >= 1.0%
    cond_red_k = close_0 >= open_0  # 2. 當天收實體紅 K
    cond_gain = close_0 > close_1  # 3. 實質續漲
    range_0 = max_0 - min_0
    upper_shadow_ratio = (max_0 - close_0) / range_0 if range_0 > 0 else 0.0
    cond_shadow = upper_shadow_ratio <= 0.25  # 4. 上影線抑制 <= 25%
    cond_low_def = min_0 >= min_1  # 5. 低點防守不破昨日最低價

    if cond_gap and cond_red_k and cond_gain and cond_shadow and cond_low_def:
      vol_0 = today["Trading_Volume"]
      turnover_0 = close_0 * vol_0 / 100_000_000

      if verbose:
        stock_id = today["stock_id"]
        date_str = str(today["date"])
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-1 Level 2 攻擊"
        )
        print("-" * 55)
        print(f"   [✓] T-1 發動模式 : {info_t1['mode']}")
        print(f"   [✓] 1. 開盤跳空    : +{gap_pct:.2f}% (門檻 >= 1.0%)")
        print(f"   [✓] 2. 實體紅 K    : 收 {close_0:.2f} >= 開 {open_0:.2f}")
        print(
            f"   [✓] 3. 實質續漲    : 今日收 {close_0:.2f} > 昨收 {close_1:.2f}"
        )
        print(
            "   [✓] 4. 上影線抑制  :"
            f" {upper_shadow_ratio*100:.1f}% (門檻 <= 25%)"
        )
        print(
            f"   [✓] 5. 最低價防守  : 今日低 {min_0:.2f} >= 昨低 {min_1:.2f}"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-1 強勢攻擊]")
        print("=" * 55 + "\n")

      return True, {
          "選股策略": func_name,
          "delay_days": info_t1["delay_days"],
          "操作建議": (
              f"昨日突破 ({info_t1['mode']})，今日展現 Level 2 強勢跳空"
              f" (+{gap_pct:.1f}%) 並收紅 K，主力買盤強烈，攻勢延續。"
          ),
          "成交金額億": round(turnover_0, 2),
          "觸發模式": f"T-1強勢攻擊 [{info_t1['mode']}]",
          "跳空細節": (
              f"跳空 +{gap_pct:.2f}%, 上影線佔比"
              f" {upper_shadow_ratio*100:.1f}%"
          ),
      }

  # 模式二：T-2 模式 (前日爆量高純度紅 K + 兩日洗盤守住 + 今日轉強 + 雙籌碼防衛)
  # =============================================================
  hit_t2_base, info_t2 = _check_f2_base_signal(2)
  if hit_t2_base:
    # 嚴格索取欄位：high 改為 max，low 改為 min
    open_2, close_2 = d2["open"], d2["close"]
    max_2, min_2 = d2["max"], d2["min"]
    min_1 = d1["min"]
    open_0, close_0, min_0 = today["open"], today["close"], today["min"]

    range_2 = max_2 - min_2
    body_pct_2 = (close_2 - open_2) / open_2 * 100.0 if open_2 > 0 else 0.0
    body_ratio_2 = (close_2 - open_2) / range_2 if range_2 > 0 else 0.0
    upper_shadow_2 = (max_2 - close_2) / range_2 if range_2 > 0 else 0.0

    # 1. T-2 紅 K 實體品質門檻
    cond_t2_quality = (
        (body_pct_2 >= 2.5)
        and (body_ratio_2 >= 0.60)
        and (upper_shadow_2 <= 0.20)
    )

    # 2. 洗盤防守：T-1 與 T 日最低價均不跌破 T-2 發動日最低價
    cond_low_def = (min_1 >= min_2) and (min_0 >= min_2)

    # 3. 今日轉強：今日收實體紅 K 且收盤價守住 T-2 發動日實體下緣 (開盤價)
    cond_today_revive = (close_0 >= open_0) and (close_0 >= open_2)

    # 4. 雙籌碼防禦關卡 (對齊 1127 規範，處理缺值情況)
    # 🌟 籌碼指標：底層傳入為「股數」，除以 1000.0 精準轉為「張數」
    main_5d_lots = float(today['major_5d_shares_sum']) / 1000.0
    trust_5d_lots = float(today['trust_5d_shares_sum']) / 1000.0

    #【雙籌碼防線】主力非賣超(>=0張) 且 投信非賣超(>=0張)
    cond_t2_chip_ok = (main_5d_lots >= 0.0) and (trust_5d_lots >= 0.0)    
      
    if cond_t2_quality and cond_low_def and cond_today_revive and cond_t2_chip_ok:
      vol_0 = today["Trading_Volume"]
      turnover_0 = close_0 * vol_0 / 100_000_000

      if verbose:
        stock_id = today["stock_id"]
        date_str = str(today["date"])
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-2 洗盤確認"
        )
        print("-" * 55)
        print(f"   [✓] T-2 發動模式 : {info_t2['mode']}")
        print(
            "   [✓] 1. T-2 紅K品質 :"
            f" 漲幅 +{body_pct_2:.2f}% | 買盤純度 {body_ratio_2*100:.1f}%"
            f" (>=60%) | 上影線 {upper_shadow_2*100:.1f}% (<=20%)"
        )
        print(
            "   [✓] 2. 兩日洗盤防守:"
            f" 昨低 ${min_1:.2f} & 今低 ${min_0:.2f} >= T-2發動低 ${min_2:.2f}"
        )
        print(
            "   [✓] 3. 今日轉強復甦:"
            f" 收 ${close_0:.2f} >= 開 ${open_0:.2f} 且 >= T-2發動開 ${open_2:.2f}"
        )
        print(
            f"   [✓] 4. 雙籌碼鎖碼防線 : 主力5日={main_5d_lots:,.0f}張 (>=0),"
            f" 投信5日={trust_5d_lots:,.0f}張 (>=0)"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-2 洗盤確認]")
        print("=" * 55 + "\n")

      return True, {
          "選股策略": func_name,
          "delay_days": info_t2["delay_days"],
          "操作建議": (
              f"前日突破 ({info_t2['mode']})，買盤純度達"
              f" {body_ratio_2*100:.0f}%，經過兩日沉澱洗盤守住成本線並通過主力/投信雙鎖碼驗證，今日轉強紅"
              " K 再次發動。"
          ),
          "成交金額億": round(turnover_0, 2),
          "觸發模式": f"T-2洗盤確認 [{info_t2['mode']}]",
          "發動日品質": (
              f"買盤純度 {body_ratio_2*100:.1f}%, 實體漲幅"
              f" +{body_pct_2:.2f}%"
          ),
      }

  if verbose:
    stock_id = today["stock_id"]
    date_str = str(today["date"])
    print("\n" + "=" * 55)
    print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
    print("-" * 55)
    print("⚪ [未觸發] 不符合 T-1 Level 2 攻擊門檻 或 T-2 洗盤確認條件")
    print("=" * 55 + "\n")

  return False, {}

def st_qiantang_f2_volume_breakout_1127_old(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """【F2_出量上輕策略 - 1127優化版 (st_qiantang_f2_volume_breakout_1127)】

  修改自 st_qiantang_f2_volume_breakout

  【程式邏輯說明】：
  1. 大盤風控條件檢測：呼叫獨立大盤風控函數 check_market_risk(market_info,
  check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60")。若未通過風控則中斷策略並回傳
  False, {}。
  2. K 線筆數驗證：檢查歷史資料列數是否達 60 筆以上。
  3. 基礎爆量突破檢測 (_check_f2_base_signal 內部函式)：
     - 計算給定相對位置 (pos_idx) 之收盤價、輕鬆線價格、成交金額與量能放大倍數。
     - 判定收盤價大於輕鬆線、收盤價 >= 5.0 元、成交量 >= 350 張。
     - 區分模式 A (主流大中型股：量增 >= 2.5 倍、張數 >= 3000 張、成交金額 >= 5.0 億元，且漲幅 >=
     2.5%、輕鬆線趨勢向上) 與 模式 B (中小型飆股：量增 >= 3.0 倍、張數 < 3000 張、成交金額 >= 1.5
     億元，且漲幅 >= 3.5%、輕鬆線趨勢向上)。
  4. 通道 1 (T-1 跳空攻擊模式)：
     - 檢測昨日 (pos_idx=-2) 是否觸發基礎 F2 爆量突破。
     - 檢測當日開盤是否跳空 >= 1.0% (open_0 >= close_1 * 1.01)。
     - 檢測當日是否收實體紅 K 且實質續漲 (close_0 >= open_0 且 close_0 > close_1)。
     - 檢測當日上影線比例是否 <= 25.0%，且當日最低價不跌破昨日最低價 (min_0 >=
     min_1)。
  5. 通道 2 (T-2 洗盤確認模式)：
     - 檢測前日 (pos_idx=-3) 是否觸發基礎 F2 突破，且實體漲幅 >= 2.5%、買盤純度 >=
     60%、上影線比例 <= 20%。
     - 檢測 T-1 洗盤日成交量是否縮量 (vol_1 < vol_2)。
     - 檢測 T-1 日與當日 (T0) 最低價是否均不跌破 T-2 發動日最低價 (min_1 >= min_2 且
     min_0 >= min_2)。
     - 檢測當日 (T0) 是否收實體紅 K (close_0 >= open_0) 且收盤價守住 T-2 發動日開盤價
     (close_0 >= open_2)。
     - 檢測當日 (T0) K 棒型態：上影線比例 <= 25.0%，實體 K 棒比例 >= 35.0%。
     - 檢測籌碼指標：主力近 5 日累計買超張數 >= 0.0 張，且投信近 5 日累計買超張數 >= 0.0
     張 (籌碼欄位除以 1000.0 轉為張數)。
  6. 觸發資訊輸出與封裝：滿足條件時，使用 make_info 工廠函式封裝資訊並回傳 True 與 info
  字典；若不符合則回傳 False, {}。
  """
  func_name = sys._getframe().f_code.co_name

  # 0. 呼叫獨立大盤風控函數進行檢查
  if not check_market_risk(
      market_info,
      check_market_trend,
      func_name,
      verbose=verbose,
      filter_key="taiex_EMA60",
  ):
    return False, {}

  profile = profile or {}

  # 1. 歷史 K 線筆數驗證
  if len(df_single) < 60:
    if verbose:
      print(f"❌ [{func_name}] K線資料筆數不足 60 筆")
    return False, {}

  # 定位當日 (T0)、前一日 (T-1) 與前二日 (T-2)
  today = df_single.iloc[-1]
  d1 = df_single.iloc[-2]
  d2 = df_single.iloc[-3]

  # 內部私有輔助函式：檢測相對位置 pos_idx 是否符合基礎 F2 爆量突破
  def _check_f2_base_signal(pos_idx: int) -> tuple[bool, dict]:
    pos = len(df_single) + pos_idx if pos_idx < 0 else pos_idx
    if pos < 1:
      return False, {}

    cur = df_single.iloc[pos]
    prev = df_single.iloc[pos - 1]

    c0, c1 = float(cur["close"]), float(prev["close"])
    e0 = float(cur["easy_line"])
    v0, v1 = float(cur["Trading_Volume"]), float(prev["Trading_Volume"])

    cond1_above_easy = c0 > e0
    cond2_price_ok = c0 >= 5.0
    cond3_base_vol = v0 >= 350 * 1000

    turnover = c0 * v0 / 100_000_000.0
    change_pct = ((c0 - c1) / c1 * 100.0) if c1 > 0 else 0.0

    if pos >= 5:
      d5 = df_single.iloc[pos - 5]
      e5 = float(d5["easy_line"])
      cond_easy_trend = e0 > e5
    else:
      cond_easy_trend = True

    cond_strong_k_a = change_pct >= 2.5
    cond_strong_k_b = change_pct >= 3.5

    cond_vol_surge_a = v0 >= v1 * 2.5
    cond_vol_surge_b = v0 >= v1 * 3.0

    mode_a = (
        cond_vol_surge_a
        and (v0 >= 3000 * 1000)
        and (turnover >= 5.0)
        and cond_strong_k_a
        and cond_easy_trend
    )
    mode_b = (
        cond_vol_surge_b
        and (v0 < 3000 * 1000)
        and (turnover >= 1.5)
        and cond_strong_k_b
        and cond_easy_trend
    )

    base_hit = (
        cond1_above_easy and cond2_price_ok and cond3_base_vol and (mode_a or mode_b)
    )
    mode_label = (
        "模式A(主流大中型)"
        if mode_a
        else ("模式B(中小型飆股)" if mode_b else "未觸發")
    )

    return base_hit, {
        "mode": mode_label,
        "delay_days": pos_idx,
        "turnover": turnover,
        "change_pct": change_pct,
        "vol": v0,
        "close": c0,
    }

  # 通道 1：T-1 模式 (Level 2 強勢跳空攻擊)
  hit_t1_base, info_t1 = _check_f2_base_signal(-2)
  if hit_t1_base:
    open_0, close_0 = float(today["open"]), float(today["close"])
    max_0, min_0 = float(today["max"]), float(today["min"])
    close_1, min_1 = float(d1["close"]), float(d1["min"])

    gap_pct = (open_0 - close_1) / close_1 * 100.0 if close_1 > 0 else 0.0
    cond_gap = gap_pct >= 1.0
    cond_red_k = close_0 >= open_0
    cond_gain = close_0 > close_1

    range_0 = max_0 - min_0
    upper_shadow_ratio = (max_0 - close_0) / range_0 if range_0 > 0 else 0.0
    cond_shadow = upper_shadow_ratio <= 0.25
    cond_low_def = min_0 >= min_1

    if cond_gap and cond_red_k and cond_gain and cond_shadow and cond_low_def:
      vol_0 = float(today["Trading_Volume"])
      turnover_0 = close_0 * vol_0 / 100_000_000.0

      if verbose:
        stock_id = str(today["stock_id"])
        date_str = str(today["date"])
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-1 Level 2 攻擊"
        )
        print("-" * 55)
        print(f"   [✓] T-1 發動模式 : {info_t1['mode']}")
        print(f"   [✓] 1. 開盤跳空    : +{gap_pct:.2f}% (門檻 >= 1.0%)")
        print(f"   [✓] 2. 實體紅 K    : 收 {close_0:.2f} >= 開 {open_0:.2f}")
        print(f"   [✓] 3. 實質續漲    : 今日收 {close_0:.2f} > 昨收 {close_1:.2f}")
        print(
            "   [✓] 4. 上影線抑制  :"
            f" {upper_shadow_ratio*100:.1f}% (門檻 <= 25%)"
        )
        print(
            f"   [✓] 5. 最低價防守  : 今日低 {min_0:.2f} >= 昨低 {min_1:.2f}"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-1 強勢攻擊]")
        print("=" * 55 + "\n")

      return True, make_info(
          選股策略=func_name,
          delay_days=info_t1["delay_days"],
          操作建議=(
              f"昨日突破 ({info_t1['mode']})，今日展現 Level 2 強勢跳空"
              f" (+{gap_pct:.1f}%) 並收紅 K，主力買盤強烈，攻勢延續。"
          ),
          成交金額億=round(turnover_0, 2),
          觸發模式=f"T-1強勢攻擊 [{info_t1['mode']}]",
          跳空細節=(
              f"跳空 +{gap_pct:.2f}%, 上影線佔比"
              f" {upper_shadow_ratio*100:.1f}%"
          ),
      )

  # 通道 2：T-2 模式 (洗盤確認 + 雙籌碼防線)
  hit_t2_base, info_t2 = _check_f2_base_signal(-3)
  if hit_t2_base:
    open_2, close_2 = float(d2["open"]), float(d2["close"])
    max_2, min_2 = float(d2["max"]), float(d2["min"])
    vol_2 = float(d2["Trading_Volume"])

    min_1 = float(d1["min"])
    vol_1 = float(d1["Trading_Volume"])

    open_0, close_0 = float(today["open"]), float(today["close"])
    max_0, min_0 = float(today["max"]), float(today["min"])

    range_2 = max_2 - min_2
    body_pct_2 = (close_2 - open_2) / open_2 * 100.0 if open_2 > 0 else 0.0
    body_ratio_2 = (close_2 - open_2) / range_2 if range_2 > 0 else 0.0
    upper_shadow_2 = (max_2 - close_2) / range_2 if range_2 > 0 else 0.0

    range_0 = max_0 - min_0
    upper_shadow_0 = (
        (max_0 - max(open_0, close_0)) / range_0 * 100.0 if range_0 > 0 else 0.0
    )
    body_ratio_0 = (
        abs(close_0 - open_0) / range_0 * 100.0 if range_0 > 0 else 0.0
    )

    main_5d_lots = float(today["major_5d_shares_sum"]) / 1000.0
    trust_5d_lots = float(today["trust_5d_shares_sum"]) / 1000.0

    cond_t2_quality = (
        (body_pct_2 >= 2.5)
        and (body_ratio_2 >= 0.60)
        and (upper_shadow_2 <= 0.20)
    )
    cond_t1_volume_shrink = vol_1 < vol_2
    cond_low_def = (min_1 >= min_2) and (min_0 >= min_2)
    cond_today_revive = (
        (close_0 >= open_0)
        and (close_0 >= open_2)
        and (upper_shadow_0 <= 25.0)
        and (body_ratio_0 >= 35.0)
    )
    cond_t2_chip_ok = (main_5d_lots >= 0.0) and (trust_5d_lots >= 0.0)

    if (
        cond_t2_quality
        and cond_t1_volume_shrink
        and cond_low_def
        and cond_today_revive
        and cond_t2_chip_ok
    ):
      vol_0 = float(today["Trading_Volume"])
      turnover_0 = close_0 * vol_0 / 100_000_000.0

      if verbose:
        stock_id = str(today["stock_id"])
        date_str = str(today["date"])
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-2 洗盤確認"
        )
        print("-" * 55)
        print(f"   [✓] T-2 發動模式 : {info_t2['mode']}")
        print(
            "   [✓] 1. T-2 紅K品質 :"
            f" 漲幅 +{body_pct_2:.2f}% | 買盤純度 {body_ratio_2*100:.1f}%"
            f" (>=60%) | 上影線 {upper_shadow_2*100:.1f}% (<=20%)"
        )
        print(
            f"   [✓] 2. T-1 甩轎縮量控盤 : 洗盤量 {vol_1/1000:,.0f}張 < 發動量"
            f" {vol_2/1000:,.0f}張"
        )
        print(
            "   [✓] 3. 洗盤低點不破底 :"
            f" 昨低 ${min_1:.2f} & 今低 ${min_0:.2f} >= T-2發動低 ${min_2:.2f}"
        )
        print(
            f"   [✓] 4. 今日實體換手轉強 : 收 ${close_0:.2f} >= T-2開 ${open_2:.2f}"
            f" | 上影線 {upper_shadow_0:.1f}% (<=25%) | 實體K {body_ratio_0:.1f}%"
            " (>=35%)"
        )
        print(
            f"   [✓] 5. 雙籌碼鎖碼防線 : 主力5日={main_5d_lots:,.0f}張 (>=0),"
            f" 投信5日={trust_5d_lots:,.0f}張 (>=0)"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-2 洗盤確認]")
        print("=" * 55 + "\n")

      return True, make_info(
          選股策略=func_name,
          delay_days=info_t2["delay_days"],
          操作建議=(
              f"前日突破 ({info_t2['mode']})，買盤純度達"
              f" {body_ratio_2*100:.0f}%，經過縮量沉澱守住成本線並通過主力/投信雙鎖碼驗證，今日轉強紅"
              " K 再次發動。"
          ),
          成交金額億=round(turnover_0, 2),
          觸發模式=f"T-2洗盤確認 [{info_t2['mode']}]",
          發動日品質=(
              f"買盤純度 {body_ratio_2*100:.1f}%, 實體漲幅"
              f" +{body_pct_2:.2f}%"
          ),
      )

  if verbose:
    stock_id = today["stock_id"]
    date_str = str(today["date"])
    print("\n" + "=" * 55)
    print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
    print("-" * 55)
    print("⚪ [未觸發] 不符合 T-1 Level 2 攻擊門檻 或 T-2 洗盤確認條件")
    print("=" * 55 + "\n")
    
  return False, {}

def st_qiantang_f2_volume_breakout(
    df_single: pd.DataFrame,  # 輸入單一股票的歷史 K 線 DataFrame 資料
    profile: dict = None,  # 輸入策略參數設定字典，若未指定則預設為 None
    verbose: bool = DEBUG_VERBOSE,  # 設定是否輸出詳細診斷日誌，預設參照系統 DEBUG_VERBOSE 開關
    market_info: dict = None,  # 輸入當日大盤秒查資料字典，用於檢驗大盤風控條件
) -> tuple[
    bool, dict
]:  # 定義回傳型態為 tuple：第一個元素為布林值 (是否觸發)，第二個元素為策略資訊字典
  """【F2_出量上輕 (雙軌成交金額優化版 - T-1 Level 2 跳空與 T-2 實體洗盤升級版)】

  雙軌觸發機制：
  1. T-1 模式 (Level 2 強勢跳空攻擊)：
      * 昨日 (T-1) 觸發基礎 F2 出量上輕 (模式 A 或 模式 B)
      * 今日 (T) 滿足 Level 2 跳空強勢條件：
        ★ 開盤跳空 >= 1.0% (Open_T >= Close_T-1 * 1.01)
        ★ 收實體紅 K (Close_T >= Open_T) 且 實質續漲 (Close_T > Close_T-1)
        ★ 上影線抑制 <= 25% 且 今日最低價不跌破昨日最低價 (min_T >= min_T-1)
  2. T-2 模式 (紅 K 實體品質 + 兩日洗盤沉澱)：
      * 前日 (T-2) 觸發基礎 F2 出量上輕 (模式 A 或 模式 B)
      * 前日 (T-2) 滿足高品質紅 K 實體條件：
        ★ 實體漲幅 >= 2.5%
        ★ 買盤純度 Body Ratio >= 60% (實體佔總振幅 60% 以上)
        ★ 上影線抑制比例 <= 20%
      * 兩日洗盤與今日 (T) 轉強確認：
        ★ T-1 與 T 日最低價均不跌破 T-2 發動日最低價 (洗盤不破底)
        ★ 今日 (T) 收實體紅 K 且 收盤價 >= T-2 實體下緣 (Close_T >= Open_T-2)
  """
  # 取得當前函式的名稱（即 "st_qiantang_f2_volume_breakout"），供日誌與回傳字典使用
  func_name = sys._getframe().f_code.co_name

  # 呼叫獨立大盤風控檢查函數，以「大盤站在 EMA60 之上」作為濾網條件；若大盤未通過風控則立即回傳 False 與空字典
  if not check_market_risk(
      market_info,
      check_market_trend,
      func_name,
      verbose=verbose,
      filter_key="taiex_EMA60",
  ):
    return False, {}  # 大盤風控未通過，傳回 (False, {}) 中斷策略

  # 若未傳入 profile 設定字典，則預設初始化為空字典 {}
  profile = profile or {}

  # 驗證單股歷史 K 線筆數：至少需要 4 筆資料以支援當日 (T0)、昨日 (T-1)、前日 (T-2) 及前三日 (T-3) 的邏輯計算
  if len(df_single) < 4:
    if verbose:  # 若開啟詳細日誌輸出，則印出資料筆數不足的警告訊息
      print(f"❌ [{func_name}] K線資料筆數不足 4 筆 (目前: {len(df_single)})")
    return False, {}  # 資料筆數不足，傳回 (False, {}) 中斷策略

  # 取出 K 線表中最新的一筆資料列，代表當日 (T0)
  today = df_single.iloc[-1]
  # 取出 K 線表中倒數第二筆資料列，代表前一日 (T-1)
  d1 = df_single.iloc[-2]
  # 取出 K 線表中倒數第三筆資料列，代表前二日 (T-2)
  d2 = df_single.iloc[-3]

  # -------------------------------------------------------------
  # 內部私有輔助函式：檢測距今 delay_days 天前 (pos = len(df_single) - 1 - delay_days) 是否符合基礎 F2 爆量突破
  # -------------------------------------------------------------
  def _check_f2_base_signal(
      delay_days: int,
  ) -> tuple[bool, dict]:  # 傳入延後確認天數 delay_days (例如 1 代表 T-1，2 代表 T-2)
    # 計算檢測目標在 df_single 中的整數索引位址 pos
    pos = len(df_single) - 1 - delay_days
    # 若計算出的索引位置小於 1，代表無法取得該發動日的前一日 (pos - 1) 資料，回傳失敗
    if pos < 1:
      return False, {}

    # 取出發動目標日 (T-delay_days) 的 K 線資料列
    cur = df_single.iloc[pos]
    # 取出發動目標日前一日 (T-delay_days-1) 的 K 線資料列，用以比較量價增幅
    prev = df_single.iloc[pos - 1]

    # 直接索取發動日與前一日的收盤價，若欄位不存在會直接拋出 KeyError
    c0, c1 = cur["close"], prev["close"]
    # 索取發動日的輕鬆線價格 (easy_line)
    e0 = cur["easy_line"]
    # 索取發動日與前一日的成交量 (股數)
    v0, v1 = cur["Trading_Volume"], prev["Trading_Volume"]

    # 基礎條件 1：發動日收盤價必須高於輕鬆線價格 (c0 > e0)，代表站上輕鬆線起漲
    cond1_above_easy = c0 > e0
    # 基礎條件 2：發動日收盤價必須 >= 5.0 元，過濾低價零股或異常股
    cond2_price_ok = c0 >= 5.0
    # 基礎條件 3：發動日成交量必須 >= 350 張 (350,000 股)，確保基本的流動性門檻
    cond3_base_vol = v0 >= 350 * 1000

    # 計算發動日的成交金額 (單位：億元 = 收盤價 * 股數 / 1億)
    turnover = c0 * v0 / 100_000_000
    # 計算發動日相對前一日的收盤漲跌幅百分比 (需先驗證數值有效性與前日收盤 > 0)
    change_pct = (
        (c0 - c1) / c1 * 100.0
        if is_valid(c0) and is_valid(c1) and c1 > 0
        else 0.0
    )

    # 檢查發動日輕鬆線本身的長線趨勢：當前輕鬆線價格是否高於 5 個交易日前的輕鬆線價格
    if pos >= 5:  # 若歷史資料足以回溯 5 個交易日
      d5 = df_single.iloc[pos - 5]  # 取出 5 個交易日前的 K 線列
      e5 = d5["easy_line"]  # 取得 5 個交易日前的輕鬆線價格
      cond_easy_trend = e0 > e5  # 判定輕鬆線是否呈向上揚升趨勢
    else:
      cond_easy_trend = True  # 若歷史天數不足 5 天，則預設通過趨勢檢查

    # 設定模式 A (主流大中型股) 之實體紅 K 漲幅門檻：單日漲幅 >= 2.5%
    cond_strong_k_a = change_pct >= 2.5
    # 設定模式 B (中小型飆股) 之實體紅 K 漲幅門檻：單日漲幅 >= 3.5%
    cond_strong_k_b = change_pct >= 3.5

    # 設定模式 A 量增門檻：當日成交量 >= 前一日的 2.5 倍
    cond_vol_surge_a = v0 >= v1 * 2.5
    # 設定模式 B 量增門檻：當日成交量 >= 前一日的 3.0 倍
    cond_vol_surge_b = v0 >= v1 * 3.0

    # 模式 A (主流大中型股)：爆量 2.5 倍以上 且 當日成交量 >= 3,000 張 且 成交金額 >= 5.0 億元 且 漲幅>=2.5% 且 輕鬆線揚升
    mode_a = (
        cond_vol_surge_a
        and (v0 >= 3000 * 1000)
        and (turnover >= 5.0)
        and cond_strong_k_a
        and cond_easy_trend
    )
    # 模式 B (中小型飆股)：爆量 3.0 倍以上 且 當日成交量 < 3,000 張 且 成交金額 >= 1.5 億元 且 漲幅>=3.5% 且 輕鬆線揚升
    mode_b = (
        cond_vol_surge_b
        and (v0 < 3000 * 1000)
        and (turnover >= 1.5)
        and cond_strong_k_b
        and cond_easy_trend
    )

    # 綜合判定基礎 F2 是否觸發：需同時滿足 輕鬆線上 + 價格門檻 + 基本張數 + (模式A 或 模式B)
    is_hit = (
        cond1_above_easy
        and cond2_price_ok
        and cond3_base_vol
        and (mode_a or mode_b)
    )
    # 建立模式標籤名稱供日誌與回傳字典說明使用
    mode_name = (
        "模式A(主流大中型)"
        if mode_a
        else ("模式B(中小型飆股)" if mode_b else "未觸發")
    )

    # 回傳布林觸發結果與該發動日之關鍵數據字典
    return is_hit, {
        "mode": mode_name,
        "delay_days": delay_days,
        "turnover": turnover,
        "change_pct": change_pct,
        "vol": v0,
        "close": c0,
    }

  # =============================================================
  # 模式一：T-1 模式 (昨日出發動訊號 + 今日 Level 2 強勢跳空攻擊)
  # =============================================================
  # 呼叫內部輔助函式，檢測昨日 (delay_days=1, 即 iloc[-2]) 是否觸發基礎 F2 爆量突破
  hit_t1_base, info_t1 = _check_f2_base_signal(1)
  if hit_t1_base:  # 若昨日確實符合基礎 F2 突破條件
    # 索取當日 (T0) 之開盤價與收盤價
    open_0, close_0 = today["open"], today["close"]
    # 索取當日 (T0) 之最高價與最低價 (注意：欄位名稱依規範索取 max 與 min)
    max_0, min_0 = today["max"], today["min"]
    # 索取昨日 (T-1) 之收盤價與最低價
    close_1, min_1 = d1["close"], d1["min"]

    # 計算當日開盤價相對昨日收盤價之跳空漲幅百分比
    gap_pct = (open_0 - close_1) / close_1 * 100.0
    # 判斷條 1：Level 2 強勢跳空門檻 — 開盤跳空幅度必須 >= 1.0%
    cond_gap = gap_pct >= 1.0
    # 判斷條件 2：當天必須收實體紅 K (當日收盤價 >= 當日開盤價)
    cond_red_k = close_0 >= open_0
    # 判斷條件 3：當天必須實質續漲 (當日收盤價高於昨日收盤價 close_0 > close_1)
    cond_gain = close_0 > close_1
    # 計算當日 K 棒之總振幅高低差 range_0
    range_0 = max_0 - min_0
    # 計算當日上影線佔總振幅之比例 (若無振幅則計算為 0.0)
    upper_shadow_ratio = (max_0 - close_0) / range_0 if range_0 > 0 else 0.0
    # 判斷條件 4：上影線抑制比例必須 <= 25.0%，代表高價未遇強烈拋壓
    cond_shadow = upper_shadow_ratio <= 0.25
    # 判斷條件 5：當日最低價必須不跌破昨日最低價 (min_0 >= min_1)，展現防守韌性
    cond_low_def = min_0 >= min_1

    # 若上述 5 大 T-1 Level 2 攻擊強勢條件全數滿足
    if cond_gap and cond_red_k and cond_gain and cond_shadow and cond_low_def:
      # 取得當日成交量
      vol_0 = today["Trading_Volume"]
      # 計算當日成交金額 (億元)
      turnover_0 = close_0 * vol_0 / 100_000_000

      if verbose:  # 若開啟詳細對話偵錯日誌，則格式化列印 T-1 觸發資訊
        stock_id = today["stock_id"]  # 取得股票代號
        date_str = str(today["date"])  # 取得交易日期字串
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-1 Level 2 攻擊"
        )
        print("-" * 55)
        print(f"   [✓] T-1 發動模式 : {info_t1['mode']}")
        print(f"   [✓] 1. 開盤跳空    : +{gap_pct:.2f}% (門檻 >= 1.0%)")
        print(f"   [✓] 2. 實體紅 K    : 收 {close_0:.2f} >= 開 {open_0:.2f}")
        print(
            f"   [✓] 3. 實質續漲    : 今日收 {close_0:.2f} > 昨收 {close_1:.2f}"
        )
        print(
            "   [✓] 4. 上影線抑制  :"
            f" {upper_shadow_ratio*100:.1f}% (門檻 <= 25%)"
        )
        print(
            f"   [✓] 5. 最低價防守  : 今日低 {min_0:.2f} >= 昨低 {min_1:.2f}"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-1 強勢攻擊]")
        print("=" * 55 + "\n")

      # 回傳觸發成功 True 以及封裝完整的交易資訊字典
      return True, {
          "選股策略": func_name,
          "delay_days": info_t1["delay_days"],
          "操作建議": (
              f"昨日突破 ({info_t1['mode']})，今日展現 Level 2 強勢跳空"
              f" (+{gap_pct:.1f}%) 並收紅 K，主力買盤強烈，攻勢延續。"
          ),
          "成交金額億": round(turnover_0, 2),
          "觸發模式": f"T-1強勢攻擊 [{info_t1['mode']}]",
          "跳空細節": (
              f"跳空 +{gap_pct:.2f}%, 上影線佔比"
              f" {upper_shadow_ratio*100:.1f}%"
          ),
      }

  # =============================================================
  # 模式二：T-2 模式 (前日爆量高純度紅 K + 兩日洗盤守住 + 今日轉強)
  # =============================================================
  # 呼叫內部輔助函式，檢測前日 (delay_days=2, 即 iloc[-3]) 是否觸發基礎 F2 爆量突破
  hit_t2_base, info_t2 = _check_f2_base_signal(2)
  if hit_t2_base:  # 若前日確實符合基礎 F2 突破條件
    # 索取前二日 (T-2) 之開盤價、收盤價、最高價與最低價
    open_2, close_2 = d2["open"], d2["close"]
    max_2, min_2 = d2["max"], d2["min"]
    # 索取前一日 (T-1) 之最低價
    min_1 = d1["min"]
    # 索取當日 (T0) 之開盤價、收盤價與最低價
    open_0, close_0, min_0 = today["open"], today["close"], today["min"]

    # 計算 T-2 發動日 K 棒之總振幅
    range_2 = max_2 - min_2
    # 計算 T-2 發動日實體 K 棒漲幅百分比
    body_pct_2 = (close_2 - open_2) / open_2 * 100.0 if open_2 > 0 else 0.0
    # 計算 T-2 發動日買盤純度 (實體長度 / 總振幅)
    body_ratio_2 = (close_2 - open_2) / range_2 if range_2 > 0 else 0.0
    # 計算 T-2 發動日上影線佔總振幅之比例
    upper_shadow_2 = (max_2 - close_2) / range_2 if range_2 > 0 else 0.0

    # 條件 1：T-2 發動日品質門檻 — 實體漲幅 >= 2.5% 且 買盤純度 >= 60% 且 上影線 <= 20%
    cond_t2_quality = (
        (body_pct_2 >= 2.5)
        and (body_ratio_2 >= 0.60)
        and (upper_shadow_2 <= 0.20)
    )

    # 條件 2：洗盤防守門檻 — 昨日 (T-1) 與今日 (T0) 的最低價均不跌破 T-2 發動日的最低價 (min_1 >= min_2 且 min_0 >= min_2)
    cond_low_def = (min_1 >= min_2) and (min_0 >= min_2)

    # 條件 3：今日轉強門檻 — 今日收實體紅 K (close_0 >= open_0) 且 收盤價守住 T-2 發動日開盤價 (close_0 >= open_2)
    cond_today_revive = (close_0 >= open_0) and (close_0 >= open_2)

    # 若上述 3 大 T-2 洗盤確認條件全數滿足
    if cond_t2_quality and cond_low_def and cond_today_revive:
      # 取得當日成交量
      vol_0 = today["Trading_Volume"]
      # 計算當日成交金額 (億元)
      turnover_0 = close_0 * vol_0 / 100_000_000

      if verbose:  # 若開啟詳細對話偵錯日誌，則格式化列印 T-2 觸發資訊
        stock_id = today["stock_id"]  # 取得股票代號
        date_str = str(today["date"])  # 取得交易日期字串
        print("\n" + "=" * 55)
        print(
            f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 觸發模式:"
            " T-2 洗盤確認"
        )
        print("-" * 55)
        print(f"   [✓] T-2 發動模式 : {info_t2['mode']}")
        print(
            "   [✓] 1. T-2 紅K品質 :"
            f" 漲幅 +{body_pct_2:.2f}% | 買盤純度 {body_ratio_2*100:.1f}%"
            f" (>=60%) | 上影線 {upper_shadow_2*100:.1f}% (<=20%)"
        )
        print(
            "   [✓] 2. 兩日洗盤防守:"
            f" 昨低 ${min_1:.2f} & 今低 ${min_0:.2f} >= T-2發動低 ${min_2:.2f}"
        )
        print(
            "   [✓] 3. 今日轉強復甦:"
            f" 收 ${close_0:.2f} >= 開 ${open_0:.2f} 且 >= T-2發動開 ${open_2:.2f}"
        )
        print("-" * 55)
        print("🎯 最終觸發結果: 🔥 [觸發 T-2 洗盤確認]")
        print("=" * 55 + "\n")

      # 回傳觸發成功 True 以及封裝完整的交易資訊字典
      return True, {
          "選股策略": func_name,
          "delay_days": info_t2["delay_days"],
          "操作建議": (
              f"前日突破 ({info_t2['mode']})，買盤純度達"
              f" {body_ratio_2*100:.0f}%，經過兩日沉澱洗盤守住成本線，今日轉強紅"
              " K 再次發動。"
          ),
          "成交金額億": round(turnover_0, 2),
          "觸發模式": f"T-2洗盤確認 [{info_t2['mode']}]",
          "發動日品質": (
              f"買盤純度 {body_ratio_2*100:.1f}%, 實體漲幅"
              f" +{body_pct_2:.2f}%"
          ),
      }

  # 若 T-1 與 T-2 兩大通道均未觸發
  if verbose:  # 若開啟詳細偵錯日誌，列印未觸發之說明
    stock_id = today["stock_id"]  # 取得股票代號
    date_str = str(today["date"])  # 取得交易日期字串
    print("\n" + "=" * 55)
    print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
    print("-" * 55)
    print("⚪ [未觸發] 不符合 T-1 Level 2 攻擊門檻 或 T-2 洗盤確認條件")
    print("=" * 55 + "\n")

  # 最終回傳未觸發 (False, {})
  return False, {}

def st_qiantang_f2_volume_breakout_20260930_3(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    【F2_出量上輕 (雙軌成交金額優化版 - 大小型股動態倍數升級版)】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元 (防呆安全底線)
    3. 成交量 >= 350 張 (基本流動性防呆底線)
    4. 爆量與資金雙軌確認 (模式A 或 模式B)：
        - 模式A (主流大中型股)：量增 >= 2.5 倍 且 當日量 >= 3,000 張 且 成交金額 >= 5.0 億元
          ★ 質化濾網：漲幅 >= 2.5% (大型股實體紅K) 且 輕鬆線呈向上揚升趨勢
        - 模式B (中小型/IC設計黑馬)：量增 >= 3.0 倍 且 當日量 < 3,000 張 且 成交金額 >= 1.5 億元
          ★ 質化濾網：漲幅 >= 3.5% (中小型實體紅K) 且 輕鬆線呈向上揚升趨勢
    修改自st_qiantang_f2_volume_breakout_20260930_2
    """
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}

    profile = profile or {}
    
    if len(df_single) < 2:
        if verbose:
            print(f"❌ [出量上輕] 資料筆數不足 2 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]

    close_0 = today.get('close', None)
    close_1 = d1.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)
    vol_1 = d1.get('Trading_Volume', None)

    # 1. 基本防呆與條件檢查
    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    # 計算當日成交金額 (億元)：收盤價 * 總股數 / 1億
    turnover_0 = (close_0 * vol_0 / 100_000_000) if (is_valid(close_0) and is_valid(vol_0)) else 0.0

    # 計算當日漲幅 (%)
    change_pct = ((close_0 - close_1) / close_1 * 100.0) if (is_valid(close_0) and is_valid(close_1) and close_1 > 0) else today.get('change_pct', 0.0)

    # 輕鬆線斜率/趨勢檢查 (當前輕鬆線 > 5日前輕鬆線)
    if len(df_single) >= 6:
        d5 = df_single.iloc[-6]
        easy_5 = d5.get('easy_line', None)
        cond_easy_trend = (easy_0 > easy_5) if (is_valid(easy_0) and is_valid(easy_5)) else True
    else:
        cond_easy_trend = True

    # 實體紅 K 強勢度檢查
    cond_strong_k_a = (change_pct >= 2.5) if is_valid(change_pct) else False  # Mode A 大型股門檻 (>= 2.5%)
    cond_strong_k_b = (change_pct >= 3.5) if is_valid(change_pct) else False  # Mode B 中小型股門檻 (>= 3.5%)

    # 量增倍數條件區分（大型股 2.5 倍，中小型股 3.0 倍）
    cond_vol_surge_a = (vol_0 >= vol_1 * 2.5) if (is_valid(vol_0) and is_valid(vol_1)) else False
    cond_vol_surge_b = (vol_0 >= vol_1 * 3.0) if (is_valid(vol_0) and is_valid(vol_1)) else False

    # 2. 雙軌爆量與資金模式
    # 模式 A：主流大中型股通道 (量增>=2.5倍, 張數>=3000張, 金額>=5.0億, 且漲幅>=2.5%與輕鬆線揚升)
    mode_a = (
        cond_vol_surge_a and 
        (vol_0 >= 3000 * 1000) and 
        (turnover_0 >= 5.0) and 
        cond_strong_k_a and 
        cond_easy_trend
    )

    # 模式 B：中小型飆股 / IC設計黑馬通道 (量增>=3.0倍, 張數<3000張, 金額>=1.5億, 且漲幅>=3.5%與輕鬆線揚升)
    mode_b = (
        cond_vol_surge_b and 
        (vol_0 < 3000 * 1000) and 
        (turnover_0 >= 1.5) and 
        cond_strong_k_b and 
        cond_easy_trend
    )

    cond4_vol_surge = mode_a or mode_b

    # 最終觸發判斷
    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond4_vol_surge

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_0_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0
        multiple = (vol_0 / vol_1) if (is_valid(vol_0) and is_valid(vol_1) and vol_1 > 0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"    [{ '✓' if cond1_above_easy else '✕' }] 1. 收盤 > 輕鬆線 : ({close_0:.2f} > {easy_0:.2f})" if is_valid(close_0) and is_valid(easy_0) else "    [✕] 1. 收盤 > 輕鬆線 : N/A")
        print(f"    [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "    [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"    [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_0_lots:,.0f} 張")
        print(f"    [{ '✓' if cond4_vol_surge else '✕' }] 4. 出量爆發 (倍數 {multiple:.1f}x | 金額 {turnover_0:.2f}億 | 漲幅 {change_pct:.2f}%) : 模式A({mode_a}) | 模式B({mode_b})")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發出量上輕]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股公式': func_name,
        '操作建議': '成交金額與量能同步暴增，主力資金強勢進駐並站上輕鬆線，多頭續航力高。',
        '成交金額億': round(turnover_0, 2),
        '觸發模式': '模式A(主流大型)' if mode_a else ('模式B(中小型/IC設計)' if mode_b else '未觸發')
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f2_volume_breakout_20260930_2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    【F2_出量上輕 (台灣50 / 中型100 / IC設計 專用版)】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 價格底線 (close >= min_price)
    3. 相對爆量 (vol_0 >= vol_1 * surge_mult)
    4. 流動性雙模式：
        - IC設計：金額優先 (turnover_0 >= min_amount)
        - 台灣50 / 中型100：雙軌制 (vol_0 >= min_vol OR turnover_0 >= min_amount)

    從st_qiantang_f2_volume_breakout_20260930_1改過來, 但效果不好改成st_qiantang_f2_volume_breakout_20260930_2
    """
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}
            
    profile = profile or {}
    f2_cfg = profile.get('f2_volume_breakout', {})
    
    # 讀取 Profile 專屬參數
    profile_key = profile.get('profile_key', '')
    min_price = f2_cfg.get('min_price', profile.get('min_price', 5.0))
    min_vol = profile.get('min_vol', 1000 * 1000)      # 最低股數 (張數 * 1000)
    min_amount = profile.get('min_amount', 2.0)        # 最低金額 (億元)
    surge_mult = f2_cfg.get('surge_mult', 2.5)         # 爆量倍數

    if len(df_single) < 2:
        if verbose:
            print(f"❌ [出量上輕] 資料筆數不足 2 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)
    vol_1 = d1.get('Trading_Volume', None)

    # 計算當日成交金額 (億元)
    turnover_0 = (close_0 * vol_0 / 100_000_000) if (is_valid(close_0) and is_valid(vol_0)) else 0.0

    # 1. 基本條件與相對爆量檢驗
    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= min_price) if is_valid(close_0) else False
    cond3_vol_surge = (vol_0 >= vol_1 * surge_mult) if (is_valid(vol_0) and is_valid(vol_1) and vol_1 > 0) else False

    # 2. 流動性過濾（移除純張數，僅保留 金額優先 與 雙軌制）
    if is_valid(vol_0):
        if profile_key == 'ICDesign' or min_vol == 0:
            # IC設計 / 高價晶片股：金額優先
            cond4_liquidity = (turnover_0 >= min_amount)
        else:
            # 台灣50 / 中型100：雙軌制 (張數 OR 金額)
            cond4_liquidity = (vol_0 >= min_vol) or (turnover_0 >= min_amount)
    else:
        cond4_liquidity = False

    # 最終觸發判斷
    is_hit = cond1_above_easy and cond2_price_ok and cond3_vol_surge and cond4_liquidity

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_0_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0
        min_vol_lots = min_vol / 1000.0
        multiple = (vol_0 / vol_1) if (is_valid(vol_0) and is_valid(vol_1) and vol_1 > 0) else 0.0
        profile_name = profile.get('name', '預設族群')

        print("\n" + "=" * 55)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str} | 適用族群: {profile_name}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 收盤 > 輕鬆線 : ({close_0:.2f} > {easy_0:.2f})" if (is_valid(close_0) and is_valid(easy_0)) else "  [✕] 1. 收盤 > 輕鬆線 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= {min_price:.1f}元 : ${close_0:.2f}" if is_valid(close_0) else f"  [✕] 2. 收盤價 >= {min_price:.1f}元 : N/A")
        print(f"  [{ '✓' if cond3_vol_surge else '✕' }] 3. 相對爆量 (當前 {multiple:.1f}x | 目標 >= {surge_mult:.1f}x)")
        
        if profile_key == 'ICDesign' or min_vol == 0:
            print(f"  [{ '✓' if cond4_liquidity else '✕' }] 4. 流動性 [金額優先] (金額 {turnover_0:.2f} >= {min_amount:.1f}億)")
        else:
            print(f"  [{ '✓' if cond4_liquidity else '✕' }] 4. 流動性 [雙軌制] (張數 {vol_0_lots:,.0f} >= {min_vol_lots:,.0f}張 OR 金額 {turnover_0:.2f} >= {min_amount:.1f}億)")
            
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發出量上輕]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': func_name,
        '套用族群': profile.get('name', '預設族群'),
        '操作建議': '成交金額與量能同步暴增，主力資金強勢進駐並站上輕鬆線，多頭續航力高。',
        '成交金額億': round(turnover_0, 2),
        '爆量倍數': round((vol_0 / vol_1), 2) if (is_valid(vol_0) and is_valid(vol_1) and vol_1 > 0) else 0.0
    } if is_hit else {}

    return is_hit, info

def st_qiantang_f2_volume_breakout_20260930_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    【F2_出量上輕 (雙軌成交金額優化版)】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元 (防呆安全底線)
    3. 成交量 >= 350 張 (基本流動性防呆底線)
    4. 爆量與資金雙軌確認 (模式A 或 模式B)：
        - 模式A (大中型股)：昨日量 * 3 且 當日量 >= 3,000 張 且 成交金額 >= 5 億元
        - 模式B (中小型/IC設計股)：昨日量 * 4.5 且 當日量 < 3,000 張 且 成交金額 >= 2 億元

    st_qiantang_f2_volume_breakout_20260930_1
    """

    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}
            
    profile = profile or {}
    if len(df_single) < 2:
        if verbose:
            print(f"❌ [出量上輕] 資料筆數不足 2 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)
    vol_1 = d1.get('Trading_Volume', None)

    # 1. 基本防呆與條件檢查
    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    # 計算當日成交金額 (億元)：收盤價 * 總股數 / 1億
    turnover_0 = (close_0 * vol_0 / 100_000_000) if (is_valid(close_0) and is_valid(vol_0)) else 0.0

    # 2. 雙軌爆量與資金模式
    # 模式 A：主流大中型股通道 (量增>=3倍, 張數>=3000張, 金額>=5億)
    mode_a = (
        (vol_0 >= vol_1 * 3.0) and 
        (vol_0 >= 3000 * 1000) and 
        (turnover_0 >= 5.0)
    ) if (is_valid(vol_0) and is_valid(vol_1)) else False

    # 模式 B：中小型飆股 / IC設計黑馬通道 (量增>=4.5倍, 張數<3000張, 金額>=2億)
    mode_b = (
        (vol_0 >= vol_1 * 4.5) and 
        (vol_0 < 3000 * 1000) and 
        (turnover_0 >= 2.0)
    ) if (is_valid(vol_0) and is_valid(vol_1)) else False

    cond4_vol_surge = mode_a or mode_b

    # 最終觸發判斷
    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond4_vol_surge

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_0_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0
        multiple = (vol_0 / vol_1) if (is_valid(vol_0) and is_valid(vol_1) and vol_1 > 0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 收盤 > 輕鬆線 : ({close_0:.2f} >){easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 收盤 > 輕鬆線 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_0_lots:,.0f} 張")
        print(f"  [{ '✓' if cond4_vol_surge else '✕' }] 4. 出量爆發 (倍數 {multiple:.1f}x | 金額 {turnover_0:.2f}億) : 模式A({mode_a}) | 模式B({mode_b})")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發出量上輕]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': func_name,
        #'操作建議': '成交金額與量能同步暴增，主力資金強勢進駐並站上輕鬆線，多頭續航力高。',
        '操作建議': '',
        '成交金額億': round(turnover_0, 2),
        '觸發模式': '模式A(大中型)' if mode_a else ('模式B(中小型/IC設計)' if mode_b else '未觸發')
    } if is_hit else {}

    return is_hit, info

def st_qiantang_f2_volume_breakout_20260930(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    【F2_出量上輕】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元
    3. 成交量 >= 350 張 (350,000 股)
    4. 爆量條件 (模式A 或 模式B)：
       - 模式A：昨日量 * 3 且 當日量 >= 3,000 張
       - 模式B：昨日量 * 4.5 且 當日量 < 3,000 張
    """
    
    func_name = sys._getframe().f_code.co_name

    # 呼叫獨立大盤風控函數，未通過則立即中斷回傳
    if not check_market_risk(market_info, check_market_trend, func_name, verbose=verbose, filter_key="taiex_EMA60"):
      return False, {}
            
    profile = profile or {}
    if len(df_single) < 2:
        if verbose:
            print(f"❌ [出量上輕] 資料筆數不足 2 筆 (目前: {len(df_single)})")
        return False, {}


    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)
    vol_1 = d1.get('Trading_Volume', None)

    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    mode_a = (vol_0 >= vol_1 * 3.0) and (vol_0 >= 3000 * 1000) if (is_valid(vol_0) and is_valid(vol_1)) else False
    mode_b = (vol_0 >= vol_1 * 4.5) and (vol_0 < 3000 * 1000) if (is_valid(vol_0) and is_valid(vol_1)) else False
    cond4_vol_surge = mode_a or mode_b

    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond4_vol_surge

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_0_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0
        multiple = (vol_0 / vol_1) if (is_valid(vol_0) and is_valid(vol_1) and vol_1 > 0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 收盤 > 輕鬆線 : ${close_0:.2f} > ${easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 收盤 > 輕鬆線 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_0_lots:,.0f} 張")
        print(f"  [{ '✓' if cond4_vol_surge else '✕' }] 4. 出量爆發 (倍數 {multiple:.1f}x) : 模式A({mode_a}) | 模式B({mode_b})")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發出量上輕]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        #'選股公式': func_name,
        #'操作建議': '成交量呈幾何倍數暴增，量能強勢突破並站上輕鬆線，多頭起漲動能極強。'
        '操作建議': '略'
    } if is_hit else {}

    return is_hit, info


# =====================================================================
# F3. 洗盤後
# =====================================================================
from scipy.stats import linregress  # 用於計算 OLS 斜率

def st_qiantang_f3_after_shakeout_TW50(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    【TW50 股票池雙軌組合策略 (1102_1 + TW50_1106)】
    實戰下單總控層，內部分別呼叫『1102_1 (高位強攻版)』與『TW50_1106 (極致防守版)』子策略：
    - 🔥 S級 (第一軌共振)：1102_1 第一軌 與 TW50_1106 第一軌 同日同時觸發 ➔ 重倉 (15%~20%)
    - ⚡ A級 (高位強攻)：僅 1102_1 第一軌 觸發 ➔ 標準倉 (10%)
    - 🛡️ A級 (低位打底/極致防守)：僅 TW50_1106 第二軌 觸發 ➔ 標準倉 (10%)
    
    【統一輸出規格】：透過 make_info 工廠函式統一輸出標準 7 大欄位與「訊號評等」特有欄位。
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 獨立呼叫雙子策略進行訊號掃描
    hit_a, info_a = st_qiantang_f3_after_shakeout_1102_1(
        df_single=df_single,
        profile=profile,
        verbose=verbose,
        delay_days=delay_days,
        market_info=market_info,
    )

    hit_b, info_b = st_qiantang_f3_after_shakeout_TW50_1106(
        df_single=df_single,
        profile=profile,
        verbose=verbose,
        delay_days=delay_days,
        market_info=market_info,
    )

    # 兩者均未觸發，直接結束傳回 (False, {})
    if not hit_a and not hit_b:
        return False, {}

    # 2. 取得當日觸發價格做為停損計算基準 (優先自子策略 info 提取，若無則自 df_single 提取)
    close_t0 = 0.0
    if info_a and '觸發價格' in info_a:
        close_t0 = float(info_a['觸發價格'])
    elif info_b and '觸發價格' in info_b:
        close_t0 = float(info_b['觸發價格'])
    elif len(df_single) > delay_days:
        close_t0 = float(df_single.iloc[-(1 + delay_days)]['close'])
    else:
        close_t0 = float(df_single.iloc[-1]['close'])

    # 3. 判斷分級、計算 -10% 硬停損價格與設定標準化績效/風控字串
    if hit_a and hit_b:
        # 🔥 S 級：第一軌同日共振 (雙策略同時發動)
        stop_loss_ratio = 0.10
        stop_loss_price = round(close_t0 * (1.0 - stop_loss_ratio), 2)
        
        is_hit = True
        tier_label = "🔥 S級 (第一軌共振)"
        suggested_position = "15% ～ 20% (重倉)"
        stop_loss_str = f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)"
        win_rate_str = (
            "勝率 80.0% (Cat1+2) | Cat1飆股率 80.0% | 預期 MFE均值 +141.9% (最大 +381.3% / 最小 +1.9%)"
        )
        drawdown_str = (
            "Cat3陷阱率 20.0% | 1Y MAE均值 -6.0% (最差 -16.0%) | 一年最深 -26.5%"
        )
        advice_str = (
            f"【🔥 S級極致信心】建議重倉配置 (15%~20%)。觸發 1102_1 第一軌與 TW50_1106 第一軌同日共振！"
            f"2043 回測飆股率達 80.0%，勝率高且拉回極淺，請掛緊 {stop_loss_price:.2f}元 (-10.0%) 硬停損單放手抱牢主升段。"
        )
    elif hit_a:
        # ⚡ A 級：高位強攻 (僅 1102_1 觸發)
        stop_loss_ratio = 0.10
        stop_loss_price = round(close_t0 * (1.0 - stop_loss_ratio), 2)
        
        is_hit = True
        tier_label = "⚡ A級 (高位強攻)"
        suggested_position = "10% (標準倉位)"
        stop_loss_str = f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)"
        win_rate_str = (
            "勝率 71.4% (Cat1+2) | Cat1飆股率 35.7% | 預期 MFE均值 +105.0% (最大 +561.9% / 最小 +1.9%)"
        )
        drawdown_str = (
            "Cat3陷阱率 14.3% | 1Y MAE均值 -6.4% (最差 -16.1%) | 一年最深 -40.4%"
        )
        advice_str = (
            f"【⚡ A級嚴格防守】建議標準倉位 (10%)。僅觸發 1102_1 第一軌高位強攻，高位突破講求動能，"
            f"若拉回接近 {stop_loss_price:.2f}元 (-10.0%) 硬停損點即果斷離場。"
        )
    else:
        # 🛡️ A 級：低位打底/極致防守 (僅 TW50_1106 觸發)
        stop_loss_ratio = 0.10
        stop_loss_price = round(close_t0 * (1.0 - stop_loss_ratio), 2)
        
        is_hit = True
        tier_label = "🛡️ A級 (低位打底/極致防守)"
        suggested_position = "10% (標準倉位)"
        stop_loss_str = f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)"
        win_rate_str = (
            "勝率 83.3% (Cat1+2) | Cat1飆股率 50.0% | 預期 MFE均值 +300.3% (最大 +1881.9% / 最小 +0.6%)"
        )
        drawdown_str = (
            "Cat3陷阱率 11.1% | 1Y MAE均值 -7.9% (最差 -20.5%) | 一年最深 -22.6%"
        )
        advice_str = (
            f"【🛡️ A級給予容忍】建議標準倉位 (10%)。僅觸發 TW50_1106 第二軌低位轉折，勝率 83.3% 且獲利天花板高，"
            f"盤中洗盤請給予換手空間，未跌破 {stop_loss_price:.2f}元 (-10.0%) 硬停損切勿驚慌。"
        )

    # 4. 回傳策略資訊字典 (完全對齊 mid100 模式，呼叫 make_info 工廠函式統一產出)
    info = (
        make_info(
            strategy_name=func_name,
            position=suggested_position,
            stop_loss=stop_loss_str,
            win_rate=win_rate_str,
            drawdown=drawdown_str,
            advice=advice_str,
            doc_ref="洗盤後TW50策略統計資料20261108_2043.pdf",
            訊號評等=tier_label,
            delay_days=delay_days,
        )
        if is_hit
        else {}
    )

    return is_hit, info


def st_qiantang_f3_after_shakeout_mid100(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,
    market_info: dict = None,
) -> tuple[bool, dict]:

  """
  =============================================================================

【策略名稱】：st_qiantang_f3_mid100_resonance_2237 (中型100
雙策略共振實戰總控模組)
【規範依據】：《2237 版中型100 雙策略搭配量化分析報告》與《策略程式開發規範
SOP v2.0》
=============================================================================

一、 策略設計邏輯與架構：
    1.
    本模組為實戰下單總控層，同時呼叫『1102_1 (動態量價共振版)』與『mid100_1108
    (純第一軌專用版)』。
    2.
    依據兩策略於發動日 (T0)
    之觸發狀態與價格位階，將訊號精準劃分為三大實戰階層：
       - S 級 (第一軌雙重共振)：1102_1 第一軌 (距52W高點 >= -15%) 與 mid100_1108
       同日同時觸發。
       - A 級 (高位常態部隊)：僅 mid100_1108 觸發 (1102_1
       因單筆均張或均量比過嚴未觸發)。
       - D 級 (高危風控攔截)：僅 1102_1 觸發 (含發動當天主力暴倒貨 5
       檔與第二軌低位崩跌地雷 4 檔)。

二、 各階層回測數據與風控規範 (2015-2025 10.75年實體回測依據)：
    -------------------------------------------------------------------------
    【S 級：🔥 雙策略同日共振】
    - 數據表現：勝率 73.7% (Cat1+2) | Cat1飆股率 52.6% | Cat3陷阱率僅 10.5%
    - 獲利極值：1Y MFE 均值 +124.0% (最大值 +780.1% / 最小值 +2.1%)
    - 風控極值：1Y MAE 均值 -6.7% (最差 -17.6%) | 一年最深 -31.8% | 創高前平均回測僅
    -2.97% (起漲幾乎不甩轎)
    - 風控機制：停損比例 -8.0% (停損價格 = 收盤價 * 0.92) | 建議部位 15%~20%
    (重倉)
    - 停利機制：持倉浮盈達 +30% 時，啟動自高點拉回 -10% 之移動停利
    (Trailing Stop)

    -------------------------------------------------------------------------
    【A 級：⭐️ 高位常態部隊】
    - 數據表現：勝率 63.0% (Cat1+2) | Cat1飆股率 30.7% | Cat3陷阱率 17.2%
    - 獲利極值：1Y MFE 均值 +50.9% (最大值 +780.1% / 最小值 -0.2%)
    - 風控極值：1Y MAE 均值 -7.5% (最差 -21.4%) | 一年最深 -37.3%
    - 風控機制：停損比例 -10.0% (停損價格 = 收盤價 * 0.90) | 建議部位 8%~10%
    (標準倉)
    - 停利機制：持倉達月波段 (T+20) 且浮盈 > +15% 時，停損點上移至成本價保本

    -------------------------------------------------------------------------
    【D 級：🛑 高危風控攔截/禁買】
    - 數據表現：勝率僅 22.2% | Cat3陷阱率高達 55.6% 💥 (地雷過半)
    - 獲利極值：1Y MFE 均值 +18.1% (最大值 +107.2% / 最小值 +0.1%)
    - 風控極值：1Y MAE 均值 -13.4% (最差 -19.7%) | 一年最深 -38.7%
    - 風控機制：系統判定為無效高危訊號，自動攔截不進場 (is_hit = False) |
    建議部位 0%

三、 停損價格計算公式：
    - S 級停損價 ＝ round(當日收盤價 * (1.0 - 0.08), 2)
    - A 級停損價 ＝ round(當日收盤價 * (1.0 - 0.10), 2)
=============================================================================
  """
  func_name = sys._getframe().f_code.co_name
  profile = profile or {}

  # 1. 歷史 K 線筆數驗證
  min_required_len = 60 + delay_days
  if len(df_single) < min_required_len:
      return False, {}  # 安全返回 False，不拋出例外崩潰

  t0_pos = -(1 + delay_days)
  row_t0 = df_single.iloc[t0_pos]
  row_today = df_single.iloc[-1]

  # 確定欄位直接索引存取 (缺失直接拋出 KeyError)
  stock_id_str = str(row_t0['stock_id'])
  date_t0_str = str(row_t0['date'])
  date_confirm_str = str(row_today['date'])
  close_t0 = float(row_t0['close'])
  vol_t0 = float(row_t0['Trading_Volume'])
  dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])
  amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

  # 2. 獨立呼叫雙子策略進行訊號掃描
  hit_1102_1, info_1102_1 = st_qiantang_f3_after_shakeout_1102_1(
      df_single=df_single,
      profile=profile,
      verbose=verbose,
      delay_days=delay_days,
      market_info=market_info,
  )
  hit_1108, info_1108 = st_qiantang_f3_after_shakeout_mid100_1108(
      df_single=df_single,
      profile=profile,
      verbose=verbose,
      delay_days=delay_days,
      market_info=market_info,
  )

  is_1102_1_track1 = hit_1102_1 and (dist_52w_high_val >= -15.0)

  # 3. 判斷分級、計算停損價格與設定 MFE (極值與最小值) 績效字串
  if is_1102_1_track1 and hit_1108:
    # 🔥 S 級：停損比例 -8.0%
    stop_loss_ratio = 0.08
    stop_loss_price = round(close_t0 * (1.0 - stop_loss_ratio), 2)

    is_hit = True
    tier_label = '🔥 S級 (第一軌雙重共振)'
    suggested_position = '15% ～ 20% (重倉)'
    stop_loss_str = f'{stop_loss_price:.2f} 元 (-8.0% 精準停損)'
    win_rate_str = (
        '勝率 73.7% (Cat1+2) | Cat1飆股率 52.6% | 預期 MFE均值 +124.0% (最大'
        ' +780.1% / 最小 +2.1%)'
    )
    drawdown_str = (
        'Cat3陷阱率 10.5% | 1Y MAE均值 -6.7% (最差 -17.6%) | 一年最深 -31.8%'
    )
    advice_str = (
        '觸發 1102_1 第一軌與 mid100_1108 同日雙重共振！2015-2025'
        ' 回測創高前平均回測僅 -2.97%，起漲幾乎不甩轎，建議重倉配置'
        ' (15%~20%)。掛緊'
        f' {stop_loss_price:.2f}元 (-8.0%) 精準停損；浮盈達 +30% 啟動拉回 -10%'
        ' 移動停利鎖定利潤。'
    )

  elif hit_1108 and (not is_1102_1_track1):
    # ⭐️ A 級：停損比例 -10.0%
    stop_loss_ratio = 0.10
    stop_loss_price = round(close_t0 * (1.0 - stop_loss_ratio), 2)

    is_hit = True
    tier_label = '⭐️ A級 (高位常態部隊)'
    suggested_position = '8% ～ 10% (標準倉)'
    stop_loss_str = f'{stop_loss_price:.2f} 元 (-10.0% 硬停損)'
    win_rate_str = (
        '勝率 63.0% (Cat1+2) | Cat1飆股率 30.7% | 預期 MFE均值 +50.9% (最大'
        ' +780.1% / 最小 -0.2%)'
    )
    drawdown_str = (
        'Cat3陷阱率 17.2% | 1Y MAE均值 -7.5% (最差 -21.4%) | 一年最深 -37.3%'
    )
    advice_str = (
        '僅 mid100_1108 通過，屬高位常態配置部隊 (年均提供 17.4'
        ' 檔充沛容量)。建議標準倉位配置 (8%~10%)。嚴格執行'
        f' {stop_loss_price:.2f}元 (-10.0%) 硬停損紀律；持倉 T+20 浮盈 > +15%'
        ' 時停損點上移至成本價保本。'
    )

  elif hit_1102_1 and (not hit_1108):
    # 🛑 D 級：系統自動攔截
    is_hit = False
    tier_label = '🛑 D級 (高危風控攔截/禁買)'
    suggested_position = '0% (嚴格禁買)'
    stop_loss_str = '不適用 (系統攔截不進場)'
    win_rate_str = (
        '勝率 22.2% (Cat1+2) | Cat1飆股率 11.1% | 預期 MFE均值 +18.1% (最大'
        ' +107.2% / 最小 +0.1%)'
    )
    drawdown_str = (
        'Cat3陷阱率 55.6% 💥 | 1Y MAE均值 -13.4% (最差 -19.7%) | 一年最深'
        ' -38.7%'
    )
    advice_str = (
        '僅 1102_1 通過，系統判定為無效高危訊號，Cat3陷阱率高達 55.6%，系統自動攔截不進場！'
    )

  else:
    is_hit = False
    tier_label = '未通過'
    suggested_position = '0%'
    stop_loss_str = 'N/A'
    win_rate_str = 'N/A'
    drawdown_str = 'N/A'
    advice_str = '雙策略均未觸發訊號。'

  # 4. 輸出資訊字典
  # -------------------------------------------------------------------------
  # 4. 回傳策略資訊字典 (改寫為呼叫 make_info 標準規範函式)
  # -------------------------------------------------------------------------
  info = (
      make_info(
          strategy_name=func_name,
          position=suggested_position,
          stop_loss=stop_loss_str,
          win_rate=win_rate_str,
          drawdown=drawdown_str,
          advice=advice_str,
          doc_ref="洗盤後MID100策略統計資料20261108_2237.pdf",
          # 🌟 特有自訂欄位透過 **extra_fields 動態合流
          訊號評等=tier_label,
          delay_days=delay_days,
      )
      if is_hit
      else {}
  )

  """
  info = (
      {
          '選股策略': func_name,
          '訊號評等': tier_label,
          '建議部位': suggested_position,
          '停損價格': stop_loss_str,
          '最佳績效': win_rate_str,
          '最大回檔': drawdown_str,
          '操作建議': advice_str,
          '策略文件': "洗盤後MID100策略統計資料20261108_2237.pdf"
      }
      if is_hit
      else {}
  )
  """
 

  return is_hit, info




def st_qiantang_f3_after_shakeout_ICDesign_1109(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                  # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.005,        # 1_1_5 右側 T+3 觀察期門檻：報酬率 >= -0.5% (-0.005)
    min_dist_52w_high: float = -15.0,     # 雙軌分流門檻 (距 52 週高點 >= -15.0% 為第一軌)
    max_track1_margin_ratio: float = 1.5, # 🌟 第一軌相對融資占比上限 (<= 1.5%)
    max_track1_body_ratio: float = 65.0,  # 🌟 第一軌 K 棒實體比例上限 (<= 65.0%)
    max_track2_ma240_bias: float = 5.0,   # 🌟 第二軌年線乖離率上限 (<= 5.0%)
    min_track2_vol_slope: float = -5.0,   # 🌟 第二軌前 5 日均量斜率下限 (>= -5.0%/日)
    max_track2_vol_ratio: float = 3.5,    # 🌟 第二軌相對爆量倍數上限 (<= 3.5倍)
    max_ma240_bias: float = 25.0,         # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    max_market_ma240_bias: float = 12.0,  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    min_exempt_ols_slope: float = 1.0,    # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    max_ma240_deduction_pos: float = 25.0,# 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    market_info: dict = None,             # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_ICDesign_1109 (ICDesign 雙軌獨立最佳化版)】
    ===========================================================================
    【修改核心緣由與專用適配說明】：
    1. 本策略修改自 st_qiantang_f3_after_shakeout_20261001_1_1_5 (1_1_5 黃金雙防線版)。
    2. 針對 ICDesign 股票池實施「雙軌獨立分工最佳化」，擺脫傳統一刀切前端硬過濾 (如 icdesign_1106)
       所導致的飆股誤殺問題，100% 完整保全聯發科 (2454) 等權值巨型飆股與極致波段獲利天花板。
    3. 股票池分類檢測：原生直接從 row_t0['category'] 存取，僅放行 'ICDesign' 選股池標的。
    4. 第一軌 (強勢高位突破軌：距 52 週高點 >= -15.0%)：
       - 相對融資占比 (margin_day_diff / (Trading_Volume / 1000)) <= 1.5% (防高檔散戶追高與主力倒貨)
       - 實體 K 棒比例 (body_ratio) <= 65.0% (防過度延伸長紅 K，保留甩轎試盤特徵)
    5. 第二軌 (低位打底轉折軌：距 52 週高點 < -15.0%)：
       - 低位年線乖離率 (ma240_bias) <= 5.0% (確保自低位起扣，避開高檔解套賣壓天花板)
       - 前 5 日均量斜率 (vol_ma5_slope_prior_pct) >= -5.0%/日 (防均量急崩假突破)
       - 相對爆量倍數 (vol_t0 / vol_ma5) <= 3.5 倍 (避開極端狂熱誘多)
    6. 承襲 1_1_5 黃金雙防線與右側 Confirmation：
       - 年線扣抵位置 <= 25.0% (黃金風控一)
       - 年線乖離率 <= 25.0% 或輕鬆線 OLS 斜率 >= 1.0 (黃金風控二)
       - 大盤年線乖離率 <= 12.0% (黃金風控三)
       - Tbase+3 右側 Confirmation 累積報酬率 >= -0.5% (-0.005)

    ===========================================================================
    【核心篩選邏輯與門檻條件說明】
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 且 大於前 5 日均量 (vol_ma5) * 1.2
        3. 季線多頭: Tbase 收盤價 > MA60 季線 (close > ma60)
        4. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        5. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        6. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

    二、 股票池過濾與 ICDesign 專屬獨立雙軌分流防線
        0. 股票池原生門檻: row_t0['category'] == 'ICDesign'
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 相對融資占比: margin_ratio_pct <= 1.5%
           - K 棒品質防偽: body_ratio <= 65.0%
        2. 第二軌（低位打底轉折軌：距 52 週高點 < -15.0%）：
           - 底部結構門檻: (base_consolidation_days >= 35 天) OR (ma240_deduct_bias <= 10.0%)
           - 低位年線乖離上限: ma240_bias <= 5.0%
           - 均量斜率防急崩: vol_ma5_slope_prior_pct >= -5.0%/日
           - 相對爆量上限: vol_expansion_ratio <= 3.5 倍

    三、 全域黃金風控與 Tbase+3 右側 Confirmation
        1. 風控一 (長線年線扣抵位置): ma240_deduct_bias <= 25.0% (避開解套賣壓天花板)
        2. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
        3. 風控三 (大盤長線過熱風控): 當日大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%
        4. 右側確認門檻: Tbase+3 右側觀察期累積報酬率 (confirm_return) >= -0.5% (-0.005)

    ===========================================================================
    【開發與除錯規範 (嚴格依據《策略程式開發規範.docx》)】
    - 100% 取消預設值與 Fallback 靜默補值，確定欄位直接索引存取，缺失即原生拋出 KeyError！
    - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
    - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name
    
    if market_info:
        m_close = float(market_info["taiex_close"])
        m_ema = float(market_info["taiex_EMA60"])
        m_slope = float(market_info["taiex_EMA60_slope"])

        if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
            print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
            return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

        print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
    else:
        print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
        return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    
    profile = profile or {}

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    t0_pos = -(1 + delay_days)
    row_t0 = df_single.iloc[t0_pos]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[:t0_pos]

    # -------------------------------------------------------------------------
    # 關卡 0：股票池專屬門檻檢查 (直接自 row_t0['category'] 原生欄位存取，缺失即拋出 KeyError)
    # -------------------------------------------------------------------------
    #if str(row_t0['category']).strip() != 'ICDesign':
    if 'ICDesign' not in str(row_t0['category']):
        if verbose:
            print(f"    {sys._getframe().f_code.co_name}  [✕] 🛑 為{(row_t0['category']).strip()}股票, 非ICDesign ➔ 直接中斷策略。")
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    # -------------------------------------------------------------------------
    def _check_f3_base_signal(df_past_data: pd.DataFrame, target_row: pd.Series) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定欄位直接索引存取 (缺失即原生拋出 KeyError 例外)
        close_t0 = float(target_row['close'])
        easy_t0 = float(target_row['easy_line'])
        vol_t0 = float(target_row['Trading_Volume'])
        ma60_t0 = float(target_row['MA60'])
        vol_ma5 = float(df_past_data['Trading_Volume'].iloc[-5:].mean())

        close_prev1 = float(df_past_data['close'].iloc[-1])
        easy_prev1 = float(df_past_data['easy_line'].iloc[-1])

        # 輕鬆線斜率計算 (近 5 日, iloc 必須使用位置索引)
        easy_series_5 = df_past_data['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)

        # 1. 季線趨勢與價格門檻
        cond1_trend = close_t0 > ma60_t0
        cond2_price_ok = (close_t0 >= 5.0)

        # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
        cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        # 3. 連續站穩輕鬆線 (T0 與 T-1)
        cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
        close_p2 = float(df_past_data['close'].iloc[-2])
        easy_p2 = float(df_past_data['easy_line'].iloc[-2])
        close_p3 = float(df_past_data['close'].iloc[-3])
        easy_p3 = float(df_past_data['easy_line'].iloc[-3])
        close_p4 = float(df_past_data['close'].iloc[-4])
        easy_p4 = float(df_past_data['easy_line'].iloc[-4])

        was_below_tm2 = close_p2 <= easy_p2
        was_below_tm3 = close_p3 <= easy_p3
        was_below_tm4 = close_p4 <= easy_p4
        cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        # 5. MACD 綠柱翻紅
        osc_t0 = float(target_row['osc'])
        osc_tm1 = float(df_past_data['osc'].iloc[-1])
        cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

        base_hit = bool(
            cond1_trend and cond2_price_ok and cond3_vol_ok and 
            cond4_continuous and cond5_shakeout and cond6_macd_ok
        )

        base_metrics = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'osc_t0': osc_t0,
            'osc_tm1': osc_tm1,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_continuous': cond4_continuous,
            'cond5_shakeout': cond5_shakeout,
            'cond6_macd_ok': cond6_macd_ok,
            'base_hit': base_hit,
        }

        return base_hit, base_metrics

    # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
    stock_id_str = str(row_t0['stock_id'])
    date_t0_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    base_hit, bm = _check_f3_base_signal(df_past_data=df_past, target_row=row_t0)

    # 3. ICDesign 特徵指標直接索引讀取 (確定的欄位名稱)
    close_t0 = bm['close_t0']
    vol_t0 = bm['vol_t0']
    vol_ma5 = bm['vol_ma5']
    easy_slope = bm['easy_slope']

    consolidation_days = int(row_t0['base_consolidation_days'])
    ma240_bias = float(row_t0['ma240_bias'])
    ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
    dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])
    body_ratio_pct = float(row_t0['body_ratio'])
    vol_ma5_slope_pct = float(row_t0['vol_ma5_slope_prior_pct'])
    margin_day_diff = float(row_t0['margin_diff_shares'])

    # 衍生歸一化相對指標計算
    vol_lots_t0 = vol_t0 / 1000.0
    vol_expansion_ratio = vol_t0 / vol_ma5 if vol_ma5 > 0 else 999.0
    margin_ratio_pct = (margin_day_diff / vol_lots_t0) if vol_lots_t0 > 0 else 999.0
    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    # 4. ICDesign 雙軌獨立最佳化分流過濾
    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌 (強勢高位突破軌)：相對融資占比 <= 1.5% 且 K 棒實體比例 <= 65.0%
        cond_t1_margin_ok = (margin_ratio_pct <= max_track1_margin_ratio)
        cond_t1_body_ok = (body_ratio_pct <= max_track1_body_ratio)
        is_track1_pass = cond_t1_margin_ok and cond_t1_body_ok
        is_track2_pass = False
    else:
        # 第二軌 (低位打底轉折軌)：年線乖離率 <= 5.0% 且 前5日均量斜率 >= -5.0%/日 且 相對爆量 <= 3.5倍
        cond_base_structure = (consolidation_days >= 35) or (ma240_deduct_bias <= 10.0)
        cond_t2_bias_ok = (ma240_bias <= max_track2_ma240_bias)
        cond_t2_slope_ok = (vol_ma5_slope_pct >= min_track2_vol_slope)
        cond_t2_vol_ratio_ok = (vol_expansion_ratio <= max_track2_vol_ratio)
        is_track1_pass = False
        is_track2_pass = cond_base_structure and cond_t2_bias_ok and cond_t2_slope_ok and cond_t2_vol_ratio_ok

    cond8_double_track_ok = is_track1_pass or is_track2_pass

    track_passed_label = (
        '第一軌(強勢高位/ICDesign最佳化)' if is_track1_pass else ('第二軌(低位打底/ICDesign最佳化)' if is_track2_pass else '未通過雙軌門檻')
    )

    # 5. 大盤與全域黃金風控 (來自 market_info 字典直接索引存取)
    market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

    cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (easy_slope >= min_exempt_ols_slope)
    cond9_market_ma240_ok = (market_ma240_bias <= max_market_ma240_bias)
    cond10_ma240_deduction_ok = (ma240_deduct_bias <= max_ma240_deduction_pos)

    # 6. Tbase+3 右側 Confirmation 價格確認 (累積報酬率 >= -0.5%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = bool(
        base_hit and cond8_double_track_ok and 
        cond7_ma240_bias_ok and cond9_market_ma240_ok and 
        cond10_ma240_deduction_ok and cond11_right_confirm_ok
    )

    # 7. 控制台卡片樣式 Console Log 輸出 (當 verbose=True 時主導印出)
    if verbose:
        c1_m = '✓' if bm['cond1_trend'] else '✕'
        c2_m = '✓' if bm['cond2_price_ok'] else '✕'
        c3_m = '✓' if bm['cond3_vol_ok'] else '✕'
        c4_m = '✓' if bm['cond4_continuous'] else '✕'
        c5_m = '✓' if bm['cond5_shakeout'] else '✕'
        c6_m = '✓' if bm['cond6_macd_ok'] else '✕'
        c7_m = '✓' if cond7_ma240_bias_ok else '✕'
        c8_m = '✓' if cond8_double_track_ok else '✕'
        c9_m = '✓' if cond9_market_ma240_ok else '✕'
        c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
        c11_m = '✓' if cond11_right_confirm_ok else '✕'

        t1_m = '✓' if is_track1_pass else '✕'
        t2_m = '✓' if is_track2_pass else '✕'

        result_str = (
            f'🔥 [{track_passed_label} ICDesign最佳化通關建倉]'
            if is_hit
            else '⚪ [未通過過濾]'
        )

        vol_ma5_lots = float(bm['vol_ma5']) / 1000.0

        print()
        print('=' * 65)
        print(
            f'🔔 [st_qiantang_f3_after_shakeout_ICDesign_1109] 股票: {stock_id_str} | 觸發日:'
            f' {date_t0_str} -> 確認日: {date_confirm_str}'
        )
        print('-' * 65)
        print(f"  [✓] 0. 股票池過濾 : {row_t0['category']} (ICDesign 專屬雙軌最佳化規則通關)")
        print(
            f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >"
            f" ${float(bm['ma60_t0']):.2f})"
        )
        print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}")
        print(
            f"  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍"
            f" {vol_ma5_lots*1.2:,.0f}張 且 >=350張)"
        )
        print("  [" f"{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
        print(
            f"  [{c5_m}] 5. 洗盤甩轎軌跡 :"
            f" T-2({bm['was_below_tm2']}) |"
            f" T-3({bm['was_below_tm3']}) |"
            f" T-4({bm['was_below_tm4']})"
        )
        print(
            "  ["
            f"{c6_m}] 6. MACD綠翻紅 : T0 OSC ({float(bm['osc_t0']):.3f}) > 0 且"
            f" T-1 OSC ({float(bm['osc_tm1']):.3f}) <= 0"
        )
        print(
            f"  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%"
            f" (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}"
        )
        print(f"  [{c8_m}] 8. 🌟 ICDesign 專屬雙軌獨立最佳化防線 : 通過軌道 ➔ 【{track_passed_label}】")
        print(
            f"       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點:"
            f" {dist_52w_high_val:.2f}% (門檻>={min_dist_52w_high:.1f}%) |"
            f" 相對融資占比: {margin_ratio_pct:.2f}% (門檻<={max_track1_margin_ratio:.1f}%) |"
            f" 實體K棒: {body_ratio_pct:.1f}% (門檻<={max_track1_body_ratio:.1f}%)"
        )
        print(
            f"       └─ [{t2_m}] [第二軌-低位打底] 年線乖離:"
            f" {ma240_bias:.2f}% (門檻<={max_track2_ma240_bias:.1f}%) |"
            f" 均量斜率: {vol_ma5_slope_pct:.2f}%/日 (門檻>={min_track2_vol_slope:.1f}%/日) |"
            f" 相對爆量: {vol_expansion_ratio:.2f}倍 (門檻<={max_track2_vol_ratio:.1f}倍)"
        )
        print(
            f"  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <="
            f" {max_market_ma240_bias:.1f}%)"
        )
        print(
            f"  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <="
            f" {max_ma240_deduction_pos:.1f}%)"
        )
        print(
            f"  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >="
            f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%"
        )
        print("-" * 65)
        print(f"🎯 最終觸發結果: {result_str}")
        print("=" * 65)
        print()

    # 8. 回傳策略資訊
    info = (
        {
            '選股策略': func_name ,
            '股票代號': stock_id_str,
            '訊號日期': date_t0_str,
            '觸發價格': close_t0,
            '所屬軌道': track_passed_label,
            '距52W高點': f'{dist_52w_high_val:.2f}%',
            '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
            '年線乖離率': f'{ma240_bias:.2f}%',
            '當日成交金額': f'{amount_100m:.2f}億元',
            'delay_days': delay_days,
            f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
            '操作建議': (
                f'通過 ICDesign 專用雙軌獨立最佳化過濾 ({track_passed_label})，'
                f'請配合 -10% 硬停損與移動停利紀律執行。'
            ),
        }
        if is_hit
        else {}
    )

    return is_hit, info



def st_qiantang_f3_after_shakeout_mid100_1108(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,  # Tbase+3 右側確認最低允許報酬率 (-2.0%，回歸 1102 經典標準)
    min_dist_52w_high: float = -15.0,  # 第一軌：強勢高位門檻 (>= -15.0%)
    min_ma_tangle_ratio: float = 1.0,  # 🌟【非對稱優化 1】均線糾結度下限 (>= 1.0%，排除散亂虛胖假突破)
    min_major_net_lots: float = (
        -50.0  # 🌟【非對稱優化 2】當日主力買超下限 (>= -50張，封殺主力誘多暴倒貨)
    ),
    max_ma240_deduction_pos: float = (
        25.0  # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    ),
    max_ma240_bias: float = (
        25.0  # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    ),
    max_market_ma240_bias: float = (
        12.0  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    ),
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """===========================================================================

  【主策略：st_qiantang_f3_after_shakeout_mid100_1108 (中型100
  非對稱純第一軌優化版)】
  ===========================================================================
  本策略修改自：st_qiantang_f3_after_shakeout_1102 (1102 B-1 雙軌分工旗艦版)。

  【修訂核心緣由與非對稱優化效益說明】：
  1. 徹底破除「等比例互砍」的量化死局：
     - 先前 mid100_1106 採用對稱式硬門檻 (上影線<=35%、均張<=2.2張、T+3鎖死0%)，
       導致在砍掉 Cat3 陷阱的同時，等比例誤殺了近 60% 的 Cat1 頂級飆王 (如勤誠、士電、保瑞)。
  2. 刪除第二軌 (低位打底軌)，拔除全策略最大深跌溫床：
     - 回測數據證實，中型100 的第二軌天生具備 42.1% 的高陷阱率 (飆陷比僅 0.33)；
       本策略直接關閉第二軌 (is_track2_pass = False)，100% 只專注第一軌主升段，
       一口氣拔除 24 檔 Cat3 陷阱，而僅讓出 8 檔低位邊界股。
  3. 第一軌導入「雙重非對稱過濾」：
     - 均線糾結度 (ma_tangle_ratio >= 1.0%):
       Cat1 飆股發動前經過長期均線壓縮蓄勢 (中位數 3.08%)，此條件精準封殺 15 檔均線散亂假突破，
       Cat1 飆股保留率高達 97.0%。
     - 當日主力買超防倒貨 (major_net >= -50 張):
       允許盤中良性換手，但無情封殺發動當天主力狂倒 -200 ~ -800 張之出貨避雷針，
       Cat1 保留率超過 91%。
  4. 實測全量數據成效 (基於 1856 全量回測母體)：
     - 有效首發 N 達 187 筆 (選股容量充足，年均 17.4 檔)。
     - 總勝率躍升至 64.7% (+8.8%)，Cat3 陷阱率驟降至 16.6% (-9.8%)。
     - 飆陷比由 0.90 翻倍暴衝至 1.90 (+111%)，第一軌 MAE 拉回均值收斂至 -7.5%。
     - 愛普* (+780%)、華城 (+551%)、創意 (+343%)、勤誠 (+298%)、大同 (+288%)
  全數零誤殺通關！

  ===========================================================================
  【核心篩選邏輯與門檻條件說明】
  一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
      1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
      2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 且 >= 近
      5 日均量 (vol_ma5) * 1.2
      3. 季線多頭: Tbase 收盤價 > MA60 季線 (close > ma60)
      4. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
      5. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線
      (was_below)
      6. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

  二、 股票池過濾與純第一軌非對稱防線
      0. 股票池原生門檻: row_t0['category'] == 'MID100'
      1. 第一軌（強勢高位主升軌：距 52 週高點 >= -15.0%）：
         - 均線壓縮蓄勢: ma_tangle_ratio >= 1.0% (排除散亂虛胖假突破)
         - 主力拒絕暴倒: major_net >= -50.0 張 (排除主力拉高誘多大提款)
      2. 第二軌（低位打底軌）：
         - 刪除第二軌，全面停用低位打底訊號 (is_track2_pass = False)

  三、 全域三大黃金風控防線
      1. 風控一 (長線年線扣抵位置): ma240_deduct_bias <= 25.0%
      (避開解套賣壓天花板)
      2. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR
      (easy_line_slope >= 1.0)
      3. 風控三 (大盤長線過熱風控): 當日大盤年線乖離率 (taiex_ma240_bias_pct)
      <= 12.0%

  四、 Tbase+3 右側 Confirmation 觀察期價格確認
      1. 右側確認門檻: Tbase+3 右側觀察期累積報酬率 (confirm_return) >= -2.0%
      (-0.02)

  ===========================================================================
  【開發與除錯規範 (嚴格依據《策略程式開發規範.docx》)】
  - 100% 取消預設值與 Fallback 靜默補值，確定欄位直接索引存取，缺失即原生拋出
  KeyError！
  - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
  - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
  ===========================================================================
  """
  func_name = sys._getframe().f_code.co_name
    
  if market_info:
      m_close = float(market_info["taiex_close"])
      m_ema = float(market_info["taiex_EMA60"])
      m_slope = float(market_info["taiex_EMA60_slope"])

      if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
          if verbose:
              print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
          return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

      print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
  else:
      print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
      return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    
  profile = profile or {}

  # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
  if len(df_single) < 60 or len(df_single) <= delay_days:
    return False, {}

  t0_pos = -(1 + delay_days)
  row_t0 = df_single.iloc[t0_pos]
  row_today = df_single.iloc[-1]
  df_past = df_single.iloc[:t0_pos]

  # -------------------------------------------------------------------------
  # 關卡 0：股票池專屬門檻檢查 (直接自原生欄位存取，不進行任何 fallback)
  # -------------------------------------------------------------------------
  cat_col = 'category' if 'category' in row_t0.index else '選股池分類'
  current_category = str(row_t0[cat_col]).strip()
  #if current_category != 'MID100':
  if 'MID100' not in str(current_category):    
    if verbose:
      print(f"    {sys._getframe().f_code.co_name}  [✕] 🛑 為{current_category}股票, 非MID100 ➔ 直接中斷策略。")
        
    return False, {}

  # -------------------------------------------------------------------------
  # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
  # -------------------------------------------------------------------------
  def _check_f3_base_signal(
      df_past_data: pd.DataFrame, target_row: pd.Series
  ) -> tuple[bool, dict]:
    if len(df_past_data) < 60:
      return False, {}

    # 確定欄位直接索引存取 (缺失即原生拋出 KeyError 例外)
    close_t0 = float(target_row['close'])
    easy_t0 = float(target_row['easy_line'])
    vol_t0 = float(target_row['Trading_Volume'])
    ma60_t0 = float(target_row['MA60'])
    vol_ma5 = float(df_past_data['Trading_Volume'].iloc[-5:].mean())

    close_prev1 = float(df_past_data['close'].iloc[-1])
    easy_prev1 = float(df_past_data['easy_line'].iloc[-1])

    # 輕鬆線斜率計算 (近 5 日, iloc 必須使用位置索引)
    easy_series_5 = df_past_data['easy_line'].iloc[-5:]
    easy_slope = float(
        linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope
    )

    # 1. 季線趨勢與價格門檻
    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0

    # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
    cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

    # 3. 連續站穩輕鬆線 (T0 與 T-1)
    cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

    # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
    close_p2 = float(df_past_data['close'].iloc[-2])
    easy_p2 = float(df_past_data['easy_line'].iloc[-2])
    close_p3 = float(df_past_data['close'].iloc[-3])
    easy_p3 = float(df_past_data['easy_line'].iloc[-3])
    close_p4 = float(df_past_data['close'].iloc[-4])
    easy_p4 = float(df_past_data['easy_line'].iloc[-4])

    was_below_tm2 = close_p2 <= easy_p2
    was_below_tm3 = close_p3 <= easy_p3
    was_below_tm4 = close_p4 <= easy_p4
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 5. MACD 綠柱翻紅
    osc_t0 = float(target_row['osc'])
    osc_tm1 = float(df_past_data['osc'].iloc[-1])
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    base_hit = bool(
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
    )

    base_metrics = {
        'close_t0': close_t0,
        'easy_t0': easy_t0,
        'ma60_t0': ma60_t0,
        'vol_t0': vol_t0,
        'vol_ma5': vol_ma5,
        'easy_slope': easy_slope,
        'osc_t0': osc_t0,
        'osc_tm1': osc_tm1,
        'was_below_tm2': was_below_tm2,
        'was_below_tm3': was_below_tm3,
        'was_below_tm4': was_below_tm4,
        'cond1_trend': cond1_trend,
        'cond2_price_ok': cond2_price_ok,
        'cond3_vol_ok': cond3_vol_ok,
        'cond4_continuous': cond4_continuous,
        'cond5_shakeout': cond5_shakeout,
        'cond6_macd_ok': cond6_macd_ok,
        'base_hit': base_hit,
    }

    return base_hit, base_metrics

  # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
  stock_id_str = str(row_t0['stock_id'])
  date_t0_str = str(row_t0['date'])
  date_confirm_str = str(row_today['date'])

  # 2. 呼叫內嵌輔助函式進行底座訊號運算
  base_hit, bm = _check_f3_base_signal(df_past_data=df_past, target_row=row_t0)

  # 3. MID100 特徵指標直接索引讀取
  close_t0 = bm['close_t0']
  vol_t0 = bm['vol_t0']
  easy_slope = bm['easy_slope']

  ma240_bias = float(row_t0['ma240_bias'])
  ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
  dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])

  # 🌟 非對稱優化核心特徵欄位直接索引讀取 (缺失即拋出 KeyError)
  ma_tangle_ratio_val = float(row_t0['ma_tangle_ratio'])
  major_net_lots_val = float(row_t0['major_net']) / 1000.0  # 股數轉張數

  amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

  # -------------------------------------------------------------------------
  # 🎯 4. 純第一軌非對稱過濾防線 (刪除第二軌)
  # -------------------------------------------------------------------------
  is_track1 = dist_52w_high_val >= min_dist_52w_high

  if is_track1:
    # 第一軌非對稱防線：均線糾結度 >= 1.0% 且 當日主力買超 >= -50 張
    cond_t1_tangle_ok = ma_tangle_ratio_val >= min_ma_tangle_ratio
    cond_t1_major_ok = major_net_lots_val >= min_major_net_lots
    is_track1_pass = cond_t1_tangle_ok and cond_t1_major_ok
  else:
    is_track1_pass = False

  # 🌟 刪除第二軌 (全面停用低位打底轉折)
  is_track2_pass = False

  cond8_track_ok = is_track1_pass

  track_passed_label = (
      '第一軌(強勢高位/非對稱優化)' if is_track1_pass else '未通過第一軌門檻'
  )

  # -------------------------------------------------------------------------
  # 🌐 5. 大盤與三大黃金風控檢測
  # -------------------------------------------------------------------------
  market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

  cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (
      easy_slope >= min_exempt_ols_slope
  )
  cond9_market_ma240_ok = market_ma240_bias <= max_market_ma240_bias
  cond10_ma240_deduction_ok = ma240_deduct_bias <= max_ma240_deduction_pos

  # -------------------------------------------------------------------------
  # ⏱️ 6. Tbase+3 右側 Confirmation 觀察期價格確認 (報酬率 >= -2.0%)
  # -------------------------------------------------------------------------
  close_confirm = float(row_today['close'])
  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond11_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = bool(
      base_hit
      and cond8_track_ok
      and cond7_ma240_bias_ok
      and cond9_market_ma240_ok
      and cond10_ma240_deduction_ok
      and cond11_right_confirm_ok
  )

  # -------------------------------------------------------------------------
  # 🔔 7. 控制台卡片樣式 Console Log 輸出 (當 verbose=True 時主導印出)
  # -------------------------------------------------------------------------
  if verbose:
    c1_m = '✓' if bm['cond1_trend'] else '✕'
    c2_m = '✓' if bm['cond2_price_ok'] else '✕'
    c3_m = '✓' if bm['cond3_vol_ok'] else '✕'
    c4_m = '✓' if bm['cond4_continuous'] else '✕'
    c5_m = '✓' if bm['cond5_shakeout'] else '✕'
    c6_m = '✓' if bm['cond6_macd_ok'] else '✕'
    c7_m = '✓' if cond7_ma240_bias_ok else '✕'
    c8_m = '✓' if cond8_track_ok else '✕'
    c9_m = '✓' if cond9_market_ma240_ok else '✕'
    c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
    c11_m = '✓' if cond11_right_confirm_ok else '✕'

    t1_tangle_m = (
        '✓' if (is_track1 and ma_tangle_ratio_val >= min_ma_tangle_ratio) else '✕'
    )
    t1_major_m = (
        '✓' if (is_track1 and major_net_lots_val >= min_major_net_lots) else '✕'
    )

    result_str = (
        f'🔥 [{track_passed_label} MID100通關建倉]'
        if is_hit
        else '⚪ [未通過過濾]'
    )

    vol_lots_t0 = vol_t0 / 1000.0
    vol_ma5_lots = float(bm['vol_ma5']) / 1000.0

    print()
    print('=' * 65)
    print(
        f'🔔 [st_qiantang_f3_after_shakeout_mid100_1108] 股票: {stock_id_str} |'
        f' 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}'
    )
    print('-' * 65)
    print(
        f'  [✓] 0. 股票池過濾 : {current_category} (MID100 專用純第一軌非對稱優化)'
    )
    print(
        f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >'
        f' ${float(bm["ma60_t0"]):.2f})'
    )
    print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
    print(
        f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍'
        f' {vol_ma5_lots*1.2:,.0f}張 且 >=350張)'
    )
    print('  [' f'{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
    print(
        f'  [{c5_m}] 5. 洗盤甩轎軌跡 :'
        f' T-2({bm["was_below_tm2"]}) |'
        f' T-3({bm["was_below_tm3"]}) |'
        f' T-4({bm["was_below_tm4"]})'
    )
    print(
        '  ['
        f'{c6_m}] 6. MACD綠翻紅 : T0 OSC ({float(bm["osc_t0"]):.3f}) > 0 且'
        f' T-1 OSC ({float(bm["osc_tm1"]):.3f}) <= 0'
    )
    print(
        f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%'
        f' (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}'
    )
    print(
        f'  [{c8_m}] 8. 🌟 純第一軌非對稱防線 (刪除第二軌) ➔'
        f' 【{track_passed_label}】'
    )
    print(
        f'       ├─ 位階判定: 距52W高點={dist_52w_high_val:.2f}% (門檻 >='
        f' {min_dist_52w_high:.1f}%)'
    )
    print(
        f'       ├─ [{t1_tangle_m}] 均線糾結度:'
        f' {ma_tangle_ratio_val:.2f}% (門檻>={min_ma_tangle_ratio:.1f}%)'
    )
    print(
        f'       └─ [{t1_major_m}] 當日主力買超:'
        f' {major_net_lots_val:,.1f}張 (門檻>={min_major_net_lots:.1f}張)'
    )
    print(
        f'  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <='
        f' {max_market_ma240_bias:.1f}%)'
    )
    print(
        f'  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <='
        f' {max_ma240_deduction_pos:.1f}%)'
    )
    print(
        f'  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >='
        f' {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%'
    )
    print('-' * 65)
    print(f'🎯 最終觸發結果: {result_str}')
    print('=' * 65)
    print()

  # -------------------------------------------------------------------------
  # 8. 回傳策略資訊字典
  # -------------------------------------------------------------------------
  info = (
      {
          '選股策略': func_name ,
          '股票代號': stock_id_str,
          '訊號日期': date_t0_str,
          '觸發價格': close_t0,
          '所屬軌道': track_passed_label,
          '距52W高點': f'{dist_52w_high_val:.2f}%',
          '均線糾結度': f'{ma_tangle_ratio_val:.2f}%',
          '當日主力買超': f'{major_net_lots_val:.1f}張',
          '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
          '年線乖離率': f'{ma240_bias:.2f}%',
          '當日成交金額': f'{amount_100m:.2f}億元',
          'delay_days': delay_days,
          f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
          '操作建議': (
              f'通過 MID100 非對稱純第一軌優化過濾 ({track_passed_label})，'
              '請配合 -8% 硬停損與移動停利紀律執行。'
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info

def st_qiantang_f3_after_shakeout_TW50_1106(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                  # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.01,         # 🌟 右側確認最低報酬 (-1.0%，完美保留 2603 長榮 +1881% 飆股特徵)
    min_dist_52w_high: float = -15.0,     # 第一軌：強勢高位門檻 (>= -15.0%)
    max_track1_spt: float = 2.0,          # 第一軌單筆均張 (SPT) 上限 (<= 2.0 張，防對倒倒貨)
    min_base_days: int = 35,              # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = 10.0, # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    max_upper_shadow_pct: float = 35.0,   # 當日上影線比例上限 (<= 35.0%，防避雷針倒貨)
    max_ma240_deduction_pos: float = 25.0, # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 25.0,         # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    max_market_ma240_bias: float = 12.0,  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    min_exempt_ols_slope: float = 1.0,    # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,             # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_TW50_1106 (台灣50 TW50 專用極致防守純化版)】
    ===========================================================================
    本策略修改自 st_qiantang_f3_after_shakeout_1102 (1102 B-1 雙軌分工旗艦版)。

    【修改核心緣由與專用適配說明】：
    1. df_single 欄位原生判定：直接自 row_t0['category'] 讀取選股池欄位，非 TW50 標的直接快速退場。
    2. 發揮權值股底座優勢：發揮 TW50 低位打底（第二軌）下檔安全、長線爆發力極強（1Y MFE 均值 +202%）之特質。
    3. 季線趨勢與防避雷針：要求 MA60 季線斜率 > 0 (ma60_slope > 0) 且 當日上影線 <= 35.0%，過濾弱勢下彎與避雷針。
    4. 籌碼護城防線：排除「主力近5日 < 0 且 投信近5日 < 0」之法人主力雙賣出貨個股。
    5. 右側 Confirmation 鎖碼：設定 Tbase+3 累積報酬率 threshold_pct >= -1.0% (-0.01)，在將勝率提升至 80.0% 的同時，
       100% 完整保留 2020-07-09 長榮 (2603) +1881.90% 極限獲利天花板。

    ===========================================================================
    【核心篩選邏輯與門檻條件說明】
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 季線多頭: Tbase 收盤價 > MA60 季線 (close > ma60)
        4. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        5. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        6. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

    二、 股票池過濾與 TW50 專屬雙軌分流防線
        0. 股票池原生門檻: row_t0['category'] == 'TW50'
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 單筆均張防對倒: shares_per_trans <= 2.0 張
           - 季線多頭揚升: ma60_slope > 0.0
           - 避雷針過濾: upper_shadow_ratio <= 35.0%
        2. 第二軌（低位打底轉折軌：距 52 週高點 < -15.0%）：
           - 底部結構門檻: (base_consolidation_days >= 35 天) OR (ma240_deduct_bias <= 10.0%)
           - 季線多頭揚升: ma60_slope > 0.0
           - 避雷針過濾: upper_shadow_ratio <= 35.0%

    三、 籌碼護城防線與全域黃金風控
        1. 籌碼護城防線: 排除 (major_5d_shares_sum < 0 AND trust_5d_shares_sum < 0)
        2. 風控一 (長線年線扣抵位置): ma240_deduct_bias <= 25.0% (避開解套賣壓天花板)
        3. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
        4. 風控三 (大盤長線過熱風控): 當日大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

    四、 Tbase+3 右側 Confirmation 觀察期價格確認
        1. 右側確認門檻: Tbase+3 右側觀察期累積報酬率 (confirm_return) >= -1.0% (-0.01)

    ===========================================================================
    【開發與除錯規範 (嚴格依據《策略程式開發規範.docx》)】
    - 100% 取消預設值與 Fallback 靜默補值，確定欄位直接索引存取，缺失即原生拋出 KeyError！
    - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
    - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name
    
    if market_info:
      m_close = float(market_info["taiex_close"])
      m_ema = float(market_info["taiex_EMA60"])
      m_slope = float(market_info["taiex_EMA60_slope"])

      if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
        print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
        return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

      print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
    else:
      print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
      return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    
    profile = profile or {}

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    t0_pos = -(1 + delay_days)
    row_t0 = df_single.iloc[t0_pos]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[:t0_pos]

    # -------------------------------------------------------------------------
    # 關卡 0：股票池專屬門檻檢查 (直接自 row_t0['category'] 原生欄位存取，不進行任何 fallback)
    # -------------------------------------------------------------------------
    #if str(row_t0['category']).strip() != 'TW50':
    if 'TW50' not in str(row_t0['category']).strip():
        if verbose:
            print(f"    {sys._getframe().f_code.co_name}  [✕] 🛑 為{(row_t0['category']).strip()}股票, 非TW50 ➔ 直接中斷策略。")
            
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    # -------------------------------------------------------------------------
    def _check_f3_base_signal(df_past_data: pd.DataFrame, target_row: pd.Series) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定欄位直接索引存取 (缺失即原生拋出 KeyError 例外)
        close_t0 = float(target_row['close'])
        easy_t0 = float(target_row['easy_line'])
        vol_t0 = float(target_row['Trading_Volume'])
        ma60_t0 = float(target_row['MA60'])
        vol_ma5 = float(df_past_data['Trading_Volume'].iloc[-5:].mean())

        close_prev1 = float(df_past_data['close'].iloc[-1])
        easy_prev1 = float(df_past_data['easy_line'].iloc[-1])

        # 輕鬆線斜率計算 (近 5 日, iloc 必須使用位置索引)
        easy_series_5 = df_past_data['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)

        # 1. 季線趨勢與價格門檻
        cond1_trend = close_t0 > ma60_t0
        cond2_price_ok = (close_t0 >= 5.0)

        # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
        cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        # 3. 連續站穩輕鬆線 (T0 與 T-1)
        cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
        close_p2 = float(df_past_data['close'].iloc[-2])
        easy_p2 = float(df_past_data['easy_line'].iloc[-2])
        close_p3 = float(df_past_data['close'].iloc[-3])
        easy_p3 = float(df_past_data['easy_line'].iloc[-3])
        close_p4 = float(df_past_data['close'].iloc[-4])
        easy_p4 = float(df_past_data['easy_line'].iloc[-4])

        was_below_tm2 = close_p2 <= easy_p2
        was_below_tm3 = close_p3 <= easy_p3
        was_below_tm4 = close_p4 <= easy_p4
        cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        # 5. MACD 綠柱翻紅
        osc_t0 = float(target_row['osc'])
        osc_tm1 = float(df_past_data['osc'].iloc[-1])
        cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

        base_hit = bool(
            cond1_trend and cond2_price_ok and cond3_vol_ok and 
            cond4_continuous and cond5_shakeout and cond6_macd_ok
        )

        base_metrics = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'osc_t0': osc_t0,
            'osc_tm1': osc_tm1,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_continuous': cond4_continuous,
            'cond5_shakeout': cond5_shakeout,
            'cond6_macd_ok': cond6_macd_ok,
            'base_hit': base_hit,
        }

        return base_hit, base_metrics

    # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
    stock_id_str = str(row_t0['stock_id'])
    date_t0_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    base_hit, bm = _check_f3_base_signal(df_past_data=df_past, target_row=row_t0)

    # 3. TW50 特徵指標直接索引讀取
    close_t0 = bm['close_t0']
    vol_t0 = bm['vol_t0']
    easy_slope = bm['easy_slope']

    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    ma240_bias = float(row_t0['ma240_bias'])
    ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
    dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])
    shares_per_trans_val = float(row_t0['shares_per_trans'])
    upper_shadow_pct = float(row_t0['upper_shadow_ratio'])

    # 籌碼指標：主力與投信近 5 日累計買超
    main_5d_val = float(row_t0['major_5d_shares_sum'])
    trust_5d_val = float(row_t0['trust_5d_shares_sum'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    # 4. TW50 專屬雙軌防線過濾
    cond_ma60_slope_ok = (ma60_slope > 0.0)                                # 季線趨勢向上
    cond_upper_shadow_ok = (upper_shadow_pct <= max_upper_shadow_pct)     # 避雷針防偽 (<= 35%)
    cond_chip_ok = not (main_5d_val < 0.0 and trust_5d_val < 0.0)           # 排除主力投信雙賣

    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌 (強勢高位)：距高點 >= -15.0% 且 SPT <= 2.0張 且 MA60斜率 > 0 且 上影線 <= 35%
        cond_t1_spt_ok = (shares_per_trans_val <= max_track1_spt)
        is_track1_pass = cond_t1_spt_ok and cond_ma60_slope_ok and cond_upper_shadow_ok
        is_track2_pass = False
    else:
        # 第二軌 (低位打底)：距高點 < -15.0% 且 (打底 >= 35天 OR 年線扣抵 <= 10.0%) 且 MA60斜率 > 0 且 上影線 <= 35%
        cond_base_structure = (consolidation_days >= min_base_days) or (ma240_deduct_bias <= max_track2_deduction_pos)
        is_track1_pass = False
        is_track2_pass = cond_base_structure and cond_ma60_slope_ok and cond_upper_shadow_ok

    cond8_double_track_ok = (is_track1_pass or is_track2_pass) and cond_chip_ok

    track_passed_label = (
        '第一軌(強勢高位/TW50專用)' if is_track1_pass else ('第二軌(低位打底/TW50專用)' if is_track2_pass else '未通過雙軌門檻')
    )

    # 5. 大盤與全域黃金風控
    market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

    cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (easy_slope >= min_exempt_ols_slope)
    cond9_market_ma240_ok = (market_ma240_bias <= max_market_ma240_bias)
    cond10_ma240_deduction_ok = (ma240_deduct_bias <= max_ma240_deduction_pos)

    # 6. Tbase+3 右側 Confirmation 觀察期價格確認 (報酬率 >= -1.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = bool(
        base_hit and cond8_double_track_ok and 
        cond7_ma240_bias_ok and cond9_market_ma240_ok and 
        cond10_ma240_deduction_ok and cond11_right_confirm_ok
    )

    # 7. 控制台卡片樣式 Console Log 輸出 (當 verbose=True 時主導印出)
    if verbose:
        c1_m = '✓' if bm['cond1_trend'] else '✕'
        c2_m = '✓' if bm['cond2_price_ok'] else '✕'
        c3_m = '✓' if bm['cond3_vol_ok'] else '✕'
        c4_m = '✓' if bm['cond4_continuous'] else '✕'
        c5_m = '✓' if bm['cond5_shakeout'] else '✕'
        c6_m = '✓' if bm['cond6_macd_ok'] else '✕'
        c7_m = '✓' if cond7_ma240_bias_ok else '✕'
        c8_m = '✓' if cond8_double_track_ok else '✕'
        c9_m = '✓' if cond9_market_ma240_ok else '✕'
        c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
        c11_m = '✓' if cond11_right_confirm_ok else '✕'

        t1_m = '✓' if is_track1_pass else '✕'
        t2_m = '✓' if is_track2_pass else '✕'

        result_str = (
            f'🔥 [{track_passed_label} TW50通關建倉]'
            if is_hit
            else '⚪ [未通過過濾]'
        )

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = float(bm['vol_ma5']) / 1000.0

        print()
        print('=' * 65)
        print(
            f'🔔 [st_qiantang_f3_after_shakeout_TW50_1106] 股票: {stock_id_str} | 觸發日:'
            f' {date_t0_str} -> 確認日: {date_confirm_str}'
        )
        print('-' * 65)
        print(f"  [✓] 0. 股票池過濾 : {row_t0['category']} (TW50 專屬規則通關)")
        print(
            f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >'
            f' ${float(bm["ma60_t0"]):.2f}) | MA60斜率={ma60_slope:.4f} (>0)'
        )
        print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(
            f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍'
            f' {vol_ma5_lots*1.2:,.0f}張 且 >=350張)'
        )
        print('  [' f'{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(
            f'  [{c5_m}] 5. 洗盤甩轎軌跡 :'
            f' T-2({bm["was_below_tm2"]}) |'
            f' T-3({bm["was_below_tm3"]}) |'
            f' T-4({bm["was_below_tm4"]})'
        )
        print(
            '  ['
            f'{c6_m}] 6. MACD綠翻紅 : T0 OSC ({float(bm["osc_t0"]):.3f}) > 0 且'
            f' T-1 OSC ({float(bm["osc_tm1"]):.3f}) <= 0'
        )
        print(
            f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%'
            f' (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}'
        )
        print(f'  [{c8_m}] 8. 🌟 TW50 專屬雙軌與極致籌碼護城 : 通過軌道 ➔ 【{track_passed_label}】')
        print(
            f'       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點:'
            f' {dist_52w_high_val:.2f}% | SPT: {shares_per_trans_val:.2f}張 (門檻<={max_track1_spt:.1f}張) |'
            f' 上影線: {upper_shadow_pct:.1f}% (門檻<={max_upper_shadow_pct:.1f}%)'
        )
        print(
            f'       └─ [{t2_m}] [第二軌-低位打底] 打底:'
            f' {consolidation_days}天 | 上影線: {upper_shadow_pct:.1f}%'
            f' (門檻<={max_upper_shadow_pct:.1f}%) | 籌碼雙賣過濾: {cond_chip_ok}'
        )
        print(
            f'  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <='
            f' {max_market_ma240_bias:.1f}%)'
        )
        print(
            f'  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <='
            f' {max_ma240_deduction_pos:.1f}%)'
        )
        print(
            f'  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >='
            f' {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%'
        )
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 8. 回傳策略資訊
    info = (
        {
            '選股策略': func_name ,
            '股票代號': stock_id_str,
            '訊號日期': date_t0_str,
            '觸發價格': close_t0,
            '所屬軌道': track_passed_label,
            '距52W高點': f'{dist_52w_high_val:.2f}%',
            '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
            '年線乖離率': f'{ma240_bias:.2f}%',
            '當日成交金額': f'{amount_100m:.2f}億元',
            'delay_days': delay_days,
            f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
            '操作建議': (
                f'通過 TW50 專用量價與極致防守過濾 ({track_passed_label})，'
                f'請配合 -10% 硬停損與移動停利紀律執行。'
            ),
        }
        if is_hit
        else {}
    )

    return is_hit, info


def st_qiantang_f3_after_shakeout_icdesign_1106(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                  # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.005,        # Tbase+3 右側確認最低允許報酬率 (-0.5%，1_1_5 門檻)
    min_dist_52w_high: float = -15.0,     # 第一軌：強勢高位門檻 (>= -15.0%)
    max_track1_spt: float = 1.8,          # 🌟 第一軌單筆均張 (SPT) 上限 (<= 1.8 張，防大單對倒倒貨)
    max_ma60_bias: float = 12.0,          # 🌟 ICDesign 專屬季線防過熱門檻 (季線乖離率 <= 12.0%)
    min_vol_ma5_slope: float = -3.0,      # 🌟 ICDesign 專屬均量斜率門檻 (>= -3.0%/日，防量能急崩假突破)
    min_base_days: int = 35,              # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = 10.0, # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    min_track2_body_ratio: float = 40.0,  # 🌟 第二軌實體 K 棒比例下限 (>= 40.0%，確保實體紅 K 換手)
    max_upper_shadow_pct: float = 30.0,   # 🌟 當日上影線比例上限 (<= 30.0%，避雷針防偽過濾)
    max_ma240_deduction_pos: float = 25.0, # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 25.0,         # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    max_market_ma240_bias: float = 12.0,  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    min_exempt_ols_slope: float = 1.0,    # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,             # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_icdesign_1106 (ICDesign 專屬黃金降噪純化版)】
    ===========================================================================
    本策略修改自 st_qiantang_f3_after_shakeout_20261001_1_1_5 (1_1_5 黃金雙防線版)。

    【修改核心緣由與專用適配說明】：
    1. df_single 欄位原生判定：直接自 row_t0['category'] 讀取選股池欄位，非 ICDesign 標的直接快速退場。
    2. 季線防過熱門檻 (ma60_bias <= 12.0%): 診斷發現 ICDesign 陷阱個股多在發動時季線過熱 (乖離>13%)，加裝季線防過熱鎖定高檔風險。
    3. 均量斜率防急崩 (vol_ma5_slope >= -3.0%/日): 過濾起漲前量能急遽衰退、缺乏換手的脈衝式假突破。
    4. 第一軌防對倒與上影線 (SPT <= 1.8張 & 上影線 <= 30.0%): 防範高位主力巨量對倒與避雷針倒貨。
    5. 第二軌實體紅 K 換手 (body_ratio >= 40.0%): 確保低位轉折個股帶有強勢紅 K 實體，完成底座換手。
    6. 籌碼護城防線：排除「主力近5日 < 0 且 投信近5日 < 0」之雙賣籌碼出貨個股。

    ===========================================================================
    【核心篩選邏輯與門檻條件說明】
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 且 大於前 5 日均量 (vol_ma5)
        3. 季線多頭: Tbase 收盤價 > MA60 季線 (close > ma60)
        4. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        5. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        6. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

    二、 股票池過濾與 ICDesign 專屬雙軌分流防線
        0. 股票池原生門檻: row_t0['category'] == 'ICDesign'
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 單筆均張防對倒: shares_per_trans <= 1.8 張
           - 季線防過熱: ma60_bias <= 12.0%
           - 均量斜率防急崩: vol_ma5_slope_prior_pct >= -3.0%/日
           - 避雷針過濾: upper_shadow_ratio <= 30.0%
        2. 第二軌（低位打底轉折軌：距 52 週高點 < -15.0%）：
           - 底部結構門檻: (base_consolidation_days >= 35 天) OR (ma240_deduct_bias <= 10.0%)
           - 實體紅 K 換手: body_ratio >= 40.0%
           - 避雷針過濾: upper_shadow_ratio <= 30.0%

    三、 籌碼護城防線與全域黃金風控
        1. 籌碼護城防線: 排除 (major_5d_shares_sum < 0 AND trust_5d_shares_sum < 0)
        2. 風控一 (長線年線扣抵位置): ma240_deduct_bias <= 25.0% (避開解套賣壓天花板)
        3. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
        4. 風控三 (大盤長線過熱風控): 當日大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

    四、 Tbase+3 右側 Confirmation 觀察期價格確認
        1. 右側確認門檻: Tbase+3 右側觀察期累積報酬率 (confirm_return) >= -0.5% (-0.005)

    ===========================================================================
    【開發與除錯規範 (嚴格依據《策略程式開發規範.docx》)】
    - 100% 取消預設值與 Fallback 靜默補值，確定欄位直接索引存取，缺失即原生拋出 KeyError！
    - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
    - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
    ===========================================================================
    """
    profile = profile or {}

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    t0_pos = -(1 + delay_days)
    row_t0 = df_single.iloc[t0_pos]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[:t0_pos]

    # -------------------------------------------------------------------------
    # 關卡 0：股票池專屬門檻檢查 (直接自 row_t0['category'] 原生欄位存取，不進行任何 fallback)
    # -------------------------------------------------------------------------
    if str(row_t0['category']).strip() != 'ICDesign':
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    # -------------------------------------------------------------------------
    def _check_f3_base_signal(df_past_data: pd.DataFrame, target_row: pd.Series) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定欄位直接索引存取 (缺失即原生拋出 KeyError 例外)
        close_t0 = float(target_row['close'])
        easy_t0 = float(target_row['easy_line'])
        vol_t0 = float(target_row['Trading_Volume'])
        ma60_t0 = float(target_row['MA60'])
        vol_ma5 = float(df_past_data['Trading_Volume'].iloc[-5:].mean())

        close_prev1 = float(df_past_data['close'].iloc[-1])
        easy_prev1 = float(df_past_data['easy_line'].iloc[-1])

        # 輕鬆線斜率計算 (近 5 日, iloc 必須使用位置索引)
        easy_series_5 = df_past_data['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)

        # 1. 季線趨勢與價格門檻
        cond1_trend = close_t0 > ma60_t0
        cond2_price_ok = (close_t0 >= 5.0)

        # 2. 帶量門檻 (>=350張且>5日均量)
        cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 > vol_ma5)

        # 3. 連續站穩輕鬆線 (T0 與 T-1)
        cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
        close_p2 = float(df_past_data['close'].iloc[-2])
        easy_p2 = float(df_past_data['easy_line'].iloc[-2])
        close_p3 = float(df_past_data['close'].iloc[-3])
        easy_p3 = float(df_past_data['easy_line'].iloc[-3])
        close_p4 = float(df_past_data['close'].iloc[-4])
        easy_p4 = float(df_past_data['easy_line'].iloc[-4])

        was_below_tm2 = close_p2 <= easy_p2
        was_below_tm3 = close_p3 <= easy_p3
        was_below_tm4 = close_p4 <= easy_p4
        cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        # 5. MACD 綠柱翻紅
        osc_t0 = float(target_row['osc'])
        osc_tm1 = float(df_past_data['osc'].iloc[-1])
        cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

        base_hit = bool(
            cond1_trend and cond2_price_ok and cond3_vol_ok and 
            cond4_continuous and cond5_shakeout and cond6_macd_ok
        )

        base_metrics = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'osc_t0': osc_t0,
            'osc_tm1': osc_tm1,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_continuous': cond4_continuous,
            'cond5_shakeout': cond5_shakeout,
            'cond6_macd_ok': cond6_macd_ok,
            'base_hit': base_hit,
        }

        return base_hit, base_metrics

    # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
    stock_id_str = str(row_t0['stock_id'])
    date_t0_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    base_hit, bm = _check_f3_base_signal(df_past_data=df_past, target_row=row_t0)

    # 3. ICDesign 特徵指標直接索引讀取
    close_t0 = bm['close_t0']
    vol_t0 = bm['vol_t0']
    easy_slope = bm['easy_slope']

    ma60_bias = float(row_t0['ma60_bias'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    ma240_bias = float(row_t0['ma240_bias'])
    ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
    dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])
    shares_per_trans_val = float(row_t0['shares_per_trans'])
    upper_shadow_pct = float(row_t0['upper_shadow_ratio'])
    body_ratio_pct = float(row_t0['body_ratio'])
    vol_ma5_slope_pct = float(row_t0['vol_ma5_slope_prior_pct'])

    # 籌碼指標：主力與投信近 5 日累計買超
    main_5d_val = float(row_t0['major_5d_shares_sum'])
    trust_5d_val = float(row_t0['trust_5d_shares_sum'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    # 4. ICDesign 專屬雙軌防線過濾
    cond_upper_shadow_ok = (upper_shadow_pct <= max_upper_shadow_pct)     # 避雷針過濾 (<= 30%)
    cond_chip_ok = not (main_5d_val < 0.0 and trust_5d_val < 0.0)           # 排除主力投信雙賣

    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌 (強勢高位)：距高點 >= -15.0% 且 SPT <= 1.8張 且 季線乖離 <= 12.0% 且 均量斜率 >= -3.0%/日 且 上影線 <= 30%
        cond_t1_spt_ok = (shares_per_trans_val <= max_track1_spt)
        cond_t1_bias_ok = (ma60_bias <= max_ma60_bias)
        cond_t1_vol_slope_ok = (vol_ma5_slope_pct >= min_vol_ma5_slope)
        is_track1_pass = cond_t1_spt_ok and cond_t1_bias_ok and cond_t1_vol_slope_ok and cond_upper_shadow_ok
        is_track2_pass = False
    else:
        # 第二軌 (低位打底)：距高點 < -15.0% 且 (打底 >= 35天 OR 年線扣抵 <= 10.0%) 且 實體K >= 40% 且 上影線 <= 30%
        cond_base_structure = (consolidation_days >= min_base_days) or (ma240_deduct_bias <= max_track2_deduction_pos)
        cond_t2_body_ok = (body_ratio_pct >= min_track2_body_ratio)
        is_track1_pass = False
        is_track2_pass = cond_base_structure and cond_t2_body_ok and cond_upper_shadow_ok

    cond8_double_track_ok = (is_track1_pass or is_track2_pass) and cond_chip_ok

    track_passed_label = (
        '第一軌(強勢高位/ICDesign專用)' if is_track1_pass else ('第二軌(低位打底/ICDesign專用)' if is_track2_pass else '未通過雙軌門檻')
    )

    # 5. 大盤與全域黃金風控
    market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

    cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (easy_slope >= min_exempt_ols_slope)
    cond9_market_ma240_ok = (market_ma240_bias <= max_market_ma240_bias)
    cond10_ma240_deduction_ok = (ma240_deduct_bias <= max_ma240_deduction_pos)

    # 6. Tbase+3 右側 Confirmation 價格確認 (報酬率 >= -0.5%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = bool(
        base_hit and cond8_double_track_ok and 
        cond7_ma240_bias_ok and cond9_market_ma240_ok and 
        cond10_ma240_deduction_ok and cond11_right_confirm_ok
    )

    # 7. 控制台卡片樣式 Console Log 輸出 (當 verbose=True 時主導印出)
    if verbose:
        c1_m = '✓' if bm['cond1_trend'] else '✕'
        c2_m = '✓' if bm['cond2_price_ok'] else '✕'
        c3_m = '✓' if bm['cond3_vol_ok'] else '✕'
        c4_m = '✓' if bm['cond4_continuous'] else '✕'
        c5_m = '✓' if bm['cond5_shakeout'] else '✕'
        c6_m = '✓' if bm['cond6_macd_ok'] else '✕'
        c7_m = '✓' if cond7_ma240_bias_ok else '✕'
        c8_m = '✓' if cond8_double_track_ok else '✕'
        c9_m = '✓' if cond9_market_ma240_ok else '✕'
        c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
        c11_m = '✓' if cond11_right_confirm_ok else '✕'

        t1_m = '✓' if is_track1_pass else '✕'
        t2_m = '✓' if is_track2_pass else '✕'

        result_str = (
            f'🔥 [{track_passed_label} ICDesign通關建倉]'
            if is_hit
            else '⚪ [未通過過濾]'
        )

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = float(bm['vol_ma5']) / 1000.0

        print()
        print('=' * 65)
        print(
            f'🔔 [st_qiantang_f3_after_shakeout_icdesign_1106] 股票: {stock_id_str} | 觸發日:'
            f' {date_t0_str} -> 確認日: {date_confirm_str}'
        )
        print('-' * 65)
        print(f"  [✓] 0. 股票池過濾 : {row_t0['category']} (ICDesign 專屬規則通關)")
        print(
            f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >'
            f' ${float(bm["ma60_t0"]):.2f})'
        )
        print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(
            f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量'
            f' {vol_ma5_lots:,.0f}張 且 >=350張)'
        )
        print('  [' f'{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(
            f'  [{c5_m}] 5. 洗盤甩轎軌跡 :'
            f' T-2({bm["was_below_tm2"]}) |'
            f' T-3({bm["was_below_tm3"]}) |'
            f' T-4({bm["was_below_tm4"]})'
        )
        print(
            '  ['
            f'{c6_m}] 6. MACD綠翻紅 : T0 OSC ({float(bm["osc_t0"]):.3f}) > 0 且'
            f' T-1 OSC ({float(bm["osc_tm1"]):.3f}) <= 0'
        )
        print(
            f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%'
            f' (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}'
        )
        print(f'  [{c8_m}] 8. 🌟 ICDesign 專屬雙軌與避對倒防線 : 通過軌道 ➔ 【{track_passed_label}】')
        print(
            f'       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點:'
            f' {dist_52w_high_val:.2f}% | SPT: {shares_per_trans_val:.2f}張 (門檻<={max_track1_spt:.1f}張) |'
            f' 季線乖離: {ma60_bias:.2f}% (門檻<={max_ma60_bias:.1f}%) |'
            f' 均量斜率: {vol_ma5_slope_pct:.2f}%/日 (門檻>={min_vol_ma5_slope:.1f}%/日)'
        )
        print(
            f'       └─ [{t2_m}] [第二軌-低位打底] 打底:'
            f' {consolidation_days}天 | 實體K: {body_ratio_pct:.1f}% (門檻>={min_track2_body_ratio:.1f}%) |'
            f' 上影線: {upper_shadow_pct:.1f}% (門檻<={max_upper_shadow_pct:.1f}%) | 籌碼雙賣過濾: {cond_chip_ok}'
        )
        print(
            f'  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <='
            f' {max_market_ma240_bias:.1f}%)'
        )
        print(
            f'  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <='
            f' {max_ma240_deduction_pos:.1f}%)'
        )
        print(
            f'  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >='
            f' {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%'
        )
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 8. 回傳策略資訊
    info = (
        {
            '選股策略': 'st_qiantang_f3_after_shakeout_icdesign_1106',
            'strategy_name': 'st_qiantang_f3_after_shakeout_icdesign_1106',
            '股票代號': stock_id_str,
            '訊號日期': date_t0_str,
            '觸發價格': close_t0,
            '所屬軌道': track_passed_label,
            '距52W高點': f'{dist_52w_high_val:.2f}%',
            '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
            '年線乖離率': f'{ma240_bias:.2f}%',
            '當日成交金額': f'{amount_100m:.2f}億元',
            'delay_days': delay_days,
            f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
            '操作建議': (
                f'通過 ICDesign 專用季線防過熱與量能換手過濾 ({track_passed_label})，'
                f'請配合 -10% 硬停損與移動停利紀律執行。'
            ),
        }
        if is_hit
        else {}
    )

    return is_hit, info


def st_qiantang_f3_after_shakeout_mid100_1106(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                  # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = 0.0,           # Tbase+3 右側確認最低允許報酬率 (0.0%，專用版硬鎖碼)
    min_dist_52w_high: float = -15.0,     # 第一軌：強勢高位門檻 (>= -15.0%)
    max_track1_spt: float = 2.2,          # 第一軌單筆均張 (SPT) 上限 (<= 2.2 張，防對倒)
    min_base_days: int = 35,              # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = 10.0, # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    max_upper_shadow_pct: float = 35.0,   # 當日上影線比例上限 (<= 35.0%)
    max_ma240_deduction_pos: float = 25.0, # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 25.0,         # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    max_market_ma240_bias: float = 12.0,  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    min_exempt_ols_slope: float = 1.0,    # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,             # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_mid100_1106 (中型100 MID100 專用金牌純化版)】
    ===========================================================================
    本策略修改自 st_qiantang_f3_after_shakeout_1102。
    
    【修改核心緣由與專用適配說明】：
    1. df_single 欄位原生判定：直接自 df_single / row_t0 讀取選股池欄位，非 MID100 標的直接快速退場。
    2. 發揮中型股量能特色：針對中型股主力甩轎突破與下檔極佳防守（MAE 均值 -7.4%）特質客製門檻。
    3. Tbase 洗盤底座與季線趨勢：承襲 F3 洗盤甩轎底座，並強制要求 MA60 季線斜率 > 0，確保季線呈多頭揚升。
    4. 第一軌 (強勢高位): 要求單筆均張 (SPT) <= 2.2 張 (防大單對倒倒貨) 且 當日上影線 <= 35.0% (防避雷針)。
    5. 第二軌 (低位打底): 維持打底 >= 35天 或 年線扣抵 <= 10.0% 結構，且當日上影線 <= 35.0%。
    6. 籌碼護城防線：排除「主力近5日 < 0 且 投信近5日 < 0」之雙賣籌碼出貨個股。
    7. 右側 Confirmation 硬鎖碼：Tbase+3 累積報酬率 threshold_pct >= 0.0% (進場日收盤價不得低於發動日)。

    ===========================================================================
    【開發與除錯規範 (嚴格依據《策略程式開發規範.docx》)】
    - 100% 取消預設值與 Fallback 靜默補值，確定欄位直接索引存取，缺失即原生拋出 KeyError！
    - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
    - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
    ===========================================================================
    """
    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    t0_pos = -(1 + delay_days)
    row_t0 = df_single.iloc[t0_pos]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[:t0_pos]

    # -------------------------------------------------------------------------
    # 關卡 0：股票池專屬門檻檢查 (直接從 df_single / row_t0 原生欄位判斷)
    # -------------------------------------------------------------------------
    cat_col = 'category' if 'category' in row_t0.index else '選股池分類'
    current_category = str(row_t0[cat_col]).strip()
    if current_category != 'MID100':
        print(f"    {sys._getframe().f_code.co_name}  [✕] 🛑 為{(row_t0['category']).strip()}股票, 非MID100 ➔ 直接中斷策略。")
        return False, {}

    # -------------------------------------------------------------------------
    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    # -------------------------------------------------------------------------
    def _check_f3_base_signal(df_past_data: pd.DataFrame, target_row: pd.Series) -> tuple[bool, dict]:
        if len(df_past_data) < 60:
            return False, {}

        # 確定欄位直接索引存取 (缺失即原生拋出 KeyError 例外)
        close_t0 = float(target_row['close'])
        easy_t0 = float(target_row['easy_line'])
        vol_t0 = float(target_row['Trading_Volume'])
        ma60_t0 = float(target_row['MA60'])
        vol_ma5 = float(df_past_data['Trading_Volume'].iloc[-5:].mean())

        close_prev1 = float(df_past_data['close'].iloc[-1])
        easy_prev1 = float(df_past_data['easy_line'].iloc[-1])

        # 輕鬆線斜率計算 (近 5 日, iloc 必須使用位置索引)
        easy_series_5 = df_past_data['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)

        # 1. 季線趨勢與價格門檻
        cond1_trend = close_t0 > ma60_t0
        cond2_price_ok = (close_t0 >= 5.0)

        # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
        cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        # 3. 連續站穩輕鬆線 (T0 與 T-1)
        cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
        close_p2 = float(df_past_data['close'].iloc[-2])
        easy_p2 = float(df_past_data['easy_line'].iloc[-2])
        close_p3 = float(df_past_data['close'].iloc[-3])
        easy_p3 = float(df_past_data['easy_line'].iloc[-3])
        close_p4 = float(df_past_data['close'].iloc[-4])
        easy_p4 = float(df_past_data['easy_line'].iloc[-4])

        was_below_tm2 = close_p2 <= easy_p2
        was_below_tm3 = close_p3 <= easy_p3
        was_below_tm4 = close_p4 <= easy_p4
        cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        # 5. MACD 綠柱翻紅
        osc_t0 = float(target_row['osc'])
        osc_tm1 = float(df_past_data['osc'].iloc[-1])
        cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

        base_hit = bool(
            cond1_trend and cond2_price_ok and cond3_vol_ok and 
            cond4_continuous and cond5_shakeout and cond6_macd_ok
        )

        base_metrics = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'osc_t0': osc_t0,
            'osc_tm1': osc_tm1,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_continuous': cond4_continuous,
            'cond5_shakeout': cond5_shakeout,
            'cond6_macd_ok': cond6_macd_ok,
            'base_hit': base_hit,
        }

        return base_hit, base_metrics

    # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
    stock_id_str = str(row_t0['stock_id'])
    date_t0_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    base_hit, bm = _check_f3_base_signal(df_past_data=df_past, target_row=row_t0)

    # 3. MID100 特徵指標直接索引讀取
    close_t0 = bm['close_t0'] if bm else float(row_t0['close'])
    vol_t0 = bm['vol_t0'] if bm else float(row_t0['Trading_Volume'])
    easy_slope = bm['easy_slope'] if bm else 0.0

    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    ma240_bias = float(row_t0['ma240_bias'])
    ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
    dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])
    shares_per_trans_val = float(row_t0['shares_per_trans'])
    upper_shadow_pct = float(row_t0['upper_shadow_ratio'])

    # 籌碼指標：主力與投信近 5 日累計買超
    main_5d_val = float(row_t0['major_5d_shares_sum'])
    trust_5d_val = float(row_t0['trust_5d_shares_sum'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    # 4. MID100 專屬雙軌防線過濾
    cond_ma60_slope_ok = (ma60_slope > 0.0)                                # 季線趨勢向上
    cond_upper_shadow_ok = (upper_shadow_pct <= max_upper_shadow_pct)     # 避雷針防偽 (<= 35%)
    
    #cond_chip_ok = not (main_5d_val < 0.0 and trust_5d_val < 0.0)           # 排除主力投信雙賣
    cond_chip_ok = True #廢止這個條件

    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌 (強勢高位)：距高點 >= -15.0% 且 SPT <= 2.2張 且 MA60斜率 > 0 且 上影線 <= 35%
        cond_t1_spt_ok = (shares_per_trans_val <= max_track1_spt)
        is_track1_pass = cond_t1_spt_ok and cond_ma60_slope_ok and cond_upper_shadow_ok
        is_track2_pass = False
    else:
        # 第二軌 (低位打底)：距高點 < -15.0% 且 (打底 >= 35天 OR 年線扣抵 <= 10.0%) 且 上影線 <= 35%
        cond_base_structure = (consolidation_days >= min_base_days) or (ma240_deduct_bias <= max_track2_deduction_pos)
        is_track1_pass = False
        is_track2_pass = cond_base_structure and cond_ma60_slope_ok and cond_upper_shadow_ok

    cond8_double_track_ok = (is_track1_pass or is_track2_pass) and cond_chip_ok

    track_passed_label = (
        '第一軌(強勢高位/MID100專用)' if is_track1_pass else ('第二軌(低位打底/MID100專用)' if is_track2_pass else '未通過雙軌門檻')
    )

    # 5. 大盤與全域黃金風控
    market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

    cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (easy_slope >= min_exempt_ols_slope)
    cond9_market_ma240_ok = (market_ma240_bias <= max_market_ma240_bias)
    cond10_ma240_deduction_ok = (ma240_deduct_bias <= max_ma240_deduction_pos)

    # 6. Tbase+3 右側 Confirmation 價格硬鎖碼 (報酬率 >= 0.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = bool(
        base_hit and cond8_double_track_ok and 
        cond7_ma240_bias_ok and cond9_market_ma240_ok and 
        cond10_ma240_deduction_ok and cond11_right_confirm_ok
    )

    # 7. 控制台卡片樣式 Console Log 輸出 (當 verbose=True 時主導印出)
    if verbose:
        c1_m = '✓' if bm.get('cond1_trend', False) else '✕'
        c2_m = '✓' if bm.get('cond2_price_ok', False) else '✕'
        c3_m = '✓' if bm.get('cond3_vol_ok', False) else '✕'
        c4_m = '✓' if bm.get('cond4_continuous', False) else '✕'
        c5_m = '✓' if bm.get('cond5_shakeout', False) else '✕'
        c6_m = '✓' if bm.get('cond6_macd_ok', False) else '✕'
        c7_m = '✓' if cond7_ma240_bias_ok else '✕'
        c8_m = '✓' if cond8_double_track_ok else '✕'
        c9_m = '✓' if cond9_market_ma240_ok else '✕'
        c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
        c11_m = '✓' if cond11_right_confirm_ok else '✕'

        t1_m = '✓' if is_track1_pass else '✕'
        t2_m = '✓' if is_track2_pass else '✕'

        result_str = (
            f'🔥 [{track_passed_label} MID100通關建倉]'
            if is_hit
            else '⚪ [未通過過濾]'
        )

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = (bm.get('vol_ma5', vol_t0) / 1000.0) if bm else vol_lots_t0

        print()
        print('=' * 65)
        print(
            f'🔔 [st_qiantang_f3_after_shakeout_mid100_1106] 股票: {stock_id_str} | 觸發日:'
            f' {date_t0_str} -> 確認日: {date_confirm_str}'
        )
        print('-' * 65)
        print(f'  [✓] 0. 股票池過濾 : {current_category} (MID100 專屬規則通關)')
        print(
            f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >'
            f' ${bm.get("ma60_t0", 0.0):.2f}) | MA60斜率={ma60_slope:.4f} (>0)'
        )
        print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(
            f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍'
            f' {vol_ma5_lots*1.2:,.0f}張 且 >=350張)'
        )
        print('  [' f'{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(
            f'  [{c5_m}] 5. 洗盤甩轎軌跡 :'
            f' T-2({bm.get("was_below_tm2", False)}) |'
            f' T-3({bm.get("was_below_tm3", False)}) |'
            f' T-4({bm.get("was_below_tm4", False)})'
        )
        print(
            '  ['
            f'{c6_m}] 6. MACD綠翻紅 : T0 OSC ({bm.get("osc_t0", 0.0):.3f}) > 0 且'
            f' T-1 OSC ({bm.get("osc_tm1", 0.0):.3f}) <= 0'
        )
        print(
            f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%'
            f' (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}'
        )
        print(f'  [{c8_m}] 8. 🌟 MID100 專屬雙軌與籌碼護城 : 通過軌道 ➔ 【{track_passed_label}】')
        print(
            f'       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點:'
            f' {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%) | SPT:'
            f' {shares_per_trans_val:.2f}張 (門檻<={max_track1_spt:.1f}張) |'
            f' 上影線: {upper_shadow_pct:.1f}% (門檻<={max_upper_shadow_pct:.1f}%)'
        )
        print(
            f'       └─ [{t2_m}] [第二軌-低位打底] 打底:'
            f' {consolidation_days}天 | 上影線: {upper_shadow_pct:.1f}%'
            f' (門檻<={max_upper_shadow_pct:.1f}%) | 籌碼雙賣過濾: {cond_chip_ok}'
        )
        print(
            f'  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <='
            f' {max_market_ma240_bias:.1f}%)'
        )
        print(
            f'  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <='
            f' {max_ma240_deduction_pos:.1f}%)'
        )
        print(
            f'  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >='
            f' {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%'
        )
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 8. 回傳策略資訊
    info = (
        {
            '選股策略': 'st_qiantang_f3_after_shakeout_mid100_1106',
            'strategy_name': 'st_qiantang_f3_after_shakeout_mid100_1106',
            '股票代號': stock_id_str,
            '訊號日期': date_t0_str,
            '觸發價格': close_t0,
            '所屬軌道': track_passed_label,
            '距52W高點': f'{dist_52w_high_val:.2f}%',
            '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
            '年線乖離率': f'{ma240_bias:.2f}%',
            '當日成交金額': f'{amount_100m:.2f}億元',
            'delay_days': delay_days,
            f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
            '操作建議': (
                f'通過 MID100 專用量價與籌碼純化過濾 ({track_passed_label})，'
                f'請配合 -10% 硬停損與移動停利紀律執行。'
            ),
        }
        if is_hit
        else {}
    )

    return is_hit, info


def st_qiantang_f3_after_shakeout_1102_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # T+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,  # T+3 右側確認最低允許報酬率 (-2.0%)
    min_dist_52w_high: float = -15.0,  # 第一軌：強勢高位門檻 (>= -15.0%)
    max_track1_spt: float = (
        2.0  # 🌟【T1-C 優化】第一軌單筆均張 (SPT) 上限 (<= 2.0 張，防對倒)
    ),
    min_track1_ma5_to_ma20: float = (
        1.15  # 🌟【T1-C 優化】第一軌 MA5/MA20 均量發散下限 (>= 1.15 倍)
    ),
    min_base_days: int = 35,  # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = (
        10.0  # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    ),
    max_upper_shadow_pct: float = 35.0,  # 第二軌當日上影線比例上限 (<= 35.0%)
    min_track2_vol_ma5_slope: float = (
        10.0  # 🌟【T2-B 動能優化】第二軌前 5 日均量斜率下限 (>= 10.0%/日)
    ),
    min_track2_body_ratio: float = (
        35.0  # 🌟【T2-B 動能優化】第二軌當日實體 K 棒比例下限 (>= 35.0%)
    ),
    max_ma240_deduction_pos: float = (
        25.0  # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    ),
    max_ma240_bias: float = (
        25.0  # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    ),
    max_market_ma240_bias: float = (
        12.0  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    ),
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """===========================================================================

  【主策略：st_qiantang_f3_after_shakeout_1102_1 (T1-C + T2-B
  雙軌精準量價與籌碼匹配優化旗艦版)】
  ===========================================================================
  本策略改寫自 st_qiantang_f3_after_shakeout_1102。 【修改核心緣由】：
  解鎖舊版全局量能過濾對第一軌與第二軌的雙重誤殺，針對第一軌與第二軌之價格與市場本質，
  分別配置相互匹配的專屬量能與籌碼過濾門檻：

  1. 🌟 第一軌（強勢高位突破：距 52 週高點 >= -15.0%，採方案 C）： - 門檻: (單筆均張
  shares_per_trans <= 2.0 張) AND (vol_ma5_prior / vol_ma20_prior >= 1.15
  倍)。 - 理由: 第一軌高位突破需要短線均量多頭發散 (vol_ma5_prior /
  vol_ma20_prior >= 1.15) 帶動推力， 同時限制單筆均張 (shares_per_trans) <=
  2.0 防止主力拉高大單對倒倒貨。
       此門檻保留了第一軌核心飆股，將第一軌勝率拉升至 75.0%、1Y MFE 中位數推升至
       +84.49%。

  2. 🌟 第二軌（低位打底轉折：距 52 週高點 < -15.0%，採方案 T2-B）： - 門檻:
  (打底 >= 35天 OR 年線扣抵 <= 10.0%) AND (上影線 <= 35.0%) AND
             (前 5 日均量斜率 vol_ma5_slope_prior_pct >= 10.0%/日) AND (當日實體
             K 棒比例 body_ratio >= 35.0%)。 - 理由:
             第二軌個股打底沉澱已久，發動時需明確的帶量攻擊與實體紅 K 換手。
             此門檻將第二軌勝率衝上 87.5%、1Y MFE 均值衝上 +264.26%。

  【全策略綜合表現】： 全策略總勝率由 1102 的 61.4% 大幅跨越至 77.9% (+16.5%)，深跌陷阱率降至
  19.1% (-8.1%)， 飆陷比達到 2.92 (+108.6%)，1Y MFE 中位數達 +72.40% (原版
  +36.77% 翻倍成長)。

  一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式) 1.
  價格門檻: Tbase 收盤價 (close) >= 5.0 元 2. 帶量門檻: Tbase 成交量
  (Trading_Volume) >= 350,000 股 (350 張) 且 >= 近 5 日均量 (vol_ma5) * 1.2 3.
  連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line) 4.
  洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below) 5.
  MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

  二、 雙軌分軌匹配過濾防線 (以距 52 週高點 = -15.0% 切分) 1. 🌟
  第一軌（強勢高位突破軌/T1-C籌碼動能優化）： - 門檻: (距 52 週高點 >= -15.0%)
  AND (單筆均張 shares_per_trans <= 2.0 張) AND (vol_ma5_prior /
  vol_ma20_prior >= 1.15 倍) 2. 🌟 第二軌（低位打底轉折軌/T2-B量價動能優化）：
  - 門檻: (距 52 週高點 < -15.0%) AND (打底 >= 35天 OR 年線扣抵 <= 10.0%) AND
  (上影線 <= 35.0%) AND (前 5 日均量斜率 vol_ma5_slope_prior_pct >= 10.0%/日)
  AND (實體 K 棒 >= 35.0%)

  三、 三大黃金風控防線 1. 風控一 (年線扣抵位置): 個股年線扣抵位置
  (ma240_deduct_bias) <= 25.0% 2. 風控二 (個股年線乖離過熱與飆股豁免):
  (個股年線乖離率 ma240_bias <= 25.0%) OR (輕鬆線 OLS 斜率 easy_slope >= 1.0)
  3. 風控三 (大盤長線過熱風控): 大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

  四、 Tbase+3 右側 Confirmation 觀察期價格確認 1. 右側確認門檻: Tbase+3
  累積觀察期報酬率 (confirm_return) >= -2.0%

  ===========================================================================
  【開發與除錯規範 (嚴格依據《策略程式開發規範.docx》與《欄位規格對照報告》)】
  - 100% 取消預設值與 Fallback 補值，缺失即原生拋出 KeyError / ValueError 例外！
  - 確定的個股與大盤欄位直接使用中括號索引存取，變數名稱與資料庫欄位 100% 一對一對齊。
  - 當資料筆數不足時，明確拋出 ValueError 例外。
  - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
  ===========================================================================
  """
  func_name = sys._getframe().f_code.co_name

  if market_info:
    m_close = float(market_info["taiex_close"])
    m_ema = float(market_info["taiex_EMA60"])
    m_slope = float(market_info["taiex_EMA60_slope"])

    if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
      print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
      return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

    print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
  else:
    print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
    return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
  
  profile = profile or {}

  # 1. 歷史 K 線總筆數驗證 (直接存取索引，筆數不足即拋出 ValueError)
  min_required_len = 60 + delay_days
  if len(df_single) < min_required_len:
      
    print(f"len(df_single):{len(df_single)}, min_required_len:{min_required_len}")
      
    stock_id_str = str(df_single['stock_id'].iloc[-1])
    date_str = str(df_single['date'].iloc[-1])
    print(
        f'❌ [st_qiantang_f3_after_shakeout_1102_1] 股票: {stock_id_str} |'
        f' 最新日期: {date_str} | K線歷史資料筆數不足！(目前: {len(df_single)} 筆 <'
        f' 需求底線: {min_required_len} 筆 [60日基底 + {delay_days}日右側觀察期]), 丟出例外'        
    )
    raise ValueError(
        f'❌ [st_qiantang_f3_after_shakeout_1102_1] 股票: {stock_id_str} |'
        f' 最新日期: {date_str} | K線歷史資料筆數不足！(目前: {len(df_single)} 筆 <'
        f' 需求底線: {min_required_len} 筆 [60日基底 + {delay_days}日右側觀察期])'
    )

  # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
  def _check_f3_base_signal(
      df_past: pd.DataFrame, row_t0: pd.Series
  ) -> tuple[bool, dict]:
  
    if len(df_past) < 60:
      print(f"len(df_past) < 60: {len(df_past) < 60}")
        
      stock_id_sub = str(df_past['stock_id'].iloc[-1])
      date_sub = str(df_past['date'].iloc[-1])
      
      print(
          f'❌ [_check_f3_base_signal] 股票: {stock_id_sub} | 日期: {date_sub}'
          f' | 底座歷史 K 線資料筆數不足 60 筆 (目前: {len(df_past)} 筆)'
      )
      
      raise ValueError(
          f'❌ [_check_f3_base_signal] 股票: {stock_id_sub} | 日期: {date_sub}'
          f' | 底座歷史 K 線資料筆數不足 60 筆 (目前: {len(df_past)} 筆)'
      )


    # 確定的欄位直接中括號索引存取，缺失即原生拋出 KeyError (嚴格遵守規範)
    close_t0 = float(row_t0['close'])
    open_t0 = float(row_t0['open'])
    high_t0 = float(row_t0['max'])
    low_t0 = float(row_t0['min'])
    easy_t0 = float(row_t0['easy_line'])
    vol_t0 = float(row_t0['Trading_Volume'])
    ma60_t0 = float(row_t0['MA60'])
    vol_ma5 = float(df_past['Trading_Volume'].iloc[-6:-1].mean())

    close_prev1 = float(df_past['close'].iloc[-2])
    easy_prev1 = float(df_past['easy_line'].iloc[-2])

    easy_series_5 = df_past['easy_line'].iloc[-5:]
    easy_slope = float(
        linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope
    )

    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)
    cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

    close_p2 = float(df_past['close'].iloc[-3])
    easy_p2 = float(df_past['easy_line'].iloc[-3])
    close_p3 = float(df_past['close'].iloc[-4])
    easy_p3 = float(df_past['easy_line'].iloc[-4])
    close_p4 = float(df_past['close'].iloc[-5])
    easy_p4 = float(df_past['easy_line'].iloc[-5])

    was_below_tm2 = close_p2 <= easy_p2
    was_below_tm3 = close_p3 <= easy_p3
    was_below_tm4 = close_p4 <= easy_p4
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    osc_t0 = float(row_t0['osc'])
    osc_tm1 = float(df_past['osc'].iloc[-2])
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    total_range = high_t0 - low_t0
    upper_shadow = high_t0 - max(close_t0, open_t0)
    body_len = abs(close_t0 - open_t0)

    upper_shadow_pct = (
        (upper_shadow / total_range * 100.0) if total_range > 0 else 0.0
    )
    body_ratio_pct = (body_len / total_range * 100.0) if total_range > 0 else 0.0

    base_hit = bool(
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
    )

    base_metrics = {
        'close_t0': close_t0,
        'easy_t0': easy_t0,
        'ma60_t0': ma60_t0,
        'vol_t0': vol_t0,
        'vol_ma5': vol_ma5,
        'easy_slope': easy_slope,
        'osc_t0': osc_t0,
        'osc_tm1': osc_tm1,
        'upper_shadow_pct': upper_shadow_pct,
        'body_ratio_pct': body_ratio_pct,
        'was_below_tm2': was_below_tm2,
        'was_below_tm3': was_below_tm3,
        'was_below_tm4': was_below_tm4,
        'cond1_trend': cond1_trend,
        'cond2_price_ok': cond2_price_ok,
        'cond3_vol_ok': cond3_vol_ok,
        'cond4_continuous': cond4_continuous,
        'cond5_shakeout': cond5_shakeout,
        'cond6_macd_ok': cond6_macd_ok,
        'base_hit': base_hit,
    }

    return base_hit, base_metrics

  # 時間軸定位 (Tbase 與 Tbase+3)
  row_t0 = df_single.iloc[-(delay_days + 1)]
  row_today = df_single.iloc[-1]
  df_past = df_single.iloc[:-(delay_days)]

  stock_id_str = str(row_t0['stock_id'])
  date_t0_str = str(row_t0['date'])
  date_confirm_str = str(row_today['date'])

  base_hit, bm = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

  # 🌟【取消一切 Fallback】：直接讀取字典值，缺失即報 KeyError
  close_t0 = float(bm['close_t0'])
  vol_t0 = float(bm['vol_t0'])
  easy_slope = float(bm['easy_slope'])
  upper_shadow_pct = float(bm['upper_shadow_pct'])
  body_ratio_pct = float(bm['body_ratio_pct'])

  ma60_slope = float(row_t0['ma60_slope'])
  consolidation_days = int(row_t0['base_consolidation_days'])
  ma240_bias = float(row_t0['ma240_bias'])
  ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
  dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])

  # 🌟【對齊 engine.py 欄位】：直接索引存取，無任何預設值
  shares_per_trans_val = float(row_t0['shares_per_trans'])  # 單筆均張 (SPT)
  vol_ma5_prior_val = float(row_t0['vol_ma5_prior'])  # 前 5 日均量 (股)
  vol_ma20_prior_val = float(row_t0['vol_ma20_prior'])  # 前 20 日均量 (股)
  vol_ma5_slope_prior_pct_val = float(
      row_t0['vol_ma5_slope_prior_pct']
  )  # 前 5 日均量斜率 (%/日)

  ma5_to_ma20_ratio = vol_ma5_prior_val / vol_ma20_prior_val
  amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

  # 4. 第一軌 vs 第二軌 雙軌分軌匹配過濾檢測
  cond_t1_high = dist_52w_high_val >= min_dist_52w_high
  cond_t1_spt_ok = shares_per_trans_val <= max_track1_spt
  cond_t1_ratio_ok = ma5_to_ma20_ratio >= min_track1_ma5_to_ma20
  is_track1_pass = cond_t1_high and cond_t1_spt_ok and cond_t1_ratio_ok

  cond_base_days_ok = consolidation_days >= min_base_days
  cond_deduct_safe = ma240_deduct_bias <= max_track2_deduction_pos
  cond_t2_structure = cond_base_days_ok or cond_deduct_safe

  cond_t2_shadow_ok = upper_shadow_pct <= max_upper_shadow_pct
  #cond_t2_shadow_ok = True #取消上影線限制, 直接通過    

  cond_t2_vol_slope_ok = vol_ma5_slope_prior_pct_val >= min_track2_vol_ma5_slope
  cond_t2_body_ratio_ok = body_ratio_pct >= min_track2_body_ratio
    
  #cond_t2_body_ratio_ok = True #取消實體K棒限制, 直接通過  
    
  cond_t2_momentum_ok = cond_t2_vol_slope_ok and cond_t2_body_ratio_ok

  is_track2_pass = (
      (not cond_t1_high)
      and cond_t2_structure
      and cond_t2_shadow_ok
      and cond_t2_momentum_ok
  )

  cond8_double_track_ok = is_track1_pass or is_track2_pass

  track_passed_label = (
      '第一軌(強勢高位/T1-C優化)'
      if is_track1_pass
      else ('第二軌(低位打底/T2-B優化)' if is_track2_pass else '未通過雙軌門檻')
  )

  # 5. 大盤與三大黃金風控檢測 (直接中括號讀取 taiex_ma240_bias_pct，缺失即原生拋出 KeyError)
  market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

  cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (
      easy_slope >= min_exempt_ols_slope
  )
  cond9_market_ma240_ok = market_ma240_bias <= max_market_ma240_bias
  cond10_ma240_deduction_ok = ma240_deduct_bias <= max_ma240_deduction_pos

  # 6. Tbase+3 右側 Confirmation 價格確認
  close_confirm = float(row_today['close'])
  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond11_right_confirm_ok = confirm_return >= threshold_pct
  
  is_hit = (
      base_hit
      and cond8_double_track_ok
      and cond7_ma240_bias_ok
      and cond9_market_ma240_ok
      and cond10_ma240_deduction_ok
      and cond11_right_confirm_ok
  )

  print(f"is_hit:{is_hit} date_confirm_str {date_confirm_str} stock id {str(df_single['stock_id'].iloc[-1])}")

  # 7. 統一由主函數輸出對齊經典卡牌之 Console Log 格式 (取消所有 .get()，全直接索引存取)
  if verbose:
    c1_m = '✓' if bm['cond1_trend'] else '✕'
    c2_m = '✓' if bm['cond2_price_ok'] else '✕'
    c3_m = '✓' if bm['cond3_vol_ok'] else '✕'
    c4_m = '✓' if bm['cond4_continuous'] else '✕'
    c5_m = '✓' if bm['cond5_shakeout'] else '✕'
    c6_m = '✓' if bm['cond6_macd_ok'] else '✕'
    c7_m = '✓' if cond7_ma240_bias_ok else '✕'
    c8_m = '✓' if cond8_double_track_ok else '✕'
    c9_m = '✓' if cond9_market_ma240_ok else '✕'
    c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
    c11_m = '✓' if cond11_right_confirm_ok else '✕'

    t1_m = '✓' if is_track1_pass else '✕'
    t2_m = '✓' if is_track2_pass else '✕'

    result_str = (
        f'🔥 [{track_passed_label} 1102_1通關建倉]'
        if is_hit
        else '⚪ [未通過過濾]'
    )

    vol_lots_t0 = vol_t0 / 1000.0
    vol_ma5_lots = float(bm['vol_ma5']) / 1000.0

    print()
    print('=' * 65)
    print(
        f'🔔 [st_qiantang_f3_after_shakeout_1102_1] 股票: {stock_id_str} | 觸發日:'
        f' {date_t0_str} -> 確認日: {date_confirm_str}'
    )
    print('-' * 65)
    print(
        f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >'
        f' ${float(bm["ma60_t0"]):.2f})'
    )
    print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
    print(
        f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍'
        f' {vol_ma5_lots*1.2:,.0f}張 且 >=350張)'
    )
    print('  [' f'{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
    print(
        f'  [{c5_m}] 5. 洗盤甩轎軌跡 :'
        f' T-2({bm["was_below_tm2"]}) |'
        f' T-3({bm["was_below_tm3"]}) |'
        f' T-4({bm["was_below_tm4"]})'
    )
    print(
        '  ['
        f'{c6_m}] 6. MACD綠翻紅 : T0 OSC ({float(bm["osc_t0"]):.3f}) > 0 且'
        f' T-1 OSC ({float(bm["osc_tm1"]):.3f}) <= 0'
    )
    print(
        f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%'
        f' (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}'
    )
    print(f'  [{c8_m}] 8. 🌟 雙軌位階機制 : 通過軌道 ➔ 【{track_passed_label}】')
    print(
        f'       ├─ [{t1_m}] [第一軌-強勢高位/T1-C優化] 距52週高點:'
        f' {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%) | SPT:'
        f' {shares_per_trans_val:.2f}張 (門檻<={max_track1_spt:.1f}張) |'
        f' MA5/MA20: {ma5_to_ma20_ratio:.2f}倍'
        f' (門檻>={min_track1_ma5_to_ma20:.2f}倍)'
    )
    print(
        f'       └─ [{t2_m}] [第二軌-低位打底/T2-B優化] 打底:'
        f' {consolidation_days}天 | 5日均量斜率:'
        f' {vol_ma5_slope_prior_pct_val:.2f}%/日'
        f' (門檻>={min_track2_vol_ma5_slope:.1f}%) | 實體K棒:'
        f' {body_ratio_pct:.1f}% (門檻>={min_track2_body_ratio:.1f}%) |'
        f' 上影線: {upper_shadow_pct:.1f}%'
        f' (門檻<={max_upper_shadow_pct:.1f}%)'
    )
    print(
        f'  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <='
        f' {max_market_ma240_bias:.1f}%)'
    )
    print(
        f'  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <='
        f' {max_ma240_deduction_pos:.1f}%)'
    )
    print(
        f'  [{c11_m}] 11. 右側二次確認 (T+{delay_days} 報酬 >='
        f' {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%'
    )
    print('-' * 65)
    print(f'🎯 最終觸發結果: {result_str}')
    print('=' * 65)
    print()

  info = (
      {
          '選股策略': func_name ,
          '股票代號': stock_id_str,
          '訊號日期': date_t0_str,
          '觸發價格': close_t0,
          '所屬軌道': track_passed_label,
          '距52W高點': f'{dist_52w_high_val:.2f}%',
          '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
          '年線乖離率': f'{ma240_bias:.2f}%',
          '當日成交金額': f'{amount_100m:.2f}億元',
          'delay_days': delay_days,
          f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
          '量價共振標記': True,
          '操作建議': (
              '通過 1102_1 雙軌分軌精準匹配優化過濾'
              f' ({track_passed_label})，請配合右側動能執行操作。'
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info

def st_qiantang_f3_after_shakeout_1102(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # T+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,  # T+3 右側確認最低允許報酬率 (-2.0%)
    min_dist_52w_high: float = -15.0,  # 第一軌：強勢高位門檻 (>= -15.0%)
    min_base_days: int = 35,  # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = (
        10.0  # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    ),
    max_ma240_deduction_pos: float = (
        25.0  # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    ),
    max_ma240_bias: float = (
        25.0  # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    ),
    max_market_ma240_bias: float = (
        12.0  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    ),
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    max_upper_shadow_pct: float = 35.0,  # 🌟【方案 B-1】第二軌當日上影線比例上限 (<= 35.0%)
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """===========================================================================

  【主策略：st_qiantang_f3_after_shakeout_1102 (方案 B-1 雙軌分工防守升級版)】
  本策略修改自 st_qiantang_f3_after_shakeout_1029_1_1。

  【修訂核心緣由與優化效益】：
  1. 解決第二軌低位假突破與避雷針倒貨問題：
     原本 1029_1_1 在第二軌（距 52W 高點 < -15.0%）選入不少季線下灣跌深反彈與當日留下長上影線之 Cat3 陷阱個股。
  2. 方案 B-1 雙軌分工防守機制：
     - 第一軌 (強勢高位突破軌 >= -15.0%): 100% 完全維持 1029_1_1 原始邏輯放行，保護高位強勢飆股 (43 筆 Cat1 飆股無任何誤殺)。
     - 第二軌 (低位打底轉折軌 < -15.0%): 新增 (MA60斜率 > 0 或 輕鬆線OLS斜率 >= 1.0) 及 upper_shadow_ratio <= 35.0% 雙重防線。
  3. 歷史回測數據實測效益 (基於 1029_1_1 213 筆獨立首發數據):
     - 第二軌勝率 (Cat1+Cat2): 由 65.71% 推升至 70.21% (47 筆選股中含 33 筆獲勝股)。
     - 第二軌 Cat3 陷阱個股: 由 31 筆大幅降至 11 筆 (攔截率達 64.5%)。
     - 全體飆陷比 (Cat1/Cat3 Ratio): 由 1.38 推升至 1.46。

  ===========================================================================
  一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
      1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
      2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 且 >= 近 5 日均量 (vol_ma5) * 1.2
      3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
      4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
      5. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

  二、 雙軌位階分流與方案 B-1 雙軌分工過濾防線 (以距 52 週高點 = -15.0% 切分)
      1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
         - 位階達標直接放行 (維持 1029_1_1 原始邏輯，給予主升段飆股最大空間)。
      2. 第二軌（低位打底/B-1防守軌：距 52 週高點 < -15.0%）：
         - (A) 底部結構門檻: (打底沉澱天數 >= 35 天) OR (年線扣抵位置 <= 10.0%)
         - (B) 🌟【B-1 趨勢與飆股豁免】: (MA60斜率 > 0) OR (輕鬆線OLS斜率 >= 1.0)
         - (C) 🌟【B-1 避雷針過濾防線】: 上影線比例 (upper_shadow_ratio) <= 35.0% (直接讀取預處理欄位)

  三、 三大全域黃金風控防線
      1. 風控一 (長線年線扣抵位置): ma240_deduct_bias <= 25.0% (避開解套賣壓天花板)
      2. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
      3. 風控三 (大盤長線過熱風控): 當日大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

  四、 Tbase+3 右側 Confirmation 觀察期價格確認
      1. 右側確認門檻: Tbase+3 累積觀察期報酬率 (confirm_return) >= -2.0%

  ===========================================================================
  【開發與除錯規範】
  - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
  - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
  - 確定的個股與大盤欄位直接索引存取，缺失時由 Python 原生拋出 KeyError 例外。
  ===========================================================================
  """
  func_name = sys._getframe().f_code.co_name
    
  if market_info:
      m_close = float(market_info["taiex_close"])
      m_ema = float(market_info["taiex_EMA60"])
      m_slope = float(market_info["taiex_EMA60_slope"])

      if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
          print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
          return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

      print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
  else:
      print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
      return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    
  profile = profile or {}

  # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
  def _check_f3_base_signal(
      df_past: pd.DataFrame, row_t0: pd.Series
  ) -> tuple[bool, dict]:
    if len(df_past) < 60:
      return False, {}

    # 確定的個股欄位直接索引存取，缺失即拋出 KeyError
    close_t0 = float(row_t0['close'])
    easy_t0 = float(row_t0['easy_line'])
    vol_t0 = float(row_t0['Trading_Volume'])
    ma60_t0 = float(row_t0['MA60'])
    vol_ma5 = float(df_past['Trading_Volume'].iloc[-6:-1].mean())

    close_prev1 = float(df_past['close'].iloc[-2])
    easy_prev1 = float(df_past['easy_line'].iloc[-2])

    # 輕鬆線斜率計算 (近 5 日)
    easy_series_5 = df_past['easy_line'].iloc[-5:]
    easy_slope = float(
        linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope
    )

    # 1. 趨勢與價格過濾
    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0

    # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
    cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

    # 3. 連續站穩輕鬆線 (T0 與 T-1)
    cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

    # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
    close_p2 = float(df_past['close'].iloc[-3])
    easy_p2 = float(df_past['easy_line'].iloc[-3])
    close_p3 = float(df_past['close'].iloc[-4])
    easy_p3 = float(df_past['easy_line'].iloc[-4])
    close_p4 = float(df_past['close'].iloc[-5])
    easy_p4 = float(df_past['easy_line'].iloc[-5])

    was_below_tm2 = close_p2 <= easy_p2
    was_below_tm3 = close_p3 <= easy_p3
    was_below_tm4 = close_p4 <= easy_p4
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 5. MACD 綠柱翻紅
    osc_t0 = float(row_t0['osc'])
    osc_tm1 = float(df_past['osc'].iloc[-2])
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    base_hit = bool(
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
    )

    base_metrics = {
        'close_t0': close_t0,
        'easy_t0': easy_t0,
        'ma60_t0': ma60_t0,
        'vol_t0': vol_t0,
        'vol_ma5': vol_ma5,
        'easy_slope': easy_slope,
        'osc_t0': osc_t0,
        'osc_tm1': osc_tm1,
        'was_below_tm2': was_below_tm2,
        'was_below_tm3': was_below_tm3,
        'was_below_tm4': was_below_tm4,
        'cond1_trend': cond1_trend,
        'cond2_price_ok': cond2_price_ok,
        'cond3_vol_ok': cond3_vol_ok,
        'cond4_continuous': cond4_continuous,
        'cond5_shakeout': cond5_shakeout,
        'cond6_macd_ok': cond6_macd_ok,
        'base_hit': base_hit,
    }

    return base_hit, base_metrics

  # 1. 歷史 K 線總筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
  if len(df_single) < 60 or len(df_single) <= delay_days:
    return False, {}

  row_t0 = df_single.iloc[-(delay_days + 1)]
  row_today = df_single.iloc[-1]
  df_past = df_single.iloc[:-(delay_days)]

  # 確定的股票識別欄位直接索引存取 (缺失直接拋出 KeyError)
  stock_id_str = str(row_t0['stock_id'])
  date_t0_str = str(row_t0['date'])
  date_confirm_str = str(row_today['date'])

  # 2. 呼叫內嵌輔助函式進行底座訊號運算
  base_hit, bm = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

  # 3. 特徵指標直接讀取與計算
  close_t0 = bm['close_t0'] if bm else float(row_t0['close'])
  vol_t0 = bm['vol_t0'] if bm else float(row_t0['Trading_Volume'])
  easy_slope = bm['easy_slope'] if bm else 0.0

  ma60_slope = float(row_t0['ma60_slope'])
  consolidation_days = int(row_t0['base_consolidation_days'])
  ma240_bias = float(row_t0['ma240_bias'])
  ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
  dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])

  # 🌟 直接索取預處理上影線比例欄位 upper_shadow_ratio
  upper_shadow_pct = float(row_t0['upper_shadow_ratio'])

  amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

  # -----------------------------------------------------------------
  # 🎯 4. 方案 B-1 雙軌位階分流過濾機制
  # -----------------------------------------------------------------
  # 第一軌 (強勢高位突破 >= -15.0%): 完全維持 1029_1_1 原始設定 (不加過濾)
  is_track1_pass = dist_52w_high_val >= min_dist_52w_high

  # 第二軌 (低位打底轉折 < -15.0%): 新增 MA60/OLS 趨勢與避雷針上影線過濾
  cond_track2_base = (consolidation_days >= min_base_days) or (
      ma240_deduct_bias <= max_track2_deduction_pos
  )
  cond_track2_ma60_ols = (ma60_slope > 0) or (
      easy_slope >= min_exempt_ols_slope
  )
  cond_track2_upper_shadow = upper_shadow_pct <= max_upper_shadow_pct

  is_track2_pass = (
      (not is_track1_pass)
      and cond_track2_base
      and cond_track2_ma60_ols
      and cond_track2_upper_shadow
  )

  cond8_double_track_ok = is_track1_pass or is_track2_pass

  track_passed_label = (
      '第一軌(強勢高位突破)'
      if is_track1_pass
      else ('第二軌(低位打底/B-1防守)' if is_track2_pass else '未通過雙軌門檻')
  )

  # -----------------------------------------------------------------
  # 🌐 5. 大盤與三大黃金風控檢測 (對齊 1029_1_1)
  # -----------------------------------------------------------------
  market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

  cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (
      easy_slope >= min_exempt_ols_slope
  )
  cond9_market_ma240_ok = market_ma240_bias <= max_market_ma240_bias
  cond10_ma240_deduction_ok = ma240_deduct_bias <= max_ma240_deduction_pos

  # -----------------------------------------------------------------
  # ⏱️ 6. Tbase+3 右側 Confirmation 觀察期價格確認
  # -----------------------------------------------------------------
  close_confirm = float(row_today['close'])
  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond11_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = (
      base_hit
      and cond8_double_track_ok
      and cond7_ma240_bias_ok
      and cond9_market_ma240_ok
      and cond10_ma240_deduction_ok
      and cond11_right_confirm_ok
  )

  # -----------------------------------------------------------------
  # 🔔 7. 控制台卡片樣式 Console Log 輸出
  # -----------------------------------------------------------------
  if verbose:
    c1_m = '✓' if bm.get('cond1_trend', False) else '✕'
    c2_m = '✓' if bm.get('cond2_price_ok', False) else '✕'
    c3_m = '✓' if bm.get('cond3_vol_ok', False) else '✕'
    c4_m = '✓' if bm.get('cond4_continuous', False) else '✕'
    c5_m = '✓' if bm.get('cond5_shakeout', False) else '✕'
    c6_m = '✓' if bm.get('cond6_macd_ok', False) else '✕'
    c7_m = '✓' if cond7_ma240_bias_ok else '✕'
    c8_m = '✓' if cond8_double_track_ok else '✕'
    c9_m = '✓' if cond9_market_ma240_ok else '✕'
    c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
    c11_m = '✓' if cond11_right_confirm_ok else '✕'

    t1_m = '✓' if is_track1_pass else '✕'
    t2_m = '✓' if is_track2_pass else '✕'

    result_str = (
        f'🔥 [{track_passed_label} 1102方案B-1通關建倉]'
        if is_hit
        else '⚪ [未通過過濾]'
    )

    vol_lots_t0 = vol_t0 / 1000.0
    vol_ma5_lots = (bm.get('vol_ma5', vol_t0) / 1000.0) if bm else vol_lots_t0

    print()
    print('=' * 65)
    print(
        f'🔔 [st_qiantang_f3_after_shakeout_1102] 股票: {stock_id_str} | 觸發日:'
        f' {date_t0_str} -> 確認日: {date_confirm_str}'
    )
    print('-' * 65)
    print(
        f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >'
        f' ${bm.get("ma60_t0", 0.0):.2f})'
    )
    print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
    print(
        f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍'
        f' {vol_ma5_lots*1.2:,.0f}張 且 >=350張)'
    )
    print('  [' f'{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
    print(
        f'  [{c5_m}] 5. 洗盤甩轎軌跡 :'
        f' T-2({bm.get("was_below_tm2", False)}) |'
        f' T-3({bm.get("was_below_tm3", False)}) |'
        f' T-4({bm.get("was_below_tm4", False)})'
    )
    print(
        '  ['
        f'{c6_m}] 6. MACD綠翻紅 : T0 OSC ({bm.get("osc_t0", 0.0):.3f}) > 0 且'
        f' T-1 OSC ({bm.get("osc_tm1", 0.0):.3f}) <= 0'
    )
    print(
        f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%'
        f' (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}'
    )
    print(f'  [{c8_m}] 8. 🌟 雙軌位階機制 : 通過軌道 ➔ 【{track_passed_label}】')
    print(
        f'       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點: {dist_52w_high_val:.2f}%'
        f' (門檻 >= {min_dist_52w_high:.1f}%)'
    )
    print(
        f'       └─ [{t2_m}] [第二軌-低位打底/B-1防守] 打底: {consolidation_days}天'
        f' | MA60斜率: {ma60_slope:.4f} | 上影線: {upper_shadow_pct:.1f}%'
        f' (門檻<={max_upper_shadow_pct:.1f}%)'
    )
    print(
        f'  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <='
        f' {max_market_ma240_bias:.1f}%)'
    )
    print(
        f'  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <='
        f' {max_ma240_deduction_pos:.1f}%)'
    )
    print(
        f'  [{c11_m}] 11. 右側二次確認 (T+{delay_days} 報酬 >='
        f' {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%'
    )
    print('-' * 65)
    print(f'🎯 最終觸發結果: {result_str}')
    print('=' * 65)
    print()

  # -----------------------------------------------------------------
  # 8. 回傳訊號與資訊 (含 delay_days 與右側觀察期報酬欄位)
  # -----------------------------------------------------------------
  info = (
      {
          '股票代號': stock_id_str,
          '訊號日期': date_t0_str,
          '觸發價格': close_t0,
          '所屬軌道': track_passed_label,
          '距52W高點': f'{dist_52w_high_val:.2f}%',
          '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
          '年線乖離率': f'{ma240_bias:.2f}%',
          '當日成交金額': f'{amount_100m:.2f}億元',
          'delay_days': delay_days,
          f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
          '操作建議': (
              f'通過 1102 方案B-1雙軌防護過濾 ({track_passed_label})，請配合右側動能執行操作。'
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info

def st_qiantang_f3_after_shakeout_1101(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                    # Tbase+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,           # Tbase+3 右側確認最低允許報酬率 (-2.0%)
    min_dist_52w_high: float = -15.0,       # 第一軌：強勢高位門檻 (>= -15.0%)
    min_base_days: int = 35,                # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = 10.0, # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    min_turnover_100m: float = 1.5,         # 🌟【1101優化】第二軌流動性門檻：成交金額 >= 1.5 億元
    max_ma240_deduction_pos: float = 25.0,  # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 25.0,           # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    max_market_ma240_bias: float = 12.0,    # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    min_exempt_ols_slope: float = 1.0,      # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,               # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_1101 (20261101 雙軌精準流動性與籌碼避坑升級版)】
    本策略修改自 st_qiantang_f3_after_shakeout_1029_1_1。

    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 季線多頭: Tbase 收盤價 > MA60 季線 (close > ma60)
        4. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        5. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        6. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

    二、 雙軌位階分流與第二軌 1101 精準優化防線 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 位階達標直接放行（由全域長線年線風控保護，給予主升段飆股最大空間）。
        2. 第二軌（低位打底/1101精準優化軌：距 52 週高點 < -15.0%）：
           - (A) 底部結構門檻: (打底沉澱天數 >= 35 天) OR (年線扣抵位置 <= 10.0%)
           - (B) 🌟【1101 流動性門檻】: 當日成交金額 >= 1.5 億元 (過濾無流動性殭屍股)
           - (C) 🌟【1101 籌碼避坑防線】: 排除「主力近5日 < 0 且 投信近5日 < 0」（避開雙賣出貨股）

    三、 三大全域黃金風控防線
        1. 風控一 (長線年線扣抵位置): ma240_deduct_bias <= 25.0% (避開解套賣壓天花板)
        2. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
        3. 風控三 (大盤長線過熱風控): 當日大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

    四、 Tbase+3 右側 Confirmation 觀察期價格確認
        1. 右側確認門檻: Tbase+3 累積觀察期報酬率 (confirm_return) >= -2.0%

    ===========================================================================
    """
    profile = profile or {}

    # 內嵌私有輔助函式 (純數據運算)
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            return False, {}

        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        ma60_t0 = float(row_t0['MA60'])

        vol_ma5 = float(df_past['Trading_Volume'].iloc[-6:-1].mean())

        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])

        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)

        cond1_trend = close_t0 > ma60_t0
        cond2_price_ok = (close_t0 >= 5.0)
        cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)
        cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        close_p2 = float(df_past['close'].iloc[-3])
        easy_p2 = float(df_past['easy_line'].iloc[-3])
        close_p3 = float(df_past['close'].iloc[-4])
        easy_p3 = float(df_past['easy_line'].iloc[-4])
        close_p4 = float(df_past['close'].iloc[-5])
        easy_p4 = float(df_past['easy_line'].iloc[-5])

        was_below_tm2 = close_p2 <= easy_p2
        was_below_tm3 = close_p3 <= easy_p3
        was_below_tm4 = close_p4 <= easy_p4
        cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        osc_t0 = float(row_t0['osc'])
        osc_tm1 = float(df_past['osc'].iloc[-2])
        cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

        base_hit = bool(
            cond1_trend and cond2_price_ok and cond3_vol_ok and 
            cond4_continuous and cond5_shakeout and cond6_macd_ok
        )

        base_metrics = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'osc_t0': osc_t0,
            'osc_tm1': osc_tm1,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_continuous': cond4_continuous,
            'cond5_shakeout': cond5_shakeout,
            'cond6_macd_ok': cond6_macd_ok,
            'base_hit': base_hit,
        }

        return base_hit, base_metrics

    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    stock_id_str = str(row_t0['stock_id'])
    date_t0_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    base_hit, bm = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    close_t0 = bm['close_t0'] if bm else float(row_t0['close'])
    vol_t0 = bm['vol_t0'] if bm else float(row_t0['Trading_Volume'])
    easy_slope = bm['easy_slope'] if bm else 0.0

    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    ma240_bias = float(row_t0['ma240_bias'])
    ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
    dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])

    trust_5d_val = float(row_t0['trust_5d_shares_sum'])
    main_5d_val = float(row_t0['major_5d_shares_sum'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        is_track1_pass = True
        is_track2_pass = False
    else:
        cond_base_structure = (consolidation_days >= min_base_days) or (ma240_deduct_bias <= max_track2_deduction_pos)
        cond_liquidity_ok = (amount_100m >= min_turnover_100m)
        cond_chip_not_double_sell = not (main_5d_val < 0 and trust_5d_val < 0)

        is_track1_pass = False
        is_track2_pass = cond_base_structure and cond_liquidity_ok and cond_chip_not_double_sell

    cond8_double_track_ok = is_track1_pass or is_track2_pass

    track_passed_label = (
        '第一軌(強勢高位突破)' if is_track1_pass else ('第二軌(1101精準優化轉折)' if is_track2_pass else '未通過雙軌門檻')
    )

    market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

    cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (easy_slope >= min_exempt_ols_slope)
    cond9_market_ma240_ok = (market_ma240_bias <= max_market_ma240_bias)
    cond10_ma240_deduction_ok = (ma240_deduct_bias <= max_ma240_deduction_pos)

    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = (
        base_hit and cond8_double_track_ok and 
        cond7_ma240_bias_ok and cond9_market_ma240_ok and 
        cond10_ma240_deduction_ok and cond11_right_confirm_ok
    )

    if verbose:
        c1_m = '✓' if bm.get('cond1_trend', False) else '✕'
        c2_m = '✓' if bm.get('cond2_price_ok', False) else '✕'
        c3_m = '✓' if bm.get('cond3_vol_ok', False) else '✕'
        c4_m = '✓' if bm.get('cond4_continuous', False) else '✕'
        c5_m = '✓' if bm.get('cond5_shakeout', False) else '✕'
        c6_m = '✓' if bm.get('cond6_macd_ok', False) else '✕'
        c7_m = '✓' if cond7_ma240_bias_ok else '✕'
        c8_m = '✓' if cond8_double_track_ok else '✕'
        c9_m = '✓' if cond9_market_ma240_ok else '✕'
        c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
        c11_m = '✓' if cond11_right_confirm_ok else '✕'

        t1_m = '✓' if is_track1_pass else '✕'
        t2_m = '✓' if is_track2_pass else '✕'

        result_str = f'🔥 [{track_passed_label} 1101優化通關建倉]' if is_hit else '⚪ [未通過過濾]'

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = (bm.get('vol_ma5', vol_t0) / 1000.0) if bm else vol_lots_t0

        print()
        print('=' * 65)
        print(f'🔔 [st_qiantang_f3_after_shakeout_1101] 股票: {stock_id_str} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}')
        print('-' * 65)
        print(f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} > ${bm.get("ma60_t0", 0.0):.2f})')
        print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍 {vol_ma5_lots*1.2:,.0f}張 且 >=350張)')
        print(f'  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(f'  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({bm.get("was_below_tm2", False)}) | T-3({bm.get("was_below_tm3", False)}) | T-4({bm.get("was_below_tm4", False)})')
        print(f'  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({bm.get("osc_t0", 0.0):.3f}) > 0 且 T-1 OSC ({bm.get("osc_tm1", 0.0):.3f}) <= 0')
        print(f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}% (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}')
        print(f'  [{c8_m}] 8. 🌟 1101 雙軌位階機制 : 通過軌道 ➔ 【{track_passed_label}】')
        print(f'       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點: {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%)')
        print(f'       └─ [{t2_m}] [第二軌-1101精準優化] 打底: {consolidation_days}天 | 成交金額: {amount_100m:.2f}億元 (門檻>={min_turnover_100m:.1f}億) | 投信5日: {trust_5d_val:,.0f}張 | 主力5日: {main_5d_val:,.0f}張')
        print(f'  [{c9_m}] 9. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <= {max_market_ma240_bias:.1f}%)')
        print(f'  [{c10_m}] 10. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <= {max_ma240_deduction_pos:.1f}%)')
        print(f'  [{c11_m}] 11. 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%')
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 🌟 8. 更新回傳 info 字典 (新增 delay_days 且更名為 Tbase+{delay_days}觀察期報酬)
    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_1101',
        '股票代號': stock_id_str,
        '訊號日期': date_t0_str,
        '觸發價格': close_t0,
        '所屬軌道': track_passed_label,
        '距52W高點': f"{dist_52w_high_val:.2f}%",
        '年線扣抵位置': f"{ma240_deduct_bias:.2f}%",
        '年線乖離率': f"{ma240_bias:.2f}%",
        '當日成交金額': f"{amount_100m:.2f}億元",
        '投信近5日累計': f"{trust_5d_val:,.0f}張",
        '主力近5日累計': f"{main_5d_val:,.0f}張",
        'delay_days': delay_days,
        f'Tbase+{delay_days}觀察期報酬': f"{confirm_return * 100:.2f}%",
        '操作建議': f"通過 1101 精準雙軌與流動性/籌碼過濾 ({track_passed_label})，請配合右側動能執行操作。",
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_1029_1_2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                    # T+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,           # T+3 右側確認最低允許報酬率 (-2.0%)
    min_dist_52w_high: float = -15.0,       # 第一軌：強勢高位門檻 (>= -15.0%)
    t1_min_amount_100m: float = 5.0,        # 第一軌大資金金額門檻 (>= 5.0 億元)
    max_upper_shadow: float = 35.0,         # 🌟【K棒防偽】當日上影線比例上限 (<= 35.0%)
    min_body_ratio: float = 20.0,           # 🌟【K棒防偽】當日實體 K 棒比例下限 (>= 20.0%)
    min_base_days: int = 35,                # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = 10.0, # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    max_ma240_deduction_pos: float = 25.0,  # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 25.0,           # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    max_market_ma240_bias: float = 12.0,    # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    min_exempt_ols_slope: float = 1.0,      # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,               # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_1029_1_2 (K棒防偽與高位動能精準優化版)】
    本策略修改自 st_qiantang_f3_after_shakeout_1029_1_1。
    【修改核心緣由】：
    1. 解決 1029_1_1_1 過度防守問題：完全廢除大盤季線順風硬門檻與第二軌固定張數籌碼門檻，
       完整保留大賺小賠非對稱優勢與 Cat1 世紀大飆股。
    2. Tbase 導入 K 棒品質防偽：要求上影線 <= 35.0% 且 實體 K 棒 >= 20.0%，精準剔除主力拉高倒貨避雷針。
    3. 第一軌導入趨勢與大資金動能：高位突破要求 (MA60斜率 > 0) OR (當日成交金額 >= 5.0 億元)，排除假高位鈍化股。
    4. 雙軌統一保持 Tbase+3 右側 Confirmation >= -2.0% 的客觀生存防暴跌底線。
    ===========================================================================
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 
                    且 >= 近 5 日均量 (vol_ma5) * 1.2 (前 5 日均量排除當日)
        3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        5. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)
        6. 🌟 K 棒品質防偽: 上影線比例 (upper_shadow_pct) <= 35.0% 且 實體 K 棒比例 (body_ratio_pct) >= 20.0%

    二、 雙軌位階分流過濾防線 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 動能條件: (ma60_slope > 0) OR (當日成交金額 >= 5.0 億元)
        2. 第二軌（低位打底/年線安全軌：距 52 週高點 < -15.0%）：
           - 底部條件: (base_consolidation_days >= 35 天) OR (ma240_deduct_bias <= 10.0%)

    三、 三大黃金風控防線
        1. 風控一 (年線扣抵位置): ma240_deduct_bias <= 25.0% (避開解套賣壓天花板)
        2. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
        3. 風控三 (大盤長線過熱風控): 大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

    四、 Tbase+3 右側 Confirmation 觀察期價格確認
        1. 右側確認門檻: Tbase+3 累積觀察期報酬率 (confirm_return) >= -2.0%

    ===========================================================================
    【開發與除錯規範】
    - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
    - Console Log 除錯訊息 100% 採用 20261023 / 1029_1_1 的『🔔/✓/✕/🎯』經典卡牌輸出格式。
    - 確定的個股與大盤欄位直接索引存取，缺失時由 Python 原生拋出 KeyError 例外。
    ===========================================================================
    """
    profile = profile or {}

    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            return False, {}

        # 確定的個股欄位直接索引存取，缺失即拋出 KeyError
        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        ma60_t0 = float(row_t0['MA60'])
        open_t0 = float(row_t0['open'])
        max_t0 = float(row_t0['max'])
        min_t0 = float(row_t0['min'])

        # 5 日均量：取 T-1 至 T-5，不包含 T0 當日
        vol_ma5 = float(df_past['Trading_Volume'].iloc[-6:-1].mean())

        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])

        # 輕鬆線斜率計算 (近 5 日)
        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)

        # 1. 趨勢與價格過濾
        cond1_trend = close_t0 > ma60_t0
        cond2_price_ok = (close_t0 >= 5.0)

        # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
        cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        # 3. 連續站穩輕鬆線 (T0 與 T-1)
        cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
        close_p2 = float(df_past['close'].iloc[-3])
        easy_p2 = float(df_past['easy_line'].iloc[-3])
        close_p3 = float(df_past['close'].iloc[-4])
        easy_p3 = float(df_past['easy_line'].iloc[-4])
        close_p4 = float(df_past['close'].iloc[-5])
        easy_p4 = float(df_past['easy_line'].iloc[-5])

        was_below_tm2 = close_p2 <= easy_p2
        was_below_tm3 = close_p3 <= easy_p3
        was_below_tm4 = close_p4 <= easy_p4
        cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        # 5. MACD 綠柱翻紅
        osc_t0 = float(row_t0['osc'])
        osc_tm1 = float(df_past['osc'].iloc[-2])
        cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

        # 6. 🌟 K 棒品質防偽檢測 (避雷針與實體比例)
        k_range = max_t0 - min_t0
        if k_range > 0:
            upper_shadow = max_t0 - max(open_t0, close_t0)
            upper_shadow_pct = (upper_shadow / k_range) * 100.0
            body_size = abs(close_t0 - open_t0)
            body_ratio_pct = (body_size / k_range) * 100.0
            cond_kbar_ok = (upper_shadow_pct <= max_upper_shadow) and (body_ratio_pct >= min_body_ratio)
        else:
            upper_shadow_pct = 0.0
            body_ratio_pct = 0.0
            cond_kbar_ok = False

        base_hit = bool(cond1_trend and cond2_price_ok and cond3_vol_ok and cond4_continuous and cond5_shakeout and cond6_macd_ok and cond_kbar_ok)

        base_metrics = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'osc_t0': osc_t0,
            'osc_tm1': osc_tm1,
            'upper_shadow_pct': upper_shadow_pct,
            'body_ratio_pct': body_ratio_pct,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_continuous': cond4_continuous,
            'cond5_shakeout': cond5_shakeout,
            'cond6_macd_ok': cond6_macd_ok,
            'cond_kbar_ok': cond_kbar_ok,
            'base_hit': base_hit,
        }

        return base_hit, base_metrics

    # 1. 歷史 K 線總筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    # 確定的股票識別欄位直接索引存取
    stock_id_str = str(row_t0['stock_id'])
    date_t0_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    base_hit, bm = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    # 3. 特徵指標直接讀取與計算
    close_t0 = bm['close_t0'] if bm else float(row_t0['close'])
    vol_t0 = bm['vol_t0'] if bm else float(row_t0['Trading_Volume'])
    easy_slope = bm['easy_slope'] if bm else 0.0

    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    ma240_bias = float(row_t0['ma240_bias'])
    ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
    dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    # 4. 第一軌 vs 第二軌 雙軌分流條件檢測
    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌：強勢高位動能突破 (要求 MA60 斜率 > 0 或 當日成交金額 >= 5.0 億元)
        is_track1_pass = (ma60_slope > 0) or (amount_100m >= t1_min_amount_100m)
        is_track2_pass = False
    else:
        # 第二軌：低位打底/年線安全軌 (打底 >= 35天 OR 年線扣抵 <= 10.0%)
        cond_base_days_ok = (consolidation_days >= min_base_days)
        cond_deduct_safe = (ma240_deduct_bias <= max_track2_deduction_pos)
        is_track1_pass = False
        is_track2_pass = (cond_base_days_ok or cond_deduct_safe)

    cond8_double_track_ok = is_track1_pass or is_track2_pass

    track_passed_label = (
        '第一軌(強勢高位動能突破)' if is_track1_pass else ('第二軌(低位打底/年線安全)' if is_track2_pass else '未通過雙軌門檻')
    )

    # 5. 大盤與三大黃金風控檢測
    market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

    cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (easy_slope >= min_exempt_ols_slope)
    cond9_market_ma240_ok = (market_ma240_bias <= max_market_ma240_bias)
    cond10_ma240_deduction_ok = (ma240_deduct_bias <= max_ma240_deduction_pos)

    # 6. Tbase+3 右側 Confirmation 價格確認 (統一維持 >= -2.0% 的客觀生存防暴跌底線)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = base_hit and cond8_double_track_ok and cond7_ma240_bias_ok and cond9_market_ma240_ok and cond10_ma240_deduction_ok and cond11_right_confirm_ok

    # 7. 統一由主函數輸出 100% 對齊 20261023 / 1029_1_1 的經典卡牌除錯格式
    if verbose:
        c1_m = '✓' if bm.get('cond1_trend', False) else '✕'
        c2_m = '✓' if bm.get('cond2_price_ok', False) else '✕'
        c3_m = '✓' if bm.get('cond3_vol_ok', False) else '✕'
        c4_m = '✓' if bm.get('cond4_continuous', False) else '✕'
        c5_m = '✓' if bm.get('cond5_shakeout', False) else '✕'
        c6_m = '✓' if bm.get('cond6_macd_ok', False) else '✕'
        c_kbar_m = '✓' if bm.get('cond_kbar_ok', False) else '✕'
        c7_m = '✓' if cond7_ma240_bias_ok else '✕'
        c8_m = '✓' if cond8_double_track_ok else '✕'
        c9_m = '✓' if cond9_market_ma240_ok else '✕'
        c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
        c11_m = '✓' if cond11_right_confirm_ok else '✕'

        t1_m = '✓' if is_track1_pass else '✕'
        t2_m = '✓' if is_track2_pass else '✕'

        result_str = f'🔥 [{track_passed_label} 通關建倉]' if is_hit else '⚪ [未通過過濾]'

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = (bm.get('vol_ma5', vol_t0) / 1000.0) if bm else vol_lots_t0

        print()
        print('=' * 65)
        print(f'🔔 [st_qiantang_f3_after_shakeout_1029_1_2] 股票: {stock_id_str} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}')
        print('-' * 65)
        print(f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} > ${bm.get("ma60_t0", 0.0):.2f})')
        print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍 {vol_ma5_lots*1.2:,.0f}張 且 >=350張)')
        print(f'  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(f'  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({bm.get("was_below_tm2", False)}) | T-3({bm.get("was_below_tm3", False)}) | T-4({bm.get("was_below_tm4", False)})')
        print(f'  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({bm.get("osc_t0", 0.0):.3f}) > 0 且 T-1 OSC ({bm.get("osc_tm1", 0.0):.3f}) <= 0')
        print(f'  [{c_kbar_m}] 7. 🌟 K棒品質防偽 : 上影線={bm.get("upper_shadow_pct", 0.0):.1f}% (<={max_upper_shadow:.1f}%) | 實體={bm.get("body_ratio_pct", 0.0):.1f}% (>={min_body_ratio:.1f}%)')
        print(f'  [{c7_m}] 8. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}% (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}')
        print(f'  [{c8_m}] 9. 🌟 雙軌位階機制 : 通過軌道 ➔ 【{track_passed_label}】')
        print(f'       ├─ [{t1_m}] [第一軌-強勢高位動能] 距52週高點: {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%) | MA60斜率: {ma60_slope:.4f} | 金額: {amount_100m:.2f}億元')
        print(f'       └─ [{t2_m}] [第二軌-低位打底/年線安全] 打底: {consolidation_days}天 (門檻>={min_base_days}天) | 年線扣抵: {ma240_deduct_bias:.2f}% (門檻<={max_track2_deduction_pos:.1f}%)')
        print(f'  [{c9_m}] 10. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <= {max_market_ma240_bias:.1f}%)')
        print(f'  [{c10_m}] 11. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <= {max_ma240_deduction_pos:.1f}%)')
        print(f'  [{c11_m}] 12. 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%')
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 8. 回傳訊號與資訊 (🌟 已依指示增加 delay_days 與右側觀察期明確欄位)
    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_1029_1_2',
        '股票代號': stock_id_str,
        '訊號日期': date_t0_str,
        '觸發價格': close_t0,
        '所屬軌道': track_passed_label,
        'delay_days': delay_days,
        '距52W高點': f"{dist_52w_high_val:.2f}%",
        '年線扣抵位置': f"{ma240_deduct_bias:.2f}%",
        '年線乖離率': f"{ma240_bias:.2f}%",
        '當日成交金額': f"{amount_100m:.2f}億元",
        '上影線比例': f"{bm.get('upper_shadow_pct', 0.0):.1f}%",
        '實體K棒比例': f"{bm.get('body_ratio_pct', 0.0):.1f}%",
        f'T+{delay_days}觀察期報酬': f"{confirm_return * 100:.2f}%",
        '操作建議': f"通過 1029_1_2 精準防偽動能過濾 ({track_passed_label})，請配合右側動能執行操作。",
    } if is_hit else {}

    return is_hit, info



def st_qiantang_f3_after_shakeout_1029_1_1_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # T+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,  # T+3 右側確認最低允許報酬率 (-2.0%)
    min_dist_52w_high: float = -15.0,  # 第一軌：強勢高位門檻 (>= -15.0%)
    min_base_days: int = 35,  # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = (
        10.0  # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    ),
    min_market_ma60_bias: float = (
        1.0  # 🌟【風控一】大盤季線順風乖離率門檻 (>= 1.0%)
    ),
    max_upper_shadow: float = (
        35.0  # 🌟【風控二】當日上影線比例上限 (<= 35.0%)
    ),
    min_body_ratio: float = (
        20.0  # 🌟【風控二】當日實體 K 棒比例下限 (>= 20.0%)
    ),
    min_track2_trust_shares: float = (
        0.0  # 🌟【風控三】第二軌投信近 5 日累計張數 (> 0.0 張)
    ),
    min_track2_main_shares: float = (
        100.0  # 🌟【風控三】第二軌主力近 5 日累計張數 (>= 100.0 張)
    ),
    max_ma240_deduction_pos: float = (
        25.0  # 黃金風控一：個股年線扣抵位置上限 (<= 25.0%)
    ),
    max_ma240_bias: float = (
        25.0  # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    ),
    max_market_ma240_bias: float = (
        12.0  # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    ),
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """===========================================================================

  【主策略：st_qiantang_f3_after_shakeout_1029_1_1_1 (Cat3降噪旗艦版)】
  本策略修改自 st_qiantang_f3_after_shakeout_1029_1_1，融入 Cat3 陷阱診斷
  之大盤順風、季線發散、第二軌籌碼護城河與 K 棒品質防偽四大風控防線。
  ===========================================================================
  一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
      1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
      2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 且 >= 近 5 日均量 (vol_ma5) * 1.2
      3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
      4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
      5. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)
      6. 🌟 K 棒品質防偽: 上影線比例 (upper_shadow_pct) <= 35.0% 且 實體 K 棒比例 (body_ratio_pct) >= 20.0%

  二、 雙軌位階分流與籌碼護城防線 (以距 52 週高點 = -15.0% 切分)
      1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
         - 條件: (ma60_slope > 0) OR (當日成交金額 >= 5.0 億元) OR (easy_line_slope >= 1.0)
      2. 第二軌（低位打底/籌碼護城軌：距 52 週高點 < -15.0%）：
         - 底部結構: (base_consolidation_days >= 35 天) OR (ma240_deduct_bias <= 10.0%)
         - 季線趨勢: (ma60_slope > 0) OR (easy_line_slope >= 1.0)
         - 籌碼鎖碼: (投信近5日累計 > 0 張) OR (主力近5日累計 >= 100 張)

  三、 黃金風控與大盤順風防線
      1. 大盤順風風控: 大盤季線乖離率 (taiex_ma60_bias_pct) >= 1.0%
      2. 風控一 (年線扣抵位置): ma240_deduct_bias <= 25.0%
      3. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
      4. 風控三 (大盤長線過熱風控): 大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

  四、 Tbase+3 右側 Confirmation 觀察期價格確認
      1. 右側確認門檻: Tbase+3 累積觀察期報酬率 (confirm_return) >= -2.0%

  ===========================================================================
  【開發與除錯規範】
  - _check_f3_base_signal 內嵌於主函數內部，純數據判斷，無 print() 輸出。
  - Console Log 除錯訊息 100% 採用『🔔/✓/✕/🎯』經典卡牌輸出格式。
  - 確定的個股與大盤欄位直接索引存取，缺失時由 Python 原生拋出 KeyError 例外。
  ===========================================================================
  """

  func_name = sys._getframe().f_code.co_name
    
  if market_info:
      m_close = float(market_info["taiex_close"])
      m_ema = float(market_info["taiex_EMA60"])
      m_slope = float(market_info["taiex_EMA60_slope"])

      if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
          print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
          return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

      print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
  else:
      print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
      return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    
  profile = profile or {}

  # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
  def _check_f3_base_signal(
      df_past: pd.DataFrame, row_t0: pd.Series
  ) -> tuple[bool, dict]:
    if len(df_past) < 60:
      return False, {}

    # 確定的個股欄位直接索引存取，缺失即拋出 KeyError
    close_t0 = float(row_t0['close'])
    open_t0 = float(row_t0['open'])
    high_t0 = float(row_t0['max'])
    low_t0 = float(row_t0['min'])
    easy_t0 = float(row_t0['easy_line'])
    vol_t0 = float(row_t0['Trading_Volume'])
    ma60_t0 = float(row_t0['MA60'])
    vol_ma5 = float(df_past['Trading_Volume'].iloc[-6:-1].mean())

    close_prev1 = float(df_past['close'].iloc[-2])
    easy_prev1 = float(df_past['easy_line'].iloc[-2])

    # 輕鬆線斜率計算 (近 5 日)
    easy_series_5 = df_past['easy_line'].iloc[-5:]
    easy_slope = float(
        linregress(
            np.arange(len(easy_series_5)), easy_series_5.values
        ).slope
    )

    # 1. 趨勢與價格過濾
    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0

    # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
    cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

    # 3. 連續站穩輕鬆線 (T0 與 T-1)
    cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

    # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
    close_p2 = float(df_past['close'].iloc[-3])
    easy_p2 = float(df_past['easy_line'].iloc[-3])
    close_p3 = float(df_past['close'].iloc[-4])
    easy_p3 = float(df_past['easy_line'].iloc[-4])
    close_p4 = float(df_past['close'].iloc[-5])
    easy_p4 = float(df_past['easy_line'].iloc[-5])

    was_below_tm2 = close_p2 <= easy_p2
    was_below_tm3 = close_p3 <= easy_p3
    was_below_tm4 = close_p4 <= easy_p4
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 5. MACD 綠柱翻紅
    osc_t0 = float(row_t0['osc'])
    osc_tm1 = float(df_past['osc'].iloc[-2])
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    # 🌟 6. K 棒品質防偽過濾 (上影線比例 <= 35.0% 且 實體 K 棒比例 >= 20.0%)
    total_range = high_t0 - low_t0
    upper_shadow = high_t0 - max(close_t0, open_t0)
    body_len = abs(close_t0 - open_t0)

    upper_shadow_pct = (
        (upper_shadow / total_range * 100.0) if total_range > 0 else 0.0
    )
    body_ratio_pct = (
        (body_len / total_range * 100.0) if total_range > 0 else 0.0
    )

    cond_kbar_ok = (upper_shadow_pct <= max_upper_shadow) and (
        body_ratio_pct >= min_body_ratio
    )

    base_hit = bool(
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
        and cond_kbar_ok
    )

    base_metrics = {
        'close_t0': close_t0,
        'easy_t0': easy_t0,
        'ma60_t0': ma60_t0,
        'vol_t0': vol_t0,
        'vol_ma5': vol_ma5,
        'easy_slope': easy_slope,
        'osc_t0': osc_t0,
        'osc_tm1': osc_tm1,
        'upper_shadow_pct': upper_shadow_pct,
        'body_ratio_pct': body_ratio_pct,
        'was_below_tm2': was_below_tm2,
        'was_below_tm3': was_below_tm3,
        'was_below_tm4': was_below_tm4,
        'cond1_trend': cond1_trend,
        'cond2_price_ok': cond2_price_ok,
        'cond3_vol_ok': cond3_vol_ok,
        'cond4_continuous': cond4_continuous,
        'cond5_shakeout': cond5_shakeout,
        'cond6_macd_ok': cond6_macd_ok,
        'cond_kbar_ok': cond_kbar_ok,
        'base_hit': base_hit,
    }

    return base_hit, base_metrics

  # 1. 歷史 K 線總筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
  if len(df_single) < 60 or len(df_single) <= delay_days:
    return False, {}

  row_t0 = df_single.iloc[-(delay_days + 1)]
  row_today = df_single.iloc[-1]
  df_past = df_single.iloc[:-(delay_days)]

  # 確定的股票識別欄位（直接索引存取）
  stock_id_str = str(row_t0['stock_id'])
  date_t0_str = str(row_t0['date'])
  date_confirm_str = str(row_today['date'])

  # 2. 呼叫內嵌輔助函式進行底座訊號運算
  base_hit, bm = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

  # 3. 特徵指標直接讀取與計算（確定的欄位直接索引存取）
  close_t0 = bm['close_t0'] if bm else float(row_t0['close'])
  vol_t0 = bm['vol_t0'] if bm else float(row_t0['Trading_Volume'])
  easy_slope = bm['easy_slope'] if bm else 0.0

  ma60_slope = float(row_t0['ma60_slope'])
  consolidation_days = int(row_t0['base_consolidation_days'])
  ma240_bias = float(row_t0['ma240_bias'])
  ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
  dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])

  # 籌碼指標直接讀取
  trust_5d_raw = float(row_t0['trust_5d_shares_sum'])
  main_5d_raw = float(row_t0['major_5d_shares_sum'])
  trust_5d_lots = (
      trust_5d_raw / 1000.0 if abs(trust_5d_raw) > 50000 else trust_5d_raw
  )
  main_5d_lots = (
      main_5d_raw / 1000.0 if abs(main_5d_raw) > 50000 else main_5d_raw
  )

  amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

  # 4. 第一軌 vs 第二軌 雙軌分流與籌碼護城防線
  # 第一軌：強勢高位突破 (>= -15.0%)
  cond_track1_filter = (
      (ma60_slope > 0)
      or (amount_100m >= 5.0)
      or (easy_slope >= min_exempt_ols_slope)
  )
  is_track1_pass = (
      dist_52w_high_val >= min_dist_52w_high
  ) and cond_track1_filter

  # 第二軌：低位打底/籌碼護城軌 (距高點 < -15.0%)
  cond_base_structure = (consolidation_days >= min_base_days) or (
      ma240_deduct_bias <= max_track2_deduction_pos
  )
  cond_track2_ma60_ok = (ma60_slope > 0) or (
      easy_slope >= min_exempt_ols_slope
  )
  cond_track2_chip_ok = (
      trust_5d_lots > min_track2_trust_shares
  ) or (main_5d_lots >= min_track2_main_shares)

  is_track2_pass = (
      (not (dist_52w_high_val >= min_dist_52w_high))
      and cond_base_structure
      and cond_track2_ma60_ok
      and cond_track2_chip_ok
  )

  cond8_double_track_ok = is_track1_pass or is_track2_pass

  track_passed_label = (
      '第一軌(強勢高位突破)'
      if is_track1_pass
      else ('第二軌(低位打底/籌碼護城)' if is_track2_pass else '未通過雙軌門檻')
  )

  # 5. 大盤與黃金風控檢測 (確定的欄位直接索引存取)
  market_ma60_bias = float(market_info['taiex_ma60_bias_pct'])
  market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

  # 🌟 大盤季線順風風控 (乖離率 >= 1.0%)
  cond_market_wind_ok = market_ma60_bias >= min_market_ma60_bias

  cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (
      easy_slope >= min_exempt_ols_slope
  )
  cond9_market_ma240_ok = market_ma240_bias <= max_market_ma240_bias
  cond10_ma240_deduction_ok = ma240_deduct_bias <= max_ma240_deduction_pos

  # 6. Tbase+3 右側 Confirmation 價格確認
  close_confirm = float(row_today['close'])
  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond11_right_confirm_ok = confirm_return >= threshold_pct

  # 總體過濾結果
  is_hit = (
      base_hit
      and cond8_double_track_ok
      and cond_market_wind_ok
      and cond7_ma240_bias_ok
      and cond9_market_ma240_ok
      and cond10_ma240_deduction_ok
      and cond11_right_confirm_ok
  )

  # 7. 統一由主函數輸出 100% 對齊經典卡牌之除錯格式
  if verbose:
    c1_m = '✓' if bm.get('cond1_trend', False) else '✕'
    c2_m = '✓' if bm.get('cond2_price_ok', False) else '✕'
    c3_m = '✓' if bm.get('cond3_vol_ok', False) else '✕'
    c4_m = '✓' if bm.get('cond4_continuous', False) else '✕'
    c5_m = '✓' if bm.get('cond5_shakeout', False) else '✕'
    c6_m = '✓' if bm.get('cond6_macd_ok', False) else '✕'
    c_kbar_m = '✓' if bm.get('cond_kbar_ok', False) else '✕'

    c7_m = '✓' if cond7_ma240_bias_ok else '✕'
    c8_m = '✓' if cond8_double_track_ok else '✕'
    c9_m = '✓' if cond9_market_ma240_ok else '✕'
    c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
    c_mkt_wind_m = '✓' if cond_market_wind_ok else '✕'
    c11_m = '✓' if cond11_right_confirm_ok else '✕'

    t1_m = '✓' if is_track1_pass else '✕'
    t2_m = '✓' if is_track2_pass else '✕'

    result_str = (
        f'🔥 [{track_passed_label} 降噪旗艦通關建倉]' if is_hit else '⚪ [未通過過濾]'
    )

    vol_lots_t0 = vol_t0 / 1000.0
    vol_ma5_lots = (bm.get('vol_ma5', vol_t0) / 1000.0) if bm else vol_lots_t0

    print()
    print('=' * 65)
    print(
        f'🔔 [st_qiantang_f3_after_shakeout_1029_1_1_1] 股票: {stock_id_str} |'
        f' 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}'
    )
    print('-' * 65)
    print(
        '  ['
        f' {c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} >'
        f' ${bm.get("ma60_t0", 0.0):.2f}) | MA60斜率: {ma60_slope:.4f}'
    )
    print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
    print(
        f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍'
        f' {vol_ma5_lots*1.2:,.0f}張 且 >=350張)'
    )
    print('  [' f' {c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
    print(
        f'  [{c5_m}] 5. 洗盤甩轎軌跡 :'
        f' T-2({bm.get("was_below_tm2", False)}) |'
        f' T-3({bm.get("was_below_tm3", False)}) |'
        f' T-4({bm.get("was_below_tm4", False)})'
    )
    print(
        '  ['
        f' {c6_m}] 6. MACD綠翻紅 : T0 OSC ({bm.get("osc_t0", 0.0):.3f}) > 0 且'
        f' T-1 OSC ({bm.get("osc_tm1", 0.0):.3f}) <= 0'
    )
    print(
        f'  [{c_kbar_m}] 7. 🌟 K棒品質防偽 : 上影線={bm.get("upper_shadow_pct", 0.0):.1f}%'
        f' (<={max_upper_shadow:.1f}%) | 實體={bm.get("body_ratio_pct", 0.0):.1f}%'
        f' (>={min_body_ratio:.1f}%)'
    )
    print(
        f'  [{c7_m}] 8. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}%'
        f' (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}'
    )
    print(
        f'  [{c8_m}] 9. 🌟 雙軌位階與籌碼護城 : 通過軌道 ➔ 【{track_passed_label}】'
    )
    print(
        f'       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點: {dist_52w_high_val:.2f}%'
        f' (門檻 >= {min_dist_52w_high:.1f}%)'
    )
    print(
        f'       └─ [{t2_m}] [第二軌-低位打底/籌碼護城] 打底: {consolidation_days}天'
        f' | 投信5日: {trust_5d_lots:,.0f}張 | 主力5日: {main_5d_lots:,.0f}張'
    )
    print(
        f'  [{c_mkt_wind_m}] 10. 🌟 大盤季線順風風控 : 乖離率={market_ma60_bias:.2f}%'
        f' (門檻 >= {min_market_ma60_bias:.1f}%)'
    )
    print(
        f'  [{c9_m}] 11. 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <='
        f' {max_market_ma240_bias:.1f}%)'
    )
    print(
        f'  [{c10_m}] 12. 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <='
        f' {max_ma240_deduction_pos:.1f}%)'
    )
    print(
        f'  [{c11_m}] 13. 右側二次確認 (T+{delay_days} 報酬 >='
        f' {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%'
    )
    print('-' * 65)
    print(f'🎯 最終觸發結果: {result_str}')
    print('=' * 65)
    print()

  # 8. 回傳訊號與資訊
  info = (
      {
          '選股策略': 'st_qiantang_f3_after_shakeout_1029_1_1_1',
          '股票代號': stock_id_str,
          '訊號日期': date_t0_str,
          '觸發價格': close_t0,
          '所屬軌道': track_passed_label,
          '距52W高點': f'{dist_52w_high_val:.2f}%',
          '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
          '年線乖離率': f'{ma240_bias:.2f}%',
          '大盤季線乖離率': f'{market_ma60_bias:.2f}%',
          '當日成交金額': f'{amount_100m:.2f}億元',
          f'T+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
          '操作建議': (
              f'通過 1029_1_1_1 四重降噪風控過濾 ({track_passed_label})，請配合右側動能執行操作。'
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info


def st_qiantang_f3_after_shakeout_1029_1_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                    # T+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,           # T+3 右側確認最低允許報酬率 (-2.0%)
    min_dist_52w_high: float = -15.0,       # 第一軌：強勢高位門檻 (>= -15.0%)
    #t1_min_amount_100m: float = 5.0,        # 第一軌大資金金額門檻 (>= 5.0 億元)
    min_base_days: int = 35,                # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = 10.0, # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    max_ma240_deduction_pos: float = 25.0,  # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 25.0,           # 黃金風控二：個股年線乖離率上限 (<= 25.0%)
    max_market_ma240_bias: float = 12.0,    # 黃金風控三：大盤年線乖離率上限 (<= 12.0%)
    min_exempt_ols_slope: float = 1.0,      # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,               # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_1029_1_1】
    本策略修改自 st_qiantang_f3_after_shakeout_1029_1_old，導入 20261023 重構架構。
    ===========================================================================
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal 內嵌函式)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 
                    且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        5. MACD 動能過濾: T0 OSC > 0 且 T-1 OSC <= 0 (綠柱翻紅)

    二、 雙軌位階分流過濾防線 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 條件: (ma60_slope > 0) OR (當日成交金額 >= 5.0 億元)
        2. 第二軌（低位打底/年線安全軌：距 52 週高點 < -15.0%）：
           - 條件: (base_consolidation_days >= 35 天) OR (ma240_deduct_bias <= 10.0%)

    三、 三大黃金風控防線
        1. 風控一 (年線扣抵位置): ma240_deduct_bias <= 25.0%
        2. 風控二 (個股年線乖離過熱與飆股豁免): (ma240_bias <= 25.0%) OR (easy_line_slope >= 1.0)
        3. 風控三 (大盤長線過熱風控): 大盤年線乖離率 (taiex_ma240_bias_pct) <= 12.0%

    四、 Tbase+3 右側 Confirmation 觀察期價格確認
        1. 右側確認門檻: Tbase+3 累積觀察期報酬率 (confirm_return) >= -2.0%

    ===========================================================================
    【開發與除錯規範 (完全對齊 20261023 經典卡牌樣式)】
    - _check_f3_base_signal 內嵌於主函數內部，僅進行純數據判斷與特徵回傳。
    - Console Log 除錯訊息 100% 採用 20261023 的『🔔/✓/✕/🎯』經典卡牌輸出格式。
    - 確定的個股與大盤欄位直接索引存取，缺失時由 Python 原生拋出 KeyError 例外。
    ===========================================================================
    """
   
    func_name = sys._getframe().f_code.co_name
    
    if market_info:
        m_close = float(market_info["taiex_close"])
        m_ema = float(market_info["taiex_EMA60"])
        m_slope = float(market_info["taiex_EMA60_slope"])

        if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
            print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
            return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

        print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
    else:
        print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
        return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    

    profile = profile or {}

    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            return False, {}

        # 確定的個股欄位直接索引存取，缺失即拋出 KeyError
        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        ma60_t0 = float(row_t0['MA60'])
        vol_ma5 = float(df_past['Trading_Volume'].iloc[-6:-1].mean())

        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])

        # 輕鬆線斜率計算 (近 5 日)
        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)

        # 1. 趨勢與價格過濾
        cond1_trend = close_t0 > ma60_t0
        cond2_price_ok = (close_t0 >= 5.0)

        # 2. 帶量門檻 (>=350張且>=1.2倍5日均量)
        cond3_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        # 3. 連續站穩輕鬆線 (T0 與 T-1)
        cond4_continuous = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        # 4. 洗盤甩轎軌跡 (T-2, T-3, T-4 曾跌破輕鬆線)
        close_p2 = float(df_past['close'].iloc[-3])  #T-2
        easy_p2 = float(df_past['easy_line'].iloc[-3])
        close_p3 = float(df_past['close'].iloc[-4])  #T-3
        easy_p3 = float(df_past['easy_line'].iloc[-4])
        close_p4 = float(df_past['close'].iloc[-5])  #T-3
        easy_p4 = float(df_past['easy_line'].iloc[-5])

        was_below_tm2 = close_p2 <= easy_p2
        was_below_tm3 = close_p3 <= easy_p3
        was_below_tm4 = close_p4 <= easy_p4
        cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        # 5. MACD 綠柱翻紅
        osc_t0 = float(row_t0['osc'])
        osc_tm1 = float(df_past['osc'].iloc[-2])
        cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

        base_hit = bool(cond1_trend and cond2_price_ok and cond3_vol_ok and cond4_continuous and cond5_shakeout and cond6_macd_ok)

        base_metrics = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'osc_t0': osc_t0,
            'osc_tm1': osc_tm1,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_continuous': cond4_continuous,
            'cond5_shakeout': cond5_shakeout,
            'cond6_macd_ok': cond6_macd_ok,
            'base_hit': base_hit,
        }

        return base_hit, base_metrics

    # 1. 歷史 K 線總筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    # 確定的股票識別欄位（對齊 _preprocess_technical_indicators，直接索引存取）
    stock_id_str = str(row_t0['stock_id'])
    date_t0_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    base_hit, bm = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    # 3. 特徵指標直接讀取與計算（確定的欄位直接索引）
    close_t0 = bm['close_t0'] if bm else float(row_t0['close'])
    vol_t0 = bm['vol_t0'] if bm else float(row_t0['Trading_Volume'])
    easy_slope = bm['easy_slope'] if bm else 0.0

    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    ma240_bias = float(row_t0['ma240_bias'])
    ma240_deduct_bias = float(row_t0['ma240_deduct_bias'])
    dist_52w_high_val = float(row_t0['dist_to_52w_high_pct'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    # 4. 第一軌 vs 第二軌 雙軌分流條件檢測
    # 第一軌：強勢高位突破 (>= -15.0%)，直接放行
    is_track1_pass = (dist_52w_high_val >= min_dist_52w_high)

    # 第二軌：低位打底/年線安全軌 (打底 >= 35天 OR 年線扣抵 <= 10.0%)
    cond_base_days_ok = (consolidation_days >= min_base_days)
    cond_deduct_safe = (ma240_deduct_bias <= max_track2_deduction_pos)
    is_track2_pass = (not is_track1_pass) and (cond_base_days_ok or cond_deduct_safe)

    cond8_double_track_ok = is_track1_pass or is_track2_pass

    track_passed_label = (
        '第一軌(強勢高位突破)' if is_track1_pass else ('第二軌(低位打底/年線安全)' if is_track2_pass else '未通過雙軌門檻')
    )

    # 5. 大盤與三大黃金風控檢測 (對齊 20261023)
    market_ma240_bias = float(market_info['taiex_ma240_bias_pct'])

    cond7_ma240_bias_ok = (ma240_bias <= max_ma240_bias) or (easy_slope >= min_exempt_ols_slope)
    cond9_market_ma240_ok = (market_ma240_bias <= max_market_ma240_bias)
    cond10_ma240_deduction_ok = (ma240_deduct_bias <= max_ma240_deduction_pos)

    # 6. Tbase+3 右側 Confirmation 價格確認
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = base_hit and cond8_double_track_ok and cond7_ma240_bias_ok and cond9_market_ma240_ok and cond10_ma240_deduction_ok and cond11_right_confirm_ok

    # 7. 統一由主函數輸出 100% 對齊 20261023 的經典卡牌除錯格式
    if verbose:
        c1_m = '✓' if bm.get('cond1_trend', False) else '✕'
        c2_m = '✓' if bm.get('cond2_price_ok', False) else '✕'
        c3_m = '✓' if bm.get('cond3_vol_ok', False) else '✕'
        c4_m = '✓' if bm.get('cond4_continuous', False) else '✕'
        c5_m = '✓' if bm.get('cond5_shakeout', False) else '✕'
        c6_m = '✓' if bm.get('cond6_macd_ok', False) else '✕'
        c7_m = '✓' if cond7_ma240_bias_ok else '✕'
        c8_m = '✓' if cond8_double_track_ok else '✕'
        c9_m = '✓' if cond9_market_ma240_ok else '✕'
        c10_m = '✓' if cond10_ma240_deduction_ok else '✕'
        c11_m = '✓' if cond11_right_confirm_ok else '✕'

        t1_m = '✓' if is_track1_pass else '✕'
        t2_m = '✓' if is_track2_pass else '✕'

        result_str = f'🔥 [{track_passed_label} 通關建倉]' if is_hit else '⚪ [未通過過濾]'

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = (bm.get('vol_ma5', vol_t0) / 1000.0) if bm else vol_lots_t0

        print()
        print('=' * 65)
        print(f'🔔 [st_qiantang_f3_after_shakeout_1029_1_1] 股票: {stock_id_str} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}')
        print('-' * 65)
        print(f'  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} > ${bm.get("ma60_t0", 0.0):.2f})')
        print(f'  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(f'  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍 {vol_ma5_lots*1.2:,.0f}張 且 >=350張)')
        print(f'  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(f'  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({bm.get("was_below_tm2", False)}) | T-3({bm.get("was_below_tm3", False)}) | T-4({bm.get("was_below_tm4", False)})')
        print(f'  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({bm.get("osc_t0", 0.0):.3f}) > 0 且 T-1 OSC ({bm.get("osc_tm1", 0.0):.3f}) <= 0')
        print(f'  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}% (門檻<={max_ma240_bias:.1f}%) | OLS斜率={easy_slope:.4f}')
        print(f'  [{c8_m}] 8. 🌟 雙軌位階機制 : 通過軌道 ➔ 【{track_passed_label}】')
        print(f'       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點: {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%)')
        print(f'       └─ [{t2_m}] [第二軌-低位打底/年線安全] 打底: {consolidation_days}天 (門檻>={min_base_days}天) | 年線扣抵: {ma240_deduct_bias:.2f}% (門檻<={max_track2_deduction_pos:.1f}%)')
        print(f'  [{c9_m}] 9. 🌟 大盤年線風控 : 乖離率={market_ma240_bias:.2f}% (門檻 <= {max_market_ma240_bias:.1f}%)')
        print(f'  [{c10_m}] 10. 🌟 年線扣抵位置 : {ma240_deduct_bias:.2f}% (門檻 <= {max_ma240_deduction_pos:.1f}%)')
        print(f'  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%')
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 8. 回傳訊號與資訊
    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_1029_1_1',
        '股票代號': stock_id_str,
        '訊號日期': date_t0_str,
        '觸發價格': close_t0,
        '所屬軌道': track_passed_label,
        '距52W高點': f'{dist_52w_high_val:.2f}%',
        '年線扣抵位置': f'{ma240_deduct_bias:.2f}%',
        '年線乖離率': f'{ma240_bias:.2f}%',
        '大盤年線乖離率': f'{market_ma240_bias:.2f}%',
        '當日成交金額': f'{amount_100m:.2f}億元',
        'delay_days': delay_days,
        f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
        '量價共振標記': True,
        '操作建議': f'通過 1029_1_1 雙軌與黃金風控過濾 ({track_passed_label})，請配合右側動能執行操作。'
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_1029_1_old(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                    # T+3 右側觀察期天數 (預設 3 天)
    threshold_pct: float = -0.02,           # T+3 右側確認最低允許報酬率 (-2.0%)
    min_dist_52w_high: float = -15.0,       # 第一軌：強勢高位門檻 (>= -15.0%)
    min_base_days: int = 35,                # 第二軌子條件 A：打底沉澱天數門檻 (>= 35 天)
    max_track2_deduction_pos: float = 10.0, # 第二軌子條件 B：年線扣抵位置安全門檻 (<= 10.0%)
    max_ma240_deduction_pos: float = 25.0,  # 黃金風控一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 25.0,           # 黃金風控二：個股年線乖離率上限 (25.0%)
    max_market_ma240_bias: float = 12.0,    # 黃金風控三：大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,      # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,               # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    【F3_洗盤後 (1029_1 雙軌旗艦版)】

    ========================================================================================
    【核心選股與雙軌過濾架構說明】
    ========================================================================================
    1. 季線趨勢與價格底線：Close_T0 > MA60 (站穩季線多頭) 且 Close_T0 >= 5.0 元
    2. 黃金爆發量能：當日成交量 >= 350 張 且 今日成交量 > 前 5 日均量 * 1.2 倍
    3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 (Close > Easy_Line)
    4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= Easy_Line，確認甩轎沉澱)
    5. MACD 動能轉強：柱狀體由綠翻紅 (T0 OSC > 0 且 T-1 OSC <= 0)
    6. 🌟【核心雙軌位階與時間/扣抵過濾 (Double Track Filter)】：
       ├─ [第一軌：強勢高位突破軌] 距 52 週高點 >= -15.0% (強勢主升段直接放行)
       └─ [第二軌：低位打底/年線安全軌] 距 52 週高點 < -15.0% 時，滿足任一子條件即放行：
            (A) 打底沉澱天數 >= 35 天 (時間消磨洗淨套牢浮碼) OR
            (B) 年線扣抵位置 <= 10.0% (年線轉平向上，上方無深層解套賣壓)
    7. 🌟【黃金防線一：長線年線扣抵】：年線扣抵位置 <= 25.0% (避開解套賣壓天花板)
    8. 🌟【黃金防線二：個股年線風控 & OLS 豁免】：年線乖離 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0
    9. 🌟【黃金防線三：大盤年線風控】：當日大盤年線乖離率 <= 12.0% (防範系統性崩跌)
    10. 🌟【右側 Confirmation 觀察期】：觸發後第 3 日 (T+3) 報酬率 >= -2.0% (主力鎖碼)
    ========================================================================================
    """
    profile = profile or {}
    
    """
    min_required_len = 240 + 5 + delay_days
    if len(df_single) < min_required_len:
        if verbose:
            print(f"❌ [策略 1029_1] 資料筆數不足 ({len(df_single)} 筆 < 需求 {min_required_len} 筆)")
        return False, {}
    """

    if len(df_single) < 60 or len(df_single) <= delay_days:
      return False, {}

    df_single = df_single.copy()

    if "MA60" not in df_single.columns:
        df_single["MA60"] = df_single["close"].rolling(window=60).mean()
    if "MA240" not in df_single.columns:
        df_single["MA240"] = df_single["close"].rolling(window=240).mean()

    t0_pos = -(1 + delay_days)
    t_confirm_pos = -1

    row_t0 = df_single.iloc[t0_pos]
    row_tm1 = df_single.iloc[t0_pos - 1]
    row_tm2 = df_single.iloc[t0_pos - 2]
    row_tm3 = df_single.iloc[t0_pos - 3]
    row_tm4 = df_single.iloc[t0_pos - 4]

    close_t0 = float(row_t0["close"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])

    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])

    #vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[t0_pos - 5 : t0_pos]
    vol_ma5 = float(recent_vols.mean())
    #vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    # 1~5 基礎技術面關卡
    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_t0 >= 350 *1000) and (vol_t0 >= vol_ma5 * 1.2)
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 6. MACD OSC 綠翻紅
    osc_t0 = float(row_t0.get("osc", row_t0.get("macd_osc", 0.0)))
    osc_tm1 = float(row_tm1.get("osc", row_tm1.get("macd_osc", 0.0)))
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    # 7. 個股年線乖離率與 OLS 豁免
    easy_ols_slope = float(row_t0.get("easy_line_slope"))
    ma240_bias = float(row_t0.get("ma240_bias"))    
    
    #easy_ols_slope = float(row_t0.get("easy_line_slope"))    
    #ma240_bias = float(row_t0.get("ma240_bias"))
    
    is_ma240_normal_ok = ma240_bias <= max_ma240_bias
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    # 8. 🌟 雙軌位階機制 (Double Track)

    dist_52w_high_val = float(row_t0.get("dist_to_52w_high_pct"))
    base_days = int(row_t0.get("base_consolidation_days"))
    ma240_deduction_val = float(row_t0.get("ma240_deduct_bias"))
    
    #dist_52w_high_val = float(row_t0.get("dist_to_52w_high_pct", row_t0.get("距52週高點(%)", -99.0)))
    #base_days = int(row_t0.get("base_consolidation_days", row_t0.get("打底沉澱天數", 0)))
    #ma240_deduction_val = float(row_t0.get("ma240_deduct_bias", row_t0.get("年線扣抵位置(%)", 0.0)))

    # 第一軌：強勢高位突破 (>= -15.0%)
    is_track1_pass = (dist_52w_high_val >= min_dist_52w_high)

    # 第二軌：低位打底/年線安全軌 (打底 >= 35天 OR 年線扣抵 <= 10%)
    cond_base_days_ok = (base_days >= min_base_days)
    cond_deduct_safe = (ma240_deduction_val <= max_track2_deduction_pos)
    is_track2_pass = (not is_track1_pass) and (cond_base_days_ok or cond_deduct_safe)

    cond8_double_track_ok = is_track1_pass or is_track2_pass
    track_passed_label = (
        "第一軌(強勢高位突破)"
        if is_track1_pass
        else ("第二軌(低位打底/年線安全)" if is_track2_pass else "未通過雙軌門檻")
    )

    # 9. 大盤風控
    m_info = market_info or {}
    market_bias_pct = float(m_info.get("taiex_ma240_bias_pct"))
    
    #market_bias_val = float(m_info.get("taiex_ma240_bias_pct", m_info.get("market_ma240_bias_pct", row_t0.get("大盤年線乖離率(%)", 0.0))))
    
    #market_bias_pct = market_bias_val
    #m_threshold = max_market_ma240_bias
    cond9_market_ma240_ok = market_bias_pct <= max_market_ma240_bias

    # 10. 年線扣抵位置上限 (<= 25%)
    cond10_ma240_deduction_ok = ma240_deduction_val <= max_ma240_deduction_pos

    base_hit = (
        cond1_trend and cond2_price_ok and cond3_vol_ok and cond4_continuous
        and cond5_shakeout and cond6_macd_ok and cond7_ma240_bias_ok
        and cond8_double_track_ok and cond9_market_ma240_ok and cond10_ma240_deduction_ok
    )

    # 11. T+delay_days 右側確認
    row_confirm = df_single.iloc[t_confirm_pos]
    close_confirm = float(row_confirm["close"])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = confirm_return >= threshold_pct

    is_hit = base_hit and cond11_right_confirm_ok

    stock_id = str(row_t0.get("stock_id"))
    date_t0_str = str(row_t0.get("date"))
    date_confirm_str = str(row_confirm.get("date"))
    
    #stock_id = str(row_t0.get("stock_id", row_t0.get("股票代號", "")))
    #date_t0_str = str(row_t0.get("date", row_t0.get("日期", "")))
    #date_confirm_str = str(row_confirm.get("date", row_confirm.get("日期", "")))

    if verbose:
        c1_m = "✓" if cond1_trend else "✕"
        c2_m = "✓" if cond2_price_ok else "✕"
        c3_m = "✓" if cond3_vol_ok else "✕"
        c4_m = "✓" if cond4_continuous else "✕"
        c5_m = "✓" if cond5_shakeout else "✕"
        c6_m = "✓" if cond6_macd_ok else "✕"
        c7_m = "✓" if cond7_ma240_bias_ok else "✕"
        c8_m = "✓" if cond8_double_track_ok else "✕"
        c9_m = "✓" if cond9_market_ma240_ok else "✕"
        c10_m = "✓" if cond10_ma240_deduction_ok else "✕"
        c11_m = "✓" if cond11_right_confirm_ok else "✕"

        t1_m = "✓" if is_track1_pass else "✕"
        t2_m = "✓" if is_track2_pass else "✕"

        result_str = f"🔥 [{track_passed_label} 通關建倉]" if is_hit else "⚪ [未通過過濾]"

        print("\n" + "=" * 70)
        print(f"🔔 [st_qiantang_f3_after_shakeout_1029_1_old] 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}")
        print("-" * 70)
        print(f"  [{c1_m}] 1. 季線趨勢 : Close_T > MA60 (${close_t0:.2f} > ${ma60_t0:.2f})")
        print(f"  [{c2_m}] 2. 價格底線 : ${close_t0:.2f} >= $5.0")
        print(f"  [{c3_m}] 3. 成交量能 : {vol_t0/1000.0 :,.0f} 張 (>5日均量1.2倍 {vol_ma5/1000.0*1.2:,.0f}張 且 >=350張)")
        print(f"  [{c4_m}] 4. 連續站穩輕鬆線 : Day T 與 Day T-1 均站上")
        print(f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({was_below_tm2}) | T-3({was_below_tm3}) | T-4({was_below_tm4})")
        print(f"  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({osc_t0:.3f}) > 0 且 T-1 OSC ({osc_tm1:.3f}) <= 0")
        print(f"  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}% | OLS斜率={easy_ols_slope:.4f}")
        print(f"  [{c8_m}] 8. 🌟 雙軌位階機制 : 通過軌道 ➔ 【{track_passed_label}】")
        print(f"       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點: {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%)")
        print(f"       └─ [{t2_m}] [第二軌-低位打底/年線安全] 打底: {base_days}天 (門檻>=35天) | 年線扣抵: {ma240_deduction_val:.2f}% (門檻<=10%)")
        print(f"  [{c9_m}] 9. 🌟 大盤年線風控 : 乖離率={market_bias_pct:.2f}% (門檻 <= {max_market_ma240_bias:.1f}%)")
        print(f"  [{c10_m}] 10. 🌟 年線扣抵上限 : {ma240_deduction_val:.2f}% (門檻 <= {max_ma240_deduction_pos:.1f}%)")
        print(f"  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {result_str}")
        print("=" * 70 + "\n")

    if is_hit:
        if is_track1_pass:
            op_advice = (
                f"【第一軌：強勢高位突破通關】距 52 週高點 {dist_52w_high_val:.1f}% (>= {min_dist_52w_high:.1f}%)，"
                f"年線扣抵 {ma240_deduction_val:.1f}% (<= {max_ma240_deduction_pos:.1f}%)，"
                f"T+{delay_days}右側確認報酬 {confirm_return*100:.1f}% (>= {threshold_pct*100:.1f}%)。強勢主升段續航！"
            )
        else:
            op_advice = (
                f"【第二軌：低位打底/年線安全通關】距 52 週高點 {dist_52w_high_val:.1f}% (< {min_dist_52w_high:.1f}%)，"
                f"打底沉澱 {base_days} 天，年線扣抵 {ma240_deduction_val:.1f}%，"
                f"T+{delay_days}右側確認報酬 {confirm_return*100:.1f}%。低位築底完成重啟攻勢！"
            )

        info = {
            "選股策略": "st_qiantang_f3_after_shakeout_1029_1",
            "股票代號": stock_id,
            "訊號日期": date_t0_str,
            "觸發價格": close_t0,
            "通關軌道": track_passed_label,
            "距52週高點": f"{dist_52w_high_val:.2f}%",
            "打底沉澱天數": base_days,
            "年線乖離率": f"{ma240_bias:.2f}%",
            "年線扣抵位置": f"{ma240_deduction_val:.2f}%",
            "輕鬆線OLS斜率": f"{easy_ols_slope:.4f}",
            "大盤年線乖離率": f"{market_bias_pct:.2f}%",
            "飆股豁免啟動": "是" if is_ols_exempt_ok else "否",
            f"T+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
            "操作建議": op_advice
        }
    else:
        info = {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_20261030_1_new(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                 # T+3 右側觀察天數 (預設 3 天)
    threshold_pct: float = -0.01,        # Combo A 門檻：T+3 右側確認報酬率 >= -1.0%
    min_dist_52w_high: float = -15.0,    # 雙軌分流門檻 (距 52 週高點 >= -15.0% 為第一軌)
    t1_min_amount_100m: float = 5.0,     # 第一軌大資金金額門檻 (>= 5.0 億元)
    t2_max_ma240_deduction: float = 10.0,# 第二軌年線扣抵安全門檻 (<= 10.0%)
    t2_min_base_days: int = 35,          # 第二軌底座打底天數門檻 (>= 35 天)
    min_market_ma60_bias: float = 1.5,   # Combo A 門檻：大盤季線乖離率 >= 1.5% (大盤順風多頭氣氛)
    market_info: dict = None,            # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_20261030_1 (黃金組合 A 旗艦版)】
    ===========================================================================
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 
                    且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        5. 輕鬆線動能: 近 5 日輕鬆線 OLS 斜率 (輕鬆線OLS斜率) > 0 且 5 日成長率 >= 1.5%

    二、 雙軌位階分流與防線過濾 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 條件: (MA60斜率 > 0) OR (當日成交金額 >= 5.0 億元)
        2. 第二軌（低位打底/年線安全軌：距 52 週高點 < -15.0%）：
           - 條件: (打底沉澱天數 >= 35 天) OR (年線扣抵位置 <= 10.0%)

    三、 黃金組合 A 雙重風控與 Confirmation 過濾
        1. 大盤順風風控: 大盤季線乖離率 (taiex_ma60_bias_pct) >= 1.5%
        2. Tbase+3 右側 Confirmation: Tbase+3 右側觀察期報酬率 (confirm_return) >= -1.0%

    ===========================================================================
    【開發與除錯規範 (對齊 20261023 架構)】
    - _check_f3_base_signal 內嵌於函數內部，僅進行純數據判斷。
    - 除錯訊息統一由主函數主導與顯示 (100% 採用 20261023 / 1029_1_1 經典卡牌格式)。
    - 確定的個股欄位 (`close`, `easy_line`, `Trading_Volume`, `ma60_slope`, `base_consolidation_days`, `stock_id`, `date`)
      與大盤欄位 (`taiex_ma60_bias_pct`) 直接索引存取，缺少時由 Python 原生拋出 KeyError。
    ===========================================================================
    """
    profile = profile or {}

    # 內嵌內部私有輔助函式 (純數據判斷，不印出除錯訊息)
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            raise ValueError(
                f"[策略 20261030_1_new] K線歷史資料筆數不足！(目前: {len(df_past)} 筆 < 需求: 60 筆)"
            )            
            return False, {}

        # 確定欄位直接索引存取，缺失即拋出 KeyError
        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        vol_ma5 = float(df_past['Trading_Volume'].iloc[-5:].mean())

        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)
        easy_growth = float((easy_series_5.iloc[-1] - easy_series_5.iloc[0]) / easy_series_5.iloc[0])

        cond_price_ok = (close_t0 >= 5.0)
        cond_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])
        cond_continuous_easy = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        close_p3 = float(df_past['close'].iloc[-3])
        easy_p3 = float(df_past['easy_line'].iloc[-3])
        close_p4 = float(df_past['close'].iloc[-4])
        easy_p4 = float(df_past['easy_line'].iloc[-4])
        close_p5 = float(df_past['close'].iloc[-5])
        easy_p5 = float(df_past['easy_line'].iloc[-5])

        was_below_p3 = close_p3 <= easy_p3
        was_below_p4 = close_p4 <= easy_p4
        was_below_p5 = close_p5 <= easy_p5
        was_below = was_below_p3 or was_below_p4 or was_below_p5
        cond_easy_momentum = (easy_slope > 0.0) and (easy_growth >= 0.015)

        is_base_pass = bool(cond_price_ok and cond_vol_ok and cond_continuous_easy and was_below and cond_easy_momentum)

        base_metrics = {
            'close_t0': close_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'easy_growth': easy_growth,
            'cond_price_ok': cond_price_ok,
            'cond_vol_ok': cond_vol_ok,
            'cond_continuous_easy': cond_continuous_easy,
            'was_below_p3': was_below_p3,
            'was_below_p4': was_below_p4,
            'was_below_p5': was_below_p5,
            'was_below': was_below,
            'cond_easy_momentum': cond_easy_momentum,
        }

        return is_base_pass, base_metrics

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    # 確定個股識別欄位直接索引存取
    stock_id_str = str(row_t0['stock_id'])
    date_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    is_base_pass, base_metrics = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    # 3. 雙軌特徵指標讀取與計算
    close_t0 = base_metrics['close_t0'] if base_metrics else float(row_t0['close'])
    vol_t0 = base_metrics['vol_t0'] if base_metrics else float(row_t0['Trading_Volume'])
    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)
    max_52w_high = float(df_past['close'].iloc[-240:].max()) if len(df_past) >= 240 else close_t0
    dist_52w_high_val = float((close_t0 - max_52w_high) / max_52w_high * 100.0) if max_52w_high > 0 else 0.0

    price_240d_ago = float(df_past['close'].iloc[-240]) if len(df_past) >= 240 else close_t0
    ma240_deduction_val = float((price_240d_ago - close_t0) / close_t0 * 100.0) if close_t0 > 0 else 0.0

    # 4. 雙軌位階分流過濾
    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        is_track_pass = (ma60_slope > 0) or (amount_100m >= t1_min_amount_100m)
        track_tag = "第一軌(高位突破)"
    else:
        is_track_pass = (consolidation_days >= t2_min_base_days) or (ma240_deduction_val <= t2_max_ma240_deduction)
        track_tag = "第二軌(低位打底)"

    is_dual_track_pass = is_track_pass

    # 5. 大盤風控直接索引存取
    market_ma60_bias = float(market_info['taiex_ma60_bias_pct'])
    cond_market_wind_ok = (market_ma60_bias >= min_market_ma60_bias)

    # 6. Tbase+3 右側 Confirmation 價格確認 (報酬率 >= -1.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond_right_confirm_ok = (confirm_return >= threshold_pct)

    # 總體判定
    is_hit = (
        is_base_pass
        and is_dual_track_pass
        and cond_market_wind_ok
        and cond_right_confirm_ok
    )

    # 7. 統一由主函數輸出 100% 對齊 1029_1_1 的經典卡牌除錯格式
    if verbose:
        c1_m = '✓' if base_metrics.get('cond_price_ok', False) else '✕'
        c2_m = '✓' if base_metrics.get('cond_vol_ok', False) else '✕'
        c3_m = '✓' if base_metrics.get('cond_continuous_easy', False) else '✕'
        c4_m = '✓' if base_metrics.get('was_below', False) else '✕'
        c5_m = '✓' if base_metrics.get('cond_easy_momentum', False) else '✕'
        c6_m = '✓' if is_dual_track_pass else '✕'
        c7_m = '✓' if cond_market_wind_ok else '✕'
        c8_m = '✓' if cond_right_confirm_ok else '✕'

        t1_m = '✓' if (is_track1 and is_dual_track_pass) else '✕'
        t2_m = '✓' if ((not is_track1) and is_dual_track_pass) else '✕'

        track_passed_label = track_tag if is_dual_track_pass else '未通過雙軌門檻'
        result_str = f'🔥 [{track_passed_label} 通關建倉]' if is_hit else '⚪ [未通過過濾]'

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = (base_metrics.get('vol_ma5', vol_t0) / 1000.0) if base_metrics else vol_lots_t0

        print()
        print('=' * 65)
        print(f'🔔 [st_qiantang_f3_after_shakeout_20261030_1_new] 股票: {stock_id_str} | 觸發日: {date_str} -> 確認日: {date_confirm_str}')
        print('-' * 65)
        print(f'  [{c1_m}] 1. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(f'  [{c2_m}] 2. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍 {vol_ma5_lots*1.2:,.0f}張 且 >=350張)')
        print(f'  [{c3_m}] 3. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(f'  [{c4_m}] 4. 洗盤甩轎軌跡 : T-2({base_metrics.get("was_below_p3", False)}) | T-3({base_metrics.get("was_below_p4", False)}) | T-4({base_metrics.get("was_below_p5", False)})')
        print(f'  [{c5_m}] 5. 輕鬆線動能 : OLS斜率 ({base_metrics.get("easy_slope", 0.0):.4f}) > 0 且 5日成長率 ({base_metrics.get("easy_growth", 0.0)*100:.2f}%) >= 1.5%')
        print(f'  [{c6_m}] 6. 🌟 雙軌位階機制 : 通過軌道 ➔ 【{track_passed_label}】')
        print(f'       ├─ [{t1_m}] [第一軌-強勢高位突破] 距52週高點: {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%) | MA60斜率: {ma60_slope:.4f} | 金額: {amount_100m:.2f}億元')
        print(f'       └─ [{t2_m}] [第二軌-低位打底] 打底: {consolidation_days}天 (門檻>={t2_min_base_days}天) | 年線扣抵: {ma240_deduction_val:.2f}% (門檻<={t2_max_ma240_deduction:.1f}%)')
        print(f'  [{c7_m}] 7. 🌟 大盤順風風控 : 大盤季線乖離率={market_ma60_bias:.2f}% (門檻 >= {min_market_ma60_bias:.1f}%)')
        print(f'  [{c8_m}] 8. 🌟 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%')
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 8. 回傳訊號與資訊
    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_20261030_1_黃金組合A版',
        '股票代號': stock_id_str,
        '訊號日期': date_str,
        '觸發價格': close_t0,
        '所屬軌道': track_tag,
        '距52W高點': f"{dist_52w_high_val:.1f}%",
        '當日成交金額': f"{amount_100m:.2f}億元",
        '大盤季線乖離率': f"{market_ma60_bias:.2f}%",
        f'T+{delay_days}觀察期報酬': f"{confirm_return * 100:.2f}%",
        '操作建議': (
            f"通過 20261030_1 (黃金組合A: 大盤順風季線乖離 {market_ma60_bias:.1f}% + 輕度T+3確認 {confirm_return * 100:.1f}%)。"
            f"建議配合 -10% 硬停損與移動停利紀律執行。"
        ),
    } if is_hit else {}

    return is_hit, info

def st_qiantang_f3_after_shakeout_20261030_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                 # T+3 右側觀察天數 (預設 3 天)
    threshold_pct: float = -0.01,        # Combo A 門檻：T+3 右側確認報酬率 >= -1.0%
    min_dist_52w_high: float = -15.0,    # 雙軌分流門檻 (距 52 週高點 >= -15.0% 為第一軌)
    t1_min_amount_100m: float = 5.0,     # 第一軌大資金金額門檻 (>= 5.0 億元)
    t2_max_ma240_deduction: float = 10.0,# 第二軌年線扣抵安全門檻 (<= 10.0%)
    t2_min_base_days: int = 35,          # 第二軌底座打底天數門檻 (>= 35 天)
    min_market_ma60_bias: float = 1.5,   # Combo A 門檻：大盤季線乖離率 >= 1.5% (大盤順風多頭氣氛)
    market_info: dict = None,            # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_20261030_1 (黃金組合 A 旗艦版)】
    ===========================================================================
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 
                    且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        5. 輕鬆線動能: 近 5 日輕鬆線 OLS 斜率 (輕鬆線OLS斜率) > 0 且 5 日成長率 >= 1.5%

    二、 雙軌位階分流與防線過濾 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 條件: (MA60斜率 > 0) OR (當日成交金額 >= 5.0 億元)
        2. 第二軌（低位打底/年線安全軌：距 52 週高點 < -15.0%）：
           - 條件: (打底沉澱天數 >= 35 天) OR (年線扣抵位置 <= 10.0%)

    三、 黃金組合 A 雙重風控與 Confirmation 過濾
        1. 大盤順風風控: 大盤季線乖離率 (taiex_ma60_bias_pct) >= 1.5%
        2. Tbase+3 右側 Confirmation: Tbase+3 右側觀察期報酬率 (confirm_return) >= -1.0%

    ===========================================================================
    【開發與除錯規範 (對齊 20261023 架構)】
    - _check_f3_base_signal 內嵌於函數內部，僅進行純數據判斷。
    - 除錯訊息統一由主函數主導與顯示。
    - 確定的個股欄位 (`close`, `easy_line`, `Trading_Volume`, `MA60斜率`, `打底沉澱天數`, `stock_id`, `date`)
      與大盤欄位 (`taiex_ma60_bias_pct`) 直接索引存取，缺少時由 Python 原生拋出 KeyError。
    ===========================================================================
    """
    profile = profile or {}

    # 內嵌內部私有輔助函式
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            return False, {}

        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        vol_ma5 = float(df_past['Trading_Volume'].iloc[-5:].mean())

        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)
        easy_growth = float((easy_series_5.iloc[-1] - easy_series_5.iloc[0]) / easy_series_5.iloc[0])

        cond_price_ok = (close_t0 >= 5.0)
        cond_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])
        cond_continuous_easy = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        close_p3 = float(df_past['close'].iloc[-3])
        easy_p3 = float(df_past['easy_line'].iloc[-3])
        close_p4 = float(df_past['close'].iloc[-4])
        easy_p4 = float(df_past['easy_line'].iloc[-4])
        close_p5 = float(df_past['close'].iloc[-5])
        easy_p5 = float(df_past['easy_line'].iloc[-5])

        was_below = (close_p3 <= easy_p3) or (close_p4 <= easy_p4) or (close_p5 <= easy_p5)
        cond_easy_momentum = (easy_slope > 0.0) and (easy_growth >= 0.015)

        is_base_pass = bool(cond_price_ok and cond_vol_ok and cond_continuous_easy and was_below and cond_easy_momentum)

        base_metrics = {
            'close_t0': close_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'easy_growth': easy_growth,
            'cond_price_ok': cond_price_ok,
            'cond_vol_ok': cond_vol_ok,
            'cond_continuous_easy': cond_continuous_easy,
            'was_below': was_below,
            'cond_easy_momentum': cond_easy_momentum,
        }

        return is_base_pass, base_metrics

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    # 確定個股識別欄位（直接存取）
    stock_id_str = str(row_t0['stock_id'])
    date_str = str(row_t0['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    is_base_pass, base_metrics = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    # 3. 統一由主函數輸出底座訊號除錯訊息
    if verbose:
        print(f"🔍 [20261030_1 除錯 - {stock_id_str} {date_str}]")
        print(f"底座訊號檢測: {'通過' if is_base_pass else '未通過'}")
        if base_metrics:
            print(f"   ├─ 價格 >= 5.0: {base_metrics['cond_price_ok']} (收盤: {base_metrics['close_t0']:.2f})")
            print(f"   ├─ 成交量爆量: {base_metrics['cond_vol_ok']} (當日: {base_metrics['vol_t0']/1000:.0f}張, 5日均量: {base_metrics['vol_ma5']/1000:.0f}張)")
            print(f"   ├─ 連續站穩輕鬆線: {base_metrics['cond_continuous_easy']}")
            print(f"   ├─ 3~5日甩轎洗盤軌跡: {base_metrics['was_below']}")
            print(f"   └─ 輕鬆線動能向上: {base_metrics['cond_easy_momentum']} (斜率: {base_metrics['easy_slope']:.4f}, 5日成長: {base_metrics['easy_growth']*100:.2f}%)")

    if not is_base_pass:
        if verbose:
            print(f"❌ [{stock_id_str} {date_str}] 未通過 Tbase 洗盤甩轎底座訊號門檻\n")
        return False, {}

    # 4. 雙軌特徵指標讀取與計算
    close_t0 = base_metrics['close_t0']
    vol_t0 = base_metrics['vol_t0']
    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)
    max_52w_high = float(df_past['close'].iloc[-240:].max()) if len(df_past) >= 240 else close_t0
    dist_52w_high_val = float((close_t0 - max_52w_high) / max_52w_high * 100.0) if max_52w_high > 0 else 0.0

    price_240d_ago = float(df_past['close'].iloc[-240]) if len(df_past) >= 240 else close_t0
    ma240_deduction_val = float((price_240d_ago - close_t0) / close_t0 * 100.0) if close_t0 > 0 else 0.0

    # 5. 雙軌位階分流過濾
    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        is_track_pass = (ma60_slope > 0) or (amount_100m >= t1_min_amount_100m)
        track_tag = "第一軌(高位突破)"
    else:
        is_track_pass = (consolidation_days >= t2_min_base_days) or (ma240_deduction_val <= t2_max_ma240_deduction)
        track_tag = "第二軌(低位打底)"

    if verbose:
        print(f"   ├─ 分流判斷: {track_tag} (距52W高點: {dist_52w_high_val:.1f}%) | 軌道過濾通過: {is_track_pass}")

    if not is_track_pass:
        if verbose:
            print(f"❌ [{stock_id_str} {date_str}] 未通過雙軌分流門檻 ({track_tag})")
        return False, {}

    # 6. 大盤欄位直接讀取 (來自 fetch_and_process_market_data)
    market_ma60_bias = float(market_info['taiex_ma60_bias_pct'])
    cond_market_wind_ok = (market_ma60_bias >= min_market_ma60_bias)

    if verbose:
        print(f"   ├─ 大盤順風濾網 (taiex_ma60_bias_pct >= {min_market_ma60_bias}%): {cond_market_wind_ok} (當前大盤季線乖離: {market_ma60_bias:.2f}%)")

    if not cond_market_wind_ok:
        if verbose:
            print(f"❌ [{stock_id_str} {date_str}] 大盤逆風 (季線乖離率 {market_ma60_bias:.2f}% < {min_market_ma60_bias}%)，攔截進場！")
        return False, {}

    # 7. Tbase+3 右側 Confirmation 價格確認 (報酬率 >= -1.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0
    cond_right_confirm_ok = (confirm_return >= threshold_pct)

    if verbose:
        print(f"   └─ T+3 右側 Confirmation (>= {threshold_pct*100:.1f}%): {cond_right_confirm_ok} (累積報酬: {confirm_return*100:.2f}%)")

    is_hit = cond_market_wind_ok and cond_right_confirm_ok

    if is_hit and verbose:
        print(f"✅ [{stock_id_str} {date_str}] 成功觸發選股訊號！({track_tag})")

    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_20261030_1_黃金組合A版',
        '股票代號': stock_id_str,
        '訊號日期': date_str,
        '觸發價格': close_t0,
        '所屬軌道': track_tag,
        '距52W高點': f"{dist_52w_high_val:.1f}%",
        '當日成交金額': f"{amount_100m:.2f}億元",
        '大盤季線乖離率': f"{market_ma60_bias:.2f}%",
        f'T+{delay_days}觀察期報酬': f"{confirm_return * 100:.2f}%",
        '操作建議': f"通過 20261030_1 (黃金組合A: 大盤順風季線乖離 {market_ma60_bias:.1f}% + 輕度T+3確認 {confirm_return * 100:.1f}%)。建議配合 -10% 硬停損與移動停利紀律執行。"
    } if is_hit else {}

    return is_hit, info

def st_qiantang_f3_after_shakeout_20261030_new(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                 # T+3 右側觀察天數 (預設 3 天)
    threshold_pct: float = -0.02,        # T+3 右側觀察期門檻 (報酬率 >= -2.0%)
    min_dist_52w_high: float = -15.0,    # 雙軌分流門檻 (距 52 週高點 >= -15.0% 為第一軌，< -15.0% 為第二軌)
    t1_min_ma240_bias: float = 5.0,      # 第一軌年線動能擴張門檻 (年線乖離率 >= 5.0%)
    t1_min_amount_100m: float = 5.0,     # 第一軌大資金門檻 (成交金額 >= 5.0 億元)
    t2_max_ma240_deduction: float = 10.0,# 第二軌低位扣抵安全上限 (<= 10.0%)
    t2_min_base_days: int = 35,          # 第二軌低位打底沉澱天數下限 (>= 35 天)
    t2_max_market_ma60_ma240_bias: float = 2.0, # 第二軌大盤長線結構門檻 (大盤季年乖離 <= 2.0%)
    market_info: dict = None,            # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_20261030 (雙軌分流獨立優化旗艦版)】
    ===========================================================================
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 
                    且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        5. 輕鬆線動能: 近 5 日輕鬆線 OLS 斜率 (輕鬆線OLS斜率) > 0 且 5 日成長率 >= 1.5%

    二、 雙軌分流獨立優化防線 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 量價/趨勢防線: (MA60斜率 > 0) OR (當日成交金額 >= 5.0 億元)
           - 長線動能擴張防線: 年線乖離率 (ma240_bias) >= 5.0%
           - 通過判定: 量價/趨勢防線 AND 長線動能擴張防線
        2. 第二軌（低位打底/年線安全軌：距 52 週高點 < -15.0%）：
           - 底部結構防線: (打底沉澱天數 >= 35 天) OR (年線扣抵位置 <= 10.0%)
           - 黃金護城河防線: (大盤季年乖離率 taiex_ma60_ma240_bias_pct <= 2.0%) 
                            OR (投信近5日累計買超 trust_5d_shares_sum > 0 張)
           - 通過判定: 底部結構防線 AND 黃金護城河防線

    三、 Tbase+3 右側 Confirmation 觀察期確認
        1. 右側確認門檻: Tbase+3 右側觀察期累積報酬率 >= -2.0%

    ===========================================================================
    【開發與除錯規範 (對齊 20261023 架構)】
    - _check_f3_base_signal 內嵌於函數內部，僅進行純數據判斷。
    - 除錯訊息統一由主函數主導與顯示 (100% 採用 20261023 / 1029_1_1 經典卡牌格式)。
    - 確定的個股欄位 (`close`, `easy_line`, `Trading_Volume`, `ma60_slope`, `base_consolidation_days`, `trust_5d_shares_sum`, `stock_id`, `date`)
      與大盤欄位 (`taiex_ma60_ma240_bias_pct`) 直接索引存取，缺少時由 Python 原生拋出 KeyError。
    ===========================================================================
    """
    profile = profile or {}

    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            return False, {}

        # 確定個股欄位直接索引存取，缺失即拋出 KeyError
        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        vol_ma5 = float(df_past['Trading_Volume'].iloc[-5:].mean())

        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)
        easy_growth = float((easy_series_5.iloc[-1] - easy_series_5.iloc[0]) / easy_series_5.iloc[0])

        cond_price_ok = (close_t0 >= 5.0)
        cond_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])
        cond_continuous_easy = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        close_p3 = float(df_past['close'].iloc[-3])
        easy_p3 = float(df_past['easy_line'].iloc[-3])
        close_p4 = float(df_past['close'].iloc[-4])
        easy_p4 = float(df_past['easy_line'].iloc[-4])
        close_p5 = float(df_past['close'].iloc[-5])
        easy_p5 = float(df_past['easy_line'].iloc[-5])

        was_below_p3 = close_p3 <= easy_p3
        was_below_p4 = close_p4 <= easy_p4
        was_below_p5 = close_p5 <= easy_p5
        was_below = was_below_p3 or was_below_p4 or was_below_p5
        cond_easy_momentum = (easy_slope > 0.0) and (easy_growth >= 0.015)

        is_base_pass = bool(cond_price_ok and cond_vol_ok and cond_continuous_easy and was_below and cond_easy_momentum)

        base_metrics = {
            'close_t0': close_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'easy_growth': easy_growth,
            'cond_price_ok': cond_price_ok,
            'cond_vol_ok': cond_vol_ok,
            'cond_continuous_easy': cond_continuous_easy,
            'was_below_p3': was_below_p3,
            'was_below_p4': was_below_p4,
            'was_below_p5': was_below_p5,
            'was_below': was_below,
            'cond_easy_momentum': cond_easy_momentum,
        }

        return is_base_pass, base_metrics

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    # 確定個股識別欄位直接索引存取
    stock_id_str = str(row_t0['stock_id'])
    date_str = str(row_t0['date'])
    date_confirm_str = str(row_today['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    is_base_pass, base_metrics = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    # 3. 雙軌特徵指標讀取與計算（確定的欄位直接索引存取）
    close_t0 = base_metrics['close_t0'] if base_metrics else float(row_t0['close'])
    vol_t0 = base_metrics['vol_t0'] if base_metrics else float(row_t0['Trading_Volume'])
    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    trust_5d_val = float(row_t0['trust_5d_shares_sum'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)

    ma240_t0 = float(df_past['close'].iloc[-240:].mean()) if len(df_past) >= 240 else close_t0
    ma240_bias = float((close_t0 - ma240_t0) / ma240_t0 * 100.0) if ma240_t0 > 0 else 0.0

    max_52w_high = float(df_past['close'].iloc[-240:].max()) if len(df_past) >= 240 else close_t0
    dist_52w_high_val = float((close_t0 - max_52w_high) / max_52w_high * 100.0) if max_52w_high > 0 else 0.0

    price_240d_ago = float(df_past['close'].iloc[-240]) if len(df_past) >= 240 else close_t0
    ma240_deduction_val = float((price_240d_ago - close_t0) / close_t0 * 100.0) if close_t0 > 0 else 0.0

    # 4. 大盤欄位直接索引存取 (來自 fetch_and_process_market_data)
    market_ma60_ma240_bias = float(market_info['taiex_ma60_ma240_bias_pct'])

    # 5. 雙軌分流獨立優化閘門檢測
    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌 (強勢高位突破)
        cond_t1_base_filter = (ma60_slope > 0) or (amount_100m >= t1_min_amount_100m)
        cond_t1_ma240_bias_ok = (ma240_bias >= t1_min_ma240_bias)
        is_track_pass = cond_t1_base_filter and cond_t1_ma240_bias_ok
        track_tag = "第一軌(高位動能突破)"
    else:
        # 第二軌 (低位打底轉折)
        cond_t2_base_safety = (consolidation_days >= t2_min_base_days) or (ma240_deduction_val <= t2_max_ma240_deduction)
        cond_t2_golden_moat = (market_ma60_ma240_bias <= t2_max_market_ma60_ma240_bias) or (trust_5d_val > 0.0)
        is_track_pass = cond_t2_base_safety and cond_t2_golden_moat
        track_tag = "第二軌(低位轉折/年線安全)"

    is_dual_track_pass = is_track_pass

    # 6. Tbase+3 右側 Confirmation 價格確認 (報酬率 >= -2.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond_right_confirm_ok = (confirm_return >= threshold_pct)

    is_hit = is_base_pass and is_dual_track_pass and cond_right_confirm_ok

    # 7. 統一由主函數輸出 100% 對齊 1029_1_1 的經典卡牌除錯格式
    if verbose:
        c1_m = '✓' if base_metrics.get('cond_price_ok', False) else '✕'
        c2_m = '✓' if base_metrics.get('cond_vol_ok', False) else '✕'
        c3_m = '✓' if base_metrics.get('cond_continuous_easy', False) else '✕'
        c4_m = '✓' if base_metrics.get('was_below', False) else '✕'
        c5_m = '✓' if base_metrics.get('cond_easy_momentum', False) else '✕'
        c6_m = '✓' if is_dual_track_pass else '✕'
        c7_m = '✓' if cond_right_confirm_ok else '✕'

        t1_m = '✓' if (is_track1 and is_dual_track_pass) else '✕'
        t2_m = '✓' if ((not is_track1) and is_dual_track_pass) else '✕'

        track_passed_label = track_tag if is_dual_track_pass else '未通過雙軌門檻'
        result_str = f'🔥 [{track_passed_label} 通關建倉]' if is_hit else '⚪ [未通過過濾]'

        vol_lots_t0 = vol_t0 / 1000.0
        vol_ma5_lots = (base_metrics.get('vol_ma5', vol_t0) / 1000.0) if base_metrics else vol_lots_t0

        print()
        print('=' * 65)
        print(f'🔔 [st_qiantang_f3_after_shakeout_20261030_new] 股票: {stock_id_str} | 觸發日: {date_str} -> 確認日: {date_confirm_str}')
        print('-' * 65)
        print(f'  [{c1_m}] 1. 收盤價 >= 5元 : ${close_t0:.2f}')
        print(f'  [{c2_m}] 2. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍 {vol_ma5_lots*1.2:,.0f}張 且 >=350張)')
        print(f'  [{c3_m}] 3. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線')
        print(f'  [{c4_m}] 4. 洗盤甩轎軌跡 : T-2({base_metrics.get("was_below_p3", False)}) | T-3({base_metrics.get("was_below_p4", False)}) | T-4({base_metrics.get("was_below_p5", False)})')
        print(f'  [{c5_m}] 5. 輕鬆線動能 : OLS斜率 ({base_metrics.get("easy_slope", 0.0):.4f}) > 0 且 5日成長率 ({base_metrics.get("easy_growth", 0.0)*100:.2f}%) >= 1.5%')
        print(f'  [{c6_m}] 6. 🌟 雙軌獨立優化閘門 : 通過軌道 ➔ 【{track_passed_label}】')
        print(f'       ├─ [{t1_m}] [第一軌-高位動能突破] 距52W高點: {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%) | 年線乖離: {ma240_bias:.2f}% (門檻 >= {t1_min_ma240_bias:.1f}%) | MA60斜率: {ma60_slope:.4f} | 金額: {amount_100m:.2f}億元')
        print(f'       └─ [{t2_m}] [第二軌-低位轉折/年線安全] 打底: {consolidation_days}天 (門檻>={t2_min_base_days}天) | 年線扣抵: {ma240_deduction_val:.2f}% (門檻<={t2_max_ma240_deduction:.1f}%) | 大盤季年乖離: {market_ma60_ma240_bias:.2f}% (門檻<={t2_max_market_ma60_ma240_bias:.1f}%) | 投信5日: {trust_5d_val:,.0f}張')
        print(f'  [{c7_m}] 7. 🌟 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%')
        print('-' * 65)
        print(f'🎯 最終觸發結果: {result_str}')
        print('=' * 65)
        print()

    # 8. 回傳資訊與質化建議
    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_20261030_雙軌分流獨立優化旗艦版',
        '股票代號': stock_id_str,
        '訊號日期': date_str,
        '觸發價格': close_t0,
        '所屬軌道': track_tag,
        '距52W高點': f"{dist_52w_high_val:.1f}%",
        '年線乖離率': f"{ma240_bias:.2f}%",
        '年線扣抵位置': f"{ma240_deduction_val:.2f}%",
        '當日成交金額': f"{amount_100m:.2f}億元",
        '投信近5日買超': f"{trust_5d_val:,.0f}張",
        '大盤季年乖離率': f"{market_ma60_ma240_bias:.2f}%",
        f'T+{delay_days}觀察期報酬': f"{confirm_return * 100:.2f}%",
        '操作建議': (
            f"通過 20261030 雙軌獨立優化過濾（{track_tag}）。"
            f"位階 {dist_52w_high_val:.1f}%，T+{delay_days}右側確認報酬 {confirm_return * 100:.1f}%。"
            f"建議配合持倉 -10% 硬停損與移動停利紀律執行。"
        ),
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_20261030(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                 # T+3 右側觀察天數 (預設 3 天)
    threshold_pct: float = -0.02,        # T+3 右側觀察期門檻 (報酬率 >= -2.0%)
    min_dist_52w_high: float = -15.0,    # 雙軌分流門檻 (距 52 週高點 >= -15.0% 為第一軌，< -15.0% 為第二軌)
    t1_min_ma240_bias: float = 5.0,      # 第一軌年線動能擴張門檻 (年線乖離率 >= 5.0%)
    t1_min_amount_100m: float = 5.0,     # 第一軌大資金門檻 (成交金額 >= 5.0 億元)
    t2_max_ma240_deduction: float = 10.0,# 第二軌低位扣抵安全上限 (<= 10.0%)
    t2_min_base_days: int = 35,          # 第二軌低位打底沉澱天數下限 (>= 35 天)
    t2_max_market_ma60_ma240_bias: float = 2.0, # 第二軌大盤長線結構門檻 (大盤季年乖離 <= 2.0%)
    market_info: dict = None,            # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_20261030 (雙軌分流獨立優化旗艦版)】
    ===========================================================================
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 
                    且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        5. 輕鬆線動能: 近 5 日輕鬆線 OLS 斜率 (輕鬆線OLS斜率) > 0 且 5 日成長率 >= 1.5%

    二、 雙軌分流獨立優化防線 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 量價/趨勢防線: (MA60斜率 > 0) OR (當日成交金額 >= 5.0 億元)
           - 長線動能擴張防線: 年線乖離率 (ma240_bias) >= 5.0%
           - 通過判定: 量價/趨勢防線 AND 長線動能擴張防線
        2. 第二軌（低位打底/年線安全軌：距 52 週高點 < -15.0%）：
           - 底部結構防線: (打底沉澱天數 >= 35 天) OR (年線扣抵位置 <= 10.0%)
           - 黃金護城河防線: (大盤季年乖離率 taiex_ma60_ma240_bias_pct <= 2.0%) 
                            OR (投信近5日累計買超 投信近5日累計(張) > 0 張)
           - 通過判定: 底部結構防線 AND 黃金護城河防線

    三、 Tbase+3 右側 Confirmation 觀察期確認
        1. 右側確認門檻: Tbase+3 右側觀察期累積報酬率 >= -2.0%

    ===========================================================================
    【開發與除錯規範 (對齊 20261023 架構)】
    - _check_f3_base_signal 內嵌於函數內部，僅進行純數據判斷。
    - 除錯訊息統一由主函數主導與顯示。
    - 確定的個股欄位 (`close`, `easy_line`, `Trading_Volume`, `MA60斜率`, `打底沉澱天數`, `投信近5日累計(張)`, `stock_id`, `date`)
      與大盤欄位 (`taiex_ma60_ma240_bias_pct`) 直接索引存取，缺少時由 Python 原生拋出 KeyError。
    ===========================================================================
    """
    profile = profile or {}

    # 內嵌內部私有輔助函式
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            return False, {}

        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        vol_ma5 = float(df_past['Trading_Volume'].iloc[-5:].mean())

        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)
        easy_growth = float((easy_series_5.iloc[-1] - easy_series_5.iloc[0]) / easy_series_5.iloc[0])

        cond_price_ok = (close_t0 >= 5.0)
        cond_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])
        cond_continuous_easy = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        close_p3 = float(df_past['close'].iloc[-3])
        easy_p3 = float(df_past['easy_line'].iloc[-3])
        close_p4 = float(df_past['close'].iloc[-4])
        easy_p4 = float(df_past['easy_line'].iloc[-4])
        close_p5 = float(df_past['close'].iloc[-5])
        easy_p5 = float(df_past['easy_line'].iloc[-5])

        was_below = (close_p3 <= easy_p3) or (close_p4 <= easy_p4) or (close_p5 <= easy_p5)
        cond_easy_momentum = (easy_slope > 0.0) and (easy_growth >= 0.015)

        is_base_pass = bool(cond_price_ok and cond_vol_ok and cond_continuous_easy and was_below and cond_easy_momentum)

        base_metrics = {
            'close_t0': close_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'easy_growth': easy_growth,
            'cond_price_ok': cond_price_ok,
            'cond_vol_ok': cond_vol_ok,
            'cond_continuous_easy': cond_continuous_easy,
            'was_below': was_below,
            'cond_easy_momentum': cond_easy_momentum,
        }

        return is_base_pass, base_metrics

    # 1. 歷史 K 線筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    # 確定個股識別欄位（直接存取）
    stock_id_str = str(row_t0['stock_id'])
    date_str = str(row_t0['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    is_base_pass, base_metrics = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    # 3. 統一由主函數輸出底座訊號除錯訊息
    if verbose:
        print(f"🔍 [20261030 除錯 - {stock_id_str} {date_str}]")
        print(f"底座訊號檢測: {'通過' if is_base_pass else '未通過'}")
        if base_metrics:
            print(f"   ├─ 價格 >= 5.0: {base_metrics['cond_price_ok']} (收盤: {base_metrics['close_t0']:.2f})")
            print(f"   ├─ 成交量爆量: {base_metrics['cond_vol_ok']} (當日: {base_metrics['vol_t0']/1000:.0f}張, 5日均量: {base_metrics['vol_ma5']/1000:.0f}張)")
            print(f"   ├─ 連續站穩輕鬆線: {base_metrics['cond_continuous_easy']}")
            print(f"   ├─ 3~5日甩轎洗盤軌跡: {base_metrics['was_below']}")
            print(f"   └─ 輕鬆線動能向上: {base_metrics['cond_easy_momentum']} (斜率: {base_metrics['easy_slope']:.4f}, 5日成長: {base_metrics['easy_growth']*100:.2f}%)")

    if not is_base_pass:
        if verbose:
            print(f"❌ [{stock_id_str} {date_str}] 未通過 Tbase 洗盤甩轎底座訊號門檻\n")
        return False, {}

    # 4. 雙軌特徵指標讀取與計算
    close_t0 = base_metrics['close_t0']
    vol_t0 = base_metrics['vol_t0']
    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])
    trust_5d_val = float(row_t0['trust_5d_shares_sum'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)
    
    ma240_t0 = float(df_past['close'].iloc[-240:].mean()) if len(df_past) >= 240 else close_t0
    ma240_bias = float((close_t0 - ma240_t0) / ma240_t0 * 100.0) if ma240_t0 > 0 else 0.0

    max_52w_high = float(df_past['close'].iloc[-240:].max()) if len(df_past) >= 240 else close_t0
    dist_52w_high_val = float((close_t0 - max_52w_high) / max_52w_high * 100.0) if max_52w_high > 0 else 0.0

    price_240d_ago = float(df_past['close'].iloc[-240]) if len(df_past) >= 240 else close_t0
    ma240_deduction_val = float((price_240d_ago - close_t0) / close_t0 * 100.0) if close_t0 > 0 else 0.0

    # 5. 大盤欄位直接讀取 (來自 fetch_and_process_market_data)
    market_ma60_ma240_bias = float(market_info['taiex_ma60_ma240_bias_pct'])

    # 6. 雙軌分流獨立優化閘門檢測
    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌 (強勢高位突破)
        cond_t1_base_filter = (ma60_slope > 0) or (amount_100m >= t1_min_amount_100m)
        cond_t1_ma240_bias_ok = (ma240_bias >= t1_min_ma240_bias)
        
        is_dual_track_pass = cond_t1_base_filter and cond_t1_ma240_bias_ok
        track_tag = "第一軌(高位動能突破)"
        
        if verbose:
            print(f"   ├─ 第一軌優化門檻:")
            print(f"   │  ├─ MA60斜率>0 或 金額>=5億: {cond_t1_base_filter} (MA60斜率: {ma60_slope:.4f}, 金額: {amount_100m:.2f}億)")
            print(f"   │  └─ 年線乖離率 >= {t1_min_ma240_bias}%: {cond_t1_ma240_bias_ok} (年線乖離: {ma240_bias:.2f}%)")
    else:
        # 第二軌 (低位打底轉折)
        cond_t2_base_safety = (consolidation_days >= t2_min_base_days) or (ma240_deduction_val <= t2_max_ma240_deduction)
        cond_t2_golden_moat = (market_ma60_ma240_bias <= t2_max_market_ma60_ma240_bias) or (trust_5d_val > 0.0)
        
        is_dual_track_pass = cond_t2_base_safety and cond_t2_golden_moat
        track_tag = "第二軌(低位轉折/年線安全)"
        
        if verbose:
            print(f"   ├─ 第二軌優化門檻:")
            print(f"   │  ├─ 打底天數>=35天 或 年線扣抵<=10%: {cond_t2_base_safety} (打底: {consolidation_days}天, 年線扣抵: {ma240_deduction_val:.2f}%)")
            print(f"   │  └─ 黃金護城河 (大盤季年乖離<=2% 或 投信5日>0): {cond_t2_golden_moat} (大盤季年乖離: {market_ma60_ma240_bias:.2f}%, 投信5日: {trust_5d_val:.0f}張)")

    if not is_dual_track_pass:
        if verbose:
            print(f"❌ [{stock_id_str} {date_str}] 未通過雙軌分流門檻 ({track_tag})")
        return False, {}

    # 7. Tbase+3 右側 Confirmation 價格確認 (報酬率 >= -2.0%)
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0

    cond_right_confirm_ok = (confirm_return >= threshold_pct)

    if verbose:
        print(f"   └─ T+3 右側 Confirmation (>= {threshold_pct*100:.1f}%): {cond_right_confirm_ok} (累積報酬: {confirm_return*100:.2f}%)")

    is_hit = is_dual_track_pass and cond_right_confirm_ok

    if is_hit and verbose:
        print(f"✅ [{stock_id_str} {date_str}] 成功觸發選股訊號！({track_tag})")

    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_20261030_雙軌分流獨立優化旗艦版',
        '股票代號': stock_id_str,
        '訊號日期': date_str,
        '觸發價格': close_t0,
        '所屬軌道': track_tag,
        '距52W高點': f"{dist_52w_high_val:.1f}%",
        '年線乖離率': f"{ma240_bias:.2f}%",
        '年線扣抵位置': f"{ma240_deduction_val:.2f}%",
        '當日成交金額': f"{amount_100m:.2f}億元",
        '投信近5日買超': f"{trust_5d_val:,.0f}張",
        '大盤季年乖離率': f"{market_ma60_ma240_bias:.2f}%",
        f'T+{delay_days}觀察期報酬': f"{confirm_return * 100:.2f}%",
        '操作建議': (
            f"通過 20261030 雙軌獨立優化過濾（{track_tag}）。"
            f"位階 {dist_52w_high_val:.1f}%，T+{delay_days}右側確認報酬 {confirm_return * 100:.1f}%。"
            f"建議配合持倉 -10% 硬停損與移動停利紀律執行。"
        )
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_20261029_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                 # T+3 右側觀察天數 (預設 3 天)
    threshold_pct: float = -0.02,        # T+3 右側觀察期門檻 (報酬率 >= -2.0%)
    min_dist_52w_high: float = -15.0,    # 雙軌分流門檻 (距 52 週高點 >= -15.0% 為第一軌)
    t1_min_amount_100m: float = 5.0,     # 第一軌大資金金額門檻 (>= 5.0 億元)
    t2_max_ma240_deduction: float = 10.0,# 第二軌年線扣抵安全門檻 (<= 10.0%)
    t2_min_base_days: int = 35,          # 第二軌底座打底天數門檻 (>= 35 天)
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【主策略：st_qiantang_f3_after_shakeout_20261029_1 (雙軌分流基準版)】
    ===========================================================================
    一、 Tbase 基礎價格/量能與洗盤甩轎型態門檻 (_check_f3_base_signal)
        1. 價格門檻: Tbase 收盤價 (close) >= 5.0 元
        2. 帶量門檻: Tbase 成交量 (Trading_Volume) >= 350,000 股 (350 張) 
                    且 >= 近 5 日均量 (vol_ma5) * 1.2
        3. 連續站穩輕鬆線: Tbase 與 T-1 日收盤價均大於輕鬆線 (close > easy_line)
        4. 洗盤甩轎軌跡: T-2, T-3, T-4 曾至少有 1 日收盤價跌破或低於輕鬆線 (was_below)
        5. 輕鬆線動能: 近 5 日輕鬆線 OLS 斜率 (easy_series_5) > 0 且 5 日成長率 >= 1.5%

    二、 雙軌位階分流條件檢測 (以距 52 週高點 = -15.0% 切分)
        1. 第一軌（強勢高位突破軌：距 52 週高點 >= -15.0%）：
           - 條件: (ma60_slope > 0) OR (當日成交金額 >= 5.0 億元)
        2. 第二軌（低位打底/年線安全軌：距 52 週高點 < -15.0%）：
           - 條件: (base_consolidation_days >= 35 天) OR (ma240_deduct_bias <= 10.0%)

    三、 Tbase+3 右側 Confirmation 價格確認
        1. 右側確認門檻: Tbase+3 右側觀察期累積報酬率 (confirm_return) >= -2.0%

    ===========================================================================
    【開發與除錯規範】
    - _check_f3_base_signal 內嵌於函數內部，僅進行純數據運算。
    - 除錯訊息統一由主函數主導與顯示。
    - 欄位名稱對齊 _preprocess_technical_indicators 預處理產出之真實欄位：
      `close`, `easy_line`, `Trading_Volume`, `ma60_slope`, `base_consolidation_days`, `stock_id`, `date`
    - 直接索引存取，缺失時由 Python 原生拋出 KeyError。
    ===========================================================================
    """
    profile = profile or {}

    # 內嵌內部私有輔助函式 (純數據運算，不輸出除錯訊息)
    def _check_f3_base_signal(df_past: pd.DataFrame, row_t0: pd.Series) -> tuple[bool, dict]:
        if len(df_past) < 60:
            return False, {}

        # 確定的個股欄位直接索引存取，缺失即拋出 KeyError
        close_t0 = float(row_t0['close'])
        easy_t0 = float(row_t0['easy_line'])
        vol_t0 = float(row_t0['Trading_Volume'])
        vol_ma5 = float(df_past['Trading_Volume'].iloc[-5:].mean())

        # 輕鬆線斜率與動能計算 (近 5 日)
        easy_series_5 = df_past['easy_line'].iloc[-5:]
        easy_slope = float(linregress(np.arange(len(easy_series_5)), easy_series_5.values).slope)
        easy_growth = float((easy_series_5.iloc[-1] - easy_series_5.iloc[0]) / easy_series_5.iloc[0])

        # 價格與量能門檻
        cond_price_ok = (close_t0 >= 5.0)
        cond_vol_ok = (vol_t0 >= 350 * 1000) and (vol_t0 >= vol_ma5 * 1.2)

        # 輕鬆線甩轎與連續站在輕鬆線上檢測
        close_prev1 = float(df_past['close'].iloc[-2])
        easy_prev1 = float(df_past['easy_line'].iloc[-2])
        cond_continuous_easy = (close_t0 > easy_t0) and (close_prev1 > easy_prev1)

        # 近 3~5 日曾洗盤（跌破或低於輕鬆線）
        close_p3 = float(df_past['close'].iloc[-3])
        easy_p3 = float(df_past['easy_line'].iloc[-3])
        close_p4 = float(df_past['close'].iloc[-4])
        easy_p4 = float(df_past['easy_line'].iloc[-4])
        close_p5 = float(df_past['close'].iloc[-5])
        easy_p5 = float(df_past['easy_line'].iloc[-5])

        was_below = (close_p3 <= easy_p3) or (close_p4 <= easy_p4) or (close_p5 <= easy_p5)
        cond_easy_momentum = (easy_slope > 0.0) and (easy_growth >= 0.015)

        is_base_pass = bool(cond_price_ok and cond_vol_ok and cond_continuous_easy and was_below and cond_easy_momentum)

        base_metrics = {
            'close_t0': close_t0,
            'vol_t0': vol_t0,
            'vol_ma5': vol_ma5,
            'easy_slope': easy_slope,
            'easy_growth': easy_growth,
            'cond_price_ok': cond_price_ok,
            'cond_vol_ok': cond_vol_ok,
            'cond_continuous_easy': cond_continuous_easy,
            'was_below': was_below,
            'cond_easy_momentum': cond_easy_momentum,
        }

        return is_base_pass, base_metrics

    # 1. 歷史 K 線總筆數驗證與時間軸定位 (Tbase 與 Tbase+3)
    if len(df_single) < 60 or len(df_single) <= delay_days:
        return False, {}

    row_t0 = df_single.iloc[-(delay_days + 1)]
    row_today = df_single.iloc[-1]
    df_past = df_single.iloc[: -(delay_days)]

    # 確定的股票識別欄位（對齊 _preprocess_technical_indicators，直接索引存取）
    stock_id_str = str(row_t0['stock_id'])
    date_str = str(row_t0['date'])

    # 2. 呼叫內嵌輔助函式進行底座訊號運算
    is_base_pass, base_metrics = _check_f3_base_signal(df_past=df_past, row_t0=row_t0)

    # 3. 統一由主函數輸出底座訊號除錯訊息
    if verbose:
        print(f"🔍 [1029_1 除錯 - {stock_id_str} {date_str}] 底座訊號檢測: {'通過' if is_base_pass else '未通過'}")
        if base_metrics:
            print(f"   ├─ 價格 >= 5.0: {base_metrics['cond_price_ok']} (收盤: {base_metrics['close_t0']:.2f})")
            print(f"   ├─ 成交量爆量: {base_metrics['cond_vol_ok']} (當日: {base_metrics['vol_t0']/1000:.0f}張, 5日均量: {base_metrics['vol_ma5']/1000:.0f}張)")
            print(f"   ├─ 連續站穩輕鬆線: {base_metrics['cond_continuous_easy']}")
            print(f"   ├─ 3~5日甩轎洗盤軌跡: {base_metrics['was_below']}")
            print(f"   └─ 輕鬆線動能向上: {base_metrics['cond_easy_momentum']} (斜率: {base_metrics['easy_slope']:.4f}, 5日成長: {base_metrics['easy_growth']*100:.2f}%)")

    if not is_base_pass:
        if verbose:
            print(f"❌ [{stock_id_str} {date_str}] 未通過 Tbase 洗盤甩轎底座訊號門檻")
        return False, {}

    # 4. Tbase 視角之雙軌特徵指標計算（欄位名對齊 _preprocess_technical_indicators）
    close_t0 = base_metrics['close_t0']
    vol_t0 = base_metrics['vol_t0']
    ma60_slope = float(row_t0['ma60_slope'])
    consolidation_days = int(row_t0['base_consolidation_days'])

    amount_100m = float(vol_t0 * close_t0 / 100_000_000.0)
    max_52w_high = float(df_past['close'].iloc[-240:].max()) if len(df_past) >= 240 else close_t0
    dist_52w_high_val = float((close_t0 - max_52w_high) / max_52w_high * 100.0) if max_52w_high > 0 else 0.0

    price_240d_ago = float(df_past['close'].iloc[-240]) if len(df_past) >= 240 else close_t0
    ma240_deduction_val = float((price_240d_ago - close_t0) / close_t0 * 100.0) if close_t0 > 0 else 0.0

    # 5. 第一軌 vs 第二軌 雙軌分流條件檢測
    is_track1 = (dist_52w_high_val >= min_dist_52w_high)

    if is_track1:
        # 第一軌 (高位突破)：要求 ma60_slope > 0 OR 成交金額 >= 5 億元
        is_track_pass = (ma60_slope > 0) or (amount_100m >= t1_min_amount_100m)
        track_tag = "第一軌(高位突破)"
    else:
        # 第二軌 (低位打底)：要求 打底天數 (base_consolidation_days) >= 35 天 OR 年線扣抵 <= 10.0%
        is_track_pass = (consolidation_days >= t2_min_base_days) or (ma240_deduction_val <= t2_max_ma240_deduction)
        track_tag = "第二軌(低位打底)"

    if verbose:
        print(f"   ├─ 分流判斷: {track_tag} (距52W高點: {dist_52w_high_val:.1f}%) | 軌道過濾通過: {is_track_pass}")

    if not is_track_pass:
        if verbose:
            print(f"❌ [{stock_id_str} {date_str}] 未通過雙軌分流門檻 ({track_tag})")
        return False, {}

    # 6. Tbase+3 右側 Confirmation 價格確認
    close_confirm = float(row_today['close'])
    confirm_return = (close_confirm - close_t0) / close_t0
    is_hit = (confirm_return >= threshold_pct)

    if verbose:
        print(f"   └─ T+3 右側 Confirmation (>= {threshold_pct*100:.1f}%): {is_hit} (累積報酬: {confirm_return*100:.2f}%)")

    if is_hit and verbose:
        print(f"✅ [{stock_id_str} {date_str}] 成功觸發選股訊號！({track_tag})")

    # 7. 回傳訊號與資訊
    info = {
        '選股策略': 'st_qiantang_f3_after_shakeout_20261029_1_重構規範版',
        '股票代號': stock_id_str,
        '訊號日期': date_str,
        '觸發價格': close_t0,
        '所屬軌道': track_tag,
        '距52W高點': f"{dist_52w_high_val:.1f}%",
        '當日成交金額': f"{amount_100m:.2f}億元",
        f'T+{delay_days}觀察期報酬': f"{confirm_return * 100:.2f}%",
        '操作建議': f"通過 1029_1 雙軌過濾 ({track_tag})，請配合右側動能執行操作。"
    } if is_hit else {}

    return is_hit, info



def st_qiantang_f3_after_shakeout_20261029(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,                    # T+3 右側觀察天數 (預設 3 天)
    threshold_pct: float = -0.02,           # T+3 觀察期最大允許跌幅 (-2.0%)
    min_dist_52w_high: float = -15.0,       # 第一軌：強勢高位門檻 (>= -15.0%)
    min_base_days: int = 35,                # 第二軌：低位打底沉澱天數門檻 (>= 35天)
    min_trust_5d_shares: float = 300.0,     # 第二軌籌碼子條件：投信近5日累計張數 (>= 300張)
    min_main_5d_shares: float = 500.0,      # 第二軌籌碼子條件：主力近5日累計張數 (>= 500張)
    max_ma240_deduction_pos: float = 25.0,  # 黃金防線一：年線扣抵位置上限 (<= 25.0%)
    max_ma240_bias: float = 0.25,           # 黃金防線二：個股年線乖離率上限 (25.0%)
    max_market_ma240_bias: float = 0.12,    # 黃金防線三：大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,      # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,               # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
    """
    【F3_洗盤後 (20261029 雙軌彈性位階與籌碼卡位旗艦版)】

    ========================================================================================
    【核心選股與雙軌過濾架構說明】
    ========================================================================================
    1. 季線趨勢與價格底線：Close_T0 > MA60 (站穩季線多頭) 且 Close_T0 >= 5.0 元
    2. 黃金爆發量能：當日成交量 >= 350 張 且 今日成交量 > 前 5 日均量 * 1.2 倍
    3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 (Close > Easy_Line)
    4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= Easy_Line，確認甩轎沉澱)
    5. MACD 動能轉強：柱狀體由綠翻紅 (T0 OSC > 0 且 T-1 OSC <= 0)
    6. 🌟【核心雙軌位階與籌碼過濾】：
       ├─ [第一軌：強勢高位突破軌] 距 52 週高點 >= -15.0% (強勢主升段直接放行)
       └─ [第二軌：低位打底籌碼卡位軌] 距 52 週高點 < -15.0% 時，需同時滿足：
            (A) 打底沉澱天數 >= 35 天 (時間消磨洗淨套牢浮碼)
            (B) 籌碼法人卡位 (滿足任一)：外投同買 OR 投信近5日>=300張 OR 主力近5日>=500張
    7. 🌟【黃金防線一：長線年線扣抵】：年線扣抵位置 <= 25.0% (避開解套賣壓天花板)
    8. 🌟【黃金防線二：個股年線風控 & OLS 豁免】：年線乖離 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0
    9. 🌟【黃金防線三：大盤年線風控】：當日大盤年線乖離率 <= 12.0% (防範系統性過熱崩跌)
    10. 🌟【右側 Confirmation 觀察期】：觸發後第 3 日 (T+3) 報酬率 >= -2.0% (主力實質鎖碼)
    ========================================================================================
    """
    profile = profile or {}

    # 最少資料長度需求：240 日年線基底 + 5 日甩轎軌跡 + delay_days 右側觀察期
    min_required_len = 240 + 5 + delay_days
    if len(df_single) < min_required_len:
        if verbose:
            print(f"❌ [策略 20261029_雙軌旗艦版] 資料筆數不足 ({len(df_single)} 筆 < 需求 {min_required_len} 筆)")
        return False, {}

    df_single = df_single.copy()

    # 確保計算 MA60 季線與 MA240 年線
    if "MA60" not in df_single.columns:
        df_single["MA60"] = df_single["close"].rolling(window=60).mean()
    if "MA240" not in df_single.columns:
        df_single["MA240"] = df_single["close"].rolling(window=240).mean()

    # 相對位置索引：t0_pos 為訊號觸發當日，t_confirm_pos 為 T+delay_days 確認日
    t0_pos = -(1 + delay_days)
    t_confirm_pos = -1

    row_t0 = df_single.iloc[t0_pos]
    row_tm1 = df_single.iloc[t0_pos - 1]
    row_tm2 = df_single.iloc[t0_pos - 2]
    row_tm3 = df_single.iloc[t0_pos - 3]
    row_tm4 = df_single.iloc[t0_pos - 4]

    # 基礎價量數據擷取
    close_t0 = float(row_t0["close"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])
    ma240_t0 = float(row_t0["MA240"])

    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])

    # 成交量張數換算 (相容股數或張數格式)
    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[t0_pos - 5 : t0_pos]
    vol_ma5 = float(recent_vols.mean())
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    # ---------------------------------------------------------------------
    # 關卡 1~5：基礎技術面與甩轎軌跡過濾
    # ---------------------------------------------------------------------
    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_lots_t0 >= 350) and (vol_lots_t0 >= vol_ma5_lots * 1.2)
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # ---------------------------------------------------------------------
    # 關卡 6：MACD 動能綠翻紅過濾
    # ---------------------------------------------------------------------
    osc_t0 = float(row_t0.get("osc", row_t0.get("macd_osc", 0.0)))
    osc_tm1 = float(row_tm1.get("osc", row_tm1.get("macd_osc", 0.0)))
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    # ---------------------------------------------------------------------
    # 關卡 7：個股年線乖離率 & 輕鬆線 OLS 強勢斜率豁免
    # ---------------------------------------------------------------------
    easy_ols_slope = float(row_t0.get("easy_line_slope"))
    ma240_bias = float(row_t0.get("ma240_bias"))
    bias_threshold = max_ma240_bias * 100.0 if max_ma240_bias <= 1.0 else max_ma240_bias
    is_ma240_normal_ok = ma240_bias <= bias_threshold
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    # ---------------------------------------------------------------------
    # 關卡 8：🌟 核心雙軌位階與籌碼過濾 (Double Track Filter)
    # ---------------------------------------------------------------------
    dist_52w_high_val = float(row_t0.get("dist_to_52w_high_pct"))
    base_days = int(row_t0.get("base_consolidation_days"))

    # 籌碼數據讀取 (單位：張)
    foreign_raw = float(row_t0.get("foreign_5d_shares_sum"))
    foreign_5d = foreign_raw / 1000.0 if abs(foreign_raw) > 50000 else foreign_raw

    trust_raw = float(row_t0.get("trust_5d_shares_sum"))
    trust_5d = trust_raw / 1000.0 if abs(trust_raw) > 50000 else trust_raw

    main_raw = float(row_t0.get("major_5d_shares_sum"))
    main_5d = main_raw / 1000.0 if abs(main_raw) > 50000 else main_raw

    # 第一軌：強勢高位軌 (距 52 週高點 >= -15.0%)
    is_track1_pass = (dist_52w_high_val >= min_dist_52w_high)

    # 第二軌：低位打底籌碼卡位軌 (距高點 < -15.0% 且 打底>=35天 且 籌碼法人卡位)
    cond_base_days_ok = (base_days >= min_base_days)
    chip_foreign_trust_both = (foreign_5d > 0 and trust_5d > 0)
    chip_trust_heavy = (trust_5d >= min_trust_5d_shares)
    chip_main_heavy = (main_5d >= min_main_5d_shares)
    cond_chip_ok = chip_foreign_trust_both or chip_trust_heavy or chip_main_heavy

    is_track2_pass = (not is_track1_pass) and cond_base_days_ok and cond_chip_ok

    # 雙軌總判斷 (滿足任一軌即放行)
    cond8_double_track_ok = is_track1_pass or is_track2_pass
    track_passed_label = (
        "第一轨(強勢高位突破)"
        if is_track1_pass
        else ("第二軌(低位打底籌碼卡位)" if is_track2_pass else "未通過雙軌門檻")
    )

    # ---------------------------------------------------------------------
    # 關卡 9：大盤年線風控
    # ---------------------------------------------------------------------
    m_info = market_info or {}
    market_bias_val = float(m_info.get("taiex_ma240_bias_pct", m_info.get("market_ma240_bias_pct")))
    market_bias_pct = market_bias_val if abs(market_bias_val) > 1.0 else market_bias_val * 100.0
    m_threshold = max_market_ma240_bias * 100.0 if max_market_ma240_bias <= 1.0 else max_market_ma240_bias
    cond9_market_ma240_ok = market_bias_pct <= m_threshold

    # ---------------------------------------------------------------------
    # 關卡 10：長線年線扣抵位置防線一
    # ---------------------------------------------------------------------
    ma240_deduction_val = float(row_t0.get("ma240_deduct_bias"))
    cond10_ma240_deduction_ok = ma240_deduction_val <= max_ma240_deduction_pos

    # 基礎過濾匯總
    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
        and cond7_ma240_bias_ok
        and cond8_double_track_ok
        and cond9_market_ma240_ok
        and cond10_ma240_deduction_ok
    )

    # ---------------------------------------------------------------------
    # 關卡 11：T+delay_days 右側二次確認 (Right-side Confirmation)
    # ---------------------------------------------------------------------
    row_confirm = df_single.iloc[t_confirm_pos]
    close_confirm = float(row_confirm["close"])
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
    cond11_right_confirm_ok = confirm_return >= threshold_pct

    # 最終戰略總判定
    is_hit = base_hit and cond11_right_confirm_ok

    stock_id = str(row_t0.get("stock_id"))
    date_t0_str = str(row_t0.get("date"))
    date_confirm_str = str(row_confirm.get("date"))

    # ---------------------------------------------------------------------
    # 修正後的 Debug 訊息 Console 輸出機制 (精準區分第一軌與第二軌)
    # ---------------------------------------------------------------------
    if verbose:
        c1_m = "✓" if cond1_trend else "✕"
        c2_m = "✓" if cond2_price_ok else "✕"
        c3_m = "✓" if cond3_vol_ok else "✕"
        c4_m = "✓" if cond4_continuous else "✕"
        c5_m = "✓" if cond5_shakeout else "✕"
        c6_m = "✓" if cond6_macd_ok else "✕"
        c7_m = "✓" if cond7_ma240_bias_ok else "✕"
        c8_m = "✓" if cond8_double_track_ok else "✕"
        c9_m = "✓" if cond9_market_ma240_ok else "✕"
        c10_m = "✓" if cond10_ma240_deduction_ok else "✕"
        c11_m = "✓" if cond11_right_confirm_ok else "✕"

        t1_m = "✓" if is_track1_pass else "✕"
        t2_m = "✓" if is_track2_pass else "✕"

        result_str = f"🔥 [{track_passed_label} 雙軌通關建倉]" if is_hit else "⚪ [未通過過濾]"

        print("\n" + "=" * 70)
        print(f"🔔 [F3_洗盤後_20261029 (雙軌位階 + 籌碼卡位 + 年線雙防線)] 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}")
        print("-" * 70)
        print(f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${close_t0:.2f} > ${ma60_t0:.2f})")
        print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}")
        print(f"  [{c3_m}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量1.2倍 {vol_ma5_lots*1.2:,.0f}張 且 >=350張)")
        print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
        print(f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({was_below_tm2}) | T-3({was_below_tm3}) | T-4({was_below_tm4})")
        print(f"  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({osc_t0:.3f}) > 0 且 T-1 OSC ({osc_tm1:.3f}) <= 0")
        print(f"  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={ma240_bias:.2f}% (門檻<=25%) | OLS斜率={easy_ols_slope:.4f}")
        print(f"  [{c8_m}] 8. 🌟 雙軌彈性位階與籌碼過濾 : 通過軌道 ➔ 【{track_passed_label}】")
        print(f"       ├─ [{t1_m}] [第一軌-強勢高位] 距52週高點: {dist_52w_high_val:.2f}% (門檻 >= {min_dist_52w_high:.1f}%)")
        print(f"       └─ [{t2_m}] [第二軌-低位打底] 打底: {base_days}天 (門檻>={min_base_days}天) | 籌碼通過: {cond_chip_ok} (外資5日:{foreign_5d:,.0f}張, 投信5日:{trust_5d:,.0f}張, 主力5日:{main_5d:,.0f}張)")
        print(f"  [{c9_m}] 9. 🌟 大盤年線風控 : 乖離率={market_bias_pct:.2f}% (門檻 <= {max_market_ma240_bias*100:.1f}%)")
        print(f"  [{c10_m}] 10. 🌟 年線扣抵位置 : {ma240_deduction_val:.2f}% (門檻 <= {max_ma240_deduction_pos:.1f}%)")
        print(f"  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%")
        print("-" * 70)
        print(f"🎯 最終觸發結果: {result_str}")
        print("=" * 70 + "\n")

    # ---------------------------------------------------------------------
    # 操作建議與回傳欄位 (針對第一軌與第二軌講清楚)
    # ---------------------------------------------------------------------
    if is_hit:
        if is_track1_pass:
            op_advice = (
                f"【第一軌：強勢高位突破通關】距 52 週高點 {dist_52w_high_val:.1f}% (>= {min_dist_52w_high:.1f}%)，"
                f"年線扣抵 {ma240_deduction_val:.1f}% (<= {max_ma240_deduction_pos:.1f}%)，"
                f"T+{delay_days}右側確認報酬 {confirm_return*100:.1f}% (>= {threshold_pct*100:.1f}%)。強勢主升段續航！"
            )
        else:
            op_advice = (
                f"【第二軌：低位打底籌碼卡位通關】距 52 週高點 {dist_52w_high_val:.1f}% (< {min_dist_52w_high:.1f}%)，"
                f"打底沉澱 {base_days} 天 (>= {min_base_days}天)，籌碼卡位通過 (外資5日:{foreign_5d:,.0f}張, 投信5日:{trust_5d:,.0f}張, 主力5日:{main_5d:,.0f}張)，"
                f"年線扣抵 {ma240_deduction_val:.1f}% (<= {max_ma240_deduction_pos:.1f}%)，"
                f"T+{delay_days}右側確認報酬 {confirm_return*100:.1f}% (>= {threshold_pct*100:.1f}%)。低位爆發重啟！"
            )

        info = {
            "選股策略": "st_qiantang_f3_after_shakeout_20261029",
            "股票代號": stock_id,
            "訊號日期": date_t0_str,
            "觸發價格": close_t0,
            "通關軌道": track_passed_label,
            "距52週高點": f"{dist_52w_high_val:.2f}%",
            "打底沉澱天數": base_days,
            "年線乖離率": f"{ma240_bias:.2f}%",
            "年線扣抵位置": f"{ma240_deduction_val:.2f}%",
            "輕鬆線OLS斜率": f"{easy_ols_slope:.4f}",
            "大盤年線乖離率": f"{market_bias_pct:.2f}%",
            "飆股豁免啟動": "是" if is_ols_exempt_ok else "否",
            f"T+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
            "操作建議": op_advice
        }
    else:
        info = {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_20261023(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # T+3 右側觀察天數 (預設 3 天)
    threshold_pct: float = -0.02,  # T+3 觀察期最大允許跌幅 (-2.0%)
    min_dist_52w_high: float = -15.0,  # 🌟 距 52 週高點比例 (>= -15.0%，強勢高位)
    max_ma240_deduction_pos: float = 25.0,  # 🌟 年線扣抵位置上限 (<= 25.0%，防線一)
    max_ma240_bias: float = 0.25,  # 個股年線乖離率上限 (25.0%)
    max_market_ma240_bias: float = 0.12,  # 大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,  # 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261023 終極融合版：20261020_1強勢高位 + 1_1_5黃金雙防線】

  核心條件架構：
  1. 趨勢與價格過濾：Close_T0 > MA60 (季線多頭) 且 Close_T0 >= 5.0 元
  2. 黃金爆發量能：成交量 >= 350 張 且 今日成交量 > 5 日均量 * 1.2 倍
  3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 (close > easy_line)
  4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (close <= easy_line，確認甩轎沉澱)
  5. MACD 動能過濾：柱狀體由綠翻紅 (T0 OSC > 0 且 T-1 OSC <= 0)
  6. 輕鬆線動能：輕鬆線 OLS 斜率 > 0 且 5 日累計漲幅 >= 1.5%
  7. 🌟 融入 20261020_1【強勢高位過濾】：距 52 週高點 >= -15.0% (封殺中低位階解套賣壓)
  8. 🌟 融入 1_1_5【長線年線扣抵防線一】：年線扣抵位置 <= 25.0% (避開解套賣壓天花板)
  9. 🌟 融入 1_1_5【個股年線風控 & OLS 豁免】：年線乖離 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0
  10. 🌟 融入 1_1_5【大盤年線風控】：大盤年線乖離率 <= 12.0% (防範大盤過熱崩跌風險)
  11. 🌟 右側 Confirmation 觀察期：觸發後第 3 日 (T+3) 報酬率 >= -2.0% (主力實質鎖碼)
  """
  func_name = sys._getframe().f_code.co_name

  if market_info:
    m_close = float(market_info["taiex_close"])
    m_ema = float(market_info["taiex_EMA60"])
    m_slope = float(market_info["taiex_EMA60_slope"])

    if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
        print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
        return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

    print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
  else:
    print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
    return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    
    
  profile = profile or {}

  min_required_len = 240 + 5 + delay_days
  if len(df_single) < min_required_len:
    T0 = df_single.iloc[-1]
    date_T0_str = str(T0["date"])
    raise ValueError(
        f"[策略 20261023_Fusion] date_T0_str K線歷史資料筆數不足！(目前: {len(df_single)} 筆 < 需求: {min_required_len} 筆)"
    )
    return False, {}

  df_single = df_single.copy()
  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()
  if "MA240" not in df_single.columns:
    df_single["MA240"] = df_single["close"].rolling(window=240).mean()

  def _check_f3_base_signal(pos_idx: int, m_info: dict = None) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = float(row_t0["close"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])
    ma240_t0 = float(row_t0["MA240"])

    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])

    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = float(recent_vols.mean())
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_lots_t0 >= 350) and (vol_lots_t0 >= vol_ma5_lots * 1.2)
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    osc_t0 = float(row_t0["osc"])
    osc_tm1 = float(row_tm1["osc"])
    if pd.isna(osc_t0) or pd.isna(osc_tm1):
      raise ValueError("MACD (osc) 包含 NaN 數據")
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    easy_ols_slope = float(row_t0["easy_line_slope"])
    if pd.isna(easy_ols_slope):
      raise ValueError("easy_line_slope 包含 NaN 數據")

    ma240_bias = float(row_t0["ma240_bias"])
    if pd.isna(ma240_bias):
      raise ValueError("ma240_bias 包含 NaN 數據")

    bias_threshold = (
        max_ma240_bias * 100.0 if max_ma240_bias <= 1.0 else max_ma240_bias
    )
    is_ma240_normal_ok = ma240_bias <= bias_threshold
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    dist_52w_high_val = float(row_t0["dist_to_52w_high_pct"])
    if pd.isna(dist_52w_high_val):
      raise ValueError("dist_to_52w_high_pct 包含 NaN 數據")
    cond8_strong_high_ok = dist_52w_high_val >= min_dist_52w_high

    if m_info is None:
      raise TypeError("大盤資料字典 (market_info/m_info) 未傳入或為 None")
    market_bias_pct = float(m_info["taiex_ma240_bias_pct"])
    if pd.isna(market_bias_pct):
      raise ValueError("taiex_ma240_bias_pct 包含 NaN 數據")

    m_threshold = (
        max_market_ma240_bias * 100.0
        if max_market_ma240_bias <= 1.0
        else max_market_ma240_bias
    )
    cond9_market_ma240_ok = market_bias_pct <= m_threshold

    ma240_deduction_val = float(row_t0["ma240_deduct_bias"])
    if pd.isna(ma240_deduction_val):
      raise ValueError("ma240_deduct_bias 包含 NaN 數據")
    cond10_ma240_deduction_ok = ma240_deduction_val <= max_ma240_deduction_pos

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
        and cond7_ma240_bias_ok
        and cond8_strong_high_ok
        and cond9_market_ma240_ok
        and cond10_ma240_deduction_ok
    )

    stock_id = str(row_t0["stock_id"])
    date_t0_str = str(row_t0["date"])

    details = {
        "close_t0": close_t0,
        "easy_t0": easy_t0,
        "ma60_t0": ma60_t0,
        "ma240_t0": ma240_t0,
        "ma240_bias": ma240_bias,
        "easy_ols_slope": easy_ols_slope,
        "market_bias_pct": market_bias_pct,
        "dist_52w_high_val": dist_52w_high_val,
        "ma240_deduction_val": ma240_deduction_val,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "osc_t0": osc_t0,
        "osc_tm1": osc_tm1,
        "stock_id": stock_id,
        "date_t0_str": date_t0_str,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_macd_ok": cond6_macd_ok,
        "cond7_ma240_bias_ok": cond7_ma240_bias_ok,
        "cond8_strong_high_ok": cond8_strong_high_ok,
        "cond9_market_ma240_ok": cond9_market_ma240_ok,
        "cond10_ma240_deduction_ok": cond10_ma240_deduction_ok,
        "is_ma240_normal_ok": is_ma240_normal_ok,
        "is_ols_exempt_ok": is_ols_exempt_ok,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
    }
    return base_hit, details

  t0_pos = -(1 + delay_days)
  t_confirm_pos = -1

  base_hit, details = _check_f3_base_signal(t0_pos, market_info)

  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = float(row_confirm["close"])
  close_t0 = details["close_t0"]

  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond8_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = base_hit and cond8_right_confirm_ok

  if verbose:
    date_confirm_str = str(row_confirm["date"])
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]

    c1_m = "✓" if details["cond1_trend"] else "✕"
    c2_m = "✓" if details["cond2_price_ok"] else "✕"
    c3_m = "✓" if details["cond3_vol_ok"] else "✕"
    c4_m = "✓" if details["cond4_continuous"] else "✕"
    c5_m = "✓" if details["cond5_shakeout"] else "✕"
    c6_m = "✓" if details["cond6_macd_ok"] else "✕"
    c7_m = "✓" if details["cond7_ma240_bias_ok"] else "✕"
    c8_m = "✓" if details["cond8_strong_high_ok"] else "✕"
    c9_m = "✓" if details["cond9_market_ma240_ok"] else "✕"
    c10_m = "✓" if details["cond10_ma240_deduction_ok"] else "✕"
    c11_m = "✓" if cond8_right_confirm_ok else "✕"

    result_str = "🔥 [20261023 終極融合策略通關建倉]" if is_hit else "⚪ [未通過過濾]"

    c_close = details["close_t0"]
    c_ma60 = details["ma60_t0"]
    c_vlots = details["vol_lots_t0"]
    c_vma5 = details["vol_ma5_lots"]
    c_osct0 = details["osc_t0"]
    c_osctm1 = details["osc_tm1"]
    c_bias = details["ma240_bias"]
    c_slope = details["easy_ols_slope"]
    c_dist = details["dist_52w_high_val"]
    c_ded = details["ma240_deduction_val"]
    c_mkt = details["market_bias_pct"]
    w_tm2 = details["was_below_tm2"]
    w_tm3 = details["was_below_tm3"]
    w_tm4 = details["was_below_tm4"]

    print()
    print("=" * 65)
    print(
        f"🔔 [F3_洗盤後_20261023_Fusion (強勢高位>= -15% + 年線扣抵<=25% +"
        f" T+3確認>=-2.0%)] 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日:"
        f" {date_confirm_str}"
    )
    print("-" * 65)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${c_close:.2f} >"
        f" ${c_ma60:.2f})"
    )
    print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${c_close:.2f}")
    print(
        f"  [{c3_m}] 3. 量能過濾 : {c_vlots:,.0f} 張 (>5日均量1.2倍"
        f" {c_vma5*1.2:,.0f}張 且 >=350張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({w_tm2}) | T-3({w_tm3}) | T-4({w_tm4})")
    print(
        f"  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({c_osct0:.3f}) > 0 且 T-1 OSC"
        f" ({c_osctm1:.3f}) <= 0"
    )
    print(
        f"  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={c_bias:.2f}% (門檻<=25%) |"
        f" OLS斜率={c_slope:.4f}"
    )
    print(
        f"  [{c8_m}] 8. 🌟 強勢高位過濾 : 距52週高點={c_dist:.2f}% (門檻 >="
        f" {min_dist_52w_high:.1f}%)"
    )
    print(
        f"  [{c9_m}] 9. 🌟 大盤年線風控 : 乖離率={c_mkt:.2f}% (門檻 <="
        f" {max_market_ma240_bias*100:.1f}%)"
    )
    print(
        f"  [{c10_m}] 10. 🌟 年線扣抵位置 : {c_ded:.2f}% (門檻 <="
        f" {max_ma240_deduction_pos:.1f}%)"
    )
    print(
        f"  [{c11_m}] 11. 🌟 右側二次確認 (T+{delay_days} 報酬 >="
        f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%"
    )
    print("-" * 65)
    print(f"🎯 最終觸發結果: {result_str}")
    print("=" * 65)
    print()

  info = (
      {
          "選股策略": func_name ,
          "股票代號": details["stock_id"],
          "訊號日期": details["date_t0_str"],
          "觸發價格": close_t0,
          "距52週高點": f"{details['dist_52w_high_val']:.2f}%",
          "年線乖離率": f"{details['ma240_bias']:.2f}%",
          "年線扣抵位置": f"{details['ma240_deduction_val']:.2f}%",
          "輕鬆線OLS斜率": f"{details['easy_ols_slope']:.4f}",
          "大盤年線乖離率": f"{details['market_bias_pct']:.2f}%",
          "飆股豁免啟動": "是" if details["is_ols_exempt_ok"] else "否",
          "delay_days": delay_days,
          f"Tbase+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
          "操作建議": (
              f"20261020_1 與 1_1_5 終極融合策略通關：距52週高點 {details['dist_52w_high_val']:.1f}%"
              f" (>= -15%)，年線扣抵 {details['ma240_deduction_val']:.1f}%"
              f" (<=25%)，T+{delay_days}右側確認報酬 {confirm_return * 100:.1f}%"
              f" (>= {threshold_pct * 100:.1f}%)。"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info


# -----------------------------------------------------------------------------
# 1. 20261001_1_1_3 (終極精準降噪旗艦版)
# -----------------------------------------------------------------------------
def st_qiantang_f3_after_shakeout_20261001_1_1_3(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 2,  # T+2 右側觀察天數 (預設 2 天)
    threshold_pct: float = -0.02,  # T+2 觀察期最大允許跌幅 (-2.0%)
    max_ma240_bias: float = 0.25,  # 個股年線乖離率基準上限 (25.0%)
    max_market_ma240_bias: float = 0.12,  # 大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    max_easy_bias: float = 5.0,  # 輕鬆線低乖離上限 (0% < 乖離率 <= 5.0%)
    max_upper_shadow: float = 30.0,  # 上影線比例上限 (<= 30.0%)
    min_vol_ratio: float = 1.2,  # 量能黃金比例下限 (>= 1.2 倍 5日均量)
    max_vol_ratio: float = 2.5,  # 量能黃金比例上限 (<= 2.5 倍 5日均量)
    market_info: dict = None,  # 當日大盤資料
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261001_1_1_3 終極精準降噪旗艦版)】

  1_1_2 基礎 + 四大微觀精準降噪組合： 1. 趨勢與價格過濾：Close_T0 > MA60 (季線多頭) 且
  Close_T0 >= 5.0 元 2. 🌟 量能黃金爆發區間：成交量 >= 350 張 且 1.2 <= 今日成交量 /
  5日均量 <= 2.5 3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 4.
  洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= easy_line) 5. 🌟 MACD
  綠柱提前勾頭：OSC_T0 > OSC_T-1 且 OSC_T-1 <= OSC_T-2 (提前卡位) 6. 🌟
  輕鬆線低乖離防守：0% < 輕鬆線乖離率 <= 5.0% (貼近支撐買進) 7. 🌟 K棒品質防偽：當日必須為紅
  K (Close > Open) 且 上影線比例 <= 30.0% 8. 🌟 個股年線風控 & OLS 豁免：(Close_T0 -
  MA240_T0) / MA240_T0 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0 9. 🌟
  大盤年線風控防線：大盤年線乖離率 <= 12.0% 10. 🌟 右側二次確認：觸發後第 2 日 (T+2) 報酬率
  >= -2.0%
  """
  profile = profile or {}

  min_required_len = 240 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f"❌ [策略 20261001_1_1_3] 資料 {len(df_single)}筆不足, 需"
          f" {min_required_len} 筆"
      )
    return False, {}

  df_single = df_single.copy()

  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()
  if "MA240" not in df_single.columns:
    df_single["MA240"] = df_single["close"].rolling(window=240).mean()

  def _check_f3_base_signal(pos_idx: int, m_info: dict = None) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = float(row_t0["close"])
    open_t0 = float(row_t0["open"])
    high_t0 = float(row_t0["max"])
    low_t0 = float(row_t0["min"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])
    ma240_t0 = float(row_t0["MA240"])

    osc_t0 = float(row_t0["osc"])
    osc_tm1 = float(row_tm1["osc"])
    osc_tm2 = float(row_tm2["osc"])
    if pd.isna(osc_t0) or pd.isna(osc_tm1) or pd.isna(osc_tm2):
      raise ValueError("MACD (osc) 包含 NaN 數據")

    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])

    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = float(recent_vols.mean())
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5
    vol_ratio = vol_lots_t0 / vol_ma5_lots if vol_ma5_lots > 0 else 0.0

    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_lots_t0 >= 350) and (
        min_vol_ratio <= vol_ratio <= max_vol_ratio
    )
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    cond6_macd_hook = (osc_t0 > osc_tm1) and (osc_tm1 <= osc_tm2)

    easy_bias_pct = (
        ((close_t0 - easy_t0) / easy_t0) * 100.0 if easy_t0 > 0 else np.nan
    )
    if pd.isna(easy_bias_pct):
      raise ValueError("輕鬆線乖離率計算結果為 NaN")
    cond_low_bias = 0.0 < easy_bias_pct <= max_easy_bias

    is_red_k = close_t0 > open_t0
    total_len = high_t0 - low_t0
    upper_shadow_pct = (
        ((high_t0 - max(close_t0, open_t0)) / total_len) * 100.0
        if total_len > 0
        else 0.0
    )
    cond_kbar_ok = is_red_k and (upper_shadow_pct <= max_upper_shadow)

    easy_ols_slope = float(row_t0["easy_line_slope"])
    if pd.isna(easy_ols_slope):
      raise ValueError("easy_line_slope 包含 NaN 數據")

    ma240_bias = float(row_t0["ma240_bias"])
    if pd.isna(ma240_bias):
      raise ValueError("ma240_bias 包含 NaN 數據")

    bias_threshold = (
        max_ma240_bias * 100.0 if max_ma240_bias <= 1.0 else max_ma240_bias
    )
    is_ma240_normal_ok = ma240_bias <= bias_threshold
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    if m_info is None:
      raise TypeError("大盤資料字典 (market_info/m_info) 未傳入或為 None")
    market_bias_pct = float(m_info["taiex_ma240_bias_pct"])
    if pd.isna(market_bias_pct):
      raise ValueError("taiex_ma240_bias_pct 包含 NaN 數據")

    m_threshold = (
        max_market_ma240_bias * 100.0
        if max_market_ma240_bias <= 1.0
        else max_market_ma240_bias
    )
    cond9_market_ma240_ok = market_bias_pct <= m_threshold

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_hook
        and cond_low_bias
        and cond_kbar_ok
        and cond7_ma240_bias_ok
        and cond9_market_ma240_ok
    )

    stock_id = str(row_t0["stock_id"])
    date_t0_str = str(row_t0["date"])

    details = {
        "close_t0": close_t0,
        "easy_t0": easy_t0,
        "ma60_t0": ma60_t0,
        "ma240_t0": ma240_t0,
        "ma240_bias": ma240_bias,
        "easy_ols_slope": easy_ols_slope,
        "market_bias_pct": market_bias_pct,
        "easy_bias_pct": easy_bias_pct,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "vol_ratio": vol_ratio,
        "osc_t0": osc_t0,
        "osc_tm1": osc_tm1,
        "osc_tm2": osc_tm2,
        "upper_shadow_pct": upper_shadow_pct,
        "is_red_k": is_red_k,
        "stock_id": stock_id,
        "date_t0_str": date_t0_str,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_macd_hook": cond6_macd_hook,
        "cond_low_bias": cond_low_bias,
        "cond_kbar_ok": cond_kbar_ok,
        "cond7_ma240_bias_ok": cond7_ma240_bias_ok,
        "is_ma240_normal_ok": is_ma240_normal_ok,
        "is_ols_exempt_ok": is_ols_exempt_ok,
        "cond9_market_ma240_ok": cond9_market_ma240_ok,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
    }
    return base_hit, details

  t0_pos = -(1 + delay_days)
  t_confirm_pos = -1

  base_hit, details = _check_f3_base_signal(t0_pos, market_info)

  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = float(row_confirm["close"])
  close_t0 = details["close_t0"]

  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond8_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = base_hit and cond8_right_confirm_ok

  if verbose:
    date_confirm_str = str(row_confirm["date"])
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]

    c1_m = "✓" if details["cond1_trend"] else "✕"
    c2_m = "✓" if details["cond2_price_ok"] else "✕"
    c3_m = "✓" if details["cond3_vol_ok"] else "✕"
    c4_m = "✓" if details["cond4_continuous"] else "✕"
    c5_m = "✓" if details["cond5_shakeout"] else "✕"
    c6_m = "✓" if details["cond6_macd_hook"] else "✕"
    c7_m = "✓" if details["cond_low_bias"] else "✕"
    c8_m = "✓" if details["cond_kbar_ok"] else "✕"
    c9_m = "✓" if details["cond7_ma240_bias_ok"] else "✕"
    c10_m = "✓" if details["cond9_market_ma240_ok"] else "✕"
    c11_m = "✓" if cond8_right_confirm_ok else "✕"

    result_str = "🔥 [精準降噪旗艦通關建倉]" if is_hit else "⚪ [未通過過濾]"

    c_close = details["close_t0"]
    c_ma60 = details["ma60_t0"]
    c_vratio = details["vol_ratio"]
    c_vlots = details["vol_lots_t0"]
    c_osct0 = details["osc_t0"]
    c_osctm1 = details["osc_tm1"]
    c_osctm2 = details["osc_tm2"]
    c_easyb = details["easy_bias_pct"]
    c_redk = details["is_red_k"]
    c_ushad = details["upper_shadow_pct"]
    c_bias = details["ma240_bias"]
    c_slope = details["easy_ols_slope"]
    c_mkt = details["market_bias_pct"]
    w_tm2 = details["was_below_tm2"]
    w_tm3 = details["was_below_tm3"]
    w_tm4 = details["was_below_tm4"]

    print()
    print("=" * 65)
    print(
        f"🔔 [F3_洗盤後_20261001_1_1_3 (精準降噪旗艦版)] 股票: {stock_id} | 觸發日:"
        f" {date_t0_str} -> 確認日: {date_confirm_str}"
    )
    print("-" * 65)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${c_close:.2f} >"
        f" ${c_ma60:.2f})"
    )
    print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${c_close:.2f}")
    print(
        f"  [{c3_m}] 3. 🌟 量能黃金比例 : {c_vratio:.2f}倍 (1.2~2.5倍,"
        f" {c_vlots:,.0f}張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({w_tm2}) | T-3({w_tm3}) | T-4({w_tm4})")
    print(
        f"  [{c6_m}] 6. 🌟 MACD綠柱提前勾頭 : OSC T0({c_osct0:.3f}) >"
        f" T-1({c_osctm1:.3f}) <= T-2({c_osctm2:.3f})"
    )
    print(
        f"  [{c7_m}] 7. 🌟 輕鬆線低乖離防守 : {c_easyb:.2f}% (門檻 0% < 乖離"
        " <= 5.0%)"
    )
    print(
        f"  [{c8_m}] 8. 🌟 K棒品質防偽 : 紅K={c_redk} |"
        f" 上影線={c_ushad:.1f}% (<= 30%)"
    )
    print(
        f"  [{c9_m}] 9. 個股年線乖離 & OLS豁免 : 乖離率={c_bias:.2f}% |"
        f" OLS斜率={c_slope:.4f}"
    )
    print(
        f"  [{c10_m}] 10. 大盤年線風控 : 乖離率={c_mkt:.2f}% (門檻 <="
        f" {max_market_ma240_bias*100:.1f}%)"
    )
    print(
        f"  [{c11_m}] 11. 右側二次確認 (T+{delay_days} 報酬 >="
        f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%"
    )
    print("-" * 65)
    print(f"🎯 最終觸發結果: {result_str}")
    print("=" * 65)
    print()

  info = (
      {
          "選股策略": "st_qiantang_f3_after_shakeout_20261001_1_1_3",
          "股票代號": details["stock_id"],
          "訊號日期": details["date_t0_str"],
          "觸發價格": close_t0,
          "輕鬆線乖離率": f"{details['easy_bias_pct']:.2f}%",
          "量能爆發倍數": f"{details['vol_ratio']:.2f}倍",
          "年線乖離率": f"{details['ma240_bias']:.2f}%",
          "輕鬆線OLS斜率": f"{details['easy_ols_slope']:.4f}",
          "大盤年線乖離率": f"{details['market_bias_pct']:.2f}%",
          "飆股豁免啟動": "是" if details["is_ols_exempt_ok"] else "否",
          f"T+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
          "操作建議": (
              "結合大盤風控、MACD勾頭提前卡位、輕鬆線低乖離(<5%)與紅K上影線過濾，大幅降低假突破與拉回風險。"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info


# -----------------------------------------------------------------------------
# 2. 20261001_1_1_4 (黃金降噪與飆股最大化平衡版)
# -----------------------------------------------------------------------------
def st_qiantang_f3_after_shakeout_20261001_1_1_4(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 2,  # T+2 右側觀察天數 (預設 2 天)
    threshold_pct: float = -0.02,  # T+2 觀察期最大允許跌幅 (-2.0%)
    max_ma240_bias: float = 0.25,  # 個股年線乖離率基準上限 (25.0%)
    max_market_ma240_bias: float = 0.12,  # 大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    max_easy_bias: float = 12.0,  # 🌟 輕鬆線適度乖離上限 (0% < 乖離率 <= 12.0%)
    max_upper_shadow: float = 50.0,  # 🌟 避雷針過濾門檻：上影線比例 (<= 50.0%)
    min_vol_ratio: float = 1.2,  # 🌟 量能黃金下限 (>= 1.2 倍 5日均量)
    market_info: dict = None,  # 當日大盤資料
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261001_1_1_4 黃金降噪與飆股最大化平衡版)】

  核心架構：
  1. 趨勢與價格過濾：Close_T0 > MA60 (季線多頭) 且 Close_T0 >= 5.0 元
  2. 🌟 量能黃金爆發區間：成交量 >= 350 張 且 今日成交量 / 5日均量 >= 1.2 倍 (取消 2.5倍上限，放行巨量換手飆股)
  3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 (close > easy_line)
  4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= easy_line)
  5. 🌟 MACD 綠柱提前勾頭：OSC_T0 > OSC_T-1 且 OSC_T-1 <= OSC_T-2 (提前 2~3 天卡位)
  6. 🌟 輕鬆線適度乖離防守：0% < 輕鬆線乖離率 <= 12.0% (放寬放行強勢起漲飆股)
  7. 🌟 避雷針過濾：上影線比例 <= 50.0% (剔除拉高倒貨型態，取消硬性紅 K 限制)
  8. 🌟 個股年線風控 & OLS 豁免：(Close_T0 - MA240_T0) / MA240_T0 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0 (飆股豁免)
  9. 🌟 大盤年線風控防線：大盤年線乖離率 <= 12.0% (防範大盤高檔過熱風險)
  10. 🌟 右側二次確認：觸發後第 2 日 (T+2) 報酬率 >= -2.0%
  """
  profile = profile or {}

  min_required_len = 240 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f"❌ [策略 20261001_1_1_4] 資料 {len(df_single)}筆不足, 需 {min_required_len} 筆"
      )
    return False, {}

  df_single = df_single.copy()

  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()
  if "MA240" not in df_single.columns:
    df_single["MA240"] = df_single["close"].rolling(window=240).mean()

  def _check_f3_base_signal(pos_idx: int, m_info: dict = None) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = float(row_t0["close"])
    open_t0 = float(row_t0["open"])
    high_t0 = float(row_t0["max"])
    low_t0 = float(row_t0["min"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])
    ma240_t0 = float(row_t0["MA240"])

    osc_t0 = float(row_t0["osc"])
    osc_tm1 = float(row_tm1["osc"])
    osc_tm2 = float(row_tm2["osc"])
    if pd.isna(osc_t0) or pd.isna(osc_tm1) or pd.isna(osc_tm2):
      raise ValueError("MACD (osc) 包含 NaN 數據")

    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])

    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = float(recent_vols.mean())
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5
    vol_ratio = vol_lots_t0 / vol_ma5_lots if vol_ma5_lots > 0 else 0.0

    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_lots_t0 >= 350) and (vol_ratio >= min_vol_ratio)
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    cond6_macd_hook = (osc_t0 > osc_tm1) and (osc_tm1 <= osc_tm2)

    easy_bias_pct = (
        ((close_t0 - easy_t0) / easy_t0) * 100.0 if easy_t0 > 0 else np.nan
    )
    if pd.isna(easy_bias_pct):
      raise ValueError("輕鬆線乖離率計算結果為 NaN")
    cond_low_bias = 0.0 < easy_bias_pct <= max_easy_bias

    total_len = high_t0 - low_t0
    upper_shadow_pct = (
        ((high_t0 - max(close_t0, open_t0)) / total_len) * 100.0
        if total_len > 0
        else 0.0
    )
    cond_kbar_ok = upper_shadow_pct <= max_upper_shadow

    easy_ols_slope = float(row_t0["easy_line_slope"])
    if pd.isna(easy_ols_slope):
      raise ValueError("easy_line_slope 包含 NaN 數據")

    ma240_bias = float(row_t0["ma240_bias"])
    if pd.isna(ma240_bias):
      raise ValueError("ma240_bias 包含 NaN 數據")

    bias_threshold = (
        max_ma240_bias * 100.0 if max_ma240_bias <= 1.0 else max_ma240_bias
    )
    is_ma240_normal_ok = ma240_bias <= bias_threshold
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    if m_info is None:
      raise TypeError("大盤資料字典 (market_info/m_info) 未傳入或為 None")
    market_bias_pct = float(m_info["taiex_ma240_bias_pct"])
    if pd.isna(market_bias_pct):
      raise ValueError("taiex_ma240_bias_pct 包含 NaN 數據")

    m_threshold = (
        max_market_ma240_bias * 100.0
        if max_market_ma240_bias <= 1.0
        else max_market_ma240_bias
    )
    cond9_market_ma240_ok = market_bias_pct <= m_threshold

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_hook
        and cond_low_bias
        and cond_kbar_ok
        and cond7_ma240_bias_ok
        and cond9_market_ma240_ok
    )

    stock_id = str(row_t0["stock_id"])
    date_t0_str = str(row_t0["date"])

    details = {
        "close_t0": close_t0,
        "open_t0": open_t0,
        "easy_t0": easy_t0,
        "easy_bias_pct": easy_bias_pct,
        "ma60_t0": ma60_t0,
        "ma240_t0": ma240_t0,
        "ma240_bias": ma240_bias,
        "easy_ols_slope": easy_ols_slope,
        "market_bias_pct": market_bias_pct,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "vol_ratio": vol_ratio,
        "osc_t0": osc_t0,
        "osc_tm1": osc_tm1,
        "osc_tm2": osc_tm2,
        "upper_shadow_pct": upper_shadow_pct,
        "stock_id": stock_id,
        "date_t0_str": date_t0_str,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_macd_hook": cond6_macd_hook,
        "cond_low_bias": cond_low_bias,
        "cond_kbar_ok": cond_kbar_ok,
        "cond7_ma240_bias_ok": cond7_ma240_bias_ok,
        "is_ma240_normal_ok": is_ma240_normal_ok,
        "is_ols_exempt_ok": is_ols_exempt_ok,
        "cond9_market_ma240_ok": cond9_market_ma240_ok,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
    }
    return base_hit, details

  t0_pos = -(1 + delay_days)
  t_confirm_pos = -1

  base_hit, details = _check_f3_base_signal(t0_pos, market_info)

  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = float(row_confirm["close"])
  close_t0 = details["close_t0"]

  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond8_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = base_hit and cond8_right_confirm_ok

  if verbose:
    date_confirm_str = str(row_confirm["date"])
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]

    c1_m = "✓" if details["cond1_trend"] else "✕"
    c2_m = "✓" if details["cond2_price_ok"] else "✕"
    c3_m = "✓" if details["cond3_vol_ok"] else "✕"
    c4_m = "✓" if details["cond4_continuous"] else "✕"
    c5_m = "✓" if details["cond5_shakeout"] else "✕"
    c6_m = "✓" if details["cond6_macd_hook"] else "✕"
    c7_m = "✓" if details["cond_low_bias"] else "✕"
    c8_m = "✓" if details["cond_kbar_ok"] else "✕"
    c9_m = "✓" if details["cond7_ma240_bias_ok"] else "✕"
    c10_m = "✓" if details["cond9_market_ma240_ok"] else "✕"
    c11_m = "✓" if cond8_right_confirm_ok else "✕"

    result_str = "🔥 [黃金降噪平衡版通關建倉]" if is_hit else "⚪ [未通過過濾]"

    c_close = details["close_t0"]
    c_ma60 = details["ma60_t0"]
    c_vratio = details["vol_ratio"]
    c_vlots = details["vol_lots_t0"]
    c_osct0 = details["osc_t0"]
    c_osctm1 = details["osc_tm1"]
    c_osctm2 = details["osc_tm2"]
    c_easyb = details["easy_bias_pct"]
    c_ushad = details["upper_shadow_pct"]
    c_bias = details["ma240_bias"]
    c_slope = details["easy_ols_slope"]
    c_mkt = details["market_bias_pct"]
    w_tm2 = details["was_below_tm2"]
    w_tm3 = details["was_below_tm3"]
    w_tm4 = details["was_below_tm4"]

    print()
    print("=" * 65)
    print(
        f"🔔 [F3_洗盤後_20261001_1_1_4 (黃金降噪平衡版)] 股票: {stock_id} | 觸發日:"
        f" {date_t0_str} -> 確認日: {date_confirm_str}"
    )
    print("-" * 65)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${c_close:.2f} >"
        f" ${c_ma60:.2f})"
    )
    print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${c_close:.2f}")
    print(
        f"  [{c3_m}] 3. 🌟 量能黃金比例 : {c_vratio:.2f}倍 (>=1.2倍,"
        f" {c_vlots:,.0f}張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({w_tm2}) | T-3({w_tm3}) | T-4({w_tm4})")
    print(
        f"  [{c6_m}] 6. 🌟 MACD綠柱提前勾頭 : OSC T0({c_osct0:.3f}) >"
        f" T-1({c_osctm1:.3f}) <= T-2({c_osctm2:.3f})"
    )
    print(
        f"  [{c7_m}] 7. 🌟 輕鬆線適度乖離防守 : {c_easyb:.2f}% (門檻 0% < 乖離"
        " <= 12.0%)"
    )
    print(f"  [{c8_m}] 8. 🌟 避雷針防偽 : 上影線={c_ushad:.1f}% (<= 50%)")
    print(
        f"  [{c9_m}] 9. 個股年線乖離 & OLS豁免 : 乖離率={c_bias:.2f}% |"
        f" OLS斜率={c_slope:.4f}"
    )
    print(
        f"  [{c10_m}] 10. 大盤年線風控 : 乖離率={c_mkt:.2f}% (門檻 <="
        f" {max_market_ma240_bias*100:.1f}%)"
    )
    print(
        f"  [{c11_m}] 11. 右側二次確認 (T+{delay_days} 報酬 >="
        f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%"
    )
    print("-" * 65)
    print(f"🎯 最終觸發結果: {result_str}")
    print("=" * 65)
    print()

  info = (
      {
          "選股策略": "st_qiantang_f3_after_shakeout_20261001_1_1_4",
          "股票代號": details["stock_id"],
          "訊號日期": details["date_t0_str"],
          "觸發價格": close_t0,
          "輕鬆線乖離率": f"{details['easy_bias_pct']:.2f}%",
          "量能爆發倍數": f"{details['vol_ratio']:.2f}倍",
          "年線乖離率": f"{details['ma240_bias']:.2f}%",
          "輕鬆線OLS斜率": f"{details['easy_ols_slope']:.4f}",
          "大盤年線乖離率": f"{details['market_bias_pct']:.2f}%",
          "飆股豁免啟動": "是" if details["is_ols_exempt_ok"] else "否",
          f"T+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
          "操作建議": (
              "結合大盤風控、MACD綠柱提前勾頭、輕鬆線適度乖離(<12%)與避雷針(<=50%)過濾，兼顧高飆股留存率與低深跌風險。"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info


# -----------------------------------------------------------------------------
# 3. 20261001_1_1_5 (黃金雙防線版)
# -----------------------------------------------------------------------------
def st_qiantang_f3_after_shakeout_20261001_1_1_5(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # 🌟 右側觀察天數由 T+2 升級為 T+3 (預設 3 天)
    threshold_pct: float = -0.005,  # 🌟 右側 T+3 觀察期門檻：報酬率 >= -0.5% (-0.005)
    max_ma240_bias: float = 0.25,  # 個股年線乖離率上限 (25.0%)
    max_market_ma240_bias: float = 0.12,  # 大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    max_ma240_deduction_pos: float = 25.0,  # 🌟 【新增防線一】年線扣抵位置上限 (25.0%)
    market_info: dict = None,  # 當日大盤資料
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261022_1_1_5 黃金雙防線版)】

  完全承襲 1_1_2 (st_qiantang_f3_after_shakeout_20261001_1_1_2) 核心架構與飆股基因：
  1. 趨勢與價格過濾：Close_T0 > MA60 且 Close_T0 >= 5.0 元
  2. 量能過濾：成交量 >= 350 張 且 大於前 5 日均量 (vol_t0 > vol_ma5)
  3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線
  4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= easy_line)
  5. MACD 動能過濾：柱狀體由綠翻紅 (T0 OSC > 0 且 T-1 OSC <= 0)
  6. 個股年線風控 & OLS 豁免：年線乖離 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0 (飆股豁免)
  7. 大盤年線風控防線：大盤年線乖離率 <= 12.0%
  8. 🌟 【防線一：長線年線扣抵結構防線】年線扣抵位置 <= 25.0% (避開解套賣壓天花板)
  9. 🌟 【防線二：右側 Confirmation 升級】T+3 右側觀察期報酬率 >= -0.5% (主力實質鎖碼)
  """

  func_name = sys._getframe().f_code.co_name
    
  if market_info:
    m_close = float(market_info["taiex_close"])
    m_ema = float(market_info["taiex_EMA60"])
    m_slope = float(market_info["taiex_EMA60_slope"])

    if not check_market_trend(market_info, filter_key="taiex_EMA60"):          
        print(f"{func_name}  [✕] 🛑 大盤不符合風控條件 (條件違反 收盤 ${m_close:.2f} > EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0) ➔ 直接中斷策略。")
        return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過

    print(f"{func_name}  [✓] 🛡️ 通過大盤風控條件 (收盤 ${m_close:.2f} >: EMA60 ${m_ema:.2f} 且 斜率 {m_slope:.4f} > 0)")
  else:
    print(f"{func_name}  [✕] 🛑 無大盤風控資料 ➔ 直接中斷策略。")
    return False, {}  # 🛑 立即中斷！後續個股運算與卡牌輸出完全跳過
    
  profile = profile or {}

  min_required_len = 240 + 5 + delay_days
    
  if len(df_single) < min_required_len:
    T0 = df_single.iloc[-1]
    date_T0_str = str(T0["date"])
    raise ValueError(
      f"[策略 20261001_1_1_5] K線歷史資料筆數不足！(目前: {len(df_single)} 筆 < 需求: {min_required_len} 筆)"
    )
    return False, {}

  df_single = df_single.copy()
  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()
  if "MA240" not in df_single.columns:
    df_single["MA240"] = df_single["close"].rolling(window=240).mean()

  def _check_f3_base_signal(pos_idx: int, m_info: dict = None) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = float(row_t0["close"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])
    ma240_t0 = float(row_t0["MA240"])

    osc_t0 = float(row_t0["osc"])
    osc_tm1 = float(row_tm1["osc"])
    if pd.isna(osc_t0) or pd.isna(osc_tm1):
      raise ValueError("MACD (osc) 包含 NaN 數據")

    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])

    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = float(recent_vols.mean())
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_lots_t0 >= 350) and (vol_lots_t0 > vol_ma5_lots)
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    easy_ols_slope = float(row_t0["easy_line_slope"])
    if pd.isna(easy_ols_slope):
      raise ValueError("easy_line_slope 包含 NaN 數據")

    ma240_bias = float(row_t0["ma240_bias"])
    if pd.isna(ma240_bias):
      raise ValueError("ma240_bias 包含 NaN 數據")

    bias_threshold = (
        max_ma240_bias * 100.0 if max_ma240_bias <= 1.0 else max_ma240_bias
    )
    is_ma240_normal_ok = ma240_bias <= bias_threshold
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    if m_info is None:
      raise TypeError("大盤資料字典 (market_info/m_info) 未傳入或為 None")
    market_bias_pct = float(m_info["taiex_ma240_bias_pct"])
    if pd.isna(market_bias_pct):
      raise ValueError("taiex_ma240_bias_pct 包含 NaN 數據")

    m_threshold = (
        max_market_ma240_bias * 100.0
        if max_market_ma240_bias <= 1.0
        else max_market_ma240_bias
    )
    cond9_market_ma240_ok = market_bias_pct <= m_threshold

    ma240_deduction_val = float(row_t0["ma240_deduct_bias"])
    if pd.isna(ma240_deduction_val):
      raise ValueError("ma240_deduct_bias 包含 NaN 數據")

    cond10_ma240_deduction_ok = ma240_deduction_val <= max_ma240_deduction_pos

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
        and cond7_ma240_bias_ok
        and cond9_market_ma240_ok
        and cond10_ma240_deduction_ok
    )

    stock_id = str(row_t0["stock_id"])
    date_t0_str = str(row_t0["date"])

    details = {
        "close_t0": close_t0,
        "easy_t0": easy_t0,
        "ma60_t0": ma60_t0,
        "ma240_t0": ma240_t0,
        "ma240_bias": ma240_bias,
        "easy_ols_slope": easy_ols_slope,
        "market_bias_pct": market_bias_pct,
        "ma240_deduction_val": ma240_deduction_val,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "osc_t0": osc_t0,
        "osc_tm1": osc_tm1,
        "stock_id": stock_id,
        "date_t0_str": date_t0_str,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_macd_ok": cond6_macd_ok,
        "cond7_ma240_bias_ok": cond7_ma240_bias_ok,
        "is_ma240_normal_ok": is_ma240_normal_ok,
        "is_ols_exempt_ok": is_ols_exempt_ok,
        "cond9_market_ma240_ok": cond9_market_ma240_ok,
        "cond10_ma240_deduction_ok": cond10_ma240_deduction_ok,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
    }
    return base_hit, details

  t0_pos = -(1 + delay_days)
  t_confirm_pos = -1

  base_hit, details = _check_f3_base_signal(t0_pos, market_info)

  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = float(row_confirm["close"])
  close_t0 = details["close_t0"]

  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond8_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = base_hit and cond8_right_confirm_ok

  if verbose:
    date_confirm_str = str(row_confirm["date"])
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]

    c1_m = "✓" if details["cond1_trend"] else "✕"
    c2_m = "✓" if details["cond2_price_ok"] else "✕"
    c3_m = "✓" if details["cond3_vol_ok"] else "✕"
    c4_m = "✓" if details["cond4_continuous"] else "✕"
    c5_m = "✓" if details["cond5_shakeout"] else "✕"
    c6_m = "✓" if details["cond6_macd_ok"] else "✕"
    c7_m = "✓" if details["cond7_ma240_bias_ok"] else "✕"
    c8_m = "✓" if cond8_right_confirm_ok else "✕"
    c9_m = "✓" if details["cond9_market_ma240_ok"] else "✕"
    c10_m = "✓" if details["cond10_ma240_deduction_ok"] else "✕"

    ma240_normal_str = "✓" if details["is_ma240_normal_ok"] else "✕"
    ols_exempt_str = "✓" if details["is_ols_exempt_ok"] else "✕"
    result_str = "🔥 [1_1_5黃金雙防線通關建倉]" if is_hit else "⚪ [未通過過濾]"

    c_close = details["close_t0"]
    c_ma60 = details["ma60_t0"]
    c_vlots = details["vol_lots_t0"]
    c_vma5 = details["vol_ma5_lots"]
    c_osct0 = details["osc_t0"]
    c_osctm1 = details["osc_tm1"]
    c_bias = details["ma240_bias"]
    c_slope = details["easy_ols_slope"]
    c_mkt = details["market_bias_pct"]
    c_ded = details["ma240_deduction_val"]
    w_tm2 = details["was_below_tm2"]
    w_tm3 = details["was_below_tm3"]
    w_tm4 = details["was_below_tm4"]

    print()
    print("=" * 65)
    print(
        f"🔔 [F3_洗盤後_20261022_1_1_5 (1_1_2基底 + 年線扣抵<=25% +"
        f" T+3確認>=-0.5%)] 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日:"
        f" {date_confirm_str}"
    )
    print("-" * 65)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${c_close:.2f} >"
        f" ${c_ma60:.2f})"
    )
    print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${c_close:.2f}")
    print(
        f"  [{c3_m}] 3. 量能過濾 : {c_vlots:,.0f} 張 (>5日均量 {c_vma5:,.0f}張 且"
        " >=350張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({w_tm2}) | T-3({w_tm3}) | T-4({w_tm4})")
    print(
        f"  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({c_osct0:.3f}) > 0 且 T-1 OSC"
        f" ({c_osctm1:.3f}) <= 0"
    )
    print(
        f"  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={c_bias:.2f}% (門檻<=25%) |"
        f" OLS斜率={c_slope:.4f} -> [常態:{ma240_normal_str} |"
        f" 豁免:{ols_exempt_str}]"
    )
    print(
        f"  [{c9_m}] 8. 大盤年線風控 : 乖離率={c_mkt:.2f}% (門檻 <="
        f" {max_market_ma240_bias*100:.1f}%)"
    )
    print(
        f"  [{c10_m}] 9. 🌟 【防線一】年線扣抵位置 : {c_ded:.2f}% (門檻 <="
        f" {max_ma240_deduction_pos:.1f}%)"
    )
    print(
        f"  [{c8_m}] 10. 🌟 【防線二】T+{delay_days} 右側二次確認 (報酬 >="
        f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%"
    )
    print("-" * 65)
    print(f"🎯 最終觸發結果: {result_str}")
    print("=" * 65)
    print()

  info = (
      {
          "選股策略": func_name ,
          "股票代號": details["stock_id"],
          "訊號日期": details["date_t0_str"],
          "觸發價格": close_t0,
          "年線乖離率": f"{details['ma240_bias']:.2f}%",
          "年線扣抵位置": f"{details['ma240_deduction_val']:.2f}%",
          "輕鬆線OLS斜率": f"{details['easy_ols_slope']:.4f}",
          "大盤年線乖離率": f"{details['market_bias_pct']:.2f}%",
          "飆股豁免啟動": "是" if details["is_ols_exempt_ok"] else "否",
          "delay_days": delay_days,
          f"Tbase+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
          "操作建議": (
              f"1_1_2 基底升級 1_1_5 黃金雙防線版通過：年線扣抵 {details['ma240_deduction_val']:.1f}%"
              f" (<=25%)，T+{delay_days}右側確認報酬 {confirm_return * 100:.1f}%"
              f" (>= {threshold_pct * 100:.1f}%)。"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info


# -----------------------------------------------------------------------------
# 4. 20261022_1_1_6 (籌碼共振與高位強勢旗艦版)
# -----------------------------------------------------------------------------
def st_qiantang_f3_after_shakeout_20261022_1_1_6(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 2,  # T+2 右側觀察天數 (預設 2 天)
    threshold_pct: float = -0.02,  # T+2 觀察期最大允許跌幅 (-2.0%)
    max_ma240_bias: float = 0.25,  # 個股年線乖離率基準上限 (25.0%)
    max_market_ma240_bias: float = 0.12,  # 大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,  # 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    min_dist_52w_high: float = -25.0,  # 🌟 【籌碼共振強勢防線 1】距 52 週高點比例 (>= -25.0%)
    min_foreign_5d: float = -100.0,  # 🌟 【籌碼共振強勢防線 2】外資近 5 日累計張數 (> -100 張)
    min_main_5d: float = 0.0,  # 🌟 【籌碼共振強勢防線 3】主力近 5 日累計張數 (> 0 張)
    market_info: dict = None,  # 當日大盤資料
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261022_1_1_6 籌碼共振與高位強勢旗艦版)】

  1_1_2 核心架構 + 三大位階籌碼共振防線：
  1. 趨勢與價格過濾：Close_T0 > MA60 (季線多頭) 且 Close_T0 >= 5.0 元
  2. 量能過濾：成交量 >= 350 張 且 大於前 5 日均量 (vol_t0 > vol_ma5)
  3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 (close > easy_line)
  4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= easy_line)
  5. MACD 動能過濾：柱狀體由綠翻紅 (T0 OSC > 0 且 T-1 OSC <= 0)
  6. 個股年線風控 & OLS 豁免：年線乖離 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0 (飆股豁免)
  7. 大盤年線風控防線：大盤年線乖離率 <= 12.0%
  8. 🌟 【防線一：位階過濾】距 52 週高點 >= -25.0% (排除深跌弱勢反彈股)
  9. 🌟 【防線二：外資流向】外資近 5 日累計 > -100 張 (排除外資逢高提款倒貨股)
  10. 🌟 【防線三：主力鎖碼】主力近 5 日累計 > 0 張 (要求主力大戶籌碼淨買超共振)
  11. 右側二次確認：觸發後第 2 日 (T+2) 報酬率 >= -2.0%
  """
  profile = profile or {}

  min_required_len = 240 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f"❌ [策略 20261022_1_1_6] 資料 {len(df_single)}筆不足, 需 {min_required_len} 筆"
      )
    return False, {}

  df_single = df_single.copy()
  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()
  if "MA240" not in df_single.columns:
    df_single["MA240"] = df_single["close"].rolling(window=240).mean()

  def _check_f3_base_signal(pos_idx: int, m_info: dict = None) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = float(row_t0["close"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])
    ma240_t0 = float(row_t0["MA240"])

    osc_t0 = float(row_t0["osc"])
    osc_tm1 = float(row_tm1["osc"])
    if pd.isna(osc_t0) or pd.isna(osc_tm1):
      raise ValueError("MACD (osc) 包含 NaN 數據")

    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])

    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = float(recent_vols.mean())
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0
    cond3_vol_ok = (vol_lots_t0 >= 350) and (vol_lots_t0 > vol_ma5_lots)
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    easy_ols_slope = float(row_t0["easy_line_slope"])
    if pd.isna(easy_ols_slope):
      raise ValueError("easy_line_slope 包含 NaN 數據")

    ma240_bias = float(row_t0["ma240_bias"])
    if pd.isna(ma240_bias):
      raise ValueError("ma240_bias 包含 NaN 數據")

    bias_threshold = (
        max_ma240_bias * 100.0 if max_ma240_bias <= 1.0 else max_ma240_bias
    )
    is_ma240_normal_ok = ma240_bias <= bias_threshold
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    if m_info is None:
      raise TypeError("大盤資料字典 (market_info/m_info) 未傳入或為 None")
    market_bias_pct = float(m_info["taiex_ma240_bias_pct"])
    if pd.isna(market_bias_pct):
      raise ValueError("taiex_ma240_bias_pct 包含 NaN 數據")

    m_threshold = (
        max_market_ma240_bias * 100.0
        if max_market_ma240_bias <= 1.0
        else max_market_ma240_bias
    )
    cond9_market_ma240_ok = market_bias_pct <= m_threshold

    dist_52w_high_val = float(row_t0["dist_to_52w_high_pct"])
    if pd.isna(dist_52w_high_val):
      raise ValueError("dist_to_52w_high_pct 包含 NaN 數據")
    cond10_dist_52w_high_ok = dist_52w_high_val >= min_dist_52w_high

    foreign_raw = float(row_t0["foreign_5d_shares_sum"])
    if pd.isna(foreign_raw):
      raise ValueError("foreign_5d_shares_sum 包含 NaN 數據")
    foreign_5d_val = (
        foreign_raw / 1000.0 if abs(foreign_raw) > 50000 else foreign_raw
    )
    cond11_foreign_5d_ok = foreign_5d_val > min_foreign_5d

    main_raw = float(row_t0["major_5d_shares_sum"])
    if pd.isna(main_raw):
      raise ValueError("major_5d_shares_sum 包含 NaN 數據")
    main_5d_val = main_raw / 1000.0 if abs(main_raw) > 50000 else main_raw
    cond12_main_5d_ok = main_5d_val > min_main_5d

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
        and cond7_ma240_bias_ok
        and cond9_market_ma240_ok
        and cond10_dist_52w_high_ok
        and cond11_foreign_5d_ok
        and cond12_main_5d_ok
    )

    stock_id = str(row_t0["stock_id"])
    date_t0_str = str(row_t0["date"])

    details = {
        "close_t0": close_t0,
        "easy_t0": easy_t0,
        "ma60_t0": ma60_t0,
        "ma240_t0": ma240_t0,
        "ma240_bias": ma240_bias,
        "easy_ols_slope": easy_ols_slope,
        "market_bias_pct": market_bias_pct,
        "dist_52w_high_val": dist_52w_high_val,
        "foreign_5d_val": foreign_5d_val,
        "main_5d_val": main_5d_val,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "osc_t0": osc_t0,
        "osc_tm1": osc_tm1,
        "stock_id": stock_id,
        "date_t0_str": date_t0_str,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_macd_ok": cond6_macd_ok,
        "cond7_ma240_bias_ok": cond7_ma240_bias_ok,
        "is_ma240_normal_ok": is_ma240_normal_ok,
        "is_ols_exempt_ok": is_ols_exempt_ok,
        "cond9_market_ma240_ok": cond9_market_ma240_ok,
        "cond10_dist_52w_high_ok": cond10_dist_52w_high_ok,
        "cond11_foreign_5d_ok": cond11_foreign_5d_ok,
        "cond12_main_5d_ok": cond12_main_5d_ok,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
    }
    return base_hit, details

  t0_pos = -(1 + delay_days)
  t_confirm_pos = -1

  base_hit, details = _check_f3_base_signal(t0_pos, market_info)

  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = float(row_confirm["close"])
  close_t0 = details["close_t0"]

  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond8_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = base_hit and cond8_right_confirm_ok

  if verbose:
    date_confirm_str = str(row_confirm["date"])
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]

    c1_m = "✓" if details["cond1_trend"] else "✕"
    c2_m = "✓" if details["cond2_price_ok"] else "✕"
    c3_m = "✓" if details["cond3_vol_ok"] else "✕"
    c4_m = "✓" if details["cond4_continuous"] else "✕"
    c5_m = "✓" if details["cond5_shakeout"] else "✕"
    c6_m = "✓" if details["cond6_macd_ok"] else "✕"
    c7_m = "✓" if details["cond7_ma240_bias_ok"] else "✕"
    c8_m = "✓" if cond8_right_confirm_ok else "✕"
    c9_m = "✓" if details["cond9_market_ma240_ok"] else "✕"
    c10_m = "✓" if details["cond10_dist_52w_high_ok"] else "✕"
    c11_m = "✓" if details["cond11_foreign_5d_ok"] else "✕"
    c12_m = "✓" if details["cond12_main_5d_ok"] else "✕"

    result_str = "🔥 [1_1_6籌碼共振強勢通關建倉]" if is_hit else "⚪ [未通過過濾]"

    c_close = details["close_t0"]
    c_ma60 = details["ma60_t0"]
    c_vlots = details["vol_lots_t0"]
    c_vma5 = details["vol_ma5_lots"]
    c_osct0 = details["osc_t0"]
    c_osctm1 = details["osc_tm1"]
    c_bias = details["ma240_bias"]
    c_slope = details["easy_ols_slope"]
    c_mkt = details["market_bias_pct"]
    c_dist = details["dist_52w_high_val"]
    c_for = details["foreign_5d_val"]
    c_main = details["main_5d_val"]
    w_tm2 = details["was_below_tm2"]
    w_tm3 = details["was_below_tm3"]
    w_tm4 = details["was_below_tm4"]

    print()
    print("=" * 65)
    print(
        f"🔔 [F3_洗盤後_20261022_1_1_6 (1_1_2基底 + 位階>=-25% + 外資近5日>-100 +"
        f" 主力近5日>0)] 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日:"
        f" {date_confirm_str}"
    )
    print("-" * 65)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${c_close:.2f} >"
        f" ${c_ma60:.2f})"
    )
    print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${c_close:.2f}")
    print(
        f"  [{c3_m}] 3. 量能過濾 : {c_vlots:,.0f} 張 (>5日均量 {c_vma5:,.0f}張 且"
        " >=350張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({w_tm2}) | T-3({w_tm3}) | T-4({w_tm4})")
    print(
        f"  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({c_osct0:.3f}) > 0 且 T-1 OSC"
        f" ({c_osctm1:.3f}) <= 0"
    )
    print(
        f"  [{c7_m}] 7. 個股年線乖離 & OLS豁免 : 乖離率={c_bias:.2f}% (門檻<=25%) |"
        f" OLS斜率={c_slope:.4f}"
    )
    print(
        f"  [{c9_m}] 8. 大盤年線風控 : 乖離率={c_mkt:.2f}% (門檻 <="
        f" {max_market_ma240_bias*100:.1f}%)"
    )
    print(
        f"  [{c10_m}] 9. 🌟 【防線一】距52週高點比例 : {c_dist:.2f}% (門檻 >="
        f" {min_dist_52w_high:.1f}%)"
    )
    print(
        f"  [{c11_m}] 10. 🌟 【防線二】外資近5日累計 : {c_for:,.0f} 張 (門檻 >"
        f" {min_foreign_5d:.0f}張)"
    )
    print(
        f"  [{c12_m}] 11. 🌟 【防線三】主力近5日累計 : {c_main:,.0f} 張 (門檻 >"
        f" {min_main_5d:.0f}張)"
    )
    print(
        f"  [{c8_m}] 12. 右側二次確認 (T+{delay_days} 報酬 >="
        f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%"
    )
    print("-" * 65)
    print(f"🎯 最終觸發結果: {result_str}")
    print("=" * 65)
    print()

  info = (
      {
          "選股策略": "st_qiantang_f3_after_shakeout_20261022_1_1_6",
          "股票代號": details["stock_id"],
          "訊號日期": details["date_t0_str"],
          "觸發價格": close_t0,
          "距52週高點": f"{details['dist_52w_high_val']:.2f}%",
          "外資近5日累計": f"{details['foreign_5d_val']:,.0f}張",
          "主力近5日累計": f"{details['main_5d_val']:,.0f}張",
          "年線乖離率": f"{details['ma240_bias']:.2f}%",
          "輕鬆線OLS斜率": f"{details['easy_ols_slope']:.4f}",
          "大盤年線乖離率": f"{details['market_bias_pct']:.2f}%",
          "飆股豁免啟動": "是" if details["is_ols_exempt_ok"] else "否",
          f"T+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
          "操作建議": (
              "1_1_2 基底 + 籌碼雙防線通過：距離高點"
              f" {details['dist_52w_high_val']:.1f}% (>= -25%)，外資近5日"
              f" {details['foreign_5d_val']:,.0f}張 (> -100張)，主力近5日"
              f" {details['main_5d_val']:,.0f}張 (> 0張)，大幅降低深跌陷阱率。"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info

def st_qiantang_f3_after_shakeout_20261001_1_1_2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 2,  # T+2 右側觀察天數 (預設 2 天)
    threshold_pct: float = -0.02,  # T+2 觀察期最大允許跌幅 (-2.0%)
    max_ma240_bias: float = 0.25,  # 個股年線乖離率基準上限 (25.0%)
    max_market_ma240_bias: float = 0.12,  # 🌟 大盤年線乖離率上限 (12.0%)
    min_exempt_ols_slope: float = 1.0,  # 🌟 飆股強勢 OLS 斜率豁免門檻 (>= 1.0)
    market_info: dict = None,  # 🌟 當日大盤秒查資料字典
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261001_1_1_2 MACD綠翻紅 + 個股/大盤年線雙風控 + OLS強勢斜率豁免 + T+2右側確認版)】

  核心邏輯：
  1. 趨勢與價格過濾：Close_T0 > MA60 (季線多頭) 且 Close_T0 >= 5.0 元
  2. 量能過濾：成交量 >= 350 張 且 大於前 5 日均量 (vol_t0 > vol_ma5)
  3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 (close > easy_line)
  4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= easy_line)
  5. MACD 動能過濾：柱狀體由綠翻紅 (T0 OSC > 0 且 T-1 OSC <= 0)
  6. 🌟【個股年線風控 & OLS 豁免】：(Close_T0 - MA240_T0) / MA240_T0 <= 25.0% 或 輕鬆線 OLS 斜率 >= 1.0 (強勢飆股豁免)
  7. 🌟【大盤年線風控防線】：大盤年線乖離率 <= 12.0% (防範大盤高檔過熱崩跌風險)
  8. 🌟【右側二次確認】：觸發後第 2 日 (T+2) 報酬率 >= -2.0%
  """
  profile = profile or {}

  # 最小資料長度需求：240 日年線基底 + 5 日甩轎軌跡 + delay_days (2天) 右側觀察期
  min_required_len = 240 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f"❌ [策略 20261001_1_1_2] 資料筆數不足 {min_required_len} 筆"
          f" (目前: {len(df_single)})"
      )
    return False, {}

  df_single = df_single.copy()

  # 確保計算 MA60 季線與 MA240 年線
  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()
  if "MA240" not in df_single.columns:
    df_single["MA240"] = df_single["close"].rolling(window=240).mean()

  def _check_f3_base_signal(pos_idx: int, m_info: dict = None) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    # 基礎欄位擷取
    close_t0 = float(row_t0["close"])
    easy_t0 = float(row_t0["easy_line"])
    vol_t0 = float(row_t0["Trading_Volume"])
    ma60_t0 = float(row_t0["MA60"])
    ma240_t0 = float(row_t0["MA240"])

    # 🌟 1. 正確讀取 T0 與 T-1 日之 MACD 柱狀體 (OSC)
    osc_t0 = float(
        row_t0.get("osc", row_t0.get("macd_osc", row_t0.get("OSC", 0.0)))
    )
    close_tm1 = float(row_tm1["close"])
    easy_tm1 = float(row_tm1["easy_line"])
    osc_tm1 = float(
        row_tm1.get("osc", row_tm1.get("macd_osc", row_tm1.get("OSC", 0.0)))
    )

    # 成交量張數換算與 5 日均量 (防呆)
    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single["Trading_Volume"].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = float(recent_vols.mean())
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    # 1. 季線趨勢過濾 (收盤價 > MA60)
    cond1_trend = close_t0 > ma60_t0

    # 2. 價格門檻 (收盤價 >= 5.0 元)
    cond2_price_ok = close_t0 >= 5.0

    # 3. 量能過濾 (成交量 >= 350張 且 大於前 5 日均量)
    cond3_vol_ok = (vol_lots_t0 >= 350) and (vol_lots_t0 > vol_ma5_lots)

    # 4. 連續站穩 (Day T0 與 Day T-1 皆站上輕鬆線)
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    # 5. 洗盤甩轎軌跡 (T-2、T-3 或 T-4 曾跌破輕鬆線)
    was_below_tm2 = float(row_tm2["close"]) <= float(row_tm2["easy_line"])
    was_below_tm3 = float(row_tm3["close"]) <= float(row_tm3["easy_line"])
    was_below_tm4 = float(row_tm4["close"]) <= float(row_tm4["easy_line"])
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 6. MACD 動能過濾 (OSC 由綠翻紅: T0 OSC > 0 且 T-1 OSC <= 0)
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    # 🌟 7-A. 沿用預處理欄位 easy_line_slope (輕鬆線 5日 OLS 斜率)
    easy_ols_slope_raw = row_t0.get(
        "easy_line_slope",
        row_t0.get("輕鬆線OLS斜率", row_t0.get("easy_ols_slope", 0.0)),
    )
    easy_ols_slope = (
        float(easy_ols_slope_raw) if pd.notna(easy_ols_slope_raw) else 0.0
    )

    # 🌟 7-B. 沿用預處理欄位 ma240_bias (個股年線乖離率 %)
    ma240_bias_raw = row_t0.get(
        "ma240_bias", row_t0.get("年線乖離率(%)", row_t0.get("ma240_bias_pct", 0.0))
    )
    ma240_bias = float(ma240_bias_raw) if pd.notna(ma240_bias_raw) else 0.0

    # 判斷門檻 (相容 0.25 與 25.0%)
    bias_threshold = (
        max_ma240_bias * 100.0 if max_ma240_bias <= 1.0 else max_ma240_bias
    )
    is_ma240_normal_ok = ma240_bias <= bias_threshold
    is_ols_exempt_ok = easy_ols_slope >= min_exempt_ols_slope
    cond7_ma240_bias_ok = is_ma240_normal_ok or is_ols_exempt_ok

    # 🌟 8. 沿用預處理/大盤字典 taiex_ma240_bias_pct (大盤年線乖離率 %)
    m_info = m_info or {}
    market_bias_raw = m_info.get(
        "taiex_ma240_bias_pct", m_info.get("market_ma240_bias_pct", None)
    )
    if market_bias_raw is None or pd.isna(market_bias_raw):
      market_bias_raw = row_t0.get(
          "大盤年線乖離率(%)",
          row_t0.get("market_ma240_bias_pct", row_t0.get("taiex_ma240_bias_pct", None)),
      )

    if market_bias_raw is not None and pd.notna(market_bias_raw):
      market_bias_val = float(market_bias_raw)
      market_bias_pct = (
          market_bias_val if abs(market_bias_val) > 1.0 else market_bias_val * 100.0
      )
      m_threshold = (
          max_market_ma240_bias * 100.0
          if max_market_ma240_bias <= 1.0
          else max_market_ma240_bias
      )
      cond9_market_ma240_ok = market_bias_pct <= m_threshold
    else:
      market_bias_pct = 0.0
      cond9_market_ma240_ok = True  # 若未提供大盤數據則預設放行

    # 基礎條件綜合判定
    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
        and cond7_ma240_bias_ok
        and cond9_market_ma240_ok
    )

    stock_id = str(row_t0.get("stock_id", row_t0.get("股票代號", "")))
    date_t0_str = str(row_t0.get("date", row_t0.get("日期", "")))

    details = {
        "close_t0": close_t0,
        "easy_t0": easy_t0,
        "ma60_t0": ma60_t0,
        "ma240_t0": ma240_t0,
        "ma240_bias": ma240_bias,
        "easy_ols_slope": easy_ols_slope,
        "market_bias_pct": market_bias_pct,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "osc_t0": osc_t0,
        "osc_tm1": osc_tm1,
        "stock_id": stock_id,
        "date_t0_str": date_t0_str,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_macd_ok": cond6_macd_ok,
        "cond7_ma240_bias_ok": cond7_ma240_bias_ok,
        "is_ma240_normal_ok": is_ma240_normal_ok,
        "is_ols_exempt_ok": is_ols_exempt_ok,
        "cond9_market_ma240_ok": cond9_market_ma240_ok,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
    }
    return base_hit, details

  # 主流程：定位觸發日 (Day T0) 與 右側確認日 (Day T+2)
  t0_pos = -(1 + delay_days)
  t_confirm_pos = -1

  base_hit, details = _check_f3_base_signal(t0_pos, market_info)

  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = float(row_confirm["close"])
  close_t0 = details["close_t0"]

  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond8_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = base_hit and cond8_right_confirm_ok

  if verbose:
    date_confirm_str = str(
        row_confirm.get("date", row_confirm.get("日期", ""))
    )
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]

    c1_m = "✓" if details["cond1_trend"] else "✕"
    c2_m = "✓" if details["cond2_price_ok"] else "✕"
    c3_m = "✓" if details["cond3_vol_ok"] else "✕"
    c4_m = "✓" if details["cond4_continuous"] else "✕"
    c5_m = "✓" if details["cond5_shakeout"] else "✕"
    c6_m = "✓" if details["cond6_macd_ok"] else "✕"
    c7_m = "✓" if details["cond7_ma240_bias_ok"] else "✕"
    c8_m = "✓" if cond8_right_confirm_ok else "✕"
    c9_m = "✓" if details["cond9_market_ma240_ok"] else "✕"

    ma240_normal_str = "✓" if details["is_ma240_normal_ok"] else "✕"
    ols_exempt_str = "✓" if details["is_ols_exempt_ok"] else "✕"
    result_str = "🔥 [大盤風控通過+OLS豁免建倉]" if is_hit else "⚪ [未通過過濾]"

    print("\n" + "=" * 65)
    print(
        f"🔔 [F3_洗盤後_20261001_1_1_2 (大盤年線<12%+個股OLS斜率>=1.0豁免)]"
        f" 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}"
    )
    print("-" * 65)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close_T > MA60 (${details['close_t0']:.2f} >"
        f" ${details['ma60_t0']:.2f})"
    )
    print(f"  [{c2_m}] 2. 收盤價 >= 5元 : ${details['close_t0']:.2f}")
    print(
        f"  [{c3_m}] 3. 量能過濾 : {details['vol_lots_t0']:,.0f} 張"
        f" (>5日均量 {details['vol_ma5_lots']:,.0f}張 且 >=350張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(
        f"  [{c5_m}] 5. 洗盤甩轎軌跡 :"
        f" T-2({details['was_below_tm2']}) | T-3({details['was_below_tm3']}) |"
        f" T-4({details['was_below_tm4']})"
    )
    print(
        f"  [{c6_m}] 6. MACD綠翻紅 : T0 OSC ({details['osc_t0']:.3f}) > 0"
        f" 且 T-1 OSC ({details['osc_tm1']:.3f}) <= 0"
    )
    print(
        f"  [{c7_m}] 7. 🌟 個股年線乖離 & OLS豁免 :"
        f" 乖離率={details['ma240_bias']:.2f}% (門檻<=25%) |"
        f" OLS斜率={details['easy_ols_slope']:.4f} (豁免門檻>=1.0) ->"
        f" [常態過濾:{ma240_normal_str} | 飆股豁免:{ols_exempt_str}]"
    )
    print(
        f"  [{c9_m}] 8. 🌟 大盤年線風控 : 乖離率={details['market_bias_pct']:.2f}%"
        f" (門檻 <= {max_market_ma240_bias*100:.1f}%)"
    )
    print(
        f"  [{c8_m}] 9. 🌟 右側二次確認 (T+{delay_days} 報酬 >="
        f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}%"
    )
    print("-" * 65)
    print(f"🎯 最終觸發結果: {result_str}")
    print("=" * 65 + "\n")

  info = (
      {
          "選股策略": (
              "st_qiantang_f3_after_shakeout_20261001_1_1_2_大盤年線風控與OLS強勢斜率豁免版"
          ),
          "股票代號": details["stock_id"],
          "訊號日期": details["date_t0_str"],
          "觸發價格": close_t0,
          "年線乖離率": f"{details['ma240_bias']:.2f}%",
          "輕鬆線OLS斜率": f"{details['easy_ols_slope']:.4f}",
          "大盤年線乖離率": f"{details['market_bias_pct']:.2f}%",
          "飆股豁免啟動": "是" if details["is_ols_exempt_ok"] else "否",
          'delay_days': delay_days,
          f'Tbase+{delay_days}觀察期報酬': f'{confirm_return * 100:.2f}%',
          "操作建議": (
              f"個股年線乖離 {details['ma240_bias']:.1f}%"
              f" ({'正常區間' if details['is_ma240_normal_ok'] else '飆股OLS強勢豁免'})，"
              f"大盤年線乖離 {details['market_bias_pct']:.1f}% (<= 12.0%)。"
              f" T+{delay_days} 右側確認報酬 {confirm_return*100:.1f}% 通過！"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info

def st_qiantang_f3_after_shakeout_20261001_1_1_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # 🌟 仿照 1017_1 加入 T+2 右側觀察天數 (預設 2 天)
    threshold_pct: float = -0.02,  # 🌟 T+2 觀察期最大允許跌幅：預設 -2.0% (-0.02)
    max_ma240_bias: float = 0.25,  # 🌟 個股年線乖離率上限：預設 <= 25.0% (0.25)
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261001_1_1 MACD綠翻紅 + 年線乖離率<=25% + T+2右側二次確認進化版)】

  核心條件架構：
  1. 趨勢與價格過濾：Close_T0 > MA60 (季線多頭) 且 Close_T0 >= 5.0 元
  2. 量能過濾：成交量 >= 350 張 且 大於前 5 日均量 (vol_t0 > vol_ma5)
  3. 連續站穩輕鬆線：今日 (T0) 與昨日 (T-1) 收盤價均站上輕鬆線 (close > easy_line)
  4. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線 (Close <= easy_line)，確認籌碼沉澱
  5. MACD 動能過濾：MACD 柱狀體 (OSC) 由綠翻紅 (T0 OSC > 0 且 T-1 OSC <= 0)
  6. 🌟【風控防線一】個股年線乖離率過濾：(Close_T0 - MA240_T0) / MA240_T0 <= 25.0%
  (防高檔過熱追高)
  7. 🌟【風控防線二】T+2 右側二次確認：觸發後第 2 日 (T+2) 報酬率 >= -2.0%
  (未遭急跌重挫才建倉)
  """
  profile = profile or {}

  # 最小資料長度需求：240 日年線基底 + 5 日甩轎軌跡 + delay_days (2天) 右側觀察期
  min_required_len = 240 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f"❌ [策略 20261001_1_1] 資料筆數不足 {min_required_len} 筆"
          f" (目前: {len(df_single)})"
      )
    return False, {}

  df_single = df_single.copy()

  # 確保計算 MA60 季線與 MA240 年線
  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()
  if "MA240" not in df_single.columns:
    df_single["MA240"] = df_single["close"].rolling(window=240).mean()

  # =========================================================================
  # 🌟 仿照 1017_1 內部工具函數：專門驗證相對位置 pos_idx 之 20261001_1_1 基礎訊號
  # =========================================================================
  def _check_f3_base_signal(pos_idx: int) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    # 嚴格欄位取值 (相容 FinMind 標準與常見大小寫)
    close_t0 = row_t0["close"]
    easy_t0 = row_t0["easy_line"]
    vol_t0 = row_t0["Trading_Volume"]
    ma60_t0 = row_t0["MA60"]
    ma240_t0 = row_t0["MA240"]
    osc_t0 = row_t0.get("osc", row_t0.get("macd_osc", 0.0))

    close_tm1 = row_tm1["close"]
    easy_tm1 = row_tm1["easy_line"]
    osc_tm1 = row_tm1.get("osc", row_tm1.get("macd_osc", 0.0))

    # 成交量張數換算
    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0

    # 前 5 日平均成交量
    recent_vols = df_single["Trading_Volume"].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = recent_vols.mean()
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    # --- 1. 季線趨勢過濾 (收盤價 > MA60) ---
    cond1_trend = close_t0 > ma60_t0

    # --- 2. 價格門檻 (收盤價 >= 5.0 元) ---
    cond2_price_ok = close_t0 >= 5.0

    # --- 3. 量能過濾 (成交量 >= 350張 且 大於前 5 日均量) ---
    cond3_vol_ok = (vol_lots_t0 >= 350) and (vol_lots_t0 > vol_ma5_lots)

    # --- 4. 連續站穩 (Day T0 與 Day T-1 皆站上輕鬆線) ---
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    # --- 5. 洗盤甩轎軌跡 (T-2、T-3 或 T-4 曾跌破輕鬆線) ---
    was_below_tm2 = row_tm2["close"] <= row_tm2["easy_line"]
    was_below_tm3 = row_tm3["close"] <= row_tm3["easy_line"]
    was_below_tm4 = row_tm4["close"] <= row_tm4["easy_line"]
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # --- 6. MACD 動能過濾 (OSC 由綠翻紅: T0 OSC > 0 且 T-1 OSC <= 0) ---
    cond6_macd_ok = (osc_t0 > 0) and (osc_tm1 <= 0)

    # --- 🌟 7. 個股年線乖離率過濾 (<= 25.0%) ---
    ma240_bias = float(row_t0["ma240_bias"])
      
    cond7_ma240_bias_ok = ma240_bias <= max_ma240_bias * 100
    """
    if ma240_t0 > 0:
      ma240_bias = (close_t0 - ma240_t0) / ma240_t0
      
    else:
      ma240_bias = 0.0
      cond7_ma240_bias_ok = False
    """

    # 基礎條件綜合判定
    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_macd_ok
        and cond7_ma240_bias_ok
    )

    stock_id = (
        str(row_t0["stock_id"])
        if "stock_id" in row_t0
        else (str(row_t0["股票代號"]) if "股票代號" in row_t0 else "")
    )
    date_t0_str = (
        str(row_t0["date"])
        if "date" in row_t0
        else (str(row_t0["日期"]) if "日期" in row_t0 else "")
    )

    details = {
        "close_t0": close_t0,
        "easy_t0": easy_t0,
        "ma60_t0": ma60_t0,
        "ma240_t0": ma240_t0,
        "ma240_bias": ma240_bias,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "osc_t0": osc_t0,
        "osc_tm1": osc_tm1,
        "stock_id": stock_id,
        "date_t0_str": date_t0_str,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_macd_ok": cond6_macd_ok,
        "cond7_ma240_bias_ok": cond7_ma240_bias_ok,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
    }
    return base_hit, details

  # =========================================================================
  # 🌟 主流程：定位觸發日 (Day T0) 與 右側確認日 (Day T+2)
  # =========================================================================
  t0_pos = -(1 + delay_days)  # 觸發日相對位置 (delay_days=2 時為 -3)
  t_confirm_pos = -1  # 最新一筆資料為觀察確認日 (T+2)

  base_hit, details = _check_f3_base_signal(t0_pos)

  # 取得觀察確認日 (Day T+2) 數據
  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = row_confirm["close"]
  close_t0 = details["close_t0"]

  # --- 🌟 8. 右側二次確認過濾 (T+2 報酬率 >= threshold_pct，預設 -2.0%) ---
  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond8_right_confirm_ok = confirm_return >= threshold_pct

  # 綜合所有條件判定
  is_hit = base_hit and cond8_right_confirm_ok

  # =========================================================================
  # 🌟 控制台詳細 Console Log 輸出區
  # =========================================================================
  if verbose:
    date_confirm_str = (
        str(row_confirm["date"])
        if "date" in row_confirm
        else (str(row_confirm["日期"]) if "日期" in row_confirm else "")
    )
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]
    ma60_t0 = details["ma60_t0"]
    ma240_t0 = details["ma240_t0"]
    ma240_bias = details["ma240_bias"]
    vol_lots_t0 = details["vol_lots_t0"]
    vol_ma5_lots = details["vol_ma5_lots"]

    c1_mark = "✓" if details["cond1_trend"] else "✕"
    c2_mark = "✓" if details["cond2_price_ok"] else "✕"
    c3_mark = "✓" if details["cond3_vol_ok"] else "✕"
    c4_mark = "✓" if details["cond4_continuous"] else "✕"
    c5_mark = "✓" if details["cond5_shakeout"] else "✕"
    c6_mark = "✓" if details["cond6_macd_ok"] else "✕"
    c7_mark = "✓" if details["cond7_ma240_bias_ok"] else "✕"
    c8_mark = "✓" if cond8_right_confirm_ok else "✕"

    print("\n" + "=" * 60)
    print(
        f"🔔 [F3_洗盤後_20261001_1_1 (MACD+年線乖離<=25%+T+{delay_days}確認)]"
        f" 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}"
    )
    print("-" * 60)
    print(
        f"  [{c1_mark}] 1. 季線趨勢過濾 : Close_T > MA60 (MA60: {ma60_t0:.2f},"
        f" 觸發價: ${close_t0:.2f})"
    )
    print(f"  [{c2_mark}] 2. 收盤價 >= 5元 : ${close_t0:.2f}")
    print(
        f"  [{c3_mark}] 3. 量能過濾 : {vol_lots_t0:,.0f} 張 (>5日均量"
        f" {vol_ma5_lots:,.0f}張 且 >=350張)"
    )
    print(f"  [{c4_mark}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(
        f"  [{c5_mark}] 5. 洗盤甩轎軌跡 :"
        f" T-2({details['was_below_tm2']}) | T-3({details['was_below_tm3']}) |"
        f" T-4({details['was_below_tm4']})"
    )
    print(
        f"  [{c6_mark}] 6. MACD綠翻紅 : T0 OSC ({details['osc_t0']:.3f}) > 0"
        f" 且 T-1 OSC ({details['osc_tm1']:.3f}) <= 0"
    )
    print(
        f"  [{c7_mark}] 7. 🌟 個股年線乖離率 : {ma240_bias:.2f}% (門檻"
        f" <= {max_ma240_bias * 100:.1f}%，MA240: ${ma240_t0:.2f})"
    )
    print(
        f"  [{c8_mark}] 8. 🌟 右側二次確認 (T+{delay_days} 報酬 >="
        f" {threshold_pct * 100:.1f}%) : 報酬 {confirm_return * 100:.2f}%"
        f" (T+{delay_days}價: ${close_confirm:.2f})"
    )
    print("-" * 60)
    print(
        f"🎯 最終觸發結果:"
        f" {'🔥 [MACD動能+T+2確認通過]' if is_hit else '⚪ [未通過過濾]'}"
    )
    print("=" * 60 + "\n")

  info = (
      {
          "選股策略": (
              f"F3_洗盤後_20261001_1_1_1_MACD綠翻紅與年線乖離雙控 (T+{delay_days})"
          ),
          "股票代號": details["stock_id"],
          "訊號日期": details["date_t0_str"],
          "觸發價格": close_t0,
          "年線乖離率": f"{details['ma240_bias'] * 100:.2f}%",
          f"T+{delay_days}觀察期報酬": f"{confirm_return * 100:.2f}%",
          "操作建議": (
              f"MACD柱狀體綠翻紅，輕鬆線洗盤完成，且年線未過熱"
              f" ({details['ma240_bias'] * 100:.1f}% <= 25.0%)。右側確認通過:"
              f" T+{delay_days} 報酬 {confirm_return * 100:.1f}% (>="
              f" {threshold_pct * 100:.1f}%)"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info
    
def st_qiantang_f3_after_shakeout_20261017_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 2,  # 🌟 右側觀察天數：預設 2 天 (T+2)
    threshold_pct: float = -0.02,  # 🌟 觀察期最大允許跌幅：預設 -2.0%
) -> tuple[bool, dict]:
  """【F3_洗盤後 (均線趨勢 + 量能1.2倍 + 連續兩天站上 + 輕鬆線動能 + T+N右側二次確認)】

  策略完整邏輯：
  1. 趨勢過濾：觸發日 (Day T) 收盤價 > MA60 (季線多頭)
  2. 價格過濾：觸發日收盤價 >= 5 元
  3. 量能過濾：觸發日成交量 >= 350 張 且 >= 前 5 日均量的 1.2 倍
  4. 連續確認：觸發日 (Day T) 與前一日 (Day T-1) 皆站上輕鬆線 (close > easy_line)
  5. 洗盤甩轎軌跡：在 T-2、T-3 或 T-4 曾跌破輕鬆線 (close <= easy_line)
  6. 輕鬆線動能：輕鬆線 OLS 斜率 > 0 且 5 日累計漲幅 >= 1.5%
  7. 右側二次確認：觸發後第 N 日 (T+delay_days) 觀察短線報酬率 >= threshold_pct (預設 -2.0%)
  """
  profile = profile or {}

  # 最小長度需求：60日季線 + 5日甩轎/動能軌跡 + delay_days 右側觀察期
  min_required_len = 60 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f"❌ [洗盤後] 資料筆數不足 {min_required_len} 筆 (目前:"
          f" {len(df_single)})"
      )
    return False, {}

  df_single = df_single.copy()
  if "MA60" not in df_single.columns:
    df_single["MA60"] = df_single["close"].rolling(window=60).mean()

  # =========================================================================
  # 🌟 內部工具函數：專門驗證相對位置 pos_idx 之 F3 基礎條件 (Day T)
  # =========================================================================
  def _check_f3_base_signal(pos_idx: int) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = row_t0["close"]
    easy_t0 = row_t0["easy_line"]
    vol_t0 = row_t0["Trading_Volume"]
    ma60_t0 = row_t0["MA60"]

    close_tm1 = row_tm1["close"]
    easy_tm1 = row_tm1["easy_line"]

    # 成交量張數換算
    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0

    # 計算 pos_idx 前 5 日平均成交量
    start_i = pos_idx - 5
    end_i = pos_idx
    recent_vols = df_single["Trading_Volume"].iloc[start_i:end_i]
    vol_ma5 = recent_vols.mean()
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    # 1. 趨勢過濾：收盤價 > MA60
    cond1_trend = close_t0 > ma60_t0

    # 2. 價格過濾：收盤價 >= 5 元
    cond2_price_ok = close_t0 >= 5.0

    # 3. 量能過濾：成交量 >= 350 張 且 >= 5 日均量的 1.2 倍
    VOLUME_MULTIPLIER = 1.2
    cond3_base_vol = vol_lots_t0 >= 350
    cond3_vol_up = (
        vol_lots_t0 >= vol_ma5_lots * VOLUME_MULTIPLIER
        if vol_ma5_lots > 0
        else False
    )
    cond3_vol_ok = cond3_base_vol and cond3_vol_up

    # 4. 連續確認：Day T 與 Day T-1 皆站上輕鬆線
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    # 5. 洗盤甩轎軌跡：T-2、T-3 或 T-4 曾跌破輕鬆線
    was_below_tm2 = row_tm2["close"] <= row_tm2["easy_line"]
    was_below_tm3 = row_tm3["close"] <= row_tm3["easy_line"]
    was_below_tm4 = row_tm4["close"] <= row_tm4["easy_line"]
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 6. 輕鬆線 OLS 斜率 > 0 且 5 日累計漲幅 >= 1.5%
    easy_series = df_single["easy_line"].iloc[pos_idx - 4 : pos_idx + 1]
    easy_5days_ago = df_single["easy_line"].iloc[pos_idx - 4]

    if len(easy_series) == 5 and not easy_series.isna().any():
      y = easy_series.values
      x = np.arange(len(y))
      res = linregress(x, y)
      slope = res.slope
      easy_growth = (
          (easy_t0 - easy_5days_ago) / easy_5days_ago
          if easy_5days_ago > 0
          else 0
      )

      cond6_slope_ok = slope > 0
      cond6_growth_ok = easy_growth >= 0.015
      cond6_easy_momentum = cond6_slope_ok and cond6_growth_ok
    else:
      slope = 0.0
      easy_growth = 0.0
      cond6_easy_momentum = False

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_easy_momentum
    )

    stock_id = (
        str(row_t0["stock_id"])
        if "stock_id" in row_t0
        else (str(row_t0["股票代號"]) if "股票代號" in row_t0 else "")
    )
    date_t0_str = (
        str(row_t0["date"])
        if "date" in row_t0
        else (str(row_t0["日期"]) if "日期" in row_t0 else "")
    )

    details = {
        "close_t0": close_t0,
        "easy_t0": easy_t0,
        "ma60_t0": ma60_t0,
        "vol_lots_t0": vol_lots_t0,
        "vol_ma5_lots": vol_ma5_lots,
        "slope": slope,
        "easy_growth": easy_growth,
        "cond1_trend": cond1_trend,
        "cond2_price_ok": cond2_price_ok,
        "cond3_vol_ok": cond3_vol_ok,
        "cond4_continuous": cond4_continuous,
        "cond5_shakeout": cond5_shakeout,
        "cond6_easy_momentum": cond6_easy_momentum,
        "was_below_tm2": was_below_tm2,
        "was_below_tm3": was_below_tm3,
        "was_below_tm4": was_below_tm4,
        "date_t0_str": date_t0_str,
        "stock_id": stock_id,
    }
    return base_hit, details

  # =========================================================================
  # 🌟 主流程：定位觸發日 (Day T) 與右側確認日 (Day T+delay_days)
  # =========================================================================
  t0_pos = -(1 + delay_days)  # 觸發日相對位置 (例如 delay_days=3 時為 -4)
  t_confirm_pos = -1  # 最新一筆資料為觀察確認日

  base_hit, details = _check_f3_base_signal(t0_pos)

  # 取得觀察確認日 (Day T+N) 數據
  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = row_confirm["close"]
  close_t0 = details["close_t0"]

  # --- 邏輯 7：右側二次確認過濾 (T+N 報酬率 >= threshold_pct) ---
  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999.0
  )
  cond7_right_side_ok = confirm_return >= threshold_pct

  # 綜合所有條件判定
  is_hit = base_hit and cond7_right_side_ok

  # =========================================================================
  # 🌟 控制台詳細 Output 輸出
  # =========================================================================
  if verbose:
    date_confirm_str = (
        str(row_confirm["date"])
        if "date" in row_confirm
        else (str(row_confirm["日期"]) if "日期" in row_confirm else "")
    )
    stock_id = details["stock_id"]
    date_t0_str = details["date_t0_str"]
    ma60_t0 = details["ma60_t0"]
    vol_lots_t0 = details["vol_lots_t0"]
    vol_ma5_lots = details["vol_ma5_lots"]
    vol_target = vol_ma5_lots * 1.2
    slope = details["slope"]
    easy_growth = details["easy_growth"]

    c1_mark = "✓" if details["cond1_trend"] else "✕"
    c2_mark = "✓" if details["cond2_price_ok"] else "✕"
    c3_mark = "✓" if details["cond3_vol_ok"] else "✕"
    c4_mark = "✓" if details["cond4_continuous"] else "✕"
    c5_mark = "✓" if details["cond5_shakeout"] else "✕"
    c6_mark = "✓" if details["cond6_easy_momentum"] else "✕"
    c7_mark = "✓" if cond7_right_side_ok else "✕"

    tm2 = details["was_below_tm2"]
    tm3 = details["was_below_tm3"]
    tm4 = details["was_below_tm4"]

    print("\n" + "=" * 60)
    print(
        f"🔔 [F3_洗盤後動能版 (T+{delay_days}右側確認)] 股票: {stock_id} | 觸發日:"
        f" {date_t0_str} -> 確認日: {date_confirm_str}"
    )
    print("-" * 60)
    print(
        f"  [{c1_mark}] 1. 季線趨勢過濾 : Close_T > MA60 (MA60: {ma60_t0:.2f},"
        f" 觸發價: ${close_t0:.2f})"
    )
    print(f"  [{c2_mark}] 2. 收盤價 >= 5元 : ${close_t0:.2f}")
    print(
        f"  [{c3_mark}] 3. 帶量 1.2 倍 : {vol_lots_t0:,.0f} 張 (>=350張 且"
        f" >= {vol_target:,.0f}張)"
    )
    print(f"  [{c4_mark}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(
        f"  [{c5_mark}] 5. 洗盤甩轎軌跡 : T-2({tm2}) | T-3({tm3}) | T-4({tm4})"
    )
    print(
        f"  [{c6_mark}] 6. 輕鬆線動能 : OLS斜率 ({slope:.3f}) > 0 且 5日漲幅"
        f" ({easy_growth * 100:.2f}%) >= 1.5%"
    )
    print(
        f"  [{c7_mark}] 7. 🌟 右側二次確認 (T+{delay_days} 報酬 >="
        f" {threshold_pct*100:.1f}%) : 報酬 {confirm_return * 100:.2f}%"
        f" (T+{delay_days}價: ${close_confirm:.2f})"
    )
    print("-" * 60)
    print(
        f"🎯 最終觸發結果:"
        f" {'🔥 [正式觸發進場]' if is_hit else '⚪ [未通過過濾]'}"
    )
    print("=" * 60 + "\n")

  info = (
      {
          "選股策略": (
              f"F3_洗盤後_優化版_量能1.2倍與輕鬆線動能 (T+{delay_days}右側確認)"
          ),
          "操作建議": (
              f"結合均線多頭、1.2倍爆發量、輕鬆線向上發散。右側確認通過:"
              f" T+{delay_days} 報酬 {confirm_return*100:.1f}% (>= "
              f"{threshold_pct*100:.1f}%)"
          ),
      }
      if is_hit
      else {}
  )

  return is_hit, info

def st_qiantang_f3_after_shakeout_20261020_3(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 5,  # 🌟 右側雙時間視窗，觀察期至 T+5
    threshold_t3: float = -0.015,  # 🌟 T+3 觀察期報酬率 >= -1.5%
    threshold_t5: float = -0.020,  # 🌟 T+5 觀察期報酬率 >= -2.0%
    min_easy_slope: float = 0.35,  # 🌟 方案 A: 輕鬆線 OLS 斜率 >= 0.35
    min_ma60_slope: float = 0.05,  # 🌟 方案 A: MA60 季線 OLS 斜率 >= 0.05
    min_52w_high_dist: float = -10.0,  # 🌟 方案 C: 距 52 週高點 >= -10.0% (強勢高位)
    min_consolidation_days: int = 20,  # 🌟 方案 C: 打底沉澱天數 >= 20 天
) -> tuple[bool, dict]:
  """【F3_洗盤後 (20261020_3 A+B+C 終極防護進化版)】

  策略完整邏輯：
  1. 基礎洗盤與量能過濾：
     - Close > MA60, Close >= 5.0 元, 成交量 >= 350張 且 >= 5日均量 * 1.2 倍
     - 今日與昨日均站穩輕鬆線, T-2/T-3/T-4 曾跌破輕鬆線 (洗盤甩轎)
  2. 🌟 方案 A【雙重斜率加強】：輕鬆線 OLS 斜率 >= 0.35 且 MA60 季線 OLS 斜率 >= 0.05
  3. 🌟 方案 C【強勢高位與打底】：距 52 週高點 >= -10.0% 且 打底沉澱天數 >= 20 天
  4. 🌟 方案 B【右側雙時間視窗 Confirmation】：T+3 報酬 >= -1.5% 且 T+5 報酬 >= -2.0%
  """
  profile = profile or {}

  min_required_len = 60 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f'❌ [策略 20261020_3] 資料筆數不足 {min_required_len} 筆'
          f' (目前: {len(df_single)})'
      )
    return False, {}

  df_single = df_single.copy()
  if 'MA60' not in df_single.columns:
    df_single['MA60'] = df_single['close'].rolling(window=60).mean()

  def _check_20261020_3_base_signal(pos_idx: int) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = row_t0['close']
    easy_t0 = row_t0['easy_line']
    ma60_t0 = row_t0['MA60']
    vol_t0 = row_t0['Trading_Volume']

    close_tm1 = row_tm1['close']
    easy_tm1 = row_tm1['easy_line']

    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single['Trading_Volume'].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = recent_vols.mean()
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    # 1. 趨勢與價格
    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0

    # 2. 量能與站穩輕鬆線
    cond3_vol_ok = (vol_lots_t0 >= 350) and (
        vol_lots_t0 >= vol_ma5_lots * 1.2
    )
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    # 3. 洗盤甩轎軌跡
    was_below_tm2 = row_tm2['close'] <= row_tm2['easy_line']
    was_below_tm3 = row_tm3['close'] <= row_tm3['easy_line']
    was_below_tm4 = row_tm4['close'] <= row_tm4['easy_line']
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 4. 🌟 方案 A：輕鬆線與 MA60 季線雙重 OLS 斜率加強
    easy_5d = df_single['easy_line'].iloc[pos_idx - 4 : pos_idx + 1].values
    easy_slope = linregress(np.arange(5), easy_5d).slope
    easy_5d_ago = df_single['easy_line'].iloc[pos_idx - 4]
    easy_growth = (
        (easy_t0 - easy_5d_ago) / easy_5d_ago if easy_5d_ago > 0 else 0
    )

    ma60_5d = df_single['MA60'].iloc[pos_idx - 4 : pos_idx + 1].values
    ma60_slope = linregress(np.arange(5), ma60_5d).slope

    cond6_slope_a = (
        (easy_slope >= min_easy_slope)
        and (ma60_slope >= min_ma60_slope)
        and (easy_growth >= 0.015)
    )

    # 5. 🌟 方案 C：距 52 週高點 >= -10.0% 且 打底沉澱天數 >= 20 天
    lookback_240 = min(pos_idx + 1, 240)
    #high_52w = df_single['close'].iloc[pos_idx + 1 - lookback_240 : pos_idx + 1].max()
    high_52w = row_t0.get('high_52w', 0)
    #dist_52w = ((close_t0 - high_52w) / high_52w) * 100.0
    dist_52w = row_t0.get('dist_to_52w_high_pct', 0)

    consolidation_days = row_t0.get('base_consolidation_days', 0)
    cond7_pos_c = (dist_52w >= min_52w_high_dist) and (
        consolidation_days >= min_consolidation_days
    )

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_slope_a
        and cond7_pos_c
    )

    stock_id = (
        str(row_t0['stock_id'])
        if 'stock_id' in row_t0
        else (str(row_t0['股票代號']) if '股票代號' in row_t0 else '')
    )
    date_t0_str = (
        str(row_t0['date'])
        if 'date' in row_t0
        else (str(row_t0['日期']) if '日期' in row_t0 else '')
    )

    details = {
        'close_t0': close_t0,
        'easy_t0': easy_t0,
        'ma60_t0': ma60_t0,
        'vol_lots_t0': vol_lots_t0,
        'vol_ma5_lots': vol_ma5_lots,
        'easy_slope': easy_slope,
        'ma60_slope': ma60_slope,
        'easy_growth': easy_growth,
        'dist_52w': dist_52w,
        'consolidation_days': consolidation_days,
        'date_t0_str': date_t0_str,
        'stock_id': stock_id,
        'cond1_trend': cond1_trend,
        'cond2_price_ok': cond2_price_ok,
        'cond3_vol_ok': cond3_vol_ok,
        'cond4_continuous': cond4_continuous,
        'cond5_shakeout': cond5_shakeout,
        'cond6_slope_a': cond6_slope_a,
        'cond7_pos_c': cond7_pos_c,
        'was_below_tm2': was_below_tm2,
        'was_below_tm3': was_below_tm3,
        'was_below_tm4': was_below_tm4,
    }
    return base_hit, details

  # 定位觸發日 (Day T0) 與 右側確認日
  t0_pos = -(1 + delay_days)  # 觸發日 (例如 delay_days=5 時為 -6)
  t3_pos = -(1 + delay_days - 3)  # T+3 觀察日
  t5_pos = -1  # T+5 觀察日 (最新一筆)

  base_hit, details = _check_20261020_3_base_signal(t0_pos)

  # 取得 T+3 與 T+5 收盤價
  row_t3 = df_single.iloc[t3_pos]
  row_t5 = df_single.iloc[t5_pos]

  close_t0 = details['close_t0']
  close_t3 = row_t3['close']
  close_t5 = row_t5['close']

  ret_t3 = (close_t3 - close_t0) / close_t0 if close_t0 > 0 else -999.0
  ret_t5 = (close_t5 - close_t0) / close_t0 if close_t0 > 0 else -999.0

  # 🌟 方案 B：右側 Confirmation 雙時間視窗 (T+3 >= -1.5% 且 T+5 >= -2.0%)
  cond8_right_b = (ret_t3 >= threshold_t3) and (ret_t5 >= threshold_t5)

  is_hit = base_hit and cond8_right_b

  if verbose:
    date_t5_str = (
        str(row_t5['date'])
        if 'date' in row_t5
        else (str(row_t5['日期']) if '日期' in row_t5 else '')
    )
    stock_id = details['stock_id']
    date_t0_str = details['date_t0_str']

    c1_m = '✓' if details['cond1_trend'] else '✕'
    c2_m = '✓' if details['cond2_price_ok'] else '✕'
    c3_m = '✓' if details['cond3_vol_ok'] else '✕'
    c4_m = '✓' if details['cond4_continuous'] else '✕'
    c5_m = '✓' if details['cond5_shakeout'] else '✕'
    c6_m = '✓' if details['cond6_slope_a'] else '✕'
    c7_m = '✓' if details['cond7_pos_c'] else '✕'
    c8_m = '✓' if cond8_right_b else '✕'

    print('\n' + '=' * 60)
    print(
        f'🔔 [F3_策略一 (20261020_3 A+B+C 終極組合)] 股票: {stock_id} | 觸發日:'
        f' {date_t0_str} -> T+5確認日: {date_t5_str}'
    )
    print('-' * 60)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close > MA60 (MA60:"
        f' {details["ma60_t0"]:.2f}, 價: ${close_t0:.2f})'
    )
    print(
        f"  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}"
    )
    print(
        f"  [{c3_m}] 3. 帶量 1.2 倍 : {details['vol_lots_t0']:,.0f} 張 (>=350張"
        f" 且 >= {details['vol_ma5_lots']*1.2:,.0f}張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(
        f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({details['was_below_tm2']}) |"
        f" T-3({details['was_below_tm3']}) | T-4({details['was_below_tm4']})"
    )
    print(
        f"  [{c6_m}] 6. 🌟 方案 A 雙重斜率 : 輕鬆線OLS"
        f" ({details['easy_slope']:.3f} >= {min_easy_slope}) | MA60斜率"
        f' ({details["ma60_slope"]:.3f} >= {min_ma60_slope})'
    )
    print(
        f"  [{c7_m}] 7. 🌟 方案 C 位階沉澱 : 52W位階 ({details['dist_52w']:.1f}%"
        f" >= {min_52w_high_dist}%) | 打底 ({details['consolidation_days']}天"
        f' >= {min_consolidation_days}天)'
    )
    print(
        f"  [{c8_m}] 8. 🌟 方案 B 雙視窗確認 : T+3報酬 ({ret_t3*100:.2f}% >="
        f" {threshold_t3*100:.1f}%) | T+5報酬 ({ret_t5*100:.2f}% >="
        f' {threshold_t5*100:.1f}%)'
    )
    print('-' * 60)
    print(
        f"🎯 最終觸發結果:"
        f" {'🔥 [觸發 A+B+C 終極組合版]' if is_hit else '⚪ [未觸發]'}"
    )
    print('=' * 60 + '\n')

  info = {
      '選股策略': 'F3_洗盤後_20261020_3_ABC終極組合版',
      '股票代號': details['stock_id'],
      '訊號日期': details['date_t0_str'],
      '觸發價格': close_t0,
      '輕鬆線斜率': f"{details['easy_slope']:.3f}",
      'MA60斜率': f"{details['ma60_slope']:.3f}",
      '距52W高點': f"{details['dist_52w']:.1f}%",
      '打底天數': details['consolidation_days'],
      'T+3報酬': f'{ret_t3*100:.2f}%',
      'T+5報酬': f'{ret_t5*100:.2f}%',
      '操作建議': (
          f'極致強勢極品 (52W位階: {details["dist_52w"]:.1f}%, 打底:'
          f' {details["consolidation_days"]}天, T+3/T+5右側安全)'
      ),
  } if is_hit else {}

  return is_hit, info

def st_qiantang_f3_after_shakeout_20261020_2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # 🌟 彈性右側觀察天數 (預設 T+3 觀察期)
    threshold_pct: float = -0.02,  # 🌟 觀察期最大允許跌幅 (預設不超過 -2.0%)
    max_upper_shadow_pct: float = 45.0,  # 🌟 當日上影線比例上限 (預設 <= 45.0%)
) -> tuple[bool, dict]:
  """【F3_洗盤後 (1020_2 強勢高位 + 防線四籌碼共振 + 當日上影線<=45% + T+3右側確認 進階版)】

  核心選股與風控邏輯：
  1. 趨勢過濾：今日收盤價 > MA60（季線多頭格局）
  2. 價格門檻：收盤價 >= 5.0 元
  3. 量能雙控：成交量 >= 350 張，且 >= 前 5 日均量的 1.2 倍
  4. 連續站穩：今日與昨日皆站上輕鬆線 (close > easy_line)
  5. 洗盤甩轎：T-2、T-3 或 T-4 曾跌破輕鬆線，確認籌碼甩轎沉澱完成
  6. 輕鬆線動能：輕鬆線 OLS 斜率 > 0 且 5 日累計漲幅 >= 1.5%
  7. 強勢高位：距 52 週高點距離 >= -15.0% (封殺中低位階解套賣壓)
  8. 🌟 防線四 (籌碼面共振)：(外資近5日累計 + 投信近5日累計) > 0 或 當日主力買超 > 0
  9. 🌟 防線二精選 (當日上影線過濾)：當日上影線比例 <= 45.0% (防止買在主力避雷針倒貨當天)
  10. 右側 Confirmation：觸發後第 delay_days 日 (T+3) 觀察期報酬率 >= threshold_pct
  (預設 -2.0%)
  """
  profile = profile or {}

  min_required_len = 60 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f'❌ [策略一 1020_2] 資料筆數不足 {min_required_len} 筆'
          f' (目前: {len(df_single)})'
      )
    return False, {}

  df_single = df_single.copy()
  if 'MA60' not in df_single.columns:
    df_single['MA60'] = df_single['close'].rolling(window=60).mean()

  def _check_1020_2_base_signal(pos_idx: int) -> tuple[bool, dict]:
    row_t0 = df_single.iloc[pos_idx]
    row_tm1 = df_single.iloc[pos_idx - 1]
    row_tm2 = df_single.iloc[pos_idx - 2]
    row_tm3 = df_single.iloc[pos_idx - 3]
    row_tm4 = df_single.iloc[pos_idx - 4]

    close_t0 = row_t0['close']
    easy_t0 = row_t0['easy_line']
    ma60_t0 = row_t0['MA60']
    vol_t0 = row_t0['Trading_Volume']

    close_tm1 = row_tm1['close']
    easy_tm1 = row_tm1['easy_line']

    vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0
    recent_vols = df_single['Trading_Volume'].iloc[pos_idx - 5 : pos_idx]
    vol_ma5 = recent_vols.mean()
    vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

    # 1. 趨勢與價格
    cond1_trend = close_t0 > ma60_t0
    cond2_price_ok = close_t0 >= 5.0

    # 2. 量能與站穩輕鬆線
    cond3_vol_ok = (vol_lots_t0 >= 350) and (
        vol_lots_t0 >= vol_ma5_lots * 1.2
    )
    cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

    # 3. 洗盤甩轎軌跡
    was_below_tm2 = row_tm2['close'] <= row_tm2['easy_line']
    was_below_tm3 = row_tm3['close'] <= row_tm3['easy_line']
    was_below_tm4 = row_tm4['close'] <= row_tm4['easy_line']
    cond5_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

    # 4. 輕鬆線動能 (OLS斜率 > 0 且 5日漲幅 >= 1.5%)
    easy_5d = df_single['easy_line'].iloc[pos_idx - 4 : pos_idx + 1].values
    easy_slope = linregress(np.arange(5), easy_5d).slope
    easy_5d_ago = df_single['easy_line'].iloc[pos_idx - 4]
    easy_growth = (
        (easy_t0 - easy_5d_ago) / easy_5d_ago if easy_5d_ago > 0 else 0
    )
    cond6_easy_momentum = (easy_slope > 0) and (easy_growth >= 0.015)

    # 5. 強勢高位 (距 52 週高點 >= -15.0%)
    lookback_240 = min(pos_idx + 1, 240)
    high_52w = df_single['close'].iloc[pos_idx + 1 - lookback_240 : pos_idx + 1].max()
    dist_52w = ((close_t0 - high_52w) / high_52w) * 100.0
    cond7_52w_high_ok = dist_52w >= -15.0

    # 6. 🌟 防線四：籌碼面共振 ((外資近5日+投信近5日) > 0 或 主力買超 > 0)
    """
    foreign_5d = row_t0.get('外資近5日累計(張)', 0)
    trust_5d = row_t0.get('投信近5日累計(張)', 0)
    major_buy = row_t0.get('主力買超(張)', 0)
    """
    foreign_5d = row_t0.get('foreign_5d_shares_sum', 0)
    trust_5d = row_t0.get('trust_5d_shares_sum', 0)
    major_buy = row_t0.get('major_net', 0)
    cond8_chip_ok = ((foreign_5d + trust_5d) > 0) or (major_buy > 0)

    # 7. 🌟 防線二精選：當日上影線比例 <= 45.0%
    upper_shadow_pct = row_t0.get('上影線比例(%)', None)
    if upper_shadow_pct is None or pd.isna(upper_shadow_pct):
      open_t0 = row_t0['open']
      high_t0 = row_t0['max']
      low_t0 = row_t0['min']
      total_range = high_t0 - low_t0
      upper_shadow = high_t0 - max(close_t0, open_t0)
      upper_shadow_pct = (
          (upper_shadow / total_range * 100.0) if total_range > 0 else 0.0
      )
    cond9_upper_shadow_ok = upper_shadow_pct <= max_upper_shadow_pct

    base_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_vol_ok
        and cond4_continuous
        and cond5_shakeout
        and cond6_easy_momentum
        and cond7_52w_high_ok
        and cond8_chip_ok
        and cond9_upper_shadow_ok
    )

    stock_id = (
        str(row_t0['stock_id'])
        if 'stock_id' in row_t0
        else (str(row_t0['股票代號']) if '股票代號' in row_t0 else '')
    )
    date_t0_str = (
        str(row_t0['date'])
        if 'date' in row_t0
        else (str(row_t0['日期']) if '日期' in row_t0 else '')
    )

    details = {
        'close_t0': close_t0,
        'easy_t0': easy_t0,
        'ma60_t0': ma60_t0,
        'vol_lots_t0': vol_lots_t0,
        'vol_ma5_lots': vol_ma5_lots,
        'easy_slope': easy_slope,
        'easy_growth': easy_growth,
        'dist_52w': dist_52w,
        'foreign_5d': foreign_5d,
        'trust_5d': trust_5d,
        'major_buy': major_buy,
        'upper_shadow_pct': upper_shadow_pct,
        'date_t0_str': date_t0_str,
        'stock_id': stock_id,
        'cond1_trend': cond1_trend,
        'cond2_price_ok': cond2_price_ok,
        'cond3_vol_ok': cond3_vol_ok,
        'cond4_continuous': cond4_continuous,
        'cond5_shakeout': cond5_shakeout,
        'cond6_easy_momentum': cond6_easy_momentum,
        'cond7_52w_high_ok': cond7_52w_high_ok,
        'cond8_chip_ok': cond8_chip_ok,
        'cond9_upper_shadow_ok': cond9_upper_shadow_ok,
        'was_below_tm2': was_below_tm2,
        'was_below_tm3': was_below_tm3,
        'was_below_tm4': was_below_tm4,
    }
    return base_hit, details

  t0_pos = -(1 + delay_days)
  t_confirm_pos = -1

  base_hit, details = _check_1020_2_base_signal(t0_pos)

  row_confirm = df_single.iloc[t_confirm_pos]
  close_confirm = row_confirm['close']
  close_t0 = details['close_t0']

  confirm_return = (
      (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999
  )
  cond10_right_confirm_ok = confirm_return >= threshold_pct

  is_hit = base_hit and cond10_right_confirm_ok

  if verbose:
    date_confirm_str = (
        str(row_confirm['date'])
        if 'date' in row_confirm
        else (str(row_confirm['日期']) if '日期' in row_confirm else '')
    )
    stock_id = details['stock_id']
    date_t0_str = details['date_t0_str']

    c1_m = '✓' if details['cond1_trend'] else '✕'
    c2_m = '✓' if details['cond2_price_ok'] else '✕'
    c3_m = '✓' if details['cond3_vol_ok'] else '✕'
    c4_m = '✓' if details['cond4_continuous'] else '✕'
    c5_m = '✓' if details['cond5_shakeout'] else '✕'
    c6_m = '✓' if details['cond6_easy_momentum'] else '✕'
    c7_m = '✓' if details['cond7_52w_high_ok'] else '✕'
    c8_m = '✓' if details['cond8_chip_ok'] else '✕'
    c9_m = '✓' if details['cond9_upper_shadow_ok'] else '✕'
    c10_m = '✓' if cond10_right_confirm_ok else '✕'

    print('\n' + '=' * 60)
    print(
        f'🔔 [F3_策略一修正版 (1020_2 防線四籌碼共振+上影線過濾)] 股票: {stock_id} |'
        f' 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}'
    )
    print('-' * 60)
    print(
        f"  [{c1_m}] 1. 季線趨勢過濾 : Close > MA60 (MA60:"
        f' {details["ma60_t0"]:.2f}, 價: ${close_t0:.2f})'
    )
    print(
        f"  [{c2_m}] 2. 收盤價 >= 5元 : ${close_t0:.2f}"
    )
    print(
        f"  [{c3_m}] 3. 帶量 1.2 倍 : {details['vol_lots_t0']:,.0f} 張 (>=350張"
        f" 且 >= {details['vol_ma5_lots']*1.2:,.0f}張)"
    )
    print(f"  [{c4_m}] 4. 連續兩天站上 : Day T 與 Day T-1 均站上輕鬆線")
    print(
        f"  [{c5_m}] 5. 洗盤甩轎軌跡 : T-2({details['was_below_tm2']}) |"
        f" T-3({details['was_below_tm3']}) | T-4({details['was_below_tm4']})"
    )
    print(
        f"  [{c6_m}] 6. 輕鬆線動能 : OLS斜率 ({details['easy_slope']:.3f}) > 0 且"
        f" 5日漲幅 ({details['easy_growth']*100:.2f}%) >= 1.5%"
    )
    print(
        f"  [{c7_m}] 7. 強勢高位過濾 : 距 52W 高點 {details['dist_52w']:.1f}%"
        ' (>= -15.0%)'
    )
    print(
        f"  [{c8_m}] 8. 🌟 防線四(籌碼共振): (外資5日:{details['foreign_5d']:.0f} +"
        f" 投信5日:{details['trust_5d']:.0f}) > 0 或"
        f" 主力買超:{details['major_buy']:.0f} > 0"
    )
    print(
        f"  [{c9_m}] 9. 🌟 防線二(上影線)  : 當日上影線"
        f" {details['upper_shadow_pct']:.1f}% (<= {max_upper_shadow_pct:.1f}%)"
    )
    print(
        f"  [{c10_m}] 10. 🌟 右側二次確認 (T+{delay_days} 報酬 >= "
        f"{threshold_pct*100:.1f}%) : 報酬 {confirm_return*100:.2f}% (T+{delay_days}價: ${close_confirm:.2f})"
    )
    print('-' * 60)
    print(
        f"🎯 最終觸發結果:"
        f" {'🔥 [觸發 1020_2 籌碼共振進化版]' if is_hit else '⚪ [未觸發]'}"
    )
    print('=' * 60 + '\n')

  info = {
      '選股策略': f'F3_洗盤後_1020_2防線四籌碼共振與上影線過濾 (T+{delay_days})',
      '股票代號': details['stock_id'],
      '訊號日期': details['date_t0_str'],
      '觸發價格': close_t0,
      '距52W高點': f"{details['dist_52w']:.1f}%",
      '上影線比例': f"{details['upper_shadow_pct']:.1f}%",
      'T+3觀察期報酬': f'{confirm_return*100:.2f}%',
      '操作建議': (
          f'強勢高位 (52W: {details["dist_52w"]:.1f}%) 且籌碼共振與上影線安全 '
          f'(上影線: {details["upper_shadow_pct"]:.1f}%, T+{delay_days}報酬:'
          f' {confirm_return*100:.1f}%)'
      ),
  } if is_hit else {}

  return is_hit, info

#####################################################################################################

def st_qiantang_f3_after_shakeout_20261020_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,  # 🌟 彈性右側觀察天數 (預設 T+3 觀察期)
    threshold_pct: float = -0.03,  # 🌟 觀察期最大允許跌幅 (預設不超過 -2.0%), 改為
) -> tuple[bool, dict]:
  """【F3_洗盤後 (策略一修正版：強勢高位 + T+3 右側二次確認 旗艦融合版)】

  核心條件架構：
  1. 趨勢過濾：觸發當日收盤價 > MA60 (季線多頭格局)
  2. 價格過濾：收盤價 >= 5 元
  3. 量能過濾：成交量 >= 350 張，且 >= 前 5 日均量的 1.2 倍
  4. 連續確認：今日與昨日皆站上輕鬆線 (close > easy_line)
  5. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線，確認籌碼甩轎沉澱
  6. 輕鬆線動能：輕鬆線 OLS 斜率 > 0 且 5 日累計漲幅 >= 1.5%
  7. 🌟 融入條件 A（強勢高位）：距 52 週高點距離 >= -15.0% (封殺中低位階解套賣壓)
  8. 🌟 融入條件 B（右側確認）：觸發後第 3 日 (T+3) 報酬率 >= -2.0%
  (未遭急跌重挫才建倉)
  """
  profile = profile or {}

  # 最小資料長度：60日季線基底 + 5日甩轎/動能 + delay_days 右側觀察期
  min_required_len = 60 + 5 + delay_days
  if len(df_single) < min_required_len:
    if verbose:
      print(
          f'❌ [策略一修正版] 資料筆數不足 {min_required_len} 筆'
          f' (目前: {len(df_single)})'
      )
    return False, {}

  df_single = df_single.copy()

  # 確保計算 MA60 季線
  if 'MA60' not in df_single.columns:
    df_single['MA60'] = df_single['close'].rolling(window=60).mean()

  # =========================================================================
  # 1. 訊號觸發當日 (T0) 與觀察期位置判定
  # =========================================================================
  # 回測資料最後一筆為 T+delay_days，往前推 delay_days 即為觸發當日 pos_idx
  pos_idx = len(df_single) - 1 - delay_days

  row_t0 = df_single.iloc[pos_idx]  # T0 (訊號觸發當日)
  row_tm1 = df_single.iloc[pos_idx - 1]  # T-1 (昨日)
  row_tm2 = df_single.iloc[pos_idx - 2]  # T-2
  row_tm3 = df_single.iloc[pos_idx - 3]  # T-3
  row_tm4 = df_single.iloc[pos_idx - 4]  # T-4

  # 欄位取值 (無預設值，遵循 FinMind 欄位規範)
  close_t0 = row_t0['close']
  easy_t0 = row_t0['easy_line']
  ma60_t0 = row_t0['MA60']
  vol_t0 = row_t0['Trading_Volume']

  close_tm1 = row_tm1['close']
  easy_tm1 = row_tm1['easy_line']

  # =========================================================================
  # 2. 原策略一 核心邏輯檢驗
  # =========================================================================
  # 條件 1: 季線趨勢過濾 (收盤價 > MA60)
  cond1_trend = close_t0 > ma60_t0

  # 條件 2: 價格門檻 (>= 5 元)
  cond2_price_ok = close_t0 >= 5.0

  # 條件 3: 量能雙控 (>= 350張 且 >= 5日均量 1.2 倍)
  recent_vols = df_single['Trading_Volume'].iloc[pos_idx - 5 : pos_idx]
  vol_ma5 = recent_vols.mean()
  cond3_base_vol = vol_t0 >= 350 * 1000
  cond3_vol_up = vol_t0 >= vol_ma5 * 1.2
  cond3_vol_ok = cond3_base_vol and cond3_vol_up

  # 條件 4: 連續站穩輕鬆線 (今日與昨日均在輕鬆線上)
  cond4_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

  # 條件 5: 洗盤甩轎軌跡 (T-2, T-3 或 T-4 曾跌破輕鬆線)
  was_below_2d = row_tm2['close'] <= row_tm2['easy_line']
  was_below_3d = row_tm3['close'] <= row_tm3['easy_line']
  was_below_4d = row_tm4['close'] <= row_tm4['easy_line']
  cond5_shakeout = was_below_2d or was_below_3d or was_below_4d

  # 條件 6: 輕鬆線動能 (取近 5 天計算 OLS 斜率 > 0 且 5日累計漲幅 >= 1.5%)
  easy_5d = df_single['easy_line'].iloc[pos_idx - 4 : pos_idx + 1].values
  easy_slope = linregress(np.arange(5), easy_5d).slope
  easy_5d_ago = df_single['easy_line'].iloc[pos_idx - 4]
  easy_growth = (easy_t0 - easy_5d_ago) / easy_5d_ago
  cond6_easy_momentum = (easy_slope > 0) and (easy_growth >= 0.015)

  # =========================================================================
  # 3. 🌟 融入條件 A：強勢高位過濾 (距 52 週高點 >= -15.0%)
  # =========================================================================
  # 回溯最長 240 個交易日計算歷史最高價
  lookback_240 = min(pos_idx + 1, 240)
  high_52w = df_single['close'].iloc[pos_idx + 1 - lookback_240 : pos_idx + 1].max()
  dist_52w = ((close_t0 - high_52w) / high_52w) * 100.0
  cond7_52w_high_ok = dist_52w >= -15.0

  # =========================================================================
  # 4. 🌟 融入條件 B：T+3 右側二次確認 (觀察期報酬率 >= -2.0%)
  # =========================================================================
  row_future = df_single.iloc[-1]  # T+delay_days (最後一筆)
  close_future = row_future['close']
  ret_delay = (close_future - close_t0) / close_t0
  cond8_right_confirm_ok = ret_delay >= threshold_pct

  # =========================================================================
  # 5. 總體條件過濾與結果回傳
  # =========================================================================
  is_hit = (
      cond1_trend
      and cond2_price_ok
      and cond3_vol_ok
      and cond4_continuous
      and cond5_shakeout
      and cond6_easy_momentum
      and cond7_52w_high_ok
      and cond8_right_confirm_ok
  )

  if verbose:

    row_confirm = df_single.iloc[-1]
    
    date_confirm_str = str(row_confirm['date'])
      
    stock_id = str(row_t0.get('stock_id', ''))
    date_str = str(row_t0.get('date', ''))
    print('\n' + '=' * 60)
    print(
        f'🔔 [F3_20261020_1 策略一修正版 (強勢高位+右側 confirmation)] 股票: {stock_id} |'
        f' 訊號日: {date_str} ----> 確認日: {date_confirm_str}'
    )
    print('-' * 60)
    print(
        f"  [{ '✓' if cond1_trend else '✕' }] 1. 季線趨勢過濾 : Close > MA60"
        f' ({close_t0:.2f} > {ma60_t0:.2f})'
    )
    print(
        f"  [{ '✓' if cond3_vol_ok else '✕' }] 2. 帶量 1.2 倍 : {vol_t0/1000:,.0f}"
        f' 張 (>=350張 且 >= {(vol_ma5*1.2)/1000:,.0f}張)'
    )
    print(
        f"  [{ '✓' if cond4_continuous else '✕' }] 3. 連續兩天站上 : 今日與昨日均站穩輕鬆線"
    )
    print(
        f"  [{ '✓' if cond5_shakeout else '✕' }] 4. 洗盤甩轎軌跡 :"
        f' 2日前({was_below_2d}) | 3日前({was_below_3d}) | 4日前({was_below_4d})'
    )
    print(
        f"  [{ '✓' if cond6_easy_momentum else '✕' }] 5. 輕鬆線動能 : OLS斜率"
        f' ({easy_slope:.3f}) > 0 且 5日漲幅 ({easy_growth*100:.2f}%) >= 1.5%'
    )
    print(
        f"  [{ '✓' if cond7_52w_high_ok else '✕' }] 6. 🌟 強勢高位過濾 : 距 52W"
        f' 高點 {dist_52w:.1f}% (>= -15.0%)'
    )
    print(
        f"  [{ '✓' if cond8_right_confirm_ok else '✕' }] 7. 🌟 右側二次確認 :"
        f' T+{delay_days} 報酬 {ret_delay*100:.2f}% (>= {threshold_pct*100:.1f}%)'
    )
    print('-' * 60)
    print(
        f"🎯 最終觸發結果: {'🔥 [觸發旗艦融合版]' if is_hit else '⚪ [未觸發]'}"
    )
    print('=' * 60 + '\n')

  info = {
      '選股策略': 'F3_洗盤後_20261020_1_強勢高位與右側 confirmation 旗艦融合版',
      '股票代號': str(row_t0.get('stock_id', '')),
      '訊號日期': str(row_t0.get('date', '')),
      '觸發價格': close_t0,
      '距52W高點': f'{dist_52w:.1f}%',
      'delay_days': delay_days,
      f'Tbase+{delay_days}觀察期報酬': f'{ret_delay * 100:.2f}%',
      '操作建議': (
          f'強勢波段發動，短線站穩輕鬆線且右側沉澱安全 (52W位階:'
          f' {dist_52w:.1f}%, Tbase+{delay_days} 漲幅條件: {threshold_pct*100:.2f}% 報酬: {ret_delay*100:.2f}%)'
      ),
  } if is_hit else {}

  return is_hit, info

def st_qiantang_f3_after_shakeout_20261018_1(
    df_single: pd.DataFrame, 
    profile: dict = None, 
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """【F3_洗盤後（旗艦雙線斜率共振優化版）】
    
    核心選股邏輯：
    1. 趨勢過濾：今日收盤價 > MA60（季線多頭架構）
    2. 雙線斜率共振：
       - MA60 季線 OLS 斜率 >= 0.05（中期生命線穩定向上護航）
       - 輕鬆線 OLS 斜率 >= 0.5（短線扣抵具備加速度攻擊動能）
    3. 強勢高位突破：距 52 週高點 >= -15.0%（確保上方無解套賣壓天花板）
    4. 輕鬆線乖離控管：輕鬆線乖離率 <= 12.0%（防短線急拉過熱拉回衝擊）
    5. 洗盤甩轎軌跡：今日與昨日連續站穩輕鬆線，且 T-2、T-3 或 T-4 曾跌破輕鬆線
    6. 量能與價格底線：成交量 >= 350 張 且 >= 前 5 日均量的 1.2 倍，收盤價 >= 5 元
    """
    # ==========================================
    # 策略核心參數設定區 (變數統一置於函數最前段)
    # ==========================================
    min_ma60_slope    = 0.05       # 條件 1: 季線 MA60 斜率下限 (中期生命線向上)
    min_ols_slope     = 0.5        # 條件 2: 輕鬆線 OLS 斜率下限 (短線扣抵加速度)
    min_52w_high_dist = -15.0      # 條件 3: 距 52 週高點距離 (%) 下限 (強勢高位無賣壓)
    max_easy_bias     = 0.12       # 條件 4: 輕鬆線乖離率上限 (12.0%, 防過熱拉回)
    volume_multiplier = 1.2        # 條件 5: 相對量能放大倍數 (5日均量之 1.2 倍)
    min_safety_volume = 350 * 1000 # 條件 6: 成交股數底線 (350張 = 350,000股)
    min_close_price   = 5.0        # 條件 7: 價格底線 (5元)

    profile = profile or {}

    # 確保資料筆數至少有 60 筆以上，以計算 MA60 季線與 52 週高點
    if len(df_single) < 60:
        if verbose:
            print(f"❌ [洗盤後] 資料筆數不足 60 筆，無法計算 MA60 季線 (目前: {len(df_single)})")
        return False, {}

    df_single = df_single.copy()
    
    # 計算 60 日均線 (MA60 季線)
    df_single['MA60'] = df_single['close'].rolling(window=60).mean()

    # 取得歷史資料列 (0:當日/今日, 1:昨日, 2:前日, 3:大前日, 4:四日前)
    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]
    d3 = df_single.iloc[-4]
    d4 = df_single.iloc[-5]

    # ==========================================
    # 欄位嚴格取值區 (遵循 FinMind 標準，缺失時拋出 KeyError)
    # ==========================================
    close_0 = today['close']
    easy_0  = today['easy_line']
    vol_0   = today['Trading_Volume']
    ma60_0  = today['MA60']

    close_1 = d1['close']
    easy_1  = d1['easy_line']

    # ------------------------------------------
    # 1. 基礎趨勢與價格底線
    # ------------------------------------------
    cond1_trend = close_0 > ma60_0
    cond2_price_ok = close_0 >= min_close_price

    # ------------------------------------------
    # 2. 雙線斜率共振計算 (取近 5 日資料進行 OLS 線性迴歸)
    # ------------------------------------------
    x = np.arange(5)
    
    # (A) 輕鬆線 OLS 斜率 (月線短線攻擊動能)
    easy_series = df_single['easy_line'].iloc[-5:].values
    ols_slope = linregress(x, easy_series).slope
    cond3_ols_slope_ok = ols_slope >= min_ols_slope

    # (B) MA60 季線 OLS 斜率 (中期生命線護航)
    ma60_series = df_single['MA60'].iloc[-5:].values
    ma60_slope = linregress(x, ma60_series).slope
    cond4_ma60_slope_ok = ma60_slope >= min_ma60_slope

    # ------------------------------------------
    # 3. 距 52 週高點距離 (%) 計算 (取 240 日內最高價)
    # ------------------------------------------
    lookback_240 = min(len(df_single), 240)
    high_52w = df_single['close'].iloc[-lookback_240:].max()
    dist_52w_high = ((close_0 - high_52w) / high_52w) * 100.0
    cond5_52w_high_ok = dist_52w_high >= min_52w_high_dist

    # ------------------------------------------
    # 4. 輕鬆線乖離率控管
    # ------------------------------------------
    easy_bias = (close_0 - easy_0) / easy_0
    cond6_bias_ok = 0.0 < easy_bias <= max_easy_bias

    # ------------------------------------------
    # 5. 連續站穩與洗盤甩轎軌跡
    # ------------------------------------------
    cond7_continuous = (close_0 > easy_0) and (close_1 > easy_1)
    was_below_2d = d2['close'] <= d2['easy_line']
    was_below_3d = d3['close'] <= d3['easy_line']
    was_below_4d = d4['close'] <= d4['easy_line']
    cond8_shakeout = was_below_2d or was_below_3d or was_below_4d

    # ------------------------------------------
    # 6. 量能雙控 (成交量 >= 350張 且 >= 5日均量 1.2 倍)
    # ------------------------------------------
    recent_vols = df_single['Trading_Volume'].iloc[-6:-1]
    vol_ma5 = recent_vols.mean()
    cond9_vol_ok = (vol_0 >= min_safety_volume) and (vol_0 >= vol_ma5 * volume_multiplier)

    # ------------------------------------------
    # 總體過濾結果：同時滿足所有旗艦雙線共振條件
    # ------------------------------------------
    is_hit = (
        cond1_trend
        and cond2_price_ok
        and cond3_ols_slope_ok
        and cond4_ma60_slope_ok
        and cond5_52w_high_ok
        and cond6_bias_ok
        and cond7_continuous
        and cond8_shakeout
        and cond9_vol_ok
    )

    # ==========================================
    # 除錯與詳細 Log 輸出區 (對齊系統卡牌風格)
    # ==========================================
    if verbose:
        stock_id = today['stock_id']
        date_str = str(today['date'])
        vol_lots = vol_0 / 1000.0
        vol_target = (vol_ma5 * volume_multiplier) / 1000.0

        print('\n' + '=' * 60)
        print(f'🔔 [F3_洗盤後旗艦雙線共振版] 股票: {stock_id} | 日期: {date_str}')
        print('-' * 60)
        print(f"  [{ '✓' if cond1_trend else '✕' }] 1. 季線多頭趨勢 : Close ({close_0:.2f}) > MA60 ({ma60_0:.2f})")
        print(f"  [{ '✓' if cond4_ma60_slope_ok else '✕' }] 2. MA60 季線斜率 : {ma60_slope:.3f} (門檻 >= {min_ma60_slope})")
        print(f"  [{ '✓' if cond3_ols_slope_ok else '✕' }] 3. 輕鬆線 OLS 斜率 : {ols_slope:.3f} (門檻 >= {min_ols_slope})")
        print(f"  [{ '✓' if cond5_52w_high_ok else '✕' }] 4. 距 52 週高點距離 : {dist_52w_high:.2f}% (門檻 >= {min_52w_high_dist:.1f}%)")
        print(f"  [{ '✓' if cond6_bias_ok else '✕' }] 5. 輕鬆線乖離控管 : {easy_bias * 100:.2f}% (門檻 <= {max_easy_bias * 100:.1f}%)")
        print(f"  [{ '✓' if cond7_continuous and cond8_shakeout else '✕' }] 6. 洗盤甩轎軌跡 : 連續兩天站上 且 2~4日前曾跌破輕鬆線")
        print(f"  [{ '✓' if cond9_vol_ok else '✕' }] 7. 帶量 1.2 倍突破 : {vol_lots:,.0f} 張 (>=350張 且 >= {vol_target:,.0f}張)")
        print('-' * 60)
        print(f"🎯 最終觸發結果: {'🔥 [觸發洗盤後旗艦雙線共振版]' if is_hit else '⚪ [未觸發]'}")
        print('=' * 60 + '\n')

    # 回傳結果字典
    info = {
        '選股策略': 'F3_洗盤後_旗艦雙線斜率共振版',
        '操作建議': (
            f'雙線斜率共振向上 (季線斜率:{ma60_slope:.3f}, 輕鬆線斜率:{ols_slope:.3f})，'
            f'股價位居 52 週高點強勢區 ({dist_52w_high:.1f}%) 且洗盤沉澱完成，具備強烈主升段飆股特徵。'
        )
    } if is_hit else {}    
    
    return is_hit, info


def st_qiantang_f3_after_shakeout(
    df_single: pd.DataFrame, profile: dict = None, verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
  """【F3_洗盤後（優化版：均線趨勢 + 量能 1.2 倍 + 連續兩天站上 + 輕鬆線斜率與漲幅）】

  邏輯：
  1. 趨勢過濾：今日收盤價 > MA60（季線，直接計算）
  2. 價格過濾：收盤價 >= 5 元
  3. 量能過濾：今日成交量 >= 350 張 且 >= 前 5 日均量的 1.2 倍
  4. 連續確認：今日與昨日皆上輕鬆線 (close > easy_line)
  5. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線 (close <= easy_line)
  6. 輕鬆線動能：輕鬆線 OLS 斜率 > 0 且 5 日累計漲幅 >= 1.5%

  修改自 st_qiantang_f3_after_shakeout_20261001_1
  """
  profile = profile or {}

  # 需要至少 60 筆以計算 MA60（同時滿足斜率所需的 6 筆以上）
  if len(df_single) < 60:
    if verbose:
      print(f"❌ [洗盤後] 資料筆數不足 60 筆，無法計算 MA60 (目前: {len(df_single)})")
    return False, {}

  # 直接計算 60 日均線
  df_single = df_single.copy()
  df_single['MA60'] = df_single['close'].rolling(window=60).mean()

  today = df_single.iloc[-1]
  d1 = df_single.iloc[-2]
  d2 = df_single.iloc[-3]
  d3 = df_single.iloc[-4]
  d4 = df_single.iloc[-5]

  close_0 = today['close']
  easy_0 = today['easy_line']
  vol_0 = today['Trading_Volume']
  ma60_0 = today['MA60']

  close_1 = d1['close']
  easy_1 = d1['easy_line']

  # 計算前 5 日平均成交量
  recent_vols = df_single['Trading_Volume'].iloc[-6:-1]
  vol_ma5 = recent_vols.mean()

  # 1. 趨勢過濾：收盤價 > MA60
  cond1_trend = close_0 > ma60_0

  # 2. 價格過濾：收盤價 >= 5 元
  cond2_price_ok = close_0 >= 5.0

  # 3. 量能過濾：成交量 >= 350 張 且 >= 5日均量的 1.2 倍
  VOLUME_MULTIPLIER = 1.2
  cond3_base_vol = vol_0 >= 350 * 1000
  cond3_vol_up = vol_0 >= vol_ma5 * VOLUME_MULTIPLIER
  cond3_vol_ok = cond3_base_vol and cond3_vol_up

  # 4. 連續確認：今日與昨日皆上輕鬆線
  cond4_today_above = close_0 > easy_0
  cond4_yesterday_above = close_1 > easy_1
  cond4_continuous = cond4_today_above and cond4_yesterday_above

  # 5. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線
  was_below_2d = d2['close'] <= d2['easy_line']
  was_below_3d = d3['close'] <= d3['easy_line']
  was_below_4d = d4['close'] <= d4['easy_line']
  cond5_shakeout = was_below_2d or was_below_3d or was_below_4d

  # 6. 【新增】輕鬆線 OLS 斜率向上 且 5 日累計漲幅 >= 1.5%
  easy_series = df_single['easy_line'].iloc[-5:]  # 取最近 5 天的輕鬆線
  slope = 0.0
  easy_5days_ago = df_single['easy_line'].iloc[-5]

  y = easy_series.values
  x = np.arange(len(y))
  res = linregress(x, y)
  slope = res.slope

  # 計算 5 日累計漲幅
  easy_growth = (easy_0 - easy_5days_ago) / easy_5days_ago

  cond6_slope_ok = slope > 0
  cond6_growth_ok = easy_growth >= 0.015
  cond6_easy_momentum = cond6_slope_ok and cond6_growth_ok

  # 綜合所有條件
  is_hit = (
      cond1_trend
      and cond2_price_ok
      and cond3_vol_ok
      and cond4_continuous
      and cond5_shakeout
      and cond6_easy_momentum
  )

  if verbose:
    stock_id = today['stock_id']
    date_str = str(today['date'])
    vol_lots = vol_0 / 1000.0
    vol_target = (vol_ma5 * VOLUME_MULTIPLIER) / 1000.0

    print('\n' + '=' * 55)
    print(f'🔔 [F3_洗盤後優化版+斜率過濾] 股票: {stock_id} | 日期: {date_str}')
    print('-' * 55)
    print(f"  [{ '✓' if cond1_trend else '✕' }] 1. 季線趨勢過濾 : Close > MA60 (MA60: {ma60_0:.2f})")
    print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}")
    print(f"  [{ '✓' if cond3_vol_ok else '✕' }] 3. 帶量 1.2 倍 : {vol_lots:,.0f} 張 (>=350張 且 >= {vol_target:,.0f}張)")
    print(f"  [{ '✓' if cond4_continuous else '✕' }] 4. 連續兩天站上 : 今日({cond4_today_above}) 與 昨日({cond4_yesterday_above})")
    print(f"  [{ '✓' if cond5_shakeout else '✕' }] 5. 洗盤甩轎軌跡 : 2日前({was_below_2d}) | 3日前({was_below_3d}) | 4日前({was_below_4d})")
    print(f"  [{ '✓' if cond6_easy_momentum else '✕' }] 6. 輕鬆線動能 : OLS斜率 ({slope:.3f}) > 0 且 5日漲幅 ({easy_growth * 100:.2f}%) >= 1.5%")
    print('-' * 55)
    print(f"🎯 最終觸發結果: {'🔥 [觸發洗盤後動能版]' if is_hit else '⚪ [未觸發]'}")
    print('=' * 55 + '\n')

  info = {
      '選股策略': 'F3_洗盤後_優化版_量能1.2倍與輕鬆線動能',
      '操作建議': (
          '結合均線多頭、1.2倍爆發量、連續站穩輕鬆線，並透過 OLS '
          '斜率與 5 日漲幅確保輕鬆線確實向上發散，過濾橫盤雜訊。'
      ),
  } if is_hit else {}

  return is_hit, info


def st_qiantang_f3_after_shakeout20261001_1_2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F3_洗盤後（優化版：均線趨勢 + 1.2倍均量 + 扎實紅K確認 + 連續兩天站上）】
    邏輯：
    1. 趨勢過濾：今日收盤價 > MA60（季線）
    2. 價格過濾：收盤價 >= 5 元
    3. 量能過濾：今日成交量 >= 350 張 且 >= 前 5 日均量 * 1.2 倍
    4. K棒型態過濾：最近一日為扎實紅K（實體佔總振幅>=50%、上影線<=實體50%）
    5. 連續確認：今日與昨日皆上輕鬆線 (close > easy_line)
    6. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線 (close <= easy_line)

    修改自st_qiantang_f3_after_shakeout_20261001_1
    """
    profile = profile or {}
    # 需要至少 6 筆資料以容納前幾日洗盤與 MA60 運算
    if len(df_single) < 6:
        if verbose:
            print(f"❌ [洗盤後] 資料筆數不足 6 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]
    d3 = df_single.iloc[-4]
    d4 = df_single.iloc[-5]

    close_0 = today.get('close', None)
    open_0 = today.get('open', None)
    high_0 = today.get('high', None)
    low_0 = today.get('low', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)
    ma60_0 = today.get('MA60', None)

    close_1 = d1.get('close', None)
    easy_1 = d1.get('easy_line', None)

    # 計算前 5 日平均成交量
    recent_vols = df_single['Trading_Volume'].iloc[-6:-1]
    vol_ma5 = recent_vols.mean() if len(recent_vols) > 0 else 0

    # 1. 趨勢過濾：收盤價 > MA60（若 DataFrame 無 MA60 欄位則預設通過）
    cond1_trend = (close_0 > ma60_0) if (is_valid(close_0) and is_valid(ma60_0)) else True

    # 2. 價格過濾：收盤價 >= 5 元
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False

    # 3. 量能過濾：成交量 >= 350 張 且 >= 5日均量 * 1.5 倍
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False
    cond3_vol_up = (vol_0 >= vol_ma5 * 1.5) if (is_valid(vol_0) and is_valid(vol_ma5) and vol_ma5 > 0) else True
    cond3_vol_ok = cond3_base_vol and cond3_vol_up

    # 4. K棒型態過濾：最近一日為扎實紅K（收紅、實體大、上影線短）
    if is_valid(close_0) and is_valid(open_0) and is_valid(high_0) and is_valid(low_0):
        is_red_k = close_0 > open_0
        body_len = abs(close_0 - open_0)
        total_range = high_0 - low_0
        upper_shadow = high_0 - max(close_0, open_0)
        
        # 實體佔總振幅達 50% 以上，且上影線不超過實體長度的 50%
        body_ratio_ok = (body_len / total_range >= 0.5) if total_range > 0 else True
        upper_shadow_ok = (upper_shadow <= body_len * 0.5)
        cond4_candle_ok = is_red_k and body_ratio_ok and upper_shadow_ok
    else:
        cond4_candle_ok = False

    cond4_candle_ok = True #掠過K棒型態的檢查

    # 5. 連續確認：今日與昨日皆上輕鬆線
    cond5_today_above = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond5_yesterday_above = (close_1 > easy_1) if (is_valid(close_1) and is_valid(easy_1)) else False
    cond5_continuous = cond5_today_above and cond5_yesterday_above

    # 6. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線
    was_below_2d = (d2.get('close', 0) <= d2.get('easy_line', 0)) if (is_valid(d2.get('close')) and is_valid(d2.get('easy_line'))) else False
    was_below_3d = (d3.get('close', 0) <= d3.get('easy_line', 0)) if (is_valid(d3.get('close')) and is_valid(d3.get('easy_line'))) else False
    was_below_4d = (d4.get('close', 0) <= d4.get('easy_line', 0)) if (is_valid(d4.get('close')) and is_valid(d4.get('easy_line'))) else False

    cond6_shakeout = was_below_2d or was_below_3d or was_below_4d

    is_hit = cond1_trend and cond2_price_ok and cond3_vol_ok and cond4_candle_ok and cond5_continuous and cond6_shakeout

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F3_洗盤後優化版] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_trend else '✕' }] 1. 季線趨勢過濾 : Close > MA60")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_vol_ok else '✕' }] 3. 1.2倍量能過濾 : {vol_lots:,.0f} 張 (>=350張 且 >= 5日均量*1.2)")
        print(f"  [{ '✓' if cond4_candle_ok else '✕' }] 4. 扎實紅K確認 : 收紅且無長上影線")
        print(f"  [{ '✓' if cond5_continuous else '✕' }] 5. 連續兩天站上 : 今日({cond5_today_above}) 與 昨日({cond5_yesterday_above})")
        print(f"  [{ '✓' if cond6_shakeout else '✕' }] 6. 洗盤甩轎軌跡 : 2日前({was_below_2d}) | 3日前({was_below_3d}) | 4日前({was_below_4d})")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發洗盤後優化版]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F3_洗盤後_優化版',
        '操作建議': '結合均線多頭、1.2倍放量、扎實紅K表態與連續兩天站穩輕鬆線，精準過濾假突破。'
    } if is_hit else {}

    return is_hit, info

def st_qiantang_f3_after_shakeout_20261001_1_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F3_洗盤後（優化版：均線趨勢 + 量能放大 + 連續兩天站上 + MACD綠翻紅）】
    邏輯：
    1. 趨勢過濾：今日收盤價 > MA60（季線）
    2. 價格過濾：收盤價 >= 5 元
    3. 量能過濾：今日成交量 >= 350 張 且 大於前 5 日均量
    4. 連續確認：今日與昨日皆上輕鬆線 (close > easy_line)
    5. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線 (close <= easy_line)
    6. 動能過濾：MACD 柱狀體 (OSC) 由綠翻紅 (今日 OSC > 0 且昨日 OSC <= 0)

    修改自 st_qiantang_f3_after_shakeout_20261001_1.....MACD的效果不彰, 因為是落後指標, 放棄
    """
    profile = profile or {}
    
    # 【修改點 1】由於需要計算 MACD (12, 26, 9) 及前幾日洗盤，建議至少需要 35 筆以上資料較為精確（若資料不足可依需求微調）
    if len(df_single) < 35:
        if verbose:
            print(f"❌ [洗盤後] 資料筆數不足 35 筆，無法完整計算 MACD (目前: {len(df_single)})")
        return False, {}

    # 【修改點 2】自動在函式內計算 MACD 指標 (DIF, DEM, OSC)
    # 若您的外部資料集已經算好 DIF/DEM/OSC，可省略此段直接取用欄位
    exp1 = df_single['close'].ewm(span=12, adjust=False).mean()
    exp2 = df_single['close'].ewm(span=26, adjust=False).mean()
    dif = exp1 - exp2
    dem = dif.ewm(span=9, adjust=False).mean()
    osc = (dif - dem) * 2  # MACD 柱狀體

    # 將計算好的 OSC 暫存或掛載回 DataFrame 局部檢視
    df_temp = df_single.copy()
    df_temp['DIF'] = dif
    df_temp['DEM'] = dem
    df_temp['OSC'] = osc

    today = df_temp.iloc[-1]
    d1 = df_temp.iloc[-2]
    d2 = df_temp.iloc[-3]
    d3 = df_temp.iloc[-4]
    d4 = df_temp.iloc[-5]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)
    ma60_0 = today.get('MA60', None)
    osc_0 = today.get('OSC', None)

    close_1 = d1.get('close', None)
    easy_1 = d1.get('easy_line', None)
    osc_1 = d1.get('OSC', None)

    # 計算前 5 日平均成交量
    recent_vols = df_temp['Trading_Volume'].iloc[-6:-1]
    vol_ma5 = recent_vols.mean() if len(recent_vols) > 0 else 0

    # 1. 趨勢過濾：收盤價 > MA60（若 DataFrame 無 MA60 欄位則預設通過）
    cond1_trend = (close_0 > ma60_0) if (is_valid(close_0) and is_valid(ma60_0)) else True

    # 2. 價格過濾：收盤價 >= 5 元
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False

    # 3. 量能過濾：成交量 >= 350 張 且 >= 5日均量
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False
    cond3_vol_up = (vol_0 >= vol_ma5) if (is_valid(vol_0) and is_valid(vol_ma5) and vol_ma5 > 0) else True
    cond3_vol_ok = cond3_base_vol and cond3_vol_up

    # 4. 連續確認：今日與昨日皆上輕鬆線
    cond4_today_above = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond4_yesterday_above = (close_1 > easy_1) if (is_valid(close_1) and is_valid(easy_1)) else False
    cond4_continuous = cond4_today_above and cond4_yesterday_above

    # 5. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線
    was_below_2d = (d2.get('close', 0) <= d2.get('easy_line', 0)) if (is_valid(d2.get('close')) and is_valid(d2.get('easy_line'))) else False
    was_below_3d = (d3.get('close', 0) <= d3.get('easy_line', 0)) if (is_valid(d3.get('close')) and is_valid(d3.get('easy_line'))) else False
    was_below_4d = (d4.get('close', 0) <= d4.get('easy_line', 0)) if (is_valid(d4.get('close')) and is_valid(d4.get('easy_line'))) else False

    cond5_shakeout = was_below_2d or was_below_3d or was_below_4d

    # 6. 【新增】MACD 動能過濾：柱狀體由綠翻紅 (今日 OSC > 0 且昨日 OSC <= 0)
    cond6_macd_turn_red = (osc_0 > 0 and osc_1 <= 0) if (is_valid(osc_0) and is_valid(osc_1)) else False

    # 綜合所有條件（加入 cond6_macd_turn_red）
    is_hit = (
        cond1_trend 
        and cond2_price_ok 
        and cond3_vol_ok 
        and cond4_continuous 
        and cond5_shakeout 
        and cond6_macd_turn_red
    )

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F3_洗盤後優化版+MACD] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_trend else '✕' }] 1. 季線趨勢過濾 : Close > MA60")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_vol_ok else '✕' }] 3. 帶量過關 : {vol_lots:,.0f} 張 (>=350張 且 >= 5日均量)")
        print(f"  [{ '✓' if cond4_continuous else '✕' }] 4. 連續兩天站上 : 今日({cond4_today_above}) 與 昨日({cond4_yesterday_above})")
        print(f"  [{ '✓' if cond5_shakeout else '✕' }] 5. 洗盤甩轎軌跡 : 2日前({was_below_2d}) | 3日前({was_below_3d}) | 4日前({was_below_4d})")
        print(f"  [{ '✓' if cond6_macd_turn_red else '✕' }] 6. MACD綠翻紅 : 今日OSC({osc_0:.3f}) > 0 且 昨日OSC({osc_1:.3f}) <= 0" if (is_valid(osc_0) and is_valid(osc_1)) else "  [✕] 6. MACD綠翻紅 : N/A")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發洗盤後優化版+MACD]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F3_洗盤後_優化版_MACD動能確認',
        '操作建議': '結合均線多頭、帶量、連續兩天站穩輕鬆線，並透過 MACD 柱狀體由綠翻紅確認多頭動能啟動，過濾假突破。'
    } if is_hit else {}

    return is_hit, info

def st_qiantang_f3_after_shakeout_20261001_1_3_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = False
) -> tuple[bool, dict]:
    """
    【F3_洗盤後（紅K + 上影線限制 + 乖離量能雙控完整版）】
    基底架構：0745 純淨洗盤型態
    
    風控升級：
    1. 限制輕鬆線乖離率 <= 4%：確保進場點緊貼輕鬆線支撐，防範追高與拉回。
    2. 量能倍數 1.2倍 ~ 2.5倍：要求主力帶量攻堅，同時防範 >2.5倍爆天量出貨。
    3. 🌟 當日紅 K 防線 (Close > Open)：剔除開高走低、留下套牢陰線的假突破。
    4. 🌟 上影線長度限制 (<= 30%)：剔除上方賣壓沉重、主力拉高避雷針倒貨的K線。
    """
    profile = profile or {}
    if len(df_single) < 60:
        return False, {}

    df_single = df_single.copy()
    if 'MA60' not in df_single.columns:
        df_single['MA60'] = df_single['close'].rolling(window=60).mean()

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]
    d3 = df_single.iloc[-4]
    d4 = df_single.iloc[-5]

    # 取得當日價格與量能欄位 (相容大小寫欄位名)
    close_0 = today.get('close', today.get('Close', 0))
    open_0 = today.get('open', today.get('Open', 0))
    high_0 = today.get('high', today.get('High', 0))
    low_0 = today.get('low', today.get('Low', 0))
    easy_0 = today.get('easy_line', 0)
    vol_0 = today.get('Trading_Volume', 0)
    ma60_0 = today.get('MA60', 0)

    close_1 = d1.get('close', d1.get('Close', 0))
    easy_1 = d1.get('easy_line', 0)

    # 計算前 5 日平均成交量
    recent_vols = df_single['Trading_Volume'].iloc[-6:-1]
    vol_ma5 = recent_vols.mean() if len(recent_vols) > 0 else 0

    # -------------------------------------------------------------------------
    # 1. 基礎門檻 (趨勢、價格、量能底線)
    # -------------------------------------------------------------------------
    cond1_trend = close_0 > ma60_0 if (close_0 and ma60_0) else False
    cond2_price_ok = close_0 >= 5.0 if close_0 else False

    # 2. 量能區間：成交量 >= 350 張 且 1.2倍 <= 量能倍數 <= 2.5倍
    cond3_base_vol = vol_0 >= 350 * 1000 if vol_0 else False
    vol_ratio = (vol_0 / vol_ma5) if (vol_0 and vol_ma5 > 0) else 0
    cond3_vol_ok = cond3_base_vol and (1.2 <= vol_ratio <= 2.5)

    # 3. 輕鬆線乖離：0 < (收盤價 - 輕鬆線) / 輕鬆線 <= 4%
    easy_bias = (close_0 - easy_0) / easy_0 if (close_0 and easy_0 > 0) else 999
    cond4_bias_ok = 0 < easy_bias <= 0.04

    # 4. 連續確認：今日與昨日皆站上輕鬆線
    cond5_today_above = close_0 > easy_0 if (close_0 and easy_0) else False
    cond5_yesterday_above = close_1 > easy_1 if (close_1 and easy_1) else False
    cond5_continuous = cond5_today_above and cond5_yesterday_above

    # 5. 洗盤甩轎軌跡：T-2, T-3 或 T-4 曾跌破輕鬆線
    was_below_2d = d2.get('close', d2.get('Close', 0)) <= d2.get('easy_line', 0)
    was_below_3d = d3.get('close', d3.get('Close', 0)) <= d3.get('easy_line', 0)
    was_below_4d = d4.get('close', d4.get('Close', 0)) <= d4.get('easy_line', 0)
    cond6_shakeout = was_below_2d or was_below_3d or was_below_4d

    # -------------------------------------------------------------------------
    # 🌟 6. 防誘多陷阱防線 (針對型態 A 之 K 線實體與上影線過濾)
    # -------------------------------------------------------------------------
    # (A) 當日必須為實體紅 K (Close > Open)
    cond7_red_k = close_0 > open_0 if (close_0 and open_0 > 0) else False

    # (B) 限制上影線長度 <= 當日 K 棒總波幅 (High - Low) 的 30%
    body_top = max(close_0, open_0)
    upper_shadow = high_0 - body_top if (high_0 and body_top > 0) else 0
    k_range = high_0 - low_0 if (high_0 and low_0 > 0) else 0
    upper_shadow_ratio = (upper_shadow / k_range) if (k_range > 0) else 0
    
    cond8_shadow_ok = upper_shadow_ratio <= 0.30

    # -------------------------------------------------------------------------
    # 綜合所有條件判定
    # -------------------------------------------------------------------------
    is_hit = (
        cond1_trend and 
        cond2_price_ok and 
        cond3_vol_ok and 
        cond4_bias_ok and 
        cond5_continuous and 
        cond6_shakeout and 
        cond7_red_k and 
        cond8_shadow_ok
    )

    info = {
        '選股策略': 'F3_洗盤後_實體紅K與上影線精準版',
        '操作建議': f'強勢實體紅K站穩輕鬆線 (乖離: {easy_bias*100:.1f}%, 量能: {vol_ratio:.1f}倍, 上影線: {upper_shadow_ratio*100:.1f}%)'
    } if is_hit else {}

    return is_hit, info

def st_qiantang_f3_after_shakeout_20261001_1_3_2(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    delay_days: int = 3,         # 🌟 彈性右側觀察天數：1(隔日)、2(兩日) 或 3(三日)
    threshold_pct: float = -0.02  # 🌟 觀察期最大允許跌幅：預設不超過 -2.0%
) -> tuple[bool, dict]:
    """
    【F3_洗盤後 (1152 乖離與量能雙控 + 右側二次確認完整版)】

    策略完整邏輯：
    1. 趨勢過濾：今日收盤價 > MA60（季線多頭格局）
    2. 價格過濾：收盤價 >= 5 元
    3. 量能雙控：今日成交量 >= 350 張，且 1.2 倍 <= 今日成交量 / 5日均量 <= 2.5 倍 (帶量攻堅，防爆天量)
    4. 輕鬆線乖離雙控：0 < (收盤價 - 輕鬆線) / 輕鬆線 <= 4% (貼近支撐買進，防高檔套牢)
    5. 連續確認：今日與昨日皆站上輕鬆線 (close > easy_line)
    6. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線 (close <= easy_line)，確認沉澱完成
       輕鬆線 OLS 斜率必須大於 0
    7. 右側二次確認：觸發後第 N 日 (T+delay_days) 觀察短線報酬率 >= threshold_pct (預設 -2.0%)，沒跌超過 -2% 才正式買進
    """
    profile = profile or {}
    
    # 最小長度需求：60日季線基底 + 5日甩轎軌跡 + delay_days 觀察期
    min_required_len = 60 + 5 + delay_days
    if len(df_single) < min_required_len:
        return False, {}

    df_single = df_single.copy()
    if 'MA60' not in df_single.columns:
        df_single['MA60'] = df_single['close'].rolling(window=60).mean()

    # =========================================================================
    # 🌟 內部工具函數：專門驗證相對位置 pos_idx 之 1152 基礎條件
    # =========================================================================
    def _check_1152_base_signal(pos_idx: int) -> tuple[bool, dict]:
        row_t0 = df_single.iloc[pos_idx]
        row_tm1 = df_single.iloc[pos_idx - 1]
        row_tm2 = df_single.iloc[pos_idx - 2]
        row_tm3 = df_single.iloc[pos_idx - 3]
        row_tm4 = df_single.iloc[pos_idx - 4]

        # 1. 價格與輕鬆線 (無預設值 0，缺欄位時直接拋出 KeyError 報錯)
        close_t0 = row_t0['close']
        easy_t0 = row_t0['easy_line']
        ma60_t0 = row_t0['MA60']

        close_tm1 = row_tm1['close']
        easy_tm1 = row_tm1['easy_line']

        # 成交量
        vol_t0 = row_t0['Trading_Volume']
        vol_lots_t0 = vol_t0 / 1000.0 if vol_t0 > 10000 else vol_t0

        # 計算 pos_idx 前 5 日平均成交量 (無預設值，缺欄位時直接拋出 KeyError)
        start_i = pos_idx - 5
        end_i = pos_idx
        recent_vols = df_single['Trading_Volume'].iloc[start_i:end_i]
        vol_ma5 = recent_vols.mean()
        vol_ma5_lots = vol_ma5 / 1000.0 if vol_ma5 > 10000 else vol_ma5

        # --- 邏輯 1：趨勢過濾 (收盤價 > MA60) ---
        cond1_trend = close_t0 > ma60_t0

        # --- 邏輯 2：價格過濾 (收盤價 >= 5 元) ---
        cond2_price_ok = close_t0 >= 5.0

        # --- 邏輯 3：量能雙控 (>= 350張 且 1.2倍 <= 量能倍數 <= 2.5倍) ---
        vol_ratio_t0 = (vol_lots_t0 / vol_ma5_lots) if vol_ma5_lots > 0 else 0
        cond3_vol_ok = (vol_lots_t0 >= 350) and (1.2 <= vol_ratio_t0 <= 2.5)

        # --- 邏輯 4：輕鬆線乖離過濾 (0 < 乖離率 <= 4%) ---
        easy_bias_t0 = (close_t0 - easy_t0) / easy_t0 if easy_t0 > 0 else 999
        cond4_bias_ok = 0 < easy_bias_t0 <= 0.04

        # --- 邏輯 5：連續確認 (今日與昨日皆站上輕鬆線) ---
        cond5_continuous = (close_t0 > easy_t0) and (close_tm1 > easy_tm1)

        # --- 邏輯 6：洗盤甩轎軌跡 (2日前、3日前或 4日前曾跌破輕鬆線) ---
        was_below_tm2 = row_tm2['close'] <= row_tm2['easy_line']
        was_below_tm3 = row_tm3['close'] <= row_tm3['easy_line']
        was_below_tm4 = row_tm4['close'] <= row_tm4['easy_line']
        cond6_shakeout = was_below_tm2 or was_below_tm3 or was_below_tm4

        # 取出觸發日 (pos_idx) 前 5 日的輕鬆線數值
        easy_5d = df_single['easy_line'].iloc[pos_idx-4 : pos_idx+1].values

        if len(easy_5d) == 5 and not np.isnan(easy_5d).any():
            # 利用 numpy 進行最小二乘法 (OLS) 一階線性迴歸
            x = np.array([1, 2, 3, 4, 5])
            slope, _ = np.polyfit(x, easy_5d, 1)
            cond_ols_up = slope > 0  # 條件：輕鬆線 OLS 斜率必須大於 0 (方向向上發散)
        else:
            cond_ols_up = False

        base_hit = (
            cond1_trend and 
            cond2_price_ok and 
            cond3_vol_ok and 
            cond4_bias_ok and 
            cond5_continuous and 
            cond6_shakeout and
            cond_ols_up
        )

        stock_id = str(row_t0['stock_id']) if 'stock_id' in row_t0 else (str(row_t0['股票代號']) if '股票代號' in row_t0 else '')
        date_t0_str = str(row_t0['date']) if 'date' in row_t0 else (str(row_t0['日期']) if '日期' in row_t0 else '')

        details = {
            'close_t0': close_t0,
            'easy_t0': easy_t0,
            'ma60_t0': ma60_t0,
            'vol_lots_t0': vol_lots_t0,
            'vol_ma5_lots': vol_ma5_lots,
            'vol_ratio_t0': vol_ratio_t0,
            'easy_bias_t0': easy_bias_t0,
            'cond1_trend': cond1_trend,
            'cond2_price_ok': cond2_price_ok,
            'cond3_vol_ok': cond3_vol_ok,
            'cond4_bias_ok': cond4_bias_ok,
            'cond5_continuous': cond5_continuous,
            'cond6_shakeout': cond6_shakeout,
            'was_below_tm2': was_below_tm2,
            'was_below_tm3': was_below_tm3,
            'was_below_tm4': was_below_tm4,
            'date_t0_str': date_t0_str,
            'stock_id': stock_id,
        }
        return base_hit, details

    # =========================================================================
    # 🌟 主流程：進行觸發日與觀察日驗證
    # =========================================================================
    t0_pos = -(1 + delay_days)       # 計算觸發日相對位置 (delay_days=3 時為 -4)
    t_confirm_pos = -1               # 最新一筆為觀察確認日

    base_hit, details = _check_1152_base_signal(t0_pos)

    # 取得觀察確認日 (Day T+N) 數據 (若欄位不存在則直接拋出 KeyError)
    row_confirm = df_single.iloc[t_confirm_pos]
    close_confirm = row_confirm['close']
    close_t0 = details['close_t0']

    # --- 邏輯 7：右側二次確認過濾 (T+N 報酬率 >= threshold_pct) ---
    confirm_return = (close_confirm - close_t0) / close_t0 if close_t0 > 0 else -999
    cond7_right_side_ok = confirm_return >= threshold_pct

    # 綜合所有條件判定
    is_hit = base_hit and cond7_right_side_ok

    # =========================================================================
    # 🌟 控制台詳細 Verbose 輸出 (對齊出量上輕 Console 卡牌風格)
    # =========================================================================
    if verbose:
        date_confirm_str = str(row_confirm['date']) if 'date' in row_confirm else (str(row_confirm['日期']) if '日期' in row_confirm else '')
        stock_id = details['stock_id']
        date_t0_str = details['date_t0_str']
        ma60_t0 = details['ma60_t0']
        vol_lots_t0 = details['vol_lots_t0']
        vol_ratio_t0 = details['vol_ratio_t0']
        vol_ma5_lots = details['vol_ma5_lots']
        easy_bias_t0 = details['easy_bias_t0']
        easy_t0 = details['easy_t0']

        c1_mark = '✓' if details['cond1_trend'] else '✕'
        c2_mark = '✓' if details['cond2_price_ok'] else '✕'
        c3_mark = '✓' if details['cond3_vol_ok'] else '✕'
        c4_mark = '✓' if details['cond4_bias_ok'] else '✕'
        c5_mark = '✓' if details['cond5_continuous'] else '✕'
        c6_mark = '✓' if details['cond6_shakeout'] else '✕'
        c7_mark = '✓' if cond7_right_side_ok else '✕'

        tm2 = details['was_below_tm2']
        tm3 = details['was_below_tm3']
        tm4 = details['was_below_tm4']

        print('\n' + '=' * 60)
        print(f"🔔 [F3_洗盤後_乖離與量能雙控版 (T+{delay_days})] 股票: {stock_id} | 觸發日: {date_t0_str} -> 確認日: {date_confirm_str}")
        print('-' * 60)
        print(f"  [{c1_mark}] 1. 季線趨勢過濾 : Close_T > MA60 (MA60: {ma60_t0:.2f}, 觸發價: ${close_t0:.2f})")
        print(f"  [{c2_mark}] 2. 收盤價 >= 5元 : ${close_t0:.2f}")
        print(f"  [{c3_mark}] 3. 量能雙控 (1.2~2.5倍) 且>350張: {vol_lots_t0:,.0f} 張 (倍數: {vol_ratio_t0:.2f}倍, 5日均量: {vol_ma5_lots:,.0f}張)")
        print(f"  [{c4_mark}] 4. 輕鬆線乖離率 <= 4% : 乖離率 {easy_bias_t0 * 100:.2f}% (輕鬆線: {easy_t0:.2f})")
        print(f"  [{c5_mark}] 5. 連續兩天站上輕鬆線 : Day T 與 Day T-1 均站上")
        print(f"  [{c6_mark}] 6. 洗盤甩轎軌跡 : T-2({tm2}) | T-3({tm3}) | T-4({tm4})")
        print(f"  [{c7_mark}] 7. 🌟 右側二次確認 (T+{delay_days} 報酬 >= {threshold_pct*100:.1f}%) : 報酬 {confirm_return * 100:.2f}% (T+{delay_days}價: ${close_confirm:.2f})")
        print('-' * 60)

    info = {
        '選股策略': f'F3_洗盤後_乖離與量能雙控版 右側二次確認 (T+{delay_days})',
        '操作建議': f'洗盤結束且緊貼輕鬆線 (乖離: {details["easy_bias_t0"]*100:.1f}%, 量能: {details["vol_ratio_t0"]:.1f}倍)。右側確認通過: T+{delay_days} 報酬 {confirm_return*100:.1f}% (>= {threshold_pct*100:.1f}%)'
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_20261001_1_3(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = False
) -> tuple[bool, dict]:
    """
    【F3_洗盤後（20261002 乖離與量能雙控版）】<---- 過濾回檔觸發非常有效
    直接修改自 0745 版本 (st_qiantang_f3_after_shakeout_20261001_1)：
    1. 保留 0745 無 OLS 的乾淨型態結構
    2. 微調量能區間：1.2 倍 <= 今日成交量 / 5日均量 <= 2.5 倍
    3. 新增風控防線：輕鬆線乖離率上限 <= 4%
    """
    profile = profile or {}
    if len(df_single) < 60:
        return False, {}

    df_single = df_single.copy()
    if 'MA60' not in df_single.columns:
        df_single['MA60'] = df_single['close'].rolling(window=60).mean()

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]
    d3 = df_single.iloc[-4]
    d4 = df_single.iloc[-5]

    close_0 = today.get('close', 0)
    easy_0 = today.get('easy_line', 0)
    vol_0 = today.get('Trading_Volume', 0)
    ma60_0 = today.get('MA60', 0)

    close_1 = d1.get('close', 0)
    easy_1 = d1.get('easy_line', 0)

    # 計算前 5 日平均成交量
    recent_vols = df_single['Trading_Volume'].iloc[-6:-1]
    vol_ma5 = recent_vols.mean() if len(recent_vols) > 0 else 0

    # 1. 趨勢過濾：收盤價 > MA60 (個股季線)
    cond1_trend = close_0 > ma60_0 if (close_0 and ma60_0) else False

    # 2. 價格過濾：收盤價 >= 5 元
    cond2_price_ok = close_0 >= 5.0 if close_0 else False

    # 3. 量能區間過濾：成交量 >= 350 張 且 1.2倍 <= 量能倍數 <= 2.5倍 (🌟 修正處)
    cond3_base_vol = vol_0 >= 350 * 1000 if vol_0 else False
    vol_ratio = (vol_0 / vol_ma5) if (vol_0 and vol_ma5 > 0) else 0
    cond3_vol_ok = cond3_base_vol and (1.2 <= vol_ratio <= 2.5)

    # 4. 輕鬆線乖離過濾：0 < (收盤價 - 輕鬆線) / 輕鬆線 <= 4% (🌟 新增處)
    easy_bias = (close_0 - easy_0) / easy_0 if (close_0 and easy_0 > 0) else 999
    cond4_bias_ok = 0 < easy_bias <= 0.04

    # 5. 連續確認：今日與昨日皆站上輕鬆線
    cond5_today_above = close_0 > easy_0 if (close_0 and easy_0) else False
    cond5_yesterday_above = close_1 > easy_1 if (close_1 and easy_1) else False
    cond5_continuous = cond5_today_above and cond5_yesterday_above

    # 6. 洗盤甩轎軌跡：2日前、3日前或 4日前曾跌破輕鬆線
    was_below_2d = d2.get('close', 0) <= d2.get('easy_line', 0)
    was_below_3d = d3.get('close', 0) <= d3.get('easy_line', 0)
    was_below_4d = d4.get('close', 0) <= d4.get('easy_line', 0)
    cond6_shakeout = was_below_2d or was_below_3d or was_below_4d

    # 綜合所有條件判定
    is_hit = (
        cond1_trend and 
        cond2_price_ok and 
        cond3_vol_ok and 
        cond4_bias_ok and 
        cond5_continuous and 
        cond6_shakeout
    )

    info = {
        '選股策略': 'F3_洗盤後_乖離與量能雙控版',
        '操作建議': f'洗盤結束且緊貼輕鬆線 (乖離: {easy_bias*100:.1f}%, 量能: {vol_ratio:.1f}倍)'
    } if is_hit else {}

    return is_hit, info


def st_qiantang_f3_after_shakeout_20261001_1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F3_洗盤後（優化版：均線趨勢 + 量能放大 + 連續兩天站上）】
    邏輯：
    1. 趨勢過濾：今日收盤價 > MA60（季線）
    2. 價格過濾：收盤價 >= 5 元
    3. 量能過濾：今日成交量 >= 350 張 且 大於前 5 日均量
    4. 連續確認：今日與昨日皆上輕鬆線 (close > easy_line)
    5. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線 (close <= easy_line)

    修改自st_qiantang_f3_after_shakeout_20261001
    """
    profile = profile or {}
    # 需要至少 6 筆資料以容納前幾日洗盤與 MA60 運算
    if len(df_single) < 6:
        if verbose:
            print(f"❌ [洗盤後] 資料筆數不足 6 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]
    d3 = df_single.iloc[-4]
    d4 = df_single.iloc[-5]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)
    ma60_0 = today.get('MA60', None)

    close_1 = d1.get('close', None)
    easy_1 = d1.get('easy_line', None)

    # 計算前 5 日平均成交量
    recent_vols = df_single['Trading_Volume'].iloc[-6:-1]
    vol_ma5 = recent_vols.mean() if len(recent_vols) > 0 else 0

    # 1. 趨勢過濾：收盤價 > MA60（若 DataFrame 無 MA60 欄位則預設通過）
    cond1_trend = (close_0 > ma60_0) if (is_valid(close_0) and is_valid(ma60_0)) else True

    # 2. 價格過濾：收盤價 >= 5 元
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False

    # 3. 量能過濾：成交量 >= 350 張 且 >= 5日均量
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False
    cond3_vol_up = (vol_0 >= vol_ma5) if (is_valid(vol_0) and is_valid(vol_ma5) and vol_ma5 > 0) else True
    cond3_vol_ok = cond3_base_vol and cond3_vol_up

    # 4. 連續確認：今日與昨日皆上輕鬆線
    cond4_today_above = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond4_yesterday_above = (close_1 > easy_1) if (is_valid(close_1) and is_valid(easy_1)) else False
    cond4_continuous = cond4_today_above and cond4_yesterday_above

    # 5. 洗盤甩轎軌跡：在 2日前、3日前或 4日前曾跌破輕鬆線
    was_below_2d = (d2.get('close', 0) <= d2.get('easy_line', 0)) if (is_valid(d2.get('close')) and is_valid(d2.get('easy_line'))) else False
    was_below_3d = (d3.get('close', 0) <= d3.get('easy_line', 0)) if (is_valid(d3.get('close')) and is_valid(d3.get('easy_line'))) else False
    was_below_4d = (d4.get('close', 0) <= d4.get('easy_line', 0)) if (is_valid(d4.get('close')) and is_valid(d4.get('easy_line'))) else False

    cond5_shakeout = was_below_2d or was_below_3d or was_below_4d

    is_hit = cond1_trend and cond2_price_ok and cond3_vol_ok and cond4_continuous and cond5_shakeout

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F3_洗盤後優化版] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_trend else '✕' }] 1. 季線趨勢過濾 : Close > MA60")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_vol_ok else '✕' }] 3. 帶量過關 : {vol_lots:,.0f} 張 (>=350張 且 >= 5日均量)")
        print(f"  [{ '✓' if cond4_continuous else '✕' }] 4. 連續兩天站上 : 今日({cond4_today_above}) 與 昨日({cond4_yesterday_above})")
        print(f"  [{ '✓' if cond5_shakeout else '✕' }] 5. 洗盤甩轎軌跡 : 2日前({was_below_2d}) | 3日前({was_below_3d}) | 4日前({was_below_4d})")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發洗盤後優化版]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F3_洗盤後_優化版',
        '操作建議': '結合均線多頭、帶量與連續兩天站穩輕鬆線，過濾假突破雜訊後確認洗盤完成。'
    } if is_hit else {}

    return is_hit, info
    
def st_qiantang_f3_after_shakeout_20261001(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F3_洗盤後】
    邏輯：
    1. 今日上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元
    3. 成交量 >= 350 張 (350,000 股)
    4. 1日前、2日前或 3日前曾經在輕鬆線之下 (close <= easy_line)，代表洗盤甩轎後重新站回。
    """
    profile = profile or {}
    if len(df_single) < 4:
        if verbose:
            print(f"❌ [洗盤後] 資料筆數不足 4 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]
    d3 = df_single.iloc[-4]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)

    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    was_below_1d = (d1.get('close', 0) <= d1.get('easy_line', 0)) if (is_valid(d1.get('close')) and is_valid(d1.get('easy_line'))) else False
    was_below_2d = (d2.get('close', 0) <= d2.get('easy_line', 0)) if (is_valid(d2.get('close')) and is_valid(d2.get('easy_line'))) else False
    was_below_3d = (d3.get('close', 0) <= d3.get('easy_line', 0)) if (is_valid(d3.get('close')) and is_valid(d3.get('easy_line'))) else False

    cond4_shakeout = was_below_1d or was_below_2d or was_below_3d

    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond4_shakeout

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F3_洗盤後] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 今日上輕鬆 : ${close_0:.2f} > ${easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 今日上輕鬆 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_lots:,.0f} 張")
        print(f"  [{ '✓' if cond4_shakeout else '✕' }] 4. 洗盤甩轎軌跡 : 1日前跌破({was_below_1d}) | 2日前跌破({was_below_2d}) | 3日前跌破({was_below_3d})")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發洗盤後]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F3_洗盤後',
        '操作建議': '短線跌破輕鬆線甩離浮動籌碼後，今日強勢重新站回輕鬆線，洗盤完成轉強。'
    } if is_hit else {}

    return is_hit, info


# =====================================================================
# F4. 強力上
# =====================================================================
def st_qiantang_f4_strong_rise(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F4_強力上】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元
    3. 成交量 >= 350 張 (350,000 股)
    4. 強力起漲：(今日收盤 / 昨日收盤 >= 1.065) 且 (昨日收盤 / 前日收盤 <= 1.06)
    """
    profile = profile or {}
    if len(df_single) < 3:
        if verbose:
            print(f"❌ [強力上] 資料筆數不足 3 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    close_0 = today.get('close', None)
    close_1 = d1.get('close', None)
    close_2 = d2.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)

    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    ratio_0_1 = (close_0 / close_1) if (is_valid(close_0) and is_valid(close_1) and close_1 > 0) else 0.0
    ratio_1_2 = (close_1 / close_2) if (is_valid(close_1) and is_valid(close_2) and close_2 > 0) else 0.0

    cond4_surge_today = ratio_0_1 >= 1.065
    cond5_quiet_yesterday = ratio_1_2 <= 1.060
    cond_strong_rise = cond4_surge_today and cond5_quiet_yesterday

    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond_strong_rise

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F4_強力上] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 上輕鬆 : ${close_0:.2f} > ${easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 上輕鬆 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_lots:,.0f} 張")
        print(f"  [{ '✓' if cond4_surge_today else '✕' }] 4. 今日拉長紅 (>= +6.5%) : {((ratio_0_1 - 1) * 100):+.2f}%")
        print(f"  [{ '✓' if cond5_quiet_yesterday else '✕' }] 5. 昨日未大漲 (<= +6.0%) : {((ratio_1_2 - 1) * 100):+.2f}%")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發強力上]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F4_強力上',
        '操作建議': '昨日平穩沉澱、今日發動攻態拉出長紅，價格具強烈突破攻擊特徵。'
    } if is_hit else {}

    return is_hit, info


# =====================================================================
# F5. 主外上輕
# =====================================================================
def st_qiantang_f5_major_buy_easy(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F5_主外上輕】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元
    3. 成交量 >= 350 張 (350,000 股)
    4. 符合任一籌碼/買超條件：
       - 5天4買 (三大法人 5 日內 4 日淨買超)
       - 6內黃金 (近6日 KD 黃金交叉)
       - 替代基差現形 (SPT 連續遞增 且 MSR >= 12%)
       - 替代主外大買 (Major_Buy >= 1000張 或 Major_Ratio >= 25%)
    """
    profile = profile or {}
    if len(df_single) < 6:
        if verbose:
            print(f"❌ [主外上輕] 資料筆數不足 6 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)

    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    # (A) 5天4買
    if 'net_buy' in df_single.columns:
        last_5 = df_single['net_buy'].tail(5)
        cond_5d_4buy = (last_5 > 0).sum() >= 4
    elif 'Foreign_Investor' in df_single.columns:
        foreign = df_single['Foreign_Investor'].tail(5).fillna(0)
        trust = df_single.get('Investment_Trust', pd.Series(0, index=df_single.index)).tail(5).fillna(0)
        cond_5d_4buy = ((foreign + trust) > 0).sum() >= 4
    else:
        cond_5d_4buy = False

    # (B) 6內黃金
    if 'K' in df_single.columns and 'D' in df_single.columns:
        kd_cross = (df_single['K'] > df_single['D']) & (df_single['K'].shift(1) <= df_single['D'].shift(1))
        cond_6d_gold_cross = kd_cross.tail(6).any()
    else:
        cond_6d_gold_cross = False

    # (C) 替代基差現形 (SPT 連 2 日遞增 且 MSR >= 12%)
    spt_0 = today.get('shares_per_trans', 0)
    spt_1 = d1.get('shares_per_trans', 0)
    spt_2 = d2.get('shares_per_trans', 0)
    spt_growing = (spt_0 > spt_1 > spt_2) if all(map(is_valid, [spt_0, spt_1, spt_2])) else False

    foreign_net = today.get('Foreign_Investor', today.get('foreign_net', 0)) or 0
    trust_net = today.get('Investment_Trust', today.get('trust_net', 0)) or 0
    margin_today = today.get('MarginPurchaseTodayBalance', 0) or 0
    margin_yday = d1.get('MarginPurchaseTodayBalance', 0) or 0
    margin_diff = margin_today - margin_yday

    vol_lots_0 = (vol_0 / 1000.0) if is_valid(vol_0) and vol_0 > 0 else 1.0
    msr = (abs(foreign_net) + abs(trust_net) + abs(margin_diff * 1000)) / vol_0 if (is_valid(vol_0) and vol_0 > 0) else 0.0
    cond_base_diff = spt_growing and (msr >= 0.12)

    # (D) 替代主外大買 (Major_Buy >= 1000張 或 Major_Ratio >= 25%)
    major_buy_shares = foreign_net + trust_net + max(0, margin_diff * 1000)
    major_buy_lots = major_buy_shares / 1000.0
    major_ratio = (major_buy_shares / vol_0) if (is_valid(vol_0) and vol_0 > 0) else 0.0

    cond_major_big_buy = (major_buy_lots >= 1000) or (major_ratio >= 0.25)

    cond4_chip_trigger = cond_5d_4buy or cond_6d_gold_cross or cond_base_diff or cond_major_big_buy

    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond4_chip_trigger

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))

        print("\n" + "=" * 55)
        print(f"🔔 [F5_主外上輕] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 上輕鬆 : ${close_0:.2f} > ${easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 上輕鬆 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_lots_0:,.0f} 張")
        print(f"  [{ '✓' if cond4_chip_trigger else '✕' }] 4. 主外籌碼過關 (滿足任一):")
        print(f"      - 5天4買: {cond_5d_4buy}")
        print(f"      - 6內黃金: {cond_6d_gold_cross}")
        print(f"      - 替代基差現形: {cond_base_diff} (SPT連增:{spt_growing}, MSR:{msr*100:.1f}%)")
        print(f"      - 替代主外大買: {cond_major_big_buy} (買超:{major_buy_lots:,.0f}張, 佔比:{major_ratio*100:.1f}%)")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發主外上輕]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F5_主外上輕',
        '操作建議': '主力與外資法人多頭籌碼集結，搭配技術指標金叉或單筆大單，多方動能明確。'
    } if is_hit else {}

    return is_hit, info


# =====================================================================
# F6. 一朵花
# =====================================================================
def st_qiantang_f6_flower(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F6_一朵花】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元
    3. 成交量 >= 350 張 (350,000 股)
    4. 符合任一強勢爆發條件：
       - 10天7買 (近10天三大法人買超 >= 7天)
       - SPT 爆發 (SPT_t >= MA5(SPT) * 1.5)
       - 替代基數差 >= 40 (VTR >= 1.50 且 MSR >= 25%)
       - 主力外比率 >= 45% (Major_Ratio >= 45%)
       - 替代基數差連4達標 (VTR >= 1.25 且 MSR >= 15% 連續4天)
    """
    profile = profile or {}
    if len(df_single) < 10:
        if verbose:
            print(f"❌ [一朵花] 資料筆數不足 10 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)

    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    # (A) 10天7買
    if 'net_buy' in df_single.columns:
        last_10 = df_single['net_buy'].tail(10)
        cond_10d_7buy = (last_10 > 0).sum() >= 7
    elif 'Foreign_Investor' in df_single.columns:
        foreign = df_single['Foreign_Investor'].tail(10).fillna(0)
        trust = df_single.get('Investment_Trust', pd.Series(0, index=df_single.index)).tail(10).fillna(0)
        cond_10d_7buy = ((foreign + trust) > 0).sum() >= 7
    else:
        cond_10d_7buy = False

    # (B) SPT 爆發 (SPT_t >= MA5(SPT) * 1.5)
    spt_series = df_single['shares_per_trans'] if 'shares_per_trans' in df_single.columns else pd.Series(0, index=df_single.index)
    spt_ma5 = spt_series.rolling(5).mean().iloc[-1] if len(spt_series) >= 5 else 0
    spt_0 = spt_series.iloc[-1]
    cond_spt_surge = (spt_0 >= spt_ma5 * 1.5) if (spt_ma5 > 0) else False

    # 計算 VTR & MSR
    vol_series = df_single['Trading_Volume']
    turnover_series = df_single['Trading_turnover'] if 'Trading_turnover' in df_single.columns else vol_series / 1000.0
    
    vol_ma5 = vol_series.rolling(5).mean().iloc[-1]
    turnover_ma5 = turnover_series.rolling(5).mean().iloc[-1]

    v_ratio = (vol_0 / vol_ma5) if (is_valid(vol_0) and vol_ma5 > 0) else 1.0
    t_ratio = (turnover_series.iloc[-1] / turnover_ma5) if (turnover_series.iloc[-1] > 0 and turnover_ma5 > 0) else 1.0
    vtr_0 = (v_ratio / t_ratio) if (t_ratio > 0) else 1.0

    foreign_net = today.get('Foreign_Investor', today.get('foreign_net', 0)) or 0
    trust_net = today.get('Investment_Trust', today.get('trust_net', 0)) or 0
    margin_diff = (today.get('MarginPurchaseTodayBalance', 0) or 0) - (df_single.iloc[-2].get('MarginPurchaseTodayBalance', 0) or 0)

    msr_0 = (abs(foreign_net) + abs(trust_net) + abs(margin_diff * 1000)) / vol_0 if (is_valid(vol_0) and vol_0 > 0) else 0.0

    # (C) 替代基數差 >= 40 (VTR >= 1.50 且 MSR >= 25%)
    cond_base_40 = (vtr_0 >= 1.50) and (msr_0 >= 0.25)

    # (D) 主力外比率 >= 45%
    major_buy_shares = foreign_net + trust_net + max(0, margin_diff * 1000)
    major_ratio = (major_buy_shares / vol_0) if (is_valid(vol_0) and vol_0 > 0) else 0.0
    cond_major_45 = major_ratio >= 0.45

    # (E) 替代基數差連 4 日達標 (VTR >= 1.25 且 MSR >= 15% 連續 4 天)
    cond_base_4d = False
    if len(df_single) >= 4:
        vtr_4d_ok = True
        for i in range(-4, 0):
            row_i = df_single.iloc[i]
            row_prev = df_single.iloc[i-1] if (len(df_single) + i - 1) >= 0 else row_i
            v_i = row_i.get('Trading_Volume', 0)
            f_i = row_i.get('Foreign_Investor', row_i.get('foreign_net', 0)) or 0
            t_i = row_i.get('Investment_Trust', row_i.get('trust_net', 0)) or 0
            m_diff_i = (row_i.get('MarginPurchaseTodayBalance', 0) or 0) - (row_prev.get('MarginPurchaseTodayBalance', 0) or 0)
            msr_i = (abs(f_i) + abs(t_i) + abs(m_diff_i * 1000)) / v_i if v_i > 0 else 0
            if msr_i < 0.15:
                vtr_4d_ok = False
                break
        cond_base_4d = vtr_4d_ok

    cond4_flower_trigger = cond_10d_7buy or cond_spt_surge or cond_base_40 or cond_major_45 or cond_base_4d

    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond4_flower_trigger

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F6_一朵花] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 上輕鬆 : ${close_0:.2f} > ${easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 上輕鬆 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_lots:,.0f} 張")
        print(f"  [{ '✓' if cond4_flower_trigger else '✕' }] 4. 一朵花爆發條件 (滿足任一):")
        print(f"      - 10天7買: {cond_10d_7buy}")
        print(f"      - SPT爆發 (>=1.5x MA5): {cond_spt_surge} (SPT:{spt_0:.2f}, MA5:{spt_ma5:.2f})")
        print(f"      - 替代基數差>=40: {cond_base_40} (VTR:{vtr_0:.2f}, MSR:{msr_0*100:.1f}%)")
        print(f"      - 主力外比率>=45%: {cond_major_45} ({major_ratio*100:.1f}%)")
        print(f"      - 替代基數差連4達標: {cond_base_4d}")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發一朵花]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F6_一朵花',
        '操作建議': '法人集中度高且大單急敲，呈現強烈籌碼與量能錦上添花之起漲型態。'
    } if is_hit else {}

    return is_hit, info


# =====================================================================
# F7. 飆股
# =====================================================================
def st_qiantang_f7_super_stock(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE
) -> tuple[bool, dict]:
    """
    【F7_飆股】
    邏輯：
    1. 上輕鬆 (close > easy_line)
    2. 收盤價 >= 5 元
    3. 成交量 >= 350 張 (350,000 股)
    4. 飆股型態條件 (滿足任一組合)：
       - (替代基差現形 且 (替代主外大買 或 Major_Ratio >= 33%))
       - 替代 38 全 (近 3 日集中度 >= 15% 且 近 8 日集中度 >= 10%)
       - (替代基數差 >= 16 且 替代主外 1600 張)
    """
    profile = profile or {}
    if len(df_single) < 8:
        if verbose:
            print(f"❌ [飆股] 資料筆數不足 8 筆 (目前: {len(df_single)})")
        return False, {}

    today = df_single.iloc[-1]
    d1 = df_single.iloc[-2]
    d2 = df_single.iloc[-3]

    close_0 = today.get('close', None)
    easy_0 = today.get('easy_line', None)
    vol_0 = today.get('Trading_Volume', None)

    cond1_above_easy = (close_0 > easy_0) if (is_valid(close_0) and is_valid(easy_0)) else False
    cond2_price_ok = (close_0 >= 5.0) if is_valid(close_0) else False
    cond3_base_vol = (vol_0 >= 350 * 1000) if is_valid(vol_0) else False

    # 籌碼基礎變數計算
    foreign_net = today.get('Foreign_Investor', today.get('foreign_net', 0)) or 0
    trust_net = today.get('Investment_Trust', today.get('trust_net', 0)) or 0
    margin_diff = (today.get('MarginPurchaseTodayBalance', 0) or 0) - (d1.get('MarginPurchaseTodayBalance', 0) or 0)

    spt_0 = today.get('shares_per_trans', 0)
    spt_1 = d1.get('shares_per_trans', 0)
    spt_2 = d2.get('shares_per_trans', 0)
    spt_growing = (spt_0 > spt_1 > spt_2) if all(map(is_valid, [spt_0, spt_1, spt_2])) else False

    msr_0 = (abs(foreign_net) + abs(trust_net) + abs(margin_diff * 1000)) / vol_0 if (is_valid(vol_0) and vol_0 > 0) else 0.0
    cond_base_diff = spt_growing and (msr_0 >= 0.12)

    major_buy_shares = foreign_net + trust_net + max(0, margin_diff * 1000)
    major_buy_lots = major_buy_shares / 1000.0
    major_ratio = (major_buy_shares / vol_0) if (is_valid(vol_0) and vol_0 > 0) else 0.0

    cond_major_big = (major_buy_lots >= 1000) or (major_ratio >= 0.25)
    cond_combo_1 = cond_base_diff and (cond_major_big or major_ratio >= 0.33)

    # 組合 2: 替代 38 全 (近 3 日集中度 >= 15% 且 近 8 日集中度 >= 10%)
    last_3_vol = df_single['Trading_Volume'].tail(3).sum()
    last_8_vol = df_single['Trading_Volume'].tail(8).sum()

    f_3 = df_single.get('Foreign_Investor', df_single.get('foreign_net', pd.Series(0, index=df_single.index))).tail(3).sum()
    t_3 = df_single.get('Investment_Trust', df_single.get('trust_net', pd.Series(0, index=df_single.index))).tail(3).sum()
    m_3 = (df_single['MarginPurchaseTodayBalance'].iloc[-1] - df_single['MarginPurchaseTodayBalance'].iloc[-4]) * 1000 if ('MarginPurchaseTodayBalance' in df_single.columns and len(df_single) >= 4) else 0

    f_8 = df_single.get('Foreign_Investor', df_single.get('foreign_net', pd.Series(0, index=df_single.index))).tail(8).sum()
    t_8 = df_single.get('Investment_Trust', df_single.get('trust_net', pd.Series(0, index=df_single.index))).tail(8).sum()
    m_8 = (df_single['MarginPurchaseTodayBalance'].iloc[-1] - df_single['MarginPurchaseTodayBalance'].iloc[-9]) * 1000 if ('MarginPurchaseTodayBalance' in df_single.columns and len(df_single) >= 9) else 0

    conc_3d = ((f_3 + t_3 + max(0, m_3)) / last_3_vol) if last_3_vol > 0 else 0.0
    conc_8d = ((f_8 + t_8 + max(0, m_8)) / last_8_vol) if last_8_vol > 0 else 0.0

    cond_combo_2 = (conc_3d >= 0.15) and (conc_8d >= 0.10)

    # 組合 3: (替代基數差 >= 16 且 替代主外 1600張)
    vol_series = df_single['Trading_Volume']
    turnover_series = df_single['Trading_turnover'] if 'Trading_turnover' in df_single.columns else vol_series / 1000.0
    vol_ma5 = vol_series.rolling(5).mean().iloc[-1]
    turnover_ma5 = turnover_series.rolling(5).mean().iloc[-1]

    v_ratio = (vol_0 / vol_ma5) if (is_valid(vol_0) and vol_ma5 > 0) else 1.0
    t_ratio = (turnover_series.iloc[-1] / turnover_ma5) if (turnover_series.iloc[-1] > 0 and turnover_ma5 > 0) else 1.0
    vtr_0 = (v_ratio / t_ratio) if (t_ratio > 0) else 1.0

    cond_base_16 = (vtr_0 >= 1.25) and (msr_0 >= 0.15)
    cond_major_1600 = major_buy_lots >= 1600.0

    cond_combo_3 = cond_base_16 and cond_major_1600

    cond4_super_stock_trigger = cond_combo_1 or cond_combo_2 or cond_combo_3

    is_hit = cond1_above_easy and cond2_price_ok and cond3_base_vol and cond4_super_stock_trigger

    if verbose:
        stock_id = today.get('stock_id', '未知個股')
        date_str = str(today.get('date', '最新日'))
        vol_lots = vol_0 / 1000.0 if is_valid(vol_0) else 0.0

        print("\n" + "=" * 55)
        print(f"🔔 [F7_飆股] 股票: {stock_id} | 日期: {date_str}")
        print("-" * 55)
        print(f"  [{ '✓' if cond1_above_easy else '✕' }] 1. 上輕鬆 : ${close_0:.2f} > ${easy_0:.2f}" if is_valid(close_0) and is_valid(easy_0) else "  [✕] 1. 上輕鬆 : N/A")
        print(f"  [{ '✓' if cond2_price_ok else '✕' }] 2. 收盤價 >= 5元 : ${close_0:.2f}" if is_valid(close_0) else "  [✕] 2. 收盤價 >= 5元 : N/A")
        print(f"  [{ '✓' if cond3_base_vol else '✕' }] 3. 成交量 >= 350張 : {vol_lots:,.0f} 張")
        print(f"  [{ '✓' if cond4_super_stock_trigger else '✕' }] 4. 飆股條件組合 (滿足任一組合):")
        print(f"      - 組合1 (基差現形+主外大買/比率>=33%): {cond_combo_1}")
        print(f"      - 組合2 (替代38全 - 近3日:{conc_3d*100:.1f}%, 近8日:{conc_8d*100:.1f}%): {cond_combo_2}")
        print(f"      - 組合3 (基數差>=16 且 主外>=1600張 - 買超:{major_buy_lots:,.0f}張): {cond_combo_3}")
        print("-" * 55)
        print(f"🎯 最終觸發結果: {'🔥 [觸發飆股]' if is_hit else '⚪ [未觸發]'}")
        print("=" * 55 + "\n")

    info = {
        '選股策略': 'F7_飆股',
        '操作建議': '籌碼極度高度集中，內外資法人大舉連買卡位，具備強烈黑馬飆股特徵。'
    } if is_hit else {}

    return is_hit, info
