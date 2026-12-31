# strategy/strategy_combo.py
"""
F1 組合母策略（1210_5 + 兩段式評分制），仿 F2 MID100 組合母策略寫法。

放置與註冊：
  1. 本檔放 strategy/ 目錄。
  2. test_qiantang_Strategy.py 加一行 import：
         from strategy.strategy_combo_f1 import st_combo_f1
  3. TEST_QIANTANG_STRATEGY 清單直接加 st_combo_f1。

預期筆數（TW50、2015-01-01~2025-09-30）：聯集波段首發約 233 筆。
注意：評分制 delay 由其模組 SCORE_DELAYS 決定，組合策略不干預；
      建議在 strategy_score_twostage.py 設 SCORE_DELAYS = (2, 3)
      （d1 通道 Cat3 38.0% 最差，關掉較好）。
"""
import sys

import pandas as pd

from strategy.config import DEBUG_VERBOSE
from strategy.qiantang_strategies import make_info, st_qiantang_f1_spt_growth_1210_5
from strategy.strategy_score_twostage import (
     st_score_twostage_f1, 
     st_score_twostage_track_f1,
)

# ================= 參數區（建議部位%） =================
POSITION_S_PCT = 15   # 交集：重倉主攻
POSITION_A_PCT = 10   # 僅1210_5：標準倉位
POSITION_B_PCT = 5    # 僅評分制：輕倉試探


def st_combo_f1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """
    ===========================================================================
    【F1_筆張現形策略 - 1210_5 與兩段式評分制共振組合母策略 (st_combo_f1)】

    一、 策略架構說明 (參考 st_qiantang_f2_volume_breakout_MID100 組合母策略模式)：
    1. 本策略為實戰下單總控層，絕不重複撰寫內部指標算式，而是直接呼叫各子策略：
       - st_qiantang_f1_spt_growth_1210_5（F1 定版核心策略）
       - st_score_twostage_f1（兩段式評分制第二策略，delay 由其 SCORE_DELAYS 決定，
         建議設 (2, 3)；組合策略不干預子策略參數）
    2. 接收子策略回傳之 (hit, info) 結果，依同日觸發組合進行共振比重階層判讀
       （分級依據為波段首發口徑回測，TW50、2015~2025.9）：
       * 🔥 S級 (Tier 1 頂級共振): 1210_5 ∩ 評分制 同日同時觸發 ➔ 重倉主攻 (15%)
         交集首發 Cat1 68.4% / Cat3 15.8%，質最佳。
       * ⭐ A級 (Tier 2 優質卡位): 僅 1210_5 觸發 ➔ 標準倉位 (10%)
         1210_5 首發 Cat3 25.7%，MAE 中位 -9.4%，回撤較淺。
       * 🔹 B級 (Tier 3 動能觀察): 僅評分制觸發 ➔ 輕倉試探 (5%)
         評分制首發 Cat3 28.4%，MAE 中位 -13.0% 較深，補召回用、部位放輕。
    3. 聯集首發約 233 筆、Cat1 51.5% / Cat3 25.8%，量比 1210_5 單獨多約 53%，
       Cat3 占比幾乎不動。

    二、 統一輸出規格：
    - 呼叫 make_info 工廠函式統一輸出標準欄位與「訊號評等」、「組合觸發來源」、
      「delay_days」、「通關軌道」等擴充欄位。
    ===========================================================================
    """
    func_name = sys._getframe().f_code.co_name

    # 1. 獨立呼叫底層各子策略進行訊號掃描
    sub_results = {}
    sub_functions = [
        ("1210_5", st_qiantang_f1_spt_growth_1210_5),
        ("score", st_score_twostage_track_f1),
        #("score", st_score_twostage_f1),
    ]

    for key, fn in sub_functions:
        try:
            hit, info = fn(df_single=df_single, profile=profile, verbose=False, market_info=market_info)
            sub_results[key] = (bool(hit), info if isinstance(info, dict) else {})
        except Exception:
            sub_results[key] = (False, {})

    hit_1210_5, info_1210_5 = sub_results["1210_5"]
    hit_score, info_score = sub_results["score"]

    # 若全數未觸發，直接結束傳回 (False, {})
    if not (hit_1210_5 or hit_score):
        return False, {}

    # 2. 取得當日觸發價格作為停損計算基準
    close_t0 = float(df_single.iloc[-1]["close"]) if "close" in df_single.columns else 0.0
    stop_loss_price = round(close_t0 * 0.90, 2)
    stop_loss_str = f"{stop_loss_price:.2f} 元 (-10.0% 硬停損)"

    # 3. 共振分級決策
    triggered_sub = []
    if hit_1210_5: triggered_sub.append("1210_5")
    if hit_score: triggered_sub.append("評分制")
    sub_trigger_str = " + ".join(triggered_sub)

    if hit_1210_5 and hit_score:
        # 🔥 S 級：同日共振 (1210_5 ∩ 評分制)
        tier_label = "🔥 S級 (頂級共振)"
        suggested_position = f"{POSITION_S_PCT}% (重倉主攻)"
        win_rate_str = "交集首發 Cat1飆股 68.4% | Cat3深跌陷阱 15.8%"
        drawdown_str = "Cat3深跌陷阱率 15.8% | 兩策略共享波段質最佳"
        advice_str = (
            f"【🔥 S級極致信心】建議重倉配置 ({POSITION_S_PCT}%)。1210_5 與評分制同日共振，"
            f"請設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單放手抱牢主升段。"
        )
    elif hit_1210_5:
        # ⭐ A 級：僅 1210_5 觸發
        tier_label = "⭐ A級 (優質卡位)"
        suggested_position = f"{POSITION_A_PCT}% (標準倉位)"
        win_rate_str = "1210_5 首發 Cat1飆股 46.7% | Cat3深跌陷阱 25.7%"
        drawdown_str = "Cat3深跌陷阱率 25.7% | MAE 中位 -9.4% 回撤較淺"
        advice_str = (
            f"【⭐ A級標準卡位】建議標準倉位 ({POSITION_A_PCT}%)。僅觸發 1210_5，"
            f"請設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單卡位。"
        )
    else:
        # 🔹 B 級：僅評分制觸發
        tier_label = "🔹 B級 (動能觀察)"
        suggested_position = f"{POSITION_B_PCT}% (輕倉試探)"
        win_rate_str = "評分制首發 Cat1飆股 58.6% | Cat3深跌陷阱 28.4%"
        drawdown_str = "Cat3深跌陷阱率 28.4% | MAE 中位 -13.0% 較深，嚴格停損"
        advice_str = (
            f"【🔹 B級輕倉試探】建議輕倉試探 ({POSITION_B_PCT}%)。僅觸發評分制，補召回用，"
            f"請嚴格設定 {stop_loss_price:.2f}元 (-10.0%) 硬停損單防護。"
        )

    # delay_days 取通過者中較晚者；通關軌道記錄來源與各自軌道
    delay_days = max(
        int(info_1210_5.get("delay_days", 0)) if hit_1210_5 else 0,
        int(info_score.get("delay_days", 0)) if hit_score else 0,
    )
    track_str = (
        f"{tier_label} | 1210_5: {info_1210_5.get('通關軌道', '未通過') if hit_1210_5 else '未通過'}"
        f" | 評分制: {info_score.get('通關軌道', '未通過') if hit_score else '未通過'}"
    )

    # 4. 控制台 Console 日誌露出 (僅在 verbose=True 時主導印出卡牌訊息)
    if verbose:
        today_row = df_single.iloc[-1]
        stock_id = str(today_row.get("stock_id", "N/A"))
        date_str = str(today_row.get("date", "N/A"))

        print("\n" + "=" * 70)
        print(f"🔔 [{func_name}] 股票: {stock_id} | 日期: {date_str}")
        print(f"   ► 組合觸發來源: [{sub_trigger_str}] | 評級: {tier_label} | 配置部位: {suggested_position}")
        print("-" * 70)
        print(f"  [✓] 勝率與飆股純度 : {win_rate_str}")
        print(f"  [✓] 風險與陷阱防護 : {drawdown_str}")
        print("-" * 70)
        print(f"🎯 最終觸發結果: 🔥 [觸發 {func_name} 組合策略]")
        print("=" * 70 + "\n")

    # 5. 回傳策略資訊字典 (呼叫 make_info 工廠函式統一封裝輸出)
    info = make_info(
        strategy_name=func_name,
        position=suggested_position,
        stop_loss=stop_loss_str,
        win_rate=win_rate_str,
        drawdown=drawdown_str,
        advice=advice_str,
        doc_ref="F1_筆張現形_1210_5與評分制共振組合策略",
        訊號評等=tier_label,
        通關軌道=track_str,
        觸發價格=close_t0,
        組合觸發來源=sub_trigger_str,
        delay_days=delay_days,
    )

    return True, info
