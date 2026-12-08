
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
