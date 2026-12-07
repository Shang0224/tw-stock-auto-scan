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
