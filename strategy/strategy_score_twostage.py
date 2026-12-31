# -*- coding: utf-8 -*-
"""
兩段式評分制策略（模仿 F1 1210_5 delay 右側確認機制）
================================================================
使用方式：
  1. 把本檔的 st_score_twostage_f1 函數整段貼進 strategy/qiantang_strategies.py
     （make_info / check_market_risk / check_market_trend / DEBUG_VERBOSE 沿用該檔既有定義）。
  2. 在 test_qiantang_Strategy.py 的 import 清單與 TEST_QIANTANG_STRATEGY 清單各加一行
     st_score_twostage_f1，即可回測；主程式策略清單同理註冊。
  3. 回測對帳基準（近似值，實際以管線為準）：TW50 2015-2025.9 首發約 170 筆、
     Cat1 約 67%、Cat3 約 15%（d3 池 top20）。本程式預設只跑 d3 通道
     （SCORE_DELAYS=(3,)），改成 (1,2,3) 會多出 d1/d2 訊號、數字不同。

邏輯：基礎版三條件點火（收盤>輕鬆線、SPT 連 2 日遞增、量>=500 張）
  -> 第一段 Tbase 評分 P(Cat1) >= 候選門檻（訓練期 top10%）
  -> delay d 天確認窗特徵（窗報酬、窗內最低拉回、路徑形狀、上漲天數）
  -> 第二段評分 >= 門檻（候選池訓練期 top20%）出訊號。

權重來源：2026-12-27 副本訓練（基礎版母體 12,334 筆、2015-2019 訓練、
  logistic ridge lambda=1000、winsorize 1/99% + 標準化參數只用訓練期）。
  報告：report_score_twostage_20261227.md / report_score_v2_pilot_data.md。
  權重會隨 regime 漂移，須 walk-forward 逐年重估，不可長期不更新。

已知限制：
  - Cat 標籤以 Tbase 路徑定義、與確認窗有機械相關，報告績效高估改善幅度；
    落地後須以進場日基準重算標籤重驗。驗證段首發 Cat3 23.4% 是較保守參考。
  - 籌碼為盤後公布，Tentry 收盤進場屬理想化；未計成本滑價漲跌停。
  - 第一段大盤三特徵取自 market_info（進場日值近似 Tbase 日值，delay 3 天差異小）；
    若 market_info 缺欄位，該特徵以訓練中位數填補。
  - 缺值 fail-closed：必要欄位缺失或 NaN 直接回傳無訊號，不拋例外。

欄位對照（df_single 英文欄位，指標 v2）：
  close/open/max/min、easy_line、shares_per_trans(SPT 張/筆)、Trading_Volume(股)、
  body_ratio、upper_shadow_ratio、is_red_k、K、dist_to_52w_high_pct、vol_ma20_prior(股)、
  easy_line_bias、easy_line_slope(%/日)、ma60_bias、ma60_slope、ma60_deduct_bias、
  ma240_bias、ma240_slope、ma240_deduct_bias、is_bull_alignment、ma_tangle_ratio、
  Foreign_Investor/major_net/Investment_Trust(股)、foreign_5d_shares_sum/major_5d_shares_sum(股)、
  margin_diff_shares(張)、margin_usage_pct、margin_short_ratio、atr14_pct、
  bb_bandwidth、vol_zscore、vwap_bias。
"""
import math
import sys
import pandas as pd

from strategy.config import DEBUG_VERBOSE
from strategy.qiantang_strategies import (
    check_market_risk,
    check_market_trend,
    make_info,
)

from strategy.qiantang_strategies import make_info, check_market_risk, DEBUG_VERBOSE

# ================= 參數區（權重/門檻集中於此） =================
SCORE_DELAYS = (2,3) #(3,)          # 確認天數通道；(1,2,3) 可全開
SCORE_POOL_Q = "0.2"         # 第二段門檻分位：池 top20%（報告最佳）

_SCORE_PARAMS = {'stage1': {'params': {'大盤EMA60乖離': {'lo': -6.4, 'hi': 5.42, 'med': 1.81, 'mu': 1.4324512783836938, 'sd': 2.342903718665795}, '大盤斜率%/5日': {'lo': -1.157888, 'hi': 0.8737, 'med': 0.2829, 'mu': 0.20220380332558555, 'sd': 0.406097533078072}, '大盤月線乖離': {'lo': -3.86, 'hi': 4.38, 'med': 1.07, 'mu': 0.9751278383693902, 'sd': 1.5888348214017647}, '實體K': {'lo': 0.0, 'hi': 100.0, 'med': 50.0, 'mu': 48.124071160379046, 'sd': 29.482164099064658}, '上影線': {'lo': 0.0, 'hi': 86.67, 'med': 18.75, 'mu': 22.76687645270874, 'sd': 22.943092267273524}, '紅K': {'lo': 0.0, 'hi': 1.0, 'med': 1.0, 'mu': 0.685857321652065, 'sd': 0.4642150207659925}, 'K值': {'lo': 30.5192, 'hi': 95.07799999999999, 'med': 70.84, 'mu': 68.79713627748971, 'sd': 15.422958563493784}, '距52週高點': {'lo': -48.63, 'hi': 0.0, 'med': -5.05, 'mu': -9.354988378330054, 'sd': 10.787674990120044}, 'logSPT': {'lo': 0.688134638736401, 'hi': 2.3535818129870476, 'med': 1.3110318766193436, 'mu': 1.3598608670819932, 'sd': 0.38732038530211355}, '量比20': {'lo': 0.37638049878689217, 'hi': 5.25170378589733, 'med': 1.1058743169398908, 'mu': 1.3396786535191376, 'sd': 0.8406875041099872}, '輕鬆線乖離': {'lo': 0.04, 'hi': 13.291599999999997, 'med': 1.7, 'mu': 2.561639477918827, 'sd': 2.641124856749853}, '輕鬆線斜率': {'lo': -0.410808, 'hi': 1.309107999999999, 'med': 0.1491, 'mu': 0.2058380475594493, 'sd': 0.2901539552310786}, '季線乖離': {'lo': -7.9809, 'hi': 30.09040000000008, 'med': 3.46, 'mu': 4.871802610405865, 'sd': 6.451524058837573}, '季線斜率': {'lo': -0.500847, 'hi': 0.7011860000000002, 'med': 0.06105, 'mu': 0.06880739030931522, 'sd': 0.19137886915720537}, '季線扣抵': {'lo': -20.1908, 'hi': 62.56340000000004, 'med': 5.5600000000000005, 'mu': 7.9561855176113, 'sd': 13.44834084027227}, '年線乖離': {'lo': -25.68, 'hi': 78.66040000000008, 'med': 7.49, 'mu': 9.570245378151261, 'sd': 16.12530538023705}, '年線斜率': {'lo': -0.24238, 'hi': 0.41226399999999835, 'med': 0.0455, 'mu': 0.04376179224030036, 'sd': 0.10673932001579327}, '年線扣抵': {'lo': -39.0728, 'hi': 195.3008000000001, 'med': 13.58, 'mu': 18.809742177722153, 'sd': 35.7320450116479}, '均線多頭': {'lo': 0.0, 'hi': 1.0, 'med': 0.0, 'mu': 0.45896656534954405, 'sd': 0.49835796659247616}, '均線糾結': {'lo': 0.4892, 'hi': 24.978799999999993, 'med': 4.37, 'mu': 5.675072054353657, 'sd': 4.675859076172219}, '外資占量%': {'lo': -45.191611544739644, 'hi': 65.11010017344519, 'med': 9.740065730504929, 'mu': 10.603172698977266, 'sd': 22.754791664700853}, '主力占量%': {'lo': -17.43643300135793, 'hi': 21.577442342065684, 'med': 0.11334655709832814, 'mu': 0.7691954069461531, 'sd': 5.2771810132324894}, '投信占量%': {'lo': -14.517717067933976, 'hi': 19.391191121197092, 'med': 0.0, 'mu': 0.62992353822122, 'sd': 4.225156665249263}, '外資5日占量%': {'lo': -35.08391163407903, 'hi': 66.34208276118335, 'med': 6.976002833613743, 'mu': 9.11244525656548, 'sd': 18.46319835087893}, '主力5日占量%': {'lo': -10.497591393665187, 'hi': 18.136030651452543, 'med': 0.19865696698377167, 'mu': 0.9437588462914215, 'sd': 4.191664291248767}, '融資增減占量%': {'lo': -14.01044461084737, 'hi': 13.492759676996577, 'med': -0.26630293582748765, 'mu': -0.45411581683294794, 'sd': 4.210609063135765}, '融資使用率': {'lo': 0.02, 'hi': 48.04779999999993, 'med': 0.755, 'mu': 4.063072018594672, 'sd': 8.760241782233852}, '券資比': {'lo': 0.0, 'hi': 55.75959999999999, 'med': 4.69, 'mu': 9.317015483640263, 'sd': 11.63547728340785}, 'ATR%': {'lo': 0.63, 'hi': 5.61, 'med': 1.75, 'mu': 2.0322313606293583, 'sd': 1.1054058505957696}, '布林寬度': {'lo': 1.7792000000000001, 'hi': 37.22359999999999, 'med': 7.69, 'mu': 9.85070209190059, 'sd': 7.176138601574685}, '爆量Z': {'lo': -1.37, 'hi': 3.8, 'med': 0.22, 'mu': 0.5157464688002861, 'sd': 1.1941328544391208}, 'VWAP乖離': {'lo': -0.9715999999999999, 'hi': 12.892399999999999, 'med': 1.88, 'mu': 2.618532951904166, 'sd': 2.6410129898188988}}, 'weights': {'大盤EMA60乖離': -0.0295, '大盤斜率%/5日': -0.029, '大盤月線乖離': 0.0089, '實體K': 0.0098, '上影線': 0.0261, '紅K': -0.0293, 'K值': -0.0764, '距52週高點': -0.1238, 'logSPT': -0.1511, '量比20': 0.0291, '輕鬆線乖離': 0.0583, '輕鬆線斜率': 0.0563, '季線乖離': 0.0546, '季線斜率': 0.0185, '季線扣抵': 0.0438, '年線乖離': 0.047, '年線斜率': -0.0651, '年線扣抵': -0.0329, '均線多頭': -0.0342, '均線糾結': 0.0663, '外資占量%': -0.0419, '主力占量%': 0.0083, '投信占量%': 0.0202, '外資5日占量%': -0.0602, '主力5日占量%': 0.0337, '融資增減占量%': 0.0043, '融資使用率': 0.217, '券資比': 0.0929, 'ATR%': 0.1268, '布林寬度': 0.088, '爆量Z': 0.0134, 'VWAP乖離': 0.056}, 'intercept': -2.1292692383175282, 'thr_pool_top10': 0.2748377746098649}, 'stage2_d1': {'params': {'win_ret': {'lo': -8.0174, 'hi': 9.934099999999999, 'med': 0.0, 'mu': 0.3532325, 'sd': 3.3372281252315243}, 'win_low': {'lo': -9.3612, 'hi': 2.41, 'med': -1.395, 'mu': -1.6051021428571428, 'sd': 2.103149897130164}, 'path': {'lo': -8.0174, 'hi': 9.934099999999999, 'med': 0.0, 'mu': 0.3532325, 'sd': 3.3372281252315243}, 'rebound': {'lo': 0.0, 'hi': 9.72939999999999, 'med': 1.29, 'mu': 1.9329399999999997, 'sd': 2.0566486719486785}, 's1': {'lo': 0.2773148633037545, 'hi': 0.7099932793759837, 'med': 0.37885599748636, 'mu': 0.40340713407868756, 'sd': 0.10286865890550728}, 'trackB': {'lo': 0.0, 'hi': 1.0, 'med': 0.0, 'mu': 0.4714285714285714, 'sd': 0.4996293029107828}, 'foreign_ratio': {'lo': -29.263765957446807, 'hi': 40.921841514814645, 'med': 1.5496366320331574, 'mu': 3.0112175309264533, 'sd': 12.977765260920776}}, 'weights': {'win_ret': 0.022, 'win_low': 0.0273, 'path': 0.022, 'rebound': 0.0096, 's1': 0.0363, 'trackB': 0.0109, 'foreign_ratio': -0.0063}, 'intercept': -0.2009879550941026, 'thr': {'0.2': 0.4647985010375499, '0.25': 0.46075630896373454, '0.3': 0.45819223859566405}}, 'stage2_d2': {'params': {'win_ret': {'lo': -11.3324, 'hi': 12.712299999999999, 'med': 0.0, 'mu': 0.21535607142857144, 'sd': 4.491282542758775}, 'win_low': {'lo': -13.023200000000001, 'hi': 2.41, 'med': -1.975, 'mu': -2.5981414285714286, 'sd': 2.934638075663185}, 'path': {'lo': -7.901000000000001, 'hi': 9.892499999999993, 'med': -0.1200000000000001, 'mu': -0.13176964285714296, 'sd': 3.132947919306596}, 'rebound': {'lo': 0.0, 'hi': 13.875199999999978, 'med': 1.9250000000000003, 'mu': 2.8127699999999995, 'sd': 2.739414497272006}, 'up_days': {'lo': 0.0, 'hi': 2.0, 'med': 1.0, 'mu': 0.9285714285714286, 'sd': 0.6676030564959078}, 's1': {'lo': 0.2773148633037545, 'hi': 0.7099932793759837, 'med': 0.37885599748636, 'mu': 0.40340713407868756, 'sd': 0.10286865890550728}, 'trackB': {'lo': 0.0, 'hi': 1.0, 'med': 0.0, 'mu': 0.4714285714285714, 'sd': 0.4996293029107828}, 'foreign_ratio': {'lo': -29.263765957446807, 'hi': 40.921841514814645, 'med': 1.5496366320331574, 'mu': 3.0112175309264533, 'sd': 12.977765260920776}}, 'weights': {'win_ret': 0.0236, 'win_low': 0.0356, 'path': 0.0084, 'rebound': 0.0008, 'up_days': 0.0147, 's1': 0.0369, 'trackB': 0.0109, 'foreign_ratio': -0.006}, 'intercept': -0.2009951186661054, 'thr': {'0.2': 0.4644690105483741, '0.25': 0.46156281069440597, '0.3': 0.45849427340177373}}, 'stage2_d3': {'params': {'win_ret': {'lo': -12.7275, 'hi': 15.090499999999999, 'med': -0.41500000000000004, 'mu': 0.08133571428571426, 'sd': 5.1878024169686485}, 'win_low': {'lo': -14.9845, 'hi': 2.270999999999997, 'med': -2.505, 'mu': -3.373394642857143, 'sd': 3.4803915573220983}, 'path': {'lo': -11.3664, 'hi': 12.438099999999986, 'med': -0.5249999999999999, 'mu': -0.29839250000000017, 'sd': 4.361632495484708}, 'rebound': {'lo': 0.0, 'hi': 15.995499999999982, 'med': 2.36, 'mu': 3.431451785714285, 'sd': 3.3535587487344336}, 'up_days': {'lo': 0.0, 'hi': 3.0, 'med': 1.0, 'mu': 1.3857142857142857, 'sd': 0.8054884564429314}, 'ret_d3': {'lo': -8.6541, 'hi': 9.914599999999998, 'med': -0.11999999999999988, 'mu': -0.14972678571428574, 'sd': 3.3954439636414797}, 's1': {'lo': 0.2773148633037545, 'hi': 0.7099932793759837, 'med': 0.37885599748636, 'mu': 0.40340713407868756, 'sd': 0.10286865890550728}, 'trackB': {'lo': 0.0, 'hi': 1.0, 'med': 0.0, 'mu': 0.4714285714285714, 'sd': 0.4996293029107828}, 'foreign_ratio': {'lo': -29.263765957446807, 'hi': 40.921841514814645, 'med': 1.5496366320331574, 'mu': 3.0112175309264533, 'sd': 12.977765260920776}}, 'weights': {'win_ret': 0.0348, 'win_low': 0.0426, 'path': 0.0217, 'rebound': 0.0102, 'up_days': 0.0208, 'ret_d3': 0.0238, 's1': 0.0369, 'trackB': 0.0118, 'foreign_ratio': -0.0058}, 'intercept': -0.20146374825698185, 'thr': {'0.2': 0.47395510978030664, '0.25': 0.46930705330262307, '0.3': 0.46537608282055537}}}


def _score_sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z > -60 else 0.0


def _score_apply(feats, spec):
    """winsorize + 中位數填補 + 標準化 + 加權，spec 為 _SCORE_PARAMS 的一段。"""
    z = spec["intercept"]
    for name, w in spec["weights"].items():
        prm = spec["params"][name]
        v = feats.get(name)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            v = prm["med"]
        v = min(max(float(v), prm["lo"]), prm["hi"])
        z += w * (v - prm["mu"]) / (prm["sd"] or 1.0)
    return _score_sigmoid(z)


def st_score_twostage_f1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """兩段式評分制：點火 -> Tbase 評分候選 -> delay 確認窗評分 -> 進場。"""
    func_name = sys._getframe().f_code.co_name
    try:
        if not check_market_risk(
            market_info, check_market_trend, func_name,
            verbose=verbose, filter_key="taiex_EMA60",
        ):
            return False, {}
        if len(df_single) < 63:
            return False, {}

        def num(row, col):
            v = float(row[col])
            return v

        for d in SCORE_DELAYS:
            tb = df_single.iloc[-(1 + d)]          # Tbase 點火日
            tb_prev = df_single.iloc[-(2 + d)]
            today = df_single.iloc[-1]             # Tentry 進場日

            # --- 基礎版三條件點火 ---
            close_0 = num(tb, "close")
            if not (close_0 > num(tb, "easy_line")):
                continue
            spt_0 = num(tb, "shares_per_trans")
            spt_prev = num(tb_prev, "shares_per_trans")
            spt_prev2 = num(df_single.iloc[-(3 + d)], "shares_per_trans")
            if not (spt_0 > spt_prev > spt_prev2):  # SPT 連續 2 日遞增
                continue
            vol_0_lots = num(tb, "Trading_Volume") / 1000.0
            if vol_0_lots < 500.0:
                continue

            # --- 第一段特徵（Tbase） ---
            vol_ma20_lots = num(tb, "vol_ma20_prior") / 1000.0
            mi = market_info or {}
            feats1 = {
                "大盤EMA60乖離": mi.get("taiex_ema60_bias_pct"),
                "大盤斜率%/5日": mi.get("taiex_EMA60_slope_pct"),
                "大盤月線乖離": mi.get("taiex_ma20_bias_pct"),
                "實體K": num(tb, "body_ratio"),
                "上影線": num(tb, "upper_shadow_ratio"),
                "紅K": num(tb, "is_red_k"),
                "K值": num(tb, "K"),
                "距52週高點": num(tb, "dist_to_52w_high_pct"),
                "logSPT": math.log1p(max(spt_0, 0.0)),
                "量比20": vol_0_lots / vol_ma20_lots if vol_ma20_lots > 0 else None,
                "輕鬆線乖離": num(tb, "easy_line_bias"),
                "輕鬆線斜率": num(tb, "easy_line_slope"),
                "季線乖離": num(tb, "ma60_bias"),
                "季線斜率": num(tb, "ma60_slope"),
                "季線扣抵": num(tb, "ma60_deduct_bias"),
                "年線乖離": num(tb, "ma240_bias"),
                "年線斜率": num(tb, "ma240_slope"),
                "年線扣抵": num(tb, "ma240_deduct_bias"),
                "均線多頭": num(tb, "is_bull_alignment"),
                "均線糾結": num(tb, "ma_tangle_ratio"),
                "外資占量%": num(tb, "Foreign_Investor") / 1000.0 / vol_0_lots * 100,
                "主力占量%": num(tb, "major_net") / 1000.0 / vol_0_lots * 100,
                "投信占量%": num(tb, "Investment_Trust") / 1000.0 / vol_0_lots * 100,
                "外資5日占量%": num(tb, "foreign_5d_shares_sum") / 1000.0 / (vol_ma20_lots * 5) * 100 if vol_ma20_lots > 0 else None,
                "主力5日占量%": num(tb, "major_5d_shares_sum") / 1000.0 / (vol_ma20_lots * 5) * 100 if vol_ma20_lots > 0 else None,
                "融資增減占量%": num(tb, "margin_diff_shares") / vol_0_lots * 100,
                "融資使用率": num(tb, "margin_usage_pct"),
                "券資比": num(tb, "margin_short_ratio"),
                "ATR%": num(tb, "atr14_pct"),
                "布林寬度": num(tb, "bb_bandwidth"),
                "爆量Z": num(tb, "vol_zscore"),
                "VWAP乖離": num(tb, "vwap_bias"),
            }
            if any(v is not None and isinstance(v, float) and math.isnan(v)
                   for k, v in feats1.items() if not k.startswith("大盤")):
                continue  # fail-closed：個股特徵缺值不出訊號
            s1 = _score_apply(feats1, _SCORE_PARAMS["stage1"])
            if s1 < _SCORE_PARAMS["stage1"]["thr_pool_top10"]:
                continue

            # --- 確認窗特徵（Tbase+1 .. Tentry） ---
            win = df_single.iloc[-d:] if d > 0 else df_single.iloc[0:0]
            rets = [(num(r, "close") / close_0 - 1) * 100 for _, r in win.iterrows()]
            lows = [(num(r, "min") / close_0 - 1) * 100 for _, r in win.iterrows()]
            win_ret, win_low = rets[-1], min(lows)
            up_days = float(sum(1 for i, r in enumerate(rets)
                                if r > (rets[i - 1] if i else 0.0)))
            feats2 = {
                "win_ret": win_ret,
                "win_low": win_low,
                "path": win_ret - rets[0],
                "rebound": win_ret - win_low,
                "up_days": up_days,
                "ret_d3": rets[-1] - rets[-2] if d >= 2 else win_ret,
                "s1": s1,
                "trackB": 1.0 if feats1["距52週高點"] <= -15 else 0.0,
                "foreign_ratio": feats1["外資占量%"],
            }
            spec2 = _SCORE_PARAMS[f"stage2_d{d}"]
            s2 = _score_apply(feats2, spec2)
            if s2 < spec2["thr"][SCORE_POOL_Q]:
                continue

            close_buy = num(today, "close")
            stop_loss_price = round(close_buy * 0.90, 2)
            channel = f"Score-TwoStage (T-{d} 評分確認 s1={s1:.3f} s2={s2:.3f})"
            tbase_date = str(tb["date"]) if "date" in df_single.columns else str(tb["日期"])
            today_date = str(today["date"]) if "date" in df_single.columns else str(today["日期"])
            if verbose:
                print(f"🔔 [{func_name}] Tb={tbase_date} -> T={today_date} {channel}")
            info = make_info(
                strategy_name=func_name,
                position="10% (標準倉位)",
                stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 移動硬停損)",
                advice=(f"兩段式評分制通過 ({channel})，{tbase_date} 點火、"
                        f"{today_date} (delay_days={d}) 確認進場。"),
                doc_ref="F1_兩段式評分制_20261227",
                delay_days=d,
                通關軌道=channel,
                **{f"Tbase+{d}觀察期報酬": f"{win_ret:.2f}%"},
            )
            return True, info
        return False, {}
    except (KeyError, ValueError, TypeError, IndexError):
        return False, {}  # fail-closed：欄位缺失或異常不出訊號


# -*- coding: utf-8 -*-
"""
兩段式評分制「共用權重＋分門檻」版 — 貼上片段（2026-12-31）
================================================================
貼上位置：整段複製，貼到 strategy/strategy_score_twostage.py 檔案最下方
  （現行 st_score_twostage_f1 函數之後）。不要貼權重表，本片段共用該檔
  已有的 _SCORE_PARAMS、_score_apply、SCORE_DELAYS、make_info、
  check_market_risk / check_market_trend / DEBUG_VERBOSE。
前提：該檔 SCORE_DELAYS 須為 (2, 3)（分門檻只有 d2/d3 兩組值；
  若 SCORE_DELAYS 含 1，本函數會 KeyError 被攔截回傳無訊號）。
註冊 import 改法（test_qiantang_Strategy.py）：
  原：from strategy.strategy_score_twostage import st_score_twostage_f1
  改：from strategy.strategy_score_twostage import st_score_twostage_f1, st_score_twostage_track_f1
  TEST_QIANTANG_STRATEGY 清單直接加 st_score_twostage_track_f1。
差異：權重共用不變，第二段門檻分軌——A軌（距52週高點>-15%）取池內
  前10%收緊、B軌（<=-15%）取前30%放寬。門檻來源：訓練期2015-2019
  候選池分位數（A軌池296筆、B軌池264筆）。
預期（副本近似樣本外首發）：118->109筆，Cat1 69.5%->73.4%、
  Cat3 16.9%->12.8%。管線對照現行首發132筆 Cat1 60.6%/Cat3 27.3%，
  不成立就退回（刪掉本片段即可）。
"""

# 第二段分軌門檻（訓練期2015-19候選池分位：A前10%、B前30%）
SCORE_THR_TRACK = {
    2: {"A": 0.47287369368409815, "B": 0.46158118615290006},
    3: {"A": 0.48952461643463097, "B": 0.4664237428814924},
}


def st_score_twostage_track_f1(
    df_single: pd.DataFrame,
    profile: dict = None,
    verbose: bool = DEBUG_VERBOSE,
    market_info: dict = None,
) -> tuple[bool, dict]:
    """兩段式評分制：點火 -> Tbase 評分候選 -> delay 確認窗評分 -> 進場。"""
    func_name = sys._getframe().f_code.co_name
    try:
        if not check_market_risk(
            market_info, check_market_trend, func_name,
            verbose=verbose, filter_key="taiex_EMA60",
        ):
            return False, {}
        if len(df_single) < 63:
            return False, {}

        def num(row, col):
            v = float(row[col])
            return v

        for d in SCORE_DELAYS:
          
            if d == 2 and feats1["距52週高點"] <= -15: continue #低軌的delay_days 2直接跳過
              
            tb = df_single.iloc[-(1 + d)]          # Tbase 點火日
            tb_prev = df_single.iloc[-(2 + d)]
            today = df_single.iloc[-1]             # Tentry 進場日

            # --- 基礎版三條件點火 ---
            close_0 = num(tb, "close")
            if not (close_0 > num(tb, "easy_line")):
                continue
            spt_0 = num(tb, "shares_per_trans")
            spt_prev = num(tb_prev, "shares_per_trans")
            spt_prev2 = num(df_single.iloc[-(3 + d)], "shares_per_trans")
            if not (spt_0 > spt_prev > spt_prev2):  # SPT 連續 2 日遞增
                continue
            vol_0_lots = num(tb, "Trading_Volume") / 1000.0
            if vol_0_lots < 500.0:
                continue

            # --- 第一段特徵（Tbase） ---
            vol_ma20_lots = num(tb, "vol_ma20_prior") / 1000.0
            mi = market_info or {}
            feats1 = {
                "大盤EMA60乖離": mi.get("taiex_ema60_bias_pct"),
                "大盤斜率%/5日": mi.get("taiex_EMA60_slope_pct"),
                "大盤月線乖離": mi.get("taiex_ma20_bias_pct"),
                "實體K": num(tb, "body_ratio"),
                "上影線": num(tb, "upper_shadow_ratio"),
                "紅K": num(tb, "is_red_k"),
                "K值": num(tb, "K"),
                "距52週高點": num(tb, "dist_to_52w_high_pct"),
                "logSPT": math.log1p(max(spt_0, 0.0)),
                "量比20": vol_0_lots / vol_ma20_lots if vol_ma20_lots > 0 else None,
                "輕鬆線乖離": num(tb, "easy_line_bias"),
                "輕鬆線斜率": num(tb, "easy_line_slope"),
                "季線乖離": num(tb, "ma60_bias"),
                "季線斜率": num(tb, "ma60_slope"),
                "季線扣抵": num(tb, "ma60_deduct_bias"),
                "年線乖離": num(tb, "ma240_bias"),
                "年線斜率": num(tb, "ma240_slope"),
                "年線扣抵": num(tb, "ma240_deduct_bias"),
                "均線多頭": num(tb, "is_bull_alignment"),
                "均線糾結": num(tb, "ma_tangle_ratio"),
                "外資占量%": num(tb, "Foreign_Investor") / 1000.0 / vol_0_lots * 100,
                "主力占量%": num(tb, "major_net") / 1000.0 / vol_0_lots * 100,
                "投信占量%": num(tb, "Investment_Trust") / 1000.0 / vol_0_lots * 100,
                "外資5日占量%": num(tb, "foreign_5d_shares_sum") / 1000.0 / (vol_ma20_lots * 5) * 100 if vol_ma20_lots > 0 else None,
                "主力5日占量%": num(tb, "major_5d_shares_sum") / 1000.0 / (vol_ma20_lots * 5) * 100 if vol_ma20_lots > 0 else None,
                "融資增減占量%": num(tb, "margin_diff_shares") / vol_0_lots * 100,
                "融資使用率": num(tb, "margin_usage_pct"),
                "券資比": num(tb, "margin_short_ratio"),
                "ATR%": num(tb, "atr14_pct"),
                "布林寬度": num(tb, "bb_bandwidth"),
                "爆量Z": num(tb, "vol_zscore"),
                "VWAP乖離": num(tb, "vwap_bias"),
            }
            if any(v is not None and isinstance(v, float) and math.isnan(v)
                   for k, v in feats1.items() if not k.startswith("大盤")):
                continue  # fail-closed：個股特徵缺值不出訊號
            s1 = _score_apply(feats1, _SCORE_PARAMS["stage1"])
            if s1 < _SCORE_PARAMS["stage1"]["thr_pool_top10"]:
                continue

            # --- 確認窗特徵（Tbase+1 .. Tentry） ---
            win = df_single.iloc[-d:] if d > 0 else df_single.iloc[0:0]
            rets = [(num(r, "close") / close_0 - 1) * 100 for _, r in win.iterrows()]
            lows = [(num(r, "min") / close_0 - 1) * 100 for _, r in win.iterrows()]
            win_ret, win_low = rets[-1], min(lows)
            up_days = float(sum(1 for i, r in enumerate(rets)
                                if r > (rets[i - 1] if i else 0.0)))
            feats2 = {
                "win_ret": win_ret,
                "win_low": win_low,
                "path": win_ret - rets[0],
                "rebound": win_ret - win_low,
                "up_days": up_days,
                "ret_d3": rets[-1] - rets[-2] if d >= 2 else win_ret,
                "s1": s1,
                "trackB": 1.0 if feats1["距52週高點"] <= -15 else 0.0,
                "foreign_ratio": feats1["外資占量%"],
            }
            spec2 = _SCORE_PARAMS[f"stage2_d{d}"]
            s2 = _score_apply(feats2, spec2)
            track = "B" if feats1["距52週高點"] <= -15 else "A"
            if s2 < SCORE_THR_TRACK[d][track]:
                continue

            close_buy = num(today, "close")
            stop_loss_price = round(close_buy * 0.90, 2)
            channel = f"Score-TwoStage-{track}軌 (T-{d} 評分確認 s1={s1:.3f} s2={s2:.3f})"
            tbase_date = str(tb["date"]) if "date" in df_single.columns else str(tb["日期"])
            today_date = str(today["date"]) if "date" in df_single.columns else str(today["日期"])
            if verbose:
                print(f"🔔 [{func_name}] Tb={tbase_date} -> T={today_date} {channel}")
            info = make_info(
                strategy_name=func_name,
                position="10% (標準倉位)",
                stop_loss=f"{stop_loss_price:.2f} 元 (-10.0% 移動硬停損)",
                advice=(f"兩段式評分制通過 ({channel})，{tbase_date} 點火、"
                        f"{today_date} (delay_days={d}) 確認進場。"),
                doc_ref="F1_兩段式評分制分門檻_20261231",
                delay_days=d,
                通關軌道=channel,
                **{f"Tbase+{d}觀察期報酬": f"{win_ret:.2f}%"},
            )
            return True, info
        return False, {}
    except (KeyError, ValueError, TypeError, IndexError):
        return False, {}  # fail-closed：欄位缺失或異常不出訊號
