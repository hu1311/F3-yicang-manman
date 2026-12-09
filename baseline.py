# -*- coding: utf-8 -*-
"""
F3「一舱装满」Baseline —— 先到先得（First-Come-First-Served）贪心基准

思路（与主求解器相同的滚动框架，但分配策略退化为「先到先得」）：
1. 同样按小时滚动，注入货源、确定可见提单。
2. 分配时不做打分优化：对每张提单，按「货源产出时刻先后」顺序，
   取最早产出、且满足子仓/敏感品/时间窗的货源填入，直到配满。
3. 不做改配（先到先得本身即「一旦配出就固定」，符合基准的朴素特性）。

输出：baseline_allocation.csv 与 baseline_indicators.csv，供实验报告对比。
"""

import pandas as pd
import numpy as np
import os
import time
from collections import defaultdict

# ==================== 全局参数 ====================
PROCESSING_TIME = 4    # 处理时间（小时）：与主算法一致，货产出+4h 才能提走
ALLOW_INITIAL_STOCK = True  # 期初库存开关：False 时禁用 10.3 之前产出的货（纯净口径）
T_VISIBLE = 48
EVAL_START = pd.Timestamp("2026-10-03 00:00:00")
EVAL_END   = pd.Timestamp("2026-10-18 00:00:00")
HORIZON_START = pd.Timestamp("2026-10-01 00:00:00")
HORIZON_END   = pd.Timestamp("2026-10-20 23:00:00")

# 时间窗约束：提单在时刻 t 可分配 ⇔ 最早提货时间 <= t <= 需求到站时间。
# Baseline 无前瞻、无预留：货产出后只能配给「当前已开窗」的提单（先到先得），
# 因此货会在库中等待，产生比主算法更高的积压时长。

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "output")


def load_data():
    src = pd.read_csv(os.path.join(DATA, "货源_宽表.csv"))
    bl = pd.read_csv(os.path.join(DATA, "提单.csv"))
    cost = pd.read_csv(os.path.join(DATA, "目的港成本.csv"))
    den = pd.read_csv(os.path.join(DATA, "货源_每日密度.csv"))
    src["产出时刻"] = pd.to_datetime(src["产出小时起点"])
    bl["需求到站时间"] = pd.to_datetime(bl["需求到站时间"])
    bl["最早提货时间"] = pd.to_datetime(bl["最早提货时间"])
    cost_map = dict(zip(cost["目的港"], cost["单kg成本"]))
    den["封箱日期"] = pd.to_datetime(den["封箱日期"]).dt.date
    den_map = {}
    for _, row in den.iterrows():
        den_map[(row["渠道ID"], row["子仓ID"], row["封箱日期"])] = row["密度(kg/m³)"]
    return src, bl, cost_map, den_map


def run_baseline():
    src, bl_df, cost_map, den_map = load_data()

    # 货源单元（先到先得：不维护「剩余体积改配」，直接一次性消耗）
    units = []
    for idx, row in src.iterrows():
        t = row["产出时刻"]
        key = (row["渠道ID"], row["子仓ID"], t.date())
        rho = den_map.get(key, np.nan)
        units.append({
            "id": idx,
            "渠道ID": row["渠道ID"],
            "注入点": row["渠道注入点"],
            "子仓ID": row["子仓ID"],
            "货等级": int(row["货等级"]),
            "产出时刻": t,
            "arrival_time": t,           # 到达仓库时刻
            "体积": float(row["体积"]),
            "剩余体积": float(row["体积"]),
            "密度": rho,
            "已配提单": None,
            "assign_time": None,         # 被分配时刻
            "allocations": [],           # 分段分配明细 [(bill_id, vol, assign_time), ...]
        })

    bills = []
    for idx, row in bl_df.iterrows():
        bills.append({
            "id": idx,
            "提单号": row["提单号"],
            "注入点": row["目的港代码"],
            "计划体积": float(row["计划体积(m³)"]),
            "需求到站": row["需求到站时间"],
            "最早提货": row["最早提货时间"],
            "提单等级": int(row["提单等级"]),
            "是否包机": bool(row["是否包机"]),
            "成本": 0.0 if row["是否包机"] else cost_map.get(row["目的港代码"], 0.0),
            "已配体积": 0.0,
            "子仓": None,
        })

    inject_map = defaultdict(list)
    for u in units:
        inject_map[u["产出时刻"]].append(u)

    time_steps = pd.date_range(HORIZON_START, HORIZON_END, freq="h")
    print(f"Baseline 滚动时间步数: {len(time_steps)}")

    # 可用货源池：按子仓分桶，桶内按产出时刻排序（先到先得）
    pool = defaultdict(list)

    for t in time_steps:
        # 1. 注入当前小时货源（ALLOW_INITIAL_STOCK=False 时，跳过 10.3 之前产出的期初库存）
        for u in inject_map.get(t, []):
            if not ALLOW_INITIAL_STOCK and u["arrival_time"] < EVAL_START:
                continue
            pool[u["子仓ID"]].append(u)

        # 2. 可见提单：时间窗约束（最早提货 <= t <= 需求到站），先到先得
        visible = [b for b in bills
                   if b["已配体积"] < b["计划体积"] - 1e-9
                   and b["最早提货"] <= t <= b["需求到站"]]
        visible.sort(key=lambda b: b["需求到站"])

        for bill in visible:
            if bill["已配体积"] >= bill["计划体积"] - 1e-9:
                continue
            # 确定子仓桶（遵守单子仓硬约束：提单一旦锁定子仓，只在该子仓取货）
            if bill["子仓"] is not None:
                buckets = [pool.get(bill["子仓"], [])]
            else:
                # 首次填货：锁定「先到先得」意义上第一个有可用货的子仓
                # 按子仓内可用货的「最早产出时刻」排序，选最先有货的子仓锁定
                first_w = None
                first_t = None
                for w in pool:
                    if not pool[w]:
                        continue
                    for u in pool[w]:
                        if u["剩余体积"] <= 1e-9:
                            continue
                        if u["产出时刻"] + pd.Timedelta(hours=PROCESSING_TIME) > bill["需求到站"]:
                            continue
                        if u["货等级"] > bill["提单等级"]:
                            continue
                        if first_t is None or u["产出时刻"] < first_t:
                            first_t = u["产出时刻"]
                            first_w = w
                        break  # 该桶内取最早可用货即可，跳出内层
                if first_w is not None:
                    bill["子仓"] = first_w
                    buckets = [pool.get(first_w, [])]
                else:
                    buckets = []

            # 先到先得：只在锁定的单个子仓桶内，按产出时刻先后取货
            for bucket in buckets:
                idx = 0
                while idx < len(bucket):
                    u = bucket[idx]
                    if u["剩余体积"] <= 1e-9:
                        # 耗尽，移除
                        bucket.pop(idx)
                        continue
                    if u["产出时刻"] + pd.Timedelta(hours=PROCESSING_TIME) > bill["需求到站"]:
                        break   # 桶内按注入时间有序，后续更晚，且时间窗不满足
                    if u["货等级"] > bill["提单等级"]:
                        idx += 1
                        continue
                    vol = min(u["剩余体积"], bill["计划体积"] - bill["已配体积"])
                    if vol <= 1e-9:
                        break
                    u["剩余体积"] -= vol
                    u["已配提单"] = bill["id"]
                    u["assign_time"] = t
                    u["allocations"].append((bill["id"], vol, t))
                    bill["已配体积"] += vol
                    if bill["子仓"] is None:
                        bill["子仓"] = u["子仓ID"]
                    if u["剩余体积"] <= 1e-9:
                        bucket.pop(idx)   # 耗尽移除
                    else:
                        idx += 1
                    if bill["已配体积"] >= bill["计划体积"] - 1e-9:
                        break
                if bill["已配体积"] >= bill["计划体积"] - 1e-9:
                    break

    # 输出 allocation（基于分段分配明细）
    alloc_rows = []
    for u in units:
        for (bill_id, vol, _t) in u["allocations"]:
            if vol <= 1e-9:
                continue
            bill = bills[bill_id]
            alloc_rows.append({
                "提单号": bill["提单号"],
                "货源渠道": u["渠道ID"],
                "子仓": u["子仓ID"],
                "产出小时": u["产出时刻"].strftime("%Y-%m-%d %H:%M"),
                "提货时刻": bill["需求到站"].strftime("%Y-%m-%d %H:%M:%S"),
                "配货方数": round(vol, 4),
            })
    alloc_df = pd.DataFrame(alloc_rows)
    alloc_df.to_csv(os.path.join(BASE, "baseline_allocation.csv"),
                    index=False, encoding="utf-8")

    # 指标
    indicators = compute_indicators(units, bills)
    ind_df = pd.DataFrame(indicators)
    ind_df.to_csv(os.path.join(BASE, "baseline_indicators.csv"),
                  index=False, encoding="utf-8-sig")

    return alloc_df, ind_df


def compute_indicators(units, bills):
    eval_bill_ids = {b["id"] for b in bills if EVAL_START <= b["需求到站"] < EVAL_END}
    total_demand = sum(b["计划体积"] for b in bills if b["id"] in eval_bill_ids)

    total_alloc = 0.0
    weighted_wait = 0.0
    total_alloc_vol_all = 0.0
    matched_vol = 0.0
    main_inj_vol = 0.0
    total_cost = 0.0

    for u in units:
        # 遍历分段分配明细
        for (bill_id, vol, atime) in u["allocations"]:
            if vol <= 1e-9:
                continue
            bill = bills[bill_id]
            total_alloc_vol_all += vol
            if u["货等级"] == bill["提单等级"]:
                matched_vol += vol
            if u["注入点"] == bill["注入点"]:
                main_inj_vol += vol
            rho = u["密度"] if not np.isnan(u["密度"]) else 0.0
            total_cost += bill["成本"] * vol * rho
            if bill_id in eval_bill_ids:
                total_alloc += vol
            wait_hours = (atime - u["arrival_time"]).total_seconds() / 3600.0
            weighted_wait += vol * max(0.0, wait_hours)

    fill_rate = total_alloc / total_demand if total_demand > 0 else 0.0
    match_rate = matched_vol / total_alloc_vol_all if total_alloc_vol_all > 0 else 0.0
    inj_rate = main_inj_vol / total_alloc_vol_all if total_alloc_vol_all > 0 else 0.0
    avg_wait = weighted_wait / total_alloc_vol_all if total_alloc_vol_all > 0 else 0.0

    eval_bills = [b for b in bills if b["id"] in eval_bill_ids]
    unfilled_vol = sum(max(0, b["计划体积"] - b["已配体积"]) for b in eval_bills)
    empty_bill_cnt = sum(1 for b in eval_bills if b["已配体积"] <= 1e-9)

    # 单据缺口延误时长
    delay_hours = 0.0
    delayed_bill_cnt = 0
    for b in eval_bills:
        if b["已配体积"] >= b["计划体积"] - 1e-9:
            continue
        if b["需求到站"] < EVAL_END:
            d = (EVAL_END - b["需求到站"]).total_seconds() / 3600.0
            if d > 0:
                delay_hours += d
                delayed_bill_cnt += 1
    avg_delay = delay_hours / delayed_bill_cnt if delayed_bill_cnt > 0 else 0.0

    return [
        {"指标": "配满率", "数值": round(fill_rate, 6), "口径说明": "分配给评估期提单的货体积/评估期提单计划体积"},
        {"指标": "敏感品完全匹配率", "数值": round(match_rate, 6), "口径说明": "等级相同的配货方数/总配出方数"},
        {"指标": "主注入点选择率", "数值": round(inj_rate, 6), "口径说明": "主注入点方数/总配出方数"},
        {"指标": "总成本", "数值": round(total_cost, 2), "口径说明": "Σ(单kg成本*体积*密度)，包机=0"},
        {"指标": "平均积压时长(小时)", "数值": round(avg_wait, 4), "口径说明": "体积加权平均(分配时刻-到达时刻)"},
        {"指标": "单据缺口延误时长(小时)", "数值": round(delay_hours, 2), "口径说明": "评估期末未配满提单的(期末-需求到站)累计"},
        {"指标": "平均单票延误(小时)", "数值": round(avg_delay, 4), "口径说明": "延误时长/延误提单数"},
        {"指标": "未配提单货量", "数值": round(unfilled_vol, 2), "口径说明": "评估期提单未配满体积之和"},
        {"指标": "虚仓提单数量", "数值": empty_bill_cnt, "口径说明": "评估期配出体积为0的提单数"},
    ]


if __name__ == "__main__":
    start = time.time()
    alloc_df, ind_df = run_baseline()
    elapsed = time.time() - start
    print(f"\nBaseline 求解完成，耗时 {elapsed:.2f} 秒")
    print(f"配载明细行数: {len(alloc_df)}")
    print("\nBaseline 最终指标：")
    print(ind_df.to_string(index=False))
