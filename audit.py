# -*- coding: utf-8 -*-
"""
F3「一舱装满」硬约束审计 —— 对 allocation.csv 逐条核对 5 项硬约束。

【来源依据】赛题.md + 补充说明.md
  硬约束清单（赛题.md 第 3 行）：
    1. 货源体积守恒（每份货至多配一次，总量不超原始体积）
    2. 配给一张提单的货不超过其计划体积
    3. 一张提单只提一个子仓的货
    4. 敏感品等级兼容（货等级 <= 提单等级）
    5. 提货时间窗（货产出后须赶得上最晚提货时间）

【评审要求】赛题.md 第 60 行（求解实现与约束审计 30%）：
  方案须能由评委按硬约束逐条核对，无体积守恒、敏感品和时间窗冲突；
  配货明细需给出字段：提单号、货源渠道、子仓、产出小时、提货时刻、配货方数。

【本脚本】只读 allocation.csv + 原始数据，不修改任何求解结果。
  输出：每条约束的违规数 + 明细样例，供评委复现。

用法：python audit.py [allocation.csv 路径]
默认审计 allocation.csv（含期初库存口径）。
"""
import sys
import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "output")

# 处理时间（小时）：货产出后需分拣装车，须满足 产出+处理 <= 需求到站
PROCESSING_TIME = 4

def load():
    src = pd.read_csv(os.path.join(DATA, "货源_宽表.csv"))
    bl = pd.read_csv(os.path.join(DATA, "提单.csv"))
    src["产出时刻"] = pd.to_datetime(src["产出小时起点"])
    bl["需求到站时间"] = pd.to_datetime(bl["需求到站时间"])
    return src, bl

def main():
    alloc_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "allocation.csv")
    print("=" * 70)
    print(f"硬约束审计：{os.path.basename(alloc_path)}")
    print("=" * 70)

    src, bl = load()
    alloc = pd.read_csv(alloc_path)
    alloc["产出小时"] = pd.to_datetime(alloc["产出小时"])
    alloc["提货时刻"] = pd.to_datetime(alloc["提货时刻"])

    # 预构建查找表
    # 货源单元唯一键 = (渠道ID, 子仓ID, 产出小时)
    src_key = src.set_index(["渠道ID", "子仓ID", "产出时刻"])
    # 提单键
    bl_idx = bl.set_index("提单号")

    # 关联货等级、注入点
    alloc = alloc.merge(
        src[["渠道ID", "子仓ID", "产出时刻", "体积", "货等级", "渠道注入点"]],
        left_on=["货源渠道", "子仓", "产出小时"],
        right_on=["渠道ID", "子仓ID", "产出时刻"],
        how="left", suffixes=("", "_src"))

    # 关联提单等级、需求到站、计划体积、注入点
    alloc = alloc.merge(
        bl[["提单号", "提单等级", "需求到站时间", "计划体积(m³)", "注入点"]],
        on="提单号", how="left", suffixes=("", "_bl"))

    total_rows = len(alloc)
    print(f"配载明细行数: {total_rows}")
    print(f"总配出方数: {alloc['配货方数'].sum():.2f} m³")
    print()

    violations_found = False

    # ============================================================
    # 约束 1：货源体积守恒（每个货源单元配出总量 <= 原始体积）
    # ============================================================
    print("-" * 70)
    print("【约束 1】货源体积守恒（每份货至多配一次）")
    g = alloc.groupby(["货源渠道", "子仓", "产出小时"], as_index=False).agg(
        配出=("配货方数", "sum"), 原始=("体积", "first"))
    g["超配"] = g["配出"] - g["原始"]
    v1 = g[g["超配"] > 1e-6]
    if len(v1) > 0:
        violations_found = True
        print(f"  ❌ 违规单元: {len(v1)} 个，超额合计 {v1['超配'].sum():.2f} m³")
        print(v1.head(10).to_string(index=False))
    else:
        print(f"  ✅ 无违规（{len(g)} 个货源单元均未超原始体积）")

    # ============================================================
    # 约束 2：提单体积上限（每张提单配出 <= 计划体积）
    # ============================================================
    print("-" * 70)
    print("【约束 2】提单体积上限（不超配）")
    gb = alloc.groupby("提单号", as_index=False).agg(
        配出=("配货方数", "sum"), 计划=("计划体积(m³)", "first"))
    gb["超配"] = gb["配出"] - gb["计划"]
    v2 = gb[gb["超配"] > 1e-6]
    if len(v2) > 0:
        violations_found = True
        print(f"  ❌ 超配提单: {len(v2)} 张，超额合计 {v2['超配'].sum():.2f} m³")
        print(v2.head(10).to_string(index=False))
    else:
        print(f"  ✅ 无违规（{len(gb)} 张提单均未超计划体积）")
        print(f"     配满提单数: {(gb['配出'] >= gb['计划'] - 1e-6).sum()} / {len(gb)}")

    # ============================================================
    # 约束 3：单子仓约束（每张提单只提一个子仓）
    # ============================================================
    print("-" * 70)
    print("【约束 3】单子仓约束（一张提单只提一个子仓）")
    sub_per_bill = alloc.groupby("提单号")["子仓"].nunique()
    v3 = sub_per_bill[sub_per_bill > 1]
    if len(v3) > 0:
        violations_found = True
        print(f"  ❌ 违反单子仓的提单: {len(v3)} 张")
        for bid, cnt in v3.head(10).items():
            whs = sorted(alloc[alloc["提单号"] == bid]["子仓"].unique())
            print(f"     提单 {bid}: 涉及 {cnt} 个子仓 {whs}")
    else:
        print(f"  ✅ 无违规（{len(sub_per_bill)} 张提单均来自单子仓）")

    # ============================================================
    # 约束 4：敏感品等级兼容（货等级 <= 提单等级）
    # ============================================================
    print("-" * 70)
    print("【约束 4】敏感品等级兼容（货等级 <= 提单等级）")
    bad = alloc[alloc["货等级"] > alloc["提单等级"]]
    if len(bad) > 0:
        violations_found = True
        print(f"  ❌ 等级冲突记录: {len(bad)} 条（货等级高于提单等级）")
        print(bad[["提单号", "货源渠道", "货等级", "提单等级", "配货方数"]].head(10).to_string(index=False))
    else:
        print(f"  ✅ 无违规（全部 {total_rows} 条配载均满足 货等级 <= 提单等级）")
        # 完全匹配统计
        match = alloc[alloc["货等级"] == alloc["提单等级"]]["配货方数"].sum()
        total = alloc["配货方数"].sum()
        print(f"     完全匹配率（同等级方数/总方数）: {match/total*100:.2f}%")

    # ============================================================
    # 约束 5：提货时间窗（产出 + 处理时间 <= 需求到站）
    # ============================================================
    print("-" * 70)
    print(f"【约束 5】提货时间窗（产出小时 + {PROCESSING_TIME}h 处理 <= 需求到站）")
    alloc["ready"] = alloc["产出小时"] + pd.Timedelta(hours=PROCESSING_TIME)
    bad_tw = alloc[alloc["ready"] > alloc["需求到站时间"]]
    if len(bad_tw) > 0:
        violations_found = True
        print(f"  ❌ 时间窗冲突记录: {len(bad_tw)} 条（货产出后来不及处理装车）")
        print(bad_tw[["提单号", "货源渠道", "产出小时", "需求到站时间", "配货方数"]].head(10).to_string(index=False))
    else:
        print(f"  ✅ 无违规（全部 {total_rows} 条配载均满足时间窗）")

    # ============================================================
    # 附加：提货时刻 <= 需求到站（业务语义核对）
    # ============================================================
    print("-" * 70)
    print("【附加】提货时刻 <= 需求到站（提货不晚于到站）")
    bad_pick = alloc[alloc["提货时刻"] > alloc["需求到站时间"]]
    if len(bad_pick) > 0:
        print(f"  ⚠️ 提货时刻晚于需求到站: {len(bad_pick)} 条")
    else:
        print(f"  ✅ 无违规")

    print()
    print("=" * 70)
    if violations_found:
        print("审计结论：存在硬约束违规 ❌")
    else:
        print("审计结论：5 项硬约束全部通过 ✅")
    print("=" * 70)


if __name__ == "__main__":
    main()
