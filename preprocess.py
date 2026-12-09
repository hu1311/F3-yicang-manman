# -*- coding: utf-8 -*-
"""
F3「一舱装满」数据预处理脚本
将两个原始 Excel 清洗为标准化、可直接用于建模的干净数据，输出 CSV。

输出文件（均在 output/ 目录）：
  - 货源_宽表.csv        : 渠道x子仓x小时 长表（只保留非零体积格）
  - 货源_渠道子仓.csv    : 每个「渠道x子仓」的元信息（注入点、子仓、敏感品等级、总货量）
  - 货源_每日密度.csv    : 渠道x子仓x日期 的密度（用于算成本）
  - 提单.csv             : 清洗后的提单明细（含兜底后的需求到站、等级、注入点）
  - 目的港成本.csv       : 目的港单kg成本
"""
import pandas as pd
import numpy as np
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

# ---------- 敏感品等级映射 ----------
LEVEL_MAP = {"锂电产品": 4, "干电产品": 3, "敏感普货": 2, "无": 1, "无（普货）": 1}
LEVEL_NAME = {4: "锂电", 3: "干电", 2: "敏感普货", 1: "无/普货"}

def top_level(s):
    """多个敏感品层级取最高等级"""
    if pd.isna(s):
        return 1
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return max(LEVEL_MAP.get(p, 1) for p in parts)

# ============================================================
# 一、货源：每小时体积宽表 -> 长表（只保留非零格）
# ============================================================
print("[1/5] 处理货源宽表...")
src = pd.read_excel(os.path.join(DATA, "中东大箱体积_渠道子仓_每小时_1001-1020.xlsx"),
                    sheet_name="每小时体积_宽表")
hcols = [c for c in src.columns if c.startswith("2026-10")]
assert len(hcols) == 480, f"小时列数异常: {len(hcols)}"

# 渠道x子仓 元信息
meta = src[["渠道ID", "渠道注入点", "子仓ID", "敏感品", "合计体积"]].copy()
meta["货等级"] = meta["敏感品"].apply(top_level)
meta["货等级名"] = meta["货等级"].map(LEVEL_NAME)

# 宽表 -> 长表（melt），只保留体积>0 的格
long = src.melt(id_vars=["渠道ID", "渠道注入点", "子仓ID", "敏感品"],
                value_vars=hcols, var_name="产出小时区间", value_name="体积")
long = long[long["体积"] > 0].copy()
# 产出小时区间 "2026-10-01 00:00-01:00" -> 产出小时起点 + 终点
long["产出小时起点"] = long["产出小时区间"].str[:16]
long["产出小时终点"] = long["产出小时区间"].str[17:33]
long = long[["渠道ID", "渠道注入点", "子仓ID", "敏感品",
             "产出小时起点", "产出小时终点", "体积"]].copy()
long["货等级"] = long["敏感品"].apply(top_level)

long.to_csv(os.path.join(OUT, "货源_宽表.csv"), index=False, encoding="utf-8-sig")
meta.to_csv(os.path.join(OUT, "货源_渠道子仓.csv"), index=False, encoding="utf-8-sig")
print(f"    货源长表: {len(long)} 条非零货源格；渠道x子仓: {len(meta)}")

# ============================================================
# 二、货源：每天体积重量密度
# ============================================================
print("[2/5] 处理密度表...")
den = pd.read_excel(os.path.join(DATA, "中东大箱体积_渠道子仓_每小时_1001-1020.xlsx"),
                    sheet_name="每天体积重量密度")
den["货等级"] = den["敏感品"].apply(top_level)
den.to_csv(os.path.join(OUT, "货源_每日密度.csv"), index=False, encoding="utf-8-sig")
print(f"    密度表: {len(den)} 行")

# ============================================================
# 三、提单明细清洗
# ============================================================
print("[3/5] 处理提单明细...")
bl = pd.read_excel(os.path.join(DATA, "提单_1001-1020提交.xlsx"), sheet_name="提单明细")

# 时间标准化
bl["提交时间"] = pd.to_datetime(bl["提交时间"])
bl["计划起飞时间"] = pd.to_datetime(bl["计划起飞时间"])
bl["计划到达时间"] = pd.to_datetime(bl["计划到达时间"])
bl["需求到站时间_raw"] = pd.to_datetime(bl["需求到站时间"])
bl["最早提货时间"] = pd.to_datetime(bl["最早提货时间"])

# 异常提单兜底：最早提货时间 > 需求到站时间 -> 需求到站 = 最早提货 + 24h
abn_mask = bl["最早提货时间"] > bl["需求到站时间_raw"]
bl["时间异常"] = abn_mask
bl["需求到站时间"] = bl["需求到站时间_raw"]
bl.loc[abn_mask, "需求到站时间"] = bl.loc[abn_mask, "最早提货时间"] + pd.Timedelta(hours=24)

# 敏感品等级
bl["提单等级"] = bl["舱位可走敏感品类型"].apply(top_level)
bl["提单等级名"] = bl["提单等级"].map(LEVEL_NAME)

# 注入点 = 目的港代码
bl["注入点"] = bl["目的港代码"]

# 计费类型：包机成本为0
bl["是否包机"] = (bl["计费类型"] == "包机")

print(f"    提单 {len(bl)} 张，异常时间 {abn_mask.sum()} 张已兜底")

# ============================================================
# 四、目的港成本
# ============================================================
print("[4/5] 处理成本表...")
cost = pd.read_excel(os.path.join(DATA, "提单_1001-1020提交.xlsx"), sheet_name="目的港单kg成本")
cost.columns = ["目的港", "单kg成本"]
cost.to_csv(os.path.join(OUT, "目的港成本.csv"), index=False, encoding="utf-8-sig")
print(f"    成本: {len(cost)} 个目的港")

# ============================================================
# 五、保存清洗后的提单
# ============================================================
cols_keep = ["提单号", "提交时间", "航班路由", "目的港代码", "注入点",
             "计划体积(m³)", "计划起飞时间", "计划到达时间",
             "需求到站时间_raw", "最早提货时间", "需求到站时间", "时间异常",
             "计费类型", "是否包机", "舱位可走敏感品类型", "提单等级", "提单等级名"]
bl[cols_keep].to_csv(os.path.join(OUT, "提单.csv"), index=False, encoding="utf-8-sig")
print("[5/5] 完成，输出目录:", OUT)

# ---------- 汇总统计 ----------
print("\n========== 预处理结果汇总 ==========")
print(f"货源非零格: {len(long)}  (渠道x子仓 {len(meta)} x 小时)")
print(f"货源总量: {meta['合计体积'].sum():.2f} m³")
print(f"提单总数: {len(bl)}，异常时间 {abn_mask.sum()} 张")
print(f"提单需求总量: {bl['计划体积(m³)'].sum():.2f} m³")
print(f"评估期(10.3-10.17)货源: {long[(long['产出小时起点']>='2026-10-03') & (long['产出小时起点']<'2026-10-18')]['体积'].sum():.2f} m³")
