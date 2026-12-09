# -*- coding: utf-8 -*-
"""
F3「一舱装满」配载结果可视化看板

功能：
  1. 顶部大卡片：主算法 vs Baseline 的 配满率 / 主注入点率 / 单据缺口延误时长。
  2. 中间柱状图：8 个子仓的「货源量 vs 配出量」，直观呈现产销地结构性错配。
  3. 底部交互式表格：按港口（目的港）筛选查看 allocation.csv 明细。

运行命令：
    pip install streamlit pandas plotly
    streamlit run dashboard.py

依赖数据文件（与本文件同目录）：
    - indicators.csv / baseline_indicators.csv
    - allocation.csv / baseline_allocation.csv
    - output/提单.csv（用于把提单号映射到目的港，供港口筛选）
    - output/货源_宽表.csv（用于子仓货源量柱状图）
"""

import os
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

BASE = os.path.dirname(os.path.abspath(__file__))


# ==================== 数据加载（带缓存） ====================
@st.cache_data
def load_data():
    ind = pd.read_csv(os.path.join(BASE, "indicators.csv"))
    bind = pd.read_csv(os.path.join(BASE, "baseline_indicators.csv"))
    alloc = pd.read_csv(os.path.join(BASE, "allocation.csv"))
    balloc = pd.read_csv(os.path.join(BASE, "baseline_allocation.csv"))
    bl = pd.read_csv(os.path.join(BASE, "output", "提单.csv"))
    src = pd.read_csv(os.path.join(BASE, "output", "货源_宽表.csv"))

    # 提单号 -> 目的港（注入点）映射
    bl["提单号"] = bl["提单号"].astype(str)
    port_map = dict(zip(bl["提单号"], bl["目的港代码"]))

    for df in (alloc, balloc):
        df["提单号"] = df["提单号"].astype(str)
        df["目的港"] = df["提单号"].map(port_map)
        df["产出时刻"] = pd.to_datetime(df["产出小时"])
        df["提货时刻"] = pd.to_datetime(df["提货时刻"])

    # 指标字典
    def ind_map(df):
        return dict(zip(df["指标"], df["数值"]))

    return ind_map(ind), ind_map(bind), alloc, balloc, src


# ==================== 页面配置 ====================
st.set_page_config(page_title="F3 一舱装满 · 配载看板", layout="wide", page_icon="📦")

st.title("F3「一舱装满」配载结果可视化看板")
st.caption("主算法（严格字典序 + 多源拼载） vs 先到先得 Baseline · 评估期 10.3—10.17")

ind, bind, alloc, balloc, src = load_data()


# ==================== 顶部大卡片对比 ====================
def pct(x):
    return f"{x * 100:.2f}%" if isinstance(x, (int, float)) else "—"


st.header("一、核心指标对比")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "配满率",
        pct(ind.get("配满率")),
        delta=f"Baseline {pct(bind.get('配满率'))}",
    )
with col2:
    st.metric(
        "主注入点选择率",
        pct(ind.get("主注入点选择率")),
        delta=f"Baseline {pct(bind.get('主注入点选择率'))}",
    )
with col3:
    d_main = ind.get("单据缺口延误时长(小时)", 0)
    d_base = bind.get("单据缺口延误时长(小时)", 0)
    st.metric(
        "单据缺口延误时长",
        f"{d_main:.1f} h",
        delta=f"Baseline {d_base:.1f} h",
        delta_color="inverse",  # 延误越少越好，用反向色
    )

st.markdown("---")


# ==================== 中间：子仓货源 vs 需求柱状图 ====================
st.header("二、8 个子仓 · 货源量 vs 配出量（结构性错配）")

src_by_wh = src.groupby("子仓ID")["体积"].sum().reset_index()
src_by_wh.columns = ["子仓", "货源量"]
alloc_by_wh = alloc.groupby("子仓")["配货方数"].sum().reset_index()
alloc_by_wh.columns = ["子仓", "配出量"]

wh_df = src_by_wh.merge(alloc_by_wh, on="子仓", how="outer").fillna(0)
wh_df["子仓"] = wh_df["子仓"].astype(str)
wh_df = wh_df.sort_values("货源量", ascending=False)

fig = go.Figure()
fig.add_trace(go.Bar(
    x=wh_df["子仓"], y=wh_df["货源量"], name="货源量(m³)",
    marker_color="#1f77b4",
))
fig.add_trace(go.Bar(
    x=wh_df["子仓"], y=wh_df["配出量"], name="配出量(m³)",
    marker_color="#ff7f0e",
))
fig.update_layout(
    barmode="group",
    xaxis_title="子仓 ID",
    yaxis_title="体积 (m³)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=20, r=20, t=30, b=20),
    height=420,
)
st.plotly_chart(fig, use_container_width=True)

# 错配说明
gap = wh_df["货源量"] - wh_df["配出量"]
st.caption(
    f"货源量与配出量差异：最小 {gap.min():.1f} m³，最大 {gap.max():.1f} m³。"
    "子仓间货源分布不均，需跨子仓多源拼载才能填满提单。"
)

st.markdown("---")


# ==================== 底部：按港口筛选的交互式表格 ====================
st.header("三、配载明细（按港口筛选）")

# 数据源选择
data_src = st.radio("选择数据集", ["主算法 allocation", "Baseline allocation"], horizontal=True)
df = alloc if data_src.startswith("主算法") else balloc

# 港口筛选
ports = sorted(df["目的港"].dropna().unique())
selected_ports = st.multiselect("筛选目的港（可多选）", ports, default=ports[:3])

# 体积阈值滑块
min_vol = st.slider("最小配货方数过滤", 0.0, float(df["配货方数"].max()), 0.0, step=0.5)

filtered = df[
    (df["目的港"].isin(selected_ports)) & (df["配货方数"] >= min_vol)
].copy()

st.write(f"共 **{len(filtered):,}** 条记录，配货方数合计 **{filtered['配货方数'].sum():,.2f} m³**")

st.dataframe(
    filtered[["提单号", "目的港", "子仓", "货源渠道", "产出小时", "提货时刻", "配货方数"]]
    .sort_values("提单号")
    .reset_index(drop=True),
    use_container_width=True,
    height=480,
)

# 下载按钮
csv = filtered.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "下载当前筛选结果 CSV",
    data=csv,
    file_name="filtered_allocation.csv",
    mime="text/csv",
)

st.markdown("---")
st.caption(
    "数据口径：评估期 10.3—10.17；配满率分子=配给评估期提单的货体积，"
    "分母=评估期提单计划体积；主注入点率=同港方数/总配出方数。"
)
