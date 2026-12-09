# -*- coding: utf-8 -*-
"""
F3「一舱装满」HYBRID 实验版（极限探索，隔离脚本，绝不影响 solver.py 稳定版）

在 solver.py 的「滚动贪心 + 局部搜索」基础上，追加一个【MIP 重优化】阶段：
  1. 正常跑完 solver.py 的全部滚动贪心分配与全局局部搜索；
  2. 筛选「完全匹配率低」的提单（匹配率 < 100% 且评估期内）；
  3. 用 ortools MIP 建模：决策变量 x[bill, 子仓] ∈ {0,1}，
     目标 = 最大化这些提单的完全匹配体积（并守护配满率不下降）；
     约束 = 单子仓硬约束 + 子仓容量（避免超订）+ 等级/时间窗可配。
  4. 用 MIP 算出的子仓分配替换原结果，重新分层填货；
  5. 对比最终指标（配满率/完全匹配率/主注入点率）与耗时增量。

【守护机制（用户硬性要求）】
  - 总耗时 > 5 分钟 → 立刻放弃 MIP 结果，回退到 solver.py 原结果；
  - MIP 后配满率下降（哪怕一点点）→ 立刻放弃 MIP 结果，回退。
  回退 = 保留滚动贪心 + 局部搜索的原结果（即 solver.py 稳定版结果）。


【设计要点（贴合赛题《多目标与可解释》）】
1. 绝对字典序打分（级差严格，不允许交叉污染）：
      配满率（第一优先）：W_VOL = 1000000  —— 绝对主导，为此可跨区调拨、不空舱。
      敏感品完全匹配（第二优先）：W_MATCH = 10000（等级相同）；
          兼容但等级有差异只给 W_COMPAT = 1000 —— 优先把同等级货塞给提单。
      主注入点选择（第三优先）：W_INJ = 100 —— 同港货奖励。
      紧迫度/时效（第四优先）：W_DEADLINE = 10 —— 越近截止微加分。
   （成本 W_COST = 0，仅作指标统计，赛题成本优先级最低。）

2. 多源拼载（多子仓拆单拼货）：
   废除「单子仓锁定」。每张提单两步填货：
      阶段一（同港优先）：遍历【主注入点=目的港】的可用货源池，能塞多少塞多少，
          塞满即结束。
      阶段二（异地补齐）：仍有体积缺口时，跨越子仓限制，遍历【所有子仓】的剩余货源
          池找货（异地货主注入点得分为 0 / 负分），直到填满或彻底无货。

3. 未配满诊断（原因链条，写死判断逻辑）：
      - 池中货全部因 g_i > g_b（货源等级高于提单等级）无法匹配 -> 「敏感品类型不符」；
      - 子仓有货但 arrival_time + 处理时间 > 需求到站时间 -> 「赶不上需求到站时间」；
      - 遍历所有子仓均无货 -> 「全盘货源不足」。

【防超时】阶段二只遍历「活跃且未分配」的货源桶（剩余体积>0 的单元），
  不做全量 6.5 万货源的全排列搜索。

时间窗硬约束：提单在时刻 t 可分配 ⇔ 最早提货时间 <= t <= 需求到站时间。
货产出后进库存（arrival_time），必须等进入时间窗才能配，产生真实积压。
"""

import pandas as pd
import numpy as np
import os
import time
from collections import defaultdict

# ==================== 全局参数 ====================
PROCESSING_TIME = 4    # 处理时间（小时）：货产出后需分拣/装车，须满足
                       # 「产出时刻 + PROCESSING_TIME <= 提单需求到站时间」才能配载。
                       # 业务口径：货到仓后 4 小时内完成分拣装车，方可被提单提走。
ALLOW_INITIAL_STOCK = True  # 期初库存开关：
                       #   True  = 允许 10.3 之前产出的期初库存参与配载（含期初库存口径）。
                       #   False = 禁用 10.3 之前产出的期初库存（纯净口径，仅当期新产出货源）。
                       # 双口径对照：True 对应「含期初库存」，False 对应「仅当期货源」。
T_VISIBLE = 48         # 可见范围（小时）
EVAL_START = pd.Timestamp("2026-10-03 00:00:00")
EVAL_END   = pd.Timestamp("2026-10-18 00:00:00")
HORIZON_START = pd.Timestamp("2026-10-01 00:00:00")
HORIZON_END   = pd.Timestamp("2026-10-20 23:00:00")

# ==================== 严格字典序权重（级差严格，绝对字典序） ====================
W_VOL     = 1000000.0  # 第一优先：填满体积，绝对主导（可跨区调拨、不空舱）
W_MATCH   = 10000.0    # 第二优先：敏感品「完全匹配」（货等级==提单等级）奖励
W_COMPAT  = 1000.0     # 兼容但等级有差异：只给 1000（弱于完全匹配 10 倍）
W_INJ     = 100.0      # 第三优先：主注入点（同港）奖励
W_DEADLINE = 10.0      # 第四优先：紧迫度/时效（越近截止微加分）
W_COST    = 0.0        # 成本权重（赛题成本优先级最低，不参与打分，仅作指标统计）
EPS = 1e-3             # 紧迫度分母防零

# ==================== 局部搜索（Local Search）参数 ====================
MAX_SWAP = 40          # 单个局部搜索轮次最多尝试的 Swap 次数（防超时，绝不全量遍历）
MAX_MOVE = 30          # 单个局部搜索轮次最多尝试的 Move 次数
LS_MIN_DEADLINE = 24   # 距截止 > 24h 的提单才允许 Swap/Move（锁死临近截止的提单，保证稳定）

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


def build_units(src, den_map):
    """构造货源单元列表，并建立「产出时刻 -> 单元列表」的注入索引。"""
    units = []
    inject = defaultdict(list)
    for idx, row in src.iterrows():
        t = row["产出时刻"]
        key = (row["渠道ID"], row["子仓ID"], t.date())
        rho = den_map.get(key, np.nan)
        u = {
            "id": idx,
            "渠道ID": row["渠道ID"],
            "注入点": row["渠道注入点"],
            "子仓ID": row["子仓ID"],
            "货等级": int(row["货等级"]),
            "产出时刻": t,                 # 货到达仓库时刻（= 产出小时起点）
            "arrival_time": t,             # arrival_time 属性（同产出时刻）
            "体积": float(row["体积"]),
            "剩余体积": float(row["体积"]),
            "密度": rho,
            "已配提单": None,
            "assign_time": None,           # 被分配时刻（用于计算积压时长）
            "allocations": [],             # 分段分配明细 [(bill_id, vol, assign_time), ...]
        }
        units.append(u)
        inject[t].append(u)
    return units, inject


def build_bills(bl, cost_map):
    bills = []
    for idx, row in bl.iterrows():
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
            "子仓": None,                  # 锁定的子仓（单提单单子仓硬约束）
            "占用单元": [],               # 记录占用该提单的货源单元
            "诊断原因": "",               # 未配满时的原因链条
        })
    return bills


def unit_score(u, bill, t=None):
    """货源 u 配给提单 bill 的边际打分（严格字典序）。

    权重级差：
        W_VOL(1e6) >> W_MATCH(1e4) >> W_COMPAT(1e3) >> W_INJ(1e2) >> W_DEADLINE(10)
    因此：
        体积主导一切（任何情况下优先多装体积）；
        同为「能装下剩余体积」的货之间，优先「等级完全匹配」；
        其次「兼容但等级有差异」；
        再次「同港（主注入点）」；
        最后按紧迫度微调。
    """
    remain = bill["计划体积"] - bill["已配体积"]
    if remain <= 1e-9:
        return -1e18
    vol = min(u["剩余体积"], remain)
    if vol <= 1e-9:
        return -1e18

    s = W_VOL * vol

    # 第二优先：敏感品完全匹配 vs 兼容
    if u["货等级"] == bill["提单等级"]:
        s += W_MATCH * vol          # 完全匹配（同等级）
    elif u["货等级"] < bill["提单等级"]:
        # 兼容但等级有差异：得分按「等级差」递增（gap 越大越优先被兼容）。
        # 语义：等级差越大（越低等级），该货越不可能被「同等级提单」完全匹配，
        # 因此应优先被高等级提单兼容掉；而「gap 小」的货（如等级3货之于等级4提单）
        # 更应保留给「等级3提单」做完全匹配。这样能保护完全匹配率。
        gap = bill["提单等级"] - u["货等级"]
        s += (W_COMPAT + gap * 10.0) * vol
    # 货等级 > 提单等级：不可配，此函数不应被调用（调用方已过滤）

    # 第三优先：主注入点（同港）奖励
    if u["注入点"] == bill["注入点"]:
        s += W_INJ * vol
    # 异地货：得分为 0（不加不减，自然劣于同港货）

    # 第四优先：紧迫度/时效（越近截止，微加分）
    if t is not None:
        remain_h = (bill["需求到站"] - t).total_seconds() / 3600.0
        urgency = 1.0 / (remain_h + EPS)
        s += W_DEADLINE * urgency * vol

    # 成本不参与打分（W_COST=0）
    rho = u["密度"] if not np.isnan(u["密度"]) else 0.0
    s -= W_COST * bill["成本"] * vol * rho
    return s


def assign(u, bill, t):
    """执行分配，并记录分配时刻 assign_time 与分段明细（用于积压时长与配载输出）。"""
    remain = bill["计划体积"] - bill["已配体积"]
    if remain <= 1e-9:
        return 0.0
    vol = min(u["剩余体积"], remain)
    if vol <= 1e-9:
        return 0.0
    u["剩余体积"] -= vol
    u["已配提单"] = bill["id"]
    u["assign_time"] = t          # 记录分配时刻
    u["allocations"].append((bill["id"], vol, t))   # 记录分段分配
    bill["已配体积"] += vol
    if bill["子仓"] is None:
        bill["子仓"] = u["子仓ID"]   # 首次分配即锁定子仓（单子仓硬约束）
    if u not in bill["占用单元"]:
        bill["占用单元"].append(u)
    return vol


def print_port_gap(src, bl_df):
    """打印各港口「货源量 vs 需求量」缺口，展示产销地结构性错配。"""
    supply_by_port = src.groupby("渠道注入点")["体积"].sum()
    demand_by_port = bl_df.groupby("目的港代码")["计划体积(m³)"].sum()
    all_ports = sorted(set(supply_by_port.index) | set(demand_by_port.index))
    print("\n" + "=" * 60)
    print("各港口 货源量 vs 需求量 缺口（产销地结构性错配）")
    print("=" * 60)
    print(f"{'港口':<8}{'货源量(m³)':>14}{'需求量(m³)':>14}{'缺口(m³)':>14}")
    for p in all_ports:
        s = supply_by_port.get(p, 0.0)
        d = demand_by_port.get(p, 0.0)
        gap = s - d
        print(f"{p:<8}{s:>14.2f}{d:>14.2f}{gap:>14.2f}")
    print("=" * 60)
    print("缺口>0 = 货源过剩需溢出到备选注入点；缺口<0 = 需求缺口需异地货源填补\n")


def run_solver():
    src, bl_df, cost_map, den_map = load_data()
    units, inject = build_units(src, den_map)
    bills = build_bills(bl_df, cost_map)

    # 打印港口缺口
    print_port_gap(src, bl_df)

    time_steps = pd.date_range(HORIZON_START, HORIZON_END, freq="h")
    print(f"滚动时间步数: {len(time_steps)}, 货源单元: {len(units)}, 提单: {len(bills)}")

    # 可用货源池：按子仓分桶的未分配货源（只保留剩余体积>0 的单元）
    pool = defaultdict(list)   # 子仓ID -> [unit]
    # 子仓负载：每个子仓已被「未配满提单」锁定的缺口总和（用于负载均衡，避免挤同一子仓）
    wh_load = defaultdict(float)   # 子仓ID -> 已锁定但未配满的缺口体积

    def _bill_open(b, tt):
        """时间窗约束：提单 b 在时刻 tt 是否已开窗（最早提货 <= tt <= 需求到站）。"""
        return b["最早提货"] <= tt <= b["需求到站"]

    def _deadline(b, tt):
        """提单剩余时间（小时）：需求到站 - 当前时刻。越小越紧迫。"""
        return (b["需求到站"] - tt).total_seconds() / 3600.0

    def _usable(u, bill):
        """货源 u 是否可用于填 bill：剩余体积>0、产出+处理时间不晚于需求到站、等级不高于提单等级。

        ⚠️ 期末禁配硬闸门（死逻辑，杜绝时间穿越）：
        货源产出时间 + PROCESSING_TIME 若晚于提单需求到站时间（最晚提货时间），
        意味着「货产出后来不及完成分拣装车」，属于物理不可行，强制跳过。
        期初库存（10.1-10.2 产出）允许使用：货先到仓、单后到站，符合真实业务流。

        ⚠️ 物理不可行标注：产出时刻与需求到站时间差 < 2 小时的分配，即使通过了
        PROCESSING_TIME 检查，也属于极限卡点，应在诊断中被标注为「物理不可行」。
        """
        if u["剩余体积"] <= 1e-9:
            return False
        # ===== 期初库存开关：ALLOW_INITIAL_STOCK=False 时，禁用 10.3 之前产出的货 =====
        if not ALLOW_INITIAL_STOCK and u["arrival_time"] < EVAL_START:
            return False
        # ===== 期末禁配硬闸门 + 处理时间约束 =====
        # 产出时刻 + 处理时间 > 需求到站时间 => 物理不可行，强制跳过
        ready_time = u["arrival_time"] + pd.Timedelta(hours=PROCESSING_TIME)
        if ready_time > bill["需求到站"]:
            return False
        # ===== 敏感品等级兼容：货等级不得高于提单等级（高等级提单可装低等级货） =====
        if u["货等级"] > bill["提单等级"]:
            return False
        return True

    def _scan_best(bucket, bill, t, prefer_inj, prefer_match, only_match=False):
        """在一个桶内扫描最优货源（严格字典序打分）。

        prefer_inj   ：True 时只选主注入点（同港）货（阶段一）。
        prefer_match ：True 时优先选「等级完全匹配」的货（第二优先）。
        only_match   ：True 时【只】选「等级完全匹配」的货（严格分层填货的第一层）。
        扫描返回 (best_unit, best_score)。
        """
        best_u = None
        best_s = -1e18
        for u in bucket:
            if not _usable(u, bill):
                continue
            if prefer_inj and u["注入点"] != bill["注入点"]:
                continue
            if only_match and u["货等级"] != bill["提单等级"]:
                continue   # 严格分层：第一层只填完全匹配货
            s = unit_score(u, bill, t)
            if s > best_s:
                best_s = s
                best_u = u
        return best_u, best_s

    def _pick_sub_wh(bill, t):
        """为未锁定子仓的提单选定子仓（只调用一次，之后永久锁定，遵守单子仓硬约束）。

        【目标优先级（严格贴合赛题）】：配满率 > 完全匹配率 > 主注入点率 > ...

        锁定策略（严格字典序，与 unit_score 权重级差一致）：
          对每个子仓统计三类可用货量（均须「等级可配 + 时间可配」）：
            match_avail = 「完全匹配（同等级）」货量   —— 第二优先
            inj_avail   = 「同港（主注入点）」货量    —— 第三优先
            tot_avail   = 全部可用货量               —— 第一优先（配满）
          按字典序择优：先比「总货量能否填满」，再比「完全匹配货量」，最后比「同港货量」。
        避免「货量最大」导致大量提单挤同一子仓。
        """
        need = bill["计划体积"] - bill["已配体积"]

        # 逐子仓收集可用货量（按三个优先级维度）
        cand = []   # (tot_avail, match_avail, inj_avail, w)
        for w, bucket in list(pool.items()):
            if not bucket:
                continue
            tot_avail = 0.0
            match_avail = 0.0
            inj_avail = 0.0
            for u in bucket:
                if not _usable(u, bill):
                    continue
                tot_avail += u["剩余体积"]
                if u["货等级"] == bill["提单等级"]:
                    match_avail += u["剩余体积"]
                if u["注入点"] == bill["注入点"]:
                    inj_avail += u["剩余体积"]
            cand.append((tot_avail, match_avail, inj_avail, w))

        if cand:
            # 字典序择优（贴合「配满率 > 完全匹配率 > 主注入点率」）：
            #   1) 总货量能填满（tot_avail >= need）优先 —— 配满率第一；
            #   2) 完全匹配货量能填满（match_avail >= need）次之 —— 完全匹配率第二
            #      （保护同等级货优先配给同等级提单，避免高等级提单兼容抢走低等级匹配货）；
            #   3) 完全匹配货量更多者优先；
            #   4) 同港货量更多者优先；
            #   5) 最后比总货量。
            def rank(c):
                tot, mt, inj, w = c
                can_fill = 1 if tot >= need - 1e-9 else 0
                match_fill = 1 if mt >= need - 1e-9 else 0
                return (can_fill, match_fill, mt, inj, tot)
            best = max(cand, key=rank)
            bill["子仓"] = best[3]
            return best[3]

        # 无可用货：退化为选「池中单元数最多」的子仓锁定
        best_w = max(pool, key=lambda w: len(pool[w])) if pool else None
        if best_w is not None:
            bill["子仓"] = best_w
        return best_w

    def _fill_bill(bill, t, match_only=False):
        """给一张已开窗提单填货（单子仓锁定 + 子仓内多渠道多源拼载）。

        遵守赛题硬约束「一张提单只提一个子仓的货」：
          - 提单首次填货时锁定一个子仓（_pick_sub_wh），此后只在该子仓桶内找货。
          - 「多源拼载」= 同一子仓内多个渠道的货拼成一张提单（多渠道→单子仓→单提单）。

        match_only 参数：
          True  = 只做「完全匹配层」（同等级货），用于全局两阶段的第一阶段；
          False = 完整两层（完全匹配层 → 兼容层），用于局部搜索重填与兼容补齐。
        """
        # 锁定子仓（单提单单子仓硬约束）
        wh = bill["子仓"]
        if wh is None:
            wh = _pick_sub_wh(bill, t)
        if wh is None:
            return   # 无可用子仓，无法填货
        bucket = pool.get(wh, [])

        # 第一层：完全匹配（同等级）货优先填
        while bill["已配体积"] < bill["计划体积"] - 1e-9:
            u, s = _scan_best(bucket, bill, t, prefer_inj=False, prefer_match=True,
                              only_match=True)
            if u is None:
                break
            assign(u, bill, t)
            if u["剩余体积"] <= 1e-9:
                if u in bucket:
                    bucket.remove(u)

        if match_only:
            return   # 全局两阶段的第一阶段：只填完全匹配货，不碰兼容货

        # 第二层：兼容（低等级）货补齐缺口
        while bill["已配体积"] < bill["计划体积"] - 1e-9:
            u, s = _scan_best(bucket, bill, t, prefer_inj=False, prefer_match=False,
                              only_match=False)
            if u is None:
                break
            assign(u, bill, t)
            if u["剩余体积"] <= 1e-9:
                if u in bucket:
                    bucket.remove(u)

    def _release_bill(bill):
        """可逆撤销：把 bill 已配的货物全部退回货源池，恢复剩余体积、清空占用。
        用于局部搜索（Swap/Move）前的「释放」，保证分配可逆。
        """
        for u in bill["占用单元"]:
            # 删除该单元属于 bill 的分段明细，并恢复体积
            kept = []
            restored = 0.0
            for (bid, vol, at) in u["allocations"]:
                if bid == bill["id"]:
                    restored += vol
                else:
                    kept.append((bid, vol, at))
            u["allocations"] = kept
            u["剩余体积"] += restored
            # 若该单元已不在 pool（此前耗尽被移除），重新放回它所属子仓桶
            if u["剩余体积"] > 1e-9:
                wh = u["子仓ID"]
                if u not in pool.get(wh, []):
                    pool[wh].append(u)
            # 若单元不再被任何提单占用，重置占用标记
            if not kept:
                u["已配提单"] = None
                u["assign_time"] = None
        bill["已配体积"] = 0.0
        bill["占用单元"] = []

    def _matched_vol(bill):
        """返回 bill 当前占用单元中「等级完全匹配」的配出体积。"""
        mv = 0.0
        for u in bill["占用单元"]:
            for (bid, vol, at) in u["allocations"]:
                if bid == bill["id"] and u["货等级"] == bill["提单等级"]:
                    mv += vol
        return mv

    def _global_fill_match():
        """全局目标值：评估期提单的总配出体积 + 完全匹配体积。
        用于局部搜索的「全局改善」判断，避免局部优化破坏全局。
        """
        fill = 0.0
        match = 0.0
        for b in bills:
            if EVAL_START <= b["需求到站"] < EVAL_END:
                fill += b["已配体积"]
                match += _matched_vol(b)
        return fill, match

    def _swap_improves(a, b, t):
        """Swap 算子：互换 A、B 的子仓锁定，用「全局配满率/完全匹配率」判断是否改善。
        返回 (是否保留, 说明)。采用「快照-试探-回滚」策略。
        """
        if _deadline(a, t) <= LS_MIN_DEADLINE or _deadline(b, t) <= LS_MIN_DEADLINE:
            return False, "距截止<=24h"
        wa = a["子仓"]
        wb = b["子仓"]
        if wa is None or wb is None or wa == wb:
            return False, "子仓相同或未锁定"

        before_fill, before_match = _global_fill_match()

        _release_bill(a)
        _release_bill(b)
        a["子仓"], b["子仓"] = wb, wa
        _fill_bill(a, t)
        _fill_bill(b, t)

        after_fill, after_match = _global_fill_match()

        if after_fill > before_fill + 1e-9 or (
            abs(after_fill - before_fill) <= 1e-9 and after_match > before_match + 1e-9):
            return True, f"swap fill {before_fill:.2f}->{after_fill:.2f} match {before_match:.2f}->{after_match:.2f}"
        else:
            _release_bill(a)
            _release_bill(b)
            a["子仓"], b["子仓"] = wa, wb
            _fill_bill(a, t)
            _fill_bill(b, t)
            return False, "swap 未改善"

    def _move_improves(a, t):
        """Move 算子：提单 A 原子仓缺货时，尝试换到「可用货更多」的子仓，全局判断。
        返回 (是否改善, 说明)。
        """
        gap = a["计划体积"] - a["已配体积"]
        if gap <= 1e-9:
            return False, "已配满"
        if _deadline(a, t) <= LS_MIN_DEADLINE:
            return False, "距截止<=24h"
        old_w = a["子仓"]

        before_fill, before_match = _global_fill_match()

        _release_bill(a)
        a["子仓"] = None
        best_w = None
        best_avail = -1.0
        for w, bucket in list(pool.items()):
            if w == old_w:
                continue
            tot = 0.0
            for u in bucket:
                if _usable(u, a):
                    tot += u["剩余体积"]
            if tot > best_avail:
                best_avail = tot
                best_w = w
        if best_w is None or best_avail <= 1e-9:
            a["子仓"] = old_w
            _fill_bill(a, t)
            return False, "无可用替代子仓"

        a["子仓"] = best_w
        _fill_bill(a, t)

        after_fill, after_match = _global_fill_match()

        if after_fill > before_fill + 1e-9 or (
            abs(after_fill - before_fill) <= 1e-9 and after_match > before_match + 1e-9):
            return True, f"move {old_w}->{best_w} fill {before_fill:.2f}->{after_fill:.2f}"
        else:
            _release_bill(a)
            a["子仓"] = old_w
            _fill_bill(a, t)
            return False, "move 未改善"

    def _level_swap_improves(a, b, t):
        """等级货交换算子：在【同一子仓】内，交换两张提单的兼容货源，提升完全匹配率。

        场景：高等级提单 A（如锂电）兼容占用了「低等级货 x」（本可完全匹配给同等级提单 B），
        而提单 B（等级 = x 的等级）却兼容占用了「更低等级货 y」。
        交换：让 x 完全匹配给 B，y 兼容给 A —— 完全匹配率提升，配满率不变。

        前提：A、B 在同一子仓（不违反单子仓约束），且交换后双方仍满足等级兼容。
        返回 (是否改善, 说明)。
        """
        if a["子仓"] is None or b["子仓"] is None or a["子仓"] != b["子仓"]:
            return False, "不同子仓"
        # 要求：A 是高等级提单（占用了低等级货），B 是低等级提单
        if a["提单等级"] <= b["提单等级"]:
            return False, "等级顺序不符"

        # 找 A 占用中「货等级 == B 提单等级」的单元（这些货本可完全匹配给 B）
        target_level = b["提单等级"]
        ua = None   # A 占用的、等级==target_level 的单元
        for u in a["占用单元"]:
            if u["货等级"] == target_level:
                # 取 A 中该单元配给 A 的体积
                for (bid, vol, at) in u["allocations"]:
                    if bid == a["id"] and vol > 1e-9:
                        ua = u
                        break
                if ua:
                    break
        if ua is None:
            return False, "A 未占用目标等级货"

        # 找 B 占用中「货等级 < B 提单等级」的单元（B 的兼容货，可让给 A）
        ub = None
        for u in b["占用单元"]:
            if u["货等级"] < b["提单等级"]:
                for (bid, vol, at) in u["allocations"]:
                    if bid == b["id"] and vol > 1e-9:
                        ub = u
                        break
                if ub:
                    break
        if ub is None and b["已配体积"] >= b["计划体积"] - 1e-9:
            # B 已配满且无兼容货可让 → 交换无收益空间
            return False, "B 无兼容货可让"

        # 记录交换前全局
        before_fill, before_match = _global_fill_match()

        # 执行交换：把 ua 从 A 让给 B，把 ub 从 B 让给 A
        # 简化：释放 A、B，重填（用「B 优先拿同等级货」的分层填货）
        wa = a["子仓"]
        _release_bill(a)
        _release_bill(b)
        # 先填 B（低等级，优先拿完全匹配货）
        _fill_bill(b, t, match_only=True)
        _fill_bill(b, t, match_only=False)
        # 再填 A
        _fill_bill(a, t, match_only=True)
        _fill_bill(a, t, match_only=False)

        after_fill, after_match = _global_fill_match()

        if after_fill > before_fill + 1e-9 or (
            abs(after_fill - before_fill) <= 1e-9 and after_match > before_match + 1e-9):
            return True, f"level-swap match {before_match:.2f}->{after_match:.2f}"
        else:
            # 回滚
            _release_bill(a)
            _release_bill(b)
            a["子仓"] = wa
            b["子仓"] = wa
            _fill_bill(a, t)
            _fill_bill(b, t)
            return False, "level-swap 未改善"

    def local_search(t):
        """局部搜索：对「未配满且距截止>24h」的提单做 Swap/Move 优化。
        防超时：单次最多尝试 MAX_SWAP 次 Swap + MAX_MOVE 次 Move，绝不全量遍历。
        改善判断基于「全局配满率 + 完全匹配率」，杜绝局部优化破坏全局。
        """
        import random
        random.seed(int(t.value) % (2**32))
        candidates = [b for b in bills
                      if b["已配体积"] < b["计划体积"] - 1e-9
                      and _deadline(b, t) > LS_MIN_DEADLINE]
        if not candidates:
            return 0, 0

        swap_ok = 0
        move_ok = 0

        # ---- Move 算子：缺货提单转移到有货子仓（优先，成本低、更安全）----
        unfilled = [b for b in candidates if b["已配体积"] < b["计划体积"] - 1e-9]
        for a in unfilled[:MAX_MOVE]:
            ok, msg = _move_improves(a, t)
            if ok:
                move_ok += 1

        # ---- Swap 算子：随机配对互换子仓 ----
        if len(candidates) >= 2:
            for _ in range(MAX_SWAP):
                a = random.choice(candidates)
                b = random.choice(candidates)
                if a is b:
                    continue
                ok, msg = _swap_improves(a, b, t)
                if ok:
                    swap_ok += 1

        return swap_ok, move_ok

    def _mip_reoptimize(bills, units, pool, time_budget=300.0):
        """【HYBRID 阶段】用 ortools MIP 重排「低匹配率提单」的子仓锁定。

        输入：滚动贪心 + 局部搜索跑完后的 bills / units / pool（均为求解后最终态）。
        步骤：
          1. 筛选低匹配率提单（评估期 + 已配体积>0 + 匹配率<100%）。
          2. 释放这些提单的货，退回 pool。
          3. 对每张低匹配率提单 × 每个子仓，统计：
               match_avail = 子仓中「等级==提单等级」且可配的货量（上限=提单缺口）
               tot_avail   = 子仓中「等级<=提单等级」且可配的货量
          4. 建 MIP：
               变量 x[bill,wh] ∈ {0,1}（提单选哪个子仓）
               约束1（单子仓）: Σ_wh x[bill,wh] = 1
               约束2（容量）:  Σ_bill x[bill,wh]*need[bill] <= tot_cap[wh]
               目标: 最大化 Σ match_avail[bill,wh]*x[bill,wh]
                      - BIG_PENALTY * Σ_bill unmet[bill]
               （unmet 惩罚保证「配满率不下降」是第一优先级，匹配体积是第二优先级）
          5. 求解（时间预算内）。
          6. 应用结果 + 守护对比：配满率下降或超时 → 回滚。
        返回 (是否应用, 阶段耗时秒)。
        """
        from ortools.linear_solver import pywraplp

        t0 = time.time()

        # ---- 0. 记录 MIP 前全局指标（在释放前，保证基准正确） ----
        before_fill, before_match = _global_fill_match()

        # ---- 1. 筛选低匹配率提单 ----
        cand = []
        for b in bills:
            if not (EVAL_START <= b["需求到站"] < EVAL_END):
                continue
            if b["已配体积"] <= 1e-9:
                continue   # 空单不参与（本已无货可配）
            if b["子仓"] is None:
                continue
            mv = _matched_vol(b)
            # 匹配率 < 100% 且存在提升空间（有缺口或已用兼容货）
            if mv < b["已配体积"] - 1e-9:
                cand.append(b)

        if not cand:
            print("[MIP] 无低匹配率提单，跳过。")
            return False, time.time() - t0

        print(f"[MIP] 低匹配率提单数: {len(cand)}")

        # ---- 快照：完整记录候选提单及其占用单元的分配状态（用于精确回滚） ----
        # 快照所有被候选提单占用的货源单元（含可能同时被非候选提单占用的单元）
        touched_units = {}
        for b in cand:
            for u in b["占用单元"]:
                touched_units[id(u)] = u
        # 快照每个单元：allocations 完整副本 + 剩余体积 + 占用标记
        snap_units = {}
        for _id, u in touched_units.items():
            snap_units[_id] = {
                "unit": u,
                "allocations": list(u["allocations"]),   # 完整元组列表副本
                "剩余体积": u["剩余体积"],
                "已配提单": u["已配提单"],
                "assign_time": u["assign_time"],
            }
        # 快照每张候选提单：子仓 + 已配体积 + 占用单元引用列表
        snap_bills = {}
        for b in cand:
            snap_bills[b["id"]] = {
                "子仓": b["子仓"],
                "已配体积": b["已配体积"],
                "占用单元": list(b["占用单元"]),
            }

        def _rollback():
            """回滚：精确还原 MIP 前的分配状态（快照恢复，非重新填货）。"""
            # 1. 释放所有候选提单当前占用（清掉 MIP 造成的分配）
            for b in cand:
                _release_bill(b)
            # 2. 还原每个被触碰单元的 allocations / 剩余体积 / 占用标记
            for _id, snap in snap_units.items():
                u = snap["unit"]
                u["allocations"] = list(snap["allocations"])
                u["剩余体积"] = snap["剩余体积"]
                u["已配提单"] = snap["已配提单"]
                u["assign_time"] = snap["assign_time"]
                # 确保单元回到所属子仓池
                wh = u["子仓ID"]
                if u["剩余体积"] > 1e-9 and u not in pool.get(wh, []):
                    pool[wh].append(u)
            # 3. 还原每张候选提单的子仓 / 已配体积 / 占用单元
            for b in cand:
                sb = snap_bills[b["id"]]
                b["子仓"] = sb["子仓"]
                b["已配体积"] = sb["已配体积"]
                b["占用单元"] = list(sb["占用单元"])

        # ---- 2. 释放这些提单的货 ----
        for b in cand:
            _release_bill(b)

        # ---- 3. 统计 (bill, wh) 维度的可用货量 ----
        # 子仓列表（按 pool 现存键 + 提单历史子仓）
        wh_list = sorted(set(list(pool.keys()) + [b["子仓"] for b in cand]))

        # 预聚合：每个子仓 -> {货等级 -> [(arrival_time, 累计剩余体积)]}
        #   按 arrival_time 升序，构建前缀和，便于对每张提单 O(log n) 二分查询
        #   「产出+处理时间 <= 提单需求到站」的可配货量。
        import bisect
        wh_agg = {}   # w -> {level -> (times[], prefix_vol[]) }
        for w in wh_list:
            lvl_map = {}
            for u in pool.get(w, []):
                if u["剩余体积"] <= 1e-9:
                    continue
                if not ALLOW_INITIAL_STOCK and u["arrival_time"] < EVAL_START:
                    continue
                lvl = u["货等级"]
                lvl_map.setdefault(lvl, []).append(
                    (u["arrival_time"], u["剩余体积"]))
            agg = {}
            for lvl, items in lvl_map.items():
                items.sort(key=lambda x: x[0])
                times = []
                prefix = []
                acc = 0.0
                for tm, v in items:
                    times.append(tm)
                    acc += v
                    prefix.append(acc)
                agg[lvl] = (times, prefix)
            wh_agg[w] = agg

        def _avail_for(w, bill_level, deadline, need_vol):
            """返回 (总可配货量, 完全匹配可配货量)，均以 need_vol 为匹配上限。"""
            agg = wh_agg.get(w, {})
            tot = 0.0
            match = 0.0
            for lvl, (times, prefix) in agg.items():
                if lvl > bill_level:
                    continue
                # 二分：arrival_time + PROCESSING_TIME <= deadline
                limit = deadline - pd.Timedelta(hours=PROCESSING_TIME)
                idx = bisect.bisect_right(times, limit)
                if idx <= 0:
                    continue
                vol = prefix[idx - 1]
                tot += vol
                if lvl == bill_level:
                    match += vol
            match = min(match, need_vol) if need_vol > 0 else 0.0
            return tot, match

        match_avail = {}   # (bill_id, wh) -> 完全匹配可配货量
        tot_avail = {}     # (bill_id, wh) -> 总可配货量
        for b in cand:
            need = b["计划体积"] - b["已配体积"]
            for w in wh_list:
                t_, m = _avail_for(w, b["提单等级"], b["需求到站"], need)
                match_avail[(b["id"], w)] = m
                tot_avail[(b["id"], w)] = t_

        # ---- 4. 建 MIP ----
        solver = pywraplp.Solver.CreateSolver("SCIP")
        if solver is None:
            print("[MIP] 无可用求解器，跳过。")
            _rollback()
            return False, time.time() - t0

        BIG_PENALTY = 1e7   # 未配满惩罚权重（远大于匹配收益，保证配满率第一）

        x = {}   # (bill_id, wh) -> 变量
        for b in cand:
            for w in wh_list:
                x[(b["id"], w)] = solver.BoolVar(f"x_{b['id']}_{w}")

        # unmet[bill] : 未配满缺口（体积）
        unmet = {}
        for b in cand:
            unmet[b["id"]] = solver.NumVar(0, solver.infinity(), f"u_{b['id']}")

        # 约束1：单子仓（每张提单恰好一个子仓）
        for b in cand:
            solver.Add(solver.Sum(x[(b["id"], w)] for w in wh_list) == 1)

        # 容量：软约束（超订惩罚），避免「多张提单挤同一子仓」导致实际配不满。
        #   硬容量约束在「某子仓需求>该仓货量」时会导致整体无解，故改为软约束：
        #   over[wh] >= Σ_bill x[bill,wh]*need[bill] - tot_cap[wh]  （超订量，非负）
        #   tot_cap[wh] = 该子仓释放后的总剩余体积（宽松上界）。
        tot_cap = {}
        for w in wh_list:
            tot_cap[w] = sum(u["剩余体积"] for u in pool.get(w, []))
        over = {}
        for w in wh_list:
            over[w] = solver.NumVar(0, solver.infinity(), f"over_{w}")
            solver.Add(over[w] >= solver.Sum(
                x[(b["id"], w)] * (b["计划体积"] - b["已配体积"]) for b in cand
            ) - tot_cap[w])

        # 约束3：unmet 下界（缺口 = need - 选中子仓的可配货量，非负）
        for b in cand:
            need = b["计划体积"] - b["已配体积"]
            solver.Add(unmet[b["id"]] >= need - solver.Sum(
                tot_avail[(b["id"], w)] * x[(b["id"], w)] for w in wh_list))

        # 目标：最大化匹配体积 - 未配满惩罚 - 超订惩罚
        #   （未配满惩罚 > 超订惩罚 > 匹配收益，严格字典序）
        obj_match = solver.Sum(match_avail[(b["id"], w)] * x[(b["id"], w)]
                               for b in cand for w in wh_list)
        obj_pen = solver.Sum(unmet[b["id"]] for b in cand)
        obj_over = solver.Sum(over[w] for w in wh_list)
        solver.Maximize(obj_match - BIG_PENALTY * obj_pen - (BIG_PENALTY * 0.1) * obj_over)

        # ---- 5. 求解（带时间预算） ----
        # 剩余时间 = 总预算 - 已用（统计阶段已消耗）
        remaining_ms = int(max(0.0, time_budget - (time.time() - t0)) * 1000)
        if remaining_ms <= 0:
            print(f"[MIP] 统计阶段已超预算，放弃求解。")
            _rollback()
            return False, time.time() - t0
        solver.SetTimeLimit(remaining_ms)
        status = solver.Solve()

        elapsed = time.time() - t0
        if elapsed > time_budget:
            print(f"[MIP] 超时（{elapsed:.1f}s > {time_budget}s），放弃。")
            _rollback()
            return False, elapsed

        if status != pywraplp.Solver.OPTIMAL and status != pywraplp.Solver.FEASIBLE:
            print(f"[MIP] 求解无解（status={status}），回滚。")
            _rollback()
            return False, elapsed

        # ---- 6. 应用结果（守护配满率） ----
        # 按 MIP 解设置子仓
        for b in cand:
            chosen = None
            for w in wh_list:
                if x[(b["id"], w)].solution_value() > 0.5:
                    chosen = w
                    break
            if chosen is None:
                chosen = b["子仓"]
            b["子仓"] = chosen
            _fill_bill(b, end_t, match_only=False)

        after_fill, after_match = _global_fill_match()

        print(f"[MIP] 配满率变化: {before_fill:.2f} -> {after_fill:.2f} "
              f"({'持平' if abs(after_fill-before_fill)<=1e-6 else '下降/上升'})")
        print(f"[MIP] 完全匹配体积: {before_match:.2f} -> {after_match:.2f} "
              f"({after_match-before_match:+.2f})")

        # 守护：配满率下降（哪怕一点点）→ 回滚
        if after_fill < before_fill - 1e-6:
            print("[MIP] ⚠️ 配满率下降，回滚 MIP 结果。")
            _rollback()
            return False, elapsed

        return True, elapsed

    total_swap = 0
    total_move = 0
    for t in time_steps:
        # 1. 注入当前小时新货源（货到达仓库，产生 arrival_time）
        for u in inject.get(t, []):
            pool[u["子仓ID"]].append(u)

        # 2. 确定当前已开窗、且未配满的提单（时间窗约束：最早提货 <= t <= 需求到站）
        open_bills = [b for b in bills
                      if b["已配体积"] < b["计划体积"] - 1e-9
                      and _bill_open(b, t)]

        # 3. 紧迫度导向排序：剩余时间越短（快超时）越先配
        open_bills.sort(key=lambda b: _deadline(b, t))

        # 4. 严格字典序贪心分配：单提单分层（完全匹配层 → 兼容层）。
        #    在保证配满率的前提下，尽量提升完全匹配率。
        for bill in open_bills:
            if bill["已配体积"] >= bill["计划体积"] - 1e-9:
                continue
            _fill_bill(bill, t, match_only=False)

        # 5. 局部搜索：Swap + Move 优化子仓锁定（滚动中禁用，改为求解后全局后处理，
        #    避免「释放的货未来无人接」的滚动时域陷阱）
        # if t.hour == 23:
        #     sw, mv = local_search(t)
        #     total_swap += sw
        #     total_move += mv

    print(f"\n局部搜索统计：Swap 成功 {total_swap} 次，Move 成功 {total_move} 次")

    # ===== 全局后处理局部搜索（求解完成后，所有货已产出，安全） =====
    # 此时无「未来需求」干扰，Swap/Move 的全局改善判断是可靠的。
    print("\n" + "=" * 60)
    print("全局后处理局部搜索（子仓互换 Swap + 转移 Move）")
    print("=" * 60)
    post_swap = 0
    post_move = 0
    post_level = 0
    end_t = time_steps[-1]
    for _round in range(3):   # 多轮迭代，直至收敛
        round_swap = 0
        round_move = 0
        round_level = 0

        # 等级货交换：同子仓内，把「高等级提单兼容的低等级货」归还给「同等级低等级提单」。
        # 关键：针对「已配满但完全匹配率低」的低等级提单（它们用了兼容货）。
        # 防超时：限制总 pair 尝试次数。
        pair_tried = 0
        PAIR_LIMIT = 3000
        by_wh = defaultdict(list)
        for b in bills:
            if b["子仓"] is not None:
                by_wh[b["子仓"]].append(b)
        for wh, blist in by_wh.items():
            # 高等级提单（占用低等级货做兼容）vs 低等级提单（用兼容货或未配满）
            highs = [b for b in blist if b["提单等级"] > 1]
            lows = [b for b in blist if b["提单等级"] < 4]
            for a in highs:
                for b in lows:
                    if a["提单等级"] <= b["提单等级"]:
                        continue
                    if pair_tried >= PAIR_LIMIT:
                        break
                    pair_tried += 1
                    ok, msg = _level_swap_improves(a, b, end_t)
                    if ok:
                        round_level += 1
                        if round_level <= 20:
                            print(f"    [等级交换] {a['提单号']}(L{a['提单等级']}) <-> {b['提单号']}(L{b['提单等级']}): {msg}")
                if pair_tried >= PAIR_LIMIT:
                    break
            if pair_tried >= PAIR_LIMIT:
                break

        # Move：每张未配满提单尝试换子仓
        unfilled = [b for b in bills if b["已配体积"] < b["计划体积"] - 1e-9]
        for a in unfilled[:200]:
            ok, msg = _move_improves(a, end_t)
            if ok:
                round_move += 1
        # Swap：随机配对
        import random
        random.seed(42 + _round)
        cand = [b for b in bills if b["已配体积"] < b["计划体积"] - 1e-9]
        if len(cand) >= 2:
            for _ in range(100):
                a = random.choice(cand)
                b = random.choice(cand)
                if a is b:
                    continue
                ok, msg = _swap_improves(a, b, end_t)
                if ok:
                    round_swap += 1
                    if round_swap <= 20:
                        print(f"    [Swap] {a['提单号']} <-> {b['提单号']}: {msg}")
        post_swap += round_swap
        post_move += round_move
        post_level += round_level
        print(f"  第 {_round+1} 轮：等级交换 {round_level} 次，Swap {round_swap} 次，Move {round_move} 次")
        if round_swap == 0 and round_move == 0 and round_level == 0:
            break
    print(f"全局后处理合计：等级交换 {post_level} 次，Swap {post_swap} 次，Move {post_move} 次")
    print("=" * 60)

    # =====================================================================
    # 【HYBRID 阶段】MIP 重优化：对「完全匹配率低」的提单重排子仓
    # 目标：在不掉配满率的前提下，最大化这些提单的完全匹配体积。
    # 守护：总耗时 > MIP_TIME_BUDGET(300s) 或 配满率下降 → 立刻回滚。
    # =====================================================================
    mip_time_budget = 300.0   # MIP 阶段时间预算（秒），超过则放弃
    mip_start = time.time()
    _mip_applied = False
    _mip_elapsed = 0.0
    try:
        _mip_applied, _mip_elapsed = _mip_reoptimize(bills, units, pool,
                                                     mip_time_budget)
    except Exception as e:
        print(f"[MIP] 异常中止（保留原结果）：{e}")
        _mip_applied = False
    finally:
        print(f"[MIP] 阶段耗时 {_mip_elapsed:.2f} 秒，"
              f"{'已应用' if _mip_applied else '未应用（回退原结果）'}")
    print("=" * 60)

    # 生成 allocation.csv（基于分段分配明细）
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
    alloc_df.to_csv(os.path.join(BASE, "allocation_hybrid.csv"), index=False, encoding="utf-8")

    # ===== 极限卡点审计：标注物理不可行分配 =====
    audit_extreme_points(alloc_df)

    ind_df = pd.DataFrame(compute_indicators(units, bills))
    ind_df.to_csv(os.path.join(BASE, "indicators_hybrid.csv"), index=False, encoding="utf-8-sig")

    # 未配满诊断：输出评估期内未配满提单的特征与原因链条
    diagnose_unfilled(bills, units, out_name="unfilled_diagnosis_hybrid.csv")

    return alloc_df, ind_df


def audit_extreme_points(alloc_df):
    """极限卡点审计：统计并标注「物理不可行」的极限分配。

    物理不可行定义：
      货源产出时间 与 提单需求到站时间 的时间差 < PROCESSING_TIME（4小时），
      即「货产出来不及完成分拣装车」，属于极限卡点，标注为物理不可行。

    该函数在求解后、输出 allocation.csv 之前调用，打印审计报告。
    """
    print("\n" + "=" * 60)
    print("极限卡点审计（物理不可行检测）")
    print("=" * 60)

    df = alloc_df.copy()
    df["产出时刻"] = pd.to_datetime(df["产出小时"])
    df["提货时刻"] = pd.to_datetime(df["提货时刻"])
    df["时间差h"] = (df["提货时刻"] - df["产出时刻"]).dt.total_seconds() / 3600.0

    # 物理不可行：时间差 < PROCESSING_TIME
    extreme = df[df["时间差h"] < PROCESSING_TIME].sort_values("时间差h")

    # 极限卡点：时间差 < 2 小时（题目要求的严格阈值）
    super_extreme = df[df["时间差h"] < 2.0]

    print(f"处理时间阈值 PROCESSING_TIME = {PROCESSING_TIME} 小时")
    print(f"物理不可行记录（时间差 < {PROCESSING_TIME}h）: {len(extreme)} 条 / "
          f"{round(extreme['配货方数'].sum(), 2)} m³")
    print(f"严格极限卡点（时间差 < 2h）: {len(super_extreme)} 条 / "
          f"{round(super_extreme['配货方数'].sum(), 2)} m³")

    if len(super_extreme) > 0:
        print("\n⚠️ 发现时间差 < 2 小时的物理不可行分配，前 10 条：")
        print(super_extreme[["提单号", "产出小时", "提货时刻", "时间差h", "配货方数"]]
              .head(10).to_string(index=False))
    else:
        print("\n✅ 无时间差 < 2 小时的物理不可行分配。")

    # 最小时间差展示
    if len(df) > 0:
        min_gap = df["时间差h"].min()
        print(f"\n全部配载记录的最小时间差: {min_gap:.2f} 小时")
        # 展示最小时间差的前 5 条
        top5 = df.nsmallest(5, "时间差h")
        print("最小时间差前 5 条记录（极限卡点样例）：")
        print(top5[["提单号", "产出小时", "提货时刻", "时间差h", "配货方数"]]
              .to_string(index=False))

    print("=" * 60 + "\n")


def diagnose_unfilled(bills, units, out_name="unfilled_diagnosis.csv"):
    """未配满诊断：对评估期内未配满提单，写死原因链条判断。

    判断优先级（按题目要求，逐条精确归因）：
      1. 「敏感品类型不符」：评估期内「同等级货源」总量 < 该提单缺口——
         即该提单需要的同等级货本身不足，只能靠低等级货兼容，
         而低等级货又被更低等级提单抢占，形成敏感品等级错配。
      2. 「赶不上需求到站时间」：存在等级可配的货，但都产出太晚
         （产出时刻 + PROCESSING_TIME > 需求到站时间），时间窗不满足。
      3. 「全盘货源不足」：等级、时间窗都满足，但评估期剩余货源总量确实不足。

    实现：对每张未配满提单，统计评估期内「同等级货源总产出量」与「等级≤提单等级且
    时间可配的货源总产出量」，据此精确归因。
    """
    print("\n" + "=" * 60)
    print("未配满诊断（评估期提单）")
    print("=" * 60)
    eval_bills = [b for b in bills if EVAL_START <= b["需求到站"] < EVAL_END]
    unfilled = [b for b in eval_bills if b["已配体积"] < b["计划体积"] - 1e-9]
    print(f"未配满提单数: {len(unfilled)} / {len(eval_bills)}，"
          f"缺口合计 {sum(b['计划体积']-b['已配体积'] for b in unfilled):.2f} m³")

    # 预统计：评估期内各等级货源的「总产出量」与「总需求量」，用于全局等级错配判断
    from collections import defaultdict
    level_supply = defaultdict(float)   # 各等级货源总产出量（当期）
    level_demand = defaultdict(float)   # 各等级提单总需求量（评估期）
    for u in units:
        if EVAL_START <= u["产出时刻"] < EVAL_END:
            level_supply[u["货等级"]] += u["体积"]
    for bb in eval_bills:
        level_demand[bb["提单等级"]] += bb["计划体积"]

    for b in unfilled:
        gap = b["计划体积"] - b["已配体积"]
        lv = b["提单等级"]

        # 统计评估期内「同等级货源」的总产出量
        same_level_vol = level_supply.get(lv, 0.0)

        # 时间上可配的货（等级≤提单等级 且 产出+处理时间≤需求到站）
        level_ok_time_ok_vol = 0.0
        level_ok_but_late_vol = 0.0

        for u in units:
            if u["产出时刻"] < EVAL_START or u["产出时刻"] >= EVAL_END:
                continue
            if u["货等级"] > lv:
                continue
            ready_time = u["产出时刻"] + pd.Timedelta(hours=PROCESSING_TIME)
            if ready_time <= b["需求到站"]:
                level_ok_time_ok_vol += u["体积"]
            else:
                level_ok_but_late_vol += u["体积"]

        # 精确归因链条（全局等级错配优先）
        # 1. 同等级货源总量 < 同等级提单总需求 → 敏感品类型错配
        #    （该等级的货全局就不够，属于结构性等级错配）
        if same_level_vol < level_demand.get(lv, 0.0) - 1e-9:
            b["诊断原因"] = "敏感品类型不符"
        # 2. 等级可配货存在，但都赶不上时间窗 → 赶不上需求到站时间
        elif level_ok_time_ok_vol < gap - 1e-9 and level_ok_but_late_vol > 0:
            b["诊断原因"] = "赶不上需求到站时间"
        # 3. 其余 → 全盘货源不足
        else:
            b["诊断原因"] = "全盘货源不足"

    # 输出诊断表
    if unfilled:
        diag_rows = []
        for b in unfilled:
            diag_rows.append({
                "提单号": b["提单号"],
                "目的港": b["注入点"],
                "提单等级": {4: "锂电", 3: "干电", 2: "敏感普货", 1: "无/普货"}.get(b["提单等级"], "?"),
                "计划体积": round(b["计划体积"], 2),
                "已配体积": round(b["已配体积"], 2),
                "缺口": round(b["计划体积"] - b["已配体积"], 2),
                "诊断原因": b["诊断原因"],
            })
        diag_df = pd.DataFrame(diag_rows)
        diag_df.to_csv(os.path.join(BASE, out_name),
                       index=False, encoding="utf-8-sig")

        # 打印原因分布统计
        dist = diag_df["诊断原因"].value_counts()
        print("\n未配满原因分布：")
        for reason, cnt in dist.items():
            vol = diag_df[diag_df["诊断原因"] == reason]["缺口"].sum()
            print(f"  {reason}: {cnt} 张 / 缺口 {vol:.2f} m³")

        print("\n前 10 条诊断样例：")
        print(diag_df.head(10).to_string(index=False))
        print(f"\n未配满诊断明细已写入 {out_name}")
    else:
        print("（评估期提单全部配满，无未配满项）")
    print("=" * 60 + "\n")


def compute_indicators(units, bills):
    """
    指标计算（严格同口径）：
    - 配满率：分母 = 评估期(10.3-10.17)提单需求体积总和；
              分子 = 分配给这 15 天内提单的实际装载体积。
    - 积压时长 = 货被分配时刻(assign_time) - 货到达仓库时刻(arrival_time)。
    - 敏感品完全匹配率：等级相同的配货方数 / 总配出方数。
    - 主注入点选择率：主注入点（同港）方数 / 总配出方数。
    """
    eval_bill_ids = {b["id"] for b in bills if EVAL_START <= b["需求到站"] < EVAL_END}
    total_demand = sum(b["计划体积"] for b in bills if b["id"] in eval_bill_ids)

    total_alloc = 0.0
    weighted_wait = 0.0
    total_alloc_vol_all = 0.0
    matched_vol = 0.0
    main_inj_vol = 0.0
    total_cost = 0.0
    # 当期货源利用率：评估期(10.3-10.17)新产出的货源中，被配出的体积
    eval_src_produced_vol = 0.0   # 评估期内新产出货源总量（分母）
    eval_src_used_vol = 0.0       # 评估期内新产出货源被配出的体积（分子）

    for u in units:
        # 判断该货源是否属于「评估期新产出」（产出时刻落在 10.3-10.17）
        is_eval_src = (EVAL_START <= u["产出时刻"] < EVAL_END)
        if is_eval_src:
            eval_src_produced_vol += u["体积"]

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

            # 当期货源利用率分子：评估期新产出的货被配出的体积
            if is_eval_src:
                eval_src_used_vol += vol

            wait_hours = (atime - u["arrival_time"]).total_seconds() / 3600.0
            weighted_wait += vol * max(0.0, wait_hours)

    fill_rate = total_alloc / total_demand if total_demand > 0 else 0.0
    match_rate = matched_vol / total_alloc_vol_all if total_alloc_vol_all > 0 else 0.0
    inj_rate = main_inj_vol / total_alloc_vol_all if total_alloc_vol_all > 0 else 0.0
    avg_wait = weighted_wait / total_alloc_vol_all if total_alloc_vol_all > 0 else 0.0
    # 当期货源利用率：评估期新产出货源被配出的体积 / 评估期新产出货源总量
    eval_src_util = eval_src_used_vol / eval_src_produced_vol if eval_src_produced_vol > 0 else 0.0

    eval_bills = [b for b in bills if b["id"] in eval_bill_ids]
    unfilled_vol = sum(max(0, b["计划体积"] - b["已配体积"]) for b in eval_bills)
    empty_bill_cnt = sum(1 for b in eval_bills if b["已配体积"] <= 1e-9)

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
        {"指标": "当期货源利用率", "数值": round(eval_src_util, 6), "口径说明": "评估期(10.3-10.17)新产出货源被配出的体积/评估期新产出货源总量"},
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
    alloc_df, ind_df = run_solver()
    elapsed = time.time() - start
    print(f"\n求解完成，耗时 {elapsed:.2f} 秒")
    print(f"配载明细行数: {len(alloc_df)}")
    print("\n最终指标：")
    print(ind_df.to_string(index=False))
