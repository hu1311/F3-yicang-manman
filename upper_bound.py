# -*- coding: utf-8 -*-
"""
逐层叠加约束，量化每条约束对「理论最高配满率」的影响。

用「按时间分层的最大流」精确求解，避免枚举 O(货源×提单) 的边。
关键洞察：时间窗约束 r_i <= d_b 是时序结构，可以按时间轴分层建图，
货源在时刻 r_i 注入，提单在时刻 d_b 提走，中间用「时间层」串联，
使边数从 O(n_src × n_bl) 降到 O(n_src + n_bl + T)。

在「体积可无限分割」的连续松弛下：
- 子仓约束不影响总量上界（提单子仓是自由变量，容量总能在子仓间分配）。
- 敏感品约束按等级分层处理。
"""
import pandas as pd
import numpy as np
from collections import defaultdict

OUT = "C:/Users/胡/Desktop/F3_data/F3_一舱装满_资料包/output"

src = pd.read_csv(f"{OUT}/货源_宽表.csv")
bl = pd.read_csv(f"{OUT}/提单.csv")
src = src[(src['产出小时起点'] >= '2026-10-03') & (src['产出小时起点'] < '2026-10-18')].copy()
bl['需求到站时间'] = pd.to_datetime(bl['需求到站时间'])
bl = bl[(bl['需求到站时间'] >= '2026-10-03') & (bl['需求到站时间'] < '2026-10-18')].copy()
src['产出时刻'] = pd.to_datetime(src['产出小时起点'])

total_demand = bl['计划体积(m³)'].sum()
total_supply = src['体积'].sum()
print(f"评估期货源: {total_supply:.2f} m³ | 需求: {total_demand:.2f} m³")
print(f"货源单元: {len(src)} | 提单: {len(bl)}")
print()


def max_flow_time_window(supply_times, supply_vols, demand_times, demand_caps):
    """
    时间窗约束下的最大流。
    supply: 在 supply_times[i] 时刻注入 volume[i]
    demand: 在 demand_times[b] 时刻需要 cap[b]，可接受 <= 该时刻的所有货源。
    即货源 i 可配提单 b 当且仅当 supply_times[i] <= demand_times[b]。

    建图：按时间点排序，S -> 货源 -> 时间轴 -> 提单 -> T。
    时间轴用「按时间排序的注入/需求事件」串联，实现时序可达性。
    """
    # 用 scipy linprog 做 LP（变量数 = 货源 + 提单 + 时间层，可控）
    from scipy.optimize import linprog

    # 事件排序：所有 supply_time 和 demand_time 去重排序
    times = sorted(set(list(supply_times) + list(demand_times)))
    t_idx = {t: i for i, t in enumerate(times)}

    n_src = len(supply_vols)
    n_bl = len(demand_caps)
    n_t = len(times)

    # 变量设计：
    # 直接建模为 LP：max sum of flows into demand nodes.
    # 用「时间分层」：货源注入 -> 时间桶 -> 提单
    # 等价于：每个货源 i 的货，只能流向 demand_time >= supply_time 的提单。
    # 这可以用「累计」变量高效表达。

    # 更简单的精确方法：贪心 + 前缀。因为这是经典的「资源分配」最大流，
    # 最大配出量 = 最大匹配，可以用「按时间排序的贪心」精确求解。
    # 但为通用性（后面要加敏感品），这里用聚合网络流。

    # 构建网络流节点：
    # S(0) -> supply_i(1..ns) -> time_layer -> demand_b -> T
    # time_layer 按时间顺序串联，形成时序链。

    # 节点编号
    # S=0
    # supply: 1 .. ns
    # time: (1+ns) .. (1+ns+n_t-1)
    # demand: (1+ns+n_t) .. (1+ns+n_t+n_bl-1)
    # T = 1+ns+n_t+n_bl

    ns, nbl, nt = n_src, n_bl, n_t
    S = 0
    S_off = 1
    T_off = 1 + ns
    D_off = 1 + ns + nt
    T = D_off + nbl

    N = T + 1
    graph = defaultdict(dict)
    def add(u, v, cap):
        graph[u][v] = [cap, 0.0]
        graph[v][u] = [0.0, 0.0]

    # S -> supply
    for i in range(ns):
        add(S, S_off + i, supply_vols[i])
    # supply -> time(其注入时刻)
    for i in range(ns):
        add(S_off + i, T_off + t_idx[supply_times[i]], float('inf'))
    # time 链：早 -> 晚（容量 inf，表示货可跨时间向后流动）
    for j in range(nt - 1):
        add(T_off + j, T_off + j + 1, float('inf'))
    # time -> demand（demand 在时刻 d_b，接受该时刻累积的货）
    for b in range(nbl):
        add(T_off + t_idx[demand_times[b]], D_off + b, float('inf'))
    # demand -> T
    for b in range(nbl):
        add(D_off + b, T, demand_caps[b])

    # Dinic 浮点
    def dinic(graph, s, t, N):
        total = 0.0
        while True:
            level = [-1]*N
            level[s] = 0
            q = [s]; head = 0
            while head < len(q):
                u = q[head]; head += 1
                for v, (cap, flow) in graph[u].items():
                    if cap - flow > 1e-9 and level[v] < 0:
                        level[v] = level[u] + 1
                        q.append(v)
            if level[t] < 0:
                break
            it = defaultdict(int)
            def dfs(u, f):
                if u == t:
                    return f
                adj = list(graph[u].keys())
                while it[u] < len(adj):
                    v = adj[it[u]]
                    cap, flow = graph[u][v]
                    if cap - flow > 1e-9 and level[v] == level[u] + 1:
                        d = dfs(v, min(f, cap - flow))
                        if d > 1e-9:
                            graph[u][v][1] += d
                            graph[v][u][1] -= d
                            return d
                    it[u] += 1
                return 0.0
            while True:
                f = dfs(s, float('inf'))
                if f <= 1e-9:
                    break
                total += f
        return total

    return dinic(graph, S, T, N)


def max_flow_time_sensitive(supply_times, supply_vols, supply_g, demand_times, demand_caps, demand_g):
    """时间窗 + 敏感品约束。敏感品：货源等级 g_s <= 提单等级 g_b 才可配。
    按等级分层：高等级提单可接受 <= 其等级的所有货源。
    等价于对每个等级 g，货源(等级=g) 只能配给 等级>=g 的提单。
    建图时，把货源按等级分层，时间链也按等级分层，但等级约束是「向下兼容」，
    可用「等级前缀」聚合：货源等级 g 可流入所有等级 >= g 的提单。
    简化：构造一个「等级×时间」二维聚合，但这里用贪心前缀精确求解即可。

    实际上敏感品约束是偏序：g_s <= g_b。按等级从高到低处理，
    等级高的货源可配所有（>=其等级的提单其实等于 <= 货源等级… 反了）。
    正确：g_s <= g_b，即货源等级不能高于提单等级。
    等级高的货源（锂电）只能配锂电提单；等级低的货（普货）可配所有提单。
    """
    # 精确：按等级 g 分组货源，每组货源只能配「等级 >= g」的提单。
    # 用「时间×等级」分层最大流。
    # 构造：货源按 (time, g)，提单按 (time, g)。货源 g 只能到提单 >= g。
    # 对每个等级 g，建立独立的时间链，货源 g 注入，然后通过「等级向下兼容」
    # 允许低等级货流向高等级提单。
    # 简化做法：把等级纳入节点，等级维度做「向下兼容」的边。

    # 事件时间
    times = sorted(set(list(supply_times) + list(demand_times)))
    t_idx = {t: i for i, t in enumerate(times)}
    nt = len(times)
    G = 4  # 等级 1..4

    ns = len(supply_vols)
    nbl = len(demand_caps)

    # 节点：
    # S=0
    # supply: 1..ns
    # 聚合节点 (time, g): 用二维网格
    # 时间层 × 等级层 串联
    # demand: ...
    # T
    S = 0
    S_off = 1
    # 网格 (time, g): g 从 1..4, time 0..nt-1
    grid_off = 1 + ns
    grid_size = nt * G
    D_off = grid_off + grid_size
    T = D_off + nbl
    N = T + 1

    graph = defaultdict(dict)
    def add(u, v, cap):
        graph[u][v] = [cap, 0.0]
        graph[v][u] = [0.0, 0.0]

    def grid(t, g):
        return grid_off + t * G + (g - 1)

    # S -> supply
    for i in range(ns):
        add(S, S_off + i, supply_vols[i])
    # supply -> grid(其时间, 其等级)
    for i in range(ns):
        add(S_off + i, grid(t_idx[supply_times[i]], supply_g[i]), float('inf'))
    # 时间链：grid(t,g) -> grid(t+1,g)（同等级向后流）
    for g in range(1, G+1):
        for t in range(nt - 1):
            add(grid(t, g), grid(t+1, g), float('inf'))
    # 等级向下兼容：grid(t, g) -> grid(t, g+1)（低等级货可升级到高等级提单）
    # 注意：货源等级 g 可配提单等级 >= g，即货要从「低等级」流向「高等级」。
    # 等级 1(普货) 可配所有提单，所以 grid 里等级 1 的货应能到等级 4 的提单。
    for g in range(1, G):
        for t in range(nt):
            add(grid(t, g), grid(t, g+1), float('inf'))
    # grid -> demand（demand 等级 g_b，在时间 t，接受等级 <= g_b 的货，即等级 1..g_b 的货）
    # 由于等级链是从低到高串联，grid(t, g_b) 已聚合了等级 1..g_b 的货
    for b in range(nbl):
        add(grid(t_idx[demand_times[b]], demand_g[b]), D_off + b, float('inf'))
    # demand -> T
    for b in range(nbl):
        add(D_off + b, T, demand_caps[b])

    def dinic(graph, s, t, N):
        total = 0.0
        while True:
            level = [-1]*N
            level[s] = 0
            q = [s]; head = 0
            while head < len(q):
                u = q[head]; head += 1
                for v, (cap, flow) in graph[u].items():
                    if cap - flow > 1e-9 and level[v] < 0:
                        level[v] = level[u] + 1
                        q.append(v)
            if level[t] < 0:
                break
            it = defaultdict(int)
            def dfs(u, f):
                if u == t:
                    return f
                adj = list(graph[u].keys())
                while it[u] < len(adj):
                    v = adj[it[u]]
                    cap, flow = graph[u][v]
                    if cap - flow > 1e-9 and level[v] == level[u] + 1:
                        d = dfs(v, min(f, cap - flow))
                        if d > 1e-9:
                            graph[u][v][1] += d
                            graph[v][u][1] -= d
                            return d
                    it[u] += 1
                return 0.0
            while True:
                f = dfs(s, float('inf'))
                if f <= 1e-9:
                    break
                total += f
        return total

    return dinic(graph, S, T, N)


# ---------- 求解各层 ----------
rt = src['产出时刻'].values
rv = src['体积'].values
rg = src['货等级'].values
dt = bl['需求到站时间'].values
dc = bl['计划体积(m³)'].values
dg = bl['提单等级'].values

print("=" * 66)
print(f"{'层级':<30}{'配出(m³)':>12}{'配满率%':>10}{'累计损失%':>12}")
print("=" * 66)

def report(name, val):
    rate = val / total_demand * 100
    loss = (total_demand - val) / total_demand * 100
    print(f"{name:<30}{val:>12.2f}{rate:>10.4f}{loss:>12.4f}")
    return val

l0 = min(total_supply, total_demand)
report("L0 无约束(纯体积)", l0)

l1 = max_flow_time_window(rt, rv, dt, dc)
report("L1 +时间窗", l1)

# L2 子仓：连续松弛下不影响上界（提单子仓自由）
report("L2 +时间窗+子仓(松弛无损)", l1)

l3 = max_flow_time_sensitive(rt, rv, rg, dt, dc, dg)
report("L3 +时间窗+子仓+敏感品", l3)

print("=" * 66)
print(f"总需求: {total_demand:.2f} m³")
print()
print("逐层增量损失:")
pairs = [("L0", l0), ("L1", l1), ("L2", l1), ("L3", l3)]
for idx in range(1, len(pairs)):
    delta = (pairs[idx-1][1] - pairs[idx][1]) / total_demand * 100
    print(f"  {pairs[idx][0]} 相对 {pairs[idx-1][0]}: 多损失 {delta:.4f} pp")
