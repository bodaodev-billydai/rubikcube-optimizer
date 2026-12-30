# Rubik's Cube Group-Theoretic Solver & Path Optimizer (3x3x3 HTM)

一个基于群论对称归约、投影子空间模式数据库（PDB）与项重写系统（Knuth-Bendix Rewriting）的三阶魔方完备求解与最优路径压缩引擎（采用半转度量 HTM，18 种基础操作，上帝之数 = 20）。

## 核心数学成果与实证普查数据

本项目通过 96 倍群对称归约（24 空间旋转 × 2 镜像 × 2 路径逆元）、投影商空间分解以及 40.6 MB 零碰撞 O(1) 直接寻址数组，在单机 PC 上完成了以下深度状态空间与完备子空间的全集普查：

| 探索空间 | 数学含义 | 上帝之数 | 规模与存储方式 | 覆盖状态数 | 分层分布概要 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`corner_pos`** | 8 角块纯位置空间 | **7 步** | 984 代表元 (48x对称) | 40,320 (100% 完备) | `[1, 2, 9, 68, 302, 418, 170, 14]` |
| **`corner_full`** | 8 角块完整状态 (位置+朝向) | **11 步** | 1,841,970 代表元 (48x对称) | 88,179,840 (100% 完备) | 峰值在第 9 层 (`947,300`) |
| **`edge_pos`** | 12 棱块纯位置空间 | **10 步** | 9,985,968 代表元 (48x对称) | 479,001,600 (100% 完备) | 峰值在第 8 层 (`6,481,303`) |
| **`edge6_pdb`** | 奇偶双 6 棱完整状态 (位置+朝向) | **10 步** | **40.6 MB** O(1) 零碰撞数组 | 42,577,920 × 2 组 (100% 完备) | 第 10 层仅 74 态，共轭一表双用 |
| **全魔方前 9 层** | 20 块完整状态 (0~9 步半径) | 20 步 (全群) | 198,370,056 代表元 (96x对称) | 约 **176 亿**真实状态 | 覆盖 9 步以内全部测地线 |

## 完整模块架构（15 个核心脚本）

### 1. 群论变换内核与编解码存储
- `cube_core.py`：扁平 20 维状态向量变换内核与 18 操作 HTM 预计算查表矩阵（LUT）
- `cube_codec.py`：Lehmer 变基阶乘 9 字节压缩编解码与定长二进制仓库
- `cube_numpy_fast.py`：批量矩阵 96 倍对称归一化引擎
- `cube_symmetry.py`：`np.memmap` 零内存启动数据库、回溯与双向交汇搜索（Meet-in-the-Middle）

### 2. 离线全集建库与子空间模式数据库（PDB）
- `bfs_builder.py`：支持 256 主桶 + 256 二级子桶外存滚动归并及层内断点接续的 BFS 建库主程序
- `subspace_explorer.py`：支持批内即时剪枝与断点续算的投影子空间全集普查器（`corner_pos` / `corner_full` / `edge_pos`）
- `edge6_symmetric_pdb.py`：40.6 MB 零碰撞 O(1) 映射的双 6 棱完整状态模式数据库（通过 `roll_vec(16)` 共轭实现偶数 6 棱与奇数 6 棱一表双用，加载仅 96 ms）

### 3. 规则挖掘与多策略路径优化
- `rule_miner.py`：从凯莱图底层碰撞中提取独立极小非测地线重写规则（长度 2~6 共 429 条独立规则，展开为 39,660 条变体保存在 `minimal_rules.json`）
- `rule_rewriter.py`：微秒级纯操作序列重写优化器（`FastRuleRewriter`，零状态计算开销）
- `window9_optimizer.py`：128 MB 内存布隆过滤器加速的双阶梯滑动窗口优化器（9 步热内存快筛 + 10 步第 9 层深度精压）
- `sparse_synergy_miner.py`：稀疏双面协同宏公式挖掘器

### 4. 完备求解器与 3D 可视化
- `macro_constructive_solver.py`：基于 `corner_full` 一步角全复原 + 双面协同 6 步纯 5 边循环公式（`LrBlRd`）+ 全覆盖 66 种双棱翻转宏库的任意打乱完备求解器
- `coset_bridge_solver.py`：基于完备 `edge_pos` 模式数据库与 0~9 层全状态库的无搜索陪集桥梁求解器
- `cube_render.py`：Matplotlib 3D 双魔方同步分屏动画对比演示（支持任意打乱状态自动求解与对比回放）
- `test_cube_math.py`：群论公理与对称归约自检单元测试

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 构建/测试 40.6 MB 双 6 棱 O(1) 模式数据库与共轭求解
```bash
python edge6_symmetric_pdb.py
```

### 3. 运行双阶梯滑动窗口路径优化
```bash
python window9_optimizer.py
```

### 4. 运行任意 25 步打乱完备求解与压榨测试
```bash
python macro_constructive_solver.py
```

### 5. 运行任意状态自动复原 3D 双屏对比动画
```bash
python cube_render.py
```

### 6. 运行群论公理自检单元测试
```bash
python test_cube_math.py
```
