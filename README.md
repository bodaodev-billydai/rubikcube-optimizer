# Rubik's Cube Group-Theoretic Path Optimizer (3x3x3 HTM)

一个基于群论对称归约与项重写系统（Knuth-Bendix Rewriting）的三阶魔方最优路径搜索与压缩引擎。采用半转度量（HTM，18 种基础操作，上帝之数 = 20）。

## 核心数学与工程特性

1. **96 倍群对称状态压缩（96x Symmetry Reduction）**
   - 利用立方体 24 种空间旋转、左右镜像对称（×2）以及群逆元路径逆转（×2），将状态空间等价折叠约 **96 倍**。
   - 结合变基阶乘编码（Lehmer Code，9 字节状态 + 2 字节首尾操作），在普通 PC 上即可构建并存储深度达 9~10 层的全状态代表元数据库。
2. **极小重写规则挖掘与微秒级纯序列压缩（Minimal Non-Geodesic Rewrite Rules）**
   - 自动从凯莱图（Cayley Graph）底层碰撞中提取不含有可优化真子片段的**独立极小重写规则**（长度 2~6 共 429 条独立规则，展开为 39,660 条对称等价映射表 `minimal_rules.json`）。
   - 无需计算魔方物理状态，纯序列匹配即可在 **几十微秒（μs）** 内消除局部绕路、同面合并、对面交换与 6 步交换子环路。
3. **两级混合最优路径搜索（Hybrid Optimizer & Meet-in-the-Middle）**
   - **第一级**：微秒级 `FastRuleRewriter` 压平局部冗余。
   - **第二级**：基于 `np.memmap` + 稀疏 `.idx` 索引的亿级状态数据库，结合双向交汇搜索（Meet-in-the-Middle），在亚秒级内求出全局最短替代后缀。
4. **外存分桶滚动归并（External-Memory Bucket BFS）**
   - 支持 256 桶外存分流与多波次滚动归并，支持层内秒级断点续算（`checkpoint.txt`），峰值内存占用恒定在 400 MB 以内。

## 项目结构

- `cube_core.py`：扁平 20 维向量群变换内核与预计算查表矩阵（LUT）
- `cube_codec.py`：Lehmer 阶乘二进制编解码与定长记录仓库
- `cube_numpy_fast.py`：基于 NumPy 的 4096/8192 批量矩阵 96 倍对称归一化引擎
- `cube_symmetry.py`：`np.memmap` 内存映射数据库、回溯求解与双向交汇搜索
- `bfs_builder.py`：支持层内断点接续与多波次滚动归并的 BFS 建库主程序
- `rule_miner.py` & `rule_rewriter.py`：极小重写规则挖掘器与微秒级序列重写引擎
- `hybrid_optimizer.py`：两级混合路径优化器统一入口
- `cube_render.py`：Matplotlib 3D 双魔方同步分屏对比动画演示
- `minimal_rules.json`：预生成的长度 2~6 极小重写规则库（39,660 条展开变体）

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 运行两级混合路径优化
```bash
python hybrid_optimizer.py
```

### 3. 构建本地深度数据库（支持中断续算）
```bash
# 默认构建至第 10 层，可随时按 Ctrl+C 中断，再次运行自动从检查点续跑
python bfs_builder.py
```

### 4. 运行 3D 双屏动画对比演示
```bash
python cube_render.py
```

### 5. 运行群论公理与编解码自检
```bash
python test_cube_math.py
```
