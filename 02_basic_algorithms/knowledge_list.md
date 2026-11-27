# Basic Algorithms Knowledge List

**PDF 范围：** General requirements — Basic Algorithms (20%).

本文件依据 `IIIS-preliminary-exam-202610版本.pdf` 和 `AGENTS.md` 整理 Basic Algorithms 官方范围。官方大考点按 PDF 的 0--12 编号排列；近似算法和随机算法来自现有题单，放在末尾的补充区域，不代表 PDF 明列考点。

## Space and Time Complexity

### Asymptotic Notation

**PDF 原文：** (0) Space and time complexity

- **核心概念：** $O(g(n))$ 是渐近上界，$\Omega(g(n))$ 是下界，$\Theta(g(n))$ 是同阶界。分析输入规模 $n$ 增大时的主导增长率。
- **公式/步骤：** 忽略常数和低阶项；嵌套循环相乘，连续阶段相加，分支取最大成本。空间复杂度同时记录输入存储、辅助空间和递归栈。

### Recurrences and Amortized Analysis

**PDF 原文：** Master Theorem for $T(n)=aT(n/b)+f(n)$

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`

- **核心概念：** 分治算法常写成 $T(n)=aT(n/b)+f(n)$；摊还分析把一串操作的总成本平均到每个操作，而不是声称每一步都一样快。
- **公式/步骤：** 令 $p=\log_b a$。在满足递归规模、正则性等标准条件时，Master theorem 给出

  $$
  T(n)=
  \begin{cases}
  \Theta(n^p), & f(n)=O(n^{p-\varepsilon}),\\
  \Theta(n^p\log n), & f(n)=\Theta(n^p),\\
  \Theta(f(n)), & f(n)=\Omega(n^{p+\varepsilon}).
  \end{cases}
  $$

  也可使用 recursion tree 或 substitution；势能法选择 $\Phi$，使摊还成本 $\hat c_i=c_i+\Phi_i-\Phi_{i-1}$ 易于求和。

## Sorting

### Bubble Sort and Insertion Sort

**PDF 原文：** (1) Sorting

**PDF 原文续：** Bubble sort, insertion sort, mergesort, heapsort, and quicksort

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

```text
BUBBLE-SORT(A):
    for i = 1 to n - 1:
        for j = 2 to n - i + 1:
            if A[j] < A[j - 1]:
                swap(A[j], A[j - 1])
```

- **核心概念：** bubble sort 反复交换相邻逆序对；insertion sort 将下一个元素插入已排序前缀。
- **不变式：** bubble sort 的第 $i$ 轮结束后，末尾长度为 $i$ 的区间已经有序。
- **性质/复杂度：** 两者均稳定、原地，最坏和平均时间为 $O(n^2)$；insertion sort 在近乎有序输入上可达到 $O(n+I)$，其中 $I$ 是逆序对数。带提前停止的 bubble sort 最好情形为 $O(n)$。
- **Insertion sort 伪代码：**

  ```text
  INSERTION-SORT(A):
      for i = 2 to n:
          tmp = A[i]
          j = i
          while j > 1 and A[j - 1] > tmp:
              A[j] = A[j - 1]
              j = j - 1
          A[j] = tmp
  ```

- **Insertion sort 不变式：** 处理完第 $i$ 个元素后，前缀 $A[1:i]$ 有序；运行时间为 $O(n^2)$。

### Merge Sort

- **核心概念：** 将数组递归分成两半，分别排序后线性 merge；正确性来自两个有序序列的归并不变式。
- **公式/复杂度：** $T(n)=2T(n/2)+O(n)=O(n\log n)$，辅助空间通常为 $O(n)$。merge 可以稳定保留相等元素的原顺序。

### Heap Sort

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** max-heap 满足父节点不小于子节点；build-heap 后反复取堆顶并恢复 heap property。
- **伪代码：**

  ```text
  MAX-HEAPIFY(A, i, h):
      l = 2i
      r = 2i + 1
      largest = i
      if l <= h and A[l] > A[largest]:
          largest = l
      if r <= h and A[r] > A[largest]:
          largest = r
      if largest != i:
          swap(A[i], A[largest])
          MAX-HEAPIFY(A, largest, h)

  BUILD-MAX-HEAP(A):
      h = n
      for i = floor(n / 2) downto 1:
          MAX-HEAPIFY(A, i, h)

  HEAP-SORT(A):
      BUILD-MAX-HEAP(A)
      for i = n downto 2:
          swap(A[1], A[i])
          h = h - 1
          MAX-HEAPIFY(A, 1, h)
  ```
- **关键复杂度：** `MAX-HEAPIFY` 为 $O(\log n)$，bottom-up `BUILD-MAX-HEAP` 为 $O(n)$，`HEAP-SORT` 为 $O(n\log n)$。
- **公式/复杂度：** bottom-up build-heap 为 $O(n)$，每次 extract-max 为 $O(\log n)$，总时间 $O(n\log n)$；heap sort 原地但通常不稳定。

### Quick Sort

- **核心概念：** 选择 pivot，将元素 partition 为小于、等于、大于 pivot 的区域，再递归排序子区间。
- **公式/复杂度：** $T(n)=T(k)+T(n-k-1)+\Theta(n)$；随机 pivot 或随机化 partition 的期望时间为 $O(n\log n)$，最坏为 $O(n^2)$，递归栈期望 $O(\log n)$。

## Basic Data Structures

### Array and Linked List

**PDF 原文：** (2) Basic Data Structures

**PDF 原文续：** Array, linked list, stack, heap, and binary search tree (CLRS Ch.12)

- **核心概念：** array 提供连续存储和 $O(1)$ 随机访问；linked list 通过指针连接节点，插入删除依赖已知节点位置。
- **复杂度：** 数组末尾扩容可用 dynamic array 摊还 $O(1)$ append，中间插入为 $O(n)$；链表查找/按下标访问为 $O(n)$，已知位置插入删除为 $O(1)$。

### Stack and Queue

**PDF 原文：** stack

- **核心概念：** stack 是 LIFO，queue 是 FIFO；常用数组或链表实现。
- **复杂度/应用：** push/pop、enqueue/dequeue 应设计为 $O(1)$；stack 用于 DFS、括号匹配和递归模拟，queue 用于 BFS 和层序处理。

### Heap and Priority Queue

**PDF 原文：** heap

- **核心概念：** heap 是近似完全二叉树，priority queue 支持 insert、peek 和 extract-min/max；数组下标可表示父子关系。
- **复杂度：** peek 为 $O(1)$，insert 和 extract 为 $O(\log n)$，build-heap 为 $O(n)$；decrease-key 需要沿祖先方向修复。

### Binary Search Tree

**PDF 原文：** binary search tree (CLRS Ch.12)

- **核心概念：** BST 对每个节点满足左子树键小于节点、右子树键大于节点（重复值需规定策略）；inorder traversal 输出有序序列。
- **复杂度/操作：** search、insert、delete 的时间为 $O(h)$，其中 $h$ 是树高；平衡时 $h=O(\log n)$，退化时为 $O(n)$。删除有两个孩子时用 successor 或 predecessor 替换。

## Basic Graph Problems

### Graph Representation

- **核心概念：** adjacency list 适合稀疏图，空间 $O(|V|+|E|)$；adjacency matrix 访问边为 $O(1)$，空间 $O(|V|^2)$。
- **建模：** 明确图是有向/无向、带权/无权以及是否允许平行边；无向边在邻接表中出现两次。

### BFS and DFS

**PDF 原文：** (3) Basic graph problems

**PDF 原文续：** BFS, DFS

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** BFS 按距离层次扩展，DFS 沿一条路径深入并回溯；二者都用 visited 防止重复遍历。
- **BFS 伪代码：**

  ```text
  BFS(G, s):
      for each u in V:
          color[u] = WHITE
      color[s] = GRAY
      Q = empty queue
      ENQUEUE(Q, s)
      while Q is not empty:
          u = DEQUEUE(Q)
          for each v adjacent to u:
              if color[v] == WHITE:
                  color[v] = GRAY
                  ENQUEUE(Q, v)
          color[u] = BLACK
  ```

- **DFS 伪代码：**

  ```text
  DFS(G):
      for each u in V:
          color[u] = WHITE
      time = 0
      for each u in V:
          if color[u] == WHITE:
              DFS-VISIT(G, u)

  DFS-VISIT(G, u):
      color[u] = GRAY
      time = time + 1
      d[u] = time
      for each v adjacent to u:
          if color[v] == WHITE:
              DFS-VISIT(G, v)
      color[u] = BLACK
      time = time + 1
      f[u] = time
  ```
- **复杂度/性质：** 邻接表上均为 $O(|V|+|E|)$；无权图 BFS 首次到达顶点给出最短边数距离；DFS 产生 discovery/finish time，可用于边分类。
- **PDF 原文：** DFS White Path Theorem：在 DFS 发现 $u$ 时，$v$ 是 $u$ 的后代，当且仅当从 $u$ 到 $v$ 存在一条只经过白色顶点的路径。
- **性质：** 白路径定理把搜索树中的祖先--后代关系与发现时刻的可达性对应起来；DFS 的 finish time 可用于 SCC 和拓扑结构分析。

### Connected Components

**PDF 原文：** Connected components

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** 无向图的 connected component 是任意两点间存在路径的极大顶点集；有向图需区分 weakly 与 strongly connected components。
- **公式/步骤：** 对每个未访问顶点启动 BFS/DFS，并给整棵搜索树赋同一 component id；总时间为 $O(|V|+|E|)$。
- **SCC 定义：** 有向图的 strongly connected component 是极大顶点集 $C$，满足任意 $u,v\in C$ 都存在从 $u$ 到 $v$ 以及从 $v$ 到 $u$ 的有向路径。
- **PDF 原文：** Strongly connected components（SCC）缩点后得到 DAG；Kosaraju：先在 $G$ 上 DFS 记录 finish time，再构造转置图 $G^T$，按 finish time 降序在 $G^T$ 上 DFS。
- **转置图：** $G^T=(V,E^T)$，其中

  $$
  E^T=\{(v,u)\mid(u,v)\in E\}.
  $$

- **算法：** 在 $G^T$ 上的每棵 DFS 树就是一个 SCC；所有 SCC 的缩点图是有向无环图。两次 DFS 和转置边的处理总时间为 $O(|V|+|E|)$，空间为 $O(|V|+|E|)$。

### DAG and Topological Order

**PDF 原文：** Directed acyclic graphs and topological order (CLRS 22.4, 22.5)

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** directed acyclic graph（DAG）没有有向环；topological order 使每条边 $(u,v)$ 满足 $u$ 在 $v$ 之前。
- **公式/步骤：** Kahn 算法反复取入度为 0 的顶点；DFS 以 finish time 逆序得到拓扑序。若输出顶点少于 $|V|$，则存在环。
- **复杂度：** 邻接表算法为 $O(|V|+|E|)$；拓扑序可用于 DAG 上的最长路、最短路和动态规划。

### Turán Independent-Set Bound

**`ALGO-BANK-19` / `ALGO-BANK-30`.** 在当前剩余图中反复选择最低度顶点 $v$，把 $v$ 加入 independent set 并删除 $v$ 及其当前邻居 $S$。若当前最低度为 $d$，则

$$
\sum_{u\in S}\frac1{\deg_G(u)+1}\le\frac{d+1}{d+1}=1.
$$

各轮删除集合不交且覆盖所有顶点，因此贪心选出的顶点数至少为 $\sum_{v\in V}1/(\deg_G(v)+1)$，从而得到 Turán bound $\alpha(G)\ge\sum_v1/(\deg_G(v)+1)$。

### Hamiltonian Cycle from Minimum Degree

**`ALGO-BANK-28`.** 若 $n\ge3$ 且 $\delta(G)\ge\lceil n/2\rceil$，图先由分量大小论证为连通。取最长路径 $P=v_1\cdots v_k$，定义

$$
A=\{i:v_1v_{i+1}\in E\},\qquad B=\{i:v_iv_k\in E\},\quad 1\le i\le k-1.
$$

有 $|A|+|B|=\deg(v_1)+\deg(v_k)\ge n>k-1$，故 $A\cap B\ne\varnothing$，从而 $P$ 的顶点形成一个环。若 $k<n$，连通性可将环扩展为更长路径，矛盾；所以该环为 Hamilton cycle。

### Euler Tours

**`ALGO-BANK-46`、`ALGO-BANK-47`.** 无向图在连通且每个顶点度为偶数时存在 Euler tour；有向图在强连通且 $d^+(v)=d^-(v)$ 对所有顶点成立时存在 Euler tour。Hierholzer 算法从任意起点沿未使用边行走至起点，再从当前 tour 中仍有未用关联边的顶点构造新 closed trail 并 splice；每条边只处理一次，时间和空间均为 $O(|V|+|E|)$。

### Feedback Sets and Dense Subgraphs

**Feedback vertex set (`ALGO-BANK-17`).** 反馈集 $X$ 要求 $G-X$ 无环。由 Vertex Cover $(G,K)$ 归约：每条原边 $uv$ 保留并增加 $K+1$ 个新顶点 $x_{e,j}$，每个只与 $u,v$ 相连，形成 $K+1$ 个三角形。若 vertex cover $C$ 大小至多 $K$，删除 $C$ 后每条原边至少删去一个端点，且每个 gadget 顶点至多剩一个邻居，故剩余图是森林。反之，若反馈集大小至多 $K$ 且某条原边两端均未删，则其 $K+1$ 个三角形各自必须删除新顶点，需至少 $K+1$ 次删除，矛盾。因此判定问题 NP-complete。

**Densest $k$-subgraph (`ALGO-BANK-22`).** 决策版询问是否存在恰含 $k$ 个顶点的 $S$ 使 $|E(G[S])|\ge q$；证书可直接计数验证。由 CLIQUE 取同一图和 $k$，令 $q=\binom{k}{2}$；达到该最大可能边数当且仅当 $S$ 是 $k$-clique，故决策版 NP-complete。

### Matching, Coloring, and Independent Sets

**Rearrangeable $0/1$ matrix (`ALGO-BANK-18`).** 把行 $R_i$、列 $C_j$ 建为二分图，$m_{ij}=1$ 时连边。存在行列置换使对角线全为 $1$，当且仅当存在大小 $n$ 的 perfect matching；等价地满足 Hall 条件 $|N(S)|\ge|S|$ 对所有行子集 $S$。例如

$$
\begin{pmatrix}1&0&0\\1&0&0\\0&1&1\end{pmatrix}
$$

每行每列都有 $1$ 但前两行只有一个邻列，故不可重排。Hopcroft--Karp 时间为 $O(n^2\sqrt n)$、空间为 $O(n^2)$。

**Greedy coloring and neighborhood bipartiteness (`ALGO-BANK-32(a,b)`).** 最大度为 $\Delta$ 的图按任意顶点顺序贪心着色，每个顶点至多有 $\Delta$ 个已着色邻居，故使用 $\Delta+1$ 种颜色。若图 3-colorable，则任意顶点 $v$ 的邻居诱导图 $G[N(v)]$ 不使用 $v$ 的颜色，因而是二分图；对其 BFS/DFS 二分着色即可。两者时间为 $O(|V|+|E|)$。

**König theorem (`ALGO-BANK-36`).** 在二分图 $G=(L\cup R,E)$ 中，最大 matching 大小等于最小 vertex cover 大小。给定最大匹配 $M$，从未匹配左顶点沿非匹配边 $L\to R$、匹配边 $R\to L$ 得可达集 $Z$，则

$$
C=(L\mathbin{\backslash} Z)\cup(R\cap Z)
$$

是大小 $|M|$ 的 vertex cover；其补集是 maximum independent set，因此 $\alpha(G)=|V|-|M|$。Hopcroft--Karp 加可达搜索时间为 $O(|E|\sqrt{|V|})$。

### State-Space Graph Problems

**Wolf--goat--cabbage transport (`ALGO-BANK-39`).** 状态 $(S,s)$ 中 $S$ 是对岸物品集合、$s$ 是船夫所在岸；安全条件是没有船夫的一岸不能包含任何禁配对，船夫所在岸由其监督。每次选择当前岸至多 $k$ 个物品移动，移动后检查新的无人岸及另一岸的安全条件，再在状态图上 BFS。状态数至多 $2^{n+1}$，每状态枚举 $\sum_{i=0}^k\binom ni$ 个子集，直接时间为

$$
O\!\left(2^n n^2\sum_{i=0}^k\binom ni\right),
$$

空间为 $O(2^n)$；经典三件物品顺序为带山羊、带狼并带山羊返回、带卷心菜、最后带山羊。

**Tree centroid (`ALG24M-2`).** 后序 DFS 求 `subtree[v]`，删除 $v$ 后的最大分量大小为

$$
M(v)=\max\left(n-\operatorname{subtree}[v],\max_{c\text{ child of }v}\operatorname{subtree}[c]\right).
$$

扫描并返回 $M(v)\le n/2$ 的顶点；取 $M$ 最小顶点并沿大于 $n/2$ 的分量移动可证明其存在。时间和空间均为 $O(n)$。

**Max2Lin (`ALG24M-4`).** 对方程 $x_i=\alpha$ 或 $x_u+x_v=\beta$，决策版属于 NP。由 Max-Cut 归约：每条边 $(u,v)$ 变为 $x_u+x_v=1$，方程成立当且仅当端点位于不同割侧，满足方程数等于 cut size；阈值保持，故问题 NP-complete。

## Minimum Spanning Tree

### MST Definition and Cut/Cycle Properties

**PDF 原文：** (4) Minimum spanning tree

- **核心概念：** connected weighted undirected graph 的 spanning tree 含 $|V|-1$ 条边且无环；MST 使总权重最小。非连通图对应 minimum spanning forest。
- **正确性依据：** cut property 表明跨越任意 cut 的轻边是某棵 MST 的安全边；cycle property 表明环上的重边不必出现在某棵 MST 中。

### Prim Algorithm

**PDF 原文：** Prim Algorithm (KT 4.5,4.6)

- **核心概念：** 从一个顶点开始维护已加入集合 $S$，每次加入跨越 $(S,V\mathbin{\backslash} S)$ 的最轻边。
- **步骤/复杂度：** 用 priority queue 维护每个未加入顶点的最小 key；binary heap 实现约为 $O(|E|\log|V|)$，邻接矩阵朴素实现为 $O(|V|^2)$。

### Kruskal Algorithm and Modeling

**PDF 原文：** Kruskal Algorithm (KT 4.5,4.6)

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

**PDF 原文续：** Can use MST to model and solve other problems

- **核心概念：** Kruskal 按边权递增处理边，只有当两端属于不同并查集时才加入；union-find 防止成环。
- **复杂度/应用：** 排序为 $O(|E|\log|E|)$，并查集操作近似线性；MST 可用于聚类、网络设计、连通代价和“删去最大边保留连通”的建模。

## Shortest Path

### Relaxation and Shortest-Path Structure

**PDF 原文：** (5) Shortest Path

- **核心概念：** 对边 $(u,v)$ 的 relaxation 检查 $d[v]>d[u]+w(u,v)$；最短路的前缀仍是最短路，可用 predecessor 重建路径。
- **性质：** 若 $d$ 满足所有边的 triangle inequality $d[v]\le d[u]+w(u,v)$ 且源点距离正确，则可作为最短距离证书；不可达点保留 $+\infty$。

### Dijkstra Algorithm

**PDF 原文：** Dijkstra Algorithm (KT 4.4)

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** 在所有边权非负时，每轮选取当前 tentative distance 最小的未确定顶点并永久确定。
- **复杂度/步骤：** priority queue 取最小值并松弛出边；binary heap 约为 $O((|V|+|E|)\log|V|)$。非负权保证已确定顶点不会被更短路径改写。

### Bellman--Ford Algorithm

**PDF 原文：** Bellman-Ford Algorithm (KT 6.8,6.9)

- **核心概念：** 反复遍历全部边 $|V|-1$ 次，允许负权边；再遍历一次若仍能松弛，则从源点可达负环存在。
- **复杂度/步骤：** 时间 $O(|V||E|)$，空间 $O(|V|)$；可提前在某轮无更新时停止。负环可使最短距离不存在。

### Shortest-Path Modeling

**PDF 原文：** Can use Shortest Path to model and solve other problems

- **核心概念：** 将选择、资源或状态编码为顶点，将一次合法转移编码为边，边权表示代价；目标变成源到目标的最短路。
- **方法/边界：** 多源最短路可增加超级源点；恰好步数可扩展状态 $(v,k)$；负权可用 Bellman--Ford，非负权可用 Dijkstra。

## Dynamic Programming

### DP Modeling Principles

**PDF 原文：** (6) Dynamic Programming (KT Ch.6, CLRS Ch.15)

**PDF 原文续：** Can use DP to solve problems.

- **核心概念：** dynamic programming（DP）利用 optimal substructure 和 overlapping subproblems；状态必须包含足够信息，使未来与过去条件独立。
- **步骤：** 定义状态、写 recurrence、确定 base case、选择 top-down memoization 或 bottom-up 填表、记录 decision 以重建方案。
- **复杂度：** 通常为“状态数 × 每状态转移数”；必须区分输入数值大小与数值本身，避免把伪多项式复杂度误写成多项式。

### Common DP Patterns

- **核心概念：** 常见模式包括 interval/sequence DP、knapsack、edit distance、DAG longest path 和 subset/state-compression DP。
- **公式/步骤：** 先明确“最后一步”或“最后一个分割点”，再枚举它；滚动数组可把空间从 $O(nm)$ 降到 $O(m)$，但要保证覆盖顺序不破坏依赖。

### Sequence and Interval DP

**Longest palindromic subsequence (`ALGO-BANK-3`, `PER14S-1`).** 对子串 $x_i\cdots x_j$，令 $P[i,j]$ 为其中最长回文子序列长度，空区间为 $0$，且 $P[i,i]=1$。对 $i<j$：

$$
P[i,j]=
\begin{cases}
\max\{2+P[i+1,j-1],P[i+1,j],P[i,j-1]\},&x_i=x_j,\\
\max\{P[i+1,j],P[i,j-1]\},&x_i\ne x_j.
\end{cases}
$$

按区间长度递增填表并保存选择即可回溯子序列；状态数为 $O(n^2)$，时间为 $O(n^2)$，只求长度时空间可滚动到 $O(n)$。

**Matrix-chain multiplication (`ALGO-BANK-4`).** 若 $A_i$ 的维度为 $p_{i-1}\times p_i$，令 $C[i,j]$ 为计算 $A_i\cdots A_j$ 的最小标量乘法次数：

$$
C[i,i]=0,\qquad
C[i,j]=\min_{i\le k<j}\{C[i,k]+C[k+1,j]+p_{i-1}p_kp_j\}.
$$

最后一次乘法必在某个 $k$ 处分割；按区间长度递增计算并记录 split point，时间为 $O(n^3)$、空间为 $O(n^2)$。

**Edit distance (`ALGO-BANK-6`).** 令 $D[i,j]$ 为前缀 $x_1\cdots x_i$ 变为 $y_1\cdots y_j$ 的最少插入、删除、替换次数：

$$
D[0,j]=j,\qquad D[i,0]=i,
$$

$$
D[i,j]=\min\left\{D[i-1,j]+1,\ D[i,j-1]+1,\ D[i-1,j-1]+[x_i\ne y_j]\right\}.
$$

按 $i+j$ 递增填表，保存操作指针即可回溯编辑序列；时间为 $O(mn)$，完整回溯空间为 $O(mn)$，只求距离时可用两行降为 $O(\min\{m,n\})$。

**LCS with linear space (`ALGO-BANK-9`).** 普通 LCS 状态为

$$
L[i,j]=
\begin{cases}
L[i-1,j-1]+1,&A_i=B_j,\\
\max\{L[i-1,j],L[i,j-1]\},&A_i\ne B_j,
\end{cases}
$$

并令 $L[0,j]=L[i,0]=0$。Hirschberg 在 $A$ 的中点 $q=\lfloor m/2\rfloor$ 分成 $A_L,A_R$，用两行 DP 求 $A_L$ 与 $B$ 各前缀的长度 $F[j]$，反向求 $A_R$ 与各后缀的长度 $G[j]$，选择

$$
j^*\in\arg\max_{0\le j\le n}\{F[j]+G[j]\}
$$

并递归处理 $(A_L,B_{1:j^*})$ 与 $(A_R,B_{j^*+1:n})$。允许 $j^*=0$ 或 $j^*=n$；空串返回空序列，单字符（或常数大小）子问题直接检查匹配字符。总时间为 $O(mn)$，工作空间为 $O(m+n)$。

### DAG, Label-Constrained, and Monge DP

**Longest path in a DAG (`ALGO-BANK-1`, `ENT26-A1`).** 先求拓扑序。给定源点 $s$ 和边权 $w$，令 $d[s]=0$、其余为 $-\infty$，按拓扑序执行

$$
d[v]\leftarrow\max\{d[v],d[u]+w(u,v)\}
$$

并保存 predecessor；$d[t]=-\infty$ 当且仅当不存在 $s\to t$ 路径。拓扑排序和松弛总时间为 $O(|V|+|E|)$，空间为 $O(|V|)$。

无指定源点且按边数计长时，令所有 $d[v]=0$，把每条边的松弛写成 $d[v]\leftarrow\max\{d[v],d[u]+1\}$，再取最大终点；这表示允许任意起点。一般有向图要求 simple longest path 时，DAG DP 不适用。对 $n$ 个顶点的 Directed Hamiltonian Path 实例直接使用同一图，并询问最长简单路径是否至少有 $n-1$ 条边：简单路径最多有 $n-1$ 条边，达到该值当且仅当经过所有顶点。因此优化问题为 NP-hard，该阈值判定版属于 NP-complete。

**Label-constrained path and Viterbi (`ALGO-BANK-5`, `PER23S-ALG5`).** 给定起点 $v_0$ 和标签序列 $(\sigma_1,\ldots,\sigma_k)$，令 $R_i(v)$ 表示恰匹配前 $i$ 个标签且到达 $v$ 的路径是否存在：

$$
R_0(v_0)=\mathrm{true},\quad R_0(v)=\mathrm{false}\ (v\ne v_0),
$$

$$
R_i(v)=\bigvee_{(u,v)\in E,\,\ell(u,v)=\sigma_i}R_{i-1}(u).
$$

记录前驱；第 $k$ 层无真状态时返回 `NO-SUCH-PATH`。若边概率为 $p(u,v)$，只在可达前驱上进行概率 DP（不可达状态可设 $Q_i(v)=-\infty$）：

$$
Q_0(v_0)=1,\qquad Q_i(v)=\max_{\substack{(u,v):\ell(u,v)=\sigma_i\\R_{i-1}(u)=\mathrm{true}}}Q_{i-1}(u)p(u,v),
$$

最后只在 $R_k(v)=\mathrm{true}$ 的状态中取最大 $Q_k(v)$。时间为 $O(k|E|)$，完整表和前驱空间为 $O(k|V|)$。

**Monge row minima (`ALGO-BANK-11`, `PER14S-2`, `PER20S-A1`).** 若 $A$ 满足 $i<k,j<l$ 时

$$
A[i,j]+A[k,l]\le A[i,l]+A[k,j],
$$

则各行最左最小值的列号单调不降。对中间行在当前列区间扫描得到最小列 $q$，上半部分只需搜索不超过 $q$ 的列，下半部分只需搜索不小于 $q$ 的列；divide-and-conquer 求所有行最小值的时间为 $O(m+n\log m)$、空间为 $O(m)$，SMAWK 可达 $O(m+n)$。

### Geometric and Game DP

**Maximum-area polygon (`ALGO-BANK-2`, `PER14S-5`).** 将圆周点按角度排序。枚举圆周序最小的选中点作为 root，沿相应的展开圆周序只向后选择，并用

$$
D[2,j]=0,\qquad D[q,j]=\max_{i<j}\{D[q-1,i]+\operatorname{area}(r,p_i,p_j)\},
$$

其中 $\operatorname{area}(r,p_i,p_j)=\tfrac12|\det(p_i-r,p_j-r)|$。取 $q=m$ 的状态并以 root 闭合多边形；记录前驱回溯顶点。枚举 root 的直接实现时间为 $O(n^4)$、空间为 $O(n^2)$。

**Generalized stick game (`ALGO-BANK-10`, `PER20S-A4`).** 对取法集合 $S$，令 $W[0]=\mathrm{false}$，并对 $i\ge1$ 定义

$$
W[i]=\bigvee_{s\in S,\,s\le i}\neg W[i-s].
$$

按 $i$ 递增填表；存在一步把对手送到必败态时当前状态为胜，否则为败。时间为 $O(n|S\cap[1,n]|)$、空间为 $O(n)$；固定取法集合时为 $O(n)$ 时间，按堆数 $n$ 计是伪多项式。

**Pyramid two-path DP (`ALG24M-6`).** 令第 $i$ 层第 $j$ 个数为 $a_{i,j}$，状态 $D_i(j,k)$ 表示 Alice 位于 $j$、Bob 位于 $k$ 时两条路径访问过的数的并集最大总和。前驱分别只能为 $j-1,j$ 与 $k-1,k$（越界忽略），当前增量为

$$
a_{i,j}+a_{i,k}-\mathbf1_{j=k}a_{i,j}.
$$

将该增量加到 $\max_{j'\in\{j-1,j\},\,k'\in\{k-1,k\}}D_{i-1}(j',k')$ 上即得 $D_i(j,k)$。
初值 $D_1(1,1)=a_{1,1}$，不可达状态为 $-\infty$；逐层滚动计算，最后取 $\max_jD_n(j,j)$，因为两人必须在末层同一位置相遇。时间为 $O(n^3)$，滚动空间为 $O(n^2)$。

**Power-of-$c$ coin change (`ALGO-BANK-13`).** 面额为 $1,c,c^2,\ldots,c^k$ 且 $c>1$ 时，从最大面额向下取整：对当前余数 $r$ 取 $q_i=\lfloor r/c^i\rfloor$ 枚 $c^i$，再令 $r\leftarrow r\bmod c^i$。这是 $n$ 的 base-$c$ 表示。对每个非最高层 $i<k$，若某个表示含至少 $c$ 枚 $c^i$，可用一枚 $c^{i+1}$ 替换并减少 $c-1$ 枚硬币；因此逐位 greedy 最优。扫描 $k+1$ 种面额的时间为 $O(k)$，额外空间为 $O(1)$。

**Recurrences (`ALGO-BANK-8`).** 对 $T(n)=aT(n/b)+f(n)$，令 $p=\log_b a$；在标准 regularity 条件下，$f(n)=O(n^{p-\varepsilon})$ 时 $T(n)=\Theta(n^p)$，$f(n)=\Theta(n^p)$ 时 $T(n)=\Theta(n^p\log n)$，而 $f(n)=\Omega(n^{p+\varepsilon})$ 且满足 regularity 时 $T(n)=\Theta(f(n))$。因此 $T(n)=2T(n/2)+n\log n=\Theta(n\log^2n)$。对 $T(n)=2T(\sqrt n)+\log n$，令 $m=\log_2n$、$S(m)=T(2^m)$，则 $S(m)=2S(m/2)+m=\Theta(m\log m)$，所以 $T(n)=\Theta(\log n\,\log\log n)$。

**Unit-time deadline scheduling (`ALGO-BANK-12`, `PER23S-ALG12`).** 每个任务处理时间为 $1$、截止期为整数 $d_i$、未按时完成罚金为 $w_i$。最小化罚金等价于最大化按时任务权重。按 $w_i$ 非递增处理任务；可行时将任务放入不晚于 $d_i$ 的最晚空闲时隙。令 $\bar d_i=\min\{d_i,n\}$，只需维护时隙 $1,\ldots,n$，并以哨兵 $0$ 表示没有可用时隙；若 $\bar d_i\le0$，任务没有可行时隙。用 disjoint-set 维护每个时隙左侧最近空位，截止期可行集合的 matroid 性质或交换论证给出最优性。排序和并查集时间为 $O(n\log n)$，空间为 $O(n)$。

**Preemptive scheduling (`ALGO-BANK-14`).** 允许抢占且目标为最小化 $\sum_iC_i$ 时使用 SRPT：每个时刻从已释放且未完成任务中选择剩余处理时间最小者；新任务剩余量更短时立即抢占。若堆为空则机器空闲至下一个 release event。按释放事件和完成事件用 min-heap 模拟；交换论证或 $\sum_iC_i=\int_0^\infty N(t)\,dt$ 证明正确性。时间为 $O(n\log n)$，空间为 $O(n)$。

## Greedy Algorithms

### Greedy Correctness

**PDF 原文：** (7) Greedy Algorithms (KT Ch.4, CLRS Ch.16)

- **核心概念：** greedy algorithm 每步选择当前看起来最优的动作，希望形成全局最优；需要证明 greedy-choice property 和 optimal substructure。
- **证明方法：** 常用 exchange argument、stays-ahead argument 或 cut property；反例足以说明一个贪心规则不正确。

### Interval Scheduling

**PDF 原文：** Interval scheduling (KT 4.1)

- **核心概念：** 在区间互不重叠的约束下最大化选择数量；按最早结束时间排序并每次选可行的最早结束区间。
- **正确性/复杂度：** exchange argument 可将任一最优解的第一个区间替换为最早结束区间；排序后扫描为 $O(n\log n)$。

**Interval-graph independent set (`PER14S-3`).** 将区间图顶点写成区间 $I_i=[\ell_i,r_i]$，按 $r_i$ 非递减排序并反复选择与已选区间不相交且右端点最早者。闭区间的兼容条件为 $\ell_i>\texttt{last}$，半开区间为 $\ell_i\ge\texttt{last}$。交换论证把最优解的首区间替换为该最早结束区间，故算法得到 maximum independent set，时间为 $O(n\log n)$。

**Interval-scheduling implementation (`ALG24M-1`).** 排序后维护 `lastFinish`；依次选择满足兼容条件的区间并更新边界。半开区间 $[s,f)$ 使用 $s\ge\texttt{lastFinish}$，空区间 $[t,t)$ 可加入且不增加边界；闭区间使用 $s>\texttt{lastFinish}$。

**Multiple-interval scheduling (`ALGO-BANK-20`, `PER20S-A3`).** 每个 job 需要一组彼此不交的时间区间。由 Maximum Independent Set 归约：为原图每条边建立唯一公共区间 $I_e$，为每个顶点建立私有区间 $J_v$；job $v$ 需要 $J_v$ 及所有 incident 的 $I_e$。两个 job 冲突当且仅当对应顶点相邻，因此可同时处理的 job 集合恰为 independent set。给定 job 子集可多项式验证，故判定问题为 NP-complete。

### Scheduling to Minimize Lateness

**PDF 原文：** Scheduling to minimize lateness (KT 4.2)

- **核心概念：** 每个作业有处理时间 $p_j$ 和截止期 $d_j$，目标最小化最大迟延 $L_{\max}=\max_j\max(0,C_j-d_j)$。
- **算法/证明：** 按截止期 earliest-deadline-first（EDD）排序；相邻交换证明任何逆序对都可交换而不增大最大迟延。总时间主要为排序的 $O(n\log n)$。

### Huffman Codes

**PDF 原文：** Huffman codes (KT 4.8)

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** 对带频率符号构造前缀码，使加权编码长度最小；反复合并频率最小的两个节点。
- **PDF 原文：** 对编码 $r$，加权长度为 $\operatorname{len}(r)=\sum_{x\in S}f_x|r(x)|$；令 $p_x=f_x/\sum_yf_y$、以 2 为底的熵为 $H_2=-\sum_x p_x\log_2p_x$。最优二进制 prefix code（包括 Huffman）满足 $H_2\le L_H< H_2+1$，其中 $L_H=\sum_xp_x|r_H(x)|$。
- **目标函数：** Huffman 树最小化所有符号的加权码长 $\sum_x f_x|r(x)|$；若 $f_x$ 不是概率，先除以总频率得到 $p_x$ 再使用熵公式。
- **步骤/复杂度：** 用 min-heap 取两个最小频率并插回和节点；$n$ 个符号总时间 $O(n\log n)$。树的左右交换不影响总代价。

## Divide and Conquer

### Quicksort as Divide and Conquer

**PDF 原文：** (8) Divide and Conquer

**PDF 原文续：** Quick-sort (CLRS Ch.7)

- **核心概念：** partition 将问题拆为 pivot 左右两个子问题；子问题只需排序，不需要 merge。
- **复杂度：** 平衡划分满足 $T(n)=2T(n/2)+\Theta(n)=O(n\log n)$；极端划分为 $O(n^2)$，随机化获得期望 $O(n\log n)$。

### Mergesort and Variants

**PDF 原文：** Merge-sort and variants (KT 5.1, 5.3)

- **核心概念：** merge sort 先递归解决子数组，再线性合并；可扩展为 external sorting、counting inversions 等变体。
- **复杂度/应用：** 稳定 $O(n\log n)$ 排序；统计逆序对时在 merge 阶段累加右侧剩余元素数量，仍保持 $O(n\log n)$。

### Closest Pair

**PDF 原文：** Closest Pair：find the closest pair of points in $n$ points, $O(n\log n)$。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **定义：** 给定平面点集，求欧氏距离最小的两个不同点。
- **算法：** 按 $x$ 坐标在中线处分成左右两半，递归得到 $\delta_L,\delta_R$，令 $\delta=\min\{\delta_L,\delta_R\}$。只需检查中线两侧宽度为 $\delta$ 的 strip；按 $y$ 坐标排列后，每个点只需与常数个后继点比较，题源记为至多 $11$ 个候选点。
- **复杂度：** 合并阶段为 $O(n)$，递推式 $T(n)=2T(n/2)+O(n)$，总时间 $O(n\log n)$，辅助空间为 $O(n)$。

### Linear-Time Selection

**PDF 原文：** Pivot Selection：divide into $n/5$ groups, find each median, find the median of medians, partition, and recurse；$T(n)=T(n/5)+T(7n/10)+O(n)$, $O(n)$ time。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`

- **算法：** 将元素分成至多五个一组，求每组中位数；递归求这些中位数的中位数作为 pivot；围绕 pivot 做 partition，再递归进入包含目标秩的一侧。
- **复杂度：** 每轮分组、求中位数和 partition 为 $O(n)$；至少固定比例元素被排除，满足 $T(n)=T(n/5)+T(7n/10)+O(n)$，因此选择第 $k$ 小元素的时间为 $O(n)$。

### FFT Polynomial Multiplication (`ALGO-BANK-24`, `PER23S-ALG24`)

**PDF 原文：** FFT $O(n\log n)$ algorithm for polynomial multiplication；$A(x)=A_{\mathrm{even}}(x^2)+xA_{\mathrm{odd}}(x^2)$。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`

- **算法：** 对次数小于 $n$ 的多项式在 $2n$ 次单位根 $x_j=e^{2\pi i j/(2n)}$ 上求值，逐点相乘，再用 inverse FFT 从点值恢复系数。递归使用偶数项和奇数项分解

  $$
  A(x)=A_{\mathrm{even}}(x^2)+xA_{\mathrm{odd}}(x^2).
  $$

- **复杂度：** 一次长度 $O(n)$ 的 FFT 乘法为 $O(n\log n)$；求 $\prod_{i=1}^n(a_i x+b_i)$ 时用平衡乘积树合并线性因子，各层总次数为 $O(n)$，总时间为 $O(n\log^2 n)=o(n^2)$。

### Solving Recurrences

**PDF 原文：** Solving recurrence (KT 5.2, CLRS 4.3)

- **核心概念：** recurrence 描述递归算法成本或解的结构；可用 substitution、recursion tree、Master theorem 分析。
- **公式/步骤：** 对 $T(n)=aT(n/b)+f(n)$ 比较 $f(n)$ 与 $n^{\log_ba}$；不匹配时回到递归树或 Akra--Bazzi 等方法。

## Hash Tables

### Hashing and Collision Resolution

**PDF 原文：** (9) Hash Table (CLRS Ch.11)

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** hash table 用 $h(k)$ 将 key 映射到数组位置；碰撞必须通过 chaining 或 open addressing 处理。
- **PDF 原文：** universal hash family $\mathcal H$ 满足对任意不同 $u,v$，$\Pr_{h\in\mathcal H}[h(u)=h(v)]\le 1/m$，其中 $m$ 是桶数。一个标准构造是在素数模数 $p$ 下取

  $$
  h_{a,m}(x)=\left(\sum_{i=1}^{r}a_i x_i\pmod p\right)\pmod m.
  $$

- **两级完美哈希：** 对静态 key 集合，第一级将键分桶 $B_i=\{x:h_{a,m}(x)=i\}$；在随机一级哈希下，$\mathbb E[\sum_i|B_i|^2]=O(n)$，再为每个桶建立二级表，可实现期望线性空间和 $O(1)$ 最坏查询。动态更新需要额外的重建策略。
- **复杂度/假设：** 在简单均匀散列和负载因子 $\alpha= n/m$ 受控时，查找/插入/删除期望 $O(1)$；最坏可能退化为 $O(n)$。

### Hash Table Applications

**PDF 原文：** know what is a hash table and how to use it in applications.

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** 哈希适合 membership、去重、计数、索引和将对象映射到状态；设计 key 时要保证等价对象哈希相同。
- **Bloom filter：** 使用 $m$ 位数组和 $k$ 个哈希函数。插入元素时将对应的 $k$ 个位置置为 $1$；查询时只要有一个位置为 $0$ 即可判定不在集合中，若所有位置均为 $1$ 则只能判定“可能在集合中”。
- **方法/边界：** 需要可恢复顺序时配合数组或有序结构；对抗性输入可能导致碰撞攻击，随机化 hash 或更强结构可缓解。

## Matching

### Maximum Matching Definition

**PDF 原文：** (10) Matching

**PDF 原文续：** Definition of max matching problem and know the fact that it can be solved in poly-time

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`

- **核心概念：** matching 是边两两不共享端点的集合；maximum matching 最大化边数，maximal matching 只表示无法局部加入边，二者不同。
- **术语：** matching number 是最大匹配的边数；perfect matching 覆盖图中的每个顶点；$M$-alternating path 的边交替属于 $M$ 与 $E\mathbin{\backslash} M$；$M$-augmenting path 是两端都未被 $M$ 覆盖的 alternating path。
- **增广步骤：** 找到 $M$-augmenting path $P$ 后执行 $M\leftarrow M\triangle E(P)$，使匹配边数增加 1；二分图中反复寻找增广路，直到不存在增广路，即得到 maximum matching。
- **性质：** 二分图 matching 可通过 augmenting path 在多项式时间求解；Berge 定理说明不存在增广路当且仅当 matching 最大。
- **PDF 原文：** Hall's Theorem：二分图 $G=(A,B,E)$ 存在覆盖 $A$ 的 matching，当且仅当对所有 $S\subseteq A$ 都有 $|N(S)|\ge |S|$。
- **Notebook 原文：** 对二分图 $G=(X\cup Y,E)$ 和 $S\subseteq X$，令 $\Gamma(S)\subseteq Y$ 为 $S$ 中顶点的邻居集合。Hall 条件为 $|\Gamma(S)|\ge |S|$ 对所有 $S\subseteq X$；它等价于存在覆盖 $X$ 的 matching。当 $|X|=|Y|$ 时，这才等价于 perfect matching。
- **判定：** 将矩阵或配对关系建成二分图后，若最大 matching 饱和左侧 $X$，则存在所需的一一匹配；Hall 条件是其存在性刻画。

**Short augmenting-path approximation (`ALGO-BANK-15`).** 对匹配 $M$ 和最大匹配 $M^*$，对称差图的每个分量是交替环或交替路。若增广路长度为 $2\ell+1$，其中 $M$ 有 $\ell$ 条边、$M^*$ 有 $\ell+1$ 条边。若 $M$ 没有长度小于 $2t+1$ 的增广路，则 $\ell\ge t$，从而逐分量相加得到

$$
|M|\ge\frac{t}{t+1}|M^*|.
$$

### Non-Bipartite Matching

**PDF 原文：** Know the fact that non-bipartite graph matching can be solved in poly-time.

**PDF 原文续：** (details not required)

- **核心概念：** 一般图 maximum matching 也存在多项式时间算法（如 Edmonds blossom algorithm）；考试重点是可解事实和建模，不要求实现细节。
- **边界：** 奇环会破坏简单的二分图交替搜索，需要 blossom contraction 等处理；不能把二分图算法未经说明地推广。

### Matching-Based Modeling

**PDF 原文：** Can use matching to model and solve other problems

- **核心概念：** 将每个候选配对建成一条边，用 matching 表示资源不能重复使用的约束；加权版本优化配对收益或代价。
- **步骤：** 明确顶点代表的对象、边代表的可行关系、目标函数和额外容量；必要时拆点或加入 dummy vertices。

## Flow

### Maximum Flow Definition

**PDF 原文：** (11) Flow

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

**PDF 原文续：** Definition of max flow problems and know the fact that it can be solved in poly-time

- **核心概念：** flow network 有源点 $s$、汇点 $t$ 和容量 $c(u,v)$；流满足 capacity constraint 和 flow conservation，目标最大化 $|f|$。
- **公式/性质：** $|f|=\sum_{(s,v)}f(s,v)-\sum_{(v,s)}f(v,s)$；残量网络中可沿正残量边增广。
- **PDF 原文：** 对 cut $C=(C_s,C_t)$，$V(C)=\sum_{u\in C_s,v\in C_t}c_{u,v}$；任意 flow 满足 $v(f)\le V(C)$。
- **残量网络：** 原边 $(u,v)$ 的正向残量为 $c(u,v)-f(u,v)$，反向边 $(v,u)$ 的残量为 $f(u,v)$；两者共同表示可增广或取消的流量。

### Max-Flow Algorithms and Polynomial Solvability

**PDF 原文：** know the fact that it can be solved in poly-time

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** Ford--Fulkerson 反复寻找增广路；若容量为整数，每次增广至少增加一个整数单位。Edmonds--Karp 用 BFS 选最短增广路。
- **PDF 原文：** Ford--Fulkerson 在整数容量下的时间可写为 $O(|E|\sum_e c_e)$；使用 BFS 选增广路的 Edmonds--Karp 版本具有独立的多项式界。
- **复杂度：** Edmonds--Karp 为 $O(|V||E|^2)$；更快算法存在，但考纲核心是 max flow 可多项式时间求解。

### Max-Flow/Min-Cut Theorem

**PDF 原文：** Max flow and min cut theorem (KT 7.2)

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** 任意 flow value 不超过任意 $s$--$t$ cut capacity；最大流值等于最小割容量。
- **公式：** $\displaystyle \max_{s\text{-}t\ \mathrm{flow}\ f}v(f)=\min_{\mathrm{cut}\ C}V(C)$。
- **证明/应用：** 增广算法终止且残量图中 $t$ 不可达时，从残量可达集合得到最小割；可用于瓶颈识别、可行性证书和二分图 matching。

**Unique minimum cut (`PER22F-FOCS2`).** 求一次最大流，在最终 residual graph 中令 $R_s$ 为从 $s$ 可达的顶点集，令 $R_t$ 为能沿 residual arcs 到达 $t$ 的顶点集（从 $t$ 在反向 residual graph 搜索）。任意最小割 source side $S$ 满足

$$
R_s\subseteq S\subseteq V\mathbin{\backslash} R_t.
$$

若一个 source side 没有 residual arc 向外离开，则其正向割边都已饱和、反向跨割边流量为零，故割容量等于最大流值。由此 $R_s$ 与 $V\mathbin{\backslash} R_t$ 都是最小割 source side；最小割唯一当且仅当 $R_s=V\mathbin{\backslash} R_t$。使用 Edmonds--Karp 时总时间为 $O(|V||E|^2+|V|+|E|)$。

### Stochastic Matching

**`ALG22F-11`.** 每条边 $e$ 独立存在概率 $p_e$，探测后若存在则必须加入 matching，顶点 $i$ 最多探测 $t_i$ 条边。令 $y_e$ 为探测概率、$x_e=p_ey_e$ 为成功匹配概率，LP 为

$$
\max\sum_ex_e,\qquad
\sum_{e\in\delta(i)}y_e\le t_i,\qquad
\sum_{e\in\delta(i)}x_e\le1,\qquad
x_e=p_ey_e,\quad 0\le y_e\le1.
$$

对于任意自适应策略，令

$$
y_e=\Pr[e\text{ 被探测}],\qquad
x_e=\Pr[e\text{ 被探测且存在}]=p_ey_e,
$$

其中未探测边的存在性与此前观察独立。每次执行在顶点 $i$ 至多探测 $t_i$ 条 incident 边，且至多成功匹配其中一条；取期望得 $\sum_{e\in\delta(i)}y_e\le t_i$、$\sum_{e\in\delta(i)}x_e\le1$，而 $\sum_ex_e$ 正好是期望匹配数，所以该 LP 是任意自适应策略的上界。令 $\alpha=4$，在随机排列中以概率 $y_e/\alpha$ 探测边。对固定边 $e=uv$，任一端点的其他 incident 边先于 $e$ 的概率为 $1/2$，故先前成功匹配该端点的概率至多

$$
\sum_{f\ne e} \frac{x_f}{2\alpha}\le\frac1{2\alpha}=\frac18.
$$

先前探测次数的期望至多为 $t_i/(2\alpha)$，由 Markov 不等式，patience 在该端点耗尽的概率也至多为 $1/(2\alpha)=1/8$。对两个端点的四个坏事件作 union bound，得到 $\Pr[I_e]\ge1-4/(2\alpha)=1/2$；排列、探测 coin 和边 $e$ 的存在性独立于 $I_e$。于是

$$
\mathbb E|M|\ge\sum_e p_e\frac{y_e}{\alpha}\Pr[I_e]
\ge\frac18\,\mathrm{LP}.
$$

LP 求解及探测模拟均为多项式时间。

### PER22F-NET6 Source Scope

`PER22F-NET6` 在题单中涉及 NP 定义、渐近符号、阶乘递推、排序数组固定点二分和 MST 环性质；这些内容分别由 Complexity、Divide and Conquer、Sorting 和 MST 条目覆盖，不把 NET6 误作 max-flow 来源。

### Minimum-Cost Matching and Flow Modeling

**PDF 原文：** Know the fact that min-cost matching can be solved in poly-time (KT 7.13) (details not required)

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`

**PDF 原文续：** Can use matching to model and solve other problems (e.g., KT 7.5-7.12)

- **核心概念：** 通过 source--left--right--sink 网络可把二分图 matching 转成 flow；边成本可表示配对代价，minimum-cost flow/assignment 在多项式时间可解。
- **步骤/边界：** 设置容量 1 控制每个实体最多匹配一次；用费用和流量表达总目标；需要恰好匹配时加入需求或惩罚 dummy 边。
- **PDF 原文：** edge-disjoint paths 可直接建成 max flow；`ALG25F-3` 的内部 vertex-disjoint paths 将每个内部顶点 $v$ 拆成容量为 $1$ 的边 $v_{\mathrm{in}}\to v_{\mathrm{out}}$，原边按允许方向连接，最大流的整数分解给出路径族。带下界的 circulation 满足 $l_e\le f_e\le u_e$ 与 $f^+(v)-f^-(v)=d_v$，令

  $$
  f'_e=f_e-l_e,\qquad
  d'_v=d_v-\left(\sum_{e\in\delta^+(v)}l_e-\sum_{e\in\delta^-(v)}l_e\right),
  $$

  后转成无下界的供需流；连接超级源汇并检查是否可发送满额供需流，即可判定 circulation 可行性。该下界变换与 `PER22F-FOCS2`、`ALG22F-11` 的 flow-feasibility 建模共享同一供需流模板。
- **最小费用：** 给定 flow $F$ 的费用为 $C(F)=\sum_{e\in E}c_eF_e$；在 residual graph 上允许反向弧以改进费用，整数容量下可取整数最优流。

**Exactly-$k$ minimum-cost bipartite matching (`ALGO-BANK-35`, `PER14S-4`, `PER20S-A2`).** 源点连左侧顶点、原图边从左到右、右侧顶点连汇点，所有容量均为 $1$，原图边费用为 matching cost。发送恰好 $k$ 单位流；整数流恰对应 $k$ 条匹配边，若最大流小于 $k$ 则无可行解，否则 minimum-cost $k$-flow 可在多项式时间求解。

## Basic Linear Programming

### Linear Program Definition

**PDF 原文：** (12) Basic Linear Programming (CLRS Ch. 29)

**PDF 原文续：** Know what is a linear program

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **核心概念：** linear program（LP）在线性目标函数下优化线性等式/不等式约束，例如 $\max c^Tx$ subject to $Ax\le b$、$x\ge0$。
- **标准形式：**

  $$
  \begin{aligned}
  &\max\quad c^Tx\\
  &\text{s.t.}\quad Ax\le b,\\
  &\phantom{\text{s.t.}\quad}x\ge0.
  \end{aligned}
  $$

- **自由变量：** 若 $x_j$ 无非负限制，可写成 $x_j=x'_j-x''_j$，其中 $x'_j\ge0$ 且 $x''_j\ge0$，从而转化为非负变量。
- **性质：** 可行域是 polyhedron；在可行且有限最优值被取得的标准非负 LP 中，至少有一个最优 basic feasible/extreme-point 解。LP 的变量通常允许连续取值，整数限制会改变问题类别。

### LP Modeling and Duality

- **核心概念：** 把资源、需求、容量和选择表示为变量及线性约束；dual 给出资源价格和最优值的上/下界解释。
- **方法/边界：** 先确定变量含义和单位，再写目标与约束；检查符号方向、维度和可行性。线性规划可用多项式时间算法求解其精度版本。
- **PDF 原文：** Linear Program $\min/\max\ c^Tx$ subject to $Ax\le b$；Simplex 的最坏时间为指数级，ellipsoid algorithm 为 weakly polynomial。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

### Simplex Method

**Notebook 原文：** `02_basic_algorithms/materials/notes_ChuhengZhang_2018/Summary_Algo.ipynb`。

- **松弛形式：** 将约束写成

  $$
  z=v+\sum_{j\in N}c_jx_j,\qquad
  x_i=b_i-\sum_{j\in N}a_{ij}x_j\quad(i\in B),
  $$

  并要求 $x_i\ge0$ 对所有 $i\in B\cup N$ 成立。$B$ 是基本变量集合，$N$ 是非基本变量集合。
- **基本解：** 将所有非基本变量设为 0，得到基本变量 $x_i=b_i$；若所有变量满足非负约束，则为基本可行解。
- **Pivot：** 选择 $e\in N$ 且 $c_e>0$ 作为进入变量；对满足 $a_{ie}>0$ 的基本变量计算 $b_i/a_{ie}$，取最小有限比值对应的 $l\in B$ 作为离开变量。将第 $l$ 个约束解出 $x_e$，再代入其他约束和目标式。集合更新为

  $$
  N'=(N\mathbin{\backslash}\{e\})\cup\{l\},\qquad B'=(B\mathbin{\backslash}\{l\})\cup\{e\}.
  $$

- **停止条件：** `initialize_simplex` 先构造基本可行解；若所有 $c_j\le0$（$j\in N$），当前基本可行解最优；若某个 $c_e>0$ 但所有 $a_{ie}\le0$，目标值无界。单纯形法的迭代次数依赖 pivot 规则，最坏情形不保证多项式时间。

## Approximation and Randomized Algorithms（题单补充/非 PDF 明列）

### Approximation Ratio and Reductions

- **核心概念：** 对最小化问题，算法解值 $A(I)$ 满足 $A(I)\le\rho OPT(I)$ 时称为 $\rho$-approximation；最大化问题对应 $A(I)\ge OPT(I)/\rho$。
- **步骤/证明：** 先给可行性，再建立与最优解的比较不等式；常用 LP relaxation、greedy charging、随机舍入或 reduction。

### Vertex Cover by LP Rounding

**PDF 原文：** Vertex Cover LP relaxation：$\min\sum_i w_i x_i$，$x_u+x_v\ge1$ for every edge；round $\tilde x_i<0.5$ to $0$ and $\tilde x_i\ge0.5$ to $1$，which is a $2$ approximation。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **线性规划：**

  $$
  \min\sum_{v\in V}w_vx_v,\qquad
  x_u+x_v\ge1\ ((u,v)\in E),\qquad
  0\le x_v\le1.
  $$

- **舍入与保证：** 取 $C=\{v:x_v\ge1/2\}$。每条边至少有一个端点进入 $C$，且 $w(C)\le2\sum_vw_vx_v\le2\,OPT$，因此得到 $2$-approximation。

### Set Cover Approximation

**PDF 原文：** Set Cover：$U$ 为元素集，$S_1,\ldots,S_m\subseteq U$ 有权重 $w_i$；按 $w_i/$(newly covered elements) 的最小值贪心。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **算法：** 令 $R$ 为尚未覆盖元素；每轮选择使 $w_i/|S_i\cap R|$ 最小的集合，删除其新覆盖元素，直到 $R=\varnothing$。
- **保证：** 若第 $t$ 轮新覆盖 $m_t$ 个、此前剩余 $n_t$ 个元素，则可用最优解对剩余元素的平均收费证明

  $$
  \frac{w_{i_{t+1}}}{m_{t+1}}\le\frac{OPT}{n_t}.
  $$

  因此总费用满足 $SOL\le OPT\cdot H_{|U|}=O(\log |U|)\,OPT$。

- **PDF 原文续：** LP rounding for SC：$\min\sum_i x_iw_i$，$\sum_{i:e\in S_i}x_i\ge1$ for every $e\in U$，$x_i\in[0,1]$；$\Pr[e\text{ is not covered}]=\prod_i(1-x_i)$。
- **随机舍入：** 对 LP 解 $\tilde x$ 独立选取集合 $i$，概率

  $$
  L=\max\{2,|U|\},\qquad p_i=\min\{1,2\ln L\,\tilde x_i\}.
  $$

  每个元素未覆盖的概率至多 $\exp(-2\ln L)=L^{-2}$；一次舍入全覆盖的概率至少 $1-|U|/L^2$。独立重复舍入直到全覆盖可保证可行输出；若采用固定次数 $R=O(\log(1/\delta))$，保留第一次全覆盖方案，并在全部失败时运行上述 deterministic greedy cover。对成功舍入方案，期望费用至多 $2\ln L\,OPT$；$L$ 的定义覆盖 $|U|=1$ 的边界。

**Random edge-endpoint vertex cover (`ALG23F-4`).** 每轮从尚未覆盖的边均匀选择一条，再均匀选择其一个端点加入 cover，直到所有边覆盖。加权版本没有常数近似：单边端点权重为 $1,W$ 时期望代价为 $(1+W)/2$，最优为 $1$，令 $W\to\infty$ 即得无界比值。无权版本若 $p_e$ 是边 $e$ 被选中的概率，则对每个顶点 $v$ 有 $\frac12\sum_{e\ni v}p_e\le1$，故 $\sum_{e\ni v}p_e\le2$；对最优 cover $C^*$，

  $$
  \mathbb E|C_{\mathrm{alg}}|=\sum_ep_e\le\sum_{v\in C^*}\sum_{e\ni v}p_e\le2|C^*|.
  $$

  算法始终输出可行 cover，因此是期望 $2$-approximation。

### Maximum Coverage (`ALGO-BANK-23`)

给定 ground set $U$、集合 $S_1,\ldots,S_m$ 和预算 $k$，选择至多 $k$ 个集合最大化并集大小。决策版增加阈值 $L_0$，询问是否存在至多 $k$ 个集合使并集大小至少 $L_0$；由 Set Cover 令 $L_0=|U|$ 可得 NP-completeness。$k=0$ 时直接返回空集；$k\ge1$ 时每轮选择对当前覆盖集新增元素最多的集合。若最优值为 $OPT$、第 $i$ 轮已覆盖 $G_i$，则

  $$
  G_{i+1}-G_i\ge\frac{OPT-G_i}{k},
  $$

  迭代得 $G_k\ge(1-(1-1/k)^k)OPT\ge(1-1/e)OPT$。直接扫描时间为 $O(kmn)$，空间为 $O(|U|+m)$；恰好 $k$ 的版本在 $k\le m$ 时可补入未选集合。

### Bounded-Size Weighted Hitting Set (`ALG24M-7`)

若每个非空约束集合 $B_i\subseteq A$ 满足 $|B_i|\le b$，建立

  $$
  \min\sum_{x\in A}w_xz_x,
  \qquad \sum_{x\in B_i}z_x\ge1,
  \qquad z_x\ge0.
  $$

取 LP 最优解并令 $H=\{x:z_x\ge1/b\}$。若某 $B_i$ 未被击中，则其 LP 总和严格小于 $|B_i|/b\le1$，矛盾；且

  $$
  w(H)\le b\sum_xw_xz_x\le b\,OPT.
  $$

空约束集使实例 infeasible；否则阈值舍入和 LP 求解均为多项式时间。

### Axis-Parallel Rectangle Packing (`ALGO-BANK-64`)

从 Bin Packing 决策实例构造每个宽 $x_i\in(0,1]$、高 $2$ 的小矩形，以及宽 $1$、高 $2k$ 的容器。若能装入 $k$ 个单位宽箱，就把小矩形排列在 $k$ 条高 $2$ 的水平带中。反向地，小矩形水平投影形成区间；投影相交的矩形必须在竖直方向分离，任一投影 clique 大小至多 $k$，区间图可用 $k$ 色着色，同色投影宽度总和至多 $1$，从而给出 $k$ 个 bins。故问题 NP-hard；给出矩形位置（及允许旋转时方向）可多项式验证边界和两两不相交，属于 NP。

### Mixed Bank Experiment and Isomorphism (`ALGO-BANK-50(a,b,c)`)

固定样本数 $N$ 和显著性阈值，双盲随机给被试 Coke 或 Pepsi，正确次数 $X\sim\operatorname{Bin}(N,1/2)$；真实准确率为 $1/2+\varepsilon$ 时 Chernoff 界要求 $N=O(\varepsilon^{-2}\log(1/\delta))$。图同构可枚举 $n!$ 个顶点双射并检查邻接关系，时间 $O(n!\,\operatorname{poly}(n))$。图同构属于 NP：证书为顶点双射 $\pi$，验证

  $$
  (u,v)\in E(G_1)\iff(\pi(u),\pi(v))\in E(G_2)
  $$

  对所有顶点对成立，检查时间为 $O(n^2)$；`FFFF/FFFFF` 的交互式 GNI 子问不在本范围。

### Metric $k$-Center

**PDF 原文：** $k$-center 在满足 $d(u,v)\ge0$、对称性和三角不等式的度量空间中最小化 $\max_{v\in V}d(v,C)$。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`

- **算法：** 猜测半径 $r$；令 $S=V,C=\varnothing$。当 $S\ne\varnothing$ 时任取 $v\in S$ 加入 $C$，并删除所有满足 $d(u,v)\le2r$ 的点。若 $|C|\le k$ 则接受，否则增大 $r$。
- **保证：** 当 $r\ge OPT$ 时，每次选出的中心至少覆盖一个最优簇；若贪心过程选出不超过 $k$ 个中心，所得最大距离至多 $2OPT$。

### Load Balancing on Identical Machines

**PDF 原文：** Load Balancing：$n$ jobs with processing times $t_j$ on $m$ machines; minimize the maximum load；the source gives a $1.5$ approximation.

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`

- **算法：** 将作业按处理时间非递增排序（LPT），依次把每个作业分配给当前负载最小的机器。
- **保证：** 对不排序的普通 list scheduling，设最后完成的作业为 $j$、其处理时间为 $p_j$，则

  $$
  C\le\frac{\sum_i p_i-p_j}{m}+p_j
  \le\left(2-\frac1m\right)OPT.
  $$

  LPT 的标准界为 $C\le(4/3-1/(3m))OPT\le 3OPT/2$，与题源给出的 $1.5$ 近似保证一致。

**Unrelated-speed load balancing (`ALGO-BANK-21`).** 有 $m$ 台速度 $1$ 的机器和 $k$ 台速度 $2$ 的机器；任务 $i$ 在两类机器上的处理时间分别为 $t_i,t_i/2$。把每个任务分配给使当前负载加该任务处理时间最小的机器。若最后完成任务为 $j$、makespan 为 $C$，速度加权平均给出

$$
C\le\frac{\sum_i t_i}{m+2k}+t_j.
$$

而 $OPT\ge\sum_i t_i/(m+2k)$ 且 $OPT\ge t_j/2$，故 $C\le3OPT$；直接实现时间为 $O(n(m+k))$、空间为 $O(m+k)$。

### Bounded-Degree Independent Set

**`ALG24M-5`.** 若最大度数为 $10$ 且顶点权重非负，重复选择当前权重最大的剩余顶点 $v$，加入 independent set 并删除 $N[v]$。每轮删除至多 $11$ 个顶点，且本轮删除权重总和至多 $11w_v$；各轮的 closed neighborhoods 不交，因此

$$
w(I_{\mathrm{greedy}})\ge\frac1{11}w(I^*).
$$

用最大堆实现的时间为 $O((|V|+|E|)\log|V|)$。

### Interval Packing and Profit Scheduling

**Interval packing (`ALGO-BANK-51`, PDF 未提供难度等级).** 对闭区间 $I_i=[a_i,b_i]$、权重 $c_i$ 和容量 $k$，令 $F=\min\{k,n\}$，将所有端点拆成 singleton endpoint atoms 与相邻端点间的 open cells。以 $x_i\in[0,1]$ 表示选择区间，对每个 atom $C$ 约束

$$
\sum_{i:C\subseteq I_i}x_i\le F.
$$

区间 incidence matrix 具有 consecutive-ones property，因而 totally unimodular，LP 顶点解为整数。对偶为

$$
\min F\sum_Cy_C+\sum_i z_i,
\qquad \sum_{C\subseteq I_i}y_C+z_i\ge c_i,
\qquad y_C,z_i\ge0.
$$

将 atom 排成时间节点，加入容量 $F$ 的 forward arcs 和容量 $1$、费用 $-c_i$ 的 interval arcs，发送 $F$ 单位 minimum-cost flow 即可求最大权解。无权时按 start time 扫描；维护 active 区间，只有 `end < start` 才移除，active 未满则接受；若新区间的结束点更早，则用它替换当前 active 中结束点最晚的区间，否则丢弃新区间。

**Profit scheduling with overlap capacity (`ALGO-BANK-16`).** 任务 $j$ 需连续区间 $[r_j,c_j]$、利润 $p_j$，任意时刻最多 $k$ 个任务。按所有端点建立时间节点，相邻节点间设容量 $k$、费用 $0$ 的 forward arc，每个任务设容量 $1$、费用 $-p_j$ 的 interval arc；发送 $F=\min\{k,n\}$ 单位 minimum-cost flow。任务 arc 的整数流表示选中任务，流分解给出可行 schedule，最大利润等于最小费用的相反数；网络规模为 $O(n)$。

### Max-Cut Randomized Rounding

**PDF 原文：** Max-cut Problem 2-approximation：每个顶点以概率 $1/2$ 放入两侧，并通过选择条件期望较大的一侧去随机化。

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **算法/保证：** 独立随机二染色时每条边以概率 $1/2$ 被割开，故 $\mathbb E[|\mathrm{Cut}|]=|E|/2\ge OPT/2$。逐顶点固定颜色时选择条件期望较大的一侧，可在多项式时间得到至少 $|E|/2$ 的确定性割，即最大化目标的 $1/2$-approximation（按比值约定为 $2$-approximation）。
- **局部改进：** 若某顶点翻转到另一侧可使割权增加，则执行该翻转；局部最优时每个顶点在本侧的内部 incident 权重不超过其跨割 incident 权重，求和得 $w(A,B)\ge\frac12\sum_{e\in E}w_e\ge\frac12OPT$。

### Randomized Algorithms and Expected Complexity

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`
- **核心概念：** randomized algorithm 使用随机位；Las Vegas 始终正确但时间随机，Monte Carlo 时间受控但可能出错。分析期望成本和成功概率。
- **公式/步骤：** 对指标变量 $I_A=\mathbf1_A$，有

  $$
  \mathbb E\left[\sum_iX_i\right]=\sum_i\mathbb E[X_i]
  $$

  而不要求独立；使用 linearity of expectation、indicator variables 和 Markov/Chernoff bounds。若 $X\ge0$，Markov inequality 为 $\Pr[X\ge t\mathbb E X]\le1/t$（$t>0$）。随机化 quicksort 的期望比较次数为 $O(n\log n)$。

### Concentration Inequalities

**PDF 原文：** Chernoff Bound for independent $X_i\in[0,1]$ and Hoeffding Bound for independent $X_i\in[a_i,b_i]$。`ALG24F-1` also uses these standard concentration foundations.

**课件来源：** `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_1.pdf`; `02_basic_algorithms/materials/course_Algorithm Design (Jian Li)/AD_cheatsheet_2.pdf`

- **Chernoff：** 令 $X=\sum_iX_i$、$\mu=\mathbb E[X]$，对 $0<\delta<1$，

  $$
  \Pr[X>(1+\delta)\mu]\le
  \left(\frac{e^\delta}{(1+\delta)^{1+\delta}}\right)^\mu
  \le e^{-\mu\delta^2/3},
  \qquad
  \Pr[X<(1-\delta)\mu]\le e^{-\mu\delta^2/2}.
  $$

- **Hoeffding：** 对独立 $X_i\in[a_i,b_i]$，令 $X=\sum_iX_i$、$\mu=\mathbb E[X]$，则

  $$
  \Pr[X>\mu+\varepsilon]\le
  \exp\left(-\frac{2\varepsilon^2}{\sum_i(b_i-a_i)^2}\right),
  \qquad
  \Pr[X<\mu-\varepsilon]\le
  \exp\left(-\frac{2\varepsilon^2}{\sum_i(b_i-a_i)^2}\right).
  $$

- **Chebyshev：** 对任意有限方差随机变量，

  $$
  \Pr[|X-\mathbb E X|\ge t\sqrt{\operatorname{Var}X}]\le\frac1{t^2}.
  $$

### Discrepancy and Random Matching

**Discrepancy coloring (`ALGO-BANK-44`, `PER20S-A5`).** $|U|=n$，集合族含 $n$ 个大小为 $n/2$ 的集合。独立地以概率 $1/2$ 染红/蓝，令 $X_u\in\{-1,1\}$，则

$$
Z_S=R(S)-B(S)=\sum_{u\in S}X_u,
\qquad \mathbb EZ_S=0.
$$

Hoeffding 给出 $\Pr(|Z_S|\ge t)\le2e^{-t^2/n}$。取 $t=\sqrt{n\ln(2000n)}$，对 $n$ 个集合 union bound 后失败概率不超过 $0.001$，因此所有 discrepancy 同时为 $O(\sqrt{n\log n})=o(n)$。

**Random bipartite matching (`ALG22F-10`).** 在 $G_{n,n}(1/n)$ 中，对可能边 $e=(u,v)$ 令 $X_e=1$ 当且仅当 $e$ 存在且 $u,v$ 的其他 incident 边全不存在。则

$$
\Pr[X_e=1]=\frac1n\left(1-\frac1n\right)^{2n-2},
\qquad
\mathbb E[M]\ge n\left(1-\frac1n\right)^{2n-2}\ge\frac n{e^2}.
$$

孤立边彼此不相邻，故 $M\ge\sum_eX_e$；$n=1$ 时直接有唯一边。

### Yao and Sampling

**Yao's min-max lemma (`PER22F-TCS8`).** 对有限输入集合 $\mathcal X$、确定性算法集合 $\mathcal A$ 和成本 $c(A,x)$，

$$
\min_{R\text{ randomized}}\max_{x\in\mathcal X}\mathbb E[c(R,x)]
=\max_{\mu\in\Delta(\mathcal X)}\min_{A\in\mathcal A}\mathbb E_{x\sim\mu}[c(A,x)].
$$

若 hard distribution $\mu$ 使每个确定性算法的期望成本至少为 $L$，则任意 randomized algorithm 的最坏输入期望成本至少为 $L$；错误概率问题把成本替换为错误指示变量。

**Edge sampling (`ALG24F-5`).** 简单图有 $n$ 个顶点、$m$ 条边；有放回抽取 $u_1,\ldots,u_k$，令 $S$ 为样本下标对中形成边的数量。对 $i<j$，$p=2m/n^2$ 且 $\mathbb ES=\binom{k}{2}p=k(k-1)m/n^2$，因此 $\widehat m=S/(k(k-1)/n^2)$ 无偏。样本对可能相关，将 $K_k$ 的边分解为至多 $k$ 个 matching；Chernoff 与 union bound 给出

$$
\Pr[|\widehat m-m|>\epsilon m]
\le O(k)\exp\left(-\Omega\left(\epsilon^2\frac{km}{n^2}\right)\right).
$$

**Unknown coin bias (`ALG25F-8`).** 若偏差 $\delta$ 已知，取 $N=\Theta(\delta^{-2}\log(1/\alpha))$ 次投掷并多数表决。若未知，阶段 $r$ 猜测 $\delta_r=2^{-r}$，取

$$
N_r=\Theta\left(\delta_r^{-2}\log\frac{(r+1)^2}{\alpha}\right),
$$

当经验正面率与 $1/2$ 距离至少 $\delta_r/2$ 时停止，否则进入下一阶段；分配 $\alpha_r=\Theta(\alpha/(r+1)^2)$ 并 union bound，样本总数为 $O(\delta^{-2}\log\log\delta^{-1})$，成功率至少 $1-\alpha$。

### Knapsack Counting and Approximate Counting

**`ALG25F-10`.** 对容量 $C$ 的 0/1 knapsack，令 $F_i(c)$ 为只看物品 $i,\ldots,n$、剩余容量 $c$ 的可行子集数：

$$
F_{n+1}(c)=1,\qquad F_i(c)=F_{i+1}(c)+\mathbf1[a_i\le c]F_{i+1}(c-a_i).
$$

答案为 $F_1(C)$，伪多项式时间 $O(nC)$；保存后缀计数后按“不选/选”的计数比例可均匀生成可行子集。若从 $U$ 均匀抽样命中目标集概率为 $p=1/\alpha$，$O(\alpha\epsilon^{-2}\log(1/\delta))$ 个样本由 Chernoff 给出相对误差 $\epsilon$。一般缩放取 $M=n^2$、$\widetilde a_i=\lfloor Ma_i/C\rfloor$。若 $S$ 是缩放后可行集，则

$$
\sum_{i\in S}a_i<C\left(1+\frac{|S|}{n^2}\right)\le C+\frac Cn.
$$

若其原始重量超过 $C$，则某个选中物品重量大于 $C/n$；删除该物品即得到原始可行集。固定删除规则后，每个原始可行集只有自身及至多一个物品超集等至多 $n+1$ 个逆像，因此 $N\le N'\le(n+1)N$。均匀缩放采样并以原容量检查，接受概率为 $N/N'\ge1/(n+1)$，可在多项式时间得到相对误差估计。$C=0$ 时直接按零重量物品计数。

### Three-Way Partition DP

**`PER22F-FOCS1`.** 给定正整数总和 $M$，若 $3\nmid M$ 则不能分成三个等和集合。令 $T=M/3$，$P_i=\sum_{j=1}^ia_j$，状态 $DP_i[a,b]$ 表示前缀中前两个集合和为 $a,b$ 且第三集合和为 $P_i-a-b$，三个和均不超过 $T$。加入 $a_{i+1}$ 时转移为

$$
(a,b)\to(a+a_{i+1},b),\qquad
(a,b)\to(a,b+a_{i+1}),\qquad
(a,b)\to(a,b),
$$

并检查容量约束；初值为 $DP_0[0,0]=\mathrm{true}$，目标为 $DP_n[T,T]$。保存前驱和集合编号可回溯分组。状态数为 $O(nT^2)$，时间为 $O(nT^2)=O(nM^2)$，滚动空间为 $O(T^2)$，回溯表空间为 $O(nT^2)$。

### Monotone Submodular Maximization

**`PER22F-FOCS3`.** 函数 $f:2^E\to\mathbb R_+$ 满足 submodularity 若 $S\subseteq T$、$\ell\notin T$ 时

$$
f(T\cup\{\ell\})-f(T)\le f(S\cup\{\ell\})-f(S),
$$

并满足 $S\subseteq T\Rightarrow f(S)\le f(T)$ 时称 monotone。目标是在 $|S|\le k$ 下最大化 $f(S)$。设 $S^*$ 为最优解，令 $T=S^*\mathbin{\backslash} S=\{e_1,\ldots,e_q\}$，其中 $q\le k$。若 $q=0$，则由最优性和可行性已有 $f(S)=f(S^*)$；若 $q>0$，单调性和 diminishing returns 的望远镜展开给出

$$
f(S^*)-f(S)\le f(S\cup S^*)-f(S)
=\sum_{j=1}^q\left[f(S\cup\{e_1,\ldots,e_j\})-f(S\cup\{e_1,\ldots,e_{j-1}\})\right]
\le q\max_{e\in E}\bigl(f(S\cup\{e\})-f(S)\bigr).
$$

因此任意 $|S|<k$ 的当前集合 $S$ 满足

$$
\max_{e\in E}\bigl(f(S\cup\{e\})-f(S)\bigr)
\ge\frac{f(S^*)-f(S)}{k}.
$$

因此贪心每轮选最大边际元素，令 $R_i=f(S^*)-f(S_i)$，有 $R_{i+1}\le(1-1/k)R_i$，经过 $k$ 轮

$$
f(S_k)\ge f(\varnothing)+(1-1/e)(f(S^*)-f(\varnothing))\ge(1-1/e)f(S^*).
$$

$k=0$ 返回空集，$k\ge|E|$ 返回 $E$；value-oracle 实现需要 $O(k|E|)$ 次 oracle 调用。Maximum coverage 的并集函数是此定理的特例，具体题库条目已在 task5。

### Computational Geometry

**Line $k$-center DP (`ALG24F-1`).** 在线上排序 sites $x_1\le\cdots\le x_n$；最优簇是连续点段，段 $i,\ldots,j$ 的最小半径为 $\rho(i,j)=(x_j-x_i)/2$。令 $D[t,j]$ 为用 $t$ 个连续段覆盖前 $j$ 点的最小最大半径：

$$
D[1,j]=\rho(1,j),\qquad
D[t,j]=\min_{t-1\le i<j}\max\{D[t-1,i],\rho(i+1,j)\}.
$$

记录切分点可回溯中心，时间 $O(kn^2)$、空间 $O(kn)$。平面 Lloyd-style local search 反复按最近中心分簇并以最小包围圆圆心重定位，半径严格下降时继续；固定 tie-breaking 后有限状态保证终止，但无独立于实例的常数近似比。

**$k$-supplier (`ALG23M-9`).** 在客户集 $C$、供应点集 $S$ 的 metric 中，先选任一客户的最近供应点，再反复选择距当前供应点集最远的客户并加入其最近供应点，直到 $k$ 个。若最终半径 $R>3OPT$，$k+1$ 个代表客户两两距离大于 $2OPT$，与最优 $k$ 个供应点的簇矛盾，故 $R\le3OPT$。由 Set Cover 构造距离 $1/3$ 的完全 metric 可证明 $(3-\varepsilon)$ 近似会判定 Set Cover，故不存在（除非 $P=NP$）。

**Visible lines / upper envelope (`ALG24F-6`).** 将非竖直直线写为 $y=ax+b$ 并按斜率排序；同斜率只保留截距最大者。维护上包络栈及生效横坐标，新线 $g$ 与栈顶 $h$ 的交点为

$$
x(h,g)=\frac{b_h-b_g}{a_g-a_h}.
$$

若交点不在栈顶生效区间右侧则弹栈，否则入栈。每条线入/出栈一次，时间 $O(n\log n)$。

**Voronoi/Delaunay and Euclidean MST (`ALG22F-8`).** Voronoi 区域是到某 site 最近的点集，Delaunay 边连接具有非退化公共边的区域。MST 边满足 empty-circle 条件并属于 Delaunay 图；Delaunay 图有 $O(n)$ 条边，构造后用 Kruskal 得到 Euclidean MST，总时间 $O(n\log n)$。

**Slab line intersections (`ALGO-BANK-60(a,b)`).** 在 slab 左右边界按直线高度排序；两条线交点在 slab 内当且仅当两侧次序反转，故交点数是 permutation inversion count，可用 mergesort 在 $O(n\log n)$ 计算。按 mergesort recursion tree 的逆序权重建立 alias tables，可在 $O(n\log n)$ 预处理后以 $O(1)$ 每样本均匀抽取交点；`60(c)` 的 `FFFF` kth-largest-x 子问排除。

**Minimum-length triangulation (`ALG23F-5`).** 凸 $n$ 边形三角剖分数满足 $T_2=1$、$T_n=\sum_{k=2}^{n-1}T_kT_{n-k+1}=C_{n-2}$。令 $D[i,j]$ 为子多边形内部对角线最小总长，$j-i\le2$ 时为 $0$，则

$$
D[i,j]=\min_{i<k<j}\{D[i,k]+D[k,j]+w(i,k)+w(k,j)\}.
$$

时间 $O(n^3)$、空间 $O(n^2)$。

**Strip-separated unit-disk cover (`ALGO-BANK-55`).** 将条带下/上方圆盘按横坐标形成 prefix/suffix envelope label；按 demand columns 的活动上下 label 对 $(i,j)$ 做 DP，进入新非零 label 时付圆盘权重。`min/second-min` 变换将朴素 $O(pN^4)$ 降为已证明的 $O(pN^2+p\log p)$，空间 $O(qN^2)$。当所有权重为 $1$ 时，当前材料仍只证明同阶 $O(pN^2+p\log p)$ 算法；更低复杂度分支待核验，不能据此声称更快界。

**Halfspace cover and Helly (`ALGO-BANK-57`).** 闭半空间 $h_i=\{x:a_i^\top x\le b_i\}$ 覆盖全空间，当且仅当严格补半空间交为空。求公共 margin LP：

$$
\max\ \delta\quad\text{s.t.}\quad a_i^\top x-b_i\ge\delta\ (i=1,\ldots,m),\quad\delta\ge0.
$$

若该 margin LP 可行，则最优值为正（包括无界）当且仅当补集有共同点；最优值为 $0$ 时非严格补半空间系统可行而严格补半空间交为空。若 $\delta=0$ 的非严格系统本身不可行，也直接给出原半空间覆盖全空间的证书。交为空时 Helly 定理给出至多 $d+1$ 个补半空间已有空交，即至多 $d+1$ 个原半空间构成覆盖证书。

**Unit-disk maximum coverage (`ALG24F-10`).** 候选圆心间距必须大于 $2$；目标是邻域 $B(i)=\{j:\|A_i-A_j\|\le1\}$ 的并集。每轮选当前未覆盖增益最大的圆心，并删除距离不超过 $2$ 的其他圆心。一个贪心圆心的冲突区域内至多有 $5$ 个两两距离大于 $2$ 的最优圆心，充电得 $OPT\le6ALG$，所以为常数 $6$-approximation。

### Local Optima and Game Reductions

**Grid local optimum (`PER22F-1`, `PER22F-FOCS4`, `ALG22F-5`, `ALG25F-6`).** 在 $N\times N$ 互异矩阵中，边界外视为 $+\infty$。取 $q=\lceil N/2\rceil$，构造从 $(1,1)$ 出发的奇数行蛇形路径并经偶数行连接，路径长度

$$
L=qN+q-1=\Theta(N^2).
$$

沿路径赋值 $L,L-1,\ldots,1$、其余格赋更大值，gradient descent 被迫走过 $\Theta(N^2)$ 个格。寻找 local optimum 时维护含 seed $y$ 的矩形 $R$、阈值 $B$，查询中间行列 cross；若 cross 最小值低于 $B$，沿其更小邻居递归，否则递归到含 $y$ 的象限。每层查询边界 $O(h+w)$、矩形缩至至多四分之一，总查询为 $O(N)$。

把严格下降相邻格建成 DAG，按值从小到大计算每格出发的最长下降路径并保存后继，时间和空间为 $O(N^2)$。若求最多格点不相交的下降路径，拆格为 $v_{in}\to v_{out}$ 容量 $1$、费用 $-1$；源点到每个 $v_{in}$ 容量 $1$，下降弧容量 $1$ 连接 $v_{out}$ 到 $w_{in}$，仅从 local-optimum 的 $v_{out}$ 以容量 $1$ 连汇点；另加容量 $N^2$ 的零费用 source-to-sink dummy edge，发送恰好 $N^2$ 单位流。dummy 流填充未使用单位，真实流路径只在 local optimum 结束；最小费用相反数即覆盖格数，整数流分解给出路径族，网络规模 $O(N^2)$。

**Blind rotating-cup game (`ALGO-BANK-26(a)`).** 用 $\mathbb F_2^4$ 表示四杯状态，翻转为向量加法、旋转为循环移位。固定 16 步翻转序列

$$
\varnothing,ABCD,AC,ABCD,AB,ABCD,AC,ABCD,
A,ABCD,AC,ABCD,AB,ABCD,AC,ABCD
$$

（空指令表示不翻）。每两步分组后，第二步的 `ABCD` 在旋转下不变；模掉该固定向量后按三维商空间递归，商状态归零时完整状态只能是零或 `ABCD`，组内必有一步获胜。`26(b,c)` 的高难度一般化排除。

**Positive shortest-path game (`ALGO-BANK-58(a,b)`).** 先求 reachability attractor $W$：从 $W_0=\{t\}$ 反复加入红点的任一后继在 $W$、或蓝点的所有后继在 $W$ 的点。$W$ 外蓝方可留在外部使对局不终止；$W$ 内红方按 attractor 层数下降到 $t$。在 $W$ 内设 $V(t)=0$，红点用后继值的最小 $w(u,v)+V(v)$，蓝点用最大值；min--max Dijkstra 在红点任一后继定值即可更新、蓝点待所有后继定值后入堆。正权保证顺序正确，时间 $O((|V|+|E|)\log|V|)$，并可保存 positional strategies。

**Noisy parity communication (`ALGO-BANK-59(a)`).** 每位广播 $t=\Theta(\log n)$ 次，在接收端多数表决；Hoeffding/Chernoff 使单个位错误率小于 $0.1/n$，union bound 后所有 bit 同时正确概率至少 $0.9$，再异或得到 parity。`59(b)` 为 `FFFF`、`59(c)` 为 `FFFFF`，不纳入本范围。

### Specialized Enumeration and Data Structures

**Unknown car search (`ALGO-BANK-29`).** 轨迹由未知整数 $(p,v)$ 决定，时刻 $t$ 的位置为 $p+vt$。按 $|p|+|v|$ 的有限对角层枚举所有 $(p,v)\in\mathbb Z^2$；第 $q$ 次在时刻 $t=q$ 查询第 $q$ 个候选的预测位置 $x_q=p_q+v_q q$。真实 pair 出现在有限层，故必在有限时间得到 `YES`。

**Asymptotic comparison (`ALG23M-1`, `ALG25M-1`).** 固定定义域、对数底和最终正性；$f/g\to0$ 时 $f=o(g)$，比值趋于正有限常数时 $f=\Theta(g)$，趋于 $+\infty$ 时 $g=o(f)$。题面缺函数列表时保留等价类与不可比较对。典型排序（$L=\log n,\ell=\log\log n,h=\log^*n$）为

$$
2^{2^{\log^*n}}
=o\!\left(2^{(\log\log n)^2}\right)
=o\!\left(\binom n{\log\log n}\right)
=o\!\left(n^{\log\log n}\right)
=o\!\left((\sqrt n)^{\log n}\right).
$$

**Sorted-array fixed point and factorial bound (`PER22F-NET6`).** 对严格递增整数数组，$g(i)=A_i-i$ 非降；对第一个 $g(i)\ge0$ 的位置做 lower-bound 二分，$g(i)=0$ 当且仅当存在 fixed point，时间 $O(\log n)$。递推 $S(n)=nS(n-1)$ 给出 $S(n)=n!$，且

$$
\log S(n)=\log(n!)\ge\frac n2\log(n/2)=\Omega(n\log n).
$$

**String alignment (`ALG23M-2`, `ALG25M-7`).** 令 $D[i,j]$ 为前缀 alignment 的最小代价：

$$
D[i,j]=\min\left\{
\begin{array}{l}
D[i-1,j-1]+\operatorname{dist}(s_i,t_j),\\
D[i-1,j]+\operatorname{dist}(s_i,\mathrm{space}),\\
D[i,j-1]+\operatorname{dist}(\mathrm{space},t_j)
\end{array}
\right. .
$$

边界是整段与 space 对齐的代价；按 $i+j$ 递增填表，时间和完整回溯空间为 $O(|s||t|)$，只求值时可滚动空间。`ALG23M-2` 的任意词拼接可构造边界状态 $B_i$ 与词内状态 $(w,j,i)$ 的有限加权图，在词边界和逐字符对齐边上运行 Dijkstra，图规模为 $O((|S|+1)(\sum_w|w|+|L|))$。

**Frequencies in a sorted array (`ALG24M-3`).** 对每个 $j=1,\ldots,m$，用 `lower_bound(j)` 与 `upper_bound(j)` 得到连续出现区间 $[L_j,U_j)$，输出 $b_j=U_j-L_j$；时间 $O(m\log n)$、额外空间 $O(1)$。

**Dijkstra priority queue operations (`ALG25M-2`).** 非负边权图初始化 `dist[s]=0`，其余为 $+\infty$；每次 `ExtractMin` 后对出边 relaxation，成功更新调用 `DecreaseKey`。二叉堆的 $|V|$ 次提取和至多 $|E|$ 次 decrease-key 给出 $O((|V|+|E|)\log|V|)$。负边会破坏永久确定性，例如 $s\to u=2,s\to v=1,u\to v=-4$ 的 DAG。

**Kth largest among ten sorted arrays (`ALG25M-5`).** 将第 $k$ 大转为总计 $10n$ 个元素中的第 $K=10n-k+1$ 小。维护十个数组起点和剩余 rank $r$；$r\ge10$ 时取 $q=\lfloor r/10\rfloor$，在仍有至少 $q$ 个候选的数组中找第 $q$ 项最小者，删除其前 $q$ 项并令 $r\leftarrow r-q$；每轮 $q\ge r/20$，故轮数 $O(\log n)$，末尾 $r<10$ 时直接检查各数组前缀。时间 $O(\log n)$、空间 $O(1)$。

**Longest increasing subsequence (`ALGO-BANK-25`).** 维护 `tails[l]` 为长度 $l+1$ 的严格递增子序列可能达到的最小末值。扫描 $a_i$，用 `lower_bound` 找第一个 `tails[l]\ge a_i` 的位置并更新；记录前驱以便回溯。最终序列长度为 `tails` 长度，时间 $O(n\log n)$、空间 $O(n)$。

**Telephone gossip (`ALGO-BANK-41`).** 对 $n\ge4$，选四个核心人物；其余人先分别与核心 $c_1$ 通话，再进行 $(c_1,c_2),(c_3,c_4),(c_1,c_3),(c_2,c_4)$ 四次核心通话，最后让每个 outsider 再与 $c_1$ 通话，总次数为 $2n-4$。first/last-information forest 论证任意成功方案至少需要 $2n-4$ 次；小规模为 $g(1)=0,g(2)=1,g(3)=3$。

### Counting and Structured Sorting

**Coupon collector (`ALGO-BANK-34`).** 已有 $i$ 个非空 bins 时，下一球落入新 bin 的概率为 $(n-i)/n$，等待时间期望为 $n/(n-i)$。由 linearity of expectation，

$$
\mathbb E[T]=\sum_{i=0}^{n-1}\frac n{n-i}=nH_n,
\qquad H_n=\sum_{j=1}^n\frac1j.
$$

**Digit sum (`ALGO-BANK-40`).** 将 $0$ 到 $999999$ 写成六位表示；每一位的每个数字出现 $10^5$ 次，六位总和为 $6\cdot45\cdot10^5=27{,}000{,}000$。加入 $1{,}000{,}000$ 的数字和 $1$，总和为 $27{,}000{,}001$。

**$k$-nearly-sorted sequence (`ALGO-BANK-42`).** 若元素原位置与排序位置相差至多 $k$，第 $i$ 个输出元素必在原数组前 $i+k$ 项中。$k=0$ 时数组已排序，可直接返回；$k\ge1$ 时维护大小至多 $k+1$ 的 min-heap：先插入前 $k+1$ 项，每次弹出最小值并插入下一项。时间为 $O(n\log(k+1))$，空间为 $O(k)$。

### Interval Shifting and Stock DP

**Interval shifting (`ALG23M-3`; 题单中的 `ALG24M-3` 是另一道频数统计题).** 对 $I_i=[a_i,b_i]$，允许左端点移至 $[a_i-\delta,a_i+\delta]$，要求覆盖 $[0,U]$。令 `dp[mask]` 为使用 `mask` 中区间可连续覆盖的最远右端点，`dp[\varnothing]=0`。若当前前沿为 $R$，区间 $i$ 可接上时取

$$
x^*=\min(a_i+\delta,R),\qquad
x^*\ge a_i-\delta,\qquad
x^*+(b_i-a_i)>R,
$$

并更新 `dp[mask\cup{i}]`。同一 mask 保留最大前沿即可；枚举 masks 的时间为 $O(n2^n)$、空间为 $O(2^n)$。

**Stock trading with transaction costs (`ALG24M-8`).** 在至多持有一股、最后清仓的模型中，令买入成本 $q_i=p_i+c_b$、卖出净收入 $r_i=p_i-c_s$，并令 $C_i,H_i$ 分别为空仓和持仓一股的最大利润：

$$
C_i=\max\{C_{i-1},H_{i-1}+r_i\},\qquad
H_i=\max\{H_{i-1},C_{i-1}-q_i\},
$$

其中 $C_0=0,H_0=-\infty$，答案为 $C_n$，时间为 $O(n)$、空间为 $O(1)$。若允许分数股、初始现金为 $M$ 且禁止借款，令 $C_i$ 为现金额、$H_i$ 为持股数量，则

$$
C_i=\max\{C_{i-1},H_{i-1}r_i\},\qquad
H_i=\max\{H_{i-1},C_{i-1}/q_i\},
$$

其中 $C_0=M,H_0=-\infty$，最终答案为 $C_n$，仍为 $O(n)$ 时间、$O(1)$ 空间。整数多持仓需要额外状态，不能由该分数股递推替代。

### Broadcast Scheduling

**`ALG22F-6`, `ALG25F-9`.** 把一次在时隙 $t$ 播放页面 $p$ 视为元素 $(p,t)$，每个时隙容量为 $1$；用户满意度是被覆盖用户数的 monotone submodular function。按边际覆盖贪心并逐时隙交换，可得 $f(G)\ge\tfrac12f(OPT)$。时间展开 LP 使用 $x_{p,t}$ 和 $y_u$，约束 $\sum_px_{p,t}\le1$、$y_u\le\sum_{t=b_u}^{e_u}x_{p_u,t}$；独立按 $x_{p,t}$ 随机播放时，若 $z_u=\sum_tx_{p_u,t}$，则

$$
\Pr[u\text{ satisfied}]\ge1-e^{-z_u}\ge(1-1/e)y_u,
$$

因此随机舍入给出期望 $(1-1/e)$-approximation，可用重复抽样或条件期望去随机化。
