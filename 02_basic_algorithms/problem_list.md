# Basic Algorithms Problem List

## Source Scope

本文件按复杂度、排序、数据结构、图、MST、最短路、动态规划、贪心、分治、哈希、匹配、网络流、线性规划、近似算法、随机算法的顺序整理题目。来源包括算法题库 `ALGO-BANK-1`–`ALGO-BANK-65`；PER/IIIS 题目 `PER14S-1`–`PER14S-5`、`PER20S-A1`–`PER20S-A5`、`PER22F-1`、`PER22F-FOCS1`–`PER22F-FOCS3`、`PER22F-NET6`、`PER22F-TCS8`、`PER23S-ALG5/12/24`、`ENT26-A1`；以及算法课程考试 `ALG22F`、`ALG23M/F`、`ALG24M/F`、`ALG25M/F`。`PER22F-FOCS4` 与 `PER22F-1` 是同题来源，合并在同一题目中。算法题库是主来源，重复考试题合并来源；`02_basic_algorithms/materials/notes_ChuhengZhang_2018/Algo_ProblemSet.ipynb` 仅作交叉校对，不单独产生来源代码。

### Algorithm-bank difficulty scale

The difficulty labels below reproduce the original `Algo题库.pdf` notation: `F` = Trivial, `FF` = Easy, `FFF` = Medium, `FFFF` = Difficult, and `FFFFF` = Difficult and may require more than one clever trick. Mixed subproblems retain their individual labels. `FFFF−` and questions without a printed label are retained as source-level exceptions; no numeric score is inferred.

### PER difficulty crosswalk

Only exact or explicitly merged matches to an `ALGO-BANK` problem inherit a bank difficulty. Similar topics without a reliable one-to-one match remain ungraded.

| PER source | Matched bank problem | Bank difficulty | Matching note |
| --- | --- | --- | --- |
| `PER14S-1` | `ALGO-BANK-3` | `F` | Exact palindrome-subsequence problem |
| `PER14S-2` | `ALGO-BANK-11` | `FFF` | Exact Monge-matrix problem |
| `PER14S-3` | — | 题库无对应难度 | Interval-graph independent set; no reliable bank match |
| `PER14S-4` | `ALGO-BANK-35` | `FFF` | Exact min-cost matching problem |
| `PER14S-5` | `ALGO-BANK-2` | `FF` | Exact maximum-area polygon problem |
| `PER20S-A1` | `ALGO-BANK-11` | `FFF` | Exact Monge-matrix problem |
| `PER20S-A2` | `ALGO-BANK-35` | `FFF` | Exact min-cost matching problem |
| `PER20S-A3` | `ALGO-BANK-20` | `FFF` | Exact multiple-interval scheduling problem |
| `PER20S-A4` | — | 题库无对应难度 | Generalized stick game; no reliable bank match |
| `PER20S-A5` | `ALGO-BANK-44` | `FFF` | Exact discrepancy problem |
| `PER22F-1` / `PER22F-FOCS4` | — | 题库无对应难度 | Same PER problem; counted once, no reliable bank match |
| `PER22F-NET6` | — | 题库无对应难度 | Algorithm-knowledge collection; no single bank match |
| `PER22F-FOCS1` | — | 题库无对应难度 | Three-way partition; no reliable bank match |
| `PER22F-FOCS2` | — | 题库无对应难度 | Unique minimum cut; no reliable bank match |
| `PER22F-FOCS3` | — | 题库无对应难度 | Submodular optimization; no reliable bank match |
| `PER22F-TCS8` | — | 题库无对应难度 | Yao's lemma; no reliable bank match |
| `PER23S-ALG5` | `ALGO-BANK-5` | `FF` | Exact Viterbi problem |
| `PER23S-ALG12` | `ALGO-BANK-12` | `FF` | Exact unit-task scheduling problem |
| `PER23S-ALG24` | `ALGO-BANK-24` | `FFF` | Exact polynomial-multiplication problem |

Counting the 11 matched PER appearances (with `PER22F-1`/`PER22F-FOCS4` deduplicated) gives `F=1`, `FF=3`, `FFF=7`, `FFFF=0`, and `FFFFF=0`; 8 deduplicated PER items have no corresponding bank difficulty. Counting unique matched bank problems instead gives `F=1`, `FF=3`, and `FFF=5`, for 9 bank problems in total.

> Source note: The recalled `99_shared/PER_exams/PER_2023Spring.pdf` page 1 labels the section `三道题库原题` ("three question-bank problems") and prints the complete English statements with original numbers 5, 12, and 24. The three statements are transcribed below.

<!-- 按主题和来源顺序整理题目。每道题使用 AGENTS.md 规定的四段格式。 -->

## [ALGO-BANK-1]

### Problem

> Difficulty (Algo题库): `F`

(Source note: ENT26-A1 contains a related DAG-longest-path subpart and an additional general-graph NP-hardness subpart; the source remains separately listed because the latter is not part of this bank problem.)

(Longest path in a DAG) We are given a directed acyclic graph $G$ and two specific vertices $s$ and $t$ in $G$. Each edge in the graph has a length. Design a polynomial-time algorithm that finds the longest path from $s$ to $t$. If there is no path from $s$ to $t$, the algorithm should detect this fact.

### Solution

先对 DAG 做拓扑排序。令 $d[v]$ 表示从 $s$ 到 $v$ 的最长路径长度；不可达顶点记为 $-\infty$，并令 $d[s]=0$。按拓扑序扫描每条出边进行 relaxation，同时保存 `pred[v]` 以便回溯路径。对长度为 $w(u,v)$ 的边 $(u,v)$，若 $d[u]\ne-\infty$ 且

$$d[v] < d[u]+w(u,v),
$$
就更新 $d[v]$ 和 `pred[v]`。扫描结束后，若 $d[t]=-\infty$，返回 `NO-PATH`；否则从 $t$ 沿 predecessor pointers 回溯到 $s$，再反转得到最长路径。

正确性来自拓扑序上的 induction：扫描顶点 $v$ 时，$v$ 的所有 predecessor 都已经处理，因此每条可能作为路径最后一条边的 incoming edge 都会被 relaxation。取这些候选值的 maximum 就得到从 $s$ 到 $v$ 的最长路径；`pred` 指针同时记录达到该值的路径。于是 $d[t]$ 给出最优长度，若仍为 $-\infty$ 则不存在从 $s$ 到 $t$ 的 path。拓扑排序和所有 relaxation 的时间复杂度为 $O(|V|+|E|)$，额外空间为 $O(|V|)$。

## [ALGO-BANK-2, PER14S-5]

### Problem

> Difficulty (Algo题库): `FF`

(Finding the maximum area polygon) We are given a unit circle and $n$ points on the circle. Design a polynomial-time algorithm that, given a number $m<n$, finds $m$ points out of the $n$ points such that the area of the polygon formed by the $m$ points is maximized.

### Solution

将点按圆周角度排序（sort by polar angle）。任意选出的点都按圆周顺序形成凸多边形；固定其最小角度的点 $r$ 作为 root 后，多边形面积可分解为相邻选择点与 $r$ 组成的三角形面积之和。对每个 root，在展开的圆周序列中定义 dynamic-programming state $D[q,j]$ 为选择 $q$ 个点、包含 $r$ 和末点 $j$ 时的最大面积。初值 $D[2,j]=0$，transition 为

$$D[q,j]=\max_{i<j}\{D[q-1,i]+\operatorname{area}(r,p_i,p_j)\}.
$$
记录最优前驱即可回溯顶点。枚举根和状态得到多项式算法；直接实现的时间为 $O(n^4)$、空间为 $O(n^2)$（也可用更精细的边界处理降低时间）。易错点是必须按圆周顺序计算有向三角形面积，并在枚举根时使用展开序列，避免漏掉跨越角度 $0$ 的多边形。

## [ALGO-BANK-3, PER14S-1]

### Problem

> Difficulty (Algo题库): `F`

(Longest palindrome subsequence) A palindrome is a nonempty string over some alphabet that reads the same forward and backward. For example, aaaabaaaa, 00000, and abcddcba are all palindromes. Give an efficient algorithm to find the longest palindrome that is a subsequence of a given input string. Your algorithm should run in time better than $O(n^3)$.

### Solution

令 $L[i,j]$ 为 substring $x_i\cdots x_j$ 的 longest palindromic subsequence 长度，空区间长度为 $0$。若两端字符相同，可以把它们配成 palindrome 两端；为稳妥起见也可同时保留跳过任一端的选项。若不同，只能 skip 左端或右端。按 interval length 递增填表，并保存 choice 以回溯具体字符串。状态数和每个状态的 transition 数都为常数，因此 time complexity 为 $O(n^2)$，space complexity 为 $O(n^2)$；滚动存储长度可降到 $O(n)$，但 reconstruction 通常需要完整表或额外记录。这里的 subsequence 允许跳过字符，不是连续 substring。

## [ALGO-BANK-4]

### Problem

> Difficulty (Algo题库): `FF`

(Matrix-chain multiplication) We are given a chain of matrices $A_1A_2\cdots A_n$, where $A_i$ has dimension $p_{i-1}\times p_i$. The number of columns of $A_i$ equals the number of rows of $A_{i+1}$. Multiplying an $x\times y$ matrix by a $y\times z$ matrix takes $xyz$ scalar multiplications. Design a polynomial-time algorithm to find a full parenthesization of $A_1\cdots A_n$ that minimizes the number of scalar multiplications.

For example, consider $A_1,A_2,A_3$ with dimensions $10\times100$, $100\times5$, and $5\times50$. The parenthesization $(A_1A_2)A_3$ uses $5000+2500=7500$ scalar multiplications, whereas $A_1(A_2A_3)$ uses $25{,}000+50{,}000=75{,}000$.

### Solution

矩阵链（matrix-chain multiplication）的最优子结构来自最后一次乘法的位置。令 DP state $C[i,j]$ 表示 $A_i\cdots A_j$ 的最小 scalar-multiplication 次数；若最后一次把 chain 在 $k$ 处分成两段，则 cost 为左段、右段最优代价加上 merge cost $p_{i-1}p_kp_j$。按 interval length 递增填表，并记录 optimal split point。共有 $O(n^2)$ 个区间，每个区间枚举 $O(n)$ 个切分，time complexity 为 $O(n^3)$，space complexity 为 $O(n^2)$。状态下标对应 matrix 编号，而乘法代价使用 boundary dimensions $p_{i-1},p_k,p_j$。

## [ALGO-BANK-5, PER23S-ALG5]

### Problem

> Difficulty (Algo题库): `FF`

(Viterbi algorithm) We can use dynamic programming on a directed graph $G=(V,E)$ for speech recognition. Each edge $(u,v)\in E$ is labeled with a sound from a finite set $\Sigma$. The labeled graph is a formal model of a person speaking a restricted language. Each path in the graph starting from a distinguished vertex $v_0\in V$ corresponds to a possible sequence of sounds produced by the model. The label of a directed path is the concatenation of the labels of its edges.

(a) Describe a polynomial-time algorithm that, given an edge-labeled graph $G$ with distinguished vertex $v_0$ and a sequence $s=\langle\sigma_1,\ldots,\sigma_k\rangle$ of sounds from $\Sigma$, returns a path in $G$ that begins at $v_0$ and has $s$ as its label, if any such path exists. Otherwise, return NO-SUCH-PATH.

(b) Now suppose that every edge $(u,v)$ has an associated nonnegative probability $p(u,v)$ of traversing the edge and producing the corresponding sound. The sum of the probabilities of the edges leaving any vertex is 1. The probability of a path is the product of the probabilities of its edges. Extend part (a) so that, if a path is returned, it is a most probable path starting at $v_0$ and having label $s$. Analyze the running time.

### Solution

**(a) 可行路径。** 令 $R_i(v)$ 表示是否存在一条从 $v_0$ 出发、恰好使用前 $i$ 个声音并到达 $v$ 的路径。初始化 $R_0(v_0)=\text{true}$，其余为 false；对 $i=1,\ldots,k$，只沿标签为 $\sigma_i$ 的边转移：

$$R_i(v)=\bigvee_{(u,v)\in E,\ \ell(u,v)=\sigma_i}R_{i-1}(u).
$$
首次把状态置为 true 时记录对应前驱边。若第 $k$ 层没有可达顶点，返回 `NO-SUCH-PATH`；否则任选一个可达终点并回溯。归纳于 $i$ 可证明 $R_i(v)$ 恰好刻画所需前缀路径。逐层扫描全部边的时间为 $O(k|E|)$，布尔表与回溯指针的空间为 $O(k|V|)$；只判定存在性时，两层滚动表可将工作空间降为 $O(|V|)$。

**(b) 最大概率路径。** 保留同一个可达表 $R_i(v)$，并令 $P_i(v)$ 在 $R_i(v)$ 为 true 时表示到达该状态的最大路径概率；不可达状态不设数值（记为 `None`）。因此，概率为 $0$ 的可达路径仍与不可达状态区分开。初始化 $P_0(v_0)=1$；对每条标签为 $\sigma_i$ 且 $R_{i-1}(u)$ 为 true 的边 $(u,v)$，计算候选 $P_{i-1}(u)p(u,v)$，并取最大值：

$$P_i(v)=\max_{(u,v)\in E,\ \ell(u,v)=\sigma_i,\ R_{i-1}(u)}
       P_{i-1}(u)p(u,v).
$$
即使候选值为 $0$ 也必须把状态标记为可达并记录前驱。最后只在 $R_k(v)$ 为 true 的终点中取 $P_k(v)$ 最大者并回溯。易错点是不能用数值 $0$ 代替不可达标记，也不能合并不同前缀长度的状态。该 DP 的时间仍为 $O(k|E|)$；完整概率表和前驱指针占 $O(k|V|)$ 空间，若只保留数值而不要求回溯，概率层可滚动到 $O(|V|)$。

## [ALGO-BANK-6]

### Problem

> Difficulty (Algo题库): `FF`

(Edit distance) To transform one string $x$ to a target string $y$, we can perform the following edit operations:

(a) Insert a letter (for example, changing 100 to 1001 takes one insertion).

(b) Delete a letter (for example, changing 100 to 10 takes one deletion).

(c) Replace a letter by another (for example, one replacement changes 100 to 000).

Design an efficient algorithm that finds a series of edits changing $x$ to $y$ with the minimum total number of edits.

### Solution

设 $m=|x|,n=|y|$，令 $D[i,j]$ 表示把前缀 $x_1\cdots x_i$ 变成 $y_1\cdots y_j$ 的最少编辑次数。最后一步只能是删除 $x_i$、插入 $y_j$，或把两个末字符匹配/替换，因此得到三个转移。按 $i+j$ 递增填表，并保存达到最小值的操作，最后从 $(m,n)$ 反向回溯即可输出编辑序列。归纳证明每个状态都覆盖了所有可能的最后一步。时间复杂度为 $O(mn)$；若要输出具体序列，保存回溯指针需要 $O(mn)$ 空间，只有距离值时可滚动到 $O(\min\{m,n\})$。易错点是插入对应 $D[i,j-1]$，删除对应 $D[i-1,j]$，以及字符相同时替换代价为 $0$ 而不是 $1$。

## [ALGO-BANK-7]

### Problem

> Difficulty (Algo题库): `FFFF`

(Four Russians speedup) We explore a trick to speed up a dynamic program, using edit distance as an example. Assume that the alphabet has constant size and that two strings $S_1$ and $S_2$ both have length $n$. The ordinary dynamic program fills a two-dimensional table $M$ in $O(n^2)$ time. Develop a method that improves this to $O(n^2/\log n)$.

Define a $t$-block as a $t\times t$ square in the dynamic-programming table, with $t=(\log n)/4$. The distance values in a block starting at $(i,j)$ are a function of its first row, first column, and substrings $S_1[i,\ldots,i+t-1]$ and $S_2[j,\ldots,j+t-1]$. In any row or column, adjacent cells differ by at most 1; prove this fact.

Two $t$-blocks $B_1,B_2$ are offset-equivalent if there is a number $c$ such that $B_1[i,j]=B_2[i,j]+c$ for all $i,j$. Show how many types of blocks exist up to offset-equivalence. A block can be filled in $O(t^2)$ time, so preprocessing all block types takes $O(Ct^2)$ time. Then describe which $O(n^2/\log n)$ entries of $M$ are filled and how to compute them, obtaining an $O(n^2/\log n)$ algorithm.

### Solution

记编辑距离表为 $M[i,j]$，表示两个前缀的距离。相邻列满足 $M[i,j-1]-1\le M[i,j]\le M[i,j-1]+1$：上界是在已有编辑序列后再插入一个字符，下界则是从把目标前缀延长到 $j$ 的序列中删除最后字符；行方向同理。把表按 $t\times t$ 分块并以块左上角值归一化后，一个块由其第一行、第一列的相邻差值和对应的两个长度为 $t$ 的字符串片段决定。每个差值有 $3$ 种取值，故块类型数满足

$$C\le 3^{2t-2}|\Sigma|^{2t}=O\!\left((3|\Sigma|)^{2t}\right).
$$
预先为每个归一化类型填充完整块，并只保存相对左边界、上边界的输出。大表按块行优先顺序处理：当前块的左上角、上边界和左边界已经由相邻块得到，查表即可一次产生该块的右边界、下边界和右下角；因此每块只需 $O(t)$ 时间而非 $O(t^2)$。块数为 $O((n/t)^2)$，总查询时间为 $O(n^2/t)=O(n^2/\log n)$，预处理为 $O(Ct^2)$。为使预处理也满足该界，取题设的 $\log$ 底数为 $\sqrt{3|\Sigma|}$；于是 $t=(\log n)/4=(\log_{3|\Sigma|}n)/2$，从而 $C=O((3|\Sigma|)^{2t})=O(n)$，且 $Ct^2=O(n\log^2 n)=O(n^2/\log n)$（渐近地）。等价地，可在任意固定对数底下把 $t$ 的常数选为不超过 $1/(2\log(3|\Sigma|))$。易错点是块类型必须按偏移等价归一化，且不能把每个块内部的 $t^2$ 项重新计算。

## [ALGO-BANK-8]

### Problem

> Difficulty (Algo题库): `FF`

Solve the following recurrences:

(a) $T(n)=2T(n/2)+n\log n$.

(b) $T(n)=2T(\sqrt n)+\log n$.

### Solution

**(a)** 对 $T(n)=2T(n/2)+n\log n$，Master 定理中 $a=b=2$，所以 $n^{\log_b a}=n$，而 $f(n)=\Theta(n\log n)$ 比临界项多一个对数因子，属于第二种情形，得到 $T(n)=\Theta(n\log^2 n)$。递归树也给出同一结论：第 $\ell$ 层有 $2^\ell$ 个规模 $n/2^\ell$ 的子问题，该层总 toll 为 $n(\log n-\ell)$；树高为 $\Theta(\log n)$，所有内部层求和为 $n\sum_{j=1}^{\Theta(\log n)}j=\Theta(n\log^2 n)$，叶子总成本至多为 $\Theta(n)$。易错点是递归 toll 为 $n\log n$，不能按 $n$ 处理。

**(b)** $\sqrt n$ 不是 $n/b$（固定常数 $b$）的形式，不能直接套原变量的 Master 定理。令 $m=\log_2 n$，并定义 $S(m)=T(2^m)$，则 $\sqrt{2^m}=2^{m/2}$，因此

$$S(m)=2S(m/2)+m.
$$
对 $S$ 使用 Master 定理，临界项为 $m^{\log_2 2}=m$，且 toll 为 $m$，所以 $S(m)=\Theta(m\log m)$。递归树的第 $\ell$ 层有 $2^\ell$ 个规模 $m/2^\ell$ 的子问题，每层总 toll 都是 $m$；树高为 $\Theta(\log m)$，故总成本为 $\Theta(m\log m)$。代回 $m=\log_2 n$ 得 $T(n)=\Theta(\log n\,\log\log n)$（对数底数只改变常数因子）。

## [ALGO-BANK-9]

### Problem

> Difficulty (Algo题库): `FFF`

(Maximal common subsequence) String C is a subsequence of string A if C can be obtained by deleting some letters from A. For example, ade is a subsequence of abcde. Given strings $A=a_1a_2\cdots a_m$ and $B=b_1b_2\cdots b_n$, design an algorithm that finds a common subsequence of A and B using $O(mn)$ time and $O(m+n)$ space. A polynomial-time algorithm with worse time or space receives partial credit.

### Solution

普通 LCS 表能在 $O(mn)$ 时间求长度，但完整表占 $O(mn)$ 空间。用 Hirschberg 分治：把 $A$ 在中点分成左右两半，用两行 DP 求左半段与 $B$ 每个前缀的 LCS 长度，再反向求右半段与 $B$ 每个后缀的长度；取两者和最大的切分位置 $j$，递归处理 $(A_L,B_{1:j})$ 与 $(A_R,B_{j+1:n})$。任意一条最优公共子序列都可按 $A$ 的中点划分，其在 $B$ 中对应某个切分，因此最大和保持最优。每层递归的子问题面积总和最多是上一层的一半，DP 扫描总成本为几何级数 $O(mn)$；边界数组和递归栈共用 $O(m+n)$ 空间。易错点是反向 DP 的下标方向，以及切分点允许取 $0$ 或 $n$。

## [ALGO-BANK-10]

### Problem

> Difficulty (Algo题库): `F`

(Stick game) There is a pile of $n$ sticks. Two players $A$ and $B$ take turns removing 1 or 4 sticks. $A$ moves first, and the player who removes the last stick wins. Design a polynomial-time algorithm (polynomial in $n$) that decides which player has a winning strategy.

### Solution

令 $W[i]$ 表示轮到当前玩家且剩余 $i$ 根时能否必胜。$W[0]=\text{false}$，因为无棋可取的玩家输；对 $i>0$，若至少有一个合法取法 $r\in\{1,4\}$（且 $r\le i$）使得 $W[i-r]$ 为假，则 $W[i]$ 为真，否则为假。按 $i=1,\ldots,n$ 递推即可。证明是对剩余棍数的归纳：当前玩家选择一个把对手送入必败状态的动作，或所有动作都把对手送入必胜状态。时间复杂度 $O(n)$，空间复杂度 $O(n)$；若只需判定且不恢复策略，可只保留最近四项。易错点是 $i<4$ 时不能尝试取四根，且“取完最后一根获胜”对应 $W[0]=\text{false}$。

## [ALGO-BANK-11, PER14S-2, PER20S-A1]

### Problem

> Difficulty (Algo题库): `FFF`

(Monge matrix) An $m\times n$ array $A$ of real numbers is a Monge matrix if

$$A[i,j]+A[k,l]\le A[i,l]+A[k,j],\qquad \forall i<k\text{ and }j<l.
$$
Let $f(i)$ be the column index of the leftmost minimum element of row $i$. The source example is

$$\begin{pmatrix}
10&9&12&10\\
11&10&13&10\\
9&8&10&7\\
11&10&11&8
\end{pmatrix},
$$
with the printed values $f(1)=2$, $f(2)=10$, $f(3)=4$, and $f(4)=4$.

(a) Show that $f(1)\le f(2)\le\cdots\le f(m)$.

(b) Given an $m\times n$ Monge matrix, design an algorithm that computes $f(1),\ldots,f(m)$ in $O(m+n\log m)$ time. (The source also mentions the linear-time SMAWK algorithm.)

### Solution

**(a) 单调性。** 设 $i<k$，并反设 $f(i)=s>t=f(k)$。由于 $s$ 是第 $i$ 行的**左侧**最小值，而 $t<s$，必有 $A[i,s]<A[i,t]$；如果相等，$t$ 也会是更靠左的最小列。另一方面，$t$ 是第 $k$ 行的最小值，所以 $A[k,t]\le A[k,s]$。对行对 $(i,k)$ 和列对 $(t,s)$ 应用 Monge 不等式，得到

$$A[i,t]+A[k,s]\le A[i,s]+A[k,t],
$$
但左边严格大于右边，矛盾。因此 $f(i)\le f(k)$，所有行的左侧最小列索引非递减。若最小值并列，必须选择最左列；这个约定正是上面的严格不等式所需的。源示例把四列矩阵的 $f(2)$ 印成 $10$，列索引不可能为 $10$；按矩阵和定义，第 2 行的最小值为 $10$，最左列应是第 $2$ 列。该印刷错误不影响单调性结论。

**(b) 分治算法。** 对状态 `Solve(r1,r2,c1,c2)`，令 $r=\lfloor(r1+r2)/2\rfloor$，在第 $r$ 行的列区间 $[c1,c2]$ 中从左到右扫描，取第一个最小值列 $q=f(r)$。递归处理上半部分 `Solve(r1,r-1,c1,q)`，下半部分 `Solve(r+1,r2,q,c2)`；空行区间直接返回。分界列两侧都保留，以便处理其他行与 $q$ 列的并列最小值。由 (a)，上半部分的最小列不超过 $q$，下半部分的最小列不小于 $q$，所以这些限制不会删去任何正确答案。

每层递归中，各列区间除相邻子问题共享的端点外形成一个整体区间，因此扫描长度为 $O(n+\text{number of states at that level})$；所有行恰好作为一个中间行被处理，端点开销总计 $O(m)$，递归深度为 $O(\log m)$。总时间为 $O(n\log m+m)$，空间为 $O(m)$（输出和递归栈）。

## [ALGO-BANK-12, PER23S-ALG12]

### Problem

> Difficulty (Algo题库): `FF`

(Unit tasks scheduling) We are given a set of unit-time tasks. Each task $i$ is supposed to finish by time $d_i$ ($d_i$ is an integer). Each task $i$ has a penalty $w_i$ if it is not finished by time $d_i$, and no penalty if it is finished by its deadline. Design a polynomial-time algorithm that finds a schedule minimizing the total penalty.

### Solution

总罚金等于所有 $w_i$ 之和减去按时完成任务的权重之和，所以 unit-time scheduling 等价于选择一个可在截止期前完成的 job subset，使其权重最大。按 $w_i$ 非递增处理 jobs；若当前 job 能放入不晚于 $d_i$ 的空闲 slot，就安排在最晚的可用 slot，否则放弃。用 disjoint-set（union-find）维护“某时隙左侧最近空位”，每个 job 只做常数次操作。正确性来自 deadline-feasible job sets 构成 matroid，weight-descending greedy 给出 maximum-weight feasible set；也可用 exchange argument 证明。排序加 union-find 的总 time complexity 为 $O(n\log n)$，space complexity 为 $O(n)$。

## [ALGO-BANK-13]

### Problem

> Difficulty (Algo题库): `FF`

(Coin changing) The coin denominations are powers of $c$: $c^0,c^1,\ldots,c^k$, for integers $c>1$ and $k\ge1$. Change $n$ cents using the fewest coins. Show that the greedy algorithm is optimal; it first tries the largest denomination, then the next largest, and so on.

### Solution

这是一个 base-$c$ coin system 的 greedy algorithm：从最大 denomination $c^k$ 向下扫描，取商 $q_i=\lfloor r/c^i\rfloor$ 枚并令余数为模。关键 exchange argument 是：任意表示中若有至少 $c$ 枚 $c^i$ coins，就可用 1 枚 $c^{i+1}$ 替换，金额不变且 coin count 减少 $c-1$。因此最优表示在每个非最大层至多有 $c-1$ 枚；逐层按 mod $c$ 的余数确定低位 coins，剩余金额再除以 $c$，恰好得到 greedy 的 base-$c$ digits。最大 denomination 可以重复使用，所以最高位的 quotient 不受 $c-1$ 限制。算法扫描 $k+1$ 种面额，time complexity 为 $O(k)$，space complexity 为 $O(1)$。

## [ALGO-BANK-14]

### Problem

> Difficulty (Algo题库): `FF`

(Schedule to minimize completion time) We are given tasks $S=\{a_1,\ldots,a_n\}$. Task $a_i$ is released at time $r_i$ and requires $p_i$ units of processing time. The machine can process one task at a time, and preemption is allowed. For a schedule $S$, let $c_S(a_i)$ be the completion time of $a_i$. Give a polynomial-time algorithm that schedules all tasks and minimizes $\sum_{i=1}^n c_S(a_i)$.

### Solution

允许抢占时，最优规则是 SRPT（Shortest Remaining Processing Time）：每当机器可运行时，在已释放且未完成的任务中选择剩余处理时间最短者；新任务到达且更短时立即抢占。事件只发生在任务释放或任务完成，使用按剩余时间的最小堆即可模拟。证明可用交换论证：若某时刻较短的可用任务 $b$ 等待，而机器处理剩余量更大的任务 $a$，交换随后两段处理，使 $b$ 先得到相同长度的处理不会违反释放约束，并使较短任务不晚完成、较长任务不更早完成；重复消除逆序得到 SRPT。也可由 $\sum_i c_i=\int_0^\infty N(t)\,dt$ 看出 SRPT 在每个时刻尽快减少未完成任务数。排序释放时间和堆操作给出 $O(n\log n)$ 时间、$O(n)$ 空间。易错点是使用“剩余处理时间”而不是原始 $p_i$，并在新任务到达时允许抢占。

## [ALGO-BANK-15]

### Problem

> Difficulty (Algo题库): `FFF`

We are given an unweighted undirected graph $G$. Let $M$ be a matching in $G$ that has no augmenting path of length smaller than $2t+1$. Let $M^*$ be a maximum matching in $G$. Show that

$$|M|\ge \frac{t}{t+1}|M^*|.
$$
### Solution

考虑对称差图 $H=(V,M\triangle M^*)$。其每个连通分量是交替环或交替路；环中两种匹配边数相等。若某条路中 $M^*$ 边比 $M$ 边多，则它的两个端点未被 $M$ 匹配而被 $M^*$ 匹配，因而是 $M$ 的增广路。设该增广路含 $2\ell+1$ 条边，则其中有 $\ell$ 条 $M$ 边、$\ell+1$ 条 $M^*$ 边。题设最短增广路长度至少为 $2t+1$，故 $\ell\ge t$，从而该分量贡献满足 $\ell/(\ell+1)\ge t/(t+1)$。其他分量中 $M$ 边数不少于 $M^*$ 边数，逐分量相加即得结论。易错点是只需分析 $M^*$ 比 $M$ 多的增广路；交替环和非增广路径不会降低总比值。

## [ALGO-BANK-16]

### Problem

> Difficulty (Algo题库): `FFF`

We are given $n$ jobs and one server. Job $j$ has a profit $p_j$, release time $r_j$, and completion time $c_j$. If job $j$ is scheduled, the server must process it continuously from $r_j$ to $c_j$ and earns profit $p_j$; no partial profit is obtained if the job is not finished. The server can process at most $k$ jobs at any time. Design a polynomial-time algorithm finding a feasible schedule maximizing total profit.

### Solution

把每个时间端点排序，建立时间节点 $t_0<\cdots<t_q$。相邻节点之间连容量 $k$、费用 $0$ 的边；每个任务 $j$ 增加从 $r_j$ 到 $c_j$ 的容量 $1$、费用 $-p_j$ 的边。令源点为最早端点、汇点为最晚端点，发送 $\min\{k,n\}$ 单位流并求最小费用。流沿时间递增，使用任务边就等价于选择该任务；相邻时间边的容量保证任何时间段内最多有 $k$ 个选中区间。整数容量使最优流可取整数，流分解成若干条时间路径即给出可行调度。反向地，任意重叠数不超过 $k$ 的区间集合可按区间图着色成至多 $k$ 条不相交链，转成同样的流。最大利润等于最小费用的相反数。网络规模 $O(n)$，用 successive shortest augmenting path 等标准最小费用流算法可在多项式时间完成。易错点是任务边容量为 $1$、时间边容量为 $k$，以及费用应取 $-p_j$。

## [ALGO-BANK-17]

### Problem

> Difficulty (Algo题库): `FFF`

Given an undirected graph $G=(V,E)$, a feedback set is a set $X\subseteq V$ such that $G-X$ has no cycles. The undirected feedback set problem asks whether $G$ contains a feedback set of size at most $k$. Show that the problem is NP-complete.

### Solution

从 Vertex Cover 归约。给定图 $G=(V,E)$ 和整数 $K$，保留每条原边 $uv$，并为每条边添加 $K+1$ 个新顶点 $x_{e,1},\ldots,x_{e,K+1}$，每个新顶点都与 $u,v$ 相连，于是得到 $K+1$ 个三角形。若顶点覆盖 $C$ 大小不超过 $K$，删除 $C$ 后每个新顶点至多连接一个原顶点，图无环。反之，若反馈集大小不超过 $K$ 且某条原边两端均未删，则这 $K+1$ 个三角形中每个都必须删除其新顶点，至少需要 $K+1$ 个顶点，矛盾；所以反馈集本身给出顶点覆盖。该构造在 $K\le |V|$ 时规模多项式（$K\ge|V|$ 的 Vertex Cover 实例可直接判定）。易错点是只加一个三角形不足以迫使选择原端点，必须复制 $K+1$ 次。

## [ALGO-BANK-18]

### Problem

> Difficulty (Algo题库): `FF`

(Rearrangeable matrix) Let $M=\{m_{ij}\}_{1\le i,j\le n}$ be an $n\times n$ 0/1 matrix. We call $M$ rearrangeable if there are a permutation $\pi$ of rows and a permutation $\tau$ of columns such that the matrix $M'$ obtained by applying them has every diagonal entry $m'_{ii}$ equal to 1.

(a) Give an example of a matrix that is not rearrangeable but has at least one 1 in every row and every column.

(b) Give a polynomial-time algorithm deciding whether a matrix is rearrangeable.

### Solution

**(a) 反例。** 取

$$\begin{pmatrix}
1&0&0\\
1&0&0\\
0&1&1
\end{pmatrix},
$$
每行和每列都至少有一个 $1$，但前两行的邻居集合只有第一列，违反 Hall 条件：两行无法匹配到两个不同列。因此不存在行、列置换能把它变成对角线全为 $1$ 的矩阵。

**(b) 匹配判定。** 构造二分图 $B=(R\cup C,E_B)$：每个矩阵行 $i$ 对应左侧顶点 $R_i$，每个矩阵列 $j$ 对应右侧顶点 $C_j$，且 $R_iC_j\in E_B$ 当且仅当 $m_{ij}=1$。求最大二分图匹配；匹配大小为 $n$ 当且仅当矩阵可重排。使用 Hopcroft--Karp，$V_B=2n$、$E_B\le n^2$，时间为 $O(E_B\sqrt{V_B})=O(n^2\sqrt n)$，空间为 $O(E_B+V_B)=O(n^2)$（稠密表示）。

## [ALGO-BANK-19]

### Problem

> Difficulty (Algo题库): `FFF`

(Turán's bound) Given a graph $G=(V,E)$, let $\deg(v)$ be the degree of vertex $v$, and let $\alpha(G)$ be the size of a maximum independent set. Prove

$$\alpha(G)\ge\sum_{v\in V}\frac{1}{\deg(v)+1}.
$$
You may use the greedy algorithm that repeatedly adds a lowest-degree vertex and deletes all its neighbors.

### Solution

运行题目给出的最低度贪心：在当前图中选一个最低度顶点 $v$，加入独立集，并删除 $v$ 及其当前邻居 $S$。设当前最低度为 $d$。对每个 $u\in S$，原图度数满足 $\deg_G(u)\ge\deg_{\text{current}}(u)\ge d$，所以

$$\sum_{u\in S}\frac1{\deg_G(u)+1}\le\frac{d+1}{d+1}=1.
$$
各轮删除的集合互不相交并覆盖所有顶点，故整个右端总和不超过贪心选出的顶点数；该集合本身独立，因此其大小不超过 $\alpha(G)$。易错点是分母必须使用原图度数，而最低度性质要应用于当前剩余图；不能直接声称每轮删除顶点的原图度数都相等。

## [ALGO-BANK-20, PER20S-A3]

### Problem

> Difficulty (Algo题库): `FFF`

(Multiple interval scheduling) A single processor can work on only one job at any point in time. Each job requires a set of disjoint time intervals during which it must be processed. For example, a job may require the processor from 10am to 11am and from 1pm to 2pm. Given a set of jobs and an integer $k$, decide whether at least $k$ jobs can be processed. Show that the problem is NP-complete. (Hint: Maximum Independent Set is a possible source problem.)

### Solution

从 Maximum Independent Set 归约。给定图 $G=(V,E)$，为每条边 $e$ 分配一个唯一的公共时间段 $I_e$，再为每个顶点 $v$ 分配一个只属于它的私有时间段 $J_v$。构造工作 $J_v$，其所需区间集合为 $J_v$ 加上所有与 $v$ incident 的 $I_e$；同一工作的这些区间彼此不交。两个工作所需区间发生重叠当且仅当对应顶点相邻，因此可同时处理的工作集合恰好是独立集。问题属于 NP，因为给定工作子集可在多项式时间检查区间是否两两冲突。易错点是给每条边使用同一个公共区间，并为孤立顶点补私有区间，否则可能无法保持“每个工作有区间”或无法精确表达邻接关系。

## [ALGO-BANK-21]

### Problem

> Difficulty (Algo题库): `FFF`

You have $m$ slow machines and $k$ fast machines and $n$ jobs. Job $i$ takes time $t_i$ on a slow machine and time $t_i/2$ on a fast machine. Assign each job to a machine to minimize the makespan (the maximum load of any machine). Design a polynomial-time approximation algorithm with makespan at most three times optimum.

### Solution

令每台慢机器速度为 $1$、快机器速度为 $2$。按任意顺序处理任务；对任务 $i$，把它分配给使“当前负载加上该任务在该机器上的处理时间”最小的机器。设最终完成的最后一个任务为 $j$，在它分配前各机器负载为 $L_\ell$，机器速度为 $s_\ell\in\{1,2\}$。用速度作权求平均，得到

$$C\le\frac{\sum_\ell s_\ell L_\ell+(m+k)t_j}{m+2k}
\le\frac{\sum_i t_i}{m+2k}+t_j.
$$
最优 makespan 满足 $\mathrm{OPT}\ge\sum_i t_i/(m+2k)$（总速度下界）和 $\mathrm{OPT}\ge t_j/2$（单任务最快处理时间下界），故 $C\le3\mathrm{OPT}$。实现直接枚举 $m+k$ 台机器，时间 $O(n(m+k))$，空间 $O(m+k)$。易错点是平均时要用机器速度作权；普通不加权平均不能得到总速度下界。

## [ALGO-BANK-22]

### Problem

> Difficulty (Algo题库): `FF`

(Densest $k$-subgraph) Given an undirected graph $G=(V,E)$, choose a subset $S$ of $k$ vertices maximizing the number of edges in the induced graph $G[S]$. Formulate the decision version and show that it is NP-complete.

### Solution

决策版为：给定 $G,k,q$，是否存在恰含 $k$ 个顶点的集合 $S$，使 $G[S]$ 至少有 $q$ 条边。证书是 $S$，直接数诱导边即可验证，故属于 NP。由 CLIQUE 归约：对 $(G,k)$ 取同一图和 $q=\binom{k}{2}$。$k$ 个顶点最多只有 $\binom{k}{2}$ 条边，因此达到该阈值当且仅当它们两两相邻，即构成 $k$-clique。构造保持图不变且为多项式时间。易错点是“至少 $q$ 条边”与“恰好 $q$ 条边”的等价只在阈值取完全图最大边数时成立。

## [ALGO-BANK-23]

### Problem

> Difficulty (Algo题库): `FFF`

(Maximum coverage) Given a ground set $U$ of $n$ elements and subsets $S_1,\ldots,S_m$, choose $k$ subsets maximizing the cardinality of their union.

(a) Formulate the decision version and show that it is NP-complete.

(b) Design a polynomial-time approximation algorithm with approximation ratio $1-1/e$.

### Solution

**(a) 决策版与 NP 完全性。** 给定 $U,S_1,\ldots,S_m,k,L$，问是否存在至多 $k$ 个（或按题面恰好 $k$ 个）集合，使并集大小至少为 $L$。证书是被选集合的索引，计算并集并比较其大小可在多项式时间完成，因此问题属于 NP。由 Set Cover 归约，令 $L=|U|$，则“至多 $k$ 个集合覆盖 $U$”恰好是该决策问题的特例。若采用恰好 $k$ 的版本且 $k\le m$，任何使用少于 $k$ 个集合的解都可从未选集合中补到 $k$ 个，且并集不会缩小；$k>m$ 的边界按题面约定单独判定。因此该决策问题 NP-hard，从而 NP-complete。直接验证和归约规模均为输入大小的多项式。

**(b) $1-1/e$ 贪心近似。** 在标准的至多 $k$ 个集合版本中，维护当前已覆盖集合 $C_i$，每轮从未选集合中选择 $S_j$，使 $|S_j\mathbin{\backslash} C_i|$ 最大；若要求恰好 $k$ 且 $k\le m$，可在最后用未选集合补足，目标值不降。设最优 $k$ 集合覆盖 $OPT$ 个元素，贪心第 $i$ 轮后覆盖 $G_i$ 个。最优集合中至少有一个集合对最优覆盖集里尚未被 $C_i$ 覆盖的元素贡献至少 $(OPT-G_i)/k$，所以

$$G_{i+1}-G_i\ge\frac{OPT-G_i}{k}.
$$
迭代得到 $G_k\ge(1-(1-1/k)^k)OPT\ge(1-1/e)OPT$。直接实现每轮扫描 $m$ 个集合并计算至多 $n$ 个元素的边际贡献，时间 $O(kmn)$，空间 $O(n+m)$；关键是按当前未覆盖元素计算边际贡献，而不是按原始集合大小排序。

## [ALGO-BANK-24, PER23S-ALG24]

### Problem

> Difficulty (Algo题库): `FFF`

(Polynomial multiplication) Given $2n$ numbers $a_1,b_1,\ldots,a_n,b_n$, consider

$$P(x)=\prod_{i=1}^{n}(a_i x+b_i).
$$
Design an algorithm that computes the expansion of $P(x)$ in time $o(n^2)$.

### Solution

把每个线性因子视为次数 $1$ 的多项式，用平衡乘积树递归合并。若两个次数约为 $d$ 的多项式用 FFT 在 $O(d\log d)$ 时间相乘，则在乘积树第 $\ell$ 层所有子问题的总次数为 $O(n)$，每次乘法规模约 $2^\ell$，该层总时间 $O(n\ell)$。对 $O(\log n)$ 层求和得到 $O(n\log^2 n)=o(n^2)$。叶子是给定因子，根即所求展开系数。易错点是不能按顺序逐个乘（会达到 $O(n^2)$），并且 FFT 乘法需要补零到足够长度以避免循环卷积混淆。

## [ALGO-BANK-25]

### Problem

> Difficulty (Algo题库): `FF`

(Longest increasing subsequence) Given a sequence $S$ of $n$ numbers $a_1,\ldots,a_n$, a subsequence $a_{i_1},\ldots,a_{i_k}$ is increasing if $i_1<\cdots<i_k$ and $a_{i_1}<\cdots<a_{i_k}$. For example, in $S=\{2,10,7,11,8,6,12\}$, $\{2,10,11,12\}$ is increasing. Design a polynomial-time algorithm that finds a longest increasing subsequence.

### Solution

维护 tails[l]：长度为 $l+1$ 的严格递增子序列可能达到的最小末值。扫描 $a_i$ 时，用二分查找找到第一个满足 tails[l] $\ge a_i$ 的位置；将该位置更新为 $a_i$，并记录其前驱为长度 $l$ 的序列末元素。若 $a_i$ 大于所有末值，就扩展最长长度。由于使用第一个不小于 $a_i$ 的位置，重复值不会被错误地计入严格递增序列。最终从最后一层记录的位置沿前驱回溯即可得到 LIS。每个元素一次二分，时间 $O(n\log n)$，数组和前驱空间 $O(n)$。易错点是严格递增要用 lower_bound，而不是允许相等的 upper_bound。

## [ALGO-BANK-26]

### Problem

> Difficulty (Algo题库): `(a) FF; (b) FFFF; (c) FFFF`

There is a round table divided into four equal quadrants, with one cup in each quadrant. The quadrants are labeled $A,B,C,D$ and do not move. Initially each cup is randomly face-up or face-down. You are blindfolded and stand at the table. On each turn, instruct a genie which positions to flip (possibly none or all four). If all cups are face-up, the genie tells you that you have won; otherwise he randomly rotates the cups (possibly not rotating them) and you play another turn.

(a) Give a strategy that wins in a finite number of moves. The solution is not unique. A rotation can only produce one of $(A,B,C,D)$, $(B,C,D,A)$, $(C,D,A,B)$, or $(D,A,B,C)$.

(b) Show that a strategy guarantees a win when the number of cups $N$ is a power of 2.

(c) Show that no strategy guarantees a win when $N$ is not a power of 2. Partial credit is available for the case where $N$ is odd and larger than 3.

### Solution

统一把朝下记为 $1$、朝上记为 $0$，所以状态属于 $\mathbb F_2^N$；翻转向量是加法，旋转是循环移位 $R$。翻转后先检查是否全为 $0$，只有未获胜时精灵才旋转。因而当前状态恰好等于本步翻转向量时立即获胜。

**(a) 四杯策略。** 令坐标 $A,B,C,D$ 对应 $1,x,x^2,x^3$，并在特征 $2$ 下令 $y=1+x$。下面的 16 个固定翻转指令保证获胜；空指令记为 $\varnothing$：

$$\varnothing,\ ABCD,\ AC,\ ABCD,\ AB,\ ABCD,\ AC,\ ABCD,\ A,\ ABCD,\ AC,\ ABCD,\ AB,\ ABCD,\ AC,\ ABCD.
$$
它们在 $\mathbb F_2[x]/(x^4-1)$ 中依次是 $0,y^3,y^2,y^3,y,y^3,y^2,y^3,1,y^3,y^2,y^3,y,y^3,y^2,y^3$。将指令两两分组，每组第二个向量 $u=y^3$ 在任意旋转下不变；模掉 $\langle u\rangle$ 后，每组的第一个向量正是三维同类策略的一步。如果投影状态已为零，完整状态只能是 $0$ 或 $u$，该组的第一步或第二步必获胜。因此该序列有限步必胜，长度为 $16$，构造和执行均为常数时间（或按位表示为 $O(16\cdot4)$）。

**(b) $N$ 为 $2$ 的幂。** 在特征 $2$ 下 $x^N-1=(x+1)^N$。令 $y=x+1$，把状态模块写成 $V_d=\mathbb F_2[y]/(y^d)$，最终取 $d=N$；旋转由乘以 $1+y$ 表示。对 $1\le d\le N$，归纳构造一个有限获胜序列。$d=1$ 时旋转恒等，序列 $[0,1]$ 先检查零状态，随后把唯一非零状态翻为零。若 $u=y^{d-1}$，则 $yu=0$，所以任意旋转固定 $u$，且商空间 $V_d/\langle u\rangle\cong V_{d-1}$。把 $V_{d-1}$ 的每个指令提升到 $V_d$，并在其后追加一次翻 $u$：若第一步后商投影为零，状态只能是 $0$ 或 $u$，追加步必获胜；若投影非零，则追加步只改变被商掉的分量，商空间继续按低维策略推进。归纳得到 $d=N$ 时的有限策略；长度递推为 $L_1=2$、$L_d=2L_{d-1}$，故 $L_N=2^N$。生成该序列需 $O(N2^N)$ 位操作，执行长度为 $2^N$。

**(c) $N$ 不是 $2$ 的幂。** 写成 $N=2^m q$，其中奇数 $q>1$。取 $x^q-1$ 中不等于 $x+1$ 的不可约因子 $f$，令 $F=\mathbb F_2[x]/(f)$，并记 $\alpha$ 为 $x$ 的像。$\alpha$ 的阶 $r>1$ 为奇数，且 $f$ 整除 $x^N-1$，因此有与旋转交换的满射

$$\pi:\mathbb F_2[x]/(x^N-1)\longrightarrow F,
$$
旋转 $j$ 位在投影中就是乘以 $\alpha^j$。对任意有限的预定指令序列 $w_1,\ldots,w_T$，记 $a_i=\pi(w_i)$。选取初始投影 $z_0\ne a_1$ 并提升为真实状态；归纳地，若 $z_{i-1}\ne a_i$，则 $h=z_{i-1}+a_i\ne0$。$\alpha^j h$ 在一个周期内有 $r\ge3$ 个不同值，至多一个旋转指数会使它等于下一指令投影 $a_{i+1}$，所以精灵总能选另一个旋转，使 $z_i\ne a_{i+1}$。于是整个有限序列都不获胜。盲人在未获胜时只得到同一个“继续”反馈，因此任何有限自适应策略沿该路径仍等价于某个有限指令序列；故不存在保证获胜的有限策略。给定候选序列，反策略可逐步用有限域运算构造，时间为序列长度乘以多项式有限域运算成本。

## [ALGO-BANK-27]

### Problem

> Difficulty (Algo题库): `FFFFF`

This problem generalizes the preceding cup problem. Let $N,K\ge2$ be fixed positive integers. An unknown vector $V$ of length $N$ has entries in $\{0,\ldots,K-1\}$. On each move, propose a vector $W$ of the same type. A genie chooses a secret $J\in\{0,\ldots,N-1\}$ and rotates $W$ by $J$ positions, with $\operatorname{Rot}(W,J)$ equal to the last $N-J$ entries followed by the first $J$ entries. The genie replaces

$$V\leftarrow (V+\operatorname{Rot}(W,J))\pmod K.
$$
If the new $V$ is all zero, we win; otherwise continue. For which pairs $(N,K)$ does a fixed finite sequence of moves guarantee a win? Prove that these pairs admit such a sequence and no other pairs do.

### Solution

令 $A=(\mathbb Z_K)^N$，$R$ 表示循环移位。这里每一步是 $v\leftarrow v+R^j w$：精灵只旋转本步提案 $w$，不会旋转原状态 $v$。结论是存在固定有限策略当且仅当 $N=p^m$ 且 $K=p^e$，其中 $p$ 是同一个素数。若 $N,K$ 是 $p$ 的幂，则 $A$ 是有限 $p$-群，而循环群 $\langle R\rangle$ 也是 $p$-群。其在 $A[p]=\{a:pa=0\}$ 上的作用必有非零不动点 $u$，且 $u$ 的阶为 $p$。形式化归纳时把命题推广为任意有限交换 $p$-群 $A$ 与任意以自同构作用于 $A$ 的 $p$-群 $G$；原题对应 $A=(\mathbb Z_{p^e})^N$、$G=C_N$，而 $A/\langle u\rangle$ 仍属于该类。每条商空间提案之后插入 $p-1$ 次加 $u$，在商空间已归零时便能清掉剩余的 $cu$。若某个 $p\mid K$ 但 $N$ 不是 $p$ 的幂，将坐标模 $p$ 并投影到一个非平凡旋转特征对应的有限域；每个非零提案的旋转轨道至少有两个增量，精灵可逐步避免投影状态归零。因此策略存在会迫使 $N$ 对 $K$ 的每个素因子都是幂；由于 $N\ge2$，这等价于 $N,K$ 是同一素数的幂。

## [ALGO-BANK-28]

### Problem

> Difficulty (Algo题库): `FFF`

Every graph with $n\ge3$ vertices and minimum degree at least $\lceil n/2\rceil$ has a Hamiltonian cycle. Prove this statement. (Hint: consider a longest path.) A path is a sequence of adjacent edges, and a Hamiltonian cycle visits every vertex exactly once.

### Solution

先证图连通：若有两个非空分量，大小为 $s$ 的分量中顶点度数至多 $s-1$，而最小度至少 $\lceil n/2\rceil$，故每个分量都必须大于 $n/2$，矛盾。取最长路径 $P=v_1\cdots v_k$。端点没有路径外邻居；定义

$$A=\{i: v_1v_{i+1}\in E\},\qquad
B=\{i: v_iv_k\in E\},\quad 1\le i\le k-1.
$$
有 $|A|=\deg(v_1)$、$|B|=\deg(v_k)$，且 $|A|+|B|\ge n>k-1$，所以交集非空。交集中的 $i$ 给出包含 $P$ 全部顶点的环。若 $k<n$，连通性保证环外存在与环相邻的顶点；从该顶点接到环并绕环走一周得到 $k+1$ 个顶点的路径，矛盾。因此 $k=n$，该环是 Hamilton 环。易错点是先说明图连通，并在环外扩展路径时删除环的一条边以得到简单路径。

## [ALGO-BANK-29]

### Problem

> Difficulty (Algo题库): `FF`

(Catch a car without knowing anything) We have an infinite road $(-\infty,+\infty)$ and a car whose initial position $p$ at time 0 is an unknown integer. The car runs at a fixed, unknown integer velocity $v$; $v$ may be negative. At each time step, make at most one query of the form “Is the car at integer position $x$ now?” Design a query strategy guaranteeing a “yes” answer in finite time. (The position at time $t$ is $p+vt$.)

### Solution

把所有整数对 $(p,v)\in\mathbb Z^2$ 按 $|p|+|v|$ 的对角层枚举，每层按固定顺序列出有限个 pair。第 $q$ 次查询对应第 $q$ 个 pair $(p_q,v_q)$，在当前时刻 $t=q$ 询问位置 $x=p_q+v_qt$。若真实参数恰为该 pair，此次必回答 yes；若提前遇到其他 pair 的轨迹位置，也只会更早成功。任意固定 $(p,v)$ 出现在有限层，因此保证有限时间成功。易错点是必须枚举负位置和负速度，且查询位置要用“候选 pair 在当前时刻的预测值”，不能只查询候选初始位置。

## [ALGO-BANK-30]

### Problem

> Difficulty (Algo题库): `FFF`

(Turán's bound) Given a graph $G=(V,E)$, let $\deg(v)$ be the number of edges incident on $v$ and let $\alpha(G)$ be the size of a maximum independent set. Prove

$$\alpha(G)\ge\sum_{v\in V}\frac{1}{\deg(v)+1}.
$$
### Solution

运行题目给出的最低度贪心：在当前图中选一个最低度顶点 $v$，加入独立集，并删除 $v$ 及其当前邻居 $S$。设当前最低度为 $d$。对每个 $u\in S$，原图度数满足 $\deg_G(u)\ge\deg_{\text{current}}(u)\ge d$，所以

$$\sum_{u\in S}\frac1{\deg_G(u)+1}\le\frac{d+1}{d+1}=1.
$$
各轮删除的集合互不相交并覆盖所有顶点，故整个右端总和不超过贪心选出的顶点数；该集合本身独立，因此其大小不超过 $\alpha(G)$。易错点是分母使用原图度数，而最低度性质应用于当前剩余图；不能直接声称每轮删除顶点的原图度数都相等。

## [ALGO-BANK-31]

### Problem

> Difficulty (Algo题库): `FFFF`

(Traveling salesman in the unit square) Given $n$ points in the unit square $[0,1]\times[0,1]$, let $|uv|$ denote Euclidean distance. A traveling-salesman tour starts at a point, visits every point exactly once, and returns to the start.

(a) Prove that some tour $(v_1,v_2,\ldots,v_n,v_1)$ satisfies

$$|v_1v_2|^2+|v_2v_3|^2+\cdots+|v_{n-1}v_n|^2+|v_nv_1|^2\le4.
$$
(b) Prove that some tour satisfies

$$|v_1v_2|+|v_2v_3|+\cdots+|v_{n-1}v_n|+|v_nv_1|\le2\sqrt n.
$$
### Solution

**(a) 平方边长和。** 使用非钝角三角形路径引理：若三角形边长为 $a\le b\le c$，则可找到一条连接最长边两个端点、经过给定点集的路径，其平方边长和至多为 $a^2+b^2$。将单位正方形沿对角线 $AB$ 分成两个直角等腰三角形；对角线上的输入点只分配给其中一侧。把 $A,B$ 加入每侧的点集作为路径端点后，路径引理给出两条 $A$ 到 $B$ 的路径，每条代价至多 $1^2+1^2=2$。将一条反向后与另一条拼成闭 walk，代价至多 $4$，并且每个输入点只出现一次。

若 $A$ 或 $B$ 不是输入点，就从闭 walk 中删除该人工角点并连接它的两个邻点。正方形在每个角点处的内角为 $90^\circ$，所以两条相邻边的夹角不超过 $90^\circ$；由余弦定理，捷径的平方长度不超过被替换的两条边的平方长度之和。若 $n\le2$，直接连接输入点成环即可。因此 (a) 成立。给定路径引理的构造，点分配、拼接和删角点只需 $O(n)$ 次几何 bookkeeping；路径引理本身的实现代价取决于其具体实现，题面只要求存在性。

**(b) 周长。** 取 (a) 中的 tour，由 Cauchy--Schwarz 不等式，周长不超过 $\sqrt{n\cdot4}=2\sqrt n$。计算该上界只需扫描 $n$ 条边一次，时间 $O(n)$；若连同 tour 存储，空间为 $O(n)$。

## [ALGO-BANK-32]

### Problem

> Difficulty (Algo题库): `(a) F; (b) F; (c) FFFF`

(a) Show that a graph with maximum degree $\Delta$ can be colored with $\Delta+1$ colors.

(b) Given a 3-colorable graph $G=(V,E)$, show that the neighbors of any vertex can be 2-colored in polynomial time, when possible.

(c) Given a 3-colorable graph $G=(V,E)$, design a polynomial-time algorithm finding an $O(\sqrt{|V|})$-coloring of $G$.

### Solution

(a) 按任意顶点顺序贪心着色。一个顶点至多有 $\Delta$ 个已着色邻居，因此从 $\Delta+1$ 种颜色中总能找到可用颜色。

(b) 对任意顶点 $v$，若 $G$ 是 3-可着色的，则 $N(v)$ 中的顶点不能使用 $v$ 在某个 3-着色中的颜色，所以 $G[N(v)]$ 是二分图。直接对该诱导子图 BFS/DFS 做二分着色；若发现奇环则报告不可行。

(c) 反复选择当前度数至少 $\lceil\sqrt n\rceil$ 的顶点 $v$，用一个新颜色给 $v$，再用 (b) 的二分算法给 $N(v)$ 使用两个新颜色，然后删除 $\{v\}\cup N(v)$。每轮删除至少 $\sqrt n$ 个顶点，轮数至多 $\sqrt n$。剩余图最大度小于 $\sqrt n$，用 (a) 再用至多 $\sqrt n+1$ 个新颜色贪心着色。不同轮次使用互不相同的颜色，因而跨轮边也不会冲突；总颜色数为 $O(\sqrt n)$，运行时间为多项式。易错点是二分着色只用于当前顶点的邻居诱导图，并且每轮应删除中心及其全部邻居。

## [ALGO-BANK-33]

### Problem

> Difficulty (Algo题库): `FFFFF`

Each edge $e$ of a graph $G$ has two positive costs $A_e$ and $B_e$. Find a spanning tree $T$ minimizing

$$\left(\sum_{e\in T}A_e\right)\left(\sum_{e\in T}B_e\right).
$$
The algorithm should run in polynomial time.

### Solution

设 $\alpha(T)=\sum_{e\in T}A_e$、$\beta(T)=\sum_{e\in T}B_e$。由 AM--GM，固定一棵树时有等价目标

$$\alpha(T)\beta(T)=\min_{\lambda>0}\frac{(\lambda\alpha(T)+\beta(T))^2}{4\lambda},
$$
等号在 $\lambda=\beta(T)/\alpha(T)$ 处取到。固定 $\lambda$ 最小化 $\lambda\alpha(T)+\beta(T)$ 就是边权 $w_e(\lambda)=\lambda A_e+B_e$ 下的 MST。若 $T^*$ 是乘积最优树，取 $\lambda^*=\beta(T^*)/\alpha(T^*)$。对任意树 $T$，由最优性和 AM--GM，

$$\lambda^*\alpha(T)+\beta(T)
\ge 2\sqrt{\lambda^*\alpha(T)\beta(T)}
\ge 2\sqrt{\lambda^*\alpha(T^*)\beta(T^*)}
=\lambda^*\alpha(T^*)+\beta(T^*).
$$
所以 $T^*$ 是某个参数 $\lambda^*>0$ 下的 MST。所有边权 $w_e(\lambda)$ 都是仿射函数；任意两条不重合的边权函数至多有一个有限交点，只枚举其中满足 $\lambda>0$ 的交点并去重。若两条函数完全相同，则它们在全参数范围形成 persistent tie，不产生断点；相同函数的 $A_e,B_e$ 也相同，故字典序键 $(w_e,A_e)$、$(w_e,-A_e)$ 仍相等，任意取舍不影响 $\alpha$。枚举这些有限断点及每个相邻开区间的一个代表参数，就覆盖了每一种参数化 MST face，包括只在断点出现的 tie。若没有正断点，则唯一开区间为 $(0,+\infty)$，取 $\lambda=1$。每个参数下，用 Kruskal 并以 $(w_e,A_e)$、$(w_e,-A_e)$ 作字典序边权，分别取得该 MST face 中 $\alpha(T)$ 最小和最大的树。若 face 上 $\lambda\alpha(T)+\beta(T)=W$，则 $\alpha(T)\beta(T)=\alpha(T)(W-\lambda\alpha(T))$ 是关于 $\alpha(T)$ 的凹函数，最小值在可行 $\alpha$ 的两端取得；因此每个 face 的最优乘积都在这两棵候选树之一达到。算法只处理 $O(|E|^2)$ 个参数值，不枚举生成树。

## [ALGO-BANK-34]

### Problem

> Difficulty (Algo题库): `FFF`

(Coupon collector) Initially there are $n$ empty bins. In each round, throw a ball into a uniformly random bin. Let $T$ be the number of rounds needed until no bin is empty. Show that

$$\mathbb{E}[T]=nH_n,\qquad H_n=\sum_{i=1}^{n}\frac1i.
$$
### Solution

这是 coupon-collector process。已有 $i$ 个非空 boxes 时，下一次命中新 box 的概率是 $(n-i)/n$，因此 waiting time $X_i$ 服从参数 $(n-i)/n$ 的 geometric distribution，期望为 $n/(n-i)$。总时间 $T=\sum_{i=0}^{n-1}X_i$，由 linearity of expectation 得到 $\mathbb E[T]=\sum_{i=0}^{n-1}n/(n-i)=n\sum_{j=1}^n1/j$。不需要假设各阶段独立；几何分布采用“成功所在轮次”计数。

## [ALGO-BANK-35, PER14S-4, PER20S-A2]

### Problem

> Difficulty (Algo题库): `FFF`

(Source note: PER14S-4 and PER20S-A2 state this problem with positive edge costs and explicitly allow $|U|\ne|V|$; the bank source itself gives no such additional restrictions.)

Show that finding a minimum-cost matching with exactly $k$ edges in a bipartite graph can be solved in polynomial time.

### Solution

把二分图匹配转成最小费用流：源点连每个左顶点，容量 $1$、费用 $0$；原图边方向从左到右，容量 $1$、费用为该边成本；每个右顶点连汇点，容量 $1$、费用 $0$。发送恰好 $k$ 单位流。容量约束保证每个顶点至多参与一条边，积分流分解成 $k$ 条单位路径正好对应 $k$ 条匹配边，费用相同。若最大流小于 $k$ 则无可行匹配；否则用标准最小费用 $k$-流算法在多项式时间内求解。边成本为正时不存在负环，successive shortest augmenting path 可直接使用。

## [ALGO-BANK-36]

### Problem

> Difficulty (Algo题库): `FFF`

A vertex cover is a set of vertices incident to every edge. An independent set is a set of vertices with no edge between two selected vertices. Prove:

(a) In any bipartite graph, the number of edges in a maximum matching equals the number of vertices in a minimum vertex cover.

(b) In any bipartite graph, the size of a maximum independent set equals the total number of vertices minus the number of edges in a maximum matching.

### Solution

**(a) König 定理。** 设 $M$ 是最大匹配。任意匹配中的边两两不共端点，任何顶点覆盖必须覆盖每条匹配边，因此 $|C|\ge|M|$。从未匹配的左侧顶点出发，沿非匹配边由左到右、沿匹配边由右到左做交替可达搜索，记可达集合为 $Z$，并取

$$C=(L\mathbin{\backslash} Z)\cup(R\cap Z).
$$
交替可达性的定义保证 $C$ 覆盖每条边；同时每条匹配边恰有一个端点落在 $C$，所以 $|C|=|M|$。这与下界合起来证明最小顶点覆盖大小等于最大匹配大小。用 Hopcroft--Karp 求 $M$ 并做一次可达搜索，时间为 $O(E\sqrt V)$，空间为 $O(E+V)$。

**(b) 最大独立集。** 对任意图，$I$ 是独立集当且仅当 $V\mathbin{\backslash} I$ 是顶点覆盖。因此最大独立集大小等于 $|V|$ 减去最小顶点覆盖大小；代入 (a) 得 $\alpha(G)=|V|-|M|$。先执行 (a) 的匹配算法，再取顶点覆盖的补集即可构造最大独立集，复杂度仍为 $O(E\sqrt V)$ 时间和 $O(E+V)$ 空间。

## [ALGO-BANK-37]

### Problem

> Difficulty (Algo题库): `FFFF`

Given an undirected edge-weighted graph $G=(V,E)$, design a polynomial-time algorithm that finds a minimum-weight subset $E'\subseteq E$ such that every vertex is incident to at least one edge in $E'$.

### Solution

先检查孤立点；若存在则无边覆盖。将所有负权边 $N$ 强制加入答案，因为加边不会破坏覆盖而会降低总权。令 $R$ 为未被 $N$ 覆盖的顶点；$R$ 中顶点的所有 incident 边都已是非负权。对 $v\in R$ 令 $m(v)$ 为其最小 incident 边权，设 $B=\sum_{v\in R}m(v)$，并令 $E_R=\{uv\in E\mathbin{\backslash} N:\{u,v\}\cap R\ne\varnothing\}$。对 $uv\in E_R$ 定义

$$c(uv)=w(uv)-\mathbf 1_{u\in R}m(u)-\mathbf 1_{v\in R}m(v).
$$
该 $E_R$ 排除已纳入的负边和与 $R$ 无关的边。在这些修正权上求任意基数的最小权匹配 $M$（空匹配允许；等价地只保留负修正权边），再给每个未被 $M$ 覆盖的 $v\in R$ 补一条达到 $m(v)$ 的边。负修正边只能连接两个 $R$ 顶点，因为与已覆盖顶点相连的残余边满足 $w(uv)-m(v)\ge0$。正确性来自残余 edge cover 的分解：从任意补边集合去掉与 $R$ 无关的边，再取其 $R$--$R$ 边的极大匹配；未匹配的 $R$ 顶点可用互不相同的 incident 边覆盖，每条代价至少为相应的 $m(v)$，从而得到基准成本加匹配修正成本的下界；反向构造达到该界。一般图最小权匹配（Blossom）是多项式时间算法。

## [ALGO-BANK-38]

### Problem

> Difficulty (Algo题库): `FFFF`

A cycle cover of an undirected graph is a collection of vertex-disjoint cycles, each containing at least three vertices, such that every vertex belongs to exactly one cycle. In an edge-weighted graph, the weight of a cycle cover is the sum of the weights of its edges. Given an undirected edge-weighted graph $G=(V,E)$, design a polynomial-time algorithm finding a minimum-weight cycle cover.

### Solution

每个顶点恰好属于一个环，等价于选择一个每个顶点度数恰为 $2$ 的 spanning 2-factor；在简单无向图中 2-factor 的每个连通分量自动是长度至少 3 的环。最小权 2-factor 是加权 matching 的经典可解问题，可用 Edmonds 的 weighted 2-factor/配对归约求解。若不存在 2-factor，则没有 cycle cover。关键是不能直接用二分图 assignment，因为那会允许无向边被反向选两次形成长度 2 的伪环。

## [ALGO-BANK-39]

### Problem

> Difficulty (Algo题库): `FFF`

(A wolf, a goat, and a cabbage)

(a) A man must transport a wolf, a goat, and a cabbage across a river. His boat holds the man and at most one other item. Without the man, the wolf eats the goat and the goat eats the cabbage. Show how he can transport all three safely.

(b) Generalize the problem. There are $n$ objects and a set of pairs that cannot remain together on either bank without the man's supervision. The boat holds the man and at most $k<n$ objects. Design an algorithm deciding whether the man can transport all objects to the other side, and give its running time.

### Solution

(a) 顺序为：带山羊过河，独自返回；带狼过河，带山羊返回；带卷心菜过河，独自返回；最后带山羊过河。

(b) 用状态 $(S,s)$ 表示已经在对岸的物品集合 $S$ 和人在左岸/右岸的一位。状态合法当且仅当不在人的一侧的每一边都不包含禁配对。一次动作把人带着至多 $k$ 个物品从一岸移到另一岸，要求出发岸卸货后和到达岸卸货后都合法。对最多 $2^{n+1}$ 个状态 BFS；到达 $(U,\text{right})$ 即成功。每个状态枚举 $\sum_{i=0}^k\binom ni$ 个候选货物子集，时间 $O(2^n\sum_{i=0}^k\binom ni\cdot n^2)$（用预处理冲突位集可降到近似 $O(2^n\sum_i\binom ni)$），空间 $O(2^n)$。

## [ALGO-BANK-40]

### Problem

> Difficulty (Algo题库): `FFF`

Without a computer or calculator, find the total sum of the digits in all integers from 1 through one million, inclusive. Show the computation details.

### Solution

先考虑 $000000$ 到 $999999$ 的 six-digit representations。每一个 position 上 $0,1,\ldots,9$ 各出现 $10^5$ 次，因此该 position 的 digit sum 为 $45\cdot10^5$；六个位合计 $27,000,000$。这些 representations 中的 leading zeros 不贡献 digit sum。最后补上整数 $1,000,000$ 的 digit sum $1$，结果为 $27,000,001$。

## [ALGO-BANK-41]

### Problem

> Difficulty (Algo题库): `FFF`

(Rumor spreading) There are $n$ people, each initially holding a different rumor. They want to share all rumors through bilateral conversations. In each conversation both parties exchange all rumors they know at that time. Devise an efficient algorithm minimizing the total number of conversations. You may assume first that $n$ is a power of 2.

### Solution

成倍传播方案并非 telephone gossip 的最优方案。对 $n\ge 4$，选四个核心人物 $c_1,c_2,c_3,c_4$，其余 $n-4$ 人称为 outsider。第一阶段让每个 outsider 与 $c_1$ 通话，共 $n-4$ 次；此时 $c_1$ 知道所有 outsider 的传闻以及自己的传闻。第二阶段依次进行
$(c_1,c_2),(c_3,c_4),(c_1,c_3),(c_2,c_4)$ 四次通话。前两次形成两组互知，第三次使 $c_1,c_3$ 全知，第四次使 $c_2,c_4$ 全知。第三阶段让每个 outsider 再与 $c_1$ 通话，共 $n-4$ 次，于是所有人全知，总数为 $2n-4$。

下界使用经典的 first/last-information argument（telephone gossip theorem）：标记每个人的第一次通话（其传闻第一次离开来源）和最后一次通话（其获得最后缺失信息）。正向追踪 first 标记、反向追踪 last 标记时，first-call 边和 reverse-last-call 边分别形成森林；为了让这些信息组件最终覆盖所有人，必要的组件连接通话计数给出任意成功方案至少需要 $2n-4$ 次通话。因此上述构造在 $n\ge4$ 时最优。小规模情形为 $g(1)=0$、$g(2)=1$、$g(3)=3$。

## [ALGO-BANK-42]

### Problem

> Difficulty (Algo题库): `FFF`

We are given a sequence of distinct numbers $A_1,\ldots,A_n$. For each number, its position in the sequence and its position in the sorted sequence differ by at most $k$, where $k$ is much smaller than $n$. Design an algorithm sorting the sequence in time less than $O(n\log n)$, with running time depending on $k$.

### Solution

若 $k=0$，位移条件已经说明数组有序，直接输出即可。设 $k\ge1$，用 $1$-based 输出位置 $i$，并令
$L_i=\min(n,i+k)$。在第 $i$ 次输出前，把所有原始下标 $j\le L_i$ 且尚未插入的 $A_j$ 放入最小堆 $H$，然后弹出 $H$ 的最小值作为第 $i$ 个输出；这等价于先插入前 $k+1$ 项，之后每轮至多插入一项。

候选窗口不变量是：在第 $i$ 次弹出时，所有尚未输出且原始下标不超过 $L_i$ 的元素都在 $H$ 中。设排序后第 $i$ 小元素的原始下标为 $p$。位移条件给出 $p\le i+k\le L_i$，所以它已在堆中且不会被前 $i-1$ 次弹出。任何尚未插入的元素都有 $j>L_i\ge i+k$，其排序位置至少为 $j-k>i$，不可能是下一个输出。因此堆顶正是第 $i$ 小元素。堆大小至多 $L_i-(i-1)\le k+1$，所以总时间为 $O(n\log(k+1))$、空间为 $O(k)$（$k=0$ 时为 $O(n)$ 直接扫描）。

## [ALGO-BANK-43]

### Problem

> Difficulty (Algo题库): `FFFF`

(One coin for freedom) A jailer sets up an $8\times8$ board with one coin on each cell, some heads up and some tails up. While prisoner $B$ is absent, the jailer points out to prisoner $A$ the cell that $B$ must guess. Prisoner $A$ must turn over exactly one coin and leave. Prisoner $B$ then enters and guesses the selected cell. They may plan beforehand but cannot communicate after the game begins. $B$ sees the board and may calculate. Can the prisoners always win, or is the game impossible?

### Solution

给 64 个格子分别标记所有 6 位二进制向量。把正面朝上的格子标签按 XOR 求和，记为 $X$；目标格标签为 $T$ 时，A 翻转标签 $X\oplus T$ 的格子。翻转该格会使总 XOR 变为 $T$。因为标签包含 0，即使 $X=T$ 也能翻转标签 0 的格子，满足恰好翻转一枚。B 计算最终 XOR 并定位对应格子。

## [ALGO-BANK-44, PER20S-A5]

### Problem

> Difficulty (Algo题库): `FFF`

(Discrepancy) We are given a set $U$ of $n$ elements and a family $F$ of $n$ subsets of $U$, each subset containing $n/2$ elements. Design a polynomial-time algorithm coloring every element of $U$ red or blue so that, for every $S\in F$,

$$|R(S)-B(S)|=o(n).
$$
Here $R(S)$ and $B(S)$ are the numbers of red and blue elements in $S$. A randomized algorithm should succeed with probability at least $0.999$.

### Solution

独立地以概率 $1/2$ 给每个元素染红/蓝。令 $X_u\in\{-1,1\}$，则任意集合的差值是 $Z_S=\sum_{u\in S}X_u$，均值为 0、项数为 $n/2$。Hoeffding 给出 $\Pr(|Z_S|\ge t)\le2e^{-t^2/n}$。取 $t=\sqrt{n\ln(2000n)}$，对 $n$ 个集合并合取后失败概率不超过 $0.001$，且 $t=o(n)$。

## [ALGO-BANK-45, ALG25F-5]

### Problem

> Difficulty (Algo题库): `FFFF`

Given an array of $n$ distinct integers, output the length of the longest interval of consecutive integers (if there is more than one, output any one). For example, for $\{0,1,5,3,2,6,8,11,7\}$ the output is 4, for the interval $\{5,6,7,8\}$. The algorithm must run in $O(n)$ time. You may assume a hash table whose insertion and lookup each take $O(1)$ time.

### Solution

把所有元素放入 hash table。只有当 $x-1$ 不在表中时，$x$ 才作为 consecutive-run 起点；从该起点递增查找直到缺失。每个 element 只属于一个被扫描的 run，故 expected time complexity 为 $O(n)$，space complexity 为 $O(n)$。题目元素互异，避免重复计数。

## [ALGO-BANK-46]

### Problem

> Difficulty (Algo题库): `FFF`

An undirected Eulerian graph is a connected graph in which every vertex has even degree. Design an efficient algorithm traversing an undirected Eulerian graph so that every edge is visited exactly once.

### Solution

使用 Hierholzer algorithm。任选起点，沿尚未使用的 edge 一直走，直到回到起点，得到一个 closed trail。如果仍有未使用的 edge，就在当前 trail 中找一个仍连接未用 edge 的 vertex，从该 vertex 继续构造新的 closed trail，再把新 trail splice 到原 trail 中；重复此过程，直到所有 edge 都被加入。

因为图连通且每个 vertex 的 degree 为偶数，沿未用 edge 行走时不会在非起点提前卡住；每次加入的 trail 都只使用尚未处理的 edge，因此最终得到的 tour 恰好访问每条 edge 一次。每条 edge 至多被扫描和标记一次，时间复杂度为 $O(|V|+|E|)$，存储图、未用 edge 标记和 tour 需要 $O(|V|+|E|)$ 空间。

## [ALGO-BANK-47]

### Problem

> Difficulty (Algo题库): `FFF`

A directed Eulerian graph is a strongly connected graph in which every vertex has equal indegree and outdegree. Design an efficient algorithm traversing a directed Eulerian graph so that every edge is visited exactly once.

### Solution

有向版本也用 Hierholzer。维护每个 vertex 的 unused outgoing edge pointer 和一个 `stack`：先压入任意起点，沿未使用的 outgoing edge 不断把下一个 vertex 压栈；当栈顶没有未用 outgoing edge 时，将其弹出并追加到 tour，最后把弹出的序列 reverse。

由于每个 vertex 的 indegree 与 outdegree 相等，沿未用弧行走时不会在非起点提前卡住；strong connectivity 保证所有弧属于同一个 Eulerian tour。每条 arc 只被处理一次，因此时间复杂度为 $O(|V|+|E|)$，存储 graph、pointer、stack 和 tour 需要 $O(|V|+|E|)$ 空间。

## [ALGO-BANK-48]

### Problem

> Difficulty (Algo题库): `FFFF`

(Chinese postman problem) Given a connected edge-weighted undirected graph $G=(V,E)$, find a shortest tour that visits each edge at least once. (For an Eulerian graph, a tour visits each edge exactly once.)

### Solution

以下按 Chinese postman problem 的标准约定假设边权非负；若允许负权无向边，则可沿该边往返任意多次使代价无界。奇度顶点集合 $O$ 必为偶数。最优邮差路线需要重复边使所有顶点变偶；重复部分可化为奇点两两配对及其最短路径。对奇点间最短路距离求最小权完美匹配，复制匹配路径后得到 Euler 多重图，再用 Hierholzer。整体多项式。

## [ALGO-BANK-49, ALG23F-7]

### Problem

> Difficulty (Algo题库): `FFFF`

Given a directed graph $G=(V,E)$ and a positive integer $k$, delete at most $k$ edges to minimize

$$\max_{v\in V}\left|d^+(v)-d^-(v)\right|.
$$
The algorithm should run in polynomial time. (Hint: solve the Chinese postman problem first and think about flow.)

### Solution

令 $b(v)=d^+(v)-d^-(v)$。对原弧 $e$ 设 $x_e\in\{0,1\}$ 表示是否删除，则

$$b'(v)=b(v)-\left(\sum_{e\text{ out of }v}x_e-\sum_{e\text{ into }v}x_e\right).
$$
对固定阈值 $D$，每条原弧作为删除弧，容量 $[0,1]$、费用 $1$。另加根节点 $r$，并对每个顶点加入 $v\to r$、$r\to v$ 两条容量 $[0,D]$、费用 $0$ 的辅助弧；要求每个 $v$ 的总流出减总流入为 $b(v)$，而 $r$ 平衡。辅助弧在 $v$ 处的净流出恰为 $b'(v)$，其可取值范围为 $[-D,D]$。反过来，任何满足 $|b'(v)|\le D$ 的删除集合都可用辅助弧表示：若 $b'(v)\ge0$，送 $b'(v)$ 单位从 $v$ 到 $r$；否则送 $-b'(v)$ 单位从 $r$ 到 $v$。因 $\sum_v b'(v)=0$，根节点也平衡。故此最小费用流可行当且仅当阈值 $D$ 可行，最小费用就是所删弧数。整数容量和节点平衡保证最优流可取整数。用标准节点供需变换将它写成最小费用 circulation；当最小费用不超过 $k$ 时该阈值可行。对 $D\in[0,|E|]$ 二分。

## [ALGO-BANK-50]

### Problem

> Difficulty (Algo题库): `(a) F; (b) F; (c) FF; (d) FFFF; (e) FFFFF`

This problem has five parts.

(a) A friend claims she can distinguish most of the time between Coke and Pepsi by taking a sip from a can containing one or the other. Using enough Coke, Pepsi, and unbiased coins, design an experiment that tests with high probability whether her assertion is true in a reasonable amount of time. You must tell her all details of the experiment before it starts.

(b) Given two graphs $G_1$ and $G_2$, decide whether they are isomorphic. What is the best deterministic or randomized algorithm you can obtain?

(c) Suppose you have an all-powerful but untrusted prover whom you may question. Design an efficient algorithm (queries and answers to the prover count as one time step) for testing isomorphism; the prover's goal is to convince you that two graphs are isomorphic, and if the prover lies the algorithm should detect it.

(d) Using such a prover, design an efficient randomized algorithm (queries and answers to the prover count as one time step) for testing non-isomorphism; the prover's goal is to convince you that two graphs are non-isomorphic, and if the prover lies the algorithm should detect it.

(e) In part (d), the prover cannot see the coins flipped by the randomized algorithm. Can the prover still be used if it sees all random choices?

### Solution

(a) 每轮用公平硬币随机决定给她 Coke 或 Pepsi，并记录她的判断是否正确；整个实验双盲且预先确定样本数 $N$ 与显著性阈值。在随机猜测的零假设下正确次数 $X\sim\mathrm{Bin}(N,1/2)$，若 $X$ 超过预先选定的上分位阈值，就拒绝零假设。若真实准确率为 $1/2+\varepsilon$，Chernoff 界给出 $N=O(\varepsilon^{-2}\log(1/\delta))$ 可把两类错误概率降至 $\delta$。

(b) 可用枚举所有 $n!$ 个顶点双射的 $O(n!\operatorname{poly}(n))$ 算法；当前最坏情形已知准多项式时间算法，但一般图同构是否有多项式算法仍未知。

(c) 图同构有简单 NP 证书：prover 给出顶点双射，verifier 检查所有点对的邻接关系是否保持。若同构则诚实 prover 必能通过；若不同构则任何 prover 都不能通过。

(d) GNI 的交互协议：verifier 随机取 $i\in\{1,2\}$，随机置换 $G_i$ 得到 $H$，让 prover 判断 $H$ 来自哪个图。若 $G_1,G_2$ 不同构，诚实 prover 总能识别来源；若同构，两种分布相同，任何 prover 单轮成功率至多 $1/2$。独立重复 $r$ 轮并且只在每轮都答对时接受，完备性仍为 1，soundness 至多 $2^{-r}$。

(e) 随机挑战必须对 prover 保密。若 prover 预先看到随机选择的 $i$ 或置换，就可直接返回正确来源，即使输入图同构也能通过，因此 soundness 消失。

## [ALGO-BANK-51]

### Problem

> Difficulty (Algo题库): PDF 未提供难度等级

Given intervals $[a_i,b_i]$, weights $c_i$, and an integer $k$, find a maximum-weight subset of intervals such that no point is contained in more than $k$ intervals.

(a) Formulate the linear program and argue why it captures the problem.

(b) Write down the dual.

(c) Try to solve the dual using a simple combinatorial algorithm, without a general LP algorithm such as simplex or ellipsoid.

(d) Give a simple combinatorial algorithm for the unweighted interval-packing problem. (Hint: the algorithm is greedy.)

Reference: “Note on scheduling intervals on-line,” Ulrich Faigle and Willem Nawijn.

### Solution

先令 $F=\min\{k,n\}$。任意点至多被全部 $n$ 个输入 interval 覆盖，所以把容量 $k$ 替换为 $F$ 不改变 feasible set；以下四问都使用 $F$。

**(a) LP formulation：**把所有不同 endpoint 排序，并把实线拆成 singleton endpoint atom 与相邻 endpoint 之间的 open elementary cell。令 $x_i\in[0,1]$ 表示是否选择 interval $i$，对每个 atom $C$ 加入

$$\sum_{i:C\subseteq[a_i,b_i]}x_i\le F.
$$
显式包含 endpoint atom，因此 closed interval 在同一点相遇时也会同时计数。按线性顺序排列后，interval-incidence matrix 具有 consecutive-ones property，因而是 totally unimodular；再加入 $x_i\le1$ 的 identity rows 仍保持 total unimodularity。于是最优 LP vertex 是 integral，正好对应一个 maximum-weight feasible subset；构造这些 atom 和 incidence 的规模至多 $O(n^2)$。

**(b) Dual：**给每个 atom constraint 一个 price $y_C\ge0$，给每个 upper bound $x_i\le1$ 一个 price $z_i\ge0$，dual 为

$$\min\ F\sum_{C\in\mathcal C}y_C+\sum_i z_i,
\qquad
\sum_{C\subseteq I_i}y_C+z_i\ge c_i,
\qquad y_C,z_i\ge0.
$$
由 LP strong duality 和 total unimodularity，dual optimum 与 primal optimum 相同，且 dual size 为 polynomial。

**(c) Weighted combinatorial algorithm：**把 atom 排列为 $\{t_1\},(t_1,t_2),\{t_2\},\ldots,(t_{q-1},t_q),\{t_q\}$。在相邻 atom 的 boundary 建立 time node；每个 atom 对应 capacity $F$、cost $0$ 的 forward arc。对 interval $[a_i,b_i]$，加入从其左边界到右边界的 capacity-one arc，cost 为 $-c_i$。发送 $F$ 单位 flow 并求 minimum-cost flow。某个 atom arc 上的 flow 是 $F$ 减去覆盖该 atom 的 selected interval 数，因此 flow feasibility 等价于 overlap constraint；integral capacity 保证选择是 integral。flow potentials 和 capacity multipliers 给出对应 dual prices。网络规模为 $O(n)$，标准 min-cost-flow 算法在 polynomial time 内完成。

**(d) Unweighted greedy：**按 start time 排序，维护在当前 start 仍 active 的 selected intervals；只有当 right endpoint 严格小于新 interval 的 start 时才删除（closed interval 中相等 endpoint 仍 overlap）。若 active 数小于 $F$，直接接受新 interval；否则当新 interval 的 end 更早时，用它替换当前 active 中 end 最晚者，否则丢弃新 interval。replacement 保持已选数量，并使未来可用空间不减少；exchange induction 因而证明 cardinality maximum。排序与 heap 更新总时间为 $O(n\log n)$，空间为 $O(n)$。

## [ALGO-BANK-52]

### Problem

> Difficulty (Algo题库): `FFFF`

Let $X\subset\mathbb{R}^3$ be a compact polyhedral body (a finite union of convex polytopes). Suppose that for every plane $P$, the intersection $X\cap P$ is contractible (a simple polygon without holes). Show that $X$ is convex.

### Solution

按标准拓扑定义，contractible 空间必须非空：恒等映射须能在该空间内同伦到一个常值映射。由于紧集 $X$ 有界，可取 $R>0$ 使 $X\subset B(0,R)$，再取平面 $P=\{(x_1,x_2,x_3):x_3=R+1\}$，则 $X\cap P=\varnothing$。空集不是 contractible，也不是 simple polygon。因此，对每个紧集，题面“对每个平面截面都 contractible”的前提都不成立，原命题按字面仅是真空蕴含。若原意是只要求 $X\cap P\ne\varnothing$ 的平面截面 contractible，则这里没有证明该非空截面版本；所需的 slicing 结论仍待核验。

## [ALGO-BANK-53]

### Problem

> Difficulty (Algo题库): `FFFF`

We are given a set $H$ of halfplanes and a set of points $P$ in $\mathbb{R}^2$. Each halfplane $h\in H$ has a positive weight $w(h)$. Find a minimum-weight subset $S\subseteq H$ covering all points in $P$, that is, $P\subseteq\bigcup_{h\in S}h$. Make the algorithm as fast as possible. (Hint: use dynamic programming.)

Reference: “Weighted Geometric Set Cover Problem Revisited.”

### Solution

这是平面半平面的**加权精确覆盖**问题，不适用一般 set-cover 贪心近似。令最优解为 $S$，严格未覆盖区域定义为 $Q=\mathbb{R}^2\mathbin{\backslash}\bigcup_{h\in S}h$，其中 $h$ 按题面作为闭半平面；这样 $Q=\varnothing$ 恰好表示所选半平面覆盖整个平面。这个测试不能换成 $\mathbb{R}^2\mathbin{\backslash}\bigcup_{h\in S}\operatorname{int}(h)=\varnothing$：例如两个互补闭半平面覆盖整平面，但其内部不覆盖共同边界。若 $Q=\varnothing$，由 Helly 定理，至多三个补半平面的交已为空，故枚举大小为 $1,2,3$ 的子集求该分支最小权。若 $Q\ne\varnothing$，因其是开半平面的有限交，它包含一般位置扰动后边界线 arrangement 的某个二维 cell。取严格包含所有输入点 $P$ 和每个扰动后二维 arrangement cell 代表点的通用凸四边形 $B$；选择四条边界线与扰动后原始边界线一般位置（无平行、无三线共点）。将四个外侧闭半平面以零权固定加入辅助实例。于是任何非空 $Q$ 都与 $B$ 相交；裁剪半平面不覆盖输入点，只将 hole 限制为有界部分，并作为可能的 DP 边界线参与递推。每个非冗余原始半平面给 hole 的一条边；对角线把左右极点间的边界拆成两个三角子问题。

论文按一般位置给出 DP：边界线两两不平行、无三线共点，输入点不落在边界线上。对有限输入，可先将每个闭半平面的边界向其外侧平移足够小的距离（即扩张半平面），使所有原本在边界上的输入点获得严格内部裕量，同时选择小于所有原本外部点间隙的距离，保持每个输入点原有的覆盖关系；再在更小的范围内微扰边界线方向和位置，消除平行/三线共点而不改变这些严格符号。随后基于微扰后的边界线 arrangement 选取 cell 代表点并构造裁剪框。故可在不改变可行集合及权重的情况下满足一般位置；该有限符号保持扰动可用充分小的有理数实现。

DP 状态是一个三角形子区域 $T$（及其作为已知 hole 边的底边）；它返回仅用与底边不相交的候选半平面覆盖 $P\cap T$ 的最小代价。沿 $T$ 中靠近固定顶点的一条边枚举下一条 hole 边：其端点 $x$ 必须是该边与某个原始或裁剪框边界线的交点。若由旧底边和 $x$ 构成的三角形含有输入点，则它不可能属于未覆盖区域，拒绝该候选；否则切下该候选半平面覆盖的部分，并递归处理剩下的三角形，转移代价为 $w(h)+\mathrm{DP}(T')$。若同一状态由两个分开的三角子问题组成，则两者最优代价相加。空点子问题代价为 $0$。

论文按 $|P|=|H|=n$ 给出 $O(n^4)$ 个三角状态，每个状态有 $O(n)$ 个候选端点；其证明将每状态 $O(n)$ 总直接工作归因于适当预处理和细致实现，但没有在该节给出可复现的数据结构。若对每个候选都扫描全部输入点，复杂度会成为 $O(n^6)$。因此 $O(n^5)$ 是论文声称的预处理实现界，并非朴素递推直接推出的界；不同规模时写作 $O(N^5)$ 仍依赖同一实现。全平面覆盖分支枚举大小不超过三的子集需 $O(n^3)$ 时间。

## [ALGO-BANK-54]

### Problem

> Difficulty (Algo题库): `FFFF`

We are given a set $H$ of halfplanes and a set of points $P$ in $\mathbb{R}^2$. Each point $p\in P$ has a positive weight $w(p)$. Find a minimum-weight subset $S\subseteq P$ that hits every halfplane in $H$, meaning $S\cap h\ne\varnothing$ for every $h\in H$. Make the algorithm as fast as possible. (Hint: use dynamic programming.)

Reference: “Weighted Geometric Set Cover Problem Revisited.”

### Solution

这是上述论文的 dual stabbing 问题，也有精确动态规划。先单独检查单点解：若某个 $p\in P$ 属于每个 $h\in H$，则 $\{p\}$ 是代价 $w(p)$ 的候选解。对多点解，先选取使不同输入点横坐标互异的一般投影方向，再猜其凸包 $\operatorname{CH}(S^*)$ 的左右极点 $p,q$，此时 $p\ne q$；半平面若已被 $p$ 或 $q$ 击中则不再约束递归，其余半平面必须由上链或下链击中。对上链，只需处理不与线段 $pq$ 相交且位于它上方的半平面 $H^+$，并只选线段上方的输入点 $P^+$；下链对称处理。最终取单点候选与所有 $p\ne q$ 的双链候选中代价最小者，因此不会把重合极点的权重计算两次。

上链 DP 的状态由凸包链两端的边 $e_l,e_r$ 界定，负责击中其边界斜率介于两端斜率之间的半平面。先检查这些半平面边界是否与可能的链区域相交；若有一条避开该区域，该状态不可行。若该状态没有内部链边，则只由 $e_l,e_r$ 已固定的边界端点承担这些约束：全部被这些端点击中时状态代价为 $0$，否则为 $+\infty$。非基例中，枚举 $P^+$ 中位于该区域的点对 $r,s$，把 $e=rs$ 作为链上的下一条边，并递归求解 $e_l$ 到 $e$、$e$ 到 $e_r$ 的两段链；目标值计入新增链点权重，公共边端点按一次计费。下链相同。这样，两个递归区间的斜率范围互不重叠，子问题可独立相加。

论文给出的可验证界为 $O(n^4)$ 个状态、每状态枚举 $O(n^2)$ 个点对，总时间 $O(n^6)$（$|P|=|H|=n$）。论文 Remark 3.4 说可以猜凸包底点并用三角剖分状态，借助辅助数据结构似乎可做到 $O(n^4\operatorname{polylog}n)$；这是作者给出的加速方向而非该节正式证明的时间界，不能当作已证明复杂度。

## [ALGO-BANK-55]

### Problem

> Difficulty (Algo题库): `FFF`

There is a set $P$ of points in the strip $B=(-\infty,+\infty)\times[0,1]$. There is also a set $D=\{D_1,\ldots,D_n\}$ of unit-radius disks whose centers are outside $B$. The disks cover all points in $P$. Disk $D_i$ has positive weight $w_i$. Design an efficient algorithm finding a minimum-total-weight subset of disks covering all points. If all weights equal 1, can you find a faster algorithm?

Reference: “Constant-factor approximation for minimum-weight dominating sets in unit disk graphs.”

### Solution

把圆盘按圆心分成下侧集合 $D_-$（圆心 $c_i=(a_i,b_i)$ 且 $b_i<0$）和上侧集合 $D_+$（$b_i>1$）。下侧圆盘在竖线 $x$ 上与条带的交集是前缀 $[0,f_i(x)]$，其中

$$f_i(x)=b_i+\sqrt{1-(x-a_i)^2}
$$
仅在圆盘与条带相交的 $x$ 区间上定义；区间端点处 $f_i=0$。上侧圆盘类似地给出后缀 $[g_j(x),1]$，其中 $g_j(x)=b_j-\sqrt{1-(x-a_j)^2}$，定义区间的端点处 $g_j=1$。圆心距条带边界恰为 $1$ 时，定义区间退化为单点，保留这个情形；更远的圆盘不覆盖任何输入点，可删除。

对已选下侧圆盘取上包络 $F(x)=\max_i f_i(x)$，上侧取下包络 $G(x)=\min_j g_j(x)$；空侧分别令 $F=-\infty$、$G=+\infty$。需求点 $(x,y)$ 被覆盖当且仅当 $y\le F(x)$ 或 $y\ge G(x)$。同侧、不同圆心的单位圆在条带内至多相交一次：两交点若存在，则关于圆心中点对称；下侧圆心中点在 $y<0$，所以至多一个交点位于 $y\ge0$，上侧反射同理。横截相交可使活动 label 切换一次；相切不改变严格次序。将相交 tie 固定给右侧开区间的 active label；需求列恰落在边界值相等时，coverage 用非严格不等式，存储右侧 label 或任一同值 label 均可。

该 tie 规则下 active label 不会重返。以下侧为例，若圆盘 $i$ 在 $x_1<x_3$ 的两个开区间 active，而 $j$ 在中间开区间严格 active，则 $i$ 的支持包含 $[x_1,x_3]$，并在内部有 $f_i>0$。若 $j$ 的支持覆盖两端，端点处 $f_i\ge f_j$、中间处 $f_j>f_i$，会迫使两次相交；若 $j$ 的支持在中间开始或结束，其端点 $f_j=0<f_i$ 与中间严格不等式也各迫使一次相交，同样矛盾。上侧把 $y$ 换成 $1-y$ 即可。支持退化为单点时 profile 仅等于边界值，不能在开区间严格超过同侧 envelope；若它是边界需求的唯一覆盖盘，只在该需求列出现一次。因此每个必要圆盘在 demand-column label 序列中只出现一个连续块。同侧圆心完全相同的圆盘 profile 相同，保留权重最小者即可。若需求列恰为非退化支持端点，仍可保留该端点盘作为该列 label：其 profile 为边界值 $0$（下侧）或 $1$（上侧），可覆盖边界需求。若另一同侧圆盘在端点两侧相邻的需求区间都 active，其支持包含该 $x$ 为内部点，profile 严格大于 $0$（下侧）或小于 $1$（上侧），故端点盘对该需求冗余；否则该端点 label 只作为单列 occurrence。singleton 支持同样独立按单列处理。

令 $N=|D|$、$p=|P|$，把点按横坐标分成 $q\le p$ 个列。状态 $DP_k(i,j)$ 记录前 $k$ 列后以下侧/上侧 envelope label $(i,j)$ 结束的最小成本，$0$ 表示该侧没有活动盘。转移代价仅在进入一个新的非零 label 时加其权重。直接枚举前后两对状态每列为 $O(N^4)$；但两坐标可分别做 min/second-min 变换，任意正权重也能降到每列 $O(N^2)$。若所有权重为 $1$，同一变换退化为单位代价 label transform，复杂度与优化后的 weighted DP 同阶，只比朴素四重枚举快。

将 $P$ 排序和分列需 $O(p\log p)$；各列 coverage 检查共 $O(pN^2)$，状态变换共 $O(qN^2)$。总时间为 $O(qN^2+pN^2+p\log p)=O(pN^2+p\log p)$，空间为 $O(qN^2)$（含回溯）。权重全为 $1$ 时，同一 min/second-min 变换成为 unit-cost label transform，也有同阶界；它相对于朴素 $O(qN^4)$ 转移更快，但不优于优化后的 weighted DP。

Fraser--López-Ortiz 的 2012 CCCG 论文《The within-strip discrete unit disk cover problem》给出 strip-separated discrete unit disk cover (SSDUDC) 无权版本的对应界；期刊扩展版见 *Theoretical Computer Science* 674 (2017), 99--115, [DOI](https://doi.org/10.1016/j.tcs.2017.01.030)。题面所引 2006 “Constant-factor approximation ...” 是相关的近似结果，不是 exact weighted recurrence 的来源；weighted DP 在此由状态转移直接推导。该论文的 within-strip 变体（圆心也在条带内）与本题不同。

## [ALGO-BANK-56]

### Problem

> Difficulty (Algo题库): `FFFFF`

Given a set of disks, find an $\varepsilon$-net of size $O(1/\varepsilon)$ using sampling and resampling as in Clarkson.

### Solution

当前可核验的题库 PDF/text 只给出这一句话；本地 Notebook 和三份题库答案中没有补充定义或 Clarkson 的 resampling 细节，因此本题暂标为待核验。题面没有说明 ground set 是点、圆盘还是其他对象，也没有给出 range family、测度（或有限样本上的权重）、$\varepsilon$-net 中所选元素的类型，以及成功概率、样本规模和运行时间要求。仅凭“a set of disks”不能唯一确定这些数据；不同的范围空间会导致不同的抽样、重采样规则和大小保证。Clarkson 的框架是参数化的通用框架，不能从这句题面恢复缺失的 range-incidence 关系或证明所需的 $O(1/\varepsilon)$ 界。需要补回完整题面或向出题者核对这些条件后，才能写出可验证的算法与证明。

若额外假定标准的平面 disk range space：给定有限点集 $P$，每个（例如单位）输入圆盘 $D$ 诱导 range $P\cap D$，并以 $|P\cap D|/|P|$ 定义测度；待选 net 是 $P$ 的子集，要求击中每个测度至少为 $\varepsilon$ 的 range。一个未核验的外部交叉参考（Matoušek--Seidel--Welzl, 1990）也采用这一 $P$--圆盘模型，并指出圆盘存在 $O(1/\varepsilon)$ 大小的 net；它不是本题的正式来源。验证一个候选样本需要一个 violating-range oracle，寻找与样本不相交且包含至少 $\varepsilon|P|$ 个点的圆盘（有限输入圆盘时可逐个检查）。只有在另行假定适用于该 disk range space 的 Clarkson 线性 $\varepsilon$-net/resampling 定理，并给出其样本规模、重采样规则、停止条件和失败概率时，才能据此声称期望或高概率的 $O(1/\varepsilon)$ 大小；普通 VC 维抽样的标准保证仍是 $O((1/\varepsilon)(\log(1/\varepsilon)+\log(1/\delta)))$，不能自动去掉对数因子。

## [ALGO-BANK-57]

### Problem

> Difficulty (Algo题库): `FFF`

Given a set $H$ of halfspaces in general position in $\mathbb{R}^d$, design an efficient algorithm deciding whether $H$ can cover the whole space $\mathbb{R}^d$. If $H$ can cover $\mathbb{R}^d$, show that some subset of at most $d+1$ halfspaces also covers $\mathbb{R}^d$.

### Solution

把每个闭半空间写成 $h_i=\{x:a_i^\top x\le b_i\}$。它们的并覆盖全空间，当且仅当补集 $C_i=\{x:a_i^\top x>b_i\}$ 的交为空；这是严格线性不等式系统的不可行性。可将其转为线性规划可行性（引入公共松弛量 $\delta$，求是否存在 $a_i^\top x\ge b_i+\delta$ 对所有 $i$ 且 $\delta>0$），或用精确线性规划算法判定。若交为空，Helly 定理对 $\mathbb R^d$ 中有限凸集适用，推出某个至多 $d+1$ 个 $C_i$ 的子族交已为空；对应的至多 $d+1$ 个原半空间就覆盖全空间。

## [ALGO-BANK-58]

### Problem

> Difficulty (Algo题库): `(a) FFF; (b) FFF; (c) FFFF; (d) FFFF; (e) research problem; (f) truly adventurous (PDF has no F-level)`

Consider the following shortest-path game $G$ between red and blue. There is a directed edge-weighted graph with source $s$ and destination $t$, and each node is controlled by either red or blue. Every edge goes from a red node to a blue node or from a blue node to a red node. Initially the token is at $s$, controlled by red. At a red node $v$, red chooses an outgoing edge $(v,w)$; at a blue node $b$, blue chooses an outgoing edge $(b,c)$. Red minimizes the total weight of a path reaching $t$ and blue maximizes it. Let $\operatorname{val}(G)$ be the value under optimal strategies. With positive edge weights, either optimal play reaches $t$ in finite time, or it continues forever and the value is $+\infty$.

(a) Show that both players have optimal positional strategies (a positional strategy chooses one outgoing edge for each node).

(b) Show how to find optimal strategies in polynomial time.

(c) If some edge weights are negative but there are no negative cycles, show how to find optimal strategies in polynomial time.

(d) If negative edges and negative cycles may occur, with all edge weights in $[-M,M]$, find an optimal strategy in time $M\operatorname{poly}(n)$.

(e) For the same setting, try to find an optimal strategy in time $o(M)\operatorname{poly}(n)$.

(f) For the same setting, show how to find an optimal strategy in polynomial time.

### Solution

**(a) Positional strategies for positive weights.** 以下把 $t$ 视为终止点，并假定每个非终止点都有出边。先求红方的 reachability attractor：令 $W_0=\{t\}$，反复加入“红点至少有一个后继已加入”以及“蓝点的所有后继都已加入”的点，直到稳定。对 $W$ 外的蓝点，至少有一个仍在 $W$ 外的后继；红点若在 $W$ 外则所有后继都在外。因此蓝方可用 positional strategy 永久留在 $W$ 外，值为 $+\infty$。在 $W$ 内，红方可按 attractor 层数下降强制到达 $t$。

**(b) Polynomial-time computation.** 对 $W$ 中的正权有限值 $V$，Bellman 方程为 $V(t)=0$，红点取后继的最小 $w(u,v)+V(v)$，蓝点取最大值。用 min--max 版 Dijkstra 求解：红点在任一后继定值时更新最小候选；蓝点仅在所有后继定值后才取其中最大候选入堆。按真实值递增归纳即可证明定值顺序正确：红点有一个值更小的最优后继先定值，给出精确候选；任何尚未定值的后继值不小于当前点，正边权使它不能给出更小候选。蓝点的每个后继值都严格小于自身，故全部先定值后其最大候选正好是自身值。选取达到 min/max 的出边即得 positional 策略；红策略保证终止，蓝策略给出相反方向的值界，故二者构成鞍点。堆实现时间为 $O((|V|+|E|)\log|V|)$，加上 attractor 计算仍为多项式。

**(c) Negative edges but no negative cycles.** 必须补充非终止对局的收益约定。这里沿用 reachability 版本的约定：任何不终止于 $t$ 的无限对局收益为 $+\infty$。若不规定这一点，含零权环的无限路径的总和可能没有定义。假设所有输入权重是二进制编码的有理数且全图没有负环，用 Bellman--Ford 从零权超级源求势能 $h$，使 $w'(u,v)=w(u,v)+h(u)-h(v)\ge0$。任一到达 $t$ 的路径满足 $w'(P)=w(P)+h(s)-h(t)$，所以其最优策略不变。对 $w'$ 使用字典序边权 $(w',1)$：第一分量仍优化原路径权，第二分量只在并列时打破零环造成的循环；它在字典序下严格为正，可运行同一 Dijkstra 型算法。最后将字典序值 $V'(s)$ 的第一分量按 $V(s)=V'_1(s)-h(s)+h(t)$ 还原。Bellman--Ford 和游戏 Dijkstra 均为多项式时间。

**(d) Negative cycles and the requested $M\operatorname{poly}(n)$ bound.** 题面没有定义带负环时的无限路径收益，也没有说明是否允许依赖历史的策略。题库原文把无限对局收益为 $+\infty$ 写在全正权的初始设定之后；可以将其读作延续到后续小问的约定，但并未明确说明负权时仍如此。若将 $+\infty$ 约定延伸到负权情形，则对纯确定性历史依赖策略，(d) 不保证存在最优策略：设源点 $s=r$，红点 $r$ 可选边 $r\to b_1$（权重 $-1$）或 $r\to b_2$（权重 $0$），蓝点 $b_1$ 只有边 $b_1\to r$（权重 $0$），$b_2$ 只有边 $b_2\to t$（权重 $0$）。红方记忆绕环 $k$ 次后退出可得到 $-k$，故下确界为 $-\infty$，但任何有限退出策略值有限，永不退出则值为 $+\infty$。所以当前题面下不能给出所要求的算法或复杂度；上述反例本身可在常数时间写出。

**(e) Sublinear-in-$M$ request.** 在同一未定义的无限收益和策略模型下，(e) 同样没有可验证的算法问题。上面的负环例子说明甚至可能不存在最优纯历史策略；题面也未说明随机策略是否按期望收益评价，因此不能据此声称 $o(M)\operatorname{poly}(n)$ 算法或下界。若改成 liminf 平均权重的 mean-payoff game，则这是另一个问题，不能直接套用当前终止路径总权重模型。

**(f) Polynomial-time exact request.** 当前文字仍不足以回答 (f)：必须先规定无限对局收益（例如负环总和、liminf 累积和或 mean payoff）及策略类别。若意图是 mean-payoff game，则存在 positional 策略和已知伪多项式算法，但一般精确多项式时间算法仍是公开难题；这些结果不能在没有归约和收益定义时作为本题答案。故 (f) 保持 pending。

## [ALGO-BANK-59]

### Problem

> Difficulty (Algo题库): `(a) FFF; (b) FFFF; (c) FFFFF`

There are $n$ players, each holding a private 0/1 bit. Player 1 is the coordinator, who wants to compute the parity of all bits.

(a) In each round, choose a player and let that player broadcast a bit (the bit may be the player's own bit or other encoded information). Each other player receives the bit correctly with probability $1-\varepsilon$ and its flip with probability $\varepsilon$, independently, where $0<\varepsilon<1/3$. Show that if every player broadcasts their bit $k=O(\log n)$ times, the coordinator computes parity correctly with probability 0.9.

(b) Reduce the number of broadcasts to $O(n\log\log n)$ using groups of size $O(\log n)$ and learning each group's parity. (Side note: $\Theta(n\log\log n)$ is the optimal bound for this problem; asymptotically fewer broadcasts are impossible.)

(c) Show that with $O(n\log\log n)$ broadcasts the coordinator can learn all bits correctly with probability 0.9. (Hint: first learn group parities using a different grouping, then use them to correct errors.)

### Solution

**(a) Per-bit repetition.** 把每次广播看成发出一个固定比特，而每个接收者、每次广播各自经过独立的二元对称噪声信道。重复 $t$ 次后，单个接收者对某位做多数解码；Hoeffding 界给出错误率 $\delta_t\le e^{-2t(1/2-\varepsilon)^2}\le e^{-t/18}$。因此对每位重复 $\Theta(\log n)$ 次，再对所有位作并合界即可。

**(b) 组 parity。** 将玩家分成大小为 $\Theta(\log n)$ 的组。组内每人先重复广播自己的位 $t=\Theta(\log\log n)$ 次。每个组员用自己无噪声的本地位和收到的其他位的多数估计，独立计算该组异或；随后该组所有成员各广播一次自己的组异或估计，协调者对这些估计作多数表决。单个报告者的估计错误概率至多 $g\delta_t$，取常数使其小于 $1/8$；再经过一次广播接收噪声后，报告的总错误概率仍小于 $3/8$。不同组员收到第一阶段的噪声独立，所以报告错误在组员间独立；每组有 $\Theta(\log n)$ 个报告，组异或出错概率为 $n^{-\Omega(1)}$，并合所有组仍成功率至少 $0.9$。两阶段总广播数为 $nt+O(n)=O(n\log\log n)$。

**(c) 全比特恢复。** 先让协调者对每位玩家的原始广播作 $t=\Theta(\log\log n)$ 次多数解码，得到近似向量 $y$。令 $g=\Theta(\log n)$，将玩家按 $d=\Theta(\log g)=\Theta(\log\log n)$ 个不同的平衡分组分别划分；每个分组中的每个块大小在 $[g,2g]$。每块的真实异或都用 (b) 的独立组员报告协议学习，因此得到二元校验矩阵 $H$ 的综合症 $Hx$。选择分组使 $H$ 没有重量不超过 $2T$ 的非零核向量，其中 $T=2n/g^3$；随机独立平衡分组满足此性质的概率趋于 $1$。而 $y$ 的错误数以高概率不超过 $T$。于是协调者可从 $Hx\oplus Hy=H(x\oplus y)$ 唯一恢复重量至多 $T$ 的错误向量，再修正 $y$。原始广播用 $nt$ 次，每个分组中的每个玩家再各报告一次、共 $nd$ 次，总计仍为 $O(n\log\log n)$。这个步骤需要不同接收者看到独立噪声；若一次广播的错误在所有接收者间完全相关，组内多数报告便不能提供指数级可靠性。

## [ALGO-BANK-60]

### Problem

> Difficulty (Algo题库): `(a) FFF; (b) FFF; (c) FFFF`

There are $n$ straight lines $\ell_1,\ldots,\ell_n$ in $\mathbb{R}^2$ in general position.

(a) Design an $O(n\log n)$-time algorithm for the following decision problem: given a vertical slab $W$ bounded by $x=a$ and $x=b$, compute how many intersection points of the lines lie in $W$.

(b) Given a vertical slab, show how to uniformly sample $q$ intersection points in $W$ in $O(n\log n+q)$ time.

(c) Use the above result to find the intersection point with the $k$th-largest $x$-coordinate in $o(n^2)$ time. A randomized algorithm with high probability of success is allowed.

### Solution

**(a) Slab intersection count.** 先单独处理垂直直线：一般位置下至多一条，它与其余直线的交点都在同一横坐标，可作为至多 $n-1$ 个显式事件计数和抽样。其余直线写成 $y=m_ix+b_i$。在 slab 两侧（有限端点按 $a^+$、$b^-$ 的符号扰动排序；无穷端点的升序高度次序在 $-\infty$ 时按斜率降序、在 $+\infty$ 时按斜率升序）分别按高度排列直线；一个交点严格位于 slab 内，当且仅当对应两条直线的相对次序发生反转。因此化成一个排列的逆序数，归并排序在 $O(n\log n)$ 时间内计数。恰落在 slab 边界的交点由边界处相同高度的直线组另行列出，成本仍为 $O(n\log n)$。

(b) 对逆序计数使用归并排序树。每个内部节点把按左端顺序分开的左右两半按右端高度归并。归并时，若右半元素 $r$ 被输出时还有 $c_r$ 个左半元素未输出，则 $r$ 与这段左半后缀恰构成 $c_r$ 个跨半部逆序对。所有节点、所有行的逆序对彼此不重叠并覆盖全部交点。为每个节点以权重 $C_v=\sum_r c_r$ 建 alias 表；节点内再以权重 $c_r$ 为右元素建 alias 表。把边界交点和垂直线交点也作为权重为 $1$ 的显式单点并入全局表，令 $M$ 为整个 slab 中的交点总数。先按 $C_v$ 选节点，再按 $c_r$ 选行，最后在对应的连续左半后缀中均匀选一个元素，即得到均匀交点，因为任一特定内部交点的概率为 $(C_v/M)(c_r/C_v)(1/c_r)=1/M$；显式单点的概率同样为 $1/M$。归并树所有记录总量为 $O(n\log n)$，故预处理 $O(n\log n)$，每个样本 $O(1)$，$q$ 个样本总计 $O(n\log n+q)$。这里按独立有放回均匀抽样理解“sample”。

(c) 在当前候选横坐标区间中独立均匀有放回抽取奇数 $q=\Theta(\log n)$ 个交点，按 $(x,\text{pair ID})$ 排序取样本中位交点的横坐标 $x_0$。二项尾界保证其中位点总体秩以 $1-n^{-\Omega(1)}$ 的概率位于中间一半，因此严格位于 $x_0$ 左右的候选点各至多占当前集合的 $3/4$。用 (a) 计数左右子区间内的交点数，并单独计数 $x=x_0$ 的交点；若目标秩落在相等横坐标组中，直接返回该轮采到的中位交点，否则保留包含目标秩的一侧。若当前候选数不超过 $q$，则用归并分解枚举全部候选并直接排序选择。至多 $O(\log n)$ 轮后候选数降至 $O(\log n)$，再用同一归并分解枚举并排序剩余交点。每轮成本 $O(n\log n+q)$，总时间 $O(n\log^2 n)=o(n^2)$，且所有轮次样本中位数均处于中间一半的概率为 $1-n^{-\Omega(1)}$。易错点是边界相等的横坐标不能由普通严格逆序数吞掉；选择第 $k$ 大时必须先判断它是否落在 pivot 的整个平局组中。

## [ALGO-BANK-61]

### Problem

> Difficulty (Algo题库): `FFFF`

Given $n$ mutually disjoint disks in $\mathbb{R}^2$, show that there is a rectangle $R$ such that:

(a) At least $\Omega(n)$ disks are inside $R$.

(b) At least $\Omega(n)$ disks are outside $R$.

(c) At most $O(\sqrt n)$ disks intersect the boundary of $R$.

Hint: Find a smallest square $S$ (center $a$, side length $\ell$) containing $n/10$ points. For $0\le t\le1$, let $S_t$ be the square with center $a$ and side length $(1+t)\ell$. Show that some $S_t$ works. Consider separately disks with diameter at least $\ell/\sqrt n$ and at most $\ell/\sqrt n$. This is a special case of the geometric separator theorem.

### Solution

**(a) Inside count.** 将题目提示中的 points 理解为圆盘中心。令 $m=\lceil n/10\rceil$，取边长最小且包含至少 $m$ 个中心的正方形 $S$。任何边长小于 $\ell$ 的正方形都至多包含 $m-1$ 个中心。对任意 $t\in[0,1]$，$S_t$ 包含 $S$，因此至少有 $m$ 个中心在 $S_t$ 内，所以只要扣除后续边界相交圆盘，仍可得到 $\Omega(n)$ 个完整内置圆盘。

**(b) Outside count.** 边长不超过 $2\ell$ 的 $S_t$ 可由九个边长 $2\ell/3<\ell$ 的正方形覆盖，所以其中至多有 $9(m-1)$ 个中心，至少有 $n-9(m-1)=\Omega(n)$ 个中心在外。扣除边界相交圆盘后，仍有 $\Omega(n)$ 个圆盘完全在外。

**(c) Boundary count.** 中心数量不等于完整圆盘的数量：中心在内而圆盘未完全包含，或中心在外而圆盘仍碰到方形，都必须与边界相交。记边界相交圆盘数为 $B(t)$。令 $\delta=\ell/\sqrt n$。直径至少 $\delta$ 的圆盘半径至少 $\delta/2$；对任一边长至多 $2\ell$ 的边，沿边按长度 $\delta/4$ 分段，同一线侧、中心投影落在同一小段的两个这类圆盘会相交，因此每段只有常数个圆盘。投影在线段外的圆盘若与线段相交则包含其端点，也只贡献常数个。故任意 $t$ 下，大圆盘中与 $\partial S_t$ 相交的数量为 $O(\ell/\delta)=O(\sqrt n)$。

小圆盘直径至多 $\delta$。设其中心为 $c_i$、半径为 $r_i$，并令 $\rho_i=\|c_i-a\|_\infty$。若圆盘与 $S_t$ 的边界相交，则 $|(1+t)\ell/2-\rho_i|\le r_i$，因为 $\ell_\infty$ 范数相对于欧氏距离是 1-Lipschitz 的。因此该圆盘至多在长度 $4r_i/\ell\le2/\sqrt n$ 的 $t$ 区间内与边界相交。对 $[0,1]$ 上的 $t$ 取平均，小圆盘的平均相交数至多 $2\sqrt n$，所以存在某个 $t$ 使小圆盘相交数为 $O(\sqrt n)$。加上任意 $t$ 下的大圆盘界，得到 $B(t)=O(\sqrt n)$。

在这个 $t$ 下，从至少 $m$ 个中心在内及至少 $n-9(m-1)$ 个中心在外的计数中，各扣除至多 $B(t)$ 个相交圆盘，即得至少 $\Omega(n)$ 个完整位于 $S_t$ 内、至少 $\Omega(n)$ 个与 $S_t$ 不相交的圆盘。取矩形 $R=S_t$ 即可。

## [ALGO-BANK-62, ALG23F-10]

### Problem

> Difficulty (Algo题库): `FFFF`

(Source note: ALG23F-10 is a related lines/halfplanes variant phrased with lines $\ell_i$, halfplanes above them, and feasible region $L=\bigcap_i P_i$; the bank wording below preserves the PDF's printed $F=\bigcup_i h_i$ notation.)

We want to solve a two-dimensional linear program in linear time using prune-and-search. Given halfplanes $H=\{h_1,\ldots,h_n\}$ in general position and a vector $c\in\mathbb{R}^2$, minimize $c x$ over the feasible region $F=\bigcup_{i=1}^n h_i$. Assume $c=(0,1)$, so the goal is the lowest point of $F$. Let $\ell_i$ be the bounding line of $h_i$, and assume each $h_i$ lies above its bounding line.

Pair the lines into disjoint pairs, compute the intersection point of each pair, and find the median $x_m$ of these points in linear time. Decide in linear time whether the optimum $x^*$ equals, exceeds, or is less than $x_m$. Show how to remove $n/4$ halfplanes that cannot affect the optimum (one halfplane from each of $n/4$ pairs), then solve the remaining instance. Complete the algorithm, prove correctness, and analyze its running time.

### Solution

题库 PDF 的 Problem 62 把可行域印为 $F=\bigcup_i h_i$，而 ALG23F-10 的对应题明确写成 $L=\bigcap_i P_i$，其中每个 $P_i$ 是直线 $\ell_i$ 上方的半平面；配对、取交点横坐标中位数并删除 $n/4$ 条直线的算法也与交集 LP 相符。因此保留题库 Problem 的并集原文，但将下述 prune-and-search 解答解释为 ALG23F-10 支持的交集版本。

对字面并集，若 $h_i=\{(x,y):y\ge a_i x+b_i\}$，则 $\bigcup_i h_i=\{(x,y):y\ge\min_i(a_i x+b_i)\}$。只要有一条非水平边界线，沿使 $a_i x+b_i\to-\infty$ 的方向取该线上的点，这些点都属于并集，目标值便无下界。ALG23F-10 的无平行线条件在 $n\ge2$ 时保证至少有一条非水平线；若所有线都水平这一特殊情形，则并集版本只需取最小截距，已不是所述剪枝问题。

在有支持的交集解释中，设 $P_i=\{(x,y):y\ge f_i(x)\}$、$f_i(x)=a_i x+b_i$。最低可行高度是凸分段线性函数 $g(x)=\max_i f_i(x)$。若所有斜率严格为正或严格为负，$g$ 在一侧趋于 $-\infty$，可在线性扫描后报告无界；否则最小值有限且可取得。中位交点处找出达到 $g(x_m)$ 的直线；其斜率集合的区间 $[a_{\min},a_{\max}]$ 是 $g$ 在该点的次梯度。若区间含 $0$，$x_m$ 已最优；若 $a_{\min}>0$，当前区间内没有最优解在 $x_m$ 右侧，可收紧右端；若 $a_{\max}<0$，当前区间内没有最优解在 $x_m$ 左侧，可收紧左端。

递归时维护一个包含全局最优横坐标的区间 $I$，并保持剩余直线在 $I$ 上给出的上包络与原问题相同。若中位数在 $I$ 内，就按次梯度方向收紧 $I$；若中位数在 $I$ 左侧或右侧，则整个 $I$ 已位于所有相关交点的同一侧。选取至少一半位于该侧的成对交点：最优解在交点右侧时删除较小斜率直线，在交点左侧时删除较大斜率直线。这种删除只去掉在整个 $I$ 上被配对直线支配的约束，因此保持上述不变量。

递归到常数条线时直接求当前上包络的最低点。若 $g$ 在当前非空区间 $I$ 上恒定，则 $I$ 中任一有限横坐标都是最优解。特别地，若 $I=\mathbb R$（例如只剩一条水平线），既没有线对交点也没有有限端点可枚举，取 $x=0$ 并返回 $(0,g(0))$。

## [ALGO-BANK-63]

### Problem

> Difficulty (Algo题库): `FFFF−`

(Shifting technique) Develop a PTAS for maximum independent set in a unit-disk graph. Given $n$ unit disks in $\mathbb{R}^2$, select a maximum subset of mutually disjoint disks. For a positive integer $L$ depending only on $\varepsilon$, choose integers $0\le a,b\le L$, draw horizontal lines $y=a+iL$ and vertical lines $x=b+jL$, delete every disk intersecting a line, and solve the remaining instance optimally in time $n^{f(L)}$. Show that some choice of $a,b$ leaves optimum value at least $(1-\varepsilon)\operatorname{OPT}$.

Modify the shifting technique to obtain a PTAS for minimum dominating set in unit-disk graphs.

### Solution

令每个输入圆盘半径为固定常数 $r$，并记 $d=2r$ 为相交图中的邻接距离阈值；单位圆盘的约定不同只会改变常数。取整数 $L>2d$，从 $a,b\in\{0,\ldots,L-1\}$ 中均匀选择偏移。对任意固定中心及宽度 $w$，至多有 $q_w=\lceil2w\rceil+1$ 个偏移会使该点距相应网格线不超过 $w$，故概率至多 $q_w/L$；横、纵两个方向用并集界相加。

对 maximum independent set，固定一个最优解 $I^*$。圆盘碰到竖线要求其中心距竖线至多 $r$，碰到横线同理，因此每个 $I^*$ 圆盘被删除的概率至多 $2q_r/L$。期望被删的最优圆盘数至多 $(2q_r/L)\operatorname{OPT}$，所以存在偏移使删去至多该数量；取 $L\ge2q_r/\varepsilon$ 即保留至少 $(1-\varepsilon)\operatorname{OPT}$。剩余圆盘不会跨网格线，不同方格间没有图边，故逐格最优后相加即为剩余实例的最优值。

对 minimum dominating set，题目没有说明如何处理网格附近的需求点；若直接删除它们，所得集合未必支配原图。按标准 unit-disk graph 解释，所有原顶点都必须被支配。对每个方格 $C$，把其中所有顶点作为需求 $Q_C$，把中心到 $C$ 距离不超过 $d$ 的所有输入顶点作为候选支配者 $A_C$。在 $A_C$ 中精确求一个支配 $Q_C$ 的最小集合，最后合并各格解；每个顶点在其所属格的子问题中得到支配，所以合并结果对全图可行。

两个逐格子问题都可用有界基数的子集 DP 精确求解。独立集方面，每格内可选的两两不相交半径-$r$ 圆盘数至多 $K_I=\lfloor L^2/(\pi r^2)\rfloor=O(L^2)$；状态为不超过 $K_I$ 个顶点组成的子集，加入新顶点时检查它是否与集合中所有圆盘不相交。支配方面，把边长 $L$ 的方格再划分成直径不超过 $d$ 的小方格，每个非空小格选一个输入顶点即可支配其中所有需求，故逐格最优支配集大小至多 $K_D=O(L^2)$。状态为至多 $K_D$ 个候选支配者的子集，并维护其已覆盖的 $Q_C$；转移为加入一个候选者并更新覆盖集合。原顶点数可能很多，但状态数至多 $n^{O(L^2)}$，覆盖检查仍为多项式时间。

设 $D^*$ 为全图最优支配集。对任一格 $C$，$D^*\cap A_C$ 是支配 $Q_C$ 的可行解，所以局部最优值不超过 $|D^*\cap A_C|$。若 $D^*$ 中某圆盘中心距所有网格线都大于 $d$，它只能作为其自身所在格的候选者；若距网格线不超过 $d$，且 $L>2d$，它最多进入四个相邻格的候选集。记边界带内的最优支配者数为 $B$，则逐格解的总大小至多 $\operatorname{OPT}+3B$。宽度 $d$ 的偏移平均界给出 $\mathbb E[B]\le(2q_d/L)\operatorname{OPT}$；取 $L\ge6q_d/\varepsilon$ 时，存在偏移使 $B\le\varepsilon\operatorname{OPT}/3$，从而得到 $(1+\varepsilon)$ 近似。算法枚举所有 $L^2$ 个偏移并选最好的可行解。取 $L=\Theta(1/\varepsilon)$ 后，两种目标的总时间均为 $n^{f(L)}$，其中 $f(L)=O(L^2)$。

## [ALGO-BANK-64]

### Problem

> Difficulty (Algo题库): `FFF`

Given a finite set $S$ of rectangles and a rectangle $R$ in the plane, decide whether the rectangles in $S$ can be placed inside $R$ so that no pair intersects and all rectangle edges are parallel to the corresponding edges of $R$. Show that the problem is NP-complete.

### Solution

先按矩形内部两两不相交、允许边界接触的标准装箱语义证明，再处理题面 “no pair intersects” 可能表示的严格闭集不相交语义。输入边长为二进制编码的正有理数。`02_basic_algorithms/materials/Algo解答3.pdf` 提出了从 Bin Packing 出发的 $1\times 2k$ 容器和高为 $2$ 的小矩形构造，但其“逐渐增加 $k$”不是以给定 $k$ 为目标的一次多项式时间 many-one reduction，也没有证明任意错位摆放能恢复 bin 划分。改为直接使用 Bin Packing 决策输入中的目标箱数 $k$，并用水平投影区间的 interval graph 证明反向蕴含。

若允许矩形旋转 $90^\circ$，NP 证书中记录每个矩形的轴对齐方向；NP-hardness 构造的容器宽 $1$，小矩形高 $2$，所以旋转后宽度为 $2$，无法放入。NP 成员资格还需说明坐标可用多项式位数表示：从任一可行实数摆放中为每对矩形选一个已满足的水平或竖直分离关系，把这些关系写成带矩形宽/高权重的差分约束。约束图无正权有向环，最长路径给出一个不大于原坐标的紧凑摆放；其坐标是至多 $n$ 个有理边长之和，位数仍为多项式。

若要求闭矩形集合两两严格不交，则每对矩形至少有一个方向上的正间隙。证书记录每对所选的水平或竖直分离关系，并对所有分离约束加入共同松弛量 $\lambda$，例如“$i$ 在 $j$ 左侧”写为 $x_j\ge x_i+w_i+\lambda$；同时加入容器边界约束及 $0\le\lambda\le1$。任一严格摆放中只有有限多对矩形，所选间隙的最小值为正，故该有界有理线性规划存在 $\lambda>0$ 的可行解；反过来，$\lambda>0$ 保证闭矩形两两不交。最大化 $\lambda$ 后，线性规划的有理基本最优解有多项式位长，因此严格语义也有多项式大小的证书。

对 Bin Packing 的每个物品宽度 $x_i\in(0,1]$ 和目标箱数 $k$，构造宽 $x_i$、高 $2$ 的矩形，以及宽 $1$、高 $2k$ 的容器。能装入 $k$ 个单位箱时，把每个箱放在一条高 $2$ 的横向带中。反过来，任意可行摆放给每个小矩形一个宽度为 $x_i$ 的水平投影区间；若多个投影两两有正长度交叠，则它们有共同的竖直线，其对应竖直区间的内部必须两两不交，故该 interval graph 的 clique number 至多 $k$。区间图可用 $\omega$ 种颜色着色，每种颜色中的水平区间内部不交且宽度总和至多 $1$，正好给出至多 $k$ 个箱的装法。

若题面要求闭矩形严格不交，则直接使用上述构造可能让同一箱内的矩形接触边界。对此令 $x_i=p_i/q_i$，其中 $q_i$ 是输入分母，取 $B=\sum_i\lceil\log_2(q_i+1)\rceil$、$\eta=2^{-B-2}/n$ 和 $\alpha=1-\eta$。任一子集和 $s=\sum_{i\in T}x_i>1$ 满足 $s-1\ge1/\prod_{i\in T}q_i\ge2^{-B}$；又因 $s\le n$，有 $\alpha s=s-\eta s\ge1+2^{-B}-2^{-B-2}>1$。而 $s\le1$ 时 $\alpha s<1$。因此缩放保留了哪些物品子集超出单位容量。构造宽 $\alpha x_i$、高 $2$ 的矩形和宽 $1$、高 $2k+1$ 的容器；$B$、$\eta$ 和缩放后宽度的编码长度均为输入长度的多项式。

若原 Bin Packing 实例可行，每个箱内缩放后的总宽度严格小于 $1$，故可在同一横排的相邻矩形间留正水平间隙。至多 $k$ 个高为 $2$ 的横排之间也可留正竖直间隙：取间隙 $1/(k+1)$ 时，总高度至多 $2k+(k-1)/(k+1)<2k+1$。所以得到闭矩形两两不交的摆放。反过来，给定严格摆放，仍以投影内部相交定义 interval graph 的边。一个大小为 $q$ 的 clique 有共同的横坐标；在该坐标处，其高为 $2$ 的闭竖直区间两两不交并包含于高度 $2k+1$ 的容器中，故 $2q\le2k+1$，从而 $q\le k$。用至多 $k$ 种颜色将 interval graph 着色后，每一颜色类的投影内部两两不交，缩放宽度之和至多为 $1$；由缩放保持超容量子集可知原物品宽度之和也至多为 $1$，于是这些颜色类给出至多 $k$ 个原始箱。这个严格语义下的 many-one reduction 同样为多项式时间。

## [ALGO-BANK-65]

### Problem

> Difficulty (Algo题库): `FFFF`

Prove that the disk-cover problem is NP-hard. Given a set $P$ of points in $\mathbb{R}^2$ and a radius $r$, find the smallest number of radius-$r$ disks covering $P$.

### Solution

模型按题面取为：输入有限点集 $P$ 和共同半径 $r>0$，每个覆盖圆盘的中心可在平面任意位置，目标最小化圆盘数。即使固定 $r=1$ 也 NP-hard；若 $r$ 是输入的一部分，可把坐标统一缩放 $1/r$ 化为单位半径。题目未指定坐标编码，归约按几何复杂性中的标准有限精确编码理解。

本地答案材料没有给出 Problem 65 的证明。可用 Megiddo 与 Supowit 的经典 3-SAT 归约（“On the Complexity of Some Common Geometric Location Problems,” SIAM J. Comput. 13(1), 1984, Section 3）。该文先证明 `Circle Covering` NP-hard：给定一组单位圆和整数 $p$，选 $p$ 个任意平面点，使每个圆包含一个所选点；文中明确规定圆包含其边界及内部的点。归约中，每个变量用偶数个单位圆组成的环表示，其两种交替的最小覆盖对应真、假；每个子句用中心圆和三个文字圆表示，真值点可以覆盖一个满足文字对应的圆，子句的中心圆必须另用一点覆盖；五圆 junction gadget 连接变量环并保持真值选择一致。预算包含变量环的基数、junction 节省点数及每个子句一个额外点，因此能够达到预算当且仅当公式可满足。

把 `Circle Covering` 的每个单位圆替换成它的圆心点，并保持阈值 $p$。若所选点 $c$ 位于圆心为 $q$ 的源圆内或边界上，则 $\|c-q\|\le1$，也就是以 $c$ 为圆心的单位闭圆盘覆盖目标点 $q$。反向蕴含同理，所以源实例和本题固定半径 $1$ 的 disk-cover 决策实例逐解等价；中心仍不受限制。这给出了从 3-SAT 经 `Circle Covering` 到本题的多项式归约，而不是仅援引 disk-cover 的已知结论。

## [PER14S-3]

### Problem

(8 points) An interval graph is an undirected graph $G=(V,E)$ whose vertices correspond to intervals on the real line, where each interval is specified by a leftmost value $v_1$ and a rightmost value $v_2$. Two vertices in $G$ are connected if and only if the corresponding intervals overlap. Let $G$ be an interval graph whose corresponding intervals are provided. Give a polynomial-time algorithm to find a maximum independent set in $G$. You need to prove the correctness of your algorithm. (An independent set in a graph is a subset of vertices such that no two vertices in the subset are joined by an edge.)

### Solution

把每个输入 interval 视为 closed interval $I_i=[\ell_i,r_i]$，因此共享 endpoint 的两个 interval 也算 overlap。先按 nondecreasing right endpoint 排序，然后顺序扫描；维护已选集合 $S$ 和最后一个 selected interval 的右端点 `last`，仅当 $\ell_i>\texttt{last}$ 时选择 $I_i$ 并更新 `last=r_i`。严格不等号同时排除了内部相交和端点相交，所以输出集合是 independent set。

正确性用 exchange argument 证明。设 $g_1$ 是 greedy 首个选择，$O$ 是按从左到右排列的任意 maximum independent set，首个 interval 为 $o_1$。由于 $g_1$ 的 right endpoint 最小，有 $r(g_1)\le r(o_1)$；$O$ 中后续 interval 都从 $r(o_1)$ 之后开始，因此将 $o_1$ 替换为 $g_1$ 不会破坏 independence，且集合大小不变。

假设某个 maximum independent set 已包含 $g_1,\ldots,g_{j-1}$。在其余 interval 中取最左的 $o_j$；greedy 选择的是与已有 prefix compatible 且 right endpoint 最早的 $g_j$，所以 $r(g_j)\le r(o_j)$。所有更后的 interval 从 $r(o_j)$ 之后开始，也必然与 $g_j$ 不相交。归纳可知存在一个 maximum independent set 包含整个 greedy 输出；算法停止时没有可加入的 interval，故该输出已经是 maximum independent set。

排序耗时 $O(n\log n)$，扫描耗时 $O(n)$，总时间复杂度为 $O(n\log n)$，额外空间为 $O(n)$。

## [PER20S-A4]

### Problem

There is a pile of $n$ sticks. $S$ is a set of positive integers. Two players A and B take turns removing $s$ sticks for some $s \in S$. A starts first. The player who removes the last stick wins. Design a pseudo-polynomial time algorithm (i.e., polynomial in $n$) that decides which player has a winning strategy (i.e., no matter how the opponent plays, the player can take certain moves to win the game.)

### Solution

先扫描显式输入集合 $S$，构造 $S_n=S\cap\{1,\ldots,n\}$，耗时 $O(|S|)$。若 $S_n=\varnothing$，当前玩家没有合法取法，直接返回 B；这也涵盖 $n=0$。否则，令 $\operatorname{win}[i]$ 表示轮到当前玩家、桌上有 $i$ 根时，当前玩家是否能在双方最优对弈下获胜。桌上为 $0$ 根时没有合法操作，故 $\operatorname{win}[0]=\mathrm{false}$。对 $i=1,\ldots,n$，若存在 $s\in S_n$ 且 $s\le i$ 使得 $\operatorname{win}[i-s]=\mathrm{false}$，当前玩家可取走 $s$ 根并把对手留在必败状态，因此 $\operatorname{win}[i]=\mathrm{true}$；若不存在这样的 $s$，则所有合法走法都把对手留在必胜状态，故 $\operatorname{win}[i]=\mathrm{false}$。

按 $i$ 递增填表即可，因为每个合法取法都转移到更小的状态。每个状态检查 $S_n$ 中的可能取法；连同构造 $S_n$ 的扫描，总时间为 $O(1+|S|+n|S_n|)$，空间为 $O(n)$。最后 $\operatorname{win}[n]$ 为真时 A 必胜，否则 B 必胜。

## [PER22F-1, PER22F-FOCS4, ALG22F-5, ALG25F-6]

### Problem

> Source note: `PER22F-1` labels this as `Problem 1. Game of Local Optimum (20pt)` and labels subparts (a)--(d) `Gradient Descent (4pt)`, `Efficient Algorithm (6pt)`, `Longest Path (4pt)`, and `Multiple Paths (6pt)`. `PER22F-FOCS4`, titled `Problem 4. Gradient Descent (20pt)` on page 15 of the Foundation of Computer Science exam, repeats the same problem and all four subparts. The `ALG22F-5` and `ALG25F-6` course versions use different original problem numbers and point values; `ALG25F-6` is Problem 6 (10 pts) and contains the same local-optimum setup and subparts (a)--(b). The ALG25F-6 source says: "Please answer 3 of the following 4 questions (Problems 6–9). If you answer more than 3, we will grade the 3 problems with the highest scores." Problem 10 is also present in the source and some stated point totals are inconsistent; the selection instruction is retained verbatim. The wording below preserves the shared version for (a)--(b) and adds the PER22F-only parts (c)--(d).

5. (5pts) Game of Local Optimum Suppose $A$ is a $N\times N$ matrix containing $N^2$ different integers ranging from $1$ to $N^2$. You can query $A(i,j)$ to get the number at row $i$ and column $j$. In this problem, you need to run an algorithm to find a local optimum $(\hat{x},\hat{y})$ in matrix $A$. A grid $(\hat{x},\hat{y})$ for some $1\le \hat{x},\hat{y}\le N$ is called a local optimum if

$$A(\hat{x},\hat{y})<
\min\{A(\hat{x}-1,\hat{y}),A(\hat{x}+1,\hat{y}),A(\hat{x},\hat{y}-1),A(\hat{x},\hat{y}+1)\}.
$$
For convenience, you can simply assume $A(i,0)=A(i,N+1)=A(0,i)=A(N,i)=+\infty$ for any $1\le i\le N$. Now please answer the following questions.

(hint: there is no dependency between each questions, so you can take any order.)

(a) (2pt) Gradient descent is a popular method for finding local optima. Specifically, we can start from any coordinate $(x_0,y_0)$ and, in each following step $t>0$, find a neighboring grid $(x_t,y_t)$ (i.e., $|x_t-x_{t-1}|+|y_t-y_{t-1}|=1$) satisfying $A(x_t,y_t)<A(x_{t-1},y_{t-1})$ (If there are more than one such neighboring grids, choose an arbitrary one.). We repeat this process until $(x_t,y_t)$ becomes a local optimum.

Despite its simplicity, gradient descent may not be an efficient algorithm. Please construct a counter example such that the above gradient descent algorithm needs to query $O(N^2)$ grids to find a local optimum. For your convenience, you can simply assume we always start from $(x_0=1,y_0=1)$.

(b) (3pt) Propose an efficient algorithm that can find a local optimum in $o(N^2)$ time. (hint: In fact, only querying $O(N)$ grids is sufficient).

(c) Longest Path (4pt) Although gradient descent isn't an efficient algorithm, Alice, a curious little girl, finds it interesting to keep querying the matrix $A$ to see new numbers coming out. Bob, as Alice's kind brother, would like to help Alice to have more fun. Suppose Bob has full access to all the grids in $A$. Now Bob aims to find the longest descent path $(x_0,y_0), ..., (x_m,y_m)$ such that (1) $|x_t-x_{t-1}|+|y_t-y_{t-1}|=1$ and (2) $A(x_t,y_t)<A(x_{t-1},y_{t-1})$ for $1\le t\le m$. Please develop a polynomial time algorithm to help Bob find out the longest decent path in $A$.

(d) Multiple Paths (6pt) Finding a single long path doesn't make Alice happy enough. The little girl would like to repeat the gradient decent process to find multiple decent paths for more fun. Naturally, Bob, the kindest brother, needs to plan for the paths in advance, so that Alice can query the most grids. Note that revisiting a grid that has been queried before isn't an interesting thing from Alice's perspective, so Bob needs to ensure that the decent paths are disjoint: i.e., none of the decent paths visit the same grid twice. A decent path can start from any grid. However, as a valid decent path, each path should always end at a local optimum in $A$. Your job is to develop a polynomial time algorithm to tell Bob the maximum grids that Alice can query by following a set of disjoint valid decent paths.

### Solution

**(a)** 取 $q=\lceil N/2\rceil$。路径依次走过所有奇数行，方向左右交替；每两条相邻奇数行之间，只在当前行结束的列经过中间偶数行的一个连接格。这样从 $(1,1)$ 开始得到一个 induced path，长度（格子数）为 $L=qN+q-1=\Theta(N^2)$。沿路径按顺序赋值 $L,L-1,\ldots,1$，其余格子赋值为 $L+1,\ldots,N^2$。路径内部每格只有后继是较小邻居，未访问邻格都较大，因此下降过程被唯一确定并访问 $\Theta(N^2)$ 格。

**(b)** 题面把底边外侧哨兵写成 $A(N,i)=+\infty$，这与 $A$ 是 $N\times N$ 且实际格值属于 $1,\ldots,N^2$ 矛盾；以下按对称的边界哨兵解释为 $A(N+1,i)=+\infty$。普通递归若只保证子矩形内的局部最小值，可能在切分边界外仍有较小邻格。为避免此问题，递归维护矩形 $R$、阈值 $B$ 和种子格 $y$：$y\in R$ 且 $A(y)<B$，并且 $R$ 外所有与 $R$ 相邻的格值都至少为 $B$。初始取全矩阵、$B=+\infty$、种子任意。查询 $R$ 的中间行和中间列组成的 cross，令 $x$ 为 cross 最小值。若 $A(x)\ge B$，种子不在 cross 中，递归到含种子的象限且保持 $B$。若 $A(x)<B$ 且 $x$ 没有更小的实际邻格，则返回 $x$：矩形内邻格都更大，矩形外邻格至少为 $B>A(x)$。否则任一更小邻格不在 cross 也不在矩形外，递归到它所在象限，并设新种子为该邻格、新阈值为 $A(x)$。新边界格来自 cross（值至少 $A(x)$）或旧边界（值至少 $B>A(x)$），所以不变量保持。每次只递归一个至多四分之一大小的象限；每层查询 $O(h+w)$ 个格，故总查询数为 $O(N)$。

**(c)** 将每个格视为顶点，对相邻且值严格下降的有向边 $u\to v$ 建弧。沿弧数值严格下降，所以图为 DAG。按值从小到大计算从每格出发的最长路径长度，并保存使长度最大的下降后继；对所有起点取最大值并回溯即可。因矩阵值是 $1,\ldots,N^2$ 的排列，可在 $O(N^2)$ 时间按值排序并处理，图的顶点和边也均为 $O(N^2)$。

**(d)** 同一下降 DAG 中，每个非局部最小格必有较小邻格：数值互异，若不存在较小邻格，它就严格小于所有实际邻格（边界外为 $+\infty$），即为局部最小值。把每格拆成 $v_{in},v_{out}$，用容量 $1$、费用 $-1$ 的弧表示选中该格；源点连到所有 $v_{in}$，每条下降弧变成 $v_{out}\to w_{in}$，并且只从局部最小格的 $v_{out}$ 连到汇点。这样流路径可从任意格开始，非局部最小格不能提前结束，最终只能在局部最小值结束。再加一条源到汇的零费用 dummy 弧并发送固定 $N^2$ 单位流量，未用于真实路径的流走 dummy。单位拆点容量保证真实路径点不相交，费用恰为覆盖格数的相反数；最小费用流即最大化可查询格数。

## [PER22F-FOCS1]

### Problem

> Source note: Page 14 of `99_shared/PER_exams/PER_2022Fall.pdf`, section `Foundation of Computer Science - General requirements: Algorithms`.

Problem 1. Partition into 3 sets (5pts).

We are given a set of $n$ positive integers. Suppose their sum is $M$. Design a pseudo-polynomial time algorithm (i.e., runs in $poly(M,n)$) that finds a partition of those numbers into 3 disjoint sets such that the sum of each set is $M/3$ (your algorithm should output NO if this is impossible).

### Solution

若 $3\nmid M$，立即输出 NO。否则令 $T=M/3$，并任意把输入数记为 $a_1,\ldots,a_n$。对前 $i$ 个数定义二维状态 $DP_i[a,b]$：前两个箱子的和分别为 $a,b$，第三个箱子的和由前缀总和 $P_i=\sum_{j=1}^i a_j$ 唯一确定为 $P_i-a-b$；仅保留三个和都在 $[0,T]$ 的状态。初始化 $DP_0[0,0]$ 为真。处理下一个数时，分别尝试放入箱 1、箱 2 或箱 3，并检查相应箱子的和不超过 $T$。目标为 $DP_n[T,T]$；此时第三箱和由总和 $M=3T$ 自动也是 $T$。保存每层第一次到达状态的前驱和选择箱号即可回溯分组。

状态不变量按处理元素数归纳：状态 $DP_i[a,b]$ 可达，当且仅当存在一种把前 $i$ 个正整数分入三箱、使前两箱和为 $a,b$、第三箱和为 $P_i-a-b$ 且各箱当前和不超过 $T$ 的分配。转移穷尽了新数的三种箱子选择，故既不会漏掉解，也不会产生非法分配。正数不会降低箱中已有的和，所以若最终存在解，每个前缀中的箱和也不超过 $T$；按输入顺序处理不会排除任何可行分组。共有 $n(T+1)^2$ 个状态，每个只有三条候选转移，时间为 $O(nT^2)=O(nM^2)$；保存前驱时空间为 $O(nT^2)$，均为伪多项式。

## [PER22F-FOCS2]

### Problem

> Source note: Page 14 of `99_shared/PER_exams/PER_2022Fall.pdf`, section `Foundation of Computer Science - General requirements: Algorithms`.

Problem 2. Unique minimum $s$-$l$ cut (15pt).

In a directed flow network $G=(V,E)$, with positive integral capacities on edges $c:E\to\mathbb{R}$, a source $s$ and a sink $l$. Recall that an $s$-$l$ cut in $G$ is a partition $(S,T)$ of $V$, such that $s\in S, l\in T$. The capacity of an $s$-$l$ cut $(S,T)$ is defined as $\sum_{(u,v)\in E,\,u\in S,\,v\in T}c(u,v)$, and the minimum $s$-$l$ cut is the one with minimum capacity. Show a polynomial time algorithm to determine whether $G$ contains a unique minimum $s$-$l$ cut, or the number of minimum $s$-$l$ cuts is greater than 1. Prove the correctness of the algorithm and analyze its running time.

### Solution


先求一次最大 $s$-$l$ 流，并在最终残量图中定义 $R_s$ 为从 $s$ 可达的顶点集合，定义 $R_l$ 为能沿残量弧到达 $l$ 的顶点集合（从 $l$ 在反向残量图做 BFS 即可）。任意最小割的 source side $S$ 都没有残量弧通向补集：最大流值等于该割容量，故割上正向弧全饱和、反向跨割弧流量为零。因此 $R_s\subseteq S$，且 $S$ 中任意点不能沿残量路径到 $l$，所以 $S\subseteq V\mathbin{\backslash} R_l$。

两端也都是最小割的 source side。$R_s$ 按可达定义没有残量出边；$V\mathbin{\backslash} R_l$ 也没有残量弧通向 $R_l$，否则弧尾也能到达 $l$。它们分别包含 $s$、排除 $l$。任一这样的 source side 若没有残量出边，则割上正向弧饱和且反向跨割流量为零，割容量等于最大流值，故为最小割。于是若 $R_s=V\mathbin{\backslash} R_l$，夹在两者之间的最小割只能唯一；若不等，这两个不同的集合本身给出两个最小割。

算法只需一次最大流和两次 BFS。用 Edmonds--Karp 最大流，时间为 $O(|V||E|^2)$ 次基本操作；两次残量可达性搜索为 $O(|V|+|E|)$。整数容量的算术位长也由输入容量位长和边数多项式界定，因此总时间关于输入编码长度为多项式。

## [PER22F-FOCS3]

### Problem

> Source note: Pages 14--15 of `99_shared/PER_exams/PER_2022Fall.pdf`, section `Foundation of Computer Science - General requirements: Algorithms`, contain the complete problem.

Problem 3. Submodular optimization (20pt).

Given a set of elements $E=\{1,2,\ldots,n\}$. A function $f:2^E\to\mathbb{R}_{+}$ is submodular if for all $S\subseteq T\subseteq E$, $\ell\in E\mathbin{\backslash} T$, we have

$$f(T\cup\{\ell\})-f(T)\leq f(S\cup\{\ell\})-f(S).
$$
A function $f:2^E\to\mathbb{R}_{+}$ is monotone if for any $S\subseteq T\subseteq E$ we have

$$f(S)\leq f(T).
$$
A submodular optimization problem usually takes the following form for a monotone submodular $f$:

$$\begin{aligned}
\max_S\quad & f(S)\\
\text{s.t.}\quad & |S|\leq k,\ S\subseteq E,
\end{aligned}
$$
where $k$ is an integer.

- Prove the following statement. For any $S\subseteq E$, $|S|<k$, let $S^*$ be the optimal solution to the submodular optimization problem. Then

$$\max_{e\in E}\bigl(f(S\cup\{e\})-f(S)\bigr)\geq \frac{1}{k}\bigl(f(S^*)-f(S)\bigr).
$$
- Propose a $(1-1/e)$-approximation algorithm that solves the submodular optimization problem. $e$ is Euler's number. (Hint: Greedy.)

### Solution


**(a)** 令 $T=S^*\mathbin{\backslash} S$，按任意次序写为 $e_1,\ldots,e_q$，其中 $q\le |S^*|\le k$。把 $f(S\cup T)-f(S)$ 沿加入这些元素的过程望远镜展开。由 diminishing returns，每一步在已加入若干元素后增加 $e_j$ 的边际不超过它在 $S$ 上的边际，故总增益至多 $q$ 倍的单元素最大边际。又因单调性 $f(S\cup S^*)\ge f(S^*)$，得到所需不等式。若 $T$ 为空，则 $S^*\subseteq S$；两者都可行且 $S^*$ 最优，所以 $f(S)=f(S^*)$，而所有边际非负，结论仍成立。

**(b)** 贪心每轮从未选元素中选最大边际，最多选 $k$ 个；若 $k=0$ 返回空集，若 $k\ge |E|$ 返回 $E$（单调性保证最优）。对 $0<k<|E|$，令 $S_i$ 为选了 $i$ 个元素后的集合，$R_i=f(S^*)-f(S_i)\ge0$。由 (a)，全体 $E$ 上的最大边际至少为 $R_i/k$；已选元素边际为零、未选元素边际非负，且此时还有未选元素，因此未选元素上的最大边际也至少为 $R_i/k$。贪心实际选择该最大边际，故 $R_{i+1}\le(1-1/k)R_i$。迭代 $k$ 轮得 $R_k\le(1-1/k)^kR_0\le e^{-1}R_0$。因此

$$f(S_k)\ge f(\varnothing)+(1-1/e)(f(S^*)-f(\varnothing))\ge(1-1/e)f(S^*),
$$
最后一步用到题面 $f(\varnothing)\ge0$。每轮对至多 $|E|$ 个元素查询边际，使用 value oracle 共需 $O(k|E|)$ 次调用。

## [PER22F-NET6]

### Problem

> Source note: This problem is from page 13 of the `Fall 2022 IIIS Graduate Prelim Exam - Network Written Exam`; it is mapped here to Basic Algorithms because its content is algorithm knowledge.

6. (Algorithm Knowledge (20pt - 4pt each))

(a) What does NP stand for?

(b) What do $o(n)$, $\Theta(n)$ and $\Omega(n)$ represent?

(c) Consider the following definition of $S(n)$:

$$S(1)=1. \tag{4}
$$
$$S(n)=n\cdot S(n-1),\quad n\geq 2. \tag{5}
$$
Show that $\log(S(n))=\Omega(n\log n)$.

(d) Given a sorted array of $n$ distinct integers $A_1,\ldots,A_n$, construct an $O(\log n)$ time algorithm to decide whether there is an index $i$ such that $A_i=i$.

(e) Let $G$ be a weighted graph where all edge weights are distinct. Prove or disprove that for any cycle $C$ in $G$, the highest weight edge of $C$ is not in the minimum spanning tree.

### Solution

**(a)** NP 是 nondeterministic polynomial time（非确定性多项式时间）的缩写，是可由非确定性图灵机在多项式时间内判定的判定问题类；等价地，YES 实例存在可在多项式时间内验证的多项式长度证书。

**(b)** 对最终非负函数 $f(n)$，$f(n)=o(n)$ 表示 $f(n)/n\to0$；$f(n)=\Theta(n)$ 表示存在常数 $c_1,c_2>0$ 使充分大的 $n$ 上 $c_1n\le f(n)\le c_2n$；$f(n)=\Omega(n)$ 表示存在 $c>0$ 使充分大的 $n$ 上 $f(n)\ge cn$。

**(c)** 递推展开得 $S(n)=n!$。阶乘中至少有 $n/2$ 个因子不小于 $n/2$，所以对充分大的 $n$，$n!\ge(n/2)^{n/2}$。取对数并用 $\log(n/2)=\Theta(\log n)$，得 $\log S(n)=\Omega(n\log n)$。

**(d)** 定义 $g(i)=A_i-i$。因 $A_i$ 是严格递增整数，$A_{i+1}\ge A_i+1$，故 $g(i+1)\ge g(i)$，即 $g$ 非降。对第一个满足 $g(i)\ge0$ 的位置做 lower-bound 二分查找；若该位置恰有 $g(i)=0$，输出 YES，否则输出 NO。单调性保证零点存在时一定在这个位置；若没有这样的位置或该值已大于零，也没有零点。时间 $O(\log n)$、额外空间 $O(1)$。

**(e)** 在连通无向加权图中，设环 $C$ 上唯一最重边为 $e$。若某棵 MST $T$ 含 $e$，删除它会把树分成两部分；环中除 $e$ 外的路径连接 $e$ 的两个端点，所以这条路径上有另一条边 $f$ 跨越该割。由于 $e$ 是唯一最重边，$w(f)<w(e)$。用 $f$ 替换 $e$ 仍得到生成树且总权重更小，矛盾。因此该断言成立。需要图连通以定义 MST；非连通时对每个连通分量的最小生成森林同理。权重只需是可比较的不同实数。

## [PER22F-TCS8]

### Problem

> Source note: Page 16 of `99_shared/PER_exams/PER_2022Fall.pdf`, under `Sub-area #1: TCS`; included because it directly concerns lower bounds for randomized algorithms.

Problem 8. Yao's min-max lemma (8 pts).

- State Yao's min-max lemma. (3 pts)
- How does it relate to the min-max theorem in game theory (such as von Neumann's minimax theorem)? (2 pts)
- Briefly explain how it can be used in proving lower bounds for randomized algorithms. (3 pts)

### Solution


设有限输入集合为 $\mathcal X$，确定性算法集合为 $\mathcal A$，运行成本为 $c(A,x)$。随机算法等价于从 $\mathcal A$ 中按分布抽取一个算法；输入玩家可按分布 $\mu$ 选输入。有限零和成本矩阵的 von Neumann minimax 定理给出

$$\min_{\text{randomized }R}\max_{x\in\mathcal X}\mathbb E[c(R,x)]
=\max_{\mu\in\Delta(\mathcal X)}\min_{A\in\mathcal A}\mathbb E_{x\sim\mu}[c(A,x)].
$$
这说明最坏输入上的随机算法成本，等于某个输入分布下最优确定性算法的平均成本。要证随机算法成本下界，选一个 hard distribution $\mu$，再证明每个确定性算法的 $\mu$-期望成本都至少为 $L$；上式即推出任何随机算法的最坏输入期望成本至少为 $L$。较弱但常用的下界方向也可直接看出：最坏输入成本不小于对任意固定 $\mu$ 的平均成本。

恒等式需要有限的输入与策略集合、有限成本矩阵；对于原本无限的算法集合，通常先限制或截断运行资源，使游戏具有有限有效策略集（或满足相应紧致性条件）。bounded-error 版本使用的是另一个收益矩阵：错误指示变量 $\mathbf 1\{A(x)\ne F(x)\}$。若某分布下存在 $\eta>0$，使每个满足查询预算的确定性算法平均错误至少为 $\epsilon+\eta$，其随机混合的平均错误也至少为 $\epsilon+\eta$；这与对每个输入错误率至多 $\epsilon$ 矛盾。这个是错误率版论证，需明确 success/error 目标，不能把它当作期望成本恒等式。

## [ENT26-A1]

### Problem

*Reconstructed from post-exam recollections; wording may be approximate.*

**5. Longest Path (10 points)**

**5(a). Longest Path in a DAG (5 points)** Given a directed acyclic graph, design a polynomial-time algorithm to find a longest path. State its time complexity.

**5(b). NP-Hardness in General Directed Graphs (5 points)** Prove that finding a longest simple path in a general directed graph is NP-hard.

### Solution

两部分的路径长度均按边数计算，因此单顶点路径的长度为 $0$。对于 DAG，没有指定起点或终点；令每个顶点都可作为路径起点，初始化 $L[v]=0$ 和 $\operatorname{pred}[v]=\bot$。按拓扑序扫描每条边 $(u,v)$，若 $L[u]+1>L[v]$，就更新 $L[v]=L[u]+1$ 并令 $\operatorname{pred}[v]=u$。取 $L[v]$ 最大的终点，沿前驱指针回溯并反转，即得最长路径。拓扑排序及边扫描总计 $O(|V|+|E|)$。

正确性由拓扑序归纳得到：以 $v$ 为终点的最长路径要么只含 $v$，长度为 $0$；要么由某个进入 $v$ 的边 $(u,v)$ 和一条以 $u$ 为终点的路径组成。由于 $u$ 在拓扑序中先于 $v$，扫描 $v$ 时所有这些前驱状态都已计算完，故边松弛得到的 $L[v]$ 正是该终点下的最优长度。对所有终点取最大即得到全图最长路径。

一般有向图部分从 Directed Hamiltonian Path 归约。给定有 $n$ 个顶点的有向图 $G$，构造相同的最长简单路径实例，并问是否存在长度至少为 $n-1$ 条边的简单路径。任何简单路径至多经过 $n$ 个顶点，故至多有 $n-1$ 条边；达到该阈值当且仅当路径经过全部顶点，也就是 $G$ 有 Hamilton 路径。因此，最长简单路径的多项式时间算法会给出 Directed Hamiltonian Path 的多项式时间判定算法，证明其 NP-hard。

## [ALG22F-1]

### Problem

**Algorithms, Final, Dec 2022 (3 hours, total 40pts)**

December 30, 2022

You can use the following NPC problems we mentioned in class or homeworks for your reductions: SAT, 3SAT, Vertex Cover, Set Cover, independent set, Clique, Subset Sum, Knapsack, 3-partition problem, 3 Dimensional Matching, Coloring, 3-Coloring, (directed or undirected) Hamitonian cycle/path, Traveling salesman problem, Dominating set problem, the max cut problem.

You can assume that (a poly-sized) linear program can be solved in poly-time.

Moreover, you can assume the min-cost matching (on bipartite or general graphs) and the min-cost flow problem (e.g., find a flow of value $k$ and the cost of the flow is minimized) can be solved in poly-time.

We may need concentration inequalities like Chebyshev's inequality and/or Chernoff Bound.

(Chebyshev's inequality) Let $X$ be a random variable with finite expected value $\mu$ and finite non-zero variance $\sigma^2$. Then for any real number $k>0$,

$$\Pr(|X-\mu|\ge k\sigma)\le \frac{1}{k^2}.
$$
(Chernoff Bound) Let $X_1,\ldots,X_n$ be $n$ i.i.d. random variables in $[0,1]$. Let $\mu=\mathbb{E}[X_i]$. Then for any $\epsilon>0$, we have that

$$\Pr\left[\left|\frac{1}{n}\sum_{i=1}^{n}X_i-\mu\right|\ge\epsilon\right]\le 2\exp\left(-\frac{n\epsilon^2}{2}\right).
$$
Other versions should work equally well for this exam. You can use any of them.

1. (3 pts) Suppose there exists a trail with $L$ miles and $n$ stopping points on that trail. We assume that the stopping points are located at distances $x_1,x_2,\ldots,x_n$ from the start of the trail. Each day you can hike at most $d$ miles and you must stop at a stopping point at that day if you haven't finish the trail. Try to design a polynomial algorithm to find the minimal days you need to go through the whole trail and prove the correctness of your algorithm. You can assume there always exists a feasible solution.

### Solution

先将站点按距起点的距离排序。若 $L=0$，无需行走，返回 $0$ 天。否则，当前位置为 $p$ 时，若 $L-p\le d$，本日直接走到终点即可；否则选择所有满足 $p<x_i\le p+d$ 的站点中最远的一个。使用严格不等式 $x_i>p$ 排除原地停留，使用 $\le d$ 保留恰好走满当天距离的站点。每次选择后位置严格前进，且站点只需扫描一次，因此排序后可在线性时间完成。

正确性用交换论证并对最优剩余天数归纳。若当前日不能直接到终点，任一最优路线的首个站点 $s_1$ 必在 $p+d$ 以内，贪心站点 $g$ 因而不早于 $s_1$。沿最优路线跳过所有不晚于 $g$ 的站点：到第一个不早于 $g$ 的后续站点所需的一天不比原路线相邻两站的一天更长；若没有这样的站点，则 $g$ 已在最优路线的最后一个站点之后，可从 $g$ 直接到终点。故从 $g$ 出发的最优剩余天数至多是原最优值减一，归纳可得贪心最优。题设可行性保证在终点不可达时存在可继续前进的站点；若输入中站点无序或重复，排序并忽略不产生前进的重复位置即可。

## [ALG22F-2]

### Problem

2. (3pts) (solve one of the following two problems, both are textbook exercises. you don't need to solve both)

(1) Path selection problem: We are given a directed graph $G$ and a set of directed paths $P_1,\ldots,P_c$ in $G$ ($P_i$'s may share nodes or edges). The question is whether we can choose at least $k$ of the paths such that no two of the selected path share any nodes. Show the problem is NPC.

(2) In class, we learnt that finding $k$ edge/vertex-disjoint paths from $s$ to $t$ can be solved using flow. However, the following variant turns out to be NPC. Given a directed graph $G$ and $k$ pairs of nodes $(s_1,t_1),\ldots,(s_k,t_k)$. The problem asks whether there exists $k$ vertex-disjoint path $P_1,\ldots,P_k$ such that $P_i$ goes from $s_i$ to $t_i$. Prove the problem is NPC.

### Solution

**(1) Option (1), path selection.**

題目允許證明兩個版本中的任意一個，因此只解 Option (1)。從無向圖 Independent Set 歸約：為每條原圖邊 $e$ 建一個共享節點 $z_e$，為每個頂點 $v$ 建一條路徑 $P_v$，並讓它依任意順序經過所有與 $v$ 相接的共享節點。每條路徑的端點及相鄰共享節點之間的連接節點都只屬於該路徑；孤立頂點使用自己的私有路徑。於是兩條不同路徑相交，當且僅當對應原圖頂點相鄰。每個原圖頂點子集因此對應同樣大小的兩兩不相交路徑族，恰好在該頂點子集是獨立集時成立。構造大小為 $O(|V|+|E|)$，且路徑明確由同一有向圖中的弧組成。該問題也在 NP，因為可在多項式時間檢查所選路徑數量及節點不交性。

## [ALG22F-3]

### Problem

3. (4 pts) Let $S$ be the set $\{1,2,\ldots,mn\}$. We partition $S$ into $m$ sets $A_1,A_2,\ldots,A_m$ of size $n$. Let a second partitioning of $S$ into $m$ sets of size $n$ be $B_1,B_2,\ldots,B_m$.

(a) Prove that the sets $A_i$ can be renumbered such that $A_i\cap B_i\ne\varnothing$.

(b) Design a polynomial time that finds such a renumbering.

### Solution

**(a) Hall existence proof.** 建立二分图，左侧顶点对应 $A_1,\ldots,A_m$，右侧顶点对应 $B_1,\ldots,B_m$；当且仅当 $A_i\cap B_j\ne\varnothing$ 时连边。取任意 $r$ 个左侧集合，它们互不相交且每个大小为 $n$，故并集大小为 $rn$。该并集被其邻居对应的 $B$ 集合覆盖；这些集合互不相交、各大小为 $n$，所以至少需要 $r$ 个邻居。Hall 条件成立，二分图有完美匹配；将匹配到 $B_j$ 的 $A_i$ 重新命名为 $A_j$ 即得所需排列。

**(b) Polynomial-time renumbering.** 算法可用元素所有者数组构造图：对每个 $x\in S$ 记录它分别属于哪个 $A_i$ 和哪个 $B_j$，再加入相应边并去重。建图时间为 $O(mn+m^2)$；用增广路算法求最大匹配，时间 $O(m|E|)=O(m^3)$，因为二分图至多有 $m^2$ 条边。这里使用题面通常的正整数参数 $m,n$；若 $m>0,n=0$，所有集合都为空而结论不成立。

## [ALG22F-4]

### Problem

4. (5 pts) (Inference-free schedule) We are given an undirected graph $G(V,E)$. We also have two robots $A$ and $B$. Initially, $A$ is located at node $a$ and $B$ is at $b$. We would like to find a schedule to move $A$ to node $c$ and move $B$ to node $d$. At each time slot, a robot can move from one node to one of its neighbors in $G$ or stays still. We also require that the schedule is *inference-free*: at any time slot, $A$ and $B$ must be at a distance at least $r$ from each other. Give a polynomial time algorithm that finds an inference-free schedule. You can assume $a$ and $b$ are at a distance greater than $r$ and so are $c$ and $d$.

### Solution

先用 BFS 从每个顶点计算图中任意两点的最短路距离。建立直积图：顶点是满足 $\operatorname{dist}_G(u,v)\ge r$ 的安全配置 $(u,v)$；两个安全配置 $(u,v)$、$(u',v')$ 之间有转移，当且仅当两个机器人各自都移动到相邻顶点或原地不动，且新配置也安全。题目给定的起点与终点距离都严格大于 $r$，所以两者都是直积图顶点。

对 $(a,b)$ 执行 BFS，找到 $(c,d)$ 后沿前驱回溯配置序列；每对相邻配置就是一个 time slot 的同步移动。反过来，任何合法 schedule 的每个时刻都是安全配置，连续时刻符合直积图转移，所以 schedule 必对应一条直积图路径。故可达性与合法 schedule 等价；若 BFS 找不到则报告不存在。令 $N=|V|, M=|E|$，状态数至多 $N^2$。所有配置的候选转移总数至多

$$\sum_{u,v\in V}(\deg(u)+1)(\deg(v)+1)=(N+2M)^2,
$$
因为每个机器人可选择相邻点或停留；安全限制只会删除状态或转移。因此全对距离预处理、直积图 BFS 与路径回溯皆为多项式时间。

## [ALG22F-6]

### Problem

6. (5pts) There is a set of pages $P=\{1,2,\ldots,n\}$ that can be broadcast by a server. Assume that time is discrete and there are $T$ time slots. At each time slot, the broadcast server can broadcast exactly *one* page and all of the users could receive that page. There are several users. Each user $u$ is associated with a page $p_u\in P$ and a time interval $[b_u,e_u]$. $u$ can be satisfied if the server broadcasts page $p_u$ any time during $[b_u,e_u]$.

Design an algorithm to schedule the broadcast server in order to satisfy as many users as possible. The problem is NP-hard (you do not have to prove it). Design a poly-time approximation algorithm that can achieve a constant factor approximation ratio.

### Solution


把每个动作 $(p,t)$（时隙 $t$ 播放页面 $p$）作为 ground-set 元素。用户 $u$ 被动作 $(p,t)$ 覆盖，当且仅当 $p=p_u$ 且 $b_u\le t\le e_u$；令 $C(p,t)$ 为它覆盖的用户集合，并令 $f(S)=|\bigcup_{(p,t)\in S}C(p,t)|$。这是单调子模覆盖函数。按时隙把动作分组，每组容量为 $1$，可行日程正是该 partition matroid 的独立集。任一空时隙都能播放任意页面且不降低目标，因此至多一个动作的最优解可补成每个时隙一个动作的日程。

贪心每轮从尚未使用的时隙动作中选当前边际收益最大的动作，直到所有 $T$ 个时隙都填满。令 $O$ 为最优日程，$g_t$ 为贪心在时隙 $t$ 选择的动作，$G_i$ 为第 $i$ 步后所选动作。把每个 $t$ 的最优动作 $o_t$ 与 $g_t$ 配对。在选择 $g_t$ 时，时隙 $t$ 尚空，所以 $o_t$ 仍可选，贪心边际至少与 $o_t$ 一样大。子模性又保证 $o_t$ 在最终 $G$ 上的边际不大于它当时的边际。对 $O$ 中动作的边际求和可覆盖 $f(O\cup G)-f(G)$，故该差值不超过所有贪心增益之和 $f(G)$。于是 $f(O)\le f(O\cup G)\le2f(G)$，得到 $1/2$ 近似。

若有 $m$ 个用户，ground set 大小为 $nT$。直接实现每轮扫描所有未占用的动作并计算覆盖边际，最多 $T$ 轮、每个动作扫描至多 $m$ 个用户，时间为 $O(mnT^2)$；存储动作及已覆盖用户也为多项式规模（关于显式的 $n,T,m$）。

## [ALG22F-7]

### Problem

*Please answer 3 questions from the following 5 questions. If you answer more than 3 questions, we will give you scores according to the 5 problems for which you get the highest scores.*

7. (5pts) (Evaluating an integral through sampling)

(a) (2pts) Suppose we want to evaluate the value of

$$g=\int_0^1 f(x)\,dx.
$$
You can assume that $f(x)\in[0,1]$ for all $x\in[0,1]$. However, $f(x)$ is not a function with closed-form formula, thus one cannot compute the integral using formulas we learnt in calculus class. Nevertheless, for each $x$, you can compute the value of $f(x)$ easily, say in $O(1)$ time. Now, we estimate the integral by

$$\hat{g}=\frac{1}{n}\sum_{i=1}^{n}f(x_i),
$$
where $x_i$ is an uniformly random chosen points from $[0,1]$. Argue why this is a good estimation. For fixed value $\epsilon$ and $\delta$, show how many samples (in terms of $\epsilon$ and $\delta$) we need to show that

$$\Pr[|g-\hat{g}|\le\epsilon]\ge 1-\delta.
$$
(b) (1pts) The above problem can provide an estimation with additive error $\epsilon$. However, for some applications, $g$ can be extremely small (say $10^{-10}$) and a usual additive error (say $\epsilon=0.0001$) is not enough. In this case, we would like an estimation with multiplicative error. More precisely, for fixed value $\epsilon$ and $\delta$, we would like an estimation $\hat{g}$ such that

$$\Pr[|g-\hat{g}|\le\epsilon g]\ge 1-\delta.
$$
If we still use uniform sampling, show how many samples do we need. You can assume that you know a value $v$, which is a very coarse estimation of $g$ such that $g/10\le v\le 10g$ (in this case, the number of samples may depend on $\epsilon,\delta$ and $v^{-1}$).

(c) (2pts) Suppose we have another function $h(x)$, which is a very rough estimation of $f(x)$. In particular, we know that $f(x)/10\le h(x)\le 10f(x)$ and we know the value

$$A=\int_0^1 h(x)\,dx.
$$
Suppose we can take $n$ i.i.d. samples $x_i$ according to a probability density that is proportion to $h(x)$ (i.e., according to pdf $h(x)/A$). In this case, show that there is a method that can estimate $g$ with multiplicative error $\epsilon$ (with probability $1-\delta$), and the number of samples $n$ is polynomial in $\epsilon^{-1}$ and $\log 1/\delta$. You need to state what is your algorithm, why it is a good estimation, and the analysis of the number of samples. (sidenote: you can see from this problem that knowing a rough approximation of $f$ can greatly reduce the sample complexity if you use a better sampling method).

### Solution


设 $X_i$ 独立均匀分布于 $[0,1]$。

**(a)**

$Y_i=f(X_i)\in[0,1]$ 且 $\mathbb E[Y_i]=g$，故样本均值无偏。Hoeffding 不等式给出

$$\Pr[|\hat g-g|>\epsilon]\le2e^{-2m\epsilon^2},
$$
所以取 $m\ge(2\epsilon^2)^{-1}\ln(2/\delta)$ 即可。

**(b)** 若 $v=0$，粗估计条件蕴含 $g=0$，直接输出 $0$。否则 $g\ge v/10>0$。对 $[0,1]$ 中独立变量均值 $g$ 使用乘法 Chernoff 界（$0<\epsilon\le1$）：相对误差失败概率至多 $2e^{-m\epsilon^2g/3}\le2e^{-m\epsilon^2v/30}$。因而 $m\ge30(\epsilon^2v)^{-1}\ln(2/\delta)$ 足够；样本量按 $v^{-1}$ 而非 $g^{-1}$ 控制。若 $\epsilon>1$，可改用精度 $1$ 的较强保证。

**(c)** 若 $A=0$，由 $g/10\le A$ 得 $g=0$，输出 $0$。若 $A>0$，从密度 $p(x)=h(x)/A$ 抽样，并令 $Z=f(X)/h(X)$；在 $h(x)=0$ 处定义 $Z=0$，该处必有 $f(x)=0$ 且采样概率为零。于是 $\mathbb E[Z]=g/A=\mu$，$\mu\in[1/10,10]$，且 $Z\in[0,10]$。估计量 $\hat g=A\bar Z$ 无偏。Hoeffding 给出

$$\Pr[|\hat g-g|>\epsilon g]
=\Pr[|\bar Z-\mu|>\epsilon\mu]
\le2\exp\left(-\frac{2m\epsilon^2\mu^2}{100}\right)
\le2e^{-m\epsilon^2/5000}.
$$
所以 $m\ge5000\epsilon^{-2}\ln(2/\delta)$ 足够，与 $g^{-1}$ 无关。上述重要性抽样结论假设 $f,h$ 可测可评估、给定密度 $h/A$ 可采样，且逐点粗近似条件成立。

## [ALG22F-8]

### Problem

8. For a finite set $V$ of points in the Euclidean plane $\mathbb{R}^2$, the Voronoi diagram consists of regions

$$P_v=\{x\in\mathbb{R}^2\mid \|x-v\|_2=\min_{u\in V}\|x-u\| \}
$$
for each $v\in V$. Essentially, $P_v$ consists of all points that are closest to $v$. The Delaunay triangulation of $V$ is the graph $D(V,E)$ where

$$E=\{(u,v)\mid |P_v\cup P_u|>1\}.
$$
> Source note: The source PDF includes a 224x225 Voronoi/Delaunay diagram at this point; the figure is omitted from this text-only problem list. The source writes the set expression with $P_v\cup P_u$, while the following parenthetical describes the intersection of the two regions; both are retained verbatim.

($|P_v\cup P_u|>1$ means that the intersection of regions $P_v$ and $P_u$ is more than a single point.) See the figure above for an example: The black edges depict the boundaries of the regions in the Voronoi diagram while the red edges form the Delaunay triangulation. Delaunay triangulation is a planar graph (you do not need to prove this fact).

(a) (3pts) Show that a minimum spanning tree on $V$ is a subgraph of $D(V,E)$.

(b) (2pts) Assume a Delaunay triangulation can be computed in $O(n\log n)$ time. Show that a minimum spanning tree can be also computed in $O(n\log n)$ time.

### Solution


**(a)** 题面集合表达式写成 $P_u\cup P_v$，但来源说明其括号解释指向 $P_u\cap P_v$；以下按“两个 Voronoi 区域交集不止一个点”这一预期定义证明，不改动题面。设 MST 中边 $uv$ 长度为 $d$。删除它后树分成两部分。若另一输入点 $w$ 位于以 $uv$ 为直径的闭圆盘中，则 $w$ 到 $u,v$ 都严格小于 $d$（除端点自身）；用连接 $w$ 与另一分量端点的较短边替换 $uv$ 会得到更轻生成树，矛盾。因此闭圆盘内没有其他点。中点 $m$ 到所有其他点都严格比 $d/2$ 远，而到 $u,v$ 恰为 $d/2$。输入有限，故中点附近的垂直平分线上存在一段非零长度区间，其中 $u,v$ 仍同时为最近点，Voronoi 区域交集不止一点。该论证用严格空圆盘排除了共圆点作阻挡的退化情况。

**(b)** 由 (a)，欧氏 MST 的边都在 Delaunay 图中。平面图边数为 $O(n)$；对这些边按欧氏长度排序并运行 Kruskal 即得 MST。该子图包含一个全图 MST，同时其生成树也是全图的生成树，所以其最小生成树权重恰等于全图最优值。建图假设用时 $O(n\log n)$，排序为 $O(n\log n)$，并查集处理为 $O(n\alpha(n))$，总计 $O(n\log n)$。

## [ALG22F-9]

### Problem

9. (Approximate Counting 0-1 KNAPSACK) For the 0-1 KNAPSACK problem, we are given a set of $n$ objects of weight $0\le a_1\le a_2\le\cdots\le a_n\le b$, and the capacity $C$. All these numbers are positive integers.

(1) (1 pts) We want to count the number $N$ of the subset $S$ such that

$$\sum_{i\in S}a_i\le C.
$$
Your algorithm can run in pseudopolynomial time (i.e., $\operatorname{poly}(n,C)$).

(2) (1 pt) We would like to uniformly sample one solution from all possible solutions to

$$\sum_{i\in S}a_i\le C
$$
(i.e., each subset $S$ is sampled with probability $1/N$). Show how to do this in pseudopolynomial time.

(3) (1 pt) We are given a very large set $U$. We can take samples uniformly from $U$. Suppose you want to estimate the cardinality of a subset $T\subset U$. For any element $u\in U$, you can determine whether $u\in T$ or not in $O(1)$ time. Suppose $|U|/|T|=\alpha$. Show that it is possible to estimate the cardinality of a subset $T$ with $\epsilon$ relative error with probability $1-\delta$ using $\operatorname{poly}(\alpha,\epsilon^{-1},\log\frac{1}{\delta})$ time.

(4) (2 pts) Design a $\operatorname{poly}(n,\epsilon^{-1},\log\frac{1}{\delta})$ algorithm to approximate the number $N$ with $\epsilon$ relative error with probability $1-\delta$. (hint: first create a scaled problem as follows: Let

$$a_i'=\left\lfloor\frac{n^2a_i}{b}\right\rfloor.
$$
Let $N'$ be the number of subset $S$ such that

$$\sum_{i\in S}a_i'\le n^2.
$$
Show that $N'\le(n+1)N$. For any solution in scaled problem, show that we can delete at most 1 element to meet the original constraint.)

### Solution


**(1)** 用 $DP_i[s]$ 记录前 $i$ 个数中和恰为 $s$ 的子集数。初始化 $DP_0[0]=1$，处理 $a_i$ 时按“不选/选”相加，最后求 $\sum_{s=0}^{C}DP_n[s]$。用两层数组可避免零权重项在原地更新时被重复使用。时间 $O(nC)$，空间 $O(C)$。

**(2)** 令 $F_i(r)$ 为后缀 $a_i,\ldots,a_n$ 中总和不超过剩余容量 $r$ 的子集数，$r<0$ 时为 $0$，且 $F_{n+1}(r)=1$（$r\ge0$）。递推为 $F_i(r)=F_{i+1}(r)+F_{i+1}(r-a_i)$。当前处理 $a_i$、剩余容量为 $r$ 时，以 $F_{i+1}(r-a_i)/F_i(r)$ 的概率选入，否则不选。对任意可行子集，其分支概率连乘望远镜化为 $1/F_1(C)$，所以样本严格均匀。零权重项的两个分支计数相同，仍被正确处理。预处理 $O(nC)$，每次采样 $O(n)$。

**(3)** 令 $Y_j=\mathbf1[X_j\in T]$，其中 $X_j$ 是独立均匀样本。若 $p=|T|/|U|=1/\alpha$，则 $Y_j$ 是均值为 $p$ 的 Bernoulli 变量，估计量为 $\widehat{|T|}=|U|\bar Y$。乘法 Chernoff 界给出相对误差失败概率至多 $2e^{-mp\epsilon^2/3}$；取 $m\ge3\alpha\epsilon^{-2}\ln(2/\delta)$ 即可。假设 $|U|$ 已知、$T$ 非空且可用该比例（或其上界）设置样本数。

**(4)** 题面写总和容量为 $C$，但 hint 用 $b$ 缩放；只有 $C=b$ 时 hint 的尺度与原可行域吻合。保留题面不改，以下对一般 $C>0$ 使用 $a_i'=\lfloor n^2a_i/C\rfloor$、缩放容量 $n^2$。原可行集包含于缩放可行集，故 $N\le N'$。对任意缩放可行集 $S$，由取整有 $a_i<C(a_i'+1)/n^2$，从而

$$\sum_{i\in S}a_i<\frac{C}{n^2}\left(\sum_{i\in S}a_i'+|S|\right)\le C(1+1/n).
$$
若其原权重超过 $C$，超出量小于 $C/n$；最大单项至少为总和除以 $|S|\le n$，因此大于 $C/n$，删去该项就得到原可行子集。固定平局规则，映射每个缩放可行集到原可行集：可行时映到自身，不可行时删去最大权重项。每个原可行集 $Q$ 的逆像只能是 $Q$ 本身或某个 $Q\cup\{i\}$，所以至多 $n+1$ 个，得到 $N\le N'\le(n+1)N$。用伪多项式 DP 精确求 $N'$，再均匀抽样缩放可行集并检测原约束；成功率 $p=N/N'\ge1/(n+1)$。由 (3) 用 $O(n\epsilon^{-2}\log(1/\delta))$ 次样本相对估计 $p$，输出 $N'\hat p$。$C=0$ 时直接输出 $2^z$，其中 $z$ 是零权重项数。零权重不会破坏 DP、缩放或逆像界。

## [ALG22F-10]

### Problem

10. (5pts) Consider a random bipartite graph $G(U,V;E)$ with $|U|=n$, $|V|=n$. For each pair of nodes $u$ and $v$, $(u,v)\in E$ with probability $1/n$. Let $M(E)$ be the size of the maximum matching for $G(U,V;E)$. Show that

$$\mathbb{E}[M(E)]=\Omega(n).
$$
(Note that $E$ is a random set, so $\mathbb{E}[M(E)]$ makes sense).

### Solution


按标准 $G_{n,n}(1/n)$ 随机图模型，所有候选边独立地以概率 $1/n$ 出现。对每个可能的边 $e=(u,v)$，令 $X_e=1$ 当且仅当 $e$ 存在且 $u,v$ 的度都为 $1$，否则为 $0$。事件要求 $e$ 出现，并且 $u,v$ 各自其余 $n-1$ 条关联边都不出现；这 $2n-1$ 条不同边的存在事件相互独立，所以当 $n\ge2$ 时

$$\Pr[X_e=1]=\frac1n\left(1-\frac1n\right)^{2n-2}.
$$
令 $X=\sum_e X_e$。所有被计数的孤立边两两不相邻，故它们组成一个匹配，逐个图实例都有 $M(E)\ge X$。线性期望给出

$$\mathbb E[M(E)]\ge\mathbb E[X]
=n^2\cdot\frac1n\left(1-\frac1n\right)^{2n-2}
=n\left(1-\frac1n\right)^{2n-2}.
$$
令 $k=n-1$，由 $(1+1/k)^k\le e$，对所有 $n\ge2$ 有 $(1-1/n)^{2n-2}\ge e^{-2}$，故期望至少为 $n/e^2=\Omega(n)$。当 $n=1$ 时唯一一条边必出现，$M(E)=1$，结论也成立。

## [ALG22F-11]

### Problem

11. (5pts) Consider the following stochastic matching problem. We have a random bipartite graph model where each possible edge $e$ is present independently with some probability $p_e$. The probabilities $p_e$ are given as input. Given these probabilities, we want to build a large matching in the randomly generated graph. However, the only way we can find out whether an edge is present or not is to query it, and if the edge is indeed present in the graph, we are forced to add it to our matching. Further, for each vertex $i$, we are allowed to query at most $t_i$ edges incident on $i$ (the numbers $t_i$ is called the patience level which are also part of the input). Our goal is to design an adaptive query algorithm to maximize the expected size of the matching.

Our strategy is based on the following LP ($\delta(i)$ is the set of edges incident on vertex $i$):

$$\begin{aligned}
\max\quad &\sum_e x_e\\
\text{s.t.}\quad
&\sum_{e\in\delta(i)}y_e\le t_i, &&\forall i\in V,\\
&\sum_{e\in\delta(i)}x_e\le 1, &&\forall i\in V,\\
&x_e=p_e y_e, &&\forall e\in E,\\
&y_e\in[0,1]. &&\forall e\in E.
\end{aligned}
$$
Intuitively, $y_e$ represents the probability that the strategy probes edge $e$.

Our algorithm is as follows:

* First solve the LP and obtain the optimal solution $(x_e,y_e)$ ($x_e=p_e y_e$).
* Pick a permutation $\pi$ on edges uniformly at random.
* For each edge $e$ in the ordering $\pi$, do the following: If $e$ is not available (at least one of its endpoints is matched or has lost its patience, i.e., we have already probed $t_i$ edges incident on that vertex $i$) then do not probe it. If $e$ is still available then probe it with probability $y_e/\alpha$ where $\alpha$ is a constant which you can choose.

(a) (1pt) Note that this LP is somewhat different from the LP relaxation we studied in class. Here $y_e$ is not the relaxation of some integer variable. Prove that the optimal LP solution is an upper bound of the expected matching size obtained by any optimal strategy.

(b) (4pt) Prove that this algorithm achieves a constant factor approximation (using appropriate constant $\alpha$). (Hint: use a somewhat large constant $\alpha$. Let $I_e$ be the event that $e$ is available when we consider to probe it in the random permutation $\pi$. Try to show $\Pr[I_e]$ is at least some constant).

Note that even if you do not know how to formally prove (a), you can still try to answer (b).

### Solution


**(a)** 对任意自适应策略，令 $y_e=\Pr[e\text{ 被探测}]$。是否探测 $e$ 的决定只依赖此前信息，不依赖尚未揭晓的 $e$ 自身，因此由边存在事件的独立性，$x_e=p_ey_e$ 正是 $e$ 被探测且成功的概率。每次执行中每个顶点最多探测 $t_i$ 条边，且最多匹配一条成功边，所以分别取期望得 $\sum_{e\in\delta(i)}y_e\le t_i$ 和 $\sum_{e\in\delta(i)}x_e\le1$。策略诱导出 LP 可行解，目标 $\sum_e x_e$ 恰为其期望匹配大小，故 LP 最优值是任何策略期望值的上界。

**(b)** 取 $\alpha=4$。固定一条 $e=uv$，并只需分析 $y_e>0$ 的边；若端点 $i$ 的 $t_i=0$，LP 约束强制 $y_e=0$，该边无贡献。对 $f\ne e$，随机排列中 $f$ 先于 $e$ 的概率为 $1/2$；若此时 $f$ 可用，其探测 coin 的概率为 $y_f/\alpha$。故 $\Pr[f\text{ 在 }e\text{ 前被探测}]\le y_f/(2\alpha)$；由于 $f$ 是否存在独立于其探测决定，$\Pr[f\text{ 在 }e\text{ 前成功并被探测}]\le x_f/(2\alpha)$。

对端点 $i$，$e$ 被考虑前已匹配的概率至多 $\sum_{f\in\delta(i)\mathbin{\backslash}\{e\}}x_f/(2\alpha)\le1/(2\alpha)$。令 $Z_i$ 为此前探测的其他关联边数，则 $\mathbb E Z_i\le\sum_{f\in\delta(i)\mathbin{\backslash}\{e\}}y_f/(2\alpha)\le t_i/(2\alpha)$；若 patience 已耗尽，$Z_i\ge t_i$，由 Markov 不等式其概率至多 $1/(2\alpha)$。对两个端点作 union bound，得到 $\Pr[I_e]\ge1-2/\alpha=1/2$。

边 $e$ 的存在、它的 probe coin 和 $I_e$ 相互独立（$I_e$ 只由排列中先于 $e$ 的探测及其结果决定），故 $e$ 被成功加入的概率为 $p_e(y_e/\alpha)\Pr[I_e]$。期望匹配大小至少

$$\sum_e p_e\frac{y_e}{\alpha}\Pr[I_e]
\ge\frac{1}{2\alpha}\sum_e x_e
=\frac18\,\mathrm{LP}.
$$
由 (a)，$\mathrm{LP}$ 不小于最优自适应策略的期望值，所以算法是 $1/8$-近似。原 LP 为多项式规模，按题目允许的多项式时间 LP 求解假设，整体为多项式时间。

## [ALG23M-1]

### Problem

(3 points) Sort some functions in asymptotic order.

### Solution

题面只有一句话，缺少待排序的函数列表、变量趋于何处（通常是 $n\to\infty$）、函数的最终符号/定义域，以及“asymptotic order”是按 $O$、$\Theta$ 还是严格的 $o$ 比较。因此无法从现有来源确定任何具体排序，也不能补造函数。

若补回了函数列表，并约定函数最终为正且在同一无穷区间有定义，可对每一对 $f,g$ 比较增长率：若 $\lim_{n\to\infty}f(n)/g(n)=0$，则 $f=o(g)$；若该极限为正的有限常数，则 $f=\Theta(g)$，应归入同一层；若极限为 $+\infty$，则 $g=o(f)$。最终为零的函数不能直接作为比值分母，应单独按题目约定处理。即使比值极限不存在，也可以直接证明最终的双边不等式来判定 $\Theta$，或用最终支配不等式判定 $O$。振荡、变号、零点无穷多或定义域不同的函数需要额外约定；若已证明在所选语义下两方向关系都不成立，函数才是不可比较；仅仅缺少当前方法的证明时应标记为待判定。得到的是严格偏序时，应保留等价类和不可比较对，而不能强行输出全序；比较 DAG 的边必须先约定采用 strict $o$ 关系，或采用由 $O$ 诱导的严格商序。

## [ALG23M-2]

### Problem

(3 points) Given $L$, a set of strings, define a concatenation of $L$ to be $s_1\dots s_n$, where $s_i \in L$ (repetitions $s_i=s_j$ are allowed). For every pair of letters $u,v$, there is a distance $\operatorname{dist}(u,v) \ge 0$, with equality if and only if $u=v$. The space character is also considered a special letter. Define the distance between two strings $U,V$ as

$$\sum_i \operatorname{dist}(U_i,V_i).
$$
If the strings do not have the same length, add spaces to the shorter one.

Given a string $S$, find a polynomial-time algorithm that minimizes the distance between $S^0$ and $L^0$, where $S^0$ is $S$ with some spaces inserted at arbitrary positions, and $L^0$ is a concatenation of strings from $L$.

### Solution

令 $m=|S|$、$q=|L|$、$T=\sum_{w\in L}|w|$。构造一个有限加权有向图。边界状态 $B_i$ 表示已经消费了 $S$ 的前 $i$ 个原字符，当前位于两个字典词之间。对每个 $w\in L$，另设状态 $(w,j,i)$，其中 $j$ 表示已处理 $w$ 的前 $j$ 个字符，$i$ 仍表示已消费的 $S$ 前缀长度。每个 $B_i$ 可零代价进入任意 $(w,0,i)$；每个完整词状态 $(w,|w|,i)$ 可零代价返回 $B_i$。

在 $(w,j,i)$ 且 $j<|w|$ 时，令 $c=w_{j+1}$。将 $c$ 与插入到 $S$ 中的空格对齐，加入到 $(w,j+1,i)$ 的边，权重为 $\operatorname{dist}(\text{space},c)$；若 $i<m$，也可将 $c$ 与下一个原字符 $S_{i+1}$ 对齐，加入到 $(w,j+1,i+1)$ 的边，权重为 $\operatorname{dist}(S_{i+1},c)$。从每个边界状态 $B_i$ 加一条汇点边，权重为 $\sum_{k=i+1}^m\operatorname{dist}(S_k,\text{space})$，表示 $L^0$ 已结束后，剩余的 $S$ 后缀与补齐的空格对齐。

从 $B_0$ 到汇点的路径对应一个有限字典词串及其与 $S$ 的对齐：留在同一 $i$ 表示在 $S$ 中插入空格，增加 $i$ 表示消费下一个原字符，汇点边则结算尚未消费的后缀。反过来，任意合法的插空格和词串对齐都能按词边界及逐字符对齐转换为这样的路径，且总代价相同。因此目标值就是该有限图中的最短路。边权非负，故可用 Dijkstra；图有限意味着词串长度虽无界，最短路仍可在有限图中求出，零权环不会破坏算法。

题目未说明连接词数 $n$ 是否可为 $0$。以下允许空连接，故直接从 $B_0$ 加汇点边。若要求至少选一个词，则使用边界状态 $B_i^0,B_i^1$ 和带标记的词内状态 $(w,j,i,b)$，其中 $b\in\{0,1\}$ 表示是否已完成至少一个词。从 $B_0^0$ 出发；对任意 $B_i^b$ 和 $w\in L$，加一条零代价边到 $(w,0,i,b)$，并令字符对齐边保持 $b$ 不变。完成任意单词时，从 $(w,|w|,i,b)$ 转到 $B_i^1$，只从标记为 $1$ 的边界状态连汇点。这样第一个词完成后仍可从 $B_i^1$ 进入后续单词并继续拼接，图规模仅增加常数因子。

令 $\operatorname{tail}[m]=0$，并从后向前计算 $\operatorname{tail}[i]=\operatorname{tail}[i+1]+\operatorname{dist}(S_{i+1},\text{space})$；这样所有汇点边权可在 $O(m)$ 时间内求出。边界状态有 $m+1$ 个；词内状态总数为 $(m+1)(T+q)$。边数同阶，因此令 $N=O((m+1)(T+q+1))$，Dijkstra 的总时间为 $O(m+N\log(N+1))$，空间为 $O(N)$。这对 $|S|$、$|L|$ 和字典总长度均为多项式。

## [ALG23M-3]

### Problem

(4 points) We are given $n$ intervals $I_i=[a_i,b_i]$, and positive real numbers $\delta, U$. Give an algorithm to determine whether we can shift each interval by at most $\delta$ (different intervals may be shifted by different amounts) so that their union covers $[0,U]$.

The purpose of this problem is to ask for a polynomial-time algorithm. However, because of a special reason, exponential-time algorithms were also given full marks.

### Solution

把 $I_i=[a_i,b_i]$ 视为闭区间，长度记为 $\ell_i=b_i-a_i$。平移后的左端点 $x_i$ 可在 $[a_i-\delta,a_i+\delta]$ 中任取。令 $\operatorname{dp}[\text{mask}]$ 为用 mask 中的不同区间逐个扩展已覆盖前缀时可达到的最远右端点；不可达状态记为 $-\infty$，并令 $\operatorname{dp}[\varnothing]=0$，把 $0$ 视为初始边界。

若当前前沿为 $R=\operatorname{dp}[\text{mask}]$，要让未使用区间 $i$ 接上已覆盖的 $[0,R]$，其起点必须不大于 $R$。在允许范围内能接上的最右起点为 $x^*=\min(a_i+\delta,R)$。若 $x^*\ge a_i-\delta$ 且 $x^*+\ell_i>R$，就能合法平移该闭区间，使其与已覆盖前缀相交或在端点处相接，并严格推进前沿；据此更新 $\operatorname{dp}[\text{mask}\cup\{i\}]$ 为它与 $x^*+\ell_i$ 的较大者。若起点恰为 $R$，闭区间相接仍无缺口；严格大于条件保证前沿确有增长。

对同一 mask 只存最大的 $R$ 是安全的。设较短前沿 $R'\le R$ 能通过某条后续延伸链达到目标。从该链开始扫描：若某区间的右端点不超过当前较大前沿，就跳过它，因为它的覆盖已包含在现有前缀内；否则该区间的起点不大于较短链当前前沿，而后者不大于当前较大前沿，所以可直接接到较大前沿上。如此继续，较大前沿能达到至少同一终点，且只使用后续链中尚未用过的区间。因此较短前沿不会提供较大前沿缺少的可行性。

反过来，任意覆盖 $[0,U]$ 的平移方案都能抽出一条由不同区间组成的扩展链：从 $R=0$ 开始，只要 $R<U$，有限个闭区间覆盖 $[0,U]$ 就保证存在一个未选区间，其左端点不超过 $R$、右端点大于 $R$；把它加入即可无缝扩展覆盖前缀。重复至前沿达到 $U$，至多选 $n$ 个区间。DP 的最大前沿支配性质保证它也能达到 $U$。若 DP 接受，所选链已覆盖 $[0,U]$；未选区间保持原位（平移量为 $0$）只会增加并集，不会破坏覆盖。

枚举 $2^n$ 个 mask，并对每个状态检查至多 $n$ 个未用区间，时间为 $O(n2^n)$、空间为 $O(2^n)$。这是指数时间算法，符合题面允许指数算法的说明。

## [ALG23M-5]

### Problem

(3 points) Given a directed graph $G=(V,E)$ with a weight on each edge, and assuming that all cycles have positive length, give a polynomial-time algorithm to calculate the number of shortest paths from $s$ to $t$.

### Solution

因为每个有向环的总权重都严格为正，图中没有负环。先从 $s$ 用 Bellman--Ford 求最短距离 $d[v]$；若 $t$ 不可达，返回 $0$。对所有 $d[u],d[v]$ 有限的边 $(u,v)$，若 $d[u]+w(u,v)=d[v]$，则称它为 tight edge，并只保留这些边构造子图 $H$。

$H$ 必为 DAG：若其中含有有向环，环上每条边都 tight，把等式沿环求和会得到该环权重为 $0$，与所有环严格为正矛盾。再按拓扑序计算从 $s$ 到各点的路径数：令 $C[s]=1$，其余为 $0$；对每条 tight edge $(u,v)$ 执行 $C[v]\mathrel{+}=C[u]$。输出 $C[t]$。

证明对应关系时，对每条可达端点间的边定义松弛量 $\rho(u,v)=d[u]+w(u,v)-d[v]\ge0$。任意 $s$ 到 $t$ 的路径，其边松弛量之和等于该路径权重减 $d[t]$。因此最短路径的松弛量和为 $0$，每条边都必须 tight；反之，tight 边路径的权重沿途望远镜求和为 $d[t]$，就是最短路径。故最短 $s$-$t$ 路径与 $H$ 中的 $s$-$t$ 路径完全对应。正权环还保证最短游走不会重复顶点；tight 子图本身无环，因此拓扑计数不会重复计入循环游走。

Bellman--Ford 用时 $O(|V||E|)$；构造 tight 子图、拓扑排序及路径计数共 $O(|V|+|E|)$。tight DAG 中的路径数至多有多项式位长，故整数计数也保持多项式时间。

## [ALG23M-7]

### Problem

(3 points) Consider the generalized version of the minimum spanning tree problem. Given a graph $G=(V,E)$, let the weight of each edge $e$ be a quadratic function

$$w_e(t)=a_e t^2+b_e t+c_e \qquad (a_e>0).
$$
Give a polynomial-time algorithm to find a minimum spanning tree over all times, that is,

$$\min_{t,T} \sum_{e\in T} w_e(t),
$$
where $T$ is a spanning tree of $G$.

### Solution

题面未说明参数域；以下按 $t\in\mathbb R$ 解释目标中的最小化。若原意是 $t\ge0$，则将每个分区区间与 $[0,\infty)$ 相交并忽略空交集，只在限制后的区间内检查二次函数顶点，并将 $t=0$ 与该半轴上的断点作为边界候选，在这些候选点重新运行 Kruskal。

设 $m=|E|$，先假设 $G$ 有生成树；若 $|V|=1$，空树的目标值恒为 $0$。对每对边 $e,f$ 求解 $w_e(t)=w_f(t)$ 的实根；非零二次多项式至多有两个实根，恒等相同的边权函数不产生断点，并按固定边编号打破其平局。排序并去重所有根，得到 $O(m^2)$ 个断点及其间的 $O(m^2)$ 个开区间。

在任一开区间 $I$ 中，不同边权函数没有相交，因此边的全序固定；对相同函数使用固定 tie order 后，Kruskal 在整个 $I$ 都得到同一棵生成树 $T_I$。令

$$q_I(t)=\sum_{e\in T_I}w_e(t)=A_I t^2+B_I t+C_I,
\qquad A_I=\sum_{e\in T_I}a_e>0.
$$
该严格凸二次函数的无约束极小点是 $t_I=-B_I/(2A_I)$。若 $t_I\in I$，将它作为候选；否则该区间上 $q_I$ 的下确界位于最近的有限端点，也就是已收集的断点。对每个断点 $r$，在参数 $r$ 处重新运行 Kruskal，计算真正的最小生成树代价；这也正确处理了断点处的边权平局。取这些断点值与所有区间内候选值的最小值。

正确性方面，令 $F(t)$ 为参数 $t$ 下的最小生成树代价。它是有限多个生成树二次函数的逐点最小值，因而连续；在每个开区间内 $F(t)=q_I(t)$。每段上的最小值只能位于 $q_I$ 的顶点或该段边界。若只在区间边界达到下确界，边界是已枚举断点 $r$；$T_I$ 在 $r$ 仍是一棵可行生成树，故 $F(r)\le q_I(r)$，在 $r$ 重新运行 Kruskal 不会漏掉该处更小的代价。每棵生成树的二次项系数 $A_T>0$，且生成树数量有限，所以 $F(t)\to+\infty$ 当 $|t|\to\infty$；全局最小值确实在上述候选中取得。

断点数和区间数均为 $O(m^2)$。每个区间用一次 Kruskal 确定 $T_I$，每个断点也用一次 Kruskal 计算最小生成树；每次排序边并运行 Kruskal 用时 $O(m\log m)$。连同断点排序，总时间为 $O(m^3\log m)$，空间为多项式。

## [ALG23M-8]

### Problem

(3 points) There are $n$ empty bins. An operation means randomly putting a ball into a bin; if this bin already has at least one ball, take the ball out and throw it again. We throw at most two times and do not repeat this recursively. Calculate the expected number of operations needed to make all bins non-empty. Give the answer in simplest form, or give its asymptotic order.

### Solution

假设每次投掷都独立、均匀地选择 $n$ 个箱子之一。当前有 $k$ 个箱子非空时，一次操作使非空箱数增加 $1$ 有两种互斥情况：第一次直接投中空箱，概率为 $(n-k)/n$；或第一次投中非空箱，取出刚投入的球后重投一次，第二次投中空箱，概率为 $(k/n)((n-k)/n)$。若两次都落在非空箱，因最多只重投一次，该操作结束且非空箱数仍为 $k$。因此每次操作的进展概率是

$$p_k=\frac{n-k}{n}+\frac{k}{n}\frac{n-k}{n}
=\frac{n^2-k^2}{n^2}.
$$
在非空箱数保持为 $k$ 的阶段，各次操作独立且有相同的进展概率 $p_k$，所以直到增加一个非空箱所需的操作数服从参数 $p_k$ 的几何分布，期望为 $1/p_k$。将 $k=0,\ldots,n-1$ 各阶段的期望相加，

$$\mathbb E[T]
=\sum_{k=0}^{n-1}\frac{1}{p_k}
=n^2\sum_{k=0}^{n-1}\frac{1}{(n-k)(n+k)}
=\frac n2\left(H_n+H_{2n-1}-H_{n-1}\right),
$$
其中 $H_j=\sum_{r=1}^j 1/r$ 且 $H_0=0$。利用 $H_n-H_{n-1}=1/n$，也可写为 $\frac n2(H_{2n-1}+1/n)$. 由于 $H_{2n-1}=\Theta(\log n)$，期望为 $\Theta(n\log n)$。

## [ALG23M-9]

### Problem

(4 points) Consider the Supplier Problem. Given a graph $G=(V,E)$ with a weight on each edge, where $V$ is partitioned into two parts $C$ (Customers) and $S$ (Suppliers), the goal is to choose $k$ fixed points in $S$, called $s_1,\dots,s_k$, to minimize

$$T=\max_{c\in C}\min_{1\le i\le k}\operatorname{dist}(s_i,c).
$$
1. Give a polynomial-time 3-approximation algorithm to calculate $T_{\min}$.
2. Show that it is NP-complete to give a $(3-\epsilon)$-approximation algorithm.

### Solution

**(1) 3-approximation.** 原题没有定义 $\operatorname{dist}$。采用标准 $k$-supplier 假设：$G$ 是连通的边权非负无向图，$\operatorname{dist}$ 是其最短路度量；假定 $1\le k\le |S|$。第一问用 farthest-first：先任取一个客户并加入其最近供应点；之后每次选距当前供应点集最远的客户，并加入它在整个 $S$ 中的最近供应点，直至选满 $k$ 个。若半径已为 $0$，或该最远客户的全局最近供应点已经选中，则可提前停止：此时该客户到 $S$ 的距离就是当前半径，必不超过 $\mathrm{OPT}$。若题目要求恰选 $k$ 个点，可再任意补入未选供应点；半径不会变大。

若未提前停止并选满 $k$ 个点，令 $c_i$ 为第 $i$ 步选出的客户，$s_i$ 为随之加入的供应点；再令 $c_{k+1}$ 为最远客户，最终半径为 $R$。记 $r_j$ 为选择 $c_j$ 时到已有供应点集的最远距离，最终一步记 $r_{k+1}=R$。供应点集不断增大，所以 $r_2,\ldots,r_{k+1}$ 单调不增，且每个都不小于 $R$。对任意 $i<j$，$s_i$ 已在选择 $c_j$ 时的供应点集中，故 $\operatorname{dist}(c_j,s_i)\ge r_j$；又 $s_i$ 是 $c_i$ 的全局最近供应点，所以 $\operatorname{dist}(c_i,s_i)\le\mathrm{OPT}$。由三角不等式，

$$\operatorname{dist}(c_i,c_j)
\ge \operatorname{dist}(c_j,s_i)-\operatorname{dist}(c_i,s_i)
\ge r_j-\mathrm{OPT}.
$$
若 $R>3\mathrm{OPT}$，则这 $k+1$ 个客户两两距离都大于 $2\mathrm{OPT}$。但最优解只有 $k$ 个供应点，按最优供应点给客户分簇，必有两个客户属于同一簇，它们的距离至多 $2\mathrm{OPT}$，矛盾。因此 $R\le3\mathrm{OPT}$。上述计算只需多项式次距离查询；在给定图上预计算所需最短路距离即可。

**(2) $(3-\epsilon)$ hardness.** 第二问解释为近似比下界：对 Set Cover 实例，令客户对应全集元素，供应点对应集合，并令 $k'=\min(k,|\mathcal A|)$。使用 $k'$ 作为构造的 $k$-supplier 实例预算；原实例可由至多 $k$ 个集合覆盖，当且仅当可由至多 $k'$ 个集合覆盖，且供应点数 $|\mathcal A|\ge k'$。构造它们的完全无向图度量：不同客户之间以及不同供应点之间距离为 $2$；客户 $c_x$ 与供应点 $s_A$ 的距离在 $x\in A$ 时为 $1$，否则为 $3$；自距离为 $0$。对三个互异顶点检查三角不等式：距离为 $1$ 或 $2$ 的端点，其两段路径长度至少为 $2$；距离为 $3$ 的端点必为不相邻的客户-供应点对，中间点与其中一个端点同侧，故两段长度分别至少为 $2$ 和 $1$。若中间点等于端点则不等式取等号。因此这是度量，直接边长就是最短路距离。若存在至多 $k'$ 个集合覆盖全集，则供应点解半径为 $1$；否则任取 $k'$ 个供应点都有未覆盖元素，半径为 $3$，所以 $\mathrm{OPT}=1$ 或 $3$。若存在固定 $\epsilon>0$ 的多项式 $(3-\epsilon)$ 近似算法，返回半径小于 $3$ 当且仅当存在大小至多 $k'$ 的集合覆盖，从而多项式时间解决 NP-complete 的 Set Cover。故除非 $P=NP$，不存在这种近似算法。原题“NP-complete to give”应理解为这种近似问题的 NP-hardness。

## [ALG23F-1]

### Problem

Exam-wide instructions: The total score is 40 points, and each problem is worth 5 points. You must solve all problems P1--P5 and choose 3 problems from P6--P10. If you solve more than 3 of P6--P10, only the three problems with the highest scores will be counted. You may use all NPC problems, whether discussed in class or in homework, for NP reductions. You must prove the correctness of every algorithm you design.

A man wants to travel to a town $L$ miles away, and there are $n$ rest stations $x_1,\dots,x_n$ miles from him. He can travel at most $d$ miles per day and must rest at a rest station at night.

1. Give a polynomial-time algorithm to find the minimum number of days needed to reach the town. You may assume that a solution exists. (2 points)

2. Suppose he has $k$ energy bars, and eating one of them allows him to travel one additional mile per day. Give a polynomial-time algorithm (in $n$) to find the minimum number of days needed to reach the town. You may assume that a solution exists. (3 points)

### Solution

先将休息站整理为 $(0,L)$ 内的递增不同位置，起点为 $0$、终点为 $L$。任何可行路线都可改成位置严格递增：考察每个行程日结束的位置，只保留刷新此前最远位置的端点。若某天从 $x$ 到达新纪录 $y$，而此前最远位置为 $R\ge x$，则 $y-R\le y-x$；从 $R$ 直接用这一天到达 $y$ 不会超出原日程的行程上限，也使用不多于原来这一天的 bar。被删去的非纪录日没有推进路线。故回头或重复停站没有帮助。

**(1)** 从 $0$ 开始，每天若 $L$ 在 $d$ 英里内就直接到达；否则到达 $d$ 英里内最远的休息站。该算法总选择最远可达位置。证明时令 $g_r$ 为贪心行进 $r$ 天后的位置，$y_r$ 为任一递增可行路线行进 $r$ 天后的位置。归纳假设 $y_r\le g_r$。若下一天的路线端点 $y_{r+1}\le g_r$，贪心下一位置不小于它；若 $y_{r+1}>g_r$，则 $y_{r+1}-g_r\le y_{r+1}-y_r\le d$，所以该端点从贪心当前位置也可达，贪心选择的最远端点不小于它。于是贪心每一天都不落后于任何可行路线，所用天数最少。排序为 $O(n\log n)$，之后单向扫描为 $O(n)$。

**(2)** 题面未说明一天是否最多能吃一根 energy bar。令递增位置为 $p_0=0,p_1,\ldots,p_q,p_{q+1}=L$，其中 $p_1,\ldots,p_q$ 是保留的休息站，故 $q\le n$。对每对 $i<j$，令 $\Delta_{ij}=p_j-p_i$，并定义该段所需的最少 bar 数

$$r_{ij}=\max(0,\lceil \Delta_{ij}-d\rceil).
$$
若一天允许吃多根 bar，则每一对 $i<j$ 都允许作为一天的行程段；若题意是每天至多一根，则仅当 $r_{ij}\le1$ 时允许该段。压缩路线时，若某天从 $x$ 到达新的纪录位置 $y$，而此前最远纪录为 $R\ge x$，则 $y-R\le y-x$。若原来这一天用了 $b$ 根 bar，则 $y-x\le d+b$，故从 $R$ 到 $y$ 所需的 bar 数不超过 $b$；在每天至多一根的解释下，这也保证压缩后的行程段仍允许。因此单调纪录路线压缩不会增加任何一天的 bar 用量。

令 $B_t[j]$ 表示在至多 $t$ 天内到达 $p_j$ 所需的最少 bar 总数。初始化 $B_0[0]=0$，且 $B_0[j]=+\infty$ 对所有 $j>0$。对 $t=1,\ldots,q+1$，计算

$$B_t[j]=\min\left(
B_{t-1}[j],\
\min_{\substack{i<j\\(i,j)\text{ allowed}}}
\bigl(B_{t-1}[i]+r_{ij}\bigr)
\right),
$$
其中空集合上的最小值为 $+\infty$。第一个项保留少于 $t$ 天到达的路线；第二项是在第 $t$ 天从某个较早位置走到 $p_j$。找最小的 $t\in\{0,\ldots,q+1\}$ 使得 $B_t[q+1]\le k$；题目保证存在可行路线，所以这样的 $t$ 存在。递增路线最多经过 $q$ 个休息站再到达终点，故至多需要 $q+1$ 天。

DP 的每次转移都是合法的一天行程，且用 $r_{ij}$ 根 bar；反过来，任一可行行程可压缩为单调纪录路线，且每一天所需的 bar 数不增加，因而相同或更少的总 bar 数会被 DP 覆盖。因此首个满足 $B_t[q+1]\le k$ 的层给出最少天数。每层按需计算并枚举所有位置对，需 $O(q^2)$ 时间，共 $q+1$ 层，时间为 $O(n^3)$；只保留相邻两层和位置数组，空间为 $O(n)$。运行时间不依赖 $k$ 的数值。

## [ALG23F-2]

### Problem

$A=\{a_1,\dots,a_n\}$ is a set, with each element associated with a positive weight. $F$ is a family of subsets of $A$, and a subset $H$ of $A$ is called a Hitting Set if and only if, for all $X\in F$, $|X\cap H|>0$. The goal is to find a hitting set with minimum total weight.

1. Show that the problem is NP-hard. (2 points)

2. Give a polynomial-time $b$-approximation algorithm, where $b=\max_{X\in F}|X|$. (3 points; partial credit is available for weaker solutions, and approximation algorithms with expected running time are allowed.)

### Solution

(1) 从无权 Vertex Cover 归约。给定无向图 $G=(V,E)$，令 ground set $A=V$，对每条边 $(u,v)\in E$ 建立集合 $X_{uv}=\{u,v\}$，并令每个元素权重为 $1$。击中每个 $X_{uv}$ 等价于选出的顶点覆盖每条边；目标权重就是顶点数。因此该 hitting-set 实例的最优值等于 $G$ 的最小顶点覆盖大小，证明问题 NP-hard。

(2) 对可行实例令 $b=\max_{X\in F}|X|\ge1$，求解以下加权 hitting-set 线性规划松弛：

$$\begin{aligned}
\min\quad &\sum_{i=1}^n w_i x_i\\
\text{s.t.}\quad &\sum_{a_i\in X}x_i\ge1 &&\text{for every }X\in F,\\
&x_i\ge0 &&\text{for }i=1,\ldots,n.
\end{aligned}
$$
任意整数 hitting set 对应一个可行的 $0$-$1$ 解，故 LP 最优值不超过整数最优值。将 LP 最优解舍入为 $H=\{a_i:x_i\ge1/b\}$。若某个 $X$ 没被击中，则所有 $i$ 满足 $a_i\in X$ 的 $x_i<1/b$，从而 $\sum_{a_i\in X}x_i<|X|/b\le1$，与 LP 约束矛盾。因此 $H$ 是 hitting set。又因权重为正，

$$w(H)=\sum_{i:x_i\ge1/b}w_i
\le b\sum_{i:x_i\ge1/b}w_i x_i
\le b\,\mathrm{LP}
\le b\,\mathrm{OPT}.
$$
有理输入权重下，线性规划可在输入位长的多项式时间内精确求解；按阈值扫描变量并输出 $H$ 也只需多项式时间。

## [ALG23F-3]

### Problem

In a directed graph $G=(V,E)$, the in-degree and out-degree are equal for every vertex (different vertices may have different degrees). Prove or give a counterexample to the claim that if $x$ has $k$ pairwise edge-disjoint paths to $y$, then $y$ also has $k$ pairwise edge-disjoint paths to $x$. (5 points)

### Solution

该结论成立。对任意 $S\subseteq V$，记 $\delta^+(S)$ 为从 $S$ 指向 $V\mathbin{\backslash} S$ 的弧，$\delta^-(S)$ 为从 $V\mathbin{\backslash} S$ 指向 $S$ 的弧。对 $S$ 中所有顶点求出度减入度之和，内部弧一入一出相互抵消；又每个顶点入度等于出度，所以

$$|\delta^+(S)|=|\delta^-(S)|.
$$
令 $S$ 是任意包含 $x$ 而不含 $y$ 的集合。每条 $x$ 到 $y$ 的路径都必须经过一条 $\delta^+(S)$ 中的弧；$k$ 条路径两两边不相交，因此 $|\delta^+(S)|\ge k$。再令 $T$ 是任意包含 $y$ 而不含 $x$ 的集合，并取 $S=V\mathbin{\backslash} T$。此时 $S$ 包含 $x$ 而不含 $y$，且 $\delta^+(T)=\delta^-(S)$，故

$$|\delta^+(T)|=|\delta^-(S)|=|\delta^+(S)|\ge k.
$$
所以每个 $y$ 到 $x$ 的有向边割都至少有 $k$ 条弧。由有向图的边版 Menger 定理，存在至少 $k$ 条两两边不相交的 $y$ 到 $x$ 路径。

## [ALG23F-4]

### Problem

Consider the following randomized algorithm for vertex cover: randomly select an uncovered edge and a vertex incident to it, and repeat until all edges are covered.

1. Prove that this is not a $c$-approximation for some constant $c$ in the weighted vertex cover problem. (1 point)

2. Is it a $c$-approximation for some constant $c$ in the unweighted (cardinality) vertex cover problem? (4 points)

Hint: Let $p_e$ be the probability that edge $e$ has been chosen. For a vertex $v$, estimate $\sum p_e$, where the sum is over edges $e$ incident to $v$.

### Solution

**(1) Weighted vertex cover.** 采用标准随机解释：每轮从尚未覆盖的边中均匀选一条，再从其两个端点中均匀选一个加入 $H$。在含单条边 $(u,v)$ 的图中，若权重分别为 $1$ 和 $W$，算法以各 $1/2$ 的概率选 $u$ 或 $v$，期望代价为 $(1+W)/2$，而最优代价为 $1$。令 $W$ 任意增大，期望近似比无界，故加权情形不存在常数近似比；该反例构造和计算为常数时间。

**(2) Unweighted vertex cover.** 令 $p_e$ 表示边 $e$ 在算法中被选中的概率。每条被选边产生一个输出顶点，且被选端点此前一定不在 $H$ 中；因此 $|H|$ 等于被选边数，$\mathbb E|H|=\sum_{e\in E}p_e$。固定顶点 $v$，对每条关联边 $e$，在 $e$ 被选中时再以概率 $1/2$ 选中 $v$。一旦 $v$ 被加入，所有与 $v$ 关联的边都已覆盖，所以它至多作为被选端点出现一次：

$$\frac12\sum_{e\ni v}p_e\le1,
\qquad\text{因此}\qquad
\sum_{e\ni v}p_e\le2.
$$
令 $C^*$ 为最优顶点覆盖。每条边至少有一个端点在 $C^*$ 中，因此

$$\mathbb E|H|=\sum_{e\in E}p_e
\le\sum_{v\in C^*}\sum_{e\ni v}p_e
\le2|C^*|.
$$
算法总会输出一个顶点覆盖，故其期望大小至多是最优值的 $2$ 倍，是无权情形的期望 $2$-近似。最多进行 $|E|$ 轮；用直接扫描寻找未覆盖边的实现时间为 $O(|E|^2)$，空间为 $O(|V|+|E|)$。

## [ALG23F-5]

### Problem

Given a convex $n$-gon $P$, a chord is an edge connecting two non-adjacent vertices of $P$, and a triangulation is a set of $n-3$ chords that partitions $P$ into $n-2$ triangles.

1. Calculate the number of different triangulations. (2.5 points)

2. Give a polynomial-time algorithm to find a triangulation of minimum total chord length. (2.5 points)

### Solution

**(1) Catalan count.** 给多边形顶点按环上顺序编号 $1,\ldots,n$。计数时固定边 $(1,n)$。它在任一三角剖分中邻接唯一一个三角形，第三个顶点为某个 $k\in\{2,\ldots,n-1\}$；该三角形把其余区域分成顶点为 $1,\ldots,k$ 和 $k,\ldots,n$ 的两个子多边形，二者的三角剖分可独立选择。因此令 $T_n$ 为 $n$ 边形的三角剖分数，则

$$T_2=1,\qquad
T_n=\sum_{k=2}^{n-1}T_kT_{n-k+1},
$$
从而 $T_n=C_{n-2}=\frac{1}{n-1}\binom{2n-4}{n-2}$。

**(2) Minimum chord length.** 最小总弦长部分令 $w(i,j)$ 表示顶点 $i,j$ 间的距离；若它们是原多边形边，则 $w(i,j)=0$，否则为该弦长。定义 $D[i,j]$ 为子多边形 $i,i+1,\ldots,j$ 的三角剖分中，所有内部对角线的最小总长度，且不把子多边形外边界 $(i,j)$ 计入成本。若 $j-i\le2$，设 $D[i,j]=0$。否则，枚举包含边界 $(i,j)$ 的相邻三角形第三顶点 $k$：

$$D[i,j]=\min_{i<k<j}
\left(D[i,k]+D[k,j]+w(i,k)+w(k,j)\right).
$$
边 $(i,j)$ 是当前子问题的外边界，故不计；分裂产生的 $(i,k)$、$(k,j)$ 若是对角线，就在此处各计一次。对子问题而言它们是外边界而不再重复计入；若是原多边形边，权重为 $0$。存储每个状态的最优 $k$，即可递归重构剖分。共有 $O(n^2)$ 个状态，每个状态枚举 $O(n)$ 个顶点，时间 $O(n^3)$、空间 $O(n^2)$。

## [ALG23F-6]

### Problem

There is a coin with bias $\delta>0$: it has probability $0.5+\delta$ of showing one side rather than the other. You need to guess whether the biased side is tails or heads.

You may use the following Chernoff bound: suppose $x_1,\dots,x_n$ are independent random variables in $\{0,1\}$ and $X=x_1+\dots+x_n$. Let $\mu=E[X]/n$. Then

$$\Pr(|X-n\mu|>n\epsilon)\le 2e^{-n\epsilon^2/2}.
$$
Source note: the original exam writes this bound with $|X-\mu|>\epsilon$ and a positive exponent; the equivalent standard form above corrects those apparent typographical errors.

Other equivalent versions are also available.

1. If you know $\delta$, prove that you can guess the biased side with success probability greater than $0.99$ using $O(\delta^{-2})$ tosses. (2 points)

2. If you do not know $\delta$, prove that you can guess the biased side with success probability greater than $0.99$ using $O(\delta^{-2}\log\log\delta^{-1})$ tosses. (3 points; hint: guess $\delta$.)

### Solution

把一次抛掷中正面记为 $1$，并令 $X$ 为 $N$ 次中的正面数。**(1)** 若已知 $\delta$，取奇数 $N>(2/\delta^2)\ln 200$，按多数面猜测偏置方向。若正面概率为 $1/2+\delta$，误判事件是 $X\le(N-1)/2$，于是 $N\mu-X\ge N\delta+1/2>N\delta$；反向偏置时同理，错误多数也必偏离均值超过 $N\delta$。题给 Chernoff bound 给出错误概率小于 $2e^{-N\delta^2/2}<0.01$，且 $N=O(\delta^{-2})$。

**(2)** $\delta$ 未知时，用独立的新批次逐阶段检验。固定常数 $A=1000$，令

$$\gamma_j=2^{-j},
\qquad
n_j=\left\lceil 8\gamma_j^{-2}\ln\bigl(A(j+1)^2\bigr)\right\rceil
\quad(j=1,2,\ldots).
$$
第 $j$ 阶段抛 $n_j$ 次，令 $\widehat p_j$ 为正面频率。若 $\widehat p_j>1/2+\gamma_j/2$，输出“正面偏置”；若 $\widehat p_j<1/2-\gamma_j/2$，输出“反面偏置”；否则进入下一阶段。若真实正面偏置为 $\delta$，错误停止事件要求经验均值与真实均值相差大于 $\gamma_j/2$；反面偏置时对称。因此

$$\Pr(\text{第 }j\text{ 阶段错误停止})
\le 2e^{-n_j\gamma_j^2/8}
\le\frac{2}{A(j+1)^2}.
$$
对所有阶段求和，错误停止总概率小于 $2/A<0.01$。

令 $j_0$ 为首个满足 $\gamma_{j_0}\le\delta/2$ 的阶段，则 $\delta/4<\gamma_{j_0}\le\delta/2$，且 $j_0=\Theta(\log(1/\delta))$。若算法到达阶段 $j_0$ 但没有在该阶段正确停止，正面偏置时有 $\widehat p_{j_0}\le1/2+\gamma_{j_0}/2$，与真实均值至少相差 $\delta-\gamma_{j_0}/2>\gamma_{j_0}$；反面偏置情形对称。由于该批次独立于先前历史，再用 Chernoff bound，

$$\Pr(\text{到达 }j_0\text{ 但该阶段未正确停止})
\le 2e^{-n_{j_0}\gamma_{j_0}^2/2}
\le \frac{2}{\bigl(A(j_0+1)^2\bigr)^4}.
$$
所以，未能在第 $j_0$ 阶段结束前正确输出，要么是某阶段错误停止，要么是到达 $j_0$ 但没有在该阶段正确停止。两项概率之和小于 $0.01$，故以概率大于 $0.99$ 算法会在该阶段结束前正确输出。累计 toss 数满足

$$\sum_{j=1}^{j_0}n_j
=O\!\left(\gamma_{j_0}^{-2}\log(j_0+1)\right)
=O\!\left(\delta^{-2}\log\log(1/\delta)\right).
$$
这是关于真实 $\delta$ 的 $0.99$ 高概率停止时间界，不是算法可预先使用的确定性截止时间；阶段阈值本身不依赖 $\delta$。对固定 $\delta>0$，当 $j\ge j_0$ 时，若第 $j$ 阶段未正确停止，经验频率与真实均值至少相差 $3\delta/4$，故继续到下一阶段的概率至多 $2e^{-n_j\delta^2/8}\to0$；算法因而几乎必然终止。

## [ALG23F-8]

### Problem

There are $n$ points in a metric space $\mathbb{R}^d$, each with a value. You want to find a subset of points with maximum total value, subject to every pairwise distance being greater than $\delta$.

1. Give a polynomial-time algorithm for the case $d=1$ with metric $|x-y|$. (2 points)

2. Give an approximation algorithm whose solution value is no worse than the optimum, while the constraint may be relaxed to $\alpha\delta$, where $\alpha\in(0,1)$. (3 points)

### Solution

**(1)** 将一维点按坐标非降序排列为 $x_1,\ldots,x_n$，对应权值为 $w_1,\ldots,w_n$。对每个 $i$，令 $p(i)$ 为满足 $j<i$ 且 $x_i-x_j>\delta$ 的最大下标；若不存在则令 $p(i)=0$。令 $F[i]$ 为前 $i$ 个点中可行子集的最大总值，空集取值为 $0$，则

$$F[0]=0,\qquad F[i]=\max\{F[i-1],\ w_i+F[p(i)]\}.
$$
第二项表示选择点 $i$，其余所选点必须来自与它相距大于 $\delta$ 的前缀。记录每个状态选择哪一项即可回溯最优点集。排序和二分查找前驱共需 $O(n\log n)$ 时间，动态规划需 $O(n)$ 时间和空间。

**(2)** 按“可以将约束放宽为某个 $\alpha\in(0,1)$”理解，取 $\alpha=1/2$。按点值非增序扫描，忽略非正值点；若当前点与已选点的距离都大于 $\delta/2$，就选入。输出点两两距离大于 $\delta/2$。任取原约束下最优解中的正值点：若它已被选，映射到自身；否则它曾因与某个更早选入的点距离不超过 $\delta/2$ 而被跳过，就映射到该点。两个不同的最优点不能映射到同一输出点，否则由三角不等式，它们之间距离至多 $\delta$，与原解中距离严格大于 $\delta$ 矛盾。因此这是单射；被映射的输出点不晚于对应最优点扫描，故其值不小于该最优点。输出总值至少为最优值。此算法只用到度量的三角不等式，不依赖维数；有 $O(n^2)$ 次距离查询。

这里的算法可选择 $\alpha=1/2$。若题意要求对外部任意指定的 $\alpha$ 都成立，则该保证不能推广到所有 $\alpha\in(0,1)$：对一般度量及任意固定 $\alpha>1/2$，图的边两端距离取 $1$、非邻接点距离取 $2$ 可构成度量；取 $1/\alpha<\delta<2$ 后，原约束和放宽后的约束都恰好要求选独立集，因而保证值至少达到原最优值会解出最大独立集。标准输入假设点值可比较、相加，且距离可在多项式时间内计算；一维部分的点坐标也采用通常的可比较数值表示。若要求非空子集，则全体点值非正时单独返回值最大的单点；其余情况上述递推和贪心仍适用。

## [ALG23F-9]

### Problem

A **Laminar Family** $F$ of subsets means that, for every two subsets $X,Y\in F$, we have $X\subset Y$, $Y\subset X$, or $X\cap Y=\emptyset$.

1. Suppose $F_1,F_2$ are two laminar families of subsets of $A=\{a_1,a_2,\dots,a_n\}$. If we can assign each element in $A$ a non-negative weight $x_i$ such that $\sum x_i=B$ is an integer, satisfying

$$\forall X\in F_1,\quad \sum_{a_i\in X}x_i\le W_X,
\qquad
\forall X\in F_2,\quad \sum_{a_i\in X}x_i\le W'_X,
$$
where $W_X,W'_X$ are integer constraints, prove that we can assign each element in $A$ a non-negative **integer** weight $x_i$ while still satisfying all the conditions. (2 points)

2. Given a directed graph $G=(V,E)$, define, for $e=u\to v$,

$$M_{X,e}=\begin{cases}
1 & (u\in X,\ v\notin X),\\
-1 & (v\in X,\ u\notin X),\\
0 & \text{otherwise}.
\end{cases}
$$
Let $F=\{V_1,\dots,V_m\}$ be a laminar family of subsets of $V$. Prove that the $m\times |E|$ matrix whose $(i,j)$-th component is $M_{V_i,e_j}$ is totally unimodular; that is, every square submatrix has determinant $0$, $-1$, or $+1$. (3 points)

### Solution

**(1)** 核心是证明两族 laminar 集合的元素-集合关联矩阵全酉。分别把每族扩成包含 $A$ 和全部单点集的包含树，并为每个元素保留单独叶子；连接两树的根，再用每个元素对应的两片叶之间的一条弦作为一列。适当定向后，该弦的基本环在两侧经过的集合边都给出 $+1$，所以两族的 $0$-$1$ 关联矩阵是一个网络矩阵的子矩阵。网络矩阵全酉，删行仍全酉。

把 $A$ 的关联行加入容量系统并以 $\mathbf 1^Tx=B$ 表示总和等式；若原族已有 $A$，其容量约束因给定可行解而有 $W_A\ge B$，故被等式蕴含。等式写成 $\mathbf 1^Tx\le B$ 和 $-\mathbf 1^Tx\le-B$；负的总和行是正行的变号副本，非负性写为 $-I x\le0$。这些操作保留全酉性。右端全为整数；题设的分数解保证多面体非空，而 $x\ge0$ 与总和 $B$ 使其有界，因此存在整数顶点。

**(2)** 将 $F$ 扩成包含 $V$ 和单点集的包含树，另设每个顶点的叶子。集合 $X$ 对应从其节点通向父节点的树边。对有向边 $u\to v$，在叶 $v$ 到叶 $u$ 间加弦；其基本环沿树从叶 $u$ 到叶 $v$。若 $u\in X,v\notin X$，该路径沿 $X$ 的集合边向父节点走，系数为 $+1$；若只有 $v\in X$，则反向穿过该边，系数为 $-1$；其余为 $0$。这正是 $M_{X,e}$，故所求矩阵是网络矩阵的子矩阵。空集行、全集行均为零，不影响结论。

## [ALG24M-1]

### Problem

Exam-wide information: The exam takes place on 2024.11.21, 19:20--21:50, for $150$ minutes. The total score is $120$, but it is clipped to $100$ when exceeding $100$. You can only bring a double-face A4 cheatsheet. This midterm exam is worth $0\%$ of the final grade and serves as a mock test for the final exam.

For every algorithm you write, you need to prove its correctness. Providing a correct algorithm without proof will only give you partial score.

**Problem 1 ($10$ pts)**

Write down the **full pseudo-code** to solve the following problem:
> Given a set of $n$ intervals. Find a subset $S$, such that the intervals in $S$ do not intersect and, $|S|$ is maximized.

The algorithm **must** run in $O(n\log n)$ time.

### Solution


这是经典的 interval scheduling 问题。按半开区间约定，$[t,t)$ 是空集，与任何区间都不相交，因此所有这类空区间都可以直接加入解集，且不能用它们更新扫描边界。对剩余的正长度区间，每次选择结束时间最早且与已选区间兼容的区间，可以尽早释放时间，为后续区间留下最大的可行空间。将正长度区间按结束时间排序需要 $O(n\log n)$，之后只需线性扫描。

题面没有说明端点相接是否算相交。下面按半开区间 $[s_i,f_i)$ 处理，因此 $s_i=f_j$ 时两个区间兼容。若题目把区间视为闭区间，则单点区间 $[t,t]$ 不是空集；应将所有区间都放入贪心扫描，并把兼容判断 `start >= lastFinish` 改为 `start > lastFinish`。

## [ALG24M-2]

### Problem

**Problem 2 ($15$ pts)**

Design an algorithm to solve the following problem:
> Given a tree $T$ having $n$ nodes. Find a vertex $v\in T$ such that, if we delete $v$ and all the edges adjacent to $v$ from $T$, every connected component of the resulting forest has size $\le \dfrac{n}{2}$.

Your algorithm **must** run in $O(n)$ time. You also need to show why such $v$ exists.

### Solution


任选一个根做一次后序 DFS，记录每个顶点的父节点和子树大小。删除顶点 $v$ 后，父侧分量大小为 $n-\operatorname{subtree}[v]$（根节点的父侧大小为 $0$）；每个子节点 $c$ 对应一个大小为 $\operatorname{subtree}[c]$ 的分量。因此只需计算

$$M(v)=\max\left(n-\operatorname{subtree}[v],\ \max_{c\text{ is a child of }v}\operatorname{subtree}[c]\right),
$$
并返回任意满足 $M(v)\le n/2$ 的顶点。该顶点必然存在：在所有顶点中取使 $M(v)$ 最小的顶点。若它有一个大小 $s>n/2$ 的分量 $C$，令 $u$ 是 $v$ 在 $C$ 内的邻点。删除 $u$ 后，朝向 $v$ 的分量大小为 $n-s<s$；其余分量都包含在 $C\mathbin{\backslash}\{u\}$ 中，大小也都小于 $s$。于是 $M(u)<M(v)$，与最小性矛盾。单顶点树删除其唯一顶点后没有分量，最大分量大小按 $0$ 处理，因此直接返回该顶点。

## [ALG24M-3]

### Problem

**Problem 3 ($15$ pts)**

Design an algorithm to solve the following problem:
> Given a sorted array of positive integers $(a_1\le a_2\le \cdots\le a_n)$ (they are already in the memory, so we don't need to read them), such that $a_n\le m$. Find $b_1,b_2,\cdots,b_m$ such that, for each $1\le j\le m$, $j$ appears $b_j$ times in array $a$.

Your algorithm **must** run in $O(m\log n)$ time.

### Solution


数组已经按非降序排列，所以等于某个 $j$ 的元素（如果存在）必然构成一个连续块。用 `lower_bound(j)` 找到第一个大于等于 $j$ 的位置 $L_j$，再用 `upper_bound(j)` 找到第一个严格大于 $j$ 的位置 $U_j$，则 $b_j=U_j-L_j$。若 $j$ 不在数组中，两个插入位置相同，计数自然为 $0$。对每个 $j=1,\ldots,m$ 独立进行两次二分查找，满足题目要求的 $O(m\log n)$；不能改用一次线性扫描来替代该复杂度目标。

## [ALG24M-4]

### Problem

**Problem 4 ($15$ pts)**

The description of the $\mathsf{Max2Lin}$ problem is as follows:
> $n,m,k$ are positive integers. There $n$ variables $x_1,x_2,\cdots,x_n\in \mathbb{F}_2$, and $m$ equations in $\mathbb{F}_2$. Each equation is either in form $x_i=\alpha$ or $x_{i_1}+x_{i_2}=\beta$, where $i,i_1,i_2\in \{1,2,\cdots,n\}$ and $\alpha,\beta\in \mathbb{F}_2$. Determine whether there is a $(x_1,x_2,\cdots,x_n)\in \mathbb{F}_2^n$ such that **at least** $k$ equations are satisfied.

Prove that $\mathsf{Max2Lin}\in \mathsf{NP}$-$\mathsf{complete}$.

### Solution


属于 NP 的部分直接使用赋值作为证书：给定 $(x_1,\ldots,x_n)\in\mathbb F_2^n$，逐条计算方程左侧并统计满足的方程数即可，验证时间为 $O(n+m)$。

NP-hardness 可从决策版 Max-Cut 归约。对无向图的每个顶点设置一个二元变量，把每条边 $(u,v)$ 变成方程 $x_u+x_v=1$。令顶点取值为 $1$ 的集合为割的一侧；该边的方程成立，当且仅当两个端点取值不同，也就是该边被割切开。因此满足方程的数量恰好等于割的大小，阈值 $k$ 保持不变。若采用题面要求 $m>0$ 的约定，可在 Max-Cut 实例中额外加入一个彼此独立的新边并把阈值加 $1$；最大割值也恰增加 $1$。重复边只会产生重复方程并按相同的重数计数，不影响等价性。

## [ALG24M-5]

### Problem

**Problem 5 ($15$ pts)**

Design a poly-time **constant-ratio** approximation algorithm for the following problem:
> Given a undirected graph $G$, each vertex $v$ having degree $\le 10$ and a weight $w_v\ge 0$. Find an **independent set** $I\subseteq V(G)$ such that $\sum\limits_{v\in I} w_v$ is maximized.

In other words, your algorithm must deterministically find an independent set $I'$, such that
$$\sum\limits_{v\in I'} w_v\ge C\cdot \sum\limits_{v\in I^\star} w_v,
$$where $I^\star$ is the optimal solution.

### Solution


采用 deterministic greedy：在当前尚未删除的 vertices 中选 weight 最大的 vertex $v$，把 $v$ 加入 independent set，然后删除 $v$ 及其所有 neighbors。由于每个 vertex degree 至多为 $10$，closed neighborhood $N[v]$ 至多含 $11$ 个 vertices，且其中每个 vertex 的 weight 不超过 $w_v$，所以本轮删除的总 weight 至多为 $11w_v$。不同轮删除的 closed neighborhoods 两两不交，因此所有删除顶点的 weight 总和至多是 $11$ 倍 greedy gain。任意 independent set 的 weight 都不超过所有顶点权重总和，从而得到 $1/11$ approximation。

## [ALG24M-6]

### Problem

**Problem 6 ($15$ pts)**

Alice and Bob play a game on a pyramid of integers: the pyramid has $n$ levels, level $i$ ($1\le i\le n$) having $i$ integers. Alice and Bob both start from the only number at level $1$; in each step, they need to travel to the next level by going to an adjacent number (can be the left or the right one). Finally, after $n-1$ steps, they need to reach the same number at level $n$. They count their score by adding every number they had visited (if both Alice and Bob visited a number, only count for once!). They want to design a strategy to maximize their score.

For instance, the following graph represents a case when $n=4$. In fact, their best strategy is: $1\to 2\to 5\to 9$ for Alice, $1\to 3\to 6\to 9$ for Bob. Then, their score will be
$$1+2+3+5+6+9=26.
$$
$$1\\
2\ \ 3\\
4\ \ 5\ \ 6\\
7\ \ 8\ \ 9\ \ 10
$$
Design a poly-time algorithm to solve this problem.

### Solution


把第 $i$ 层的第 $j$ 个数记为 $a_{i,j}$，其中 $1\le j\le i$。在同一层用状态 $(i,j,k)$ 表示 Alice 位于 $(i,j)$、Bob 位于 $(i,k)$ 时，两条路径已经访问过的数的并集最大得分。若从第 $i-1$ 层走到第 $i$ 层，当前位置 $j$ 的前驱只能是 $j$ 或 $j-1$（越界者忽略），$k$ 同理。当前层的增量在 $j=k$ 时只计一次 $a_{i,j}$，在 $j\ne k$ 时计 $a_{i,j}+a_{i,k}$。

初始状态为 $(1,1,1)$，值为 $a_{1,1}$。逐层计算所有状态，最后只在 $j=k$ 的状态中取最大值，因为两人必须在最后一层的同一个数相遇。使用上一层和当前层两个二维数组滚动保存状态即可。必须用 $-\infty$ 表示不可达状态，不能用 $0$ 初始化，因为数塔中的数可以为负。

## [ALG24M-7]

### Problem

**Problem 7 ($15$ pts)**

Suppose $b$ is a fixed positive integer. Find a poly-time **$b$-approximation** algorithm for the following problem:
> $A$ is a set of size $n$, each element $x\in A$ has a weight $w_x\ge 0$. Given $m$ subsets $B_1,\cdots,B_m\subseteq A$, such that for each $1\le i\le m$, $|B_i|\le b$. Call $H\subseteq A$ a **hitting set**, if for each $1\le i\le m$, $B_i\cap H\neq \emptyset$. Find a hitting set $H^\star$ such that $\sum\limits_{x\in H^\star} w_x$ is minimized.

### Solution


这是一个集合大小有上界的加权 hitting set。先检查是否存在空集 $B_i$：空集无法被任何 $H$ 相交，因此原问题 infeasible，应直接报告无可行解。以下假设所有 $B_i$ 非空。

把整数选择变量放松为 $z_x\ge 0$，建立线性规划
$$\begin{aligned}
\min\quad &\sum_{x\in A}w_xz_x\\
\text{s.t.}\quad&\sum_{x\in B_i}z_x\ge 1\quad(i=1,\ldots,m),\\
&z_x\ge0\quad(x\in A).
\end{aligned}
$$用多项式时间 LP 算法求最优解 $z^\star$，然后以阈值 $1/b$ 舍入：
$$H=\{x\in A:z_x^\star\ge 1/b\}.
$$对任意 $B_i$，若其中没有元素进入 $H$，则每个 $z_x^\star<1/b$，从而
$\sum_{x\in B_i}z_x^\star<|B_i|/b\le1$，与 LP 约束矛盾。因此 $H$ 是 hitting set。

设 $z^\star$ 的目标值为 $L$。因为被选元素满足 $1\le b z_x^\star$，且权重非负，
$$\sum_{x\in H}w_x\le b\sum_{x\in A}w_xz_x^\star=bL.
$$LP 是整数问题的松弛，所以 $L\le\mathrm{OPT}$，最终得到
$w(H)\le b\,\mathrm{OPT}$。当 $b=1$ 时阈值为 $1$，得到精确最优解（每个非空约束只能是单元素约束）；零权元素按同样规则保留，不影响不等式。

伪代码如下：

```text
Weighted-Bounded-Hitting-Set(A, w, B[1..m], b):
    if some B[i] is empty:
        report INFEASIBLE
    solve the LP min sum_{x in A} w[x] * z[x]
        subject to sum_{x in B[i]} z[x] >= 1 for every i
                   z[x] >= 0 for every x
    H <- empty set
    for each x in A:
        if z[x] >= 1/b:
            add x to H
    return H
```

LP 的变量数为 $n$，约束数为 $m+n$；因此在标准精度/输入编码下，求解和舍入均为输入规模的多项式时间，额外扫描集合的时间为 $O(n+\sum_i|B_i|)$。

## [ALG24M-8]

### Problem

**Problem 8 ($20$ pts)**

Suppose you want to trade a kind of stock in $n$ days. In day $i$ ($1\le i\le n$), the price of this stock is $p_i>0$. In each day, you can either choose to buy some stocks, sell some stocks you have already bought in previous days, or do nothing. However, every stock you buy will cost you another $c_b>0$ money; every stock you sell will cost you another $c_s>0$ money. You need to maximize your profit after $n$ days.

**(1, $10$ pts)** Suppose now you have **infinite** amount of money, and you can only buy / sell **at most one** stock in each day. Design an algorithm that runs in $O(n)$ time.

**(2, $10$ pts)** You have $M$ money initially, and you **cannot borrow money** (that means, you can only buy a stock if you have enough money). And the amount of stocks you buy in each day is **unlimited**. Design an algorithm that runs in $O(n)$ time.

### Solution


题面没有明确“库存是否至多一股”、股票是否可分割以及最后是否必须清仓。这些选择会改变问题本身。下面先给出课程中通常要求的、可在线性时间求解的模型：第一问至多持有一股；第二问允许分数股，并且每次交易后资产处于“全现金”或“全持股”两种极端状态，最后按现金结算。买入一股的有效成本是 $q_i=p_i+c_b$，卖出一股的净收入是 $r_i=p_i-c_s$。

**(1)** 对至多一股模型，令 $C_i$ 是第 $i$ 天结束时空仓的最大利润，令 $H_i$ 是第 $i$ 天结束时持有一股的最大利润。只能使用第 $i-1$ 天状态进行转移，以禁止同日买卖：

$$C_i=\max\{C_{i-1},H_{i-1}+r_i\},\qquad
H_i=\max\{H_{i-1},C_{i-1}-q_i\}.
$$
初值为 $C_0=0,H_0=-\infty$，最终要求清仓时答案是 $C_n$。若题面字面允许累积多股，以上两状态并不等价；例如取合法参数 $c_b=c_s=1$、价格为 $(1,2,10,11)$，买第 1、2 天各一股并在第 3、4 天分别卖出可得利润 $14$，而至多一股只能得到利润 $8$。因此在严格多持仓解释下，题目还缺少能支持 $O(n)$ 算法的额外假设。

**(2)** 在分数股、最终清仓的全仓模型下，令 $C_i$ 为第 $i$ 天结束时全现金的最大金额，$H_i$ 为全持股时的最大持股数量。由于后续收益对当前现金和持股数量是线性的，最优延续可以取可行区间的端点，所以只需保留这两个极端状态。转移为

$$C_i=\max\{C_{i-1},H_{i-1}r_i\},\qquad
H_i=\max\{H_{i-1},C_{i-1}/q_i\},
$$
其中 $C_0=M,H_0=-\infty$。同样只从前一天状态转移，因此没有同日买卖。若股票必须是整数股，$C_{i-1}/q_i$ 要改为取整并保留剩余现金，单个 $H_i$ 不再记录足够信息；原题需要额外的整数/持仓约定，不能由这个分数股递推无条件推出线性算法。

## [ALG24F-1]

### Problem

Exam-wide information: The exam is worth 50 points and lasts 3 hours. You can use any NPC problem that we mentioned in class or in the homework for your reductions. You must prove the correctness of every algorithm you design. You need to answer 4 problems from Problems 6--10; if you answer more than 4, only the four problems with the highest scores will be counted.

The following probability inequalities may be useful:

**Lemma1** (Markov's Inequality) If $X \ge 0$, then $\Pr[X \ge t\mathbb{E}[X]] \le 1/t$.

**Lemma2** (Chebyshev's Inequality) $\Pr[|X-\mathbb{E}[X]| \ge t\sqrt{\operatorname{Var}[X]}] \le 1/t^2$.

**Lemma3** (Chernoff Bound) Let $X_i (1\le i \le n)$ be independent random variables with values in $[0,1]$. Let $X := \sum_{i=1}^{n} X_i$, and $\mu = \mathbb{E}[X]$. The following statement hold: For every $\epsilon \in (0,1)$, we have
$$\Pr[|X-\mu| \ge \epsilon \mu] \le 2\exp(-\epsilon^2\mu/3).
$$
If we do not mention specifically that you need to design a deterministic algorithm, you can also design a randomized algorithm. If we require a poly-time algorithm, your randomized algorithm can either run in poly-time with high probability, or run in expected polynomial time. If we require an approximation algorithm with approximation factor $\alpha$, your randomized algorithm can either return a solution that is an $\alpha$-approximation with high probability, or return a (random) solution with expected cost at most $\alpha$ times the optimum.

**Problem 1. (10 points)**

Consider the $k$-Center problem in the Euclidean plane. We are given $n$ sites $S = \{s_1, s_2, \ldots, s_n\}$ in the plane and a positive integer $k \le n$, and we want to choose a set of $k$ centers $C = \{c_1, c_2, \ldots, c_k\}$ such that the maximal distance between a site and its nearest center is as small as possible. Note that a center does not neccessarily need to be located at a site.

**(1) (5 points)** Design a polynomial-time algorithm to solve the above problem if all $n$ sites are lies on a straight line.

Now, we do not assume that the sites lie on a straight line any more. Consider the following simple local search approach. We start by arbitrarily choosing $k$ sites in the plane to be the centers $c_1, c_2, \ldots, c_k$. We now alternate the following two steps.
- Given the set of $k$ centers $\{c_1, c_2, \ldots, c_k\}$, we devide $S$ into $k$ sets: For $i = 1, 2, \ldots, k$, we define $S_i$ to be the set of all sites for which $c_i$ is closest center (ties are broken arbitrarily).
- Given the division of $S$ into $k$ sets, construct new centers as follows. For each set $S_i$, we find the smallest circle in the plane that contains all points in $S_i$, and define center $c_i$ to be the center of this circle. If $S_i$ is empty in this step, the position of $c_i$ does not change.

If the above steps cause the covering radius to strictly decrease, then we perform another iteration; otherwise the algorithm stops.

**(2) (2 points)** Prove that this local search algorithm eventually terminates.

**(3) (3 points)** Consider the following statement. There is an absolute constant $b > 1$ (independent of the particular input instance), so when the local search algorithm terminates, the covering radius of its solution is at most $b$ times the optimal covering radius. Decide whether you think this statement is true or false, and give a proof of either the statement or its negation.

### Solution


**(1)**

设所有点在线上，按坐标排序为 $x_1\le x_2\le\cdots\le x_n$。在线性情形中，最优解可以令每个中心负责一个连续的点段：将中心按从左到右排序后，其 Voronoi 区域本身就是连续区间；若一个分配不是连续的，也可以按点的顺序重新分配而不增大最大半径。对连续段 $x_i,\ldots,x_j$，使最大距离最小的中心是其端点中点，代价为
$$\rho(i,j)=\frac{x_j-x_i}{2}.
$$
因此定义动态规划 $D[t][j]$ 为用 $t$ 个非空连续段覆盖前 $j$ 个点时的最小可能最大半径。初值为 $D[1][j]=\rho(1,j)$，转移为
$$D[t][j]=\min_{t-1\le i<j}\max\bigl(D[t-1][i],\rho(i+1,j)\bigr).
$$答案是 $D[k][n]$，并可记录取得最小值的切分位置以恢复各段中点。该算法用 $O(kn^2)$ 时间和 $O(kn)$ 空间，因而是多项式时间。

**(2)**

终止性需要注意中心不必是输入点，不能只用“中心是有限个输入点”来论证。固定一个确定的并列归属规则。每个非空簇是输入点集的某个子集，其最小包围圆的圆心在平面中唯一；空簇的中心按算法保持不变。因此迭代过程中每个中心只可能取初始中心或某个输入点子集的最小包围圆圆心，候选中心总数有限，带标签的中心元组及其分配也只有有限种。每次继续迭代都严格降低覆盖半径，所以同一状态不可能再次出现；有限状态下算法必然停止。

**(3)**

题目 (3) 的统一常数近似保证是假的。取 $L>0$、$0<\varepsilon\ll L$、$k=3$，四个站点为
$$A=(-L,0),\quad B=(L,0),\quad C=(0,2L),\quad D=(0,2L+\varepsilon).
$$初始中心选为 $A,C,D$。由于 $\sqrt5L>2L$，点 $B$ 更靠近 $A$ 而不是 $C$ 或 $D$，所以第一次分配为 $\{A,B\},\{C\},\{D\}$。重定位后中心为 $(0,0),C,D$，半径为 $L$；此时 $A,B$ 到 $(0,0)$ 的距离为 $L$，到 $C,D$ 的距离均大于 $L$，而 $C,D$ 仍分别归自己的中心，故分配和中心均稳定，算法停止。另一方面，中心取 $A,B,(0,2L+\varepsilon/2)$ 时，最大半径为 $\varepsilon/2$，所以最优半径至多为 $\varepsilon/2$。终止解与最优解的比值至少为 $2L/\varepsilon$，令 $\varepsilon/L\to0$ 即无任何绝对常数上界。

## [ALG24F-2]

### Problem

**Problem 2. (5 points)**

Consider a set of mobile computing clients in a certain town that each need to be connected to one of several possible base stations. The position of each of these clients and base stations is specified by its $(x, y)$ coordinates in the plane.

For each client, we wish to connect it to exactly one of the base stations. Our choice of connections is constrained by the following ways:
- There is a range parameter $r$: a client can only be connected to a base station that is within distance $r$;
- There is also a load parameter $L$: no more than $L$ clients can be connected to any single base station.

Design a polynomial-time algorithm to decide whether every client can be connected simultaneously to a base station, subject to the range and load conditions above.

### Solution


把客户端和基站看成二分图的两侧。若客户端 $u$ 到基站 $v$ 的欧氏距离不超过 $r$，就在二分图中加入边 $(u,v)$；这条边表示该连接满足范围限制。每个客户端必须被使用一次，每个基站最多接收 $L$ 个客户端，因此这是一个带容量的二分图匹配问题。

构造有向网络：源点 $s$ 到每个客户端的边容量为 $1$，每条可行的客户端--基站边方向从客户端指向基站且容量为 $1$，每个基站到汇点 $t$ 的边容量为 $L$。计算最大流并检查其值是否等于客户端总数。最大流的容量都是整数，所以存在整数最大流；值为客户端总数时，每条 $s$ 到客户端的边都饱和，整数性又保证每个客户端恰好沿一条可行边发送一个单位流。反之，任意合法连接都能直接转换为同值流。距离超过 $r$ 的边不加入；若某客户端没有邻接基站，网络自然不可能有满流。

设客户端数为 $m$、基站数为 $q$。建图需要检查至多 $mq$ 个距离并加入 $O(mq+m+q)$ 条边；随后在该网络上运行任意多项式时间最大流算法即可。

## [ALG24F-3]

### Problem

**Problem 3. (5 points)**

We are given a tree with $n$ nodes, where each node has a positive integer value and each edge has a positive length. The score for a path between two nodes $u$ and $v$ is defined as the sum of the values of all nodes along the simple path from $u$ to $v$, minus the total length of the edges on this path. Design an $O(n)$-time algorithm to find two distinct nodes $u$ and $v$ such that the score of the path between them is maximized.

### Solution


任选一个根 $r$，并从下到上处理树。令 $a_v$ 是节点 $v$ 的值，定义

$$\operatorname{down}[v]=\max_{x\text{ 在 }v\text{ 的子树中}}\{\text{从 }v\text{ 到 }x\text{ 的路径得分}\}.
$$
对每个子节点 $u$，先计算不包含 $v$ 的边长代价后的最佳子树臂贡献

$$g(v,u)=\operatorname{down}[u]-\ell(v,u).
$$
于是从 $v$ 出发的最佳向下路径可以停在 $v$，或经过贡献最大的子节点，故

$$\operatorname{down}[v]=a_v+\max\left(0,\max_{u\text{ 是 }v\text{ 的子节点}}g(v,u)\right).
$$
在处理 $v$ 时，找出所有 $g(v,u)$ 中最大的两个值 $g_1,g_2$（可以为负数）。若只有一个子节点臂，路径 $v$ 到该臂的最佳端点得分是 $a_v+g_1$；若有两个不同子树臂，经过 $v$ 连接两端点的得分是 $a_v+g_1+g_2$。只保留正贡献会漏掉“所有边都很长、但题目仍要求两个不同端点”的情形，因此全局答案更新时保留负贡献；同时路径至少包含一条边，保证端点不同。每个节点只需扫描其子节点并维护两个最大值。

## [ALG24F-4]

### Problem

**Problem 4. (5 points)**

We are given a simple undirected graph $G = (V, E)$. We wish to find a permutation $(v_1, v_2, \ldots, v_n)$ of all vertices in $V$ such that
$$|E\cap\{v_1v_2, v_2v_3, \ldots, v_{n-1}v_n, v_nv_1\}|
$$is as large as possible.

**(1) (2 points)** Formulate the decision version of this problem and prove that it is NP-Complete.

**(2) (3 points)** Design a polynomial-time approximation algorithm for this problem with constant approximation ratio.

### Solution


**(1)**

决策版给定图 $G$ 和整数 $K$，询问是否存在一个顶点排列，使循环中属于 $E$ 的相邻边至少有 $K$ 条。给定排列后逐条检查相邻顶点即可在多项式时间内验证；从 Hamiltonian Cycle 直接取阈值 $K=n$ 可得 NP-hard（限制在 $n\ge3$ 的图）。

**(2)**

近似时先求一般无向图中的最大基数匹配 $M$。把每条匹配边的两个端点固定成一个长度为二的连续 block，把未匹配顶点作为 singleton，再任意排列这些 block 并把它们首尾相接成循环排列。每个匹配边在自己的 block 内必然被计分，所以输出值至少为 $|M|$。

设最优排列的计分边集合为 $F$，其子图是某个 $n$-圈的子图，最大度不超过 $2$。若 $F$ 不是整圈，删去的圈边会把它分成若干路径；一个有 $q$ 条边的路径有至少 $q/2$ 条边的匹配。若 $F$ 是整圈，则其最大匹配大小为 $\lfloor n/2\rfloor=\lfloor|F|/2\rfloor$。因此一般只能严格得到 $|M|\ge\lfloor\mathrm{OPT}/2\rfloor$，奇数整圈时不能直接写成 $\mathrm{OPT}/2$。当 $\mathrm{OPT}\ge2$ 时，$\lfloor\mathrm{OPT}/2\rfloor\ge\mathrm{OPT}/3$；$\mathrm{OPT}=1$ 时图中有边而 $|M|\ge1$，$\mathrm{OPT}=0$ 时算法也输出零。因此该构造保证 $\text{output}\ge\mathrm{OPT}/3$，即常数因子 $3$ 的最大化近似。

## [ALG24F-5]

### Problem

**Problem 5. (5 points)**

We are given a simple undirected graph $G = (V, E)$, where $|V| = n$. Bob wishes to approximate $|E|$ without reading the whole input. In particular, Bob designs the following algorithm to approximate $|E|$: first, Bob samples $k$ ($k \ge 2$) i.i.d. vertices $u_1, u_2, \ldots, u_k$ uniformly from $V$. Then, Bob computes
$$S := \|\{(i, j): 1 \le i < j \le k, u_iu_j \in E\}\|
$$
**(1) (2.5 points)** Find the formula for $\mathbb{E}[S]$. (For a fixed $G$.) The answer should be in the form of $c_{n,k} \cdot |E|$, where $c_{n,k}$ depends only on $n, k$.

**(2) (2.5 points)** Show that $S/c_{n,k}$ gives a good approximation of $|E|$. Specifically, prove that for $\epsilon \in (0, 1)$,
$$\Pr[|S/c_{n,k} - |E|| \le \epsilon\cdot|E|] \ge 1 - O(k)\cdot\exp\left(-\Omega\left(\epsilon^2\cdot\frac{k|E|}{n^2}\right)\right).
$$
### Solution


**(1)**

记 $m=|E|$，并注意题目中的 $u_1,\ldots,u_k$ 是有放回、相互独立的均匀抽样。对任意 $i<j$，由于图是简单无向图，

$$\Pr[u_i u_j\in E]=\frac{2m}{n^2}=:p.
$$
线性期望不要求不同 pair 的指标独立，因此

$$\mathbb E[S]=\binom{k}{2}p=\frac{k(k-1)}{n^2}m,
\qquad c_{n,k}=\frac{k(k-1)}{n^2}.
$$
**(2)**

为了处理共享顶点造成的依赖，把索引完全图 $K_k$ 的边分解成互不相交的匹配：$k$ 为偶数时用 $q=k-1$ 个大小 $d=k/2$ 的完美匹配，$k$ 为奇数时用 $q=k$ 个大小 $d=(k-1)/2$ 的匹配（圆桌轮转构造即可）。对第 $t$ 个匹配令 $S_t$ 为其中指标对应的边指标之和。一个匹配中的所有 pair 使用互不相同的 $u_i$，所以 $S_t\sim\mathrm{Bin}(d,p)$，尽管不同 $S_t$ 之间仍可能相关。且

$$S=\sum_{t=1}^{q}S_t,
\qquad \mu_t=\mathbb E[S_t]=dp,
\qquad \mathbb E[S]=q\mu_t.
$$
若总和高于 $(1+\epsilon)\mathbb E[S]$，至少一个 $S_t$ 高于 $(1+\epsilon)\mu_t$；低于 $(1-\epsilon)\mathbb E[S]$ 时同理。对每个块使用二项分布的 Chernoff 界，再对 $q\le k$ 个块作 union bound。因为 $d\ge k/3$（$k\ge2$），有 $\mu_t=dp=\Omega(km/n^2)$，从而得到题目要求的尾界。这里没有把共享样本的 pair 指标误当成独立变量。

若 $m=0$，则 $S=0$ 恒成立；以下尾界论证只需考虑 $m>0$。估计量为 $\widehat m=S/c_{n,k}$，需要 $k\ge2$ 使 $c_{n,k}>0$；有放回抽样允许 $k>n$。

## [ALG24F-6]

### Problem

**Problem 6. (5 points)**

We are given $n$ lines in the Euclidean plane. We assume no lines are vertical and no three lines pass the same point. We say a line is uppermost at some $x$-coordinate $x_0$ if its $y$-coordinate at $x_0$ is larger than the $y$-coordinates of all other lines at $x_0$. We say a line is visible if it is uppermost at some $x$-coordinate -- intuitively, some portion of the line can be seen if you look down from $y = \infty$. Give an algorithm that returns all visible lines in $O(n\log n)$ time.

### Solution


每条非竖直直线写成 $y=ax+b$，按斜率 $a$ 非降排序。同一斜率的直线永不相交，只有截距最大的那条可能可见，其余直线直接删除（保留原始线标识）。

按斜率递增扫描剩余直线，维护上包络栈 $L_1,\ldots,L_s$，以及每条栈线开始成为上包络的横坐标 $x_1=-\infty<x_2<\cdots<x_s$。新线 $g$ 的斜率严格大于栈顶 $h$，两者交点为

$$x(h,g)=\frac{b_h-b_g}{a_g-a_h}.
$$
若 $x(h,g)\le x_s$，则从 $x_s$ 开始原本由 $h$ 提供上包络，但在该点之后斜率更大的 $g$ 已不低于 $h$；在 $x_s$ 之前 $h$ 又被更早的栈线遮住，所以 $h$ 永远不可见，弹出并继续比较新的栈顶。若交点严格在 $x_s$ 右侧，则把 $g$ 入栈并令其开始坐标为该交点。无三线共点保证不会出现相邻生效区间端点相等；首尾线的生效区间分别延伸到 $-\infty$ 和 $+\infty$。扫描结束后，栈中恰是全部可见直线。

## [ALG24F-7]

### Problem

**Problem 7. (5 points)**

Design a polynomial-time algorithm for the following version of subset sum: we are given a positive integer $n$ and $n$ integers $a_1, a_2, \ldots, a_n$, where each $a_i$ is given in the form of $q_i \cdot 2^{b_i}$. Here $q_i \in \{-n, -n + 1, \ldots, n\}$ and $b_i \in \{0,1,\ldots,n\}$. Our goal is to decide whether there is a non-empty subset $I \subseteq [n]$ such that $\sum_{i \in I} a_i = 0$.

### Solution


按指数把项分组：$Q_t=\{q_i:b_i=t\}$，其中 $0\le t\le n$。设从第 $t$ 组选择的系数和为 $s_t$，目标等价于

$$\sum_{t=0}^{n}s_t2^t=0.
$$
从低位向高位处理整数进位。令 $c_0=0$，并要求每一层满足

$$c_t+s_t=2c_{t+1}.
$$
处理完所有组后，原和等于 $2^{n+1}c_{n+1}$，所以最终要求 $c_{n+1}=0$。对每个 $Q_t$ 用 0/1 子集和 DP 计算所有可达的 $s_t$，同时记录该组是否选过至少一个元素；这样可以正确处理负的 $q_i$ 以及 $q_i=0$。

令 $B=n^2$。每组所有系数绝对值之和至多 $B$，因此任意可达的 $s_t$ 满足 $|s_t|\le B$。由 $c_0=0$ 及递推式，若 $|c_t|\le B$，则

$$|c_{t+1}|\le\frac{|c_t|+|s_t|}{2}\le B,
$$
故只需保留 $[-B,B]$ 内的 carry。主 DP 的状态是 $(c,used)$，其中 $used$ 表示此前各组是否已经选择过元素；每次用该组的 $(s,groupUsed)$ 转移到 $((c+s)/2,used\lor groupUsed)$，只接受 $c+s$ 为偶数。最终状态 $(0,\mathrm{true})$ 当且仅当存在非空零和子集。

## [ALG24F-8]

### Problem

**Problem 8. (5 points)**

Given a permutation $P$ of $\{1,2,\ldots,n\}$. We say $P_i$ is a right-to-left maxima iff $P_i > P_j$ for all $j > i$. Now, suppose $P$ is a random permutation (chosen from all $n!$ permutation uniformly at random). Try to figure out the expectation of the number of right-to-left maxima of $P$. (It is enough to find out the right asymptotic order, i.e., in $\Theta()$ notation).
Here is an example. If $n = 9$ and $P = \{591826473\}$, the number of right-to-left maxima is 4. (They are $\{9873\}$.)

### Solution


令 $I_i$ 表示位置 $i$ 是 right-to-left maximum，令 $R=\sum_{i=1}^n I_i$。后缀 $P_i,\ldots,P_n$ 的相对次序在随机排列中均匀；因此该后缀的最大元素等可能出现在其 $n-i+1$ 个位置中的任意一个。位置 $i$ 是最大值恰好等价于最大元素落在后缀首位，所以

$$\Pr[I_i=1]=\frac{1}{n-i+1}.
$$
直接使用线性期望（不需要各个 $I_i$ 独立）得到

$$\mathbb E[R]=\sum_{i=1}^n\frac{1}{n-i+1}=\sum_{r=1}^n\frac1r=H_n
=\ln n+\gamma+O(1/n)=\Theta(\log n).
$$
最后一个元素总是 right-to-left maximum；当 $n=1$ 时答案为 $H_1=1$。调和数求和可在线性时间内计算（或用其渐近式直接给出阶数）。

## [ALG24F-9]

### Problem

**Problem 9. (5 points)**

Consider the vertex cover problem: we are given an undirected graph $G(V, E)$. A vertex cover is a subset $S$ of vertices such that all edges are covered by $S$ (i.e., for every $(u, v) \in E$, either $u \in S$ or $v \in S$). We would like to find a vertex cover of size as small as possible.

Now, we suppose the graph $G$ is $k$-colorable (i.e., each vertex can be colored by a color from $[k]$ such that any two adjacent vertices are colored differently). Suppose such a $k$-coloring of the graph $G$ is provided to you as well. Design a polynomial-time approximation algorithm that can achieve an approximation factor of $2 - 2/k$.

Note that for bipartite graphs, we have $k = 2$, and the algorithm can find the optimal answer.

Hint: use the LP approach. First write down the LP relaxation for vertex cover, and show that the optimal fractional solution $\{x_i\}$ for the LP relaxation is half-integral, i.e., $x_i \in \{0, 1/2, 1\}$ for each $i$. Then, use the half-integrality to derive an approximation algorithm for vertex cover. If you do not know how to prove half-integrality, you can use it directly and you may get partial credit if other steps are correct.

### Solution


先解 vertex cover 的线性规划松弛

$$\min\sum_{v\in V}x_v
\quad\text{s.t.}\quad x_u+x_v\ge1\ ((u,v)\in E),\qquad x_v\ge0.
$$
取一个最优极点解。由 vertex-cover LP 的标准半整数性定理（对分数变量的紧约束子图作交替路径扰动；不能扰动的连通分量是奇环并迫使所有值为 $1/2$），可假设 $x_v\in\{0,1/2,1\}$。记 $V_1=\{x_v=1\}$、$V_h=\{x_v=1/2\}$、$V_0=\{x_v=0\}$。紧约束说明 $V_0$ 的每个邻点都在 $V_1$，所以只需处理 $V_h$ 内的边。

把给定的 $k$-着色限制在 $G[V_h]$，取其中最大的颜色类 $C$，并输出

$$S=V_1\cup(V_h\mathbin{\backslash} C).
$$
颜色类是独立集，因此删除 $C$ 后 $V_h$ 内每条边仍有另一端在 $S$；其余边由 $V_1$ 覆盖。又 $|C|\ge|V_h|/k$，而 LP 值为 $|V_1|+|V_h|/2$，故

$$|S|\le |V_1|+(1-1/k)|V_h|
\le(2-2/k)\left(|V_1|+\frac{|V_h|}{2}\right)
\le(2-2/k)\,\mathrm{OPT}.
$$
若 $k=1$，给定合法着色的简单图必无边，直接返回空集；空图对任意 $k$ 也直接得到空覆盖。$k=2$ 时因子为 $1$，所以得到最优 vertex cover。

## [ALG24F-10]

### Problem

**Problem 10. (5 points)**

We are given $n$ points $A_1, A_2, \ldots, A_n \in \mathbb{R}^2$. Our goal is to find a set of pairwise disjoint unit disks, where each disk should be centered at some point $A_i$, that cover as many points as possible. Design a polynomial-time approximation algorithm for the problem. You will get full credit if you can get a PTAS (polynomial-time approximation scheme), and partial credit for a constant approximation factor.

### Solution


把每个输入点既看作一个候选圆心，也看作一个需要计数的点（重合点按输入下标分别计数）。记 $B(i)=\{j:\|A_i-A_j\|\le1\}$。对于闭单位圆盘，两个圆盘不相交当且仅当圆心距离大于 $2$，因此构造冲突图 $H$：$i,j$ 在 $\|A_i-A_j\|\le2$ 时相邻；可行圆心集合就是 $H$ 的独立集。目标函数是所选圆心的 $B(i)$ 的并集大小，不能简单当作独立集权重相加。

采用按当前未覆盖点数的贪心。维护未覆盖下标集合 $U$ 和未删除圆心集合 $A$；每轮选取使 $|B(i)\cap U|$ 最大的 $i\in A$，加入答案，删除 $B(i)$ 中的点，并从 $A$ 删除所有与 $i$ 距离小于等于 $2$ 的圆心。若最大增益为零则停止。

收费所需的几何事实是：固定一个选中的圆心 $i$，最优解的圆心两两距离大于 $2$，而被本轮删除的最优圆心都在以 $A_i$ 为中心的闭半径 $2$ 圆盘内，所以至多有 $5$ 个。若其中包含与 $A_i$ 同坐标的圆心，则严格距离条件迫使它是唯一的一个。否则所有圆心到 $A_i$ 的半径都在 $(0,2]$；按极角排序后，任意相邻两点的角间隔必须大于 $\pi/3$，因为角间隔不超过 $\pi/3$ 时由余弦定理可得两点距离不超过 $2$（等号也与最优解的严格距离条件冲突）。总角度为 $2\pi$，故点数至多为 $5$。

设第 $t$ 轮的贪心增益为 $g_t$。把最优覆盖的每个点固定分配给一个覆盖它的最优圆心：若该点第一次被贪心覆盖，就向该轮收费，每轮这类点不超过 $g_t$；若算法结束时它仍未被覆盖，则其最优圆心不可能仍在活动集合中（否则该圆心增益至少为 $1$），必在某轮被删除。删除时该点仍未覆盖，且该最优圆心当时的未覆盖邻域大小不超过贪心最大增益 $g_t$；每轮最多有 $5$ 个这样的最优圆心。因此最优覆盖数至多为 $\sum_t(1+5)g_t=6\,\mathrm{ALG}$，得到常数因子 $6$。

## [ALG25M-1]

### Problem

Exam-wide information: The exam is the 2025 Fall Midterm, held on 2025.11.10 from 9:50 to 12:20. A single A4 cheatsheet is accepted. The total score is 30 points.

**Problem 1 (3 pts)**

Compare the magnitudes of the following asymptotic bounds:

$$\sqrt{n}^{\log(n)},\quad 2^{2^{\log^{*}(n)}},\quad \binom{n}{\log\log(n)},\quad n^{\log\log(n)},\quad 2^{(\log\log(n))^2}
$$
where **log\* n** denotes the number of times the logarithm function must be applied to **n** to reduce it to a constant.

### Solution


以下把所有 `log` 的底固定为大于 $1$ 的常数，并在需要时把非整数的 $\log\log n$ 解释为取整；这不会改变增长阶。记

$$L=\log n,\qquad \ell=\log\log n,\qquad h=\log^* n.
$$
先看各项的对数。第一项为

$$(\sqrt n)^{\log n}=2^{\Theta(L^2)}.
$$
第五项为 $2^{\ell^2}$，而第四项为 $n^\ell=2^{L\ell}$。令 $k=\lfloor\ell\rfloor$，由 Stirling 公式

$$\log\binom nk=kL-\log(k!)+O(k^2/n)
=L\ell-\ell\log\ell+O(\ell+L),
$$
所以组合数严格小于 $n^\ell$，但其对数仍远大于 $\ell^2$。

严格地，令 $k=\lfloor\ell\rfloor$，则

$$\frac{\binom nk}{n^\ell}
\le \frac{n^k}{k!\,n^\ell}
=\frac{n^{k-\ell}}{k!}
\le \frac1{k!}\longrightarrow0.
$$
另一方面，$\binom nk\ge(n/k)^k$，故

$$\log\binom nk\ge k(L-\log k)=\Theta(L\ell)\gg\ell^2.
$$
因此 $2^{\ell^2}=o\!\left(\binom n\ell\right)=o(n^\ell)$。

第二项需要谨慎处理。迭代对数的定义对应高度为 $h+O(1)$ 的二进制指数塔；因此 $2^h=o(\ell^2)$，同时 $2^h=o(L)$。于是

$$2^{2^{\log^* n}}=2^{2^h}=n^{o(1)},
$$
它低于第五项，也不是通常意义上与某个固定 $n^c$ 同阶的多项式（虽然当然满足 $n^{O(1)}$ 的宽松上界）。综合得到严格排序

$$2^{2^{\log^* n}}
=o\!\left(2^{(\log\log n)^2}\right)
=o\!\left(\binom n{\log\log n}\right)
=o\!\left(n^{\log\log n}\right)
=o\!\left((\sqrt n)^{\log n}\right).
$$
改变 `log` 的固定底数只会改变常数因子或低阶项；`log^*` 在不同标准底数下相差至多常数，以上小 $o$ 排序不变。

## [ALG25M-2]

### Problem

**Problem 2 (4 pts)**

1. (2 pts) Use a priority queue to provide the pseudocode of the Dijkstra's algorithm. You may assume that the priority queue has already been implemented for you, but you need to specify the exact names of the operations used on the priority queue.

2. (2 pts) Give a counterexample showing that Dijkstra's algorithm cannot correctly compute the shortest paths in a graph that has negative edge weights but no negative-weight cycles.

### Solution


**(1)**

第一问使用带键句柄的最小优先队列。初始化 $\operatorname{dist}[s]=0$，其余距离为 $+\infty$，然后把所有顶点插入队列；每次 `ExtractMin` 取出当前最小暂定距离的顶点，并对其出边执行松弛。若松弛成功，用 `DecreaseKey` 更新该顶点的键并记录前驱。非负边权保证一个顶点出队后其距离已经是最终最短距离：若更短路径从未出队区域进入该顶点，则该路径的第一个未出队顶点在其前驱出队时已被松弛，不会有比当前最小键更大的暂定值。

使用二叉堆时，$|V|$ 次 `ExtractMin` 和至多 $|E|$ 次 `DecreaseKey` 给出 $O((|V|+|E|)\log |V|)$ 时间，空间为 $O(|V|+|E|)$。

**(2)**

第二问要使目标顶点在负边的起点之前出队。题面中若取 $s\to u=2,s\to v=5,u\to v=-4$，算法会先取出 $u$ 并正确更新 $v$，所以这组数值本身不是反例。正确反例取 $s\to u=2,s\to v=1,u\to v=-4$：图是 DAG，因而无任何负环；算法先永久确定 $v$ 的距离为 $1$，随后从 $u$ 发现路径长度 $-2$，但已出队的 $v$ 不再被重新处理，结果错误。

## [ALG25M-3]

### Problem

**Problem 3 (3 pts)**

Consider the Supplier Problem: Given a graph $G=(V,E)$, with a weight on each edge and the weight satisfies the triangular inequality (which makes the weight a metric space). where $V$ is partitioned into two parts $C$(Customers) and $S$(Suppliers). The goal is to find $k$(fixed) points in $S$, called $s_1,\dots,s_k$ ,to minimize

$$T=\max_{c\in C} \min_{1\le i \le k} \text{dist}(s_i,c).
$$
Show that it is NP-Complete to give a $(3-\epsilon)$-approximation algorithm.

### Solution


这里的“$k$ (fixed)”理解为必须恰好选择 $k$ 个供应商，$k$ 是输入实例的一部分；若 $k$ 是事先固定的常数，则 Dominating Set 的该参数版本并不能直接给出 NP-hard 性。由 Dominating Set 归约。给定图 $G=(V,E)$ 和整数 $k$，为每个 $v\in V$ 建一个供应商副本 $s_v$ 和一个客户副本 $c_v$。定义距离：同一侧的两个不同副本距离为 $2$；跨侧的 $s_u,c_v$ 若 $u=v$ 或 $uv\in E$，距离为 $1$，否则为 $3$。

该距离确实是 metric：对同侧端点，任意中间点给出的两段距离之和至少 $2$；对异侧端点，任意中间点必与其中一个端点同侧，因而两段距离之和至少 $2+1=3$，覆盖端点距离为 $1$ 或 $3$ 的情形。显然对称、非负且只有同一点距离为 $0$。

选择供应商 $\{s_u:u\in D\}$ 的半径为 $1$ 当且仅当 $D$ 是 $G$ 的 dominating set：客户 $c_v$ 距离某个所选供应商为 $1$ 恰好表示 $v$ 自己或某个邻点在 $D$ 中。若不存在大小至多/恰好 $k$ 的 dominating set，则任何恰好 $k$ 个供应商的解都有某个客户距离全部所选供应商为 $3$，故最优半径为 $3$；若存在，则最优半径为 $1$。

因此任意固定 $\epsilon\in(0,1)$ 的 $(3-\epsilon)$-近似算法都能区分这两个情况：在 YES 实例中其输出半径不超过 $3-\epsilon<3$，而构造中的半径只能是 $1$ 或 $3$，所以输出为 $1$；在 NO 实例中所有解半径均为 $3$。计算输出半径即可决定 Dominating Set，故除非 $\mathrm{P}=\mathrm{NP}$，不存在这样的多项式时间近似算法。

## [ALG25M-4]

### Problem

**Problem 4 (3 pts)**

There are $n$ empty bins. An **operation** means randomly put a ball to a bin, and if this bin already has at least one ball, we take the ball out and throw again. (We throw at most 2 times, not recursively do that). Calculate the expectation number of operations needed to make all bins non-empty. Give your answer in simplest form, or give the asymptotic order of it.

### Solution


设当前有 $r$ 个空箱。一次 operation 的第一次投掷命中空箱的概率为 $r/n$；若第一次命中已有球的箱子，才进行第二次独立投掷，第二次命中空箱的概率仍为 $r/n$。因此该 operation 至少填满一个新箱的概率为

$$p_r=\frac rn+\left(1-\frac rn\right)\frac rn
=1-\left(1-\frac rn\right)^2
=\frac{r(2n-r)}{n^2}.
$$
每次成功后空箱数恰减一；在状态 $r$ 停留的 operation 数是参数为 $p_r$ 的几何随机变量，期望为 $1/p_r$。由全期望（或逐状态相加）

$$\mathbb E[T]=\sum_{r=1}^n\frac{n^2}{r(2n-r)}.
$$
部分分式

$$\frac1{r(2n-r)}=\frac1{2n}\left(\frac1r+\frac1{2n-r}\right)
$$
给出闭式

$$\mathbb E[T]=\frac n2\left(H_n+H_{2n-1}-H_{n-1}\right)
=\frac n2H_{2n-1}+\frac12.
$$
因为 $H_{2n-1}=\ln n+O(1)$，答案为 $\Theta(n\log n)$；最后一个空箱的单状态期望为 $1/p_1=n^2/(2n-1)=\Theta(n)$，正是调和增长的尾部来源。第二次投掷只执行一次，不会在第二次仍命中满箱时递归重投。

## [ALG25M-5]

### Problem

**Problem 5 (3 pts)**

There are 10 sorted arrays and their length are all $n$, give a algorithm that runs in time $O(\log(n))$ to find the $k$th largest number in these arrays.

### Solution


把十个数组的元素看成一个含重复值的 multiset。第 $k$ 大等价于第

$$K=10n-k+1
$$
小。维护每个数组的当前起点和剩余排名 $r$（初始 $r=K$）。当 $r\ge10$ 时取 $q=\lfloor r/10\rfloor$，在当前长度至少为 $q$ 的数组中找第 $q$ 个元素最小的数组 $j$，删除该数组的前 $q$ 个元素，并令 $r\leftarrow r-q$。若 $x$ 是这个第 $q$ 个元素，则其它每个数组要么长度小于 $q$、至多有 $q-1$ 个元素，要么其第 $q$ 个元素不小于 $x$、至多有 $q-1$ 个元素严格小于 $x$；故总共至多 $10(q-1)<r$ 个元素严格小于 $x$，旧目标值 $y$ 不小于 $x$。删除后，数组 $j$ 不再有小于 $x$ 的元素，其余九个数组至多各有 $q-1$ 个小于 $x$ 的元素，而 $r-q\ge9q$，所以新的第 $r-q$ 小值不小于 $x$。若 $x<y$，删除的 $q$ 个元素全都严格小于 $y$，故删除后严格小于 $y$ 的元素数至多为 $r-q-1$；若 $x=y$，上面的 $9(q-1)<r-q$ 直接给出同样结论。另一方面，旧 multiset 至少有 $r$ 个元素不大于 $y$，删除的元素也不大于 $y$，所以删除后至少有 $r-q$ 个元素不大于 $y$。因此新目标值仍恰为 $y$。

每轮只需读取十个第 $q$ 项并比较，且 $q\ge r/20$（$r\ge10$），所以 $r$ 按固定比例下降，轮数为 $O(\log n)$。当 $r<10$ 时，每个数组只需取当前前 $r$ 项（更后面的元素不可能进入全体前 $r$ 名），在至多 $10r=O(1)$ 个元素中直接选第 $r$ 小。重复值按出现次数计数；$k=1$ 和 $k=10n$ 自动覆盖最大值和最小值。

## [ALG25M-6]

### Problem

**Problem 6 (4 pts)**

Consider a complete binary tree $T$ with $n$ leaves.
We define a tree metric on these $n$ leaves as follows:
For every node $v$ in $T$, associate a value $L(v) \ge 0$. And if the node $v$ is not a leaf node, then $L(v)>0$.
Furthermore, whenever node $u$ is the parent of node $v$, we require $L(v) \ge L(u)$.

For any two leaves $x, y$, define the tree metric: $d_T(x, y) = L(\mathrm{LCA}(x, y))$, where $\mathrm{LCA}(x,y)$ denotes the lowest common ancestor of $x$ and $y$.

1. (1 pt) Prove that $d_T$ is indeed a metric.

2. (3 pts) A tree metric $d_T$ is called **consistent** if for all $x, y$,

   $$   d_T(x, y) \le d(x, y).
   $$
   A tree metric is **maximal** if for every other tree metric $d_T',

   $$   d_T(x, y) \ge d_T'(x, y).
   $$
   Give a polynomial-time algorithm to compute such a tree metric (distance-preserving construction).

All symbols refer to complete binary tree structures and all tree metrics $L$ defined on this structure that satisfy the maximal property.

### Solution


**(1)**

题面按字面给出的单调方向存在问题：若子节点的 $L$ 允许大于父节点，$d_T(x,y)=L(\operatorname{LCA}(x,y))$ 不一定满足三角不等式。取一个完美四叶二叉树：根值为 $1$；左内部节点值为 $100$，其两片叶 $a,b$ 的值均为 $100$；右内部节点值为 $1$，其两片叶 $c,d$ 的值均为 $1$。这些标签满足子节点值不小于父节点值，但 $d_T(a,b)=100$、$d_T(a,c)=d_T(b,c)=1$，所以 $100\nleq1+1$。对角线必须另行定义为 $d_T(x,x)=0$；叶标签只用于满足题面的标签约束，不参与不同叶之间的 LCA 距离。

标准的 ultrametric 修正版应为沿根向下不增，即 $L(\text{child})\le L(\text{parent})$。在此修正下，对任意三叶，三者的最小连接子树有一个分叉节点 $v$；其中两对叶子的 LCA 等于 $v$，第三对的 LCA 是 $v$ 的后代。因此三个距离中有两个等于 $L(v)$，另一个不超过 $L(v)$，从而满足更强的 ultrametric 三角不等式。

在给定原 metric $d$ 下，设内部节点

$$U(v)=\min\{d(x,y):x\text{ 在 }v\text{ 的左子树},\ y\text{ 在 }v\text{ 的右子树}\}.
$$
对修正版单调方向，设

$$L(v)=\min\{U(u):u\text{ 在根到 }v\text{ 的内部节点路径上}\},
$$
叶子 $L=0$。这样 $L$ 沿根向下不增，且 $L(v)\le U(v)\le d(x,y)$（任意 LCA 为 $v$ 的叶对），所以一致。若另一棵一致修正版树为 $L'$，则对 $v$ 的每个祖先 $u$ 都有 $L'(v)\le L'(u)\le U(u)$，并且 $L'(v)\le U(v)$，故 $L'(v)\le L(v)$；该构造逐节点最大。

**(2)**

若坚持题面原方向 $L(\text{child})\ge L(\text{parent})$，则相同的标签约束的最大解是 $\min$ 子树内各 $U$ 的 descendant-min，但上面的反例说明它一般不是 metric；不能把它称为满足题面 part (1) 的 tree metric。

## [ALG25M-7]

### Problem

**Problem 7 (5 pts)**

1. (2 pts) Given $L$ a set of strings. Define the **concatenation** of $L$ be $s_1\dots s_n(s_i\in L)$(allow $s_i=s_j$). For each two letter $u,v$, there's a $dist(u,v) \ge0 $, and equality holds iff $u=v$. Also, "space" is considered to be a special letter. Define the distance of two strings $U,V$ to be $\sum dist(U_i,V_i)$.

   Given two strings $s$ and $t$, give a polynomial-time algorithm to compute the shortest distance between $s$ and $t$, as well as their corresponding optimal alignment. (Optimal cost and optimal alignment)

2. (3 pts) Given a string $S$, find a poly-time algorithm to minimize the distance of $S^0$ and $L^0$, where $S^0$ is $S$ adding some spaces in arbitrary position, and $L^0$ be a concatenation of $L$.

### Solution


**(1)**

第一问是带空格对齐的标准序列 DP。令 $D[i,j]$ 为 $s$ 前 $i$ 个字符与 $t$ 前 $j$ 个字符的最小对齐代价：最后一列可以匹配两个字符、让 $s_i$ 对齐空格，或让 $t_j$ 对齐空格。边界是前缀全部与空格对齐，回溯转移即可恢复 alignment，时间和空间为 $O(|s||t|)$。

**(2)**

第二问中 $S^0$ 只能在原字符串 $S$ 中插入空格，不能删除或重排原字符；因此直接把每个字典词当作一个普通编辑距离块会错误地允许删除 $S$ 字符。构造有限加权图更直接。边界状态 $B_i$ 表示已经消费 $S$ 的前 $i$ 个原字符并位于词边界；词内状态 $(w,j,i)$ 表示正在输出词 $w$ 的第 $j+1$ 个字符、已消费 $i$ 个原字符。词字符可与插入到 $S$ 的空格对齐，也可与下一个原字符对齐；词完成后回到 $B_i$，从而自然支持任意词序和重复。

从每个 $B_i$ 连接汇点的边结算 $S$ 尚未消费的后缀与补入 $L^0$ 的空格之间的代价。所有边权非负，故在有限图上用 Dijkstra 求最短路并保存前驱。若要求至少使用一个词，给边界和词内状态增加一个常数位的 `used` 标记；若允许空串，直接从 $B_0$ 结束。空词可删除，重复词只造成有限状态中的零/非零环，不会使非负最短路无界。

## [ALG25M-8]

### Problem

**Problem 8 (3 pts)**

Prove that the following decision version is NP-Complete:

$$\text{Given } \min_{x_1, x_2, \dots, x_n \in \{0,1\}} P(x_1, x_2, \dots, x_n),
$$
where $P$ is a multivariate polynomial in $x_1, x_2, \dots, x_n$.

### Solution


原题公式没有给出阈值，也没有说明多项式的编码。自然的判定语言是：输入显式编码的整数系数多项式 $P$ 和整数阈值 $B$，询问是否存在 $x\in\{0,1\}^n$ 使 $P(x)\le B$。以下用 $B=0$ 的非负多项式证明 NP-complete；这也就是常见的“最小值是否为 $0$”特例。若允许任意有负值的 $P$ 且要求判断“最小值恰好等于 $0$”，还需要同时证明不存在更小赋值，原文的复杂度断言并不由此自动属于 NP。

给定 3SAT 公式 $\varphi$，对文字定义其 Boolean 值 $\ell(x)$：正文字 $x_i$ 的值为 $x_i$，负文字 $\neg x_i$ 的值为 $1-x_i$。对每个子句 $C=(\ell_1\vee\ell_2\vee\ell_3)$，加入该子句未满足的指示项

$$q_C=(1-\ell_1)(1-\ell_2)(1-\ell_3),
$$
并令 $P=\sum_Cq_C$。在 Boolean 赋值下每个 $q_C$ 都是 $0$ 或 $1$，且恰当在 $C$ 未满足时为 $1$，所以 $P\ge0$ 且 $P=0$ 当且仅当 $\varphi$ 可满足。每个子句展开后至多八个三次以下单项式，构造大小为多项式。

NP membership 对阈值版直接由赋值作证书：逐项代入显式多项式并与 $B$ 比较，算术位复杂度对输入编码是多项式。于是 3SAT 的多项式归约证明该判定问题 NP-hard，结合 membership 得 NP-complete（至少在 $B=0$、$P\ge0$ 的自然定义下）。

## [ALG25M-9]

### Problem

**Problem 9 (2 pts)**

Let a $d$-dimensional vector $(x_1, x_2, \dots, x_d)$ represent a point $X$.
We say that $X$ contains $Y = (y_1, \dots, y_d)$ if there exists a permutation $\pi$ of $[d]$ such that

$$x_{\pi(i)} \le y_i \quad \text{for all } 1 \le i \le d.
$$
1. (1 pt) Give a polynomial-time algorithm to determine whether $X$ contains $Y$.

2. (1 pt) Given $n$ $d$-dimensional vectors $X_1, X_2, \dots, X_n$, give a polynomial-time algorithm to determine whether there exist distinct indices $i_1, \dots, i_t \in [n]$ such that for every $1 \le j \le t-1$, $X_{i_j}$ contains $X_{i_{j+1}}$. Please express the time complexity of your algorithm using Big-O notation.

### Solution


**(1)**

先将每个向量的坐标按非降序排列，记为 $\widehat X=(x_{(1)},\ldots,x_{(d)})$。存在题面所需的坐标置换，当且仅当

$$x_{(r)}\le y_{(r)}\quad(1\le r\le d).
$$
充分性是按排序后的同序配对。必要性可用计数反证：若 $x_{(r)}>y_{(r)}$，则至少有 $d-r+1$ 个 $X$ 坐标严格大于 $y_{(r)}$，而 $Y$ 中严格大于该值的坐标至多为 $d-r$，不可能完成满足 $x\le y$ 的匹配。

**(2)**

对 $n$ 个向量得到规范化元组后，按元组字典序排序；完全相等的元组再按原始下标排序。若 $i<j$ 且 $\widehat X_i$ 逐坐标不大于 $\widehat X_j$，就在 DAG 中加边 $i\to j$。逐坐标不等关系会推出字典序不降，因此所有可行链都能按该排序方向排列；相等元组的不同下标互相 contains，按下标定向不会损失链长。

在 DAG 上做最长路径 DP：$dp[j]=1+\max\{dp[i]:i<j,\widehat X_i\le\widehat X_j\}$，无前驱时为 $1$。保存 predecessor 可恢复最长链。若题目给定目标长度 $t$，检查 $\max_jdp[j]\ge t$；若只要求非平凡链，检查最大值是否至少 $2$（字面允许 $t=1$ 时答案恒为 YES）。

## [ALG25F-1]

### Problem

Final Exam (100 pts, 3 hrs)

**General Information**

- **Date:** 2026.01.05
- **Time:** 14:30-17:30
- **Format:** Closed-book exam; however, one double-sided A4 page of **handwritten** notes is allowed.

**Problem 1 (10 pts)**

Solve the following recurrence relations:

- $f(n) = 3 f(\frac{n}{2}) + \log n$
- $f(n) = 2 f(n^{\frac{2}{3}}) + n \log n$

### Solution


假设采用通常的取整约定，递推在固定阈值以下给定有限且非负的基例值，且递推中的非齐次项非负。第一式应用 Master theorem：$a=3,b=2$，临界指数为 $p=\log_2 3$，而 $\log n=O(n^{p-\varepsilon})$（任意固定 $0<\varepsilon<p$ 均可），所以

$$f(n)=\Theta\left(n^{\log_2 3}\right).
$$
第二式令 $a=2/3$。展开到第 $j$ 层时，子问题规模为 $n^{a^j}$，该层总的非齐次代价为

$$2^j n^{a^j}\log(n^{a^j})=2^j a^j n^{a^j}\log n.
$$
更简洁地可用归纳支配：若 $f(x)\le Cx\log x$，则

$$2f(n^a)+n\log n\le n\log n\left(1+\frac{4C}{3}n^{-1/3}\right)\le Cn\log n
$$
取一个足够大的固定基例阈值 $N_0\ge19$，并令
$$C\ge\max\left\{2,\max_{m<N_0,\,m\log m>0}\frac{f(m)}{m\log m}\right\};
$$有限个 $m\log m=0$ 的基例另行吸收到常数中。这样对 $n\ge N_0$ 有 $1+\frac{4C}{3}n^{-1/3}\le C$，归纳上界成立。另一方面根层的 $n\log n$ 项直接给出下界。因此

$$f(n)=\Theta(n\log n).
$$
递归深度由 $n^{(2/3)^j}=O(1)$ 决定，为 $O(\log\log n)$；齐次叶子总量为 $2^j=\operatorname{polylog}(n)=o(n\log n)$，与归纳结论一致。

## [ALG25F-2]

### Problem

**Problem 2 (10 pts)**

We’re looking at the price of a given stock over $n$ consecutive days, numbered $i = 1, 2, \dots, n$. For each day $i$, we have a price $p(i)$ per share for the stock on that day. (We’ll assume for simplicity that the price was fixed during each day.) We’d like to know: How should we choose a day $i$ on which to buy the stock and a later day $j > i$ on which to sell it, if we want to maximize the profit per share, $p(j) - p(i)$? (If there is no way to make money during the $n$ days, we should conclude this instead.)

### Solution


这是 stock-trading 的 one-pass algorithm。扫描 sell day $j$ 时，最优 buy day 一定是此前 price 最低的那一天。维护 prefix minimum price 及其日期，并计算当前 price 减去该 minimum 的 candidate profit；再用 global maximum 保存最优 buy/sell pair。必须先用旧的 prefix minimum 计算当天 candidate，再把当天 price 加入 prefix，这样保证 buy day 严格早于 sell day。若最终 maximum profit 不为正，按题意报告没有盈利交易；$n<2$ 时没有合法的 trading pair。

## [ALG25F-3]

### Problem

**Problem 3 (15 pts)**

**(a)** Given an undirected graph $G=(V,E)$ and two distinct vertices $s, t \in V$, find a set of paths $\mathcal{P} = \{P_1, \ldots, P_k\}$ such that:

1. Every $P_i \in \mathcal{P}$ is a path from $s$ to $t$.
2. For any distinct indices $i, j$, the paths $P_i$ and $P_j$ are internally vertex-disjoint.
3. The size of the set, $k = |\mathcal{P}|$, is maximized.

> Source note: The source's wording and subparts here are pending verification; no missing problem statement is reconstructed.

### Solution


**(a)**

这是顶点容量为 $1$ 的 $s$--$t$ 最大流问题。对每个内部顶点 $v\in V\mathbin{\backslash}\{s,t\}$ 拆成 $v_{\mathrm{in}}$ 和 $v_{\mathrm{out}}$，加入容量 $1$ 的边 $v_{\mathrm{in}}\to v_{\mathrm{out}}$。对每条无向边 $\{u,v\}$，加入两个方向、每条容量为 $1$ 的弧；源 $s$ 和汇 $t$ 不设内部容量限制。最大流的整数流分解为路径后，内部拆分边的容量保证不同路径不会共享内部顶点，原图弧的容量保证同一有向弧不会被两条路径重复使用。

所有容量为整数，最大流可取整数。任意整数流可分解为 $s$--$t$ 路径和环，删除环后每个单位流给出一条路径；反向地，任意内部点互不相交的路径集合都能在拆分网络中发送同值流。因此最大流值正好等于所求最大路径数，也可由 max-flow/min-cut（Menger 定理）表述。题面中未能核验的其他子题或图示仍按 source note 标记为待核验，不在此补写。

网络规模为 $O(|V|+|E|)$，运行任意多项式时间最大流算法即可；流分解和输出路径只需多项式额外时间。

## [ALG25F-4]

### Problem

**Problem 4 (5 pts)**

Given a list of $n$ natural numbers $d_1, d_2, \dots, d_n$, show how to decide in polynomial time whether there exists an undirected graph $G = (V, E)$ whose node degrees are precisely the numbers $d_1, d_2, \dots, d_n$. (That is, if $V = \{v_1, v_2, \dots, v_n\}$, then the degree of $v_i$ should be exactly $d_i$.) $G$ should not contain multiple edges between the same pair of nodes, or “loop” edges with both endpoints equal to the same node.

### Solution


先检查每个 $d_i$ 是否满足 $0\le d_i\le n-1$，并检查度数和是否为偶数；否则不可能是简单无向图。将序列按非增序排列为 $d_1\ge\cdots\ge d_n$，应用 Erdős--Gallai 定理：序列可图当且仅当对每个 $k=1,\ldots,n$，

$$\sum_{i=1}^{k}d_i
\le k(k-1)+\sum_{i=k+1}^{n}\min(d_i,k).
$$
排序后计算前缀和，逐个检查这些不等式即可作出判定。定理的右侧表示前 $k$ 个顶点内部最多贡献的边数加上其余顶点最多向这 $k$ 个顶点贡献的边数；Erdős--Gallai 定理保证这些必要条件同时也是充分条件，因此得到简单图存在性。

若需要显式构造图，可在通过判定后使用 Havel--Hakimi：反复取当前剩余度数最大的顶点，将它连接到剩余度数最大的 $d$ 个不同顶点并将这些度数各减一；若某一步没有足够的正度数顶点则拒绝。Havel--Hakimi 定理保证成功当且仅当原序列可图，并且每次只添加不同顶点之间的一条边，不产生环或重边。

## [ALG25F-7]

### Problem

**Problem 7 (15 pts)**

In this problem, we will consider the following simple randomized algorithm for the Vertex Cover Algorithm.

> Figure omitted: the original image is absent from the current workspace, so its content is not reconstructed in this problem statement.

We will be interested in the expected cost of a vertex cover selected by this algorithm.

**(a)** Is this algorithm a $c-$approximation algorithm for the Minimum Weight Vertex Cover Problem for some constant $c$? Prove your answer.

**(b)** Is this algorithm a $c-$approximation algorithm for the Minimum Cardinality Vertex Cover Problem for some constant $c$? Prove your answer.

(*Hint:* For an edge, let $p_e$ denote the probability that edge $e$ is selected as an uncovered edge in this algorithm. Can you express the expected value of the solution in terms of these probabilities? To bound the value of an optimal solution in terms of the $p_e$ probabilities, try to bound the sum of the probabilities for the edges incident to a given vertex $v$, namely, $\sum_{e \text{ incident to } v} p_e$.)

### Solution


**(a)**

题面依赖缺失的 `2025final.png` 算法图示。现有文字没有给出每轮如何选择 uncovered edge、选边后加入哪个端点（一个还是两个）、顶点是否去重、权重如何参与随机选择，以及算法何时停止。因此 (a) 和 (b) 的常数近似结论都无法唯一判定；不能根据提示臆造随机算法。

可保留以下条件化审查框架。令 $Y_e$ 表示边 $e$ 被算法选为 uncovered edge，$p_e=\Pr(Y_e)$；令 $X_v$ 表示顶点 $v$ 最终进入输出 cover，$q_v=\Pr(X_v=1)$。若顶点权重为 $w_v$，则总有

$$\mathbb E[W]=\sum_{v}w_vq_v.
$$
如果恢复的图示是“每次选中一条边便加入其两个端点，并对最终集合去重”，则只能由并集界得到 $q_v\le\sum_{e\ni v}p_e$，从而

$$\mathbb E[W]\le\sum_{e=uv}p_e(w_u+w_v),
\qquad
\mathbb E[|C|]\le2\sum_ep_e.
$$
若图示是每条选中边只收费一个按规则指定的端点，则还需核对重复端点和端点选择概率，才能把期望写成相应的 edge-charge 总和。要从这些表达式推出常数近似，必须由缺失算法证明一个与最优解相连的界。例如，若对所有顶点都有 $\sum_{e\ni v}p_e\le\lambda w_v$，则任意顶点覆盖 $C^*$ 满足 $\sum_ep_e\le\lambda\sum_{v\in C^*}w_v$；再结合算法自身的 $\mathbb E[W]\le\beta\sum_ep_e$ 才能得到 $\mathbb E[W]\le\beta\lambda\,\mathrm{OPT}_{\mathrm{weight}}$。

**(b)**

无权情形把 $w_v=1$ 代入同一论证，得到的则是相对于 $\mathrm{OPT}_{\mathrm{cardinality}}$ 的界。图示缺失时，$\beta,\lambda$ 是否为常数、输出是否始终为 vertex cover，以及这些不等式是否成立都无法核验。

## [ALG25F-8]

### Problem

**Problem 8 (15 pts)**

There is a coin with a bias $\delta > 0$; that is, it has a probability of $0.5+\delta$ of landing on one side (e.g., heads) versus the other. You need to determine which side is biased.

**(1)** If you know $\delta$, prove you can determine the biased side with success probability $>0.99$ in $O(\delta^{-2})$ tosses. (2 pts)

**(2)** If you don't know $\delta$, prove you can determine the biased side with success probability $>0.99$ in $O(\delta^{-2} \log \log \delta^{-1})$ tosses. *(Hint: Guess $\delta$.)* (3 pts)

### Solution


**(1)**

假设 $0<\delta\le1/2$。若 $\delta$ 已知，投掷奇数次并多数表决；若真实偏向为正面，则样本均值低于 $1/2$ 的概率由 Hoeffding 界控制为 $\exp(-2N\delta^2)$，反面偏向同理，取 $N=\Theta(\delta^{-2})$ 即可使错误概率小于 $0.01$。

**(2)**

若 $\delta$ 未知，使用几何猜测 $\delta_r=2^{-r}$，并取
$$\alpha_r=\frac{6\alpha}{\pi^2(r+1)^2},\qquad
N_r=\left\lceil \frac{2}{\delta_r^2}\log\frac{2}{\alpha_r}\right\rceil.
$$个新样本，记经验正面频率为 $\widehat p_r$；若 $\left|\widehat p_r-1/2\right|\ge\delta_r/2$，立即按其符号输出，否则进入下一阶段。令 $r_*$ 为满足 $\delta_{r_*}\le\delta$ 的最小整数，则 $\delta/2<\delta_{r_*}\le\delta$。定义

$$E_r=\left\{\left|\widehat p_r-p\right|<\delta_r/2\right\},\qquad E=\bigcap_{r\ge1}E_r,
$$
其中 $p$ 是真实正面概率。由 Hoeffding 和 $N_r$ 的取值，$\Pr(E_r^c)\le\alpha_r$，故 union bound 给出 $\Pr(E)\ge1-\sum_r\alpha_r\ge1-\alpha$（例如 $\alpha=0.005$）。在 $E$ 上，任何早于 $r_*$ 的停止若方向错误都会违反对应的 $E_r$；而在阶段 $r_*$，$|p-1/2|=\delta\ge\delta_{r_*}$ 且 $E_{r_*}$ 保证 $|\widehat p_{r_*}-1/2|>\delta_{r_*}/2$，所以必触发并输出正确方向。因此 $E$ 同时保证不误判、且至多运行到 $r_*$，而
$$\sum_{r\le r_*}N_r=O\left(4^{r_*}\log(r_*+1)\right)
=O\left(\delta^{-2}\log\log\delta^{-1}\right).
$$算法几乎必然终止；由上述样本数选择，未触发的尾部概率按 $\exp(-\Omega(4^{r-r_*}))$ 衰减，因此期望投掷数也满足同一阶。若题目把 $O(\cdot)$ 理解为高概率预算，则事件 $E$ 直接给出 $>0.99$ 的预算保证；$E$ 之外继续阶段测试而不输出未经置信度控制的答案。

## [ALG25F-9]

### Problem

**Problem 9 (15 pts)**

There is a set of pages $P = \{1, 2, \ldots, n\}$ that can be broadcast by a server. Assume that time is discrete and there are $T$ time slots. At each time slot, the broadcast server can broadcast exactly one page and all users receive that page. There are several users. Each user $u$ is associated with a page $p_u \in P$ and a time interval $[b_u, e_u]$. User $u$ is satisfied if the server broadcasts page $p_u$ any time during $[b_u, e_u]$.

Design an algorithm to schedule the broadcast server in order to satisfy as many users as possible.
The problem is NP-hard (you do not have to prove it). Design a poly-time approximation algorithm
that can achieve a constant factor approximation ratio.

### Solution


建立时间索引线性规划。令 $x_{p,t}$ 表示时隙 $t$ 广播页面 $p$ 的分数，令 $y_u$ 表示用户 $u$ 被满足的分数：

$$\begin{aligned}
\max\quad &\sum_u y_u\\
\text{s.t.}\quad
&\sum_{p\in P}x_{p,t}\le1 &&(t=1,\ldots,T),\\
&y_u\le\sum_{t=b_u}^{e_u}x_{p_u,t} &&(u\text{ 为用户}),\\
&0\le x_{p,t}\le1,\quad 0\le y_u\le1.
\end{aligned}
$$
任何整数广播日程都给出该 LP 的可行解，所以 LP 最优值是整数最优值的上界。独立地对每个时隙按 $x_{p,t}$ 的概率选择页面 $p$，剩余概率空闲。若题面要求每个时隙恰好广播一个页面，再把空闲时隙填入任意固定页面；这只会额外满足用户，不会降低分析中的收益。

对用户 $u$ 记 $z_u=\sum_{t\in[b_u,e_u]}x_{p_u,t}$。随机日程中该用户未被满足的概率为 $\prod_t(1-x_{p_u,t})\le e^{-z_u}$，故满足概率至少 $1-e^{-z_u}\ge(1-1/e)y_u$：当 $z_u\le1$ 时用 $1-e^{-z}\ge(1-1/e)z\ge(1-1/e)y_u$，当 $z_u\ge1$ 时用 $y_u\le1$。对用户求和，期望满足人数至少为 $(1-1/e)$ 倍 LP 最优值，得到常数近似。可重复抽样取最好方案提高成功概率；也可用条件期望逐时隙选择页面进行确定性去随机化。

LP 有 $O(|P|T+|U|)$ 个变量和 $O(T+|U|)$ 个主要约束，时间展开输入下可在多项式时间求解；每个时隙的随机选择和用户满意度检查也为多项式。

## [ALG25F-10]

### Problem

**Problem 10 (15 pts)**

(Approximate Counting 0-1 KNAPSACK) For the 0-1 KNAPSACK problem, we are given a set of $n$ objects of weight $0 \le a_1 \le a_2 \le \dots \le a_n \le b$, and the capacity $C$. All these numbers are positive integers.

**(1)** We want to count the number $N$ of the subsets $S$ such that $\sum_{i \in S} a_i \le C$. Your algorithm can run in pseudopolynomial time (i.e., $\text{poly}(n, C)$).

**(2)** We would like to uniformly sample one solution from all possible solutions to $\sum_{i \in S} a_i \le C$ (i.e., each subset $S$ is sampled with probability $1/N$). Show how to do this in pseudopolynomial time.

**(3)** We are given a very large set $U$. We can take samples uniformly from $U$. Suppose you want to estimate the cardinality of a subset $T \subset U$. For any element $u \in U$, you can determine whether $u \in T$ or not in $O(1)$ time. Suppose $|U|/|T| = \alpha$. Show that it is possible to estimate the cardinality of a subset $T$ with $\varepsilon$ relative error with probability $1 - \delta$ using $\text{poly}(\alpha, \varepsilon^{-1}, \log \frac{1}{\delta})$ time.

**(4)** Design a $\text{poly}(n, \varepsilon^{-1}, \log \frac{1}{\delta})$ algorithm to approximate the number $N$ with $\varepsilon$ relative error with probability $1 - \delta$.

*(hint: first create a scaled problem as follows: Let $a'_i = \lfloor n^2 a_i / b \rfloor$. Let $N'$ be the number of subset $S$ such that $\sum_{i \in S} a'_i \le n^2$. Show that $N' \le (n + 1)N$. For any solution in the scaled problem, show that we can delete at most 1 element to meet the original constraint.)*

> Source note: The source simultaneously permits $a_1=0$ and says all numbers are positive, and its scaling hint uses $b$ and $n^2$ while the problem gives capacity $C$. These source inconsistencies are retained pending verification; no interpretation is added.

### Solution


**(1)** 令 $F_i(c)$ 为只看物品 $i,\ldots,n$、剩余容量为 $c$ 时的可行子集数。边界 $F_{n+1}(c)=1$，并有
$$F_i(c)=F_{i+1}(c)+\mathbf 1[a_i\le c]F_{i+1}(c-a_i).
$$答案为 $F_1(C)$。零重量物品会正确地把计数翻倍；若 $C=0$ 也可直接运行该递推。时间 $O(nC)$、空间 $O(C)$（或保存整张表用于采样），计数的位长至多为 $n+1$ 位。

**(2)** 先保存后缀表 $F_i(c)$。处于状态 $(i,c)$ 时，不选物品 $i$ 的可行后缀数为 $F_{i+1}(c)$，若 $a_i\le c$ 则选它的可行后缀数为 $F_{i+1}(c-a_i)$。按这两个数的比例随机选择，更新 $i,c$，即可使每个可行子集概率均为 $1/F_1(C)$。零重量物品同样适用。

**(3)** 从 $U$ 均匀抽样，指标 $I=\mathbf 1[u\in T]$ 的均值为 $p=|T|/|U|=1/\alpha$。取
$$m=O\left(\alpha\varepsilon^{-2}\log\frac1\delta\right)
$$个独立样本，令 $\widehat p$ 为命中比例，则 Chernoff 界给出 $|\widehat p-p|\le\varepsilon p$ 的概率至少 $1-\delta$。输出 $|U|\widehat p$ 即可；假设 $T\ne\varnothing$，否则相对误差没有定义。

**(4)** 题面 hint 用 $b$ 作分母、却把容量写成 $C$，一般不能推出 $N'\le(n+1)N$。例如 $n=10$、$b=1000$、$C=1$，九个重量为 $100$、一个重量为 $1000$ 时，按 hint 的 $a'_i=\lfloor100a_i/1000\rfloor$ 和容量 $100$ 得 $N'=2^9+1=513$，而原问题 $N=1$，超过 $(n+1)N=11$。当 $C=b$ 时 hint 正确；一般情形应把分母 $b$ 改为 $C$。

设 $C>0$、$M=n^2$，定义 $\widetilde a_i=\lfloor Ma_i/C\rfloor$，若 $\widetilde a_i>M$ 则将其记为 $M+1$（该物品原本也不可能被选），令 $N'$ 为 $\sum\widetilde a_i\le M$ 的子集数。原可行子集都属于 scaled universe，所以 $N\le N'$。对任意 scaled 可行集 $S$，有
$$\sum_{i\in S}a_i<C\left(1+\frac{|S|}{M}\right)\le C+\frac{C}{n}.
$$若其原重量超过 $C$，设超出量为 $E<C/n$。必有某个选中物品重量至少为 $E$；否则总重量严格小于 $|S|E\le nE<C$，矛盾。删去这样一个物品即可得到原可行集。固定选择规则后，每个原可行集至多有自身和加回一个物品这 $n+1$ 个原像，故 $N'\le(n+1)N$。

用 (2) 从 $N'$ 个 scaled 可行子集中均匀抽样，以原容量 $C$ 检查样本是否属于 $T$。这里 $|T|=N$，且 $N'/N\le n+1$。取 $m=O((n+1)\varepsilon^{-2}\log(1/\delta))$ 个样本，令 $\widehat p$ 为通过原检查的比例，输出 $\widehat N=N'\widehat p$；由 (3) 以概率至少 $1-\delta$ 有相对误差至多 $\varepsilon$。scaled 后缀 DP 为 $O(nM)=O(n^3)$，每次采样和检查为 $O(n)$，总时间为 $\operatorname{poly}(n,\varepsilon^{-1},\log(1/\delta))$。若 $C=0$，直接按零重量物品计数；题面全为正重量时 $N=1$。
