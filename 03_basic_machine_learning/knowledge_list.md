# Basic Machine Learning Knowledge List

**PDF 范围：** General requirements — Basic Machine Learning (20%).

本文件依据 `IIIS-preliminary-exam-202610版本.pdf` 和 `AGENTS.md` 整理 Basic Machine Learning。官方范围包括 basic concepts、search 和基础 reinforcement learning；回归、概率模型、学习理论等在现有题单中出现但未被 PDF 这一节逐项列出的内容，统一放在补充区域。

**Notebook 来源：** `03_basic_machine_learning/materials/notes_ChuhengZhang_2018/Summary_BasicML.ipynb`

## Basic Concepts

### Bias--Variance Tradeoff and Overfitting

**PDF 原文：** 1) Basic concepts: Bias-Variance tradeoff, overfitting, k-means, k-nn, PCA, Random Forest, Adaboost, Gradient Boosting, expectation maximization (EM), (stochastic) gradient descent, SVM, kernel, lasso.

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **核心概念：** 在固定测试点 $x$ 上，预测误差可分解为 bias$^2$、variance 和 irreducible noise。模型过简单通常高 bias，过复杂通常高 variance。
- **公式/方法：** $E[(Y-\hat f_D(x))^2]=\big(E_D[\hat f_D(x)]-f(x)\big)^2+\operatorname{Var}_D(\hat f_D(x))+\sigma^2$。用验证集、交叉验证和正则化选择模型复杂度。
- **假设与代价：** 分解通常假设测试噪声均值为零且与训练集独立；训练误差下降不代表泛化误差下降。
- **易错点：** 把 bias 当作预测值与单个样本的差；把 variance 当作标签噪声；把训练集上的最优模型直接当作测试最优模型。

**Notebook 原文：** Andrew Ng Lectures 4--5。

- **经验风险与泛化误差：** 在 $0$--$1$ 损失下，经验风险为 $\widehat\epsilon(h)=m^{-1}\sum_{i=1}^m\mathbf 1\{h(x^{(i)})\ne y^{(i)}\}$，泛化误差为 $\epsilon(h)=\Pr_{(x,y)\sim D}[h(x)\ne y]$。经验风险最小化（ERM）在假设类中选择使 $\widehat\epsilon(h)$ 最小的假设。
- **有限假设类界：** 对 $|\mathcal H|=k$ 的有限假设类，$\Pr(\sup_{h\in\mathcal H}|\widehat\epsilon(h)-\epsilon(h)|>\gamma)\le2k\exp(-2m\gamma^2)$。因此以至少 $1-\delta$ 的概率，ERM 解满足 $\epsilon(\widehat h)\le\min_{h\in\mathcal H}\epsilon(h)+2\sqrt{\frac{1}{2m}\log\frac{2k}{\delta}}$。
- **$k$-fold 交叉验证：** 将数据分成 $k$ 个折，依次用其余 $k-1$ 折训练并在留出折评估，平均验证误差后选择模型并用全部训练数据重训。增大 $k$ 通常减小相对于全数据训练的训练规模偏差，但折间重叠增加、估计方差可能上升；LOOCV 需要 $m$ 次拟合且对单个样本敏感，$k=5$ 或 $10$ 常作为折中。预处理和模型选择必须在每个训练折内完成。

### k-Means

**PDF 原文：** k-means

**Notebook 原文：** Andrew Ng Lecture 7。

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **核心概念：** k-means 将样本分成 $k$ 个簇，最小化簇内平方距离 $\sum_i\|x_i-\mu_{z_i}\|^2$。
- **步骤：** 初始化中心；assignment 将样本分配给最近中心；update 用簇均值更新中心；重复直到目标不再下降或达到迭代上限。
- **公式/性质：** $c_i\leftarrow\arg\min_j\|x_i-\mu_j\|^2$，$\mu_j\leftarrow\frac{\sum_i\mathbf 1\{c_i=j\}x_i}{\sum_i\mathbf 1\{c_i=j\}}$；assignment 与 update 是对 $J(c,\mu)=\sum_i\|x_i-\mu_{c_i}\|^2$ 的 coordinate-descent 步骤，每步不增加 $J$，但只保证到达局部最优，空簇需重新初始化。
- **假设与复杂度：** 适合近似球状、欧氏距离有意义的簇；一次 Lloyd iteration 的标准成本为 $O(nkd)$（$n$ 个样本、$k$ 个中心、$d$ 维），总成本还依赖迭代次数。只保证收敛到局部最优，初始化影响结果；全局 K-means 优化的 NP-hard 性是通用计算事实/题单补充，不是本章证明。
- **易错点：** 把簇编号当作有序类别；忽略空簇；声称 k-means 找到全局最优；未标准化尺度差异很大的特征。

### k-Nearest Neighbors

**PDF 原文：** k-nn

- **核心概念：** k-NN 对查询点寻找训练集中的 $k$ 个近邻，分类投票或回归平均；它是 lazy/non-parametric 方法。
- **方法/复杂度：** 选择距离度量和 $k$，再聚合邻居标签。朴素查询为 $O(nd)$，索引结构可加速但在高维可能退化；存储成本为 $O(nd)$。
- **假设与代价：** 局部相似性和距离度量应与任务匹配；$k$ 小方差高，$k$ 大 bias 高；预测阶段成本高、对尺度敏感。
- **易错点：** 忘记训练/测试标准化；用测试集选择 $k$；在类别不平衡时只做简单多数投票。
- **Bayes 风险界：** 令 $\eta(x)=P(Y=1\mid X=x)$、$b(x)=\min\{\eta(x),1-\eta(x)\}$。在题设的邻域稠密性、固定 $k$ 和样本数趋于无穷的局部极限下，$k$ 个近邻标签趋于条件独立的 Bernoulli$(\eta(x))$；多数投票错误的条件概率满足

$$
P(\mathrm{k\text{-}NN\ error}\mid X=x)\le2b(x),
\qquad
R_{k\text{-}NN}\le2R^*,
$$

其中 $R^*=\mathbb E[b(X)]$ 是 Bayes risk。该结论是上述渐近条件下的上界，不是任意有限样本的无条件等式。

### Hierarchical Clustering（题单补充/非 PDF 明列）

**题单映射：** `ML-BANK-11`, `PER14S-13`。

- **Linkage 与步骤：** 对簇 $A,B$，single、complete、average linkage 分别为

$$
d_{\min}(A,B)=\min_{x\in A,y\in B}d(x,y),\qquad
d_{\max}(A,B)=\max_{x\in A,y\in B}d(x,y),
$$

$$
d_{\mathrm{avg}}(A,B)=\frac{1}{|A||B|}\sum_{x\in A}\sum_{y\in B}d(x,y).
$$

Agglomerative clustering 从 singleton clusters 开始，每轮合并 linkage 最小的簇对，并把合并高度记录为 dendrogram；按水平阈值或指定分支数切割即可得到 flat clustering。
- **比较与代价：** single linkage 能连接非凸簇，但容易 chaining、受桥接噪声影响；complete linkage 偏好紧凑簇、抑制 chaining，但对离群点和细长簇敏感；average linkage 是两者折中，仍依赖距离尺度与簇大小。层次聚类不必在构造时预先指定 $k$，但切割位置仍需选择；朴素实现需 $O(n^2)$ 距离存储、可达 $O(n^3)$ 时间。$k$-means 预先给定 $k$，最小化簇内平方距离，适合欧氏空间中近似球形簇，通常更快但依赖初始化且只保证局部最优。


### Principal Component Analysis

**PDF 原文：** PCA

**Notebook 原文：** Andrew Ng Lecture 10。

- **核心概念：** PCA 找到最大化投影方差的正交方向，等价于最小化低秩重构误差。
- **公式/步骤：** 先将样本中心化，令 $\widehat\Sigma=m^{-1}\sum_i x_ix_i^T$。第一主方向解

$$
\max_{\|u\|=1}\frac1m\sum_i(x_i^Tu)^2
=\max_{\|u\|=1}u^T\widehat\Sigma u,
$$

其余方向为按特征值递减排列且相互正交的特征向量。取前 $r$ 个方向投影得到 $r$ 维表示，等价于在线性秩-$r$ 子空间中最小化平方重构误差；也可通过中心化矩阵的 SVD 求解。
- **假设与复杂度：** 线性子空间和欧氏平方损失是核心假设；协方差/SVD 计算通常为三次方或矩阵乘法量级。
- **易错点：** 未中心化就解释为 PCA；把主成分方向当作监督分类方向；特征值相等时声称方向唯一。

### Decision Trees（题单补充/非 PDF 明列）

**PDF 原文：** 03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf

**题单映射：** ML-BANK-4。

- **定义：** 决策树是 rooted tree；每个内部节点按特征条件分裂，叶节点对满足根到叶路径条件的样本给出常数预测。数值特征常用 $x_j\le t$ 与 $x_j>t$，类别特征可用类别子集二分。回归叶输出数值，分类叶输出类别。
- **叶节点预测：** 固定树结构和叶样本集合 $I_j$ 时，平方回归损失的最优叶值为 $\bar y_{I_j}=|I_j|^{-1}\sum_{i\in I_j}y_i$；$0$--$1$ 分类损失的最优叶值为多数类。
- **分裂增益：** 对节点样本集合 $I$ 和分裂后子集 $I_L,I_R$，$\operatorname{gain}(I,t)=\operatorname{loss}(I)-\operatorname{loss}(I_L)-\operatorname{loss}(I_R)$。回归平方损失使用

$$
\operatorname{SSE}(I)=\sum_{i\in I}(y_i-\bar y_I)^2,\qquad
\operatorname{gain}_{\mathrm{SSE}}=\operatorname{SSE}(I)-\operatorname{SSE}(I_L)-\operatorname{SSE}(I_R).
$$

分类可用 $H(I)=-\sum_cp_c(I)\log p_c(I)$ 或 $G(I)=1-\sum_cp_c(I)^2$；information gain/Gini gain 必须按子节点样本数加权：

$$
\operatorname{IG}=H(I)-\frac{|I_L|}{|I|}H(I_L)-\frac{|I_R|}{|I|}H(I_R),
$$

并将 $H$ 换为 $G$ 得到 Gini gain。数值阈值通常在排序后的相邻不同取值之间枚举；类别子集枚举的代价可能随类别数指数增长。
- **构造与复杂度：** 从根开始反复为可分裂叶枚举候选条件，选择最大有效 gain，生成子节点并更新叶预测，直到达到停止条件。可 level-wise 分裂所有当前叶，也可 leaf-wise 选择最大 gain 的叶。训练代价依赖节点数、特征数、排序是否复用和类别处理；不归纳为一个无条件的统一 worst-case 公式。
- **剪枝：** pre-pruning 可限制最大深度、叶数、叶最小样本数、最小 gain 或验证损失；post-pruning 先长大树再自底向上删除子树。cost-complexity pruning 使用

$$
C_\alpha(T)=R(T)+\alpha|T|,
$$

其中 $R(T)$ 是选定的树误差，$|T|$ 是叶数；weakest-link pruning 产生子树序列，再用 validation/CV 选择 $\alpha$。
- **缺失与类别特征：** 缺失类别可作为额外类别，数值缺失可用只在训练数据拟合的统计量插补，也可使用 surrogate split 或对缺失样本降低分裂统计权重。one-hot encoding 将类别变成稀疏二元特征；target/mean encoding 必须在训练折内拟合以防止 target leakage。Chapter 5 只提供 RF、AdaBoost、Gradient Boosting 的决策树基学习器基础，具体 ensemble 算法保留在既有条目。

### Random Forest

**PDF 原文：** Random Forest

**章节关系：** 姚期智第 5 章提供决策树基学习器基础；Random Forest 算法本身属于既有 ensemble 条目。

**PDF 原文：** 03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf

- **题单映射：** Bagging — `ML-BANK-10, PER14S-17`。

- **集成基础：** ensemble 可并行训练相互独立的 base learners 后平均/投票，也可串行训练让后续 learner 利用前序结果。Bagging 属于并行 bootstrap aggregation；Boosting 属于依赖前序模型的 sequential ensemble。多数投票的独立同分布理想化下，若每个二分类器正确率为 $p>1/2$，奇数 $K$ 时

$$
\Pr(\text{majority correct})
=\sum_{j>K/2}\binom Kj p^j(1-p)^{K-j}.
$$

偶数 $K$ 若随机处理平票，还需加

$$
\frac12\binom K{K/2}p^{K/2}(1-p)^{K/2};
$$

弃权或固定 tie rule 会得到不同表达式。相关性高时不能直接套用独立模型的改进结论。
- **Majority-vote exponential bound（题单映射：ML-BANK-10）：** 若 $N$ 个分类器的错误指示变量相互独立、各错误率为 $q<1/2$，且 $N$ 为奇数以避免平票，则多数错误满足

$$
\Pr(\mathrm{majority\ error})
\le \exp\left[-2N\left(\frac12-q\right)^2\right].
$$

非同分布但独立时可将 $q$ 换为平均错误率（要求其小于 $1/2$）；偶数 $N$ 需明确把平票计为错误或规定 tie-break。分类器误差相关时不能直接使用该 Hoeffding bound。
- **Bagging 方差：** 若 $B$ 个 base predictors 具有相同方差 $\sigma^2$、共同 pairwise correlation $\rho$，则平均预测的方差为

$$
\operatorname{Var}\left(\frac1B\sum_{b=1}^B\hat f_b\right)
=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2.
$$

Bagging 主要降低不稳定高方差 learner 的 variance，通常不消除 bias。
- **Random Forest：** 每棵树同时引入 bootstrap/子样本随机性和每个节点的 feature-subset 随机性，再对回归树取均值、对分类树多数投票。随机性可能降低单棵树质量，却能降低树间相关性；收益依赖这一 bias--variance/correlation 条件。

- **核心概念：** random forest 对 bootstrap 样本训练多棵决策树，并在每个分裂随机抽取特征，最后平均或投票。
- **方法/性质：** 通过 bagging 降低方差；树之间的相关性越低，集成收益通常越大。OOB 样本可估计泛化误差和变量重要性。
- **假设与代价：** 训练与预测成本随树数、树深和样本数增加；树通常不剪枝，模型解释性弱于单棵树。
- **易错点：** 把 random forest 误认为 boosting；认为增加树一定降低 bias；把 impurity importance 当作无偏因果重要性。

### AdaBoost

**PDF 原文：** Adaboost

**章节关系：** 姚期智第 5 章提供决策树/弱学习器基础；AdaBoost 算法本身不在本章重复展开。

**PDF 原文：** 03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf

- **核心概念：** AdaBoost 顺序训练弱分类器，提高被误分类样本的权重，并对弱分类器按错误率加权投票。
- **公式/步骤：** $\alpha_t=\frac12\log((1-\epsilon_t)/\epsilon_t)$；错分样本权重乘 $e^{\alpha_t}$，正确样本乘 $e^{-\alpha_t}$ 后归一化。最终 $H(x)=\operatorname{sign}(\sum_t\alpha_th_t(x))$。
- **指数损失关系：** 若 $F_{t-1}$ 是当前加法模型、$h_t\in\{-1,+1\}$，令 $\epsilon_t$ 为当前加权错误率，则加入 $\alpha h_t$ 后的指数损失（去掉与 $\alpha$ 无关的常数）为

$$
L(\alpha)=(1-\epsilon_t)e^{-\alpha}+\epsilon_t e^{\alpha}.
$$

对 $\alpha$ 最小化得到 $\alpha_t=\frac12\log((1-\epsilon_t)/\epsilon_t)$，并使 $D_{t+1}(i)\propto D_t(i)e^{-\alpha_ty_ih_t(x_i)}$。
- **与 Gradient Boosting 的关系：** Boosting 后续 learner 依赖当前 ensemble，不能一般并行训练；二分类 exponential loss 下的 Gradient Boosting 可得到 AdaBoost 风格的乘法重加权关系，但这不是所有 Gradient Boosting 实现都等同于 AdaBoost。
- **假设与代价：** 弱学习器需略好于随机猜测（$\epsilon_t<1/2$）；对噪声和异常点敏感，训练是串行的。
- **易错点：** 忘记归一化权重；错误率超过 $1/2$ 时仍直接取正权重；把 AdaBoost 的加权样本与 bagging 的 bootstrap 混淆。

### Gradient Boosting

**PDF 原文：** Gradient Boosting

**章节关系：** 姚期智第 5 章提供决策树基学习器基础；Gradient Boosting 算法本身不在本章重复展开。

**PDF 原文：** 03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf

- **核心概念：** 每一步训练新模型拟合当前损失对预测函数的负梯度（pseudo-residual），逐步修正已有模型。
- **公式/步骤：** 对可微损失定义 $r_{i,t}=-\left.\frac{\partial\ell(y_i,F(x_i))}{\partial F(x_i)}\right|_{F=F_{t-1}}$，拟合弱树 $h_t$ 后更新 $F_t(x)=F_{t-1}(x)+\eta h_t(x)$，其中 $0<\eta\le1$。平方损失下 $r_{i,t}=y_i-F_{t-1}(x_i)$，即普通 residual；其他损失应拟合 negative gradient 而非直接套用 raw residual。
- **训练与控制：** 初始化常数预测 $F_0$，反复计算 pseudo-residual、拟合受限回归树、shrink 后累加，直到树数/预算或 validation early stopping。树深/叶数、最小叶样本数、shrinkage、boosting rounds、row/feature subsampling 和结构正则控制过拟合；较小 $\eta$ 通常需要更多树，并不自动保证过拟合消失。
- **二阶树叶权重与 split gain（题单映射：ML-BANK-4）：** 标准的正则化二阶树特例在当前预测 $F$ 处定义 $g_i=\partial_F\ell(y_i,F(x_i))$、$h_i=\partial_F^2\ell(y_i,F(x_i))$。对叶 $j$ 的样本集合 $I_j$，令 $G_j=\sum_{i\in I_j}g_i$、$H_j=\sum_{i\in I_j}h_i$；采用叶权重 $L_2$ 惩罚 $\lambda\ge0$ 与每叶惩罚 $\gamma\ge0$ 时，最优叶值和模型更新为

$$
w_j^*=-\frac{G_j}{H_j+\lambda},\qquad
F_{\mathrm{new}}(x)=F_{\mathrm{old}}(x)+\eta w_{q(x)}^*.
$$

若父叶 $(G,H)$ 切为 $(G_L,H_L)$、$(G_R,H_R)$，则

$$
\operatorname{Gain}=\frac12\left(\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right)-\gamma.
$$

只有正 gain 的候选切分值得采用；$\lambda=\gamma=0$（且分母为正）给出无正则特例。这是标准正则化树的二阶 specialization，并非所有 Gradient Boosting 实现都使用；一阶方法拟合 $-g_i$ 伪残差并另行求步长。
- **假设与代价：** 弱模型通常为浅树；训练串行，单轮成本依赖树构造，过多轮可能过拟合。
- **易错点：** 把 boosting 看成并行平均；忘记 learning rate；对分类损失直接使用回归残差而未写清伪残差。

### Feed-Forward Backpropagation（题单补充/非 PDF 明列）

**题单映射：** `ML-BANK-5`。

- **前向与误差：** 对 $L$ 层前馈网络，$a^{(0)}=x$，$z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)}$，$a^{(l)}=\phi_l(z^{(l)})$。令 $\delta^{(l)}=\partial\mathcal L/\partial z^{(l)}$，输出层为

$$
\delta^{(L)}=\nabla_{a^{(L)}}\mathcal L\odot\phi_L'(z^{(L)}),
$$

隐藏层按链式法则反传：

$$
\delta^{(l)}=(W^{(l+1)})^T\delta^{(l+1)}\odot\phi_l'(z^{(l)}),\qquad l=L-1,\ldots,1.
$$

- **参数梯度与更新：**

$$
\frac{\partial\mathcal L}{\partial W^{(l)}}=\delta^{(l)}(a^{(l-1)})^T,\qquad
\frac{\partial\mathcal L}{\partial b^{(l)}}=\delta^{(l)},
$$

随后用 $W^{(l)}\leftarrow W^{(l)}-\eta\,\partial\mathcal L/\partial W^{(l)}$、$b^{(l)}\leftarrow b^{(l)}-\eta\,\partial\mathcal L/\partial b^{(l)}$；mini-batch 时对样本梯度取平均。softmax 加 cross-entropy 时 $\delta^{(L)}=p-y$。这里只保留该题所需的通用链式法则，不展开架构和深度模型工程。

### Expectation Maximization (EM)

**PDF 原文：** expectation maximization (EM)

**Notebook 原文：** Andrew Ng Lecture 8。

- **核心概念：** EM 在含 latent variable 的最大似然问题中交替计算隐变量后验（E-step）和最大化期望完整数据对数似然（M-step）。
- **公式/步骤：** $Q(\theta\mid\theta^{old})=\mathbb E_{Z\mid X,\theta^{old}}[\log p(X,Z\mid\theta)]$，E-step 用旧参数计算隐变量后验，M-step 令 $\theta^{new}=\arg\max_\theta Q$。Jensen 不等式给出观测数据 log-likelihood 的下界，精确 EM 迭代等价于对该下界做 coordinate ascent，每轮不降低观测 likelihood。
- **假设与代价：** 后验和 M-step 必须可计算或近似；只保证收敛到局部驻点，初始化和组件退化会影响结果。
- **易错点：** E-step 使用新参数；把 complete-data likelihood 当 observed likelihood；声称 EM 找到全局最优。

### Gradient Descent and Stochastic Gradient Descent

**PDF 原文：** (stochastic) gradient descent

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **核心概念：** gradient descent 用完整梯度更新参数，SGD 用小批量随机梯度近似完整梯度。
- **公式/步骤：** $\theta_{t+1}=\theta_t-\eta_t\nabla L(\theta_t)$；mini-batch 梯度应是批内平均或按目标函数一致缩放。常见变体包括 momentum、AdaGrad、RMSProp 和 Adam。
- **光滑性与下降：** $L$-smooth 表示 $\|\nabla f(w)-\nabla f(w')\|_2\le L\|w-w'\|_2$，并蕴含 descent lemma

$$
f(w')\le f(w)+\langle\nabla f(w),w'-w\rangle+\frac L2\|w'-w\|_2^2.
$$

取 $w'=w-\eta\nabla f(w)$ 得 $f(w')\le f(w)-\eta(1-L\eta/2)\|\nabla f(w)\|_2^2$，故 $0<\eta<2/L$ 时非驻点下降。
- **强凸性与收敛：** $\mu$-strong convexity 要求

$$
f(w')\ge f(w)+\langle\nabla f(w),w'-w\rangle+\frac\mu2\|w'-w\|_2^2.
$$

在凸、光滑和适当步长下，GD 的函数值误差为 $O(1/T)$；强凸时可有线性收敛。若 $G_t$ 是满足 $\mathbb E[G_t\mid w_t]=\nabla f(w_t)$ 且条件方差有界的随机梯度，则 $w_{t+1}=w_t-\eta_tG_t$，凸情形对平均迭代通常为 $O(T^{-1/2})$，强凸情形配合递减步长通常为 $O(T^{-1})$。
- **假设与复杂度：** 光滑凸问题在适当步长下有收敛率；深度模型通常非凸，只能讨论驻点或经验收敛。每步成本随 batch size 和参数量增加。
- **易错点：** 学习率与梯度平均的缩放不一致；把 SGD 噪声当作总是有益；忽略梯度爆炸、消失和数值稳定性。

### Support Vector Machines

**PDF 原文：** SVM

**Notebook 原文：** Andrew Ng Lecture 3。

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **定义与硬间隔推导：** 令 $f(x)=w^Tx+b$、$y_i\in\{-1,+1\}$。点到 $f(x)=0$ 的距离为 $|w^Tx_i+b|/\|w\|$，可分数据的几何间隔为

$$
\gamma=\frac{\min_i y_i(w^Tx_i+b)}{\|w\|}.
$$

由于 $(w,b)$ 与 $c(w,b)$（$c>0$）表示同一超平面，取 canonical scaling $\min_i y_i(w^Tx_i+b)=1$，得到 $y_i(w^Tx_i+b)\ge1$，两条支撑超平面 $w^Tx+b=\pm1$ 的宽度为 $2/\|w\|$。因此

$$
\max_{w,b}\frac1{\|w\|}\quad\Longleftrightarrow\quad
\boxed{\min_{w,b}\frac12\|w\|^2\quad\text{s.t. }y_i(w^Tx_i+b)\ge1.}
$$

因子 $1/2$ 不改变最优解，并使 $\nabla_w(\frac12\|w\|^2)=w$。hard margin 要求线性可分。
- **软间隔与 hinge 消元：**

$$
\min_{w,b,\xi}\frac12\|w\|^2+C\sum_i\xi_i
\quad\text{s.t.}\quad y_i f(x_i)\ge1-\xi_i,\quad \xi_i\ge0,\quad C>0.
$$

固定 $(w,b)$ 并记 $m_i=y_i f(x_i)$ 时，约束等价于 $\xi_i\ge h_i:=\max(0,1-m_i)$；目标对每个 $\xi_i$ 严格递增，故唯一最优值为 $\xi_i^*=h_i$。消元得

$$
\boxed{\min_{w,b}\frac12\|w\|^2+C\sum_i[1-y_i f(x_i)]_+},
\qquad [z]_+=\max(0,z).
$$

除以正数 $C$ 后，目标为

$$
\boxed{\min_{w,b}\frac1{2C}\|w\|^2+\sum_i[1-y_i f(x_i)]_+}.
$$

所以在未归一化 hinge-sum 约定下，L2 正则系数是 $1/(2C)$：$C$ 越大正则越弱且违约惩罚越大，$C$ 越小正则越强。若使用平均 hinge $n^{-1}\sum_i[1-y_i f(x_i)]_+$ 并保持同一最优解，应整体除以 $Cn$，得到正则项 $\|w\|^2/(2Cn)$；平均与求和的归一化必须同时标明。
- **对偶与 KKT：** hard-margin primal 的对偶为

$$
\max_{\alpha}\;\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jx_i^Tx_j,
\qquad \alpha_i\ge0,\quad \sum_i\alpha_i y_i=0.
$$

soft-margin 对偶再满足 $0\le\alpha_i\le C$；核化时将 $x_i^Tx_j$ 替换为 $K(x_i,x_j)$。KKT 包括 stationarity、primal/dual feasibility 和 complementary slackness，其中 hard-margin 互补松弛为 $\alpha_i[y_i(w^Tx_i+b)-1]=0$。
- **SMO：** 每次选择两个违反 KKT 的系数，在保持 $\sum_i\alpha_i y_i=0$ 的约束下解析求解一维二次子问题，将更新后的系数裁剪到可行区间 $[L,H]$，再更新 $b$ 与误差缓存，直到 KKT 残差满足容差。

### Kernels

**PDF 原文：** kernel

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**外部网页来源：** https://hml.boyuai.com/books/chapter5#53-%E8%BE%93%E5%85%A5%E7%89%B9%E5%BE%81%E4%B8%8E%E7%9B%B8%E4%BC%BC%E5%BA%A6

- **核心概念：** kernel $K(x,z)=\phi(x)^T\phi(z)$ 隐式计算高维特征空间内积；合法 kernel 需对应 PSD Gram matrix（Mercer 条件）。
- **公式/应用：** 在对偶问题中用 $K$ 替换显式特征内积。常见 polynomial kernel 为 $K(x,z)=(x^Tz+1)^p$，Gaussian/RBF kernel 为 $K_\sigma(x,z)=\exp\left(-\frac{\|x-z\|_2^2}{2\sigma^2}\right)$；RBF 的尺度参数决定局部性。
- **平方核的显式特征映射：** 对 $K_2(x,z)=(x^Tz)^2$，按固定顺序枚举交叉项，

$$
\phi_2(x)=\left(x_1^2,\ldots,x_d^2,\{\sqrt{2}\,x_ix_j\}_{1\le i<j\le d}\right)^T\in\mathbb R^{d(d+1)/2},
$$

且 $\phi_2(x)^T\phi_2(z)=(x^Tz)^2$。当 $d=2$ 时，$\phi_2(x_1,x_2)=(x_1^2,\sqrt{2}\,x_1x_2,x_2^2)^T$。
- **Gaussian/RBF 的补充特征映射（无限维）：** 对 $\sigma>0$，令 $\mathbb N_0^d=\{0,1,2,\ldots\}^d$，$|\alpha|=\sum_j\alpha_j$、$\alpha!=\prod_j\alpha_j!$、$x^\alpha=\prod_jx_j^{\alpha_j}$。由 Taylor 展开

$$
\begin{aligned}
K_\sigma(x,z)
&=\exp\left(-\frac{\|x\|_2^2+\|z\|_2^2}{2\sigma^2}\right)\exp\left(\frac{x^Tz}{\sigma^2}\right)\\
&=\exp\left(-\frac{\|x\|_2^2+\|z\|_2^2}{2\sigma^2}\right)
\sum_{\alpha\in\mathbb N_0^d}\frac{x^\alpha z^\alpha}{\sigma^{2|\alpha|}\alpha!}.
\end{aligned}
$$

取坐标

$$
\phi_\alpha(x)=\exp\left(-\frac{\|x\|_2^2}{2\sigma^2}\right)\frac{x^\alpha}{\sigma^{|\alpha|}\sqrt{\alpha!}},\qquad \alpha\in\mathbb N_0^d,
$$

则 $\phi_\sigma(x)=(\phi_\alpha(x))_{\alpha\in\mathbb N_0^d}\in\ell^2$ 且 $\langle\phi_\sigma(x),\phi_\sigma(z)\rangle_{\ell^2}=\sum_{\alpha\in\mathbb N_0^d}\phi_\alpha(x)\phi_\alpha(z)=K_\sigma(x,z)$。
- **Kernel SVM 预测：** 在对偶解下，特征空间中的分类分数可写为 $f(x)=\sum_i\alpha_i y_iK(x_i,x)+b$，因此不必显式构造高维或无限维特征向量。样本数很大时，核矩阵通常需要 $O(n^2)$ 存储，预测成本还随非零支持向量数增加。
- **Mercer/PSD：** 对任意有限样本，Gram matrix $[K(x_i,x_j)]$ 半正定时可表示为某个特征空间的内积；经典 Mercer 谱定理还需要连续性、紧致域和测度等额外条件。
- **Kernel regression 与 RKHS（题单映射：PER23S-ML3）：** “kernel regression”可能指 Nadaraya--Watson 局部加权回归，也可能指 kernel ridge。前者为

$$
\widehat f_{\mathrm{NW}}(x)=\frac{\sum_iK(x,x_i)y_i}{\sum_iK(x,x_i)},
$$

其中分母非零；后者在 RKHS 中最小化

$$
\sum_i(y_i-f(x_i))^2+\lambda\|f\|_{\mathcal H_K}^2,
$$

并由 representer theorem 写成 $f(\cdot)=\sum_i\alpha_iK(x_i,\cdot)$。若 $K_{ij}=K(x_i,x_j)$、$k_x=(K(x_1,x),\ldots,K(x_n,x))^T$，则在无截距且采用上述缩放时 $\alpha=(K+\lambda I)^{-1}y$、$\widehat f(x)=k_x^T(K+\lambda I)^{-1}y$。有限展开的 RKHS 范数为

$$
\|f\|_{\mathcal H_K}^2=\sum_{i,j}\alpha_i\alpha_jK(x_i,x_j)=\alpha^TK\alpha.
$$

该范数表示适用于给定有限展开；系数不独立时应取等价表示中的最小范数，不能补写回忆题未保留的 Laplace 特定求和式。
- **假设与代价：** 核矩阵存储和分解通常为 $O(n^2)$ 空间、至少二次以上时间；核参数与特征尺度需要验证集选择。
- **易错点：** 任意相似度都可作 kernel；RBF 参数过大/过小的影响写反；忽略 Gram matrix 的数值 PSD 问题。

### Lasso

**PDF 原文：** lasso.

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **核心概念：** lasso 在经验损失上加入 L1 penalty，既控制模型复杂度又可能产生稀疏系数。
- **公式/方法：** $\min_w\;\frac{1}{2n}\|y-Xw\|_2^2+\lambda\|w\|_1$；常用 coordinate descent、subgradient 或 proximal gradient，软阈值为 $S_\tau(z)=\operatorname{sign}(z)\max(|z|-\tau,0)$。
- **约束与稀疏性：** 姚期智第 4 章先用 $\|w\|_0\le C$ 表达非零坐标数量限制，再用 $\|w\|_1\le C$ 作凸替代；相应惩罚形式与约束形式通过适当的非负乘子和目标缩放联系，不能声称对任意 $C$ 都有固定且唯一的 $\lambda$。
- **假设与代价：** L1 在零点不可微；相关特征强时选择不稳定，通常需先标准化并用交叉验证选 $\lambda$。
- **易错点：** 把 L1 惩罚写成可微梯度 $\operatorname{sign}(0)=0$；正则化截距但未说明；把稀疏性当作因果变量选择保证。

## Solving Problems by Search

### State-Space Problem Formulation

**PDF 原文：** 2) Solving problem by search (AI Book Chapter 3) and beyond classic search (AI Book Chapter 4).

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_2.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-Artificial Intelligence A Modern Approach 4th (Stuart Russell & Peter Norvig).pdf`

**PDF Reference：** [AI Book] Artificial Intelligence: a modern approach. Third Edition. Stuart Russell and Peter Norvig

- **核心概念：** 在确定性、已知、完全可观测的系统中，搜索问题可形式化为六元组 $\langle\mathcal S,s_0,\mathcal A,T,c,G\rangle$：状态空间、初始状态、动作集合、转移函数、单步代价和目标测试。解是从 $s_0$ 到任一目标状态的动作序列，路径总代价最小的解为最优解；随机或未知模型应转入 MDP/RL 语境。
- **步骤：** 明确状态是否包含未来决策所需的全部信息；定义合法动作和代价；选择 frontier、visited 表和 parent 指针。node 是带状态、父指针、动作和路径代价的搜索记录，state 是底层配置；同一 state 经不同路径可产生不同 node，graph search 的 closed set 应按 state 去重。发现 frontier 中已有状态的更低代价路径时更新父指针和优先级；若更低代价路径到达已关闭状态且启发式不一致，允许 reopen。
- **控制方式：** 在确定性、已知、完全可观测条件下，找到的动作序列可开环执行；模型有误差或环境随机时需要闭环感知并重新规划。
- **搜索框架：** tree search 只维护 frontier，同一状态可能沿多条路径重复生成；graph search 额外维护 explored set 并抑制已发现的重复状态。评价搜索算法时分别检查 completeness、optimality、time complexity 和 space complexity。
- **AIMA graph-search 语义：** best-first search 按评价函数排序 frontier，并按 state 维护 reached 表；同一 state 以更低 path cost 到达时替换记录并重新加入 frontier。删除 reached 得到 tree-like search；action costs 在本章通常取正值。
- **假设与代价：** 状态空间可能指数大或无限；重复状态检测需要可哈希表示，且要确认路径代价条件。
- **易错点：** 将动作和状态混淆；目标测试只检查最后一个动作；状态表示遗漏资源/时间导致搜索不完备。

### BFS, DFS and Uniform-Cost Search

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-Artificial Intelligence A Modern Approach 4th (Stuart Russell & Peter Norvig).pdf`

- **核心概念：** BFS 使用 FIFO frontier，DFS 使用 LIFO frontier，uniform-cost search（UCS）使用按累计路径代价 $g(n)$ 排序的优先队列。
- **性质/复杂度：** 在有限分支因子下，BFS 对有限深度目标完备；步长代价相等或路径代价随深度严格递增时最优，隐式树时间和空间约为 $O(b^d)$（层计数也可写 $O(b^{d+1})$）。DFS 的隐式树最坏时间为 $O(b^m)$、无完整 visited 表时空间为 $O(bm)$，可能因无限深度或环而不完备且一般不最优；有限显式图有 visited 时 DFS/BFS 遍历时间为 $O(|V|+|E|)$、状态存储为 $O(|V|)$。UCS 在有限分支因子和每条边 $c\ge\epsilon>0$ 时完备，在非负代价下于出队时检查目标则最优，标准时间和空间界为 $O\left(b^{1+\lfloor C^*/\epsilon\rfloor}\right)$。
- **深度与双向搜索：** depth-limited search 是带固定深度上限的 DFS；先测试当前节点是否为目标，若非目标且深度达到 $D$ 则返回 cutoff/不再扩展，否则扩展后继。iterative deepening 从 $D=0$（或先处理初始目标）逐步增加限制，在有限分支因子下完备、等步长代价下最优，时间 $O(b^d)$、空间 $O(bd)$，重复浅层扩展只增加常数因子。bidirectional search 需要可表示目标及可生成前驱动作；两侧 BFS 且单位边权时复杂度约为 $O(b^{d/2})$ 并可在标准条件下最优。对非均匀代价或非零启发式，第一次相遇不保证最优：令 $p,q$ 分别为前向/后向 frontier 候选点，来源限定的连接下界为

$$
LB(p,q)=\max\{g_F(p)+g_B(q),\,f_F(p),\,f_B(q)\}.
$$

当前最好连接解代价为 $C_{\mathrm{best}}$ 时，只要仍有候选满足 $LB(p,q)<C_{\mathrm{best}}$ 就继续扩展；只有所有未扩展候选的可证明下界都不小于 $C_{\mathrm{best}}$ 才能终止。书中条件化的双向 A* 方案可选择 $f_2(n)=\max\{2g(n),\,g(n)+h(n)\}$，其保证依赖书中对应的代价、启发式和终止假设，不能推广为任意双向 A* 首次相遇即最优。
- **易错点：** BFS 在非单位代价上仍声称最优；DFS 无环检测；UCS 按深度而不是累计路径代价排序。

### Greedy and A* Search

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-Artificial Intelligence A Modern Approach 4th (Stuart Russell & Peter Norvig).pdf`

- **核心概念：** greedy best-first 使用 $h(n)$，A* 使用 $f(n)=g(n)+h(n)$，其中 $g$ 是已走代价、$h$ 是到目标估计。
- **性质：** $h$ admissible（不高估真实剩余代价）时 A* 树搜索最优；图搜索还通常需要 consistent $h$，即 $h(u)\le c(u,v)+h(v)$。
- **完备性与复杂度：** 在有限分支、有限启发式值和边代价有正下界时 A* 完备；最坏时间和空间仍可能指数级，通常扩展所有 $f(n)<C^*$ 的节点以及部分与 $C^*$ 相等的节点。启发式越接近真实代价通常扩展越少，但计算启发式本身也有成本。
- **启发式设计：** admissibility 包括 $0\le h(n)\le h^*(n)$；若启发式是 relaxed problem 的精确未来代价，通常可得到 admissible heuristic，并在相应松弛转移满足一致性时得到 consistent heuristic。
- **Weighted A*：** 使用 $f_\epsilon(n)=g(n)+\epsilon h(n)$，$\epsilon\ge1$，以更多估计代价换取较少扩展。在 admissible heuristic、标准终止和图/树搜索条件下，返回代价满足 $C\le\epsilon C^*$；该保证依赖这些条件。
- **图搜索条件：** 不一致启发式下，发现已关闭状态的更低代价路径时必须允许 reopen；不能把“consistent 时不 reopen”推广为所有 admissible heuristic。landmark 的具体公式因原书 OCR 损坏且未核实为 admissible lower bound，本清单不写入。
- **易错点：** 把 greedy 的局部选择当作最优保证；A* 只按 $h$ 排序；不一致启发式下关闭节点后不重新打开。

### Admissibility, Consistency and Optimality

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-Artificial Intelligence A Modern Approach 4th (Stuart Russell & Peter Norvig).pdf`

- **核心概念：** admissibility 是节点级不高估，consistency 是边上的三角不等式；consistency 蕴含 admissibility（在 $h(goal)=0$ 时）。
- **证明思路：** 沿任意路径累加 consistency 得到 $h(n)\le h^*(n)$；A* 取最小 $f$ 时，最优路径上的 frontier 节点保证不会被次优目标先取出。
- **易错点：** 把启发式低估目标代价与低估路径总代价混淆；没有说明树搜索/图搜索；忽略 tie-breaking 对扩展数量的影响。

### Search Reweighting, Parallel and Limited-Fringe A*（题单补充/非 PDF 明列）

**题单映射：** `AI22F-1`, `AI22F-2`, `AI24F-1.2`, `PER20S-AI3`, `PER22F-2`, `ML-BANK-16`。

- **Potential reweighting：** 对从起点 $s$ 到节点 $n$ 的路径，取

$$
d_{ij}^{\mathrm{Greedy}}=h(j)-h(i).
$$

路径累计假想代价望远镜相消为 $h(n)-h(s)$，所以固定起点时 UCS 的优先级顺序等同于 Greedy 的 $h(n)$ 顺序。该构造可能产生负的假想边，因此在要求 UCS 边代价非负时只能作为 ordering equivalence，不能直接套用非负边实现。取

$$
d_{ij}^{A^*}=c_{ij}+h(j)-h(i),
$$

累计值为 $g(n)+h(n)-h(s)=f(n)-h(s)$，所以排序等同于 A*；consistency $h(i)\le c_{ij}+h(j)$ 恰好保证 $d_{ij}^{A^*}\ge0$。
- **Consistency proof：** 标准条件是对每条边 $u\to v$ 有 $h(u)\le c(u,v)+h(v)$，并令目标 $h=0$。若 $g(v)=g(u)+c(u,v)$，则

$$
f(v)=g(v)+h(v)\ge g(u)+h(u)=f(u),
$$

所以 $f$ 沿路径不下降；沿到目标的路径累加还得 $h(u)\le h^*(u)$。在有限分支、边代价有正下界、弹出时做目标测试且图搜索不 reopen 的条件下，设首个弹出的目标代价为 $C>C^*$。最优路径上第一个仍在 open 的节点 $n$ 满足 $f(n)=g(n)+h(n)\le C^*$，而目标有 $f(G)=g(G)=C$，与选择最小 $f$ 矛盾。因此首个弹出目标最优；一致性使关闭状态无需 reopen。
- **Parallel A* safe return：** 在有限状态空间、consistent $h$ 和共享 fringe 的同步语义下，所有 worker 的生成节点必须先写回 fringe；只有当没有 pending/busy expansion 还能生成更小 $f$ 的节点时，候选目标才可返回。题目四种 `Should-Return` 的分类为：

| implementation | complete | optimal |
| --- | --- | --- |
| I: `return true` | yes | no |
| II: `return ALL-IDLE(workers)` 且不 reinstate 候选 | no | no |
| III: reinsert 后等待 `ALL-IDLE` | yes | yes |
| IV: wait、reinsert，再比较候选与当前最小 fringe $f$ | yes | yes |

I 可能在忙 worker 生成更便宜目标前提前返回；II 可能丢掉仍在处理时取出的唯一目标；III/IV 通过 reinsertion 和同步等待避免丢解或提前返回。
- **Limited-fringe A*：** 若 $h=h^*$，则 $f(n)=g(n)+h^*(n)$ 是经过 $n$ 的最便宜完整解代价，保留最小的一个 fringe 节点即足够，故最小正容量为 $M=1$。在通常的 $0\le h\le h^*$ 和不同优先级满足 $|f(u)-f(v)|\ge\varepsilon$ 时，$M=\lceil h^*(s)/\varepsilon\rceil$ 能保留一条最优路径 frontier；$M=\lceil h(s)/\varepsilon\rceil$ 一般不安全，因为 $h(s)$ 可能远小于最优解代价。若对每个生成节点都有有限完成代价且 $h(n)\ge h^*(n)-d$，则所有可能排在最优 frontier 前的 $f$ 值落在宽度 $d$ 的区间内，$M=\lfloor d/\varepsilon\rfloor+1$ 足以保留该 frontier。若存在 $h^*(n)=\infty$ 的 dead-end，有限下界失效，必须排除该情形或另给 dead-end 处理界。
- **模型边界：** DFS 与 A* 没有“总是扩展更少/更多”的普遍支配关系；A* 可在 occupancy grid、state lattice 或 sampled motion graph 等有限/离散化机器人抽象上运行，保证相对于该抽象成立。BFS 允许零成本边时，仍需有限分支、有限目标深度以及 graph-search 的 duplicate/zero-cost-cycle 处理；零成本本身不保证所有完备性或代价最优结论。Rook 可在同一直线一次移动任意多个空格，因此 Manhattan distance 可能高估 move count（同一空行相隔七格时真实代价为 $1$ 而 Manhattan distance 为 $7$），不是一般 admissible heuristic。

### Minimax and Alpha-Beta（题单补充/非官方 PDF 明列）

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**题单映射：** `AI24F-1.1`。

- **假设与目标：** 在有限、确定性、轮流行动、完全信息、零和博弈中，MAX 最大化自身效用，MIN 最小化同一效用。minimax 递推为

$$
V(s)=
\begin{cases}
U(s),&s\text{ 为终止状态},\\
\max_a V(T(s,a)),&s\text{ 为 MAX 状态},\\
\min_a V(T(s,a)),&s\text{ 为 MIN 状态}.
\end{cases}
$$

- **Alpha-Beta：** 从 $\alpha=-\infty,\beta=+\infty$ 开始；MAX 节点更新 $\alpha\leftarrow\max(\alpha,v)$，MIN 节点更新 $\beta\leftarrow\min(\beta,v)$。当 $\alpha\ge\beta$ 时，剩余兄弟分支不可能改变祖先决策，可以剪枝；剪枝结果与完整 minimax 相同。
- **复杂度：** 分支因子为 $b$、搜索深度为 $m$ 时，完整 minimax 和 Alpha-Beta 最坏时间均为 $O(b^m)$；理想子节点排序时 Alpha-Beta 约为 $O(b^{m/2})$，深度限制搜索还依赖叶节点评价函数。MCTS/UCT 虽出现在该书章节，但当前题单没有对应考点，本轮不纳入正式知识清单。

### Beyond Classic Search

**PDF 原文：** beyond classic search (AI Book Chapter 4).

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **核心概念：** local search 直接在候选解空间移动，适合优化而不需要保留完整路径；online search 在未知环境中边探索边决策；随机或对抗环境需要扩展状态和效用定义。
- **方法：** hill climbing 只保留当前候选并移动到更优邻居，可能停在 local maximum、plateau 或 ridge；random restart 改善覆盖率，但不提供有限运行时间内的完备性或全局最优保证。对能量 $E$ 最小化时，simulated annealing 对变差移动 $E(j)>E(i)$ 以 $\exp(-(E(j)-E(i))/(kT))$ 的概率接受；高温促进探索、低温趋向低能量状态，有限 schedule 不保证全局最优，理论收敛还需高初温、充分混合和足够慢的降温。local beam search 保留 $k$ 个候选并选择其后继中最好的 $k$ 个；genetic algorithm 按 fitness 选择个体，通过 reproduction/crossover 和 mutation 产生下一代。
- **不确定动作与部分可观测：** AND--OR search 中 OR 节点由 agent 选择动作，AND 节点要求覆盖环境的每个可能结果；有效解是所有叶子均为目标状态的条件计划。belief state 是与动作--观测历史相容的物理状态集合（概率模型中也可为分布），动作通过转移模型更新它，新的观测再将其限制到相容状态。
- **Cross-Entropy Method：** CEM 为完整 action sequence 的参数化分布采样，评估并选取 elite sequences，再用 elite 样本更新分布。一次生成并评分完整序列属于 open-loop；若每次只执行首动作、观察新状态后重新运行 CEM，则是 closed-loop。迭代次数大本身不保证随机环境中的全局最优，因为仍受 rollout 噪声、有限样本和分布参数化限制。
- **假设与代价：** 局部方法不保证全局最优，可能陷入 local maxima、plateau 或 ridge；在线搜索还承担探索成本。
- **易错点：** 将启发式搜索的完备/最优保证套到 local search；温度、随机重启和邻域定义未说明；忽略可观测性和环境反馈。

## Reinforcement Learning

### Markov Decision Process Definition

**PDF 原文：** 3) Reinforcement learning (RL book 2nd Ch.3-4, 6-7): definition of MDP, policy iteration, value iteration, TD-learning, Q-learning, SARSA, and n-step bootstrapping.

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_2.pdf`

**PDF Reference：** [RL book] Reinforcement Learning: An Introduction (Second edition). Richard Sutton and Andrew Barto.

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **定义：** MDP 由 state 集合 $\mathcal S$、action 集合 $\mathcal A(s)$、联合 transition/reward dynamics $p(s',r\mid s,a)$ 和 discount $\gamma$ 定义；trajectory 按 $S_0,A_0,R_1,S_1,\ldots$ 记号展开。
- **Markov 条件：** 对 MDP，给定当前 state/action 后，下一 state/reward 与更早历史条件独立：

$$
\Pr(S_{t+1},R_{t+1}\mid S_{0:t},A_{0:t})
=\Pr(S_{t+1},R_{t+1}\mid S_t,A_t).
$$

policy $\pi(a\mid s)=\Pr(A_t=a\mid S_t=s)$ 指定动作分布；$\gamma\in[0,1)$ 适用于 continuing discounted task，episodic task 也可使用 $\gamma=1$ 并令 terminal value 为零。
- **Planning 与 RL：** value/policy iteration 和 MDP-LP 使用已知 transition/reward model，属于 model-based planning；model-free RL 从交互中的 state/action/reward/transition 直接学习 value 或 policy，不要求预先给出 $P$。
- **预测与控制：** passive RL 在固定 policy 下估计 $V^\pi$；active RL 在学习过程中选择动作以改进 policy。直接从轨迹估计 value 属于 model-free 方法；估计 $P$ 和 $R$ 后再规划或评估属于 model-based 方法。

### Rewards, Returns and Policies

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **核心概念：** episodic task 在 terminal time $T$ 的 return 为

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^kR_{t+k+1},
$$

continuing discounted task 使用相应的无限折扣和；目标是最大化期望 return。
- **公式/性质：** policy value $V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]$，action value $Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a]$；$V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$。最优值满足 $V^*(s)=\max_\pi V^\pi(s)$、$Q^*(s,a)=\max_\pi Q^\pi(s,a)$。

### Bellman Equations

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **核心概念：** Bellman expectation equation 将 value 分解为即时奖励加下一状态 value；Bellman optimality equation 对动作取最大。
- **公式：** 令

$$
p(s',r\mid s,a)=\Pr(S_{t+1}=s',R_{t+1}=r\mid S_t=s,A_t=a),
\qquad \sum_{s',r}p(s',r\mid s,a)=1.
$$

这里 $p$ 是联合的 transition/reward 分布，$r$ 是该分布中的 realized reward 值。Bellman expectation equation 为

$$
V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\left[r+\gamma V^\pi(s')\right],
$$

$$
Q^\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)\left[r+\gamma\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')\right].
$$

Bellman optimality equations 将 policy averaging 换为 maximization：

$$
V^*(s)=\max_a\sum_{s',r}p(s',r\mid s,a)\left[r+\gamma V^*(s')\right],
$$

$$
Q^*(s,a)=\sum_{s',r}p(s',r\mid s,a)\left[r+\gamma\max_{a'}Q^*(s',a')\right],
\qquad V^*(s)=\max_aQ^*(s,a).
$$

若下一状态为 terminal，所有 bootstrap 项均取零。若使用期望奖励 $R(s,a)$ 或 $R(s,a,s')$，它们分别由上述联合分布求和得到，不能与 realized reward 的记号混用。
- **DP convention：** Sutton--Barto Chapter 4 的 episodic gridworld 可采用 undiscounted backup $r+v(s')$，终止状态值为零且需要 eventual termination/proper-task 条件；统一 discounted convention 使用 $r+\gamma v(s')$、$0\le\gamma<1$。两种 convention 不能无说明混写。DP backup 对模型中的 $(s',r)$ 求期望，TD 则从实际采样的 transition 做 sampled bootstrap。
- **收敛性质：** 当 $0\le\gamma<1$ 时，Bellman optimality operator 是 sup-norm 下的 $\gamma$-contraction；若 $\|V_k-V_{k-1}\|_\infty\le\varepsilon$，则 $\|V_k-V^*\|_\infty\le\gamma\varepsilon/(1-\gamma)$。Sutton--Barto Chapter 4 的 episodic gridworld 也可使用 undiscounted backup $r+v(s')$，此时终止状态值为零并需满足 eventual termination/proper-task 条件。

### Policy Iteration

**PDF 原文：** policy iteration

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **核心概念：** policy iteration 交替进行 policy evaluation 和 policy improvement。
- **步骤：** 固定 policy 的 evaluation 满足 $V^\pi=r^\pi+\gamma P^\pi V^\pi$，在逆存在时 $V^\pi=(I-\gamma P^\pi)^{-1}r^\pi$；随后令
  $\pi_{\mathrm{new}}(s)\in\arg\max_a Q^\pi(s,a)$。在有限 MDP 中，若 evaluation 是精确的且改进后的 policy 与原 policy 相同，则该 policy 为最优 policy；近似 evaluation 时应将交替过程视为 generalized policy iteration，而不能仅凭一次不变断言精确最优。作为 supplemental MDP connection，最优值也可由 $\min_V\sum_sV(s)$ 表示，约束为 $V(s)\ge\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V(s')]$ 对所有 $(s,a)$ 成立。
- **复杂度/边界：** evaluation 可解线性方程或迭代；每次 improvement 扫描状态动作，表格规模为 $O(|S||A|)$。

### Value Iteration

**PDF 原文：** value iteration

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_2.pdf`

- **核心概念：** value iteration 直接反复应用 Bellman optimality operator：$V_{k+1}=T^*V_k$。
- **公式/性质：** 在 $\gamma<1$ 下 $T^*$ 满足 $\|T^*V-T^*U\|_\infty\le\gamma\|V-U\|_\infty$，因此 $\|V_k-V^*\|_\infty\le\gamma^k\|V_0-V^*\|_\infty$；最终由 greedy extraction 得到 policy。若近似值函数 $V$ 满足 $\|V-V^*\|_\infty\le\lambda$，其 greedy policy 在标准折扣 MDP 下满足 $\|V^{\pi_V}-V^*\|_\infty\le2\gamma\lambda/(1-\gamma)$。
- **更新日程：** asynchronous/in-place DP 一次更新一个 state；prioritized sweeping 优先更新 Bellman residual 大的 state 并使用 predecessor 信息；real-time DP 只备份当前运动相关的 state。这些是表格 DP 的更新策略，不等同于神经网络近似保证。

### Dynamic Programming, Monte Carlo and Temporal-Difference Comparison

DP、Monte Carlo (MC) 与 TD 都利用 return 的递推关系，但所需模型、target 和更新时间不同：

| 方法 | 模型 | target / backup | 更新时间 |
| --- | --- | --- | --- |
| DP | 已知 transition/reward model | 对 Bellman 方程中的所有后继求期望，并从当前值 bootstrap | sweep 或 state backup 时 |
| MC | 不需要 model | 完整 episodic return $G_t$，不 bootstrap | episode 终止、完整 return 可得后 |
| TD(0) | 不需要 model | 单个采样 transition 的 $R_{t+1}+\gamma V(S_{t+1})$，从当前值 bootstrap | 观察到下一状态和奖励后立即 |

DP 是对 Bellman 分解作完整 model expectation；TD 从同一 one-step 方程采样一个后继并 bootstrap；MC 直接采样完整 return identity，不 bootstrap。标准 MC prediction 以 episodic return 为 target，continuing task 需另行规定截断或折扣回报。对应的表格更新为

$$
V(S_t)\leftarrow V(S_t)+\alpha\left[G_t-V(S_t)\right]\quad\text{(MC)},
$$

$$
V(S_t)\leftarrow V(S_t)+\alpha\left[R_{t+1}+\gamma V(S_{t+1})-V(S_t)\right]\quad\text{(TD(0))}.
$$

n-step return 在 $n=1$ 时退化为 TD(0)，在 $n$ 达到 episode 长度时退化为 MC。

### Temporal-Difference Learning

**PDF 原文：** TD-learning

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **核心概念：** TD learning 用一步 bootstrap target 更新 value，不必等 episode 结束，也不需要完整 transition model。
- **公式：** 令 $d_t=1$ 表示 $S_{t+1}$ 为 terminal，否则 $d_t=0$。TD(0) 的误差和更新为

$$
\delta_t=R_{t+1}+\gamma(1-d_t)V_t(S_{t+1})-V_t(S_t),\qquad
V_{t+1}(S_t)=V_t(S_t)+\alpha\delta_t.
$$

TD($\lambda$) 的 tabular accumulating trace 以 $e_{-1}(s)=0$ 初始化，在每个 episode 的 transition 上递推

$$
e_t(s)=\gamma\lambda e_{t-1}(s)+\mathbf 1\{s=S_t\},\qquad
V_{t+1}(s)=V_t(s)+\alpha\delta_t e_t(s)\quad\text{for every }s.
$$

终止 transition 使用 $\delta_t=R_{t+1}-V_t(S_t)$，完成该次更新后将所有 $e_t(s)$ 清零再开始下一 episode；$\lambda=0$ 退化为 TD(0)。
- **表格形式：** 在 finite tabular MDP、bounded rewards 和适当 stochastic-approximation 条件下，TD prediction 使用采样轨迹估计对应 policy value；terminal transition 不 bootstrap。

### Q-Learning

**PDF 原文：** Q-learning

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **核心概念：** Q-learning 是 off-policy control，学习 greedy optimal action value，即行为策略可以探索而 target 使用最大动作。
- **Bellman 到算法：** Bellman optimality equation 可写为

$$
Q^*(s,a)=\mathbb E\left[R_{t+1}+\gamma\max_{a'}Q^*(S_{t+1},a')\mid S_t=s,A_t=a\right].
$$

对一条 observed transition，用 sample reward/next state 代替条件期望、用当前 $Q_t$ 代替未知 $Q^*$，并令 $d_t=1$ 表示 next state terminal，得到 sampled target

$$
Y_t=R_{t+1}+\gamma(1-d_t)\max_{a'}Q_t(S_{t+1},a').
$$

令估计值向该 target 作 stochastic-approximation，即得到

$$
\delta_t=Y_t-Q_t(S_t,A_t),\qquad
Q_{t+1}(S_t,A_t)=Q_t(S_t,A_t)+\alpha\delta_t.
$$

终止时 $Y_t=R_{t+1}$，不访问或 bootstrap 终止状态的动作值。
- **Expected Sarsa：** 用目标 policy 的下一动作期望替换采样动作。令 $d_t=1$ 表示 next state terminal，target 为 $R_{t+1}+\gamma(1-d_t)\sum_{a'}\pi(a'\mid S_{t+1})Q(S_{t+1},a')$；终止时该期望项为零。若 $\pi$ 是行为 policy 则为 on-policy；使用不同 target policy 时为 off-policy。
- **表格收敛条件：** 在 finite tabular MDP、bounded rewards、每个 state-action pair 无限访问，并对每个 $(s,a)$ 满足 $\sum_t\alpha_t(s,a)=\infty$、$\sum_t\alpha_t(s,a)^2<\infty$ 等标准 stochastic-approximation 条件时，Q-learning 收敛到 $Q^*$。

### Linear Q Approximation and Semi-Gradient Update（题单补充/非 PDF 明列）

**题单映射：** `AI22F-4`。

- **参数化与目标：** 对题目给定的 $Q_w(s,a)=w_0+w_1s+w_2a$，令 $\phi(s,a)=(1,s,a)^T$，则 $Q_w(s,a)=w^T\phi(s,a)$。对一条 sampled transition 定义 $d_t=1$ 当 next state terminal，否则为 $0$，并把 bootstrap target 视为 stop-gradient：

$$
y_t=\operatorname{sg}\!\left(R_{t+1}+\gamma(1-d_t)\max_{a'}Q_{w_t}(S_{t+1},a')\right),
$$

因此 $d_t=1$ 时 $y_t=R_{t+1}$。题目所写的单样本 TD loss 是

$$
L_t(w)=\frac12\left(Q_w(S_t,A_t)-y_t\right)^2,
$$

其中 $y_t$ 用当前参数计算后固定；它是 sampled Q-learning target，不是把目标网络项对 $w$ 完整求导的 objective。
- **Semi-gradient update：**

$$
\nabla_wL_t=\left(Q_w(S_t,A_t)-y_t\right)\phi(S_t,A_t),\qquad
w\leftarrow w+\alpha\left(y_t-Q_w(S_t,A_t)\right)\phi(S_t,A_t).
$$

由于 $Q_w(s,\mathrm{Roll})-Q_w(s,\mathrm{Stop})=w_2(a_{\mathrm{Roll}}-a_{\mathrm{Stop}})$ 与 $s$ 无关，该线性参数化不能表达题目中在不同状态切换最优动作的策略。

### SARSA

**PDF 原文：** SARSA

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **核心概念：** SARSA 是 on-policy control，更新五元组 $(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})$，target 使用行为策略实际选择的下一动作。
- **公式：** 令 $d_t=1$ 表示 next state terminal，则

$$
\delta_t=R_{t+1}+\gamma(1-d_t)Q(S_{t+1},A_{t+1})-Q(S_t,A_t),
$$

并更新 $Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\delta_t$；若终止，不需要定义或访问 $A_{t+1}$。SARSA 常配合 $\epsilon$-greedy policy。
- **表格条件与比较：** 在 finite tabular MDP、bounded rewards、行为 policy 充分访问 state-action、Robbins--Monro 步长和标准 stochastic-approximation 条件下，SARSA 具有相应的表格收敛结论。SARSA 的 target 使用行为策略实际选择的动作，Q-learning 的 target 使用 greedy maximum。

### n-Step Bootstrapping

**PDF 原文：** n-step bootstrapping.

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2020-[Book]-Reinforcement Learning An Introduction 2nd (Richard S. Sutton & Andrew G. Barto).pdf`

- **核心概念：** n-step return 在真实奖励与 bootstrap value 之间折中，使用未来 $n$ 步奖励再估计尾部。
- **公式：** 若 episode 在时刻 $T$ 终止且 $t+n<T$，在时刻 $t+n$ 可用的 pre-update value table 记为 $V_{t+n-1}$，标准 n-step target 为

$$
G_{t:t+n}=R_{t+1}+\gamma R_{t+2}+\cdots+\gamma^{n-1}R_{t+n}+\gamma^nV_{t+n-1}(S_{t+n}).
$$

更新使用同一张 pre-update 表，例如

$$
V_{t+n}(S_t)=V_{t+n-1}(S_t)+\alpha\left[G_{t:t+n}-V_{t+n-1}(S_t)\right].
$$

若 $t+n\ge T$ 或 episode 更早终止，则 bootstrap tail 为零，target 是截至终止的完整 episodic return $G_t$。$n=1$ 是 TD(0)，$n$ 增大趋近 Monte Carlo endpoint。
- **n-step Sarsa 与 off-policy：** action-value return 将尾项换为 pre-update $Q_{t+n-1}(S_{t+n},A_{t+n})$，并更新 $Q(S_t,A_t)$；若 $S_{t+n}$ 为 terminal，则不访问 $A_{t+n}$ 且尾项为零。state-value 更新使用 $\rho_{t:t+n-1}=\prod_{k=t}^{t+n-1}\frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)}$；action-value 更新不修正当前被学习的动作，使用 $\rho_{t+1:t+n}=\prod_{k=t+1}^{t+n}\frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)}$。behavior policy 必须覆盖 target policy 的正概率动作。Expected Sarsa 的最终 action 已被 policy expectation 平均，因此省略最后 action 的 ratio。

### Preference-Based Reinforcement Learning（题单补充/非 PDF 明列）

**题单映射：** `AI24F-2.2`。

- **Bradley--Terry 偏好与传递性：** 对轨迹回报

$$
R(\tau)=\sum_{(s_t,a_t)\sim\tau}\gamma^t r(s_t,a_t),
$$

Bradley--Terry 模型为

$$
P(\tau_1\succ\tau_2)=\frac{e^{R(\tau_1)}}{e^{R(\tau_1)}+e^{R(\tau_2)}}.
$$

因为 $P(\tau_i\succ\tau_j)>1/2$ 当且仅当 $R_i>R_j$，两个 pairwise 概率均超过 $1/2$ 时回报排序给出偏好传递性。令 $x_i=e^{R_i}>0$，还可由通分得到

$$
P(\tau_1\succ\tau_3)\le P(\tau_1\succ\tau_2)+P(\tau_2\succ\tau_3),
$$

因为右侧减左侧的分子为 $x_1^2x_2+x_1x_2x_3+x_1x_3^2+x_2^2x_3\ge0$，分母为正。
- **Discounted concatenation：** 若三条轨迹都有 $n+1$ 个 state--action 对、$R_1>R_2>R_3\ge0$ 且 $0\le\gamma\le1$，则

$$
R(\tau_1\circ\tau_2)=R_1+\gamma^{n+1}R_2.
$$

所以拼接轨迹严格优于 $\tau_2,\tau_3$，并且至少与 $\tau_1$ 持平；当 $\gamma>0$ 且 $R_2>0$ 时对 $\tau_1$ 也严格更优。
- **Terminal-reward Q propagation：** 对四步示范轨迹，只有最后一个 state--action 对收到 terminal reward $r$，且终止状态不 bootstrap。在沿固定示范路径传播、没有更高旁支动作的条件下，

$$
Q(s_3,a_3)=r,\qquad Q(s_2,a_2)=\gamma r,\qquad
Q(s_1,a_1)=\gamma^2r,\qquad Q(s_0,a_0)=\gamma^3r.
$$

完整 Q-learning 仍在每个后继状态取动作最大值；若存在更高旁支，上述等式只表示示范动作沿该路径的回报，不能自动代表最优 $Q$。
- **偏好不保证轨迹跟随：** 取 $0<\gamma<1$，示范动作 $a_1$ 从 $s_1$ 两步后得到 $r>0$，故 $Q(s_1,a_1)=\gamma^2r$；另有动作 $a'$ 一步到达终点并得到 $\gamma^2r<r'<r$。则 $Q(s_1,a')=r'>Q(s_1,a_1)$，贪心策略在 $s_1$ 偏离示范轨迹，同时

$$
Q(s_0,a_0)\ge\gamma r'>\gamma^3r=R(\tau).
$$

因此终端轨迹回报的偏好排序本身不保证每个中间状态都跟随偏好轨迹；需要额外的动作覆盖、行为约束或逐步奖励等条件。

### Exploration and Exploitation

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_1.pdf`

- **核心概念：** exploitation 选择当前估计最优动作，exploration 收集不确定动作的信息；两者平衡决定学习速度和最终策略。
- **方法：** $\epsilon$-greedy、softmax/Boltzmann、optimistic initialization、UCB 和随机策略是常见选择；GLIE 要求 state-action 对得到无限次探索，同时 policy 在极限上变为 greedy。Boltzmann exploration 为

$$
\pi(a\mid s)=\frac{\exp(Q(s,a)/\tau)}{\sum_{a'}\exp(Q(s,a')/\tau)}.
$$

当 $\tau\to0^+$ 时趋近 greedy，当 $\tau\to\infty$ 时趋近均匀分布；常见退火方向是训练早期较高温度、后期逐渐降低。

### Explicit PER Neural-RL Supplements（题单补充/非 PDF 明列）

**题单映射：** `PER22F-17`, `PER22F-18`, `PER23S-RL-OPT1`, `PER23S-RL-OPT2`, `PER23S-RL-OPT4`。

- **DQN：** DQN 是以神经网络 $Q_\theta(s,a)$ 近似动作价值的 off-policy Q-learning；行为策略可以是 $\epsilon$-greedy 或 replay buffer 中的旧策略，而 target 使用 greedy maximum。令 $m_t$ 表示 next state 是否终止、$\theta^-$ 为冻结 target-network 参数，则

$$
y_t=r_{t+1}+\gamma(1-m_t)\max_{a'}Q_{\theta^-}(s_{t+1},a'),\qquad
L(\theta)=\frac12\mathbb E_{\mathcal D}\left[(y_t-Q_\theta(s_t,a_t))^2\right].
$$

把 $y_t$ 当作 stop-gradient，$\delta_t=y_t-Q_\theta(s_t,a_t)$ 时半梯度更新为

$$
\theta\leftarrow\theta+\eta\,\delta_t\nabla_\theta Q_\theta(s_t,a_t).
$$

target network 只周期性同步或按题设规则更新；这里不展开 Double/Dueling 等变体。
- **REINFORCE：** 对参数无关的初始状态和环境转移，轨迹概率为

$$
p_\theta(\tau)=\rho(s_1)\prod_t\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t).
$$

令 $G(\tau)=\sum_t r(s_t,a_t)$，用 $\nabla p=p\nabla\log p$ 得

$$
\nabla_\theta J(\theta)=\mathbb E_\tau\left[G(\tau)\nabla_\theta\log p_\theta(\tau)\right]
=\mathbb E_\tau\left[\sum_tG(\tau)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
$$

利用因果性可将第 $t$ 项替换为 reward-to-go，并减去只依赖 $s_t$ 的 baseline 而不改变期望。
- **DDPG 与 MBRL 边界：** DDPG 是连续动作的 off-policy deterministic actor--critic：actor $\mu_\theta(s)$ 输出动作，critic $Q_\phi(s,a)$ 评估动作，令 $d_t=1$ 表示 next state terminal，常用

$$
y_t=r_{t+1}+\gamma(1-d_t)Q_{\phi^-}(s_{t+1},\mu_{\theta^-}(s_{t+1}))
$$

训练 critic，并沿 $\nabla_aQ_\phi(s,a)\,\nabla_\theta\mu_\theta(s)$ 更新 actor。MBRL（model-based reinforcement learning）先学习或给定模型 $\widehat T(s'\mid s,a)$、$\widehat R(s,a)$，再用模型规划、评估策略或生成模拟轨迹；真实交互昂贵且模型足够准确时有价值，模型偏差会使长 rollout 失真。以上只覆盖题单回忆中明确的 DQN、DDPG、MBRL；`PER23S-RL-OPT3` 的 MCN 仅保留未知缩写，不作未经核实的展开。

## Regression, Probability Models and Learning Theory（题单补充/非 PDF 明列）

### Linear and Logistic Regression

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_2.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

**外部网页来源：** https://hml.boyuai.com/books/chapter5#53-%E8%BE%93%E5%85%A5%E7%89%B9%E5%BE%81%E4%B8%8E%E7%9B%B8%E4%BC%BC%E5%BA%A6

- **核心概念：** supervised learning 从输入--输出样本 $(x_i,y_i)$ 学习预测函数；classification 输出有限类别，regression 输出连续值或向量。linear regression 建模连续响应 $y\approx Xw$；logistic regression 建模 $P(y=1\mid x)=\sigma(w^Tx)$。给定观测样本时，达到最小经验损失的函数不一定唯一。
- **公式/方法：** OLS 解 $\hat w=(X^TX)^{-1}X^Ty$（满列秩时）；logistic negative log-likelihood 用梯度或 Newton/IRLS 优化，$\nabla\ell=X^T(p-y)$。
- **线性/岭回归的核矩阵表示：** 设 $n$ 个训练样本 $x_i\in\mathbb R^d$ 为列向量，$X\in\mathbb R^{n\times d}$ 的第 $i$ 行为 $x_i^T$，$y\in\mathbb R^n$，测试输入 $x\in\mathbb R^d$。对

$$
\min_w\ \|Xw-y\|_2^2+\lambda\|w\|_2^2,
$$

定义 $K=XX^T\in\mathbb R^{n\times n}$、$k(x)=Xx=(x_1^Tx,\ldots,x_n^Tx)^T$。当 $\lambda>0$ 时，

$$
\begin{aligned}
w_\lambda&=(X^TX+\lambda I_d)^{-1}X^Ty,\\
(X^TX+\lambda I_d)^{-1}X^T&=X^T(XX^T+\lambda I_n)^{-1},\\
\alpha_\lambda&=(K+\lambda I_n)^{-1}y,\qquad w_\lambda=X^T\alpha_\lambda,\\
\widehat y&=K(K+\lambda I_n)^{-1}y,\\
\widehat f_\lambda(x)&=k(x)^T(K+\lambda I_n)^{-1}y.
\end{aligned}
$$

此时两侧矩阵均可逆。普通 OLS 对应 $\lambda=0$：$X^TX$ 可逆当且仅当 $X$ 满列秩，$K$ 可逆当且仅当 $X$ 满行秩；若相应正规方程矩阵奇异，取 Moore--Penrose 选择

$$
w_0=X^+y=X^TK^+y,\qquad \widehat y=KK^+y,\qquad \widehat f_0(x)=k(x)^TK^+y.
$$

该选择是最小范数最小二乘解，也是 $\lambda\downarrow0$ 的 ridge 极限；在秩亏导致解不唯一时，其他最小二乘解训练预测相同，但一般测试点预测未必唯一。
- **特征与正规方程：** 线性回归为 $f_{w,b}(x)=w^Tx+b$；将 $\tilde x=(x^T,1)^T$、$\theta=(w^T,b)^T$ 合并后，平方经验损失可写为 $N^{-1}\|X\theta-y\|_2^2$，满列秩时 $\widehat\theta=(X^TX)^{-1}X^Ty$。若 $X^TX$ 奇异，使用伪逆或稳定的 QR/SVD 最小二乘解；特征扩展可以使模型对原输入呈非线性，但仍线性于参数。
- **二分类与多分类函数：** 二分类可用 $\sigma(z)=1/(1+e^{-z})$，其中 $\sigma'(z)=\sigma(z)(1-\sigma(z))$，并令 $p(y=1\mid x)=\sigma(w^Tx+b)$；阈值 $1/2$ 时决策边界为 $w^Tx+b=0$。多分类用 $z=Wx+b$ 和 softmax；相关交叉熵公式见下条。

**外部网页来源：** https://hml.boyuai.com/books/chapter6#63-%E5%88%86%E7%B1%BB%E9%A2%98%E7%9A%84%E8%AF%84%E4%BB%B7%E6%8C%87%E6%A0%87

- **二分类混淆矩阵：** 对真实标签和阈值化预测，混淆矩阵为：

|  | 预测正类 | 预测负类 |
| --- | --- | --- |
| 真实正类 | TP（true positive，真阳性） | FN（false negative，假阴性） |
| 真实负类 | FP（false positive，假阳性） | TN（true negative，真阴性） |

TP、TN 是判对的样本，FP、FN 是判错的样本。令 $N=TP+TN+FP+FN$，则

$$
\operatorname{Accuracy}=\frac{TP+TN}{N},
\qquad
\operatorname{Recall}=\operatorname{TPR}=\frac{TP}{TP+FN},
\qquad
\operatorname{Precision}=\frac{TP}{TP+FP},
\qquad
\operatorname{FPR}=\frac{FP}{FP+TN}.
$$

Recall/TPR 是真实正类中被找出的比例，Precision 是预测为正类的样本中真正为正类的比例，FPR 是真实负类中被误判为正类的比例。
- **阈值与 ROC：** 设模型输出正类概率 $p(x)$，按 $p(x)\ge t$ 判为正类。降低阈值通常使 Recall/TPR 和 FPR 非减；提高阈值通常使二者非增。阈值降低时 FP 可能增多，Precision 可能下降，因此 Precision 不随阈值保证单调。ROC（receiver operating characteristic）曲线在不同阈值下绘制 $(\operatorname{FPR},\operatorname{TPR})$，横轴为 FPR、纵轴为 TPR；阈值从低到高时通常从 $(1,1)$ 走向 $(0,0)$，理想点为左上角 $(0,1)$。
- **F1：** F1 是 Precision 与 Recall 的调和平均：

$$
F_1=\frac{2\,\operatorname{Precision}\,\operatorname{Recall}}
{\operatorname{Precision}+\operatorname{Recall}}.
$$

若恰有一者为 $0$，则 $F_1=0$；两者均为 $0$ 时公式为 $0/0$，按常用实现约定取 $0$。F1 需要同时兼顾 Precision 与 Recall。
- **多分类：** $\operatorname{softmax}(z)_i=e^{z_i}/\sum_j e^{z_j}$，one-hot target 的 cross-entropy 为 $\ell_{\mathrm{CE}}(z,y)=-\sum_i y_i\log\operatorname{softmax}(z)_i=-\log\operatorname{softmax}(z)_y$。对固定 target distribution，cross-entropy 等于 target entropy 加 $D_{\mathrm{KL}}(p\|q)$。
- **替代损失：** 对标签 $y\in\{-1,+1\}$ 和 signed score $h(x)$，$0$--$1$ 损失为 $\mathbf 1\{yh(x)\le0\}$，hinge loss 为 $\max\{0,1-yh(x)\}$，logistic loss 为 $\log(1+e^{-yh(x)})$；$\exp(-yh(x))$ 是 exponential loss，不是 squared loss。
- **假设与代价：** OLS 的统计解释依赖线性、独立噪声和方差条件；Newton 每步需解 Hessian 系统，正则化可改善病态。
- **易错点：** logistic 输出当作线性概率；将相关性解释为因果；忘记截距或标签编码约定。

### Linear Smoothers and Conditional/Unconditional Error（题单补充/非 PDF 明列）

**题单映射：** `PER20S-AI4`。

- **线性权重：** 对 $\widehat f(x_0)=\sum_i\ell_i(x_0;X)y_i$，权重可依赖 design $X$ 但不依赖 labels。令增广特征 $\phi_i=(1,x_i^T)^T$、$\phi_0=(1,x_0^T)^T$、$\Phi$ 的行是 $\phi_i^T$，OLS 的权重为

$$
\ell_i(x_0;X)=\phi_0^T(\Phi^T\Phi)^{-1}\phi_i
$$

（秩亏时取伪逆）；k-NN 回归在 $k$ 个最近邻上取 $1/k$，其余取零。
- **两种误差分解：** 设 $m(X)=\sum_i\ell_i(x_0;X)f(x_i)$、$f_0=f(x_0)$，并假设独立噪声方差为 $\sigma^2$。给定 $X$，

$$
B(X)=m(X)-f_0,\qquad
\operatorname{Var}(\widehat f(x_0)\mid X)=\sigma^2\sum_i\ell_i^2,
$$

$$
\mathbb E[(\widehat f-f_0)^2\mid X]=B(X)^2+\sigma^2\sum_i\ell_i^2.
$$

无条件分解为

$$
\mathbb E[(\widehat f-f_0)^2]
=\bigl(\mathbb E_Xm(X)-f_0\bigr)^2
+\operatorname{Var}_X(m(X))
+\sigma^2\mathbb E_X\sum_i\ell_i^2.
$$

设计诱导的方差同时满足

$$
\mathbb E_X[B(X)^2]-\bigl(\mathbb E_XB(X)\bigr)^2=\operatorname{Var}_X(m(X)),
$$

即它是条件平方偏差的期望与无条件平方偏差的差，也是无条件方差相对于条件方差期望多出的项。

### Ridge Regression

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **目标函数：** ridge regression 在平方损失上加入 $\ell_2^2$ 惩罚：

$$
\widehat w_{\mathrm{ridge}}
=\arg\min_w\frac{1}{2N}\|Xw-y\|_2^2+\frac\lambda2\|w\|_2^2.
$$

当逆存在时，$\widehat w_{\mathrm{ridge}}=(X^TX/N+\lambda I)^{-1}X^Ty/N$。$\lambda>0$ 使 Hessian 正定并连续收缩系数，但通常不产生精确零系数；梯度更新后的 $w\leftarrow(1-\eta\lambda)w$ 是一种 weight-decay 实现。
- **约束与缩放：** 姚期智第 4 章还给出 $\min_w\|Xw-y\|_2^2$ subject to $\|w\|_2^2\le C$ 的约束形式。通过 Lagrange multiplier 可得到惩罚形式，但 $\lambda$ 与 $C$ 的对应依赖目标函数归一化、截距是否正则化和约束是否 active，不能声称与缩放无关的一一对应。

### Absolute-Loss Regression（题单补充/非 PDF 明列）

**题单映射：** `PER20S-MLI1`。

- **凸性：** 对每个样本，$w\mapsto|w^Tx_i-y_i|$ 是 affine function 经绝对值凸函数复合所得，有限和仍为 convex，因此 $\min_w\sum_i|w^Tx_i-y_i|$ 是凸优化。其 epigraph 形式

$$
\min_{w,t}\sum_i t_i\quad\text{s.t.}\quad
-t_i\le w^Tx_i-y_i\le t_i,\quad t_i\ge0
$$

是线性规划；残差为零处不可微不影响凸性。

### Learning Framework, Risk and Regularization

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **经验分布与风险：** 对观测 $z_1,\ldots,z_N$，经验分布为 $\widehat P_N=N^{-1}\sum_{i=1}^N\delta_{z_i}$；经验损失为 $\widehat L_S(h)=m^{-1}\sum_i\ell(h(x_i),y_i)$，population loss 为 $L_D(h)=\mathbb E_{(x,y)\sim D}[\ell(h(x),y)]$。训练、验证和测试样本均应视为来自总体分布的样本，目标是控制总体损失。
- **监督学习训练框架：** 姚期智第 3 章将训练集经验损失写为 $\widehat L_S(f)=N^{-1}\sum_{i=1}^N\ell(f(x_i),y_i)$；$0$--$1$ 损失适合表达分类正确性但不可导，回归常用 squared loss $\ell_{\mathrm{sq}}=(f(x_i)-y_i)^2$。优化只降低观测数据损失，泛化要求在未见数据上也保持低 population loss。
- **数据角色与交叉验证：** train/validation/test 都应来自同一 population distribution，但用途不同；validation 用于模型或超参数选择，最终应在全部 training data 上重训，test 保持未触碰。$k$-fold CV 在每折用其余 $k-1$ 折训练、留出一折评估并平均损失；预处理、特征选择和调参必须在训练折内拟合，避免 leakage。
- **来源边界：** 本章只归因 generic crowdsourcing/data labeling。Amazon Mechanical Turk/HIT 的专名定义来自现有题单/课程补充 `ML23M-QA-8`，不归因于姚期智第 3 章。
- **正则化：** explicit regularization 在目标中加入 penalty 或 constraint 以限制有效模型复杂度；implicit regularization 则来自优化过程、初始化、架构、参数化或数据结构对解的偏好。零训练损失或插值本身不保证泛化。
- **既有课程补充：** 1956 年 Dartmouth Summer Research Project 与 Mechanical Turk 的定义保留为其他既有课程/题单来源内容，不作为姚期智第 3 章内容。

### Generalized Linear Models

**Notebook 原文：** Andrew Ng Lecture 1。

- **定义：** 指数族分布可写为 $p(y;\eta)=b(y)\exp\left(\eta^TT(y)-a(\eta)\right)$。广义线性模型通常令自然参数按输入线性表示为 $\eta=\theta^Tx$，常见标量响应取 $T(y)=y$；线性的是自然参数或 link 的尺度，不意味着条件均值对 $x$ 必然线性。
- **方法：** 先确定响应分布及其 $b(y)$、$T(y)$、$a(\eta)$，再写出 $p(y\mid x,\theta)$ 并最大化条件似然或对数似然。

### Entropy and KL Divergence（题单补充/非 PDF 明列）

**题单映射：** `PER22F-5`, `PER23S-ML1`。

- **定义与公式：** 离散分布 $p=(p_1,\ldots,p_M)$ 的 Shannon entropy 为

$$
H(p)=-\sum_{i=1}^M p_i\log p_i.
$$

对分布 $P,Q$，

$$
D_{\mathrm{KL}}(P\|Q)=\sum_i p_i\log\frac{p_i}{q_i}
$$

（连续情形改为积分），且 $D_{\mathrm{KL}}(P\|Q)\ge0$，等号当且仅当 $P=Q$ 几乎处处；它一般不对称。
- **最大熵与高斯特例：** 令 $u_i=1/M$，由 $D_{\mathrm{KL}}(p\|u)=\log M-H(p)\ge0$ 得 $H(p)\le\log M$，均匀分布达到最大值。对一维高斯，

$$
D_{\mathrm{KL}}\!\left(\mathcal N(\mu_0,\sigma_0^2)\middle\|\mathcal N(\mu_1,\sigma_1^2)\right)
=\log\frac{\sigma_1}{\sigma_0}+\frac{\sigma_0^2+(\mu_0-\mu_1)^2}{2\sigma_1^2}-\frac12,
$$

所以题单方向的 $D_{\mathrm{KL}}(\mathcal N(0,1)\|\mathcal N(1,1))=1/2$。

### Naive Bayes, GDA and Graphical Models

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_2.pdf`

- **核心概念：** Naive Bayes 在给定类别时假设特征条件独立；GDA 用类别条件高斯分布；Bayesian network 用有向图表示条件独立，MRF 用无向图表示势函数。
- **公式/方法：** $P(y\mid x)\propto P(y)\prod_jP(x_j\mid y)$；GDA 的共享协方差产生线性决策边界，类别协方差不同可产生二次边界。
- **MRF 势函数与局部归一化：** 对无向图的 clique 集合 $\mathcal C$，势函数满足 $\psi_c(x_c)\ge0$，联合分布为

$$
p(x)=\frac1Z\prod_{c\in\mathcal C}\psi_c(x_c),
\qquad Z=\sum_x\prod_{c\in\mathcal C}\psi_c(x_c).
$$

给定其余变量时，局部条件只需归一化包含该变量的势：

$$
p(x_i\mid x_{-i})=
\frac{\prod_{c\ni i}\psi_c(x_c)}{\sum_{x_i'}\prod_{c\ni i}\psi_c(x_c\text{ with }x_i=x_i')}.
$$

连续变量把求和换成积分；$Z$ 必须有限且非零。
- **Bayesian network inference：** 有向无环图的联合分布分解为

$$
P(X_1,\ldots,X_n)=\prod_{i=1}^nP(X_i\mid\operatorname{pa}(X_i)).
$$

给定 evidence，d-separation 表示没有 active path、因而条件独立；variable elimination 反复因子化并求和消去 hidden variables，计算代价受 induced width/treewidth 影响。
- **Bayesian-network structure selection（题单映射：PER20S-AI5）：** 结构应按 held-out/cross-validation likelihood 估计未来 test performance，而非直接选择 training likelihood 最大者。Markov-equivalent DAGs 在 unrestricted CPT families 下表示同一 joint-distribution family，因此最大化后的 likelihood 相同。若 $S_2$ 是在保持无环前提下给 $S_1$ 增边得到的，$\Theta(S_1)\subseteq\Theta(S_2)$，所以最大化 training likelihood 不能下降；验证/test likelihood 不具有该单调性，新增自由度可能过拟合。
- **假设与代价：** 独立性是假设而非事实；图模型推断复杂度与树宽相关；零频率需要 smoothing。
- **易错点：** 将 marginal independence 和 conditional independence 混淆；把 GDA 与 logistic 的条件/生成方向混淆；忽略归一化。

**Notebook 原文：** Andrew Ng Lecture 2。

- **生成式与判别式：** discriminative model 直接学习 $p(y\mid x)$；generative model 学习 $p(x\mid y)$ 和 $p(y)$，再用 $p(y\mid x)=p(x\mid y)p(y)/p(x)$ 判别。
- **二分类 GDA：** $y\sim\operatorname{Bernoulli}(\Phi)$，且 $x\mid y=c\sim\mathcal N(\mu_c,\Sigma)$，两个类别共享协方差。对 $m$ 个样本，最大似然估计为

$$
\widehat\Phi=\frac1m\sum_{i=1}^m y^{(i)},\qquad
\widehat\mu_0=\frac{\sum_i(1-y^{(i)})x^{(i)}}{\sum_i(1-y^{(i)})},\qquad
\widehat\mu_1=\frac{\sum_i y^{(i)}x^{(i)}}{\sum_i y^{(i)}},
$$

$$
\widehat\Sigma=\frac1m\sum_{i=1}^m
\left(x^{(i)}-\widehat\mu_{y^{(i)}}\right)
\left(x^{(i)}-\widehat\mu_{y^{(i)}}\right)^T.
$$

共享协方差时 GDA 的 log-odds 对 $x$ 为线性函数；类别协方差不同时，决策边界一般为二次曲面。GDA 在高斯类条件分布近似成立时更数据高效，logistic regression 对分布假设较弱。
- **文本 Naive Bayes：** Bernoulli 模型用 $x\in\{0,1\}^{|V|}$ 表示词是否出现，并按文档估计 $p(x_j=1\mid y=c)$；multinomial event model 用文档中的 token 序列估计词 $k$ 在类别 $c$ 中的概率。两者均使用给定类别下的条件独立分解。若 $N_{k\mid c}$ 是类别 $c$ 中词 $k$ 的出现次数、$N_c$ 是该类全部 token 数，Laplace smoothing 为

$$
\widehat p(k\mid c)=\frac{N_{k\mid c}+1}{N_c+|V|}.
$$

Bernoulli 特征的计数按文档统计，似然同时包含出现和未出现因子；分母的类别数必须与参数化相符。

### Bayesian Inference: Full Bayes, MAP and ML

**Notebook 原文：** Andrew Ng Lecture 5。

- **后验与预测：** 对训练集 $S=\{(x^{(i)},y^{(i)})\}_{i=1}^m$，$p(\theta\mid S)\propto p(S\mid\theta)p(\theta)$，其中 $p(S\mid\theta)=\prod_i p(y^{(i)}\mid x^{(i)},\theta)$。Full Bayes 保留完整后验，并按

$$
p(y\mid x,S)=\int p(y\mid x,\theta)p(\theta\mid S)\,d\theta
$$

对参数不确定性积分。
- **点估计：** ML 取 $\widehat\theta_{\mathrm{ML}}=\arg\max_\theta p(S\mid\theta)$；MAP 取 $\widehat\theta_{\mathrm{MAP}}=\arg\max_\theta p(S\mid\theta)p(\theta)$。高斯先验 $p(\theta)\propto\exp(-\|\theta\|_2^2/(2\tau^2))$ 在对数后验中对应 $L_2$ 型正则项。
- **Full Bayes 的代价（题单映射：ML-BANK-7）：** Full Bayes 不选单个参数，而保留后验并对参数积分得到预测分布；归一化积分、预测积分或高维 posterior sampling 可能计算昂贵或不可解析，通常需要 MCMC、variational 或其他近似，并且结果依赖先验。ML/MAP 的点估计计算较便宜，但不传播参数不确定性。

### HMM and Gibbs-Related Methods

**PDF 原文：** `03_basic_machine_learning/materials/course_Artificial Intelligence (Yang Gao)/AI_cheatsheet_1.pdf`

- **核心概念：** HMM 由隐藏状态、transition 和 emission 组成；forward 算法计算边际 likelihood，Viterbi 求最可能状态序列，Gibbs sampling 逐变量从条件分布抽样。
- **复杂度/步骤：** forward recursion 可写为 $\alpha_t(s)=P(O_t\mid S_t=s)\sum_{s'}P(S_t=s\mid S_{t-1}=s')\alpha_{t-1}(s')$，初始化 $\alpha_1(s)=P(S_1=s)P(O_1\mid S_1=s)$；求和 $\alpha_T$ 得到观测 likelihood，Viterbi 将求和替换为最大化。$K$ 个状态、长度 $T$ 的 forward/Viterbi 约为 $O(TK^2)$，滚动存储可为 $O(K)$；直接枚举为 $O(TK^T)$。
- **抽样：** prior sampling 从 joint distribution 采样并计数；rejection sampling 丢弃与 evidence 不一致的样本；likelihood weighting 固定 evidence 并按 evidence likelihood 加权；Gibbs sampling 逐变量从给定其余变量的 conditional distribution 重采样。Gibbs 更新需 tractable full conditionals，收敛依赖通常的 irreducibility 和 aperiodicity 条件。
- **假设与代价：** HMM 的一阶 Markov 和条件独立假设决定复杂度；Gibbs 需要可达的 irreducible、aperiodic 链，混合可能很慢。
- **易错点：** forward 的概率和 Viterbi 的最大值混淆；忘记归一化抽样条件；把样本自相关当作独立样本。

### PAC, VC and Generalization

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

- **核心概念：** generalization 研究训练误差到测试误差的差距；VC dimension 衡量假设类的 shattering 能力，PAC 给出样本和置信度界。
- **公式/性质：** 假设类 $\mathcal H$ shatter 集合 $C$，是指所有二元标记都能由 $\mathcal H$ 中某个假设实现；VC dimension 是最大可打散集合的大小，无界时为无穷。对 i.i.d. 数据和有界损失，典型 VC uniform-convergence 界为

$$
\sup_{h\in\mathcal H}|\widehat\epsilon(h)-\epsilon(h)|
=O\left(\sqrt{\frac{d\log(m/d)+\log(1/\delta)}{m}}\right),
$$

其中 $d$ 为 VC 维；复杂度越大，拟合能力和过拟合风险通常越高。
- **典型 VC 维（题单映射：ML-BANK-14, PER20S-AI1）：** 输入域为 $\mathbb R$ 时，单侧阈值类 $\{\mathbf1\{a<x\}\}$ 的 VC 维为 $1$，区间类 $\{\mathbf1\{a<x<b\}\}$ 的 VC 维为 $2$；$\{\mathbf1\{a\sin x>0\}:a\in\mathbb R\}$ 的 VC 维为 $1$；相位平移半波类 $\{\mathbf1\{\sin(x+a)>0\}:a\in\mathbb R\}$ 的 VC 维为 $2$。输入域为 $\mathbb R^2$、分类器为 affine halfplanes $\mathbf1\{w^Tx+b\ge0\}$ 时 VC 维为 $3$。这些值依赖所述输入域和 hypothesis class，不能只由参数个数推断。
- **PAC 学习：** ERM 为 $\operatorname{ERM}_{\mathcal H}(S)\in\arg\min_{h\in\mathcal H}\widehat L_S(h)$。可实现的有限假设类样本量阶为 $O((\log|\mathcal H|+\log(1/\delta))/\epsilon)$；agnostic 有限假设类的阶为 $O((\log|\mathcal H|+\log(1/\delta))/\epsilon^2)$，并满足 $L_D(h)\le\inf_{h'\in\mathcal H}L_D(h')+\epsilon$。
- **VC 样本复杂度：** 有限 VC 维 $d$ 时，agnostic 情形的典型阶为 $O((d+\log(1/\delta))/\epsilon^2)$（依定理可能带对数因子），可实现情形含 $d\log(1/\epsilon)$ 项并除以 $\epsilon$。无限 VC 维在标准二分类可实现设定下不具有 distribution-free PAC learnability。
- **No-free-lunch：** 对有限域上样本量相对域大小足够小时，任意二分类学习器都存在一个可实现分布/目标，使其以常数概率达到常数总体错误；因此没有对所有分布都有效的无条件通用学习器。
- **假设与代价：** 界依赖 i.i.d. 数据、损失有界或具有尾部条件；理论上界可能远松于实际误差。
- **易错点：** 把 VC dimension 当作参数个数总和；将训练误差界直接当测试误差等式；忘记置信度参数。

### Optimization and Online-Learning Extensions

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

- **核心概念：** convex optimization、Newton/coordinate methods 和 online gradient descent 是题单中对基础优化的扩展；online learning 按时间顺序更新并比较 cumulative regret。
- **公式/方法：** 对凸在线损失取 $g_t\in\partial\ell_t(w_t)$，projected OGD 更新
  $w_{t+1}=\Pi_C(w_t-\eta_tg_t)$，其中 $\Pi_C$ 是到可行集 $C$ 的投影；相对于 comparator $u\in C$ 的 regret 为
  $\operatorname{Reg}_T(u)=\sum_{t=1}^T[\ell_t(w_t)-\ell_t(u)]$。若可行集 $C$ 的直径不超过 $D$、$\|g_t\|_2\le G$ 且使用常数步长 $\eta$，则

$$
\operatorname{Reg}_T(u)\le\frac{D^2}{2\eta}+\frac{\eta G^2T}{2};
$$

取 $\eta=D/(G\sqrt T)$ 得 $O(DG\sqrt T)$。
- **假设与代价：** regret 界依赖凸性、梯度有界和合适步长；投影计算可能成为主要开销。
- **易错点：** 把 batch optimum 与 online comparator 混淆；忘记投影；使用不满足凸性的证明。
- **Zeroth-order optimization：** 只使用目标函数值查询，不直接使用解析梯度或 Hessian；random search、Nelder--Mead 和有限差分方向估计适用于黑盒、不可微或梯度难以获得的目标，但函数评估次数通常随维度增加。
- **SVRG：** 对 $F(w)=n^{-1}\sum_i f_i(w)$，在 snapshot $\widetilde w$ 处计算 $\widetilde\mu=\nabla F(\widetilde w)$，均匀抽取 $i_t$ 并更新

$$
v_t=\nabla f_{i_t}(w_{t-1})-\nabla f_{i_t}(\widetilde w)+\widetilde\mu,\qquad
w_t=w_{t-1}-\eta v_t.
$$

该 estimator 条件无偏；当 $w_{t-1}=\widetilde w$ 时方差为零。光滑且强凸时，合适的步长和 inner-loop 长度给出按 epoch 的线性收敛。
- **Mirror descent：** 对强凸 regularizer $R$，Bregman divergence 为 $V_x(y)=R(y)-R(x)-\langle\nabla R(x),y-x\rangle$，更新为

$$
x_{t+1}=\arg\min_y\{V_{x_t}(y)+\eta\langle\nabla f(x_t),y-x_t\rangle\}.
$$

在相应范数、regularizer 强凸性和梯度有界假设下，其潜势不等式为 $\eta(f(x_t)-f(u))\le\frac{\eta^2}{2}\|\nabla f(x_t)\|_*^2+V_{x_t}(u)-V_{x_{t+1}}(u)$。
- **Linear coupling：** 用 convex combination 把 gradient step 与 mirror step 连接起来：

$$
x_0=y_0=z_0,\quad x_{k+1}=\tau z_k+(1-\tau)y_k,\quad
y_{k+1}=x_{k+1}-\eta\nabla f(x_{k+1}),\quad
z_{k+1}=\arg\min_z\{V_{z_k}(z)+\alpha\langle\nabla f(x_{k+1}),z-z_k\rangle\}.
$$

若 $f$ convex、$L$-smooth，$V$ 关于 Euclidean norm 1-strongly convex，取 $\eta=1/L$、$\tau=1/(1+\alpha L)$，则对任意 $u$ 有

$$
\alpha\langle\nabla f(x_{k+1}),x_{k+1}-u\rangle
\le\alpha^2L\bigl(f(y_k)-f(y_{k+1})\bigr)+V_{z_k}(u)-V_{z_{k+1}}(u).
$$

若只用固定参数并把该式求和，得到 $f(\bar x)-f(x^*)\le(\alpha L\Delta_0+\Theta/\alpha)/T$，即 $O(1/T)$；加速结论需要额外步长计划或更强的不等式，不能由该固定参数式直接声称 $O(1/T^2)$。

### Matrix Completion and Non-Convex Optimization

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

- **矩阵补全：** 假设矩阵低秩，只观测索引集合 $\Omega$，可用因子化目标

$$
\min_{U,V}\|P_\Omega(UV^T)-P_\Omega(A)\|_F^2.
$$

其中 $P_\Omega$ 只保留已观测项。典型假设包括观测索引在矩阵中近似均匀采样，以及低秩因子满足 incoherence，避免信息集中在少数坐标。$UV^T$ 对 $(U,V)$ 双线性，故联合问题非凸；固定一个因子时对另一个因子是凸子问题。nuclear norm（奇异值绝对值之和）是 rank 的凸替代，alternating minimization 轮流更新两个因子。
- **鞍点：** strict saddle 是具有负曲率方向的驻点（常见 strict-saddle 条件写作 $\lambda_{\min}(\nabla^2f)\le-\gamma_s<0$；不要求 Hessian 同时具有正、负特征值）；flat/degenerate saddle 的 Hessian 可半正定且含零特征值，但该点仍不是局部极小，需要更高阶结构才能看到下降方向。SGD 逃离鞍点的结论还需要光滑性、Hessian 正则性、strict-saddle 结构和各方向非退化噪声等假设。

### Compressed Sensing and RIP

**PDF 原文：** `03_basic_machine_learning/materials/course_Machine Learning (Yang Yuan)/ML_cheatsheet_1.pdf`

- **压缩感知：** 通过欠定测量 $y=Ax$ 恢复稀疏或可压缩信号 $x\in\mathbb R^d$，其中已知 $A\in\mathbb R^{m\times d}$ 且通常 $m<d$；basis pursuit 用 $x^*\in\arg\min_{Av=y}\|v\|_1$ 作为 $\ell_0$ 恢复的凸替代。
- **RIP：** 矩阵 $A$ 满足阶数 $s$、常数 $\delta_s$ 的 restricted isometry property，当所有 $s$-稀疏向量 $v$ 都满足

$$
(1-\delta_s)\|v\|_2^2\le\|Av\|_2^2\le(1+\delta_s)\|v\|_2^2.
$$

阶数 $2s$ 的 RIP 通过极化恒等式给出不交支撑稀疏向量图像之间的近正交性，是 $\ell_1$ 恢复证明的关键。Gaussian-RIP 的具体测量数常数依赖定理约定，本资料中的 $\epsilon^{-1}$ 排版不作为无条件定理写入。

在无噪声观测 $y=Ax$、$x^*\in\arg\min_{Av=y}\|v\|_1$ 的 basis-pursuit 设定下，若 $A$ 是 $(\epsilon,2s)$-RIP 且 $\epsilon<1/(1+\sqrt{2})$，令 $x_s$ 为 $x$ 的最佳 $s$-稀疏近似，则稳定恢复界具有

$$
\|x^*-x\|_2\le
\frac{2(1+\rho)}{1-\rho}s^{-1/2}\|x-x_s\|_1,
\qquad
\rho=\frac{\sqrt{2}\,\epsilon}{1-\epsilon},
$$

这一来源约定下的形式；当 $x$ 本身 $s$-稀疏且测量无噪声时误差为零。

- **生成模型测量恢复：** 对固定的 $d$ 层 ReLU 生成器 $G:\mathbb R^k\to\mathbb R^n$，Gaussian 测量 $A\in\mathbb R^{m\times n}$ 的元素独立满足 $A_{ij}\sim\mathcal N(0,1/m)$，观测 $y=Ax^*+\eta$ 且 $m=O(kd\log n)$。若 $\hat z$ 将 $\|y-AG(z)\|_2$ 优化到加性误差 $\epsilon$ 内，则以至少 $1-e^{-\Omega(m)}$ 的概率有

$$
\|G(\hat z)-x^*\|_2
\le 6\min_{z^*\in\mathbb R^k}\|G(z^*)-x^*\|_2+3\|\eta\|_2+2\epsilon.
$$

右侧三项分别是生成器范围的最佳逼近误差、观测噪声和优化误差。PDF 印出的 $G(z^*-x^*)$ 与变量维度不符；此处使用 $G(z^*)-x^*$ 作为维度一致的修正。

### Lagrange Duality and KKT

**Notebook 原文：** Andrew Ng Lecture 3。

- **定义：** 对 $\min_w f(w)$ 且满足 $g_i(w)\le0$、$h_j(w)=0$ 的问题，Lagrangian 为

$$
L(w,\alpha,\beta)=f(w)+\sum_i\alpha_i g_i(w)+\sum_j\beta_jh_j(w),
\qquad \alpha_i\ge0.
$$

dual function 为 $q(\alpha,\beta)=\inf_wL(w,\alpha,\beta)$；dual problem 是 $\max_{\alpha\ge0,\,\beta}q(\alpha,\beta)$，由 weak duality 给出 primal optimum 的下界。
- **KKT 与强对偶：** 在凸性、可行性及适当约束资格条件（如 Slater 条件）下可有 strong duality。可微情形的正则最优点满足

$$
\nabla_wL=0,\quad g_i(w)\le0,\quad h_j(w)=0,\quad
\alpha_i\ge0,\quad \alpha_i g_i(w)=0.
$$

这五组条件分别对应 stationarity、primal feasibility、dual feasibility 和 complementary slackness（等式约束乘子 $\beta_j$ 不受符号限制）。

### Perceptron Mistake Bound

**Notebook 原文：** Andrew Ng Lecture 6。

**PDF 原文：** `03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf`

- **更新：** 对 $y_i\in\{-1,+1\}$，感知机预测 $\operatorname{sign}(w^Tx_i)$，在错误或零 margin 时更新 $w\leftarrow w+y_ix_i$；若含 bias，可将常数坐标并入 $x_i$。
- **定理：** 若 $\|x_i\|\le D$，且存在单位向量 $u$ 使所有样本满足 $y_i u^Tx_i\ge\gamma>0$，则错误次数 $M$ 满足 $M\le(D/\gamma)^2$。证明依赖每次错误使 $w^Tu$ 至少增加 $\gamma$，同时 $\|w\|^2$ 至多增加 $D^2$；不可分或无正 margin 时该有限界不适用。
- **Kernelized perceptron（题单映射：PER14S-15）：** 当算法只通过训练样本间或样本与查询点间的内积运算时，可用正半定核 $K(x,z)=\langle\phi(x),\phi(z)\rangle$ 隐式核化。保存

$$
w=\sum_i\alpha_i y_i\phi(x_i),\qquad
f(x)=\sum_i\alpha_i y_iK(x_i,x)+b,
$$

而不是显式保存 $w$；样本 $(x_t,y_t)$ 误分类时，单位步长更新为 $\alpha_t\leftarrow\alpha_t+1$、$b\leftarrow b+y_t$（一般步长 $\eta$ 时相应增加 $\eta$ 与 $\eta y_t$）。该方法保留在线更新和非线性表示，但可能保留许多非零系数；若有 $m$ 个活动系数，一次预测通常需 $O(m)$ 次核计算，最坏情况下 Gram 矩阵存储为 $O(n^2)$，且没有 SVM 的最大间隔/软间隔目标，在不可分数据上可能循环。

## Spectral Graph Clustering and Ratio-Cut（题单补充/非 PDF 明列）

**PDF 原文：** 03_basic_machine_learning/materials/2022-[Book]-人工智能 (姚期智).pdf

**题单映射：** ML22F-4。

- **图与拉普拉斯：** 从数据构造加权无向相似图，令 $W=(w_{ij})$ 为对称非负相似度矩阵，$D_{ii}=\sum_jw_{ij}$，未归一化图拉普拉斯为 $L=D-W$。对任意 $v$，

$$
v^TLv=\frac12\sum_{i,j}w_{ij}(v_i-v_j)^2\ge0,
$$

所以 $L$ 半正定；零特征值的重数等于图的连通分量数。
- **RatioCut：** 对二分割 $(A,\bar A)$，$\operatorname{cut}(A,\bar A)=\sum_{i\in A,j\in\bar A}w_{ij}$，并定义

$$
\operatorname{RatioCut}(A,\bar A)
=\operatorname{cut}(A,\bar A)
\left(\frac1{|A|}+\frac1{|\bar A|}\right).
$$

令 $a=|A|$、$b=|\bar A|$、$n=|V|$，两电平向量为

$$
v_i^A=
\begin{cases}
\sqrt{b/a},&i\in A,\\
-\sqrt{a/b},&i\in\bar A.
\end{cases}
$$

则 $v^A\perp\mathbf1$、$\|v^A\|_2^2=n$，且

$$
(v^A)^TLv^A=n\,\operatorname{RatioCut}(A,\bar A).
$$

- **谱松弛：** 两电平离散约束使 RatioCut 优化保持组合困难。将可行域放宽为所有满足 $v\perp\mathbf1$、$\|v\|_2^2=n$ 的实向量，最小化 $v^TLv$；连通图中解为第二小特征值对应的 Fiedler vector，再通过阈值化得到近似二分割。对 $k>2$，取最小的 $k$ 个特征向量组成矩阵，用每个顶点对应的行作 embedding，再对这些行运行 K-means。
- **边界：** RatioCut 是 NP-hard；谱方法只解连续 Rayleigh-quotient 松弛，舍入结果不保证是离散最优解。这里仅保留本章和 ML22F-4 所需的 unnormalized Laplacian/RatioCut 内容，不扩展 normalized cut、normalized Laplacian 或 random-walk 变体。
