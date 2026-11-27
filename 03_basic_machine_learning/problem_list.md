
# Basic Machine Learning Problem List

## Source Scope

This list follows the module order: basic concepts, regression and classification, SVM and kernels, trees and ensembles, PCA/EM/clustering, generalization theory, optimization, search, reinforcement learning, and probabilistic models. Sources include `ML-BANK-1`--`ML-BANK-19`; PER/IIIS items `PER14S-6`, `PER14S-8`--`PER14S-19`, `PER20S-AI1`--`PER20S-AI5`, `PER20S-MLI1`, `PER20S-MLI4`, `PER22F-2`--`PER22F-7`, `PER22F-17`, `PER22F-18`, `PER22F-TCS5-2`, and the currently recorded PER23S RL/ML recall items; and the Basic ML portions of `AI22F`, `AI24F`, `ML21`, `ML22F`, `ML23M`, `ML24M`, and `ML24F`. Search and foundational RL remain in scope. The PER23S `RL&Search` recall records one RL question and explicitly says no Search question was asked. Recalled problem text is limited to content stated in the source. `03_basic_machine_learning/materials/notes_ChuhengZhang_2018/ML_ProblemSet.ipynb` is cross-check material only and does not create source IDs; DL portions of AI/ML exams belong in the Deep Learning list.

Source-heading convention and lookup order: every problem uses a standard `## [source-code]` heading; comma-separated codes mean the same problem has duplicate provenance, with the `ML-BANK-*` code kept as the primary source when present. The source blocks are ordered as `ML-BANK` → `PER/IIIS/ENT` → course exams. Course-exam mappings are: `AI22F` = `materials/course_Artificial Intelligence (Yang Gao)/2022Final.pdf`, `AI24F` = `materials/course_Artificial Intelligence (Yang Gao)/2024Final.md`, `ML21` = `materials/course_Machine Learning (Yang Yuan)/2021Exam.pdf`, `ML22F` = `materials/course_Machine Learning (Yang Yuan)/2022Final.pdf`, `ML23M` = `materials/course_Machine Learning (Yang Yuan)/2023Midterm.pdf`, `ML24M` = `materials/course_Machine Learning (Yang Yuan)/2024Midterm.md`, and `ML24F` = `materials/course_Machine Learning (Yang Yuan)/2024Final.md`.

## [ML-BANK-1, PER14S-12]

### Problem

(Bias-variance decomposition and cross-validation)

1. Decompose the expected generalization error into bias, variance, and noise.
2. In $k$-fold cross-validation, how do the bias and variance change as $k$ increases? Compare leave-one-out cross-validation with ordinary $k$-fold cross-validation, including the advantages and disadvantages of each.

> Source note: PER14S-8 includes an additional nearest-neighbor comparison, while PER14S-12 asks the cross-validation comparison as a narrower exam variant; those source-specific parts remain separately listed.

### Solution

令训练集 $D$ 为随机变量，在固定测试点 $x$ 上训练得到的预测器为 $\hat f_D(x)$。把真实响应写为

$$
y=f^*(x)+\varepsilon,\qquad \mathbb E[\varepsilon\mid x]=0,\qquad \operatorname{Var}(\varepsilon\mid x)=\sigma^2(x),
$$

并定义 $\bar f(x)=\mathbb E_D[\hat f_D(x)]$。在 $y-\hat f_D(x)$ 中加减 $f^*(x)$ 与 $\bar f(x)$，对训练集和测试噪声取条件期望，交叉项因均值为零而消失，得到

$$
\begin{aligned}
\mathbb E_{D,\varepsilon}\left[(y-\hat f_D(x))^2\mid x\right]
&=\mathbb E_{D,\varepsilon}\left[(f^*(x)+\varepsilon-\hat f_D(x))^2\mid x\right]\\
&=\underbrace{\left(\bar f(x)-f^*(x)\right)^2}_{\text{bias}^2}
 +\underbrace{\mathbb E_D\left[(\hat f_D(x)-\bar f(x))^2\right]}_{\text{variance}}
 +\underbrace{\sigma^2(x)}_{\text{noise}}.
\end{aligned}
$$

其中 $\mathbb E_D[\hat f_D(x)-\bar f(x)]=0$ 且 $\mathbb E[\varepsilon\mid x]=0$。再对测试点 $x$ 的分布取平均，就得到 expected generalization error 的 bias--variance--noise decomposition；若目标是确定性的，则不可约 noise 项为 $0$。

在 $k$-fold cross-validation 中，每次模型使用 $(k-1)n/k$ 个样本训练。增大 $k$ 会使训练集更接近完整的 $n$ 个样本，因此相对于“用全部数据训练”的目标，CV estimate 的 training-size bias 通常下降；但不同 fold 的训练集重叠更多，验证误差相关性增强，CV estimate 的 variance 通常上升。于是较小的 $k$ 往往 variance 较低而 bias 较高，$k=5$ 或 $10$ 常是实际折中。

Leave-one-out cross-validation (LOOCV) 是 $k=n$ 的极端情形：每次只留一个样本作 validation，几乎使用全部样本训练，所以 training-size bias 很小；固定数据集和确定性算法下它也近似 deterministic。代价是需要训练 $n$ 次，所有训练集高度重叠，估计的 variance 可能较大，并且单个异常点会显著影响对应的验证误差。普通 $k$-fold 只需 $k$ 次 fit，通常更稳定且计算更快，但每次训练样本少于完整数据，bias 更明显。无论哪种 CV，data preprocessing、feature selection 和 model selection 都必须在每个 training fold 内独立完成，避免 data leakage。

## [ML-BANK-2]

### Problem

(Linear regression)

> Source note: The DOCX extraction concatenates some transposes and conditioning bars; the standard notation is restored below without changing the requested models.

1. For the univariate linear regression model $f(x)=w^Tx+b$, derive the closed-form parameter estimate by minimizing mean squared error.
2. For the multivariate linear regression model $f(X)=W^TX$, derive the closed-form parameter estimate by minimizing mean squared error.
3. Prove that applying Newton's method to linear regression reaches the optimum.
4. In the probabilistic model $y\mid x,w\sim\mathcal N(wx,\sigma^2)$, derive the closed-form estimate by maximizing the likelihood.

### Solution

**中文解题主线。**

1. **一元线性回归与均方误差最小化。** 把截距并入特征最容易避免维度错误。令 $\tilde x_i=(x_i^T,1)^T$、$\theta=(w^T,b)^T$，设计矩阵 $A$ 的第 $i$ 行为 $\tilde x_i^T$。均方误差就是 $\|A\theta-y\|_2^2/n$；对 $\theta$ 求梯度得到正规方程 $A^TA\theta=A^Ty$。当 $A^TA$ 不可逆时用 Moore--Penrose 伪逆，得到最小范数最小二乘解。标量特征时可把结果展开为熟悉的协方差/方差公式。

2. **多元线性回归。** 题面第二问是多输入但标量响应的回归。明确取 $X\in\mathbb R^{n\times d}$（每个样本一行）、$y\in\mathbb R^n$，且无截距时 $f(x)=w^Tx$，则正规方程给出 $\hat w=(X^TX)^{-1}X^Ty$；若需要截距，就把 $X$ 换成增广矩阵 $A=[X\ \mathbf 1]$，并使用上面的 $\hat\theta$。多输出回归才是在右侧把 $y$ 换成矩阵 $Y$：在行样本约定 $\widehat Y=AW$ 下，$\hat W=A^+Y$；题面的列向量写法 $f(X)=W^TX$ 是同一公式的转置约定。必须先固定样本按行还是按列，否则转置会被误写。

3. **Newton 方法。** 平方损失的 Hessian 是常数 $A^TA/n$。Newton 步直接把当前参数中的线性项消去，下一点就是正规方程解，所以在 Hessian 可逆时从任意初值一步到达全局最优点；半正定但不可逆时，使用伪逆得到某个最小二乘解。

4. **高斯似然估计。** 概率模型的似然是高斯密度的乘积。固定 $\sigma^2$ 时最大化对数似然等价于最小化残差平方和，因此 $w$ 的估计就是无截距线性回归的闭式解；若同时估计方差，方差 MLE 使用除以样本数 $n$ 的残差平方和。

**补充推导与公式。**

1. **Univariate linear regression.** Let $x_i\in\mathbb R^d$ and introduce the augmented vector

$$
\tilde x_i=\begin{bmatrix}x_i\\1\end{bmatrix},\qquad
\theta=\begin{bmatrix}w\\b\end{bmatrix},
$$

so that $f(x_i)=\tilde x_i^T\theta$. Let $A\in\mathbb R^{n\times(d+1)}$ have rows $\tilde x_i^T$, and let $y\in\mathbb R^n$ collect the responses. The MSE is

$$
J(\theta)=\frac1n\|A\theta-y\|_2^2.
$$

Its gradient is $\nabla J(\theta)=\frac{2}{n}A^T(A\theta-y)$. Thus every minimizer satisfies the normal equations

$$
A^TA\,\hat\theta=A^Ty.
$$

If $A^TA$ is invertible,

$$
\boxed{\hat\theta=(A^TA)^{-1}A^Ty}.
$$

In general, $\hat\theta=A^+y$ is the minimum-norm least-squares solution. For a scalar feature with an intercept this gives

$$
\hat w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},\qquad
\hat b=\bar y-\hat w\bar x,
$$

provided the denominator is nonzero.

2. **Multivariate linear regression.** For multivariate responses, let $Y\in\mathbb R^{n\times m}$ and use $\widehat Y=AW$, where $W\in\mathbb R^{(d+1)\times m}$. Minimizing $\|AW-Y\|_F^2/n$ gives

$$
A^TA\,\hat W=A^TY,\qquad
\boxed{\hat W=(A^TA)^{-1}A^TY},
$$

or $\hat W=A^+Y$ in the rank-deficient case. The column-vector notation $f(X)=W^TX$ is the same formula after transposing the sample convention.

For the requested multivariate-input, scalar-response case, let $X\in\mathbb R^{n\times d}$ contain one sample per row and let $y\in\mathbb R^n$. Without an intercept,

$$
\boxed{\hat w=(X^TX)^{-1}X^Ty},
$$

when $X^TX$ is nonsingular; otherwise use $X^+y$. With an intercept, this is exactly the augmented formula with $A=[X\ \mathbf 1]$.

3. **Newton's method.** For $J(\theta)=\frac12\|A\theta-y\|_2^2$ (the scaling is immaterial),

$$
\nabla J=A^T(A\theta-y),\qquad H=\nabla^2J=A^TA.
$$

The Hessian is constant. A Newton step is therefore

$$
\theta_{\mathrm{new}}=\theta-H^{-1}\nabla J
=\theta-(A^TA)^{-1}A^T(A\theta-y)
=(A^TA)^{-1}A^Ty=\hat\theta.
$$

Hence Newton's method reaches the optimum in one step whenever $A^TA$ is invertible. With a singular Hessian, replace the inverse by a suitable pseudoinverse and obtain a least-squares solution under the usual range condition.

For a dense full-rank design with $p=d+1$ augmented columns, forming the normal matrix and solving it costs $O(np^2+p^3)=O(nd^2+d^3)$ time. Newton's method reuses this constant Hessian and reaches the solution in one update; forming the Hessian and solving it has the same order (QR gives a numerically stable alternative with a different constant).

4. **Maximum likelihood for the Gaussian model.** For scalar observations and the no-intercept model $y_i\mid x_i,w\sim\mathcal N(wx_i,\sigma^2)$,

$$
\ell(w,\sigma^2)=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_{i=1}^n(y_i-wx_i)^2.
$$

For fixed $\sigma^2$, setting $\partial\ell/\partial w=0$ gives

$$
\boxed{\hat w=\frac{\sum_i x_i y_i}{\sum_i x_i^2}},
$$

assuming $\sum_i x_i^2>0$. If the variance is also unknown, its maximum-likelihood estimate is

$$
\boxed{\hat\sigma^2=\frac1n\sum_{i=1}^n(y_i-\hat w x_i)^2}.
$$

The intercept version is obtained by replacing $x_i$ with $\tilde x_i$ and $w$ with $\theta$.

## [ML-BANK-3]

### Problem

(Logistic regression)

> Source note: The odds equation is duplicated in the DOCX extraction; it is normalized to the standard log-odds form below.

1. Assume

$$
\ln\frac{p(y=1\mid x)}{p(y=0\mid x)}=w^Tx+b.
$$

Write the log-likelihood function for a data set.
2. Derive the gradient-descent update by maximizing the likelihood.

### Solution

**中文解题主线。**

1. **Log-likelihood。** 由 log-odds 可解出 $p_i=p(y_i=1\mid x_i)=\sigma(z_i)$，其中 $z_i=w^Tx_i+b$、$\sigma(z)=1/(1+e^{-z})$。Bernoulli 样本的似然为 $\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$，取对数后可写成 $\sum_i[y_i z_i-\log(1+e^{z_i})]$。对 $z_i$ 的导数是 $y_i-p_i$，再用链式法则得到对 $w,b$ 的梯度。

2. **梯度更新。** 最大化 log-likelihood 使用梯度上升；若把负 log-likelihood 当作损失，则是常见的梯度下降。两种写法符号相反但更新完全等价。数值实现中应使用稳定的 sigmoid/log-sum-exp，避免 $e^{z_i}$ 溢出。

**补充推导与公式。**

1. **Log-likelihood.** Let $\tilde x_i=(x_i^T,1)^T$ and $\theta=(w^T,b)^T$. The log-odds assumption implies

$$
p_i:=P(y_i=1\mid x_i)=\sigma(z_i),\qquad z_i=\theta^T\tilde x_i,\qquad \sigma(z)=\frac{1}{1+e^{-z}}.
$$

For binary labels $y_i\in\{0,1\}$, the likelihood and log-likelihood are

$$
L(\theta)=\prod_{i=1}^n p_i^{y_i}(1-p_i)^{1-y_i},
$$

$$
\ell(\theta)=\sum_{i=1}^n\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
=\sum_{i=1}^n\left[y_i z_i-\log(1+e^{z_i})\right].
$$

2. **Gradient-ascent/descent update.** Since $\partial\ell_i/\partial z_i=y_i-p_i$, the gradient is

$$
\nabla_\theta\ell(\theta)=\sum_{i=1}^n(y_i-p_i)\tilde x_i.
$$

Thus a gradient-ascent step for maximum likelihood is

$$
\boxed{\theta_{t+1}=\theta_t+\eta\sum_{i=1}^n(y_i-p_i^{(t)})\tilde x_i},
$$

where $p_i^{(t)}=\sigma(\theta_t^T\tilde x_i)$. Equivalently, minimizing the negative log-likelihood gives gradient descent

$$
\boxed{\theta_{t+1}=\theta_t-\eta\sum_{i=1}^n(p_i^{(t)}-y_i)\tilde x_i}.
$$

The update for $w$ is the first $d$ coordinates and the update for $b$ is the final coordinate.

## [ML-BANK-4]

### Problem

(Decision tree)

1. Given a data set, use information gain to find the feature on which to split the data set (a calculation problem).
2. Derive the gain formula at each node of a gradient-boosting tree and the weight-update formula.

### Solution

**中文解题主线。**

1. **信息增益分裂。** 对决策树，节点不纯度要按子节点样本数加权。分类时令 $p_c$ 是节点中类别 $c$ 的比例，熵为 $H(S)=-\sum_cp_c\log p_c$；按特征 $A$ 的取值划分为 $S_v$ 后，信息增益为 $H(S)-\sum_v|S_v|H(S_v)/|S|$，选择增益最大的特征。若使用基尼指数，则将 $H$ 换成 $1-\sum_cp_c^2$。

2. **梯度提升树的 gain 与更新。** 梯度提升树在当前模型 $F$ 处加入一棵树 $f=q(x)$。令 $g_i=\partial_F\ell(y_i,F(x_i))$、$h_i=\partial_F^2\ell(y_i,F(x_i))$，并给每个叶子 $j$ 一个常数权重 $w_j$。下面明确采用带叶权重正则 $\lambda$ 和每叶复杂度惩罚 $\gamma$ 的二阶 Taylor 目标；这两个正则并非题面额外给定，取 $\lambda=\gamma=0$ 就得到无正则的题面特例。二阶展开后，每个叶子只通过 $G_j=\sum_{i\in I_j}g_i$ 和 $H_j=\sum_{i\in I_j}h_i$ 参与目标。对 $w_j$ 完成平方即可得到最优叶权重；比较切分前后的最优目标得到 gain。最终用学习率缩放树的输出更新 $F$。

若课程使用一阶梯度提升，令伪残差 $r_i=-g_i$，在每个叶中拟合 $r_i$（平方损失时为叶内均值），再用一维线搜索求步长；下面的二阶公式是更一般且常用的标准 gain 形式。

**补充推导与公式。**

1. **Information-gain split.** For a node containing sample set $S$, let $p_c$ be the fraction of class $c$. Its entropy is

$$
H(S)=-\sum_c p_c\log p_c.
$$

If feature $A$ creates child sets $S_v$, its information gain is

$$
\operatorname{IG}(S,A)=H(S)-\sum_{v}\frac{|S_v|}{|S|}H(S_v).
$$

The split with largest information gain is selected. With the Gini criterion, replace $H(S)$ by $G(S)=1-\sum_c p_c^2$ and use the same weighted reduction formula.

2. **Gradient-boosting gain and update.** For a second-order gradient-boosting tree, let $F$ be the current predictor and define

$$
g_i=\left.\frac{\partial\ell(y_i,F_i)}{\partial F_i}\right|_{F_i=F(x_i)},\qquad
h_i=\left.\frac{\partial^2\ell(y_i,F_i)}{\partial F_i^2}\right|_{F_i=F(x_i)}.
$$

Because the source does not specify regularization, take the following as an explicit convention: $\lambda\ge0$ is an $\ell_2$ leaf-weight penalty and $\gamma\ge0$ is a per-leaf penalty. For a tree with leaves $I_1,\ldots,I_T$ and leaf values $w_1,\ldots,w_T$, use the regularized local objective

$$
\widetilde L=\sum_i\left(\ell_i+g_i f(x_i)+\frac12h_i f(x_i)^2\right)+\gamma T+\frac\lambda2\sum_{j=1}^T w_j^2.
$$

Set $G_j=\sum_{i\in I_j}g_i$ and $H_j=\sum_{i\in I_j}h_i$. The terms involving leaf $j$ are

$$
G_jw_j+\frac12(H_j+\lambda)w_j^2.
$$

Differentiating gives the optimal leaf value

$$
\boxed{w_j^*=-\frac{G_j}{H_j+\lambda}}.
$$

After substituting it back, the contribution of a leaf is $-G_j^2/[2(H_j+\lambda)]$. If a parent leaf with statistics $(G,H)$ is split into children $(G_L,H_L)$ and $(G_R,H_R)$, the split gain is

$$
\boxed{\operatorname{Gain}=\frac12\left(\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right)-\gamma}.
$$

A split is useful when this value is positive. With shrinkage $0<\eta\le1$, the model update is

$$
\boxed{F_{\mathrm{new}}(x)=F_{\mathrm{old}}(x)+\eta\,w_{q(x)}^*}.
$$

For first-order gradient boosting, one instead fits the pseudo-responses $r_i=-g_i$ in each leaf and chooses a line-search multiplier; the above formula is the corresponding second-order version.

The displayed gain uses exactly the regularized objective above. Setting $\lambda=\gamma=0$ gives the unregularized specialization

$$
\operatorname{Gain}_0=\frac12\left(\frac{G_L^2}{H_L}+\frac{G_R^2}{H_R}-\frac{G^2}{H}\right),
$$

whenever the denominators are positive. For a fixed candidate split, accumulating the gradient and Hessian sums costs $O(n)$ time; sorting a feature before scanning all candidates costs $O(n\log n)$, and the total tree cost depends on the split-search implementation.

## [ML-BANK-5]

### Problem

(Neural network) Derive the formulas for the back-propagation algorithm.

### Solution

**中文解题主线。**

设第 $l$ 层的线性输入和激活分别为 $z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)}$ 与 $a^{(l)}=\phi_l(z^{(l)})$。反向传播的核心是定义 $\delta^{(l)}=\partial\mathcal L/\partial z^{(l)}$，从输出层开始利用链式法则向前一层传递。输出层先乘损失对激活的导数，再乘激活函数导数；隐藏层的误差信号等于下一层误差信号乘转置权重，再逐元素乘本层激活导数。最后用外积得到权重梯度，用误差信号得到偏置梯度。

**补充推导与公式。**

Consider an $L$-layer feed-forward network

$$
a^{(0)}=x,\qquad z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)},\qquad a^{(l)}=\phi_l(z^{(l)}).
$$

Let the loss be $\mathcal L(a^{(L)},y)$. Define the back-propagated error

$$
\delta^{(l)}:=\frac{\partial\mathcal L}{\partial z^{(l)}}.
$$

At the output layer,

$$
\boxed{\delta^{(L)}=\nabla_{a^{(L)}}\mathcal L\;\odot\;\phi_L'(z^{(L)})}.
$$

For $l=L-1,\ldots,1$, the chain rule gives

$$
\boxed{\delta^{(l)}=(W^{(l+1)})^T\delta^{(l+1)}\;\odot\;\phi_l'(z^{(l)})}.
$$

The parameter gradients are

$$
\boxed{\frac{\partial\mathcal L}{\partial W^{(l)}}=\delta^{(l)}(a^{(l-1)})^T},\qquad
\boxed{\frac{\partial\mathcal L}{\partial b^{(l)}}=\delta^{(l)}}.
$$

For a mini-batch, average these expressions over examples. A gradient-descent update is

$$
W^{(l)}\leftarrow W^{(l)}-\eta\frac{\partial\mathcal L}{\partial W^{(l)}},\qquad
b^{(l)}\leftarrow b^{(l)}-\eta\frac{\partial\mathcal L}{\partial b^{(l)}}.
$$

For a softmax output with cross-entropy loss, the output formula simplifies to $\delta^{(L)}=p-y$.

## [ML-BANK-6]

### Problem

(Support vector machines)

1. Give the primal and dual forms of the linearly separable SVM, and state the condition under which a sample point is a support vector.
2. Give the primal and dual forms of the soft-margin SVM, and state the conditions for a sample point to be on, inside, or outside the margin.
3. Briefly describe an effective algorithm for solving the SVM, such as SMO.
4. Write the kernelized forms of SVM and linear regression.

> Source note: PER14S-14, ML23M-QA-26, and ML24F-SAI-10 ask specific hard- or soft-margin SVM variants (including numerical data); their narrower statements remain separately listed.

### Solution

**中文解题主线。**

1. **线性可分 SVM。** 线性可分 SVM 通过最大化几何间隔，等价于最小化 $\frac12\|w\|^2$，并把两侧支持超平面规范化为 $y_i(w^Tx_i+b)\ge1$。拉格朗日函数对 $w,b$ 求极值得到对偶问题；互补松弛说明只有 $\alpha_i>0$ 的样本能影响决策函数，因此它们是支持向量。

2. **软间隔 SVM 与 KKT 分类。** 软间隔在每个样本加入松弛变量 $\xi_i$，以 $C\sum_i\xi_i$ 惩罚违反间隔的程度。对偶变量多了上界 $C$。令 $m_i=y_i(w^Tx_i+b)$，则严格在间隔外为 $m_i>1$；正确分类但在间隔内为 $0<m_i<1$；$m_i=0$ 是决策边界；$m_i<0$ 表示误分类。后面三类都满足 $\alpha_i=C$（几何含义不同），而 $m_i=1$ 的一般非退化情形满足 $0<\alpha_i<C$。退化边界应直接以 KKT 等式/不等式为准，而不能只背标签。

3. **SMO。** SMO 每次选择两个违反 KKT 的 $\alpha_i,\alpha_j$，在保持 $\sum_i y_i\alpha_i=0$ 的直线上解析优化二次目标，再投影到区间 $[L,H]$，更新 $b$ 和误差缓存，直到所有 KKT 条件满足。

4. **核化 SVM 与线性回归。** 核技巧只需把内积替换为正定核 $K(x,x')$。线性回归的核化形式通常指带 $\ell_2$ 正则的最小二乘（kernel ridge），由表示定理写成训练核矩阵的线性组合。

**补充推导与公式。**

1. **Hard-margin SVM.** For linearly separable data $y_i\in\{-1,1\}$, the hard-margin primal problem is

$$
\min_{w,b}\;\frac12\|w\|_2^2
\quad\text{s.t.}\quad y_i(w^Tx_i+b)\ge1\quad(i=1,\ldots,n).
$$

Its Lagrangian dual is

$$
\begin{aligned}
\max_{\alpha}\quad &\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jx_i^Tx_j\\
\text{s.t.}\quad &\alpha_i\ge0,\qquad \sum_i\alpha_i y_i=0.
\end{aligned}
$$

The KKT condition is $\alpha_i[y_i(w^Tx_i+b)-1]=0$. A sample is a support vector precisely when its optimal dual coefficient is positive ($\alpha_i>0$); such a nondegenerate point lies on the margin, $y_i(w^Tx_i+b)=1$.

2. **Soft-margin SVM and margin locations.** The soft-margin primal is

$$
\begin{aligned}
\min_{w,b,\xi}\quad &\frac12\|w\|_2^2+C\sum_i\xi_i\\
\text{s.t.}\quad &y_i(w^Tx_i+b)\ge1-\xi_i,\qquad \xi_i\ge0.
\end{aligned}
$$

The dual is

$$
\begin{aligned}
\max_{\alpha}\quad &\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jx_i^Tx_j\\
\text{s.t.}\quad &0\le\alpha_i\le C,\qquad \sum_i\alpha_i y_i=0.
\end{aligned}
$$

Writing $m_i=y_i(w^Tx_i+b)$, the KKT cases are

$$
\begin{array}{c|c}
\text{location} & \text{condition}\\
\hline
m_i>1 & \alpha_i=0,\ \xi_i=0\quad(\text{strictly outside the margin})\\
m_i=1 & 0<\alpha_i<C\quad(\text{on the margin, in the generic case})\\
0<m_i<1 & \alpha_i=C,\ \xi_i=1-m_i\in(0,1)\quad(\text{correctly classified inside})\\
m_i=0 & \alpha_i=C,\ \xi_i=1\quad(\text{on the decision boundary})\\
m_i<0 & \alpha_i=C,\ \xi_i=1-m_i>1\quad(\text{misclassified})
\end{array}
$$

At a degenerate boundary, use the exact complementary-slackness conditions rather than the generic labels.

3. **Sequential minimal optimization.** In sequential minimal optimization (SMO), choose two coefficients that violate KKT. Fixing all other coefficients leaves a one-dimensional feasible interval $L\le\alpha_j\le H$; solve the resulting two-variable quadratic subproblem analytically, clip to the interval, update the paired coefficient from the equality constraint, and update the threshold $b$ and error cache. Repeat until the KKT residual is below tolerance. Each subproblem is cheap and the method scales well in practice.

4. **Kernelized SVM and linear regression.** For a positive-definite kernel $K$ satisfying $K(x,x')=\phi(x)^T\phi(x')$, replace every inner product in the dual by $K$. The classifier is

$$
\boxed{f(x)=\sum_i\alpha_i y_iK(x_i,x)+b}.
$$

For kernel ridge regression, first fix the convention

$$
\min_{\alpha\in\mathbb R^n}\ \|y-K\alpha\|_2^2+\lambda\,\alpha^T K\alpha,
\qquad \lambda>0,
$$

which is the RKHS objective $\|y-f(X)\|_2^2+\lambda\|f\|_{\mathcal H}^2$ under $f(\cdot)=\sum_i\alpha_iK(x_i,\cdot)$. Let $K\in\mathbb R^{n\times n}$ be the training Gram matrix and $k_x=(K(x_1,x),\ldots,K(x_n,x))^T$. The representer theorem gives

$$
\alpha=(K+\lambda I)^{-1}y,\qquad
\boxed{\hat f(x)=k_x^T(K+\lambda I)^{-1}y}.
$$

This convention has no intercept; an unregularized intercept requires centering or an explicit augmented block system. As $\lambda\to0$, use a pseudoinverse when necessary. A dense Gram matrix costs $O(n^2)$ memory and the kernel-ridge solve costs $O(n^3)$ time. SMO performs cheap pair updates, but its iteration count has no simple data-independent bound; kernel evaluations and cache management usually dominate.

## [ML-BANK-7, PER14S-9, PER14S-11]

### Problem

(MAP and ML)

1. Given a sequence of samples, use maximum likelihood and maximum a posteriori estimation to estimate the corresponding parameter.
2. How should the parameter be estimated using a full Bayesian method? What are the disadvantages of the full Bayesian method?

> Source note: PER14S-9 and PER14S-11 instantiate the ML and MAP tasks with a two-coin observation and a discrete prior; the bank statement is the generic version.

### Solution

**中文解题主线。**

1. **Maximum likelihood and MAP.** 对独立样本 $D=(x_1,\ldots,x_n)$，似然是 $p(D\mid\theta)=\prod_i p(x_i\mid\theta)$。ML 只最大化似然；MAP 还乘以先验 $p(\theta)$。二者都返回一个点估计，MAP 可以看成在 log-likelihood 上加入正则项 $\log p(\theta)$。

用硬币例子可检查公式：若观察到 $s$ 次正面、$n-s$ 次反面，$\hat\theta_{ML}=s/n$；Beta$(a,b)$ 先验给出 Beta$(s+a,n-s+b)$ 后验，内部模态为 $(s+a-1)/(n+a+b-2)$（边界参数需单独处理）。

合并题目中的两硬币观测为：Coin 1 出现一次 Head，Coin 2 依次出现 Head、Tail、Tail，且 $P(H\mid\text{Coin 1})=\theta$、$P(H\mid\text{Coin 2})=3\theta$。因此参数域为 $0\le\theta\le1/3$，似然为

$$
L(\theta)=\theta(3\theta)(1-3\theta)^2=3\theta^2(1-3\theta)^2,
$$

其最大值在 $\hat\theta_{\mathrm{ML}}=1/6$ 处取得。若采用 PER14S-11 的离散先验 $P(\theta=0.1)=0.3$、$P(\theta=0.3)=0.7$，则未归一化后验质量分别为 $0.3L(0.1)=0.00441$ 和 $0.7L(0.3)=0.00189$；归一化后为 $0.7$ 与 $0.3$，所以 $\hat\theta_{\mathrm{MAP}}=0.1$。

2. **Full Bayesian estimation.** Full Bayesian 不选择单个参数，而保留完整后验，并对参数积分得到预测分布；其代价是先验依赖、积分/采样开销和高维近似困难。

**补充推导与公式。**

1. **Maximum likelihood and MAP.** For data $D=(x_1,\ldots,x_n)$ and parameter $\theta$, the likelihood is

$$
p(D\mid\theta)=\prod_{i=1}^n p(x_i\mid\theta).
$$

The maximum-likelihood estimate is

$$
\hat\theta_{\mathrm{ML}}=\arg\max_\theta p(D\mid\theta)
=\arg\max_\theta\sum_i\log p(x_i\mid\theta).
$$

Given a prior $p(\theta)$, the maximum-a-posteriori estimate is

$$
\hat\theta_{\mathrm{MAP}}=\arg\max_\theta p(\theta\mid D)
=\arg\max_\theta\left[\sum_i\log p(x_i\mid\theta)+\log p(\theta)\right].
$$

For example, for Bernoulli observations with $s$ successes and a $\operatorname{Beta}(a,b)$ prior,

$$
\hat\theta_{\mathrm{ML}}=\frac{s}{n},\qquad
\theta\mid D\sim\operatorname{Beta}(s+a,n-s+b).
$$

When $s+a>1$ and $n-s+b>1$, the MAP estimate is

$$
\hat\theta_{\mathrm{MAP}}=\frac{s+a-1}{n+a+b-2};
$$

if a posterior shape parameter is at most $1$, the mode is at the corresponding boundary.

For the concrete two-coin observations in the merged PER14S variants, Coin 1 is observed as Head and Coin 2 as Head, Tail, Tail, with
$P(H\mid\text{Coin 1})=\theta$ and $P(H\mid\text{Coin 2})=3\theta$. Thus $0\le\theta\le1/3$ and

$$
L(\theta)=\theta(3\theta)(1-3\theta)^2=3\theta^2(1-3\theta)^2.
$$

Maximizing this likelihood gives

$$
\boxed{\hat\theta_{\mathrm{ML}}=\frac16}.
$$

For the discrete prior $P(\theta=0.1)=0.3$ and $P(\theta=0.3)=0.7$, the unnormalized posterior masses are

$$
0.3L(0.1)=0.00441,\qquad 0.7L(0.3)=0.00189.
$$

Their sum is $0.0063$, so the normalized posterior masses are $0.7$ at $0.1$ and $0.3$ at $0.3$. Therefore

$$
\boxed{\hat\theta_{\mathrm{MAP}}=0.1}.
$$

2. **Full Bayesian estimation.** Full Bayesian estimation retains the whole posterior

$$
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{\int p(D\mid\vartheta)p(\vartheta)\,d\vartheta}
$$

and predicts a new observation by averaging over it:

$$
p(x_*\mid D)=\int p(x_*\mid\theta)p(\theta\mid D)\,d\theta.
$$

It is preferable when parameter uncertainty matters, but the normalizing integral and predictive integral can be analytically intractable and expensive to approximate in high dimensions. It also depends on the chosen prior and may require MCMC or variational approximations, which introduce computation or approximation error.

## [ML-BANK-8]

### Problem

(Bayesian network)

1. Given a Bayesian network and an observation of one random variable, compute the probability distribution of another random variable.
2. Given a Bayesian network and a conditioned random variable, determine whether two other random variables are independent. A formula-based argument or the moralization method may be used.
3. Given evidence variables and a query variable in a Bayesian network, use Gibbs sampling to compute the query distribution. Use the Markov blanket to compute the conditional distribution of an updated variable.

> Source note: PER20S-AI5, PER20S-MLI4, and AI22F-1 contain concrete structure-learning, Gibbs, or Markov-blanket tasks rather than this complete three-part bank prompt, so they remain separately listed.

### Solution

**中文解题主线。**

1. **查询分布。** 贝叶斯网络由有向无环图和每个节点给定父节点后的条件概率表组成，联合分布按节点因子化。给定证据后，对隐藏变量求和（连续变量则积分）并归一化即可得到查询分布；实际计算可用变量消元。

2. **条件独立。** 条件独立既可直接验证 $p(x,y\mid z)=p(x\mid z)p(y\mid z)$，也可用 d-separation。moralization 方法是在祖先图中把共同子节点的父节点相连、去掉方向，再检查无向图中删除条件节点后是否断开。

3. **Gibbs sampling.** Gibbs 采样固定证据变量，随机初始化其余变量，轮流按 Markov blanket 的条件分布重采样。对节点 $X_i$，其条件概率正比于自身父节点因子和所有子节点因子的乘积；烧入后统计查询变量频率就得到近似后验。要说明初始状态、烧入和收敛假设，不能把一次采样当成精确答案。

**补充推导与公式。**

1. **Query distribution.** Let a Bayesian network have nodes $X_1,\ldots,X_m$ and parent sets $\operatorname{pa}_i$. Its joint distribution factorizes as

$$
p(x_1,\ldots,x_m)=\prod_{i=1}^m p(x_i\mid x_{\operatorname{pa}_i}).
$$

For query $Q$ and evidence $E=e$,

$$
p(q\mid e)=\frac{\sum_{h}\prod_i p(x_i\mid x_{\operatorname{pa}_i})}{\sum_{q',h}\prod_i p(x_i\mid x_{\operatorname{pa}_i})},
$$

where $h$ ranges over unobserved non-query variables (replace sums by integrals for continuous variables). Variable elimination computes these sums without enumerating every complete assignment when the network has suitable treewidth.

2. **Conditional independence.** Two variables $X$ and $Y$ are conditionally independent given $Z$ exactly when

$$
p(x,y\mid z)=p(x\mid z)p(y\mid z)
$$

for all relevant values. Graphically, this is d-separation: every path between $X$ and $Y$ must be blocked by $Z$; a non-collider blocks a path when it is in $Z$, while a collider blocks it unless the collider or one of its descendants is observed. Equivalently, form the ancestral graph of $X\cup Y\cup Z$, connect co-parents (moralize), drop directions, and check whether $Z$ separates $X$ and $Y$ in the resulting undirected graph.

3. **Gibbs sampling.** For Gibbs sampling, keep evidence variables fixed and initialize every non-evidence variable. At each sweep, for every non-evidence node $X_i$, sample

$$
p(x_i\mid x_{-i},e)=p(x_i\mid\operatorname{MB}(X_i))
\propto p(x_i\mid\operatorname{pa}_i)\prod_{Y\in\operatorname{ch}(X_i)}p(y\mid\operatorname{pa}_Y),
$$

then normalize over the possible values of $x_i$. After burn-in, the empirical frequency of $Q=q$ over retained samples estimates $p(Q=q\mid e)$. Under the usual irreducibility and aperiodicity conditions the chain converges to the desired posterior; one sweep costs one local-conditional update per non-evidence node.

## [ML-BANK-9, PER14S-10, PER14S-19]

### Problem

(EM algorithm)

1. Apply coordinate descent to

$$
J(c,\mu)=\sum_{i=1}^{N}\left\|x^{(i)}-\mu_{c^{(i)}}\right\|^2
$$

and derive the parameter updates for $k$-means.
2. Derive the EM iteration formulas for a Gaussian mixture model and explain the relationship between GMM and $k$-means.
3. Derive the EM iteration formula for a general problem.
4. Prove convergence of the EM algorithm.

> Source note: PER14S-10 gives a mixture-density EM instance and PER14S-19 asks for the convergence proof; the bank statement retains the broader set of EM tasks.

### Solution

**中文解题主线。**

1. **$k$-means coordinate descent.** $k$-means 的目标对标签 $c$ 和中心 $\mu$ 分别优化：固定中心时每个样本选最近中心，固定标签时每个中心取所属样本均值。两步都不会增加目标函数。

2. **Gaussian-mixture EM and its relation to $k$-means.** GMM 的 EM 用责任度 $\gamma_{ik}$ 表示样本 $i$ 属于成分 $k$ 的后验概率。E 步由 Bayes 公式计算责任度，M 步用责任度加权更新混合权重、均值和协方差。$k$-means 可以看成等方差 GMM 在方差趋于零时的硬分配极限。

3. **General EM iteration.** 一般 EM 令 $z$ 为隐变量，$q(z)=p(z\mid x,\theta^{old})$，最大化 $Q(\theta\mid\theta^{old})=\mathbb E_q[\log p(x,z\mid\theta)]$。Jensen/ KL 分解给出观测对数似然的单调性：E 步使下界在旧参数处紧，M 步提高下界。

4. **Convergence.** 单调性加上对数似然上界意味着目标值收敛；在连续性、可微性和内点条件下，任何参数聚点满足一阶驻点条件，但不保证全局最优，也不总保证参数序列本身收敛。高斯混合若协方差允许退化，对数似然可能无上界，需限制协方差或正则化。

**补充推导与公式。**

1. **$k$-means coordinate descent.** For $k$-means,

$$
J(c,\mu)=\sum_{i=1}^N\|x^{(i)}-\mu_{c^{(i)}}\|_2^2.
$$

With centers fixed,

$$
c^{(i)}\leftarrow\arg\min_{1\le k\le K}\|x^{(i)}-\mu_k\|_2^2.
$$

With assignments fixed, let $C_k=\{i:c^{(i)}=k\}$. Differentiating with respect to $\mu_k$ yields

$$
\mu_k\leftarrow\frac{1}{|C_k|}\sum_{i\in C_k}x^{(i)},
$$

for nonempty $C_k$. Each coordinate update minimizes $J$ over that coordinate, so the objective is non-increasing.

2. **Gaussian-mixture EM and its relation to $k$-means.** For a $K$-component Gaussian mixture with parameters $(\pi_k,\mu_k,\Sigma_k)$, the E-step responsibilities are

$$
\gamma_{ik}=P(z_i=k\mid x_i,\theta^{old})
=\frac{\pi_k\,\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_{r=1}^K\pi_r\,\mathcal N(x_i\mid\mu_r,\Sigma_r)}.
$$

Let $N_k=\sum_i\gamma_{ik}$. The M-step is

$$
\boxed{\pi_k=\frac{N_k}{N}},\qquad
\boxed{\mu_k=\frac{1}{N_k}\sum_i\gamma_{ik}x_i},
$$

$$
\boxed{\Sigma_k=\frac{1}{N_k}\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^T}.
$$

For equal spherical covariances and variance tending to zero, each responsibility concentrates on the closest mean, and the GMM updates reduce to the hard $k$-means assignment and mean update. $k$-means therefore optimizes distortion, whereas GMM models soft membership and a density.

3. **General EM iteration.** For a general latent-variable model with observed data $x$ and latent variable $z$, define

$$
Q(\theta\mid\theta^{old})
=\mathbb E_{p(z\mid x,\theta^{old})}[\log p(x,z\mid\theta)].
$$

The EM iteration is

$$
\text{E-step: }q(z)=p(z\mid x,\theta^{old}),
\qquad
\text{M-step: }\theta^{new}\in\arg\max_\theta Q(\theta\mid\theta^{old}).
$$

For any distribution $q$,

$$
\log p(x\mid\theta)=\mathcal F(q,\theta)+\operatorname{KL}\left(q(z)\middle\|p(z\mid x,\theta)\right),
$$

where $\mathcal F(q,\theta)=\mathbb E_q[\log p(x,z\mid\theta)]+H(q)$. At the E-step, $q=p(z\mid x,\theta^{old})$, so the KL term is zero and the bound is tight at $\theta^{old}$. The M-step increases $\mathcal F$ (the entropy term is fixed), hence

$$
\log p(x\mid\theta^{new})\ge \mathcal F(q,\theta^{new})
\ge \mathcal F(q,\theta^{old})=\log p(x\mid\theta^{old}).
$$

4. **Convergence.** Thus the observed-data log-likelihood is non-decreasing. If it is bounded above, its values converge. Under standard regularity conditions, every accumulation point of the parameter sequence is a stationary point, but EM can converge to a local maximum or saddle point rather than the global maximum. In an unconstrained Gaussian mixture, a covariance can collapse onto one observation and make the likelihood unbounded; covariance constraints or regularization are then required for the boundedness assumption.

## [ML-BANK-10, PER14S-17]

### Problem

(Ensemble methods)

1. Prove that for $N$ mutually independent classifiers using majority voting, the error rate decreases exponentially in $N$ (you may use Hoeffding's inequality).
2. For AdaBoost, briefly explain the additive model and, by minimizing

$$
L=\mathbb E_{x\sim D}\left[e^{-y f(x)}\right],
$$

derive the update formula for the sample weights.
3. Prove that bagging reduces variance, and briefly describe the random-forest model.

> Source note: PER14S-17 asks for the bagging variance proof as a narrower variant; the bank wording also retains the majority-vote and AdaBoost parts.

### Solution

**中文解题主线。**

1. **Majority voting.** 令第 $j$ 个分类器的错误指示变量为 $Z_j$，若各自错误率为 $p<1/2$ 且相互独立，则多数投票错误意味着 $\sum_jZ_j\ge N/2$。Hoeffding 不等式直接给出 $\Pr(\text{error})\le\exp[-2N(1/2-p)^2]$；奇数 $N$ 可避免平票。非同分布分类器只需把 $p$ 换成平均错误率并使用独立的 Hoeffding 版本。

2. **AdaBoost.** AdaBoost 以加法模型 $F_t(x)=F_{t-1}(x)+\alpha_th_t(x)$，其中 $y,h_t(x)\in\{-1,1\}$。把上一轮的指数损失归一化成 $D_t$，弱分类器先最小化加权错误率 $\epsilon_t$，再对 $\alpha$ 做一维最小化，得到 $\alpha_t=\frac12\log((1-\epsilon_t)/\epsilon_t)$。样本权重按 $e^{-\alpha_ty_ih_t(x_i)}$ 更新，误分样本增权、分对样本减权。

3. **Bagging and random forests.** Bagging 的平均预测方差可用协方差展开。若每棵树方差为 $\sigma^2$、任意两棵的相关系数为 $\rho$，则平均器方差为 $\rho\sigma^2+(1-\rho)\sigma^2/N$，在 $0\le\rho\le1$ 时不超过单棵树。随机森林在 bootstrap 之外，每个节点只随机抽取部分特征寻找切分，降低树间相关性，再对树做投票或平均。

**补充推导与公式。**

1. **Majority voting.** Let $Z_j$ indicate that classifier $j$ makes an error, and assume independent classifiers with $P(Z_j=1)=p<1/2$. A majority-vote error implies $N^{-1}\sum_jZ_j\ge1/2$. Therefore Hoeffding's inequality gives

$$
P(\text{majority error})
\le P\left(\frac1N\sum_jZ_j-p\ge\frac12-p\right)
\le \exp\left[-2N\left(\frac12-p\right)^2\right].
$$

Thus the error decreases exponentially in $N$. For independent, non-identically distributed classifiers, the same conclusion holds with $p$ replaced by the average error $N^{-1}\sum_jp_j$, provided that average is below $1/2$.

2. **AdaBoost.** AdaBoost uses the additive classifier

$$
F_T(x)=\sum_{t=1}^T\alpha_th_t(x),\qquad h_t(x)\in\{-1,1\},
$$

and predicts $\operatorname{sign}(F_T(x))$. Suppose $D_t$ is the normalized distribution proportional to $\exp[-y_iF_{t-1}(x_i)]$. For a candidate weak classifier $h_t$, let

$$
\epsilon_t=\sum_iD_t(i)\mathbf 1\{y_i\ne h_t(x_i)\}.
$$

The part of the exponential loss depending on $\alpha$ is

$$
L_t(\alpha)=\sum_iD_t(i)e^{-\alpha y_ih_t(x_i)}
=(1-\epsilon_t)e^{-\alpha}+\epsilon_te^\alpha.
$$

Setting its derivative to zero yields

$$
-(1-\epsilon_t)e^{-\alpha}+\epsilon_te^\alpha=0,
\qquad
\boxed{\alpha_t=\frac12\log\frac{1-\epsilon_t}{\epsilon_t}}.
$$

The next normalized weights are

$$
\boxed{D_{t+1}(i)=\frac{D_t(i)e^{-\alpha_ty_ih_t(x_i)}}{Z_t}},
$$

where

$$
Z_t=(1-\epsilon_t)e^{-\alpha_t}+\epsilon_te^{\alpha_t}.
$$

Correctly classified examples are multiplied by $e^{-\alpha_t}$ and misclassified examples by $e^{\alpha_t}$.

3. **Bagging and random forests.** For bagging, let $\hat f_1,\ldots,\hat f_B$ have variance $\sigma^2$ and pairwise covariance $\rho\sigma^2$. The average $\bar f=B^{-1}\sum_b\hat f_b$ has

$$
\begin{aligned}
\operatorname{Var}(\bar f)
&=\frac1{B^2}\left(B\sigma^2+B(B-1)\rho\sigma^2\right)\\
&=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2\le\sigma^2
\end{aligned}
$$

for $0\le\rho\le1$. Bootstrap resampling and feature randomization reduce correlation; averaging therefore lowers variance while leaving the mean approximately unchanged. A random forest grows many usually deep decision trees on bootstrap samples and, at every split, searches only a random subset of features. It outputs the majority vote for classification or the mean for regression; out-of-bag samples can estimate prediction error.

## [ML-BANK-11, PER14S-13]

### Problem

(Clustering) For hierarchical clustering, discuss the advantages and disadvantages of the minimum, maximum, and mean inter-cluster distances. Explain how the result is represented by a dendrogram and compare hierarchical clustering with $k$-means.

> Source note: PER14S-13 applies the same linkage, dendrogram, and $k$-means comparison to a query data set.

### Solution

**中文解题主线。**

设两个簇为 $A,B$，三种 linkage 分别是

$$
d_{\min}(A,B)=\min_{x\in A,y\in B}d(x,y),\qquad
d_{\max}(A,B)=\max_{x\in A,y\in B}d(x,y),
$$

$$
d_{\mathrm{avg}}(A,B)=\frac{1}{|A||B|}\sum_{x\in A}\sum_{y\in B}d(x,y).
$$

凝聚式层次聚类从每个样本一个簇开始，每一步合并 linkage 最小的两个簇。single linkage 只看最近的一对点，能连接非球形结构但会出现 chaining：一串桥接点就能把两个簇连起来，并且容易受噪声影响。complete linkage 看最远的一对点，偏好直径较小、紧凑的簇，能抑制 chaining，但对离群点和细长簇很敏感。average linkage 取所有跨簇距离的均值，是两者的折中，通常比 complete 对单个离群点稳健、又比 single 少 chaining，但仍依赖距离尺度和簇大小。

每次合并的距离作为 dendrogram 的高度；在某个高度水平切开树，或指定簇数向下切割，就得到一组平坦簇。树同时保留了从细粒度到粗粒度的所有层次，因此不必一开始指定 $k$，但最终的切割阈值仍需选择。朴素实现需要保存 $O(n^2)$ 距离并可能花费 $O(n^3)$ 时间；不同 linkage 有更快的维护方法。

$k$-means 直接最小化簇内平方和，必须预先给定 $k$，适合数值型欧氏空间中的近似球形簇；它通常较快，但对初始化敏感，只保证收敛到局部最优。层次聚类能发现嵌套结构并给出 dendrogram，却更耗内存和时间，且结果依赖 linkage、距离度量和切割位置。

**补充推导与公式。**

For two clusters $A$ and $B$, the three common linkage distances are

$$
d_{\min}(A,B)=\min_{x\in A,y\in B}d(x,y),\qquad
d_{\max}(A,B)=\max_{x\in A,y\in B}d(x,y),
$$

$$
d_{\mathrm{avg}}(A,B)=\frac{1}{|A||B|}\sum_{x\in A}\sum_{y\in B}d(x,y).
$$

Agglomerative hierarchical clustering starts with singleton clusters and repeatedly merges the pair with smallest linkage distance. Single linkage can connect non-convex components and is computationally simple, but a chain of nearby points can join otherwise separate clusters; it is also sensitive to noise and bridges. Complete linkage favors compact clusters and suppresses chaining, but its maximum is highly sensitive to an outlier and it can split elongated or non-spherical clusters. Average linkage is a compromise: it is less affected by one extreme pair than complete linkage and less prone to chaining than single linkage, although it still depends on the distance scale and on cluster sizes.

The merge distance is recorded as the height of a dendrogram. Cutting the dendrogram at a horizontal threshold, or cutting it to retain a prescribed number of branches, produces a flat clustering. The full tree represents clusterings at all resolutions, so a value of $k$ is not required during construction, although a final cut must still be selected. A naive implementation stores $O(n^2)$ pairwise distances and can take $O(n^3)$ time; specialized linkage updates can improve the time.

$k$-means instead minimizes within-cluster squared Euclidean distance, requires $k$ in advance, and is most suitable for roughly spherical numeric clusters. It is usually faster but depends on initialization and only guarantees a local optimum. Hierarchical clustering can expose nested structure and provides a dendrogram, at the cost of more memory and computation and sensitivity to the linkage, distance metric, and cut level.

## [ML-BANK-12]

### Problem

(Nearest neighbors) Assume that for every $x$ and every sufficiently small positive $\varepsilon$, a training sample can be found within distance $\varepsilon$ of $x$. Prove that the generalization error of $k$-nearest-neighbor classification is at most twice the error of the Bayes-optimal classifier.

### Solution

**中文解题主线。**

令 $\eta(x)=P(Y=1\mid X=x)$，Bayes 分类器在 $x$ 的条件错误率为

$$
b(x)=\min\{\eta(x),1-\eta(x)\},\qquad R^*=\mathbb E[b(X)].
$$

题设的邻域稠密性保证在大样本、固定 $k$ 的局部极限中，$k$ 个近邻的特征都趋近于 $x$；因此它们的标签可视为条件独立的 Bernoulli$(\eta(x))$ 样本。若 $\eta(x)\le1/2$，Bayes 标签为 $0$，$k$-NN 出错需要至少 $k/2$ 个近邻标签为 $1$（平票按最坏情况计入）。设 $M$ 是这些标签中的正类数，则由 Markov 不等式

$$
P(M\ge k/2)\le\frac{\mathbb E[M]}{k/2}=2\eta(x)=2b(x).
$$

当 $\eta(x)>1/2$ 时交换两类，得到 $P(\text{error}\mid x)\le2(1-\eta(x))=2b(x)$。对 $X$ 积分即得结论。对 $k=1$ 可以直接得到极限条件错误率 $2\eta(x)(1-\eta(x))$，它也不超过 $2b(x)$。有限样本的错误率在上述邻居收敛条件下趋近这个局部极限；如果样本不满足邻域覆盖或 $k$ 随样本数增长过快，不能直接套用该证明。

**补充推导与公式。**

Let

$$
\eta(x)=P(Y=1\mid X=x),\qquad b(x)=\min\{\eta(x),1-\eta(x)\}.
$$

The Bayes classifier has conditional error $b(x)$ and risk $R^*=\mathbb E[b(X)]$. Under the stated neighborhood assumption, for a fixed $k$ and an increasing sample size, the $k$ nearest feature vectors to $x$ converge to $x$. Conditional on $X=x$, their labels therefore have the limiting distribution of $k$ independent Bernoulli variables with success probability $\eta(x)$.

Suppose first that $\eta(x)\le1/2$, so that the Bayes label is $0$. Let $M$ be the number of positive labels among the $k$ neighbors. A majority-vote error requires $M\ge k/2$ (count a tie as an error to obtain an upper bound). Since $\mathbb E[M]=k\eta(x)$, Markov's inequality gives

$$
P(\text{k-NN error}\mid X=x)
\le P(M\ge k/2)
\le\frac{\mathbb E[M]}{k/2}
=2\eta(x)=2b(x).
$$

If $\eta(x)>1/2$, apply the same argument to the number of negative labels. Then

$$
P(\text{k-NN error}\mid X=x)\le2(1-\eta(x))=2b(x).
$$

Taking expectation over $X$ yields the asymptotic bound

$$
R_{k\text{-NN}}\le2\mathbb E[b(X)]=2R^*.
$$

For the special case $k=1$, the limiting conditional error is exactly $2\eta(x)(1-\eta(x))$, which is at most $2\min\{\eta(x),1-\eta(x)\}$. The statement is an asymptotic result; the neighborhood assumption is what makes the local-label limit valid.

## [ML-BANK-13, ML24F-SAI-13]

### Problem

(Principal component analysis)

1. Show that the eigenvalue-decomposition method for PCA is equivalent to finding a projection to a lower-dimensional space that minimizes the reconstruction error of the samples.
2. Show that the eigenvalue-decomposition method for PCA is equivalent to finding a projection to a lower-dimensional space that maximizes the variance of the projected samples.

> Source note: ML24F-SAI-13 asks only for the minimizing reconstruction-error objective; the bank statement retains both equivalent PCA characterizations.

### Solution

**中文解题主线。**

1. **Reconstruction-error characterization.** 先对样本中心化，令 $x_i\in\mathbb R^d$ 且 $\sum_i x_i=0$，协方差矩阵为

$$
S=\frac1n\sum_{i=1}^n x_ix_i^T=V\Lambda V^T,
$$

其中特征值按 $\lambda_1\ge\cdots\ge\lambda_d\ge0$ 排列。取列正交矩阵 $U\in\mathbb R^{d\times r}$，投影坐标为 $z_i=U^Tx_i$，重构为 $\hat x_i=UU^Tx_i$。正交投影满足

$$
\|x_i-UU^Tx_i\|^2=\|x_i\|^2-\|U^Tx_i\|^2.
$$

因此总重构误差等于总平方范数减去 $n\operatorname{tr}(U^TSU)$。最小化重构误差等价于最大化 $\operatorname{tr}(U^TSU)$；由 Rayleigh--Ritz 定理，最优 $U$ 是前 $r$ 个最大特征值的特征向量。

2. **Projected-variance characterization.** 投影样本的总方差正是

$$
\frac1n\sum_i\|U^Tx_i\|^2=\operatorname{tr}(U^TSU).
$$

所以最大化投影方差与最小化重构误差给出同一组主子空间。未中心化时应先减去样本均值，再把均值加回重构结果。若 $r<d$ 且 $\lambda_r>\lambda_{r+1}$，最优 $r$ 维主子空间唯一（基向量仍可有符号或重根内旋转的不唯一性）；若 $r<d$ 且 $\lambda_r=\lambda_{r+1}$，截断跨过重根，最优子空间一般不唯一，可在该重根特征空间内选择适当的 $r$ 维子空间。

**补充推导与公式。**

1. **Reconstruction-error characterization.** Center the observations, so that $\sum_{i=1}^n x_i=0$, and define

$$
S=\frac1n\sum_{i=1}^n x_ix_i^T=V\Lambda V^T,
$$

where $\lambda_1\ge\cdots\ge\lambda_d\ge0$. Let $U\in\mathbb R^{d\times r}$ satisfy $U^TU=I_r$. The projection coordinate and its reconstruction are

$$
z_i=U^Tx_i,\qquad \hat x_i=Uz_i=UU^Tx_i.
$$

Because $UU^T$ is an orthogonal projector,

$$
\|x_i-UU^Tx_i\|_2^2=\|x_i\|_2^2-\|U^Tx_i\|_2^2.
$$

Consequently,

$$
\begin{aligned}
\frac1n\sum_i\|x_i-UU^Tx_i\|_2^2
&=\frac1n\sum_i\|x_i\|_2^2-\frac1n\sum_i\|U^Tx_i\|_2^2\\
&=\operatorname{tr}(S)-\operatorname{tr}(U^TSU).
\end{aligned}
$$

The first term is independent of $U$. Thus minimizing reconstruction error is equivalent to

$$
\max_{U^TU=I_r}\operatorname{tr}(U^TSU).
$$

By the Rayleigh--Ritz theorem, this maximum is attained by taking $U=V_r$, the eigenvectors associated with the $r$ largest eigenvalues. The minimum reconstruction error is $\sum_{j=r+1}^d\lambda_j$ (up to the factor $n$ if the unnormalized sum is used).

2. **Projected-variance characterization.** The variance of the projected centered observations is

$$
\frac1n\sum_i\|z_i\|_2^2
=\frac1n\sum_i x_i^TUU^Tx_i
=\operatorname{tr}(U^TSU).
$$

Therefore maximizing projected variance has exactly the same optimization problem and the same solution. For uncentered data, subtract the sample mean before projection and add it back to each reconstruction. If $r<d$ and $\lambda_r>\lambda_{r+1}$, the optimal $r$-dimensional principal subspace is unique, although its basis vectors may still have sign or within-eigenspace rotation ambiguities. If $r<d$ and $\lambda_r=\lambda_{r+1}$, the cutoff crosses a repeated eigenvalue and the optimal subspace is generally non-unique: any suitable $r$-dimensional choice inside that tied eigenspace is optimal.

## [ML-BANK-14]

### Problem

(PAC learning and VC dimension)

> Source note: The DOCX extraction duplicates parts of the VC formulas; the four original hypothesis classes are retained in normalized notation.

1. Prove that, with sufficiently many samples, the empirical error and generalization error of every hypothesis are close with high probability.
2. Prove that, with sufficiently many samples, the generalization error of the hypothesis obtained by minimizing empirical error is close to the minimum generalization error in the hypothesis space with high probability.
3. Compute the VC dimension of each of the following hypothesis classes:

   - $h(x)=I(a<x)$;
   - $h(x)=I(a<x<b)$;
   - $h(x)=I(a\sin x>0)$;
   - $h(x)=I(\sin(x+a)>0)$;

> Source note: PER20S-AI1, ML21-5, and ML24F-SAI-6 ask individual VC/PAC definitions or bounds; the bank statement retains the full uniform-convergence and four-class exercise.

### Solution

**中文解题主线。**

1. **Uniform convergence.** 设 $R(h)=P_{(X,Y)}(h(X)\ne Y)$ 是真实误差，$\hat R_S(h)$ 是 $m$ 个独立样本上的经验误差。对固定 $h$，Hoeffding 给出

$$
P\left(|R(h)-\hat R_S(h)|>\varepsilon\right)\le2e^{-2m\varepsilon^2}.
$$

若假设类有限，联合界得到 $2|H|e^{-2m\varepsilon^2}$；若 $H$ 无限但 VC 维为 $d$，先用对称化和增长函数 $\Pi_H(2m)$，再用 Sauer 引理 $\Pi_H(2m)\le(e\,2m/d)^d$。因此样本数为 $O((d\log(1/\varepsilon)+\log(1/\delta))/\varepsilon^2)$ 时可保证所有假设同时接近。

2. **ERM generalization.** 令 $\hat h$ 是 ERM，$h^*=\arg\min_{h\in H}R(h)$（不存在时取任意 $\varepsilon$-最优假设）。在统一偏差不超过 $\varepsilon$ 的事件上，

$$
R(\hat h)\le\hat R(\hat h)+\varepsilon
\le\hat R(h^*)+\varepsilon
\le R(h^*)+2\varepsilon.
$$

这说明 ERM 的真实误差接近类内最优，而不是只说明训练误差小。

3. **VC-dimension calculations.** 四个 VC 维计算都把输入域取为实数。按题目中的四个嵌套类分别记为 3(a)--3(d)：

   - **3(a)** 单侧阈值类的正例集合是射线，VC 维为 $1$。
   - **3(b)** 区间类的正例集合是一个区间，VC 维为 $2$。
   - **3(c)** $I(a\sin x>0)$ 中参数 $a$ 只有正、负、零三种有效情形，最多产生固定模式、其补模式和全零模式，所以 VC 维为 $1$。
   - **3(d)** $I(\sin(x+a)>0)$ 是圆周上长度固定为半周的滑动区间，可打散两个非对径点；任意三个点若不能落在同一半圆中就不能实现全正标记，若能落在同一半圆中则其互补半圆对应的全负/某个交替标记会缺失，因此 VC 维为 $2$。

**补充推导与公式。**

1. **Uniform convergence.** Let

$$
R(h)=P(h(X)\ne Y),\qquad
\widehat R_S(h)=\frac1m\sum_{i=1}^m\mathbf 1\{h(X_i)\ne Y_i\}.
$$

For a fixed hypothesis, Hoeffding's inequality gives

$$
P\left(\left|R(h)-\widehat R_S(h)\right|>\varepsilon\right)
\le2e^{-2m\varepsilon^2}.
$$

If $H$ is finite, a union bound gives

$$
P\left(\sup_{h\in H}|R(h)-\widehat R_S(h)|>\varepsilon\right)
\le2|H|e^{-2m\varepsilon^2}.
$$

Thus $m\ge[\log(2|H|/\delta)]/(2\varepsilon^2)$ suffices for probability at least $1-\delta$. For an infinite class with VC dimension $d$, the standard symmetrization and growth-function bound is

$$
P\left(\sup_{h\in H}|R(h)-\widehat R_S(h)|>\varepsilon\right)
\le4\Pi_H(2m)e^{-m\varepsilon^2/8},
$$

where Sauer's lemma gives $\Pi_H(2m)\le(e\,2m/d)^d$ for $2m\ge d$. Hence

$$
m=O\left(\frac{d\log(1/\varepsilon)+\log(1/\delta)}{\varepsilon^2}\right)
$$

is sufficient for uniform convergence.

2. **ERM generalization.** Let $\hat h\in\arg\min_{h\in H}\widehat R_S(h)$ and let $h^*$ minimize $R(h)$ over $H$. On the uniform-convergence event,

$$
\begin{aligned}
R(\hat h)&\le\widehat R_S(\hat h)+\varepsilon\\
&\le\widehat R_S(h^*)+\varepsilon\\
&\le R(h^*)+2\varepsilon.
\end{aligned}
$$

Therefore ERM is within $2\varepsilon$ of the best population error in $H$ with probability at least $1-\delta$. The same statement with an additional optimization error holds for approximate ERM.

3. **VC-dimension calculations.** For the listed one-dimensional classes:

   - **3(a)** $H_1=\{I(a<x):a\in\mathbb R\}$ has VC dimension $1$. One point can receive either label by moving $a$, but for two ordered points $x_1<x_2$ the labeling $(1,0)$ is impossible.
   - **3(b)** $H_2=\{I(a<x<b):a<b\}$ has VC dimension $2$. Any two ordered points realize all four labelings, while on three ordered points the pattern $(1,0,1)$ cannot be the indicator of one interval.
   - **3(c)** $H_3=\{I(a\sin x>0):a\in\mathbb R\}$ has VC dimension $1$. For $a>0$ it is the fixed pattern $I(\sin x>0)$, for $a<0$ its complement, and for $a=0$ it is all zero; two points cannot realize all four labelings.
   - **3(d)** $H_4=\{I(\sin(x+a)>0):a\in\mathbb R\}$ has VC dimension $2$. Choose two non-antipodal points on the circle; a semicircle of phases can include either point separately or both/neither. For three points in cyclic order, if every circular gap is less than $\pi$, no semicircle contains all three, so the all-one labeling is impossible. If some gap is at least $\pi$, label the two endpoints of such a largest gap positive and the intervening point negative; any semicircle containing both endpoints along the shorter complementary arc also contains the intervening point, so this labeling is impossible (with boundary ties handled by a limiting phase). Thus no three points are shattered, and $\operatorname{VCdim}(H_4)=2$.

## [ML-BANK-15, PER14S-16, PER14S-18]

### Problem

(Probabilistic graphical models)

1. Write the joint probability distribution of a hidden Markov model and use it to compute the probability of a particular sequence.
2. Given a Markov random field and its potential functions, compute the joint and conditional probabilities.

> Source note: PER14S-16 supplies an MRF calculation and conditional-independence instance, while PER14S-18 supplies an HMM forward-model instance; the bank wording retains both model families.

### Solution

**中文解题主线。**

1. **Hidden Markov model.** HMM 的隐藏状态 $S_t$ 满足一阶 Markov 性，观测 $O_t$ 在给定当前状态后与其他变量条件独立。设初始分布为 $\pi$、转移概率为 $a_{ij}$、发射概率为 $b_j(o)$，则完整状态和观测序列的联合概率是初始、转移、发射三类因子的乘积。若只给出观测序列，直接枚举 $K^T$ 个隐藏状态序列并计算每个长度为 $T$ 的乘积需要 $O(TK^T)$ 时间；forward 动态规划把它降到 $O(TK^2)$。

2. **Markov random field.** MRF 用无向图和势函数表示联合分布。按标准定义，势函数应为非负函数且不必单独归一化；先把所有团势相乘，再除以配分函数 $Z$。不过，PER14S-16 给出的多项式因子在 $\{-1,1\}^3$ 的部分取值为负，因此下面的数值题明确沿用来源的 signed-factor/product-weight 约定（也可理解为来源用能量导出的未归一化项作简写）；严格按标准 MRF 定义时，这些原式并不是合法的非负势函数。给定其他节点时，只有包含待求节点的势函数保留下来，因而条件分布可以直接归一化计算。二元 pairwise MRF 是 unary 势和 edge 势的特例。对 PER14S-16 的具体势函数（$x,y,z\in\{-1,1\}$），在 $x=1$ 时，$(y,z)$ 的未归一化权重分别为 $6,6$（$y=1$）和 $2,2$（$y=-1$），所以 $P(y=1\mid x=1)=12/(12+4)=3/4$。同一题的三个有向图在观察 $y$ 后分别给出：$X\to Y\to Z$ 时 $X\perp Z\mid Y$，$X\to Y\leftarrow Z$ 时碰撞点被观测通常使 $X,Z$ 相关，$X\leftarrow Y\to Z$ 时 $X\perp Z\mid Y$。

**补充推导与公式。**

1. **Hidden Markov model.** For an HMM with hidden states $S_{1:T}$ and observations $O_{1:T}$, let $\pi_i=P(S_1=i)$, $a_{ij}=P(S_t=j\mid S_{t-1}=i)$, and $b_j(o)=P(O_t=o\mid S_t=j)$. The joint distribution is

$$
P(s_{1:T},o_{1:T})
=\pi_{s_1}b_{s_1}(o_1)\prod_{t=2}^T a_{s_{t-1}s_t}b_{s_t}(o_t).
$$

For a particular complete hidden-state and observation sequence, this product is the required probability. For an observed sequence with hidden states unobserved,

$$
P(o_{1:T})=\sum_{s_{1:T}}P(s_{1:T},o_{1:T}).
$$

Define the forward quantities

$$
\alpha_1(j)=\pi_jb_j(o_1),\qquad
\alpha_t(j)=b_j(o_t)\sum_{i=1}^K\alpha_{t-1}(i)a_{ij}.
$$

Then $P(o_{1:T})=\sum_j\alpha_T(j)$, computed in $O(TK^2)$ time and $O(K)$ rolling memory. Directly enumerating all $K^T$ hidden-state sequences from the factorization above costs $O(TK^T)$ time, since each sequence has $T$ factors.

2. **Markov random field.** For an undirected Markov random field with clique potentials $\{\psi_C\}$, the joint distribution is

$$
P(x)=\frac{1}{Z}\prod_{C}\psi_C(x_C),\qquad
Z=\sum_x\prod_C\psi_C(x_C),
$$

with an integral replacing the sum for continuous variables. Under the standard MRF definition, the clique potentials are nonnegative and need not be normalized individually. The PER14S-16 source polynomials below take negative values for some assignments, so the numerical exercise is interpreted using its supplied signed-factor/product-weight convention (or as shorthand for energy-derived unnormalized terms); under the strict standard definition, those source expressions are not valid nonnegative potentials as written. In a pairwise model this can be written as

$$
P(x)=\frac1Z\prod_i\phi_i(x_i)\prod_{(i,j)\in E}\psi_{ij}(x_i,x_j).
$$

Given all other variables $x_{-i}$, only cliques containing $i$ depend on $x_i$, so

$$
P(x_i\mid x_{-i})
=\frac{\prod_{C\ni i}\psi_C(x_C)}{\sum_{x_i'}\prod_{C\ni i}\psi_C(x_i',x_{C\mathbin{\char"2216}\{i\}})}.
$$

The denominator is the local normalization. Exact computation of $Z$ or a marginal can be exponential in the graph's treewidth, but the displayed formulas give the requested joint and conditional probabilities from the supplied potentials.

For the concrete PER14S-16 potentials

$$
\phi(x,y)=2xy+x^3,\qquad
\phi(x,z)=xz+z,\qquad
\phi(y,z)=yz^3,
$$

the unnormalized weights at $x=1$ are

$$
\begin{array}{c|cc|c}
 & z=1 & z=-1 & \sum_z\\
\hline
y=1 & 6 & 6 & 12\\
y=-1 & 2 & 2 & 4
\end{array}
$$

Therefore

$$
\boxed{P(y=1\mid x=1)=\frac{12}{16}=\frac34}.
$$

For the three directed graphs with $y$ observed, the conditional-independence conclusions are

$$
X\to Y\to Z:\ X\perp Z\mid Y,\qquad
X\to Y\leftarrow Z:\ X\not\perp Z\mid Y\ \text{in general},\qquad
X\leftarrow Y\to Z:\ X\perp Z\mid Y.
$$

## [ML-BANK-16, PER14S-6]

### Problem

(Searching)

1. State the conditions under which BFS, DFS, and A* are complete and optimal, together with their time and space complexities.
2. Prove that A* with a heuristic satisfying

$$
h(n)\ge c(n,n')+h(n')
$$

finds an optimal solution.
3. Briefly describe simulated annealing and genetic algorithms.

> Source note: PER14S-6 asks the completeness and optimality conditions for BFS, DFS, and A*; the bank statement also retains the proof and stochastic-search items.

### Solution

**中文解题主线。**

1. **Completeness, optimality, and complexity.** 先区分树搜索和图搜索，并记 $b$ 为最大分支因子、$d$ 为最浅目标深度、$m$ 为搜索树最大深度。BFS 在有限分支因子且目标深度有限时 complete；只有每步代价相同（或所有路径深度与代价单调对应）时才 optimal。其时间和空间都约为 $O(b^{d+1})$。

DFS 的空间小，为 $O(bm)$，时间最坏为 $O(b^m)$；没有有限深度、有限状态或环检测时可能沿无限分支走下去，因此不 complete，也不保证找到最短解。有限图上用 visited 集可保证 complete，但仍不 optimal。

A* 的评价函数为 $f(n)=g(n)+h(n)$。有限分支、每条边代价下界为正且启发式有限时，A* complete；树搜索在 $h$ admissible 时 optimal，图搜索在 $h$ consistent（monotone）时无需重新打开已关闭节点即可 optimal。复杂度最坏仍指数级，通常写成时间和空间 $O(b^d)$，更精确地说是扩展所有 $f(n)<C^*$ 的节点。

2. **The displayed A* inequality.** 题面给出的

$$
h(n)\ge c(n,n')+h(n')
$$

是标准一致性条件的反向不等式。按字面它不能推出 A* 最优：令边 $s\to g$ 代价 $5$，$s\to a$ 代价 $1$，$a\to g$ 代价 $1$，并取 $h(g)=0,h(a)=100,h(s)=101$。三条边都满足该不等式，但 A* 从 $s$ 产生 $f(g)=5$ 与 $f(a)=101$，会先返回代价 $5$ 的目标，而最优路径代价为 $2$。因此原不等式下不存在正确证明。

若题面本意是标准条件 $h(n)\le c(n,n')+h(n')$，并且 $h(\text{goal})=0$，则沿任意到目标的路径可推出 $h(n)\le h^*(n)$，所以它也 admissible。设 A* 弹出的第一个目标代价为 $C>C^*$；最优路径上必有一个尚未扩展的前沿节点 $n$，一致性和 admissibility 给出 $f(n)=g(n)+h(n)\le C^*$，与 A* 选择了 $f=C$ 的目标矛盾，故 $C=C^*$。

3. **Simulated annealing and genetic algorithms.** 模拟退火在当前解的邻域中搜索，若新解变差 $\Delta>0$，以 $\exp(-\Delta/T)$ 的概率接受；温度逐渐下降，早期探索、后期收敛。遗传算法维护一组候选解，通过适应度选择、交叉和变异产生下一代；它适合非凸或离散空间，但通常只有随机/渐近意义的保证。

**补充推导与公式。**

1. **Completeness, optimality, and complexity.** Let $b$ be the maximum branching factor, $d$ the depth of the shallowest goal, and $m$ the maximum search depth.

* Breadth-first search is complete for finite branching factor and a goal at finite depth. It is optimal when every step has the same cost (or, more generally, when path cost is a strictly increasing function of depth). Its worst-case time and space are $O(b^{d+1})$.
* Depth-first search uses $O(bm)$ space and $O(b^m)$ worst-case time. Tree DFS is not complete in an infinite-depth space or in the presence of cycles; graph DFS with cycle checking is complete on a finite graph. DFS is not optimal in general, even when it is complete.
* A* is complete when the branching factor is finite, every edge cost is bounded below by a positive constant, and the heuristic is finite. Tree-search A* is optimal with an admissible heuristic. Graph-search A* is optimal without reopening closed nodes when the heuristic is consistent; with an admissible but inconsistent heuristic, reopening may be necessary. The worst-case time and memory are exponential, commonly stated as $O(b^d)$, or more precisely proportional to the number of nodes with $f(n)<C^*$.

2. **The displayed A* inequality.** The displayed condition in the question is

$$
h(n)\ge c(n,n')+h(n').
$$

As written, it is the reverse of the usual consistency condition and the requested claim is false. Consider edges $s\to g$ of cost $5$, $s\to a$ of cost $1$, and $a\to g$ of cost $1$, with

$$
h(g)=0,\qquad h(a)=100,\qquad h(s)=101.
$$

All three displayed inequalities hold: $101\ge5$, $101\ge1+100$, and $100\ge1$. After expanding $s$, A* compares $f(g)=5$ with $f(a)=1+100=101$ and returns the direct goal of cost $5$, although the path through $a$ costs $2$. Thus no proof of optimality is possible under the inequality exactly as printed.

If the intended condition is the standard consistency condition

$$
h(n)\le c(n,n')+h(n'),
$$

with $h(\mathrm{goal})=0$, then induction along a path to a goal gives $h(n)\le h^*(n)$, so $h$ is admissible. Let the first goal removed from the priority queue have cost $C$, and suppose $C>C^*$, where $C^*$ is the optimal cost. Along an optimal path there is an unexpanded frontier node $n$; admissibility gives $f(n)=g(n)+h(n)\le C^*$, so A* would have removed $n$ before a goal with $f=C$. This contradiction proves $C=C^*$ (with the usual graph-search reopening rule if consistency is not assumed).

3. **Simulated annealing and genetic algorithms.** Simulated annealing proposes a neighboring state and accepts an improvement, while accepting a deterioration of amount $\Delta$ with probability $\exp(-\Delta/T)$. A cooling schedule sends $T$ toward zero, changing from exploration to exploitation; sufficiently slow schedules can give asymptotic global-convergence results, but finite runs do not guarantee a global optimum. A genetic algorithm maintains a population, selects individuals according to fitness, applies crossover and mutation, and repeats. It is a stochastic global-search heuristic without a general finite-time optimality guarantee.

## [ML-BANK-17]

### Problem

(Gaussian discriminant analysis)

> Source note: The DOCX concatenates the Gaussian density display; it is normalized as the shared-covariance GDA model below.

Assume

$$
\begin{aligned}
y &\sim \operatorname{Bernoulli}(\Phi),\qquad
p(y)=\Phi^y(1-\Phi)^{1-y},\\
x\mid y=0 &\sim \mathcal N(\mu_0,\Sigma),\qquad
p(x\mid y=0)=\frac{1}{(2\pi)^{n/2}|\Sigma|^{1/2}}
\exp\left(-\frac12(x-\mu_0)^T\Sigma^{-1}(x-\mu_0)\right),\\
x\mid y=1 &\sim \mathcal N(\mu_1,\Sigma).
\end{aligned}
$$

Write the likelihood of this model and derive parameter estimates by maximizing it.

### Solution

**中文解题主线。**

设样本为 $(x_i,y_i)_{i=1}^N$，$x_i\in\mathbb R^d$，$y_i\in\{0,1\}$，$N_1=\sum_i y_i$、$N_0=N-N_1$。由于给定 $y$ 后样本独立，似然是 Bernoulli 先验项和两个高斯类条件密度的乘积。取对数后，$\Phi$ 只出现在 $N_1\log\Phi+N_0\log(1-\Phi)$ 中，求导得到类别频率。

对均值求导时只保留对应类别的二次型，得到每个类别的样本均值。共享协方差的 MLE 把两个类别的残差散布相加，分母是总样本数 $N$，不是各类样本数；如果每一类有独立协方差，才分别除以 $N_y$。假设 $\Sigma$ 正定即可使用逆矩阵和行列式。

**补充推导与公式。**

Let $(x_i,y_i)_{i=1}^N$ be independent observations with $x_i\in\mathbb R^d$ and $y_i\in\{0,1\}$. Write $N_1=\sum_i y_i$ and $N_0=N-N_1$. The likelihood of the shared-covariance GDA model is

$$
\begin{aligned}
L(\Phi,\mu_0,\mu_1,\Sigma)
&=\prod_{i=1}^N
\left[\Phi^{y_i}(1-\Phi)^{1-y_i}\right]
\left[\mathcal N(x_i\mid\mu_0,\Sigma)\right]^{1-y_i}
\left[\mathcal N(x_i\mid\mu_1,\Sigma)\right]^{y_i}.
\end{aligned}
$$

Equivalently, up to a constant independent of the parameters, the log-likelihood is

$$
\begin{aligned}
\ell
&=N_1\log\Phi+N_0\log(1-\Phi)-\frac N2\log|\Sigma|\\
&\quad-\frac12\sum_{i=1}^N(x_i-\mu_{y_i})^T\Sigma^{-1}(x_i-\mu_{y_i}).
\end{aligned}
$$

Differentiating the Bernoulli part gives

$$
\boxed{\hat\Phi=\frac{N_1}{N}}.
$$

Differentiating with respect to each mean gives the class sample means

$$
\boxed{\hat\mu_1=\frac{1}{N_1}\sum_{i:y_i=1}x_i},\qquad
\boxed{\hat\mu_0=\frac{1}{N_0}\sum_{i:y_i=0}x_i},
$$

when both classes are present. The shared covariance MLE is

$$
\boxed{\hat\Sigma=\frac1N\sum_{i=1}^N
(x_i-\hat\mu_{y_i})(x_i-\hat\mu_{y_i})^T}.
$$

The denominator is $N$ because one common covariance is estimated from all observations. Under a positive-definite covariance, the posterior log-odds are linear in $x$:

$$
\log\frac{P(y=1\mid x)}{P(y=0\mid x)}
=x^T\hat\Sigma^{-1}(\hat\mu_1-\hat\mu_0)
+\log\frac{\hat\Phi}{1-\hat\Phi}
-\frac12\left(\hat\mu_1^T\hat\Sigma^{-1}\hat\mu_1-
\hat\mu_0^T\hat\Sigma^{-1}\hat\mu_0\right).
$$

Thus the shared-covariance GDA decision boundary is a hyperplane.

## [ML-BANK-18]

### Problem

(Naive Bayes)

1. For a spam-classification task, describe how to make predictions using a naive Bayes model.
2. Derive the parameter-estimation formulas by maximizing the likelihood.

### Solution

**中文解题主线。**

1. **Naive-Bayes prediction.** 设类别 $y\in\{1,\ldots,C\}$，词汇表大小为 $V$。朴素 Bayes 的关键假设是给定类别后各特征条件独立：$p(x\mid y=c)=\prod_jp(x_j\mid y=c)$。因此后验的分子是先验乘各特征条件概率的乘积，取对数后把乘法变成加法，并选择最大者。

2. **Parameter estimation.** 对类别先验和每个条件分布分别用拉格朗日乘子最大化。若是 Bernoulli 特征，参数是类别 $c$ 下特征出现的文档比例；若是 spam 中常用的 multinomial 词袋，参数是类别 $c$ 下词 $j$ 的 token 频率。零计数会导致整个乘积为零，实际使用 Laplace/Dirichlet 平滑。

**补充推导与公式。**

1. **Naive-Bayes prediction.** Let $Y\in\{1,\ldots,C\}$ be the class (for example, spam or ham), and let $x=(x_1,\ldots,x_V)$ be the word features. The naive Bayes assumption is

$$
P(x\mid Y=c)=\prod_{j=1}^V P(x_j\mid Y=c).
$$

Hence a spam classifier predicts

$$
\hat y=\arg\max_{c}\;P(Y=c)\prod_{j=1}^V P(x_j\mid Y=c)
=\arg\max_c\left[\log P(Y=c)+\sum_j\log P(x_j\mid Y=c)\right].
$$

2. **Parameter estimation.** For a categorical feature, let $N_c$ be the number of training documents in class $c$, and $N_{jc}$ the number in which feature value $j$ occurs. Maximizing the likelihood subject to probabilities summing to one gives

$$
\ell=\sum_cN_c\log\pi_c+\sum_c\sum_jN_{jc}\log\theta_{jc},
\qquad \sum_c\pi_c=1,\quad\sum_j\theta_{jc}=1.
$$

Introducing one multiplier for each normalization constraint and setting derivatives to zero gives $\pi_c=N_c/N$ and $\theta_{jc}=N_{jc}/N_c$.

$$
\boxed{\hat\pi_c=\frac{N_c}{N}},\qquad
\boxed{\hat\theta_{jc}=\frac{N_{jc}}{N_c}},
$$

where $\pi_c=P(Y=c)$ and $\theta_{jc}=P(X=j\mid Y=c)$. With a symmetric Dirichlet/Laplace pseudocount $\alpha$,

$$
\hat\pi_c=\frac{N_c+\alpha}{N+C\alpha},\qquad
\hat\theta_{jc}=\frac{N_{jc}+\alpha}{N_c+V\alpha}.
$$

For a multinomial word-count model, let $n_{jc}$ be the number of occurrences of word $j$ in class-$c$ documents and $n_c=\sum_jn_{jc}$. The corresponding maximum-likelihood and smoothed estimates are

$$
\boxed{\hat\theta_{jc}=\frac{n_{jc}}{n_c}},\qquad
\boxed{\hat\theta_{jc}^{\mathrm{smooth}}=\frac{n_{jc}+\alpha}{n_c+V\alpha}}.
$$

For Bernoulli features, let $N_{jc}$ count documents in class $c$ with $x_j=1$. Then

$$
P(x\mid c)=\prod_j\theta_{jc}^{x_j}(1-\theta_{jc})^{1-x_j},\qquad
\boxed{\hat\theta_{jc}=\frac{N_{jc}}{N_c}},
$$

or $\hat\theta_{jc}=(N_{jc}+\alpha)/(N_c+2\alpha)$ with symmetric Beta smoothing. These formulas follow by differentiating the log-likelihood with a normalization constraint; smoothing prevents an unseen word from forcing the whole class likelihood to zero.

## [ML-BANK-19, ML23M-4, ML24M-3]

### Problem

(Online learning) Prove that the number of mistakes made by the perceptron algorithm is bounded.

> Source note: ML23M-4 proves an intermediate norm bound and ML24M-3 states the standard $R^2/\gamma^2$ mistake bound under radius and margin assumptions; the bank statement preserves the original general formulation.

### Solution

**中文解题主线。**

题目只给出“有界”，要得到有限 mistake bound 必须补充标准可分性和 margin 假设：存在单位向量 $w^*$，对所有训练样本 $y_i\langle w^*,x_i\rangle\ge\gamma>0$，且 $\|x_i\|\le R$。感知机从 $w_0=0$ 开始，只在 $y_t\langle w_t,x_t\rangle\le0$ 时更新 $w_{t+1}=w_t+y_tx_t$。

设已经犯了 $M$ 次错误。每次更新在目标方向上的内积至少增加 $\gamma$，所以 $\langle w_M,w^*\rangle\ge M\gamma$。另一方面，错误时交叉项 $2y_t\langle w_t,x_t\rangle\le0$，故 $\|w_M\|^2\le MR^2$。Cauchy--Schwarz 合并两式并消去 $\sqrt M$，得到 $M\le R^2/\gamma^2$。若数据不可分或 margin 为零，该结论不成立；可以给出 mistake bound 的是带噪声的更复杂 regret 分析，而不是无条件的有限次数。

**补充推导与公式。**

The standard finite mistake bound requires linear separability with a positive margin. Assume that there is a unit vector $w^*$ such that

$$
y_i\langle w^*,x_i\rangle\ge\gamma>0,\qquad \|x_i\|_2\le R
$$

for every training example. The perceptron starts at $w_0=0$ and, on a mistake, performs

$$
w_{t+1}=w_t+y_tx_t.
$$

Let $w_M$ be the weight after $M$ mistakes, with the examples indexed only at mistake times. For each update,

$$
\langle w_{t+1},w^*\rangle
=\langle w_t,w^*\rangle+y_t\langle x_t,w^*\rangle
\ge\langle w_t,w^*\rangle+\gamma.
$$

By induction,

$$
\langle w_M,w^*\rangle\ge M\gamma.
$$

At a mistake, $y_t\langle w_t,x_t\rangle\le0$, so

$$
\begin{aligned}
\|w_{t+1}\|_2^2
&=\|w_t\|_2^2+2y_t\langle w_t,x_t\rangle+\|x_t\|_2^2\\
&\le\|w_t\|_2^2+R^2.
\end{aligned}
$$

Thus $\|w_M\|_2^2\le MR^2$. Since $\|w^*\|_2=1$, Cauchy--Schwarz gives

$$
M\gamma\le\langle w_M,w^*\rangle\le\|w_M\|_2\le R\sqrt M.
$$

For $M>0$, divide by $\sqrt M$ and square to obtain

$$
\boxed{M\le\frac{R^2}{\gamma^2}}.
$$

Without separability and a positive margin, the perceptron need not stop making mistakes, so no unconditional finite bound of this form exists.

## [PER14S-8]

### Problem

General machine learning.

(a) (1 point) In the curve fitting problem on a set of data points, what is the disadvantage of Nearest Neighbors approach compared to Least Squares method?

(b) (1 point) Answer True/False for the following statement. Explain your reasoning in 1--2 sentences.

"When training a linear regression estimator, 10-fold cross-validation has smaller bias than 5-fold cross-validation".

### Solution

**中文解题主线。**

(a) **结论：kNN 的主要劣势是预测阶段的存储与计算代价。** kNN 几乎不压缩训练集：需要保存样本和标签，对每个查询重新计算距离并选出 $k$ 个邻居；朴素实现一次查询约需 $O(Nd)$ 距离计算（再加选择成本），高维时还会出现距离集中和 curse of dimensionality。最小二乘训练后只保存固定维度的参数，预测通常是一次内积，代价约为 $O(d)$。反向的取舍也要写清：kNN 的非参数形式可拟合非线性关系，线性最小二乘在模型错设时可能有更大偏差，所以题目问的是相对的计算/存储劣势而非断言 kNN 在所有数据上更差。

(b) **结论：True（按交叉验证估计完整训练模型的通常定义）。** 10-fold 每个训练折包含 $0.9N$ 个样本，5-fold 只有 $0.8N$；前者训练规模更接近最终用全部 $N$ 个样本拟合的线性回归，因此由训练规模差异造成的 CV 偏差通常更小。这里的“bias”是相对于全数据拟合风险的训练规模偏差，不是估计方差；10-fold 折间训练集重叠更多，方差可能更大，不能从该判断推出 10-fold 方差更小。若把 bias 定义成任意有限样本估计的绝对偏差而不限定目标，单凭 $k$ 不能给出无条件定理，但考试语境采用上述标准比较。

**补充推导与公式。**

(a) The main disadvantage of nearest-neighbor regression is its prediction-time cost and storage requirement. It retains essentially all $N$ training examples and, for each query, may compute $O(Nd)$ distances and select the $k$ smallest; irrelevant features and high dimension also make the distances less informative. Least-squares regression stores a fixed-size parameter vector and usually predicts with one $d$-dimensional inner product. This is a computational comparison: kNN can have less model bias for a nonlinear regression function, so it is not correct to claim that it is uniformly less accurate.

(b) **True under the standard cross-validation comparison.** In 10-fold CV each fitted model uses $0.9N$ observations, while in 5-fold CV it uses $0.8N$. The 10-fold estimator therefore targets a model trained on a sample size closer to the final $N$-sample fit and usually has smaller training-size bias. This does not imply smaller variance: the more overlapping 10-fold training sets can make the CV estimate more correlated and sometimes more variable. The conclusion assumes i.i.d. folds and no preprocessing leakage.

## [PER14S-14]

### Problem

(4 points) SVMs. You would like to classify connections on a social network as close friends ($y=1$) or not so close friends ($y=-1$). The data is not linearly separable, so you decide to use a linear SVM with soft margins, where instead of enforcing a distance of at least 1 from the decision surface, there are additional slack variables $\xi$ that allow for relaxing this hard constraint. You are thus attempting to learn a linear SVM model with soft margins by solving the dual Lagrangian. The training data and the corresponding Lagrange multipliers $\alpha_i$ that you have obtained using this approach are shown in the following table.

| $x_{i1}$ | $x_{i2}$ | $y_i$ | $\alpha_i$ |
|---:|---:|---:|---:|
| 1.0 | 4.0 | 1 | 2.0 |
| 1.5 | 7.0 | 1 | 0.0 |
| 2.0 | 6.0 | 1 | 0.0 |
| 4.0 | 6.0 | 1 | 1.5 |
| 4.5 | 3.0 | 1 | 2.0 |
| 1.5 | 5.0 | 1 | 2.0 |
| 2.0 | 2.0 | 1 | 1.1 |
| 3.0 | 1.0 | 1 | 0.0 |
| 4.0 | 1.0 | 1 | 0.0 |
| 5.0 | 3.0 | 1 | 0.4 |
| 5.0 | 4.5 | 1 | 2.0 |

(a) What are the support vectors for this training data?

(b) Assume that the decision surface bias is $b=-1.8$. Compute the weight vector $\vec w$ using the data in the table given above.

(c) Consider the points $(1,4)$, $(4.5,3)$, $(2,2)$, and $(3,1)$ from the table above. How are these points classified by the model? Compute the slack variables $\xi_i$ for these points and for each of them determine whether the point is (1) correctly classified, outside the margin, (2) correctly classified, at the margin hyperplane, (3) correctly classified, inside the margin, or (4) misclassified. For these computations, use $b$ and $\vec w$ from above. If you were not able to determine the real $\vec w$, you may proceed assuming $(-0.5,0.5)$ for $\vec w$ to get partial credit for your solution.

(d) Use the SVM model to compute a classification for a test data point $(4,4)$.

### Solution

**中文解题主线。**

(a) **支持向量。** 软间隔 SVM 中 $\alpha_i>0$ 的样本是支持向量，因此按题表应取第 1、4、5、6、7、10、11 行。

(b) **权重向量。** 所有转录标签都是 $+1$，所以 $w=\sum_i\alpha_i y_i x_i$。逐项相加得到 $w=(34.2,45.4)^T$；这依赖当前题单表格，若原扫描中的标签存在缺失，应以原卷为准。需要注意，标准含偏置的 SVM 对偶还要求 $\sum_i\alpha_i y_i=0$，而当前转录表中所有 $y_i=+1$ 且有正 $\alpha_i$，因此这些数值本身不满足该约束；下面仍按题目给出的表格执行其要求的代数计算。

(c) **四个训练点。** 给定 $b=-1.8$，判别函数为 $f(x)=w^Tx+b$，预测符号为 $+1$ 或 $-1$。软间隔松弛量为 $\xi_i=\max(0,1-y_if(x_i))$。对题目指定的四个点，$f$ 均大于 $1$，故均为正确分类且在间隔外，$\xi=0$。支持向量的“$\alpha>0$”判定不等价于每个支持向量必严格位于几何 margin 上，退化时仍应以 KKT 条件为准。

(d) **测试点。** 测试点 $(4,4)$ 预测为 $+1$。

**补充推导与公式。**

(a) **Support vectors.** For a soft-margin SVM, a training point is a support vector when its optimal dual coefficient is positive. From the table, the support-vector rows are

$$
1,\ 4,\ 5,\ 6,\ 7,\ 10,\ 11.
$$

(b) **Weight vector.** Because the transcribed table has $y_i=+1$ for every row, the primal weight reconstructed from the dual coefficients is

$$
w=\sum_i\alpha_i y_i x_i
=2(1,4)+1.5(4,6)+2(4.5,3)+2(1.5,5)
+1.1(2,2)+0.4(5,3)+2(5,4.5),
$$

so

$$
\boxed{w=(34.2,45.4)^T}.
$$

Strictly speaking, the standard soft-margin dual with a free bias also requires $\sum_i\alpha_i y_i=0$, which is incompatible with the displayed all-positive labels and positive coefficients. The numerical calculations below follow the table exactly, as requested by the source transcription.

(c) **Classification and slack variables.** With $b=-1.8$, use $f(x)=w^Tx+b$ and predict $\operatorname{sign}(f(x))$. The soft-margin slack is

$$
\xi_i=\max\{0,1-y_if(x_i)\}.
$$

For the requested points,

$$
\begin{array}{c|c|c|c}
x & f(x) & \xi & \text{status}\\
(1,4) & 214.0 & 0 & \text{correct, outside margin}\\
(4.5,3) & 288.3 & 0 & \text{correct, outside margin}\\
(2,2) & 157.4 & 0 & \text{correct, outside margin}\\
(3,1) & 146.2 & 0 & \text{correct, outside margin}
\end{array}
$$

For example, $f(1,4)=34.2+4(45.4)-1.8=214.0$.

(d) **Test point.** For the test point $(4,4)$,

$$
f(4,4)=4(34.2)+4(45.4)-1.8=316.6>0,
$$

so it is classified as $+1$. These numerical results use the labels exactly as transcribed; if an original scan supplies different labels, recompute $w=\sum_i\alpha_i y_i x_i$ with those labels.

## [PER14S-15]

### Problem

(4 points) Perceptron and Kernel Methods.

(a) Does the Perceptron algorithm have any advantages over the regular SVM algorithm?

(b) Under what circumstances can a machine learning algorithm be kernelized (i.e., adapted to work with kernels)? Can you find a way to do this for the Perceptron algorithm? Explain the changes you need to make to it and why these changes are acceptable. Also explain whether this algorithm has any disadvantages.

Hint: Instead of storing the weight vector $\vec w$ explicitly, you may use a dual formulation, with
$$
\vec w=\sum_{i=1}^{n}\alpha_i y_i x_i
$$
for $n$ training examples $(x_i,y_i)$, where $y_i\in\{-1,1\}$ and $\alpha_i\in\mathbb R^n$.

### Solution

**中文解题主线。**

(a) **有优势，但优势主要在训练方式而非泛化保证。** 对标签 $y_t\in\{-1,1\}$，感知机只在 $y_t(w^Tx_t+b)\le0$ 时做一次局部更新，例如
$$
w\leftarrow w+\eta y_t x_t,\qquad b\leftarrow b+\eta y_t.
$$
它可以逐个样本在线处理，接收新数据后立即更新，不需要把整个训练集装入二次规划或反复求解批量凸优化；每次更新只涉及当前样本，代码和实现也很简单。若数据线性可分，感知机在固定步长下有限次犯错后收敛，并有由样本半径和分离 margin 给出的 mistake bound。易错点是这不等于感知机在所有数据上优于 SVM：非线性可分或含噪数据上感知机可能循环，且它不显式最大化 margin；软间隔 SVM 的正则化和 margin 通常带来更稳定的泛化。

(b) **可 kernelize 的条件。** 一个算法能够 kernelize，前提是其参数与样本的运算可以改写为训练样本之间（或训练样本与查询点之间）的内积，而不依赖必须显式访问坐标的操作。若 $K(x,z)=\langle\phi(x),\phi(z)\rangle$ 是正半定 kernel（对应某个特征映射 $\phi$），就可以把每个内积替换为 $K$，在不显式构造高维 $\phi(x)$ 的情况下运行同一算法。若算法使用坐标阈值、逐坐标截断等不能由内积表示的操作，不能仅靠替换内积完成 kernelization。

**Kernel perceptron 构造。** 在特征空间中保存
$$
w_t=\sum_{i=1}^{n}\alpha_i y_i\phi(x_i),
$$
而不是显式保存 $w_t$。预测函数为
$$
f_t(x)=\langle w_t,\phi(x)\rangle+b
=\sum_{i=1}^{n}\alpha_i y_iK(x_i,x)+b.
$$
初始化 $\alpha_i=0,b=0$；处理样本 $(x_t,y_t)$ 时，若 $y_tf_t(x_t)\le0$，则令 $\alpha_t\leftarrow\alpha_t+\eta$（重复遍历时把增量累积到该样本的系数），并令 $b\leftarrow b+\eta y_t$；分类正确则不更新。这个修改等价于在隐式特征空间中执行普通感知机，因为更新只加上 $\eta y_t\phi(x_t)$，预测和判断只需要核值 $K(x_i,x_t)$。

**缺点与边界。** 若有 $m$ 个非零系数，单次预测通常需 $m$ 次 kernel evaluation，训练时每次判断也需计算这些核值；随着错误样本增多，存储和计算可能接近 $O(n^2)$ 的核矩阵代价。核函数和带宽等超参数还必须选择，数据不可分时感知机没有 SVM 那样的软间隔正则化和最大 margin 最优性，可能对样本顺序敏感、循环或过拟合。因此 kernel perceptron 的优点是非线性表达和在线更新，代价是核计算开销及较弱的优化/泛化控制。

**补充推导与公式。**

(a) **Yes.** For $y_t\in\{-1,1\}$, the perceptron makes the online update
$$
w\leftarrow w+\eta y_t x_t,\qquad b\leftarrow b+\eta y_t
$$
only when $y_t(w^Tx_t+b)\le0$. It therefore processes a stream one example at a time, has a small and simple implementation, and does not require a batch quadratic-program solver. If the data are linearly separable, it converges after finitely many mistakes (with the usual radius/margin mistake bound). This is an operational advantage over a regular batch SVM, not a claim of superior generalization: a soft-margin SVM explicitly controls the margin and handles nonseparable noisy data more robustly.

(b) A method can be kernelized when all operations involving the learned parameter can be expressed through inner products with examples. Given a positive-semidefinite kernel $K(x,z)=\langle\phi(x),\phi(z)\rangle$, replace each such inner product by $K$ and avoid constructing the feature map explicitly.

For the perceptron, maintain

$$
w_t=\sum_{i=1}^n\alpha_i y_i\phi(x_i)
$$

instead of storing $w_t$ explicitly. Its prediction becomes

$$
f_t(x)=\langle w_t,\phi(x)\rangle+b
=\sum_{i=1}^n\alpha_i y_i K(x_i,x)+b.
$$

Initialize all coefficients and $b$ to zero. If $(x_t,y_t)$ is misclassified, update
$$
\alpha_t\leftarrow\alpha_t+\eta,\qquad b\leftarrow b+\eta y_t;
$$
otherwise leave the coefficients unchanged. (The coefficient increment is written for the current training occurrence; repeated passes accumulate increments.) This is exactly the perceptron update in the implicit feature space, because only kernel evaluations are needed.

The kernel perceptron can represent nonlinear boundaries, but it may retain many nonzero coefficients. If $m$ coefficients are active, each score evaluation generally costs $O(m)$ kernel calls and storage is $O(md)$ for the support examples (or $O(n)$ examples in the worst case); explicitly materializing a dense Gram matrix costs $O(n^2)$ memory. It has no SVM-style maximum-margin or soft-margin objective, can be order-sensitive, and may fail to converge on nonseparable data. These are the main disadvantages despite the online and nonlinear-representation benefits.

## [PER20S-AI1]

### Problem

(5 points) Explain VC dimension. What is the VC dimension of all halfplanes in the Euclidean plane $\mathbb R^2$?

### Solution

**中文解题主线。**

假设类 $H$ 在点集 $S$ 上实现所有 $2^{|S|}$ 种二元标记时，称 $S$ 被 $H$ shatter；VC 维是能被 shatter 的最大点数，若任意有限点集都能打散则定义为无穷。半平面分类器形如 $h_{w,b}(x)=I(w^Tx+b\ge0)$。

平面中任意三个不共线点都能被所有标记方式分开：全同标记显然可实现；一个点与另外两个点的标记可用穿过两点凸包之间的直线分隔。因此 VC 维至少为 $3$。

四个点不可能全部被打散。若有一点位于其他三点凸包内，把该点标为正而其他点标为负时不可能，因为半平面的正区域是凸集。若四点处于凸位置，则按凸四边形交替标记两个对角点为正、另两个为负；两类凸包的两条对角线相交，不存在线性分隔超平面。这也可由平面版 Radon 定理统一说明。因此 VC 维恰为 $3$。

**补充推导与公式。**

A set $S$ is shattered by a hypothesis class $H$ if, for every labeling $\ell:S\to\{0,1\}$, there is an $h\in H$ with $h(x)=\ell(x)$ for all $x\in S$. The VC dimension is the largest cardinality of a shattered set (or infinity if arbitrarily large finite sets can be shattered).

For halfplanes in $\mathbb R^2$,

$$
h_{w,b}(x)=\mathbf 1\{w^Tx+b\ge0\}.
$$

Any three non-collinear points are shattered. The all-positive and all-negative labelings are immediate. For a one-versus-two labeling, the single point and the segment joining the other two are disjoint convex sets, so a separating line exists; exchanging the labels handles the other cases. Hence the VC dimension is at least $3$.

No set of four points can be shattered. If one point lies in the convex hull of the other three, labeling that point positive and all three others negative is impossible because a halfplane is convex. Otherwise the four points are in convex position. Label two opposite vertices positive and the other two negative. The convex hulls of the two positive points and of the two negative points are the two diagonals, which intersect, so no line can separate the labels. This is the planar case of Radon's theorem. Therefore

$$
\boxed{\operatorname{VCdim}(\text{halfplanes in }\mathbb R^2)=3}.
$$

## [PER20S-AI2]

### Problem

(5 points) Write down the TD($\lambda$) update rule in reinforcement learning.

### Solution

**中文解题主线。**

TD($\lambda$) 将一步 TD 误差沿资格迹向过去传播。对状态价值函数，先计算

$$
\delta_t=R_{t+1}+\gamma V_t(S_{t+1})-V_t(S_t),
$$

终止状态的价值取 $0$；资格迹递推为 $e_t(s)=\gamma\lambda e_{t-1}(s)+\mathbf 1\{S_t=s\}$，随后所有状态同时按 $\delta_t e_t(s)$ 更新。$\lambda=0$ 退化为 TD(0)，$\lambda$ 越大，误差信号传播得越远；$\lambda=1$ 在合适设置下接近 Monte Carlo 回报。动作价值版本把 $V,S,e(s)$ 换成 $Q,S,A,e(s,a)$，TD 目标使用下一动作的 $Q$（例如 SARSA 的 $A_{t+1}$）。

**补充推导与公式。**

For tabular state values, initialize $e_{-1}(s)=0$. At time $t$, compute the TD error

$$
\delta_t=R_{t+1}+\gamma V_t(S_{t+1})-V_t(S_t),
$$

where $V_t(S_{t+1})=0$ when $S_{t+1}$ is terminal. The accumulating eligibility trace and the backward-view TD($\lambda$) update are

$$
e_t(s)=\gamma\lambda e_{t-1}(s)+\mathbf 1\{S_t=s\},
$$

$$
\boxed{V_{t+1}(s)=V_t(s)+\alpha\,\delta_t e_t(s)\quad\text{for every }s.}
$$

Here $0\le\lambda\le1$. With $\lambda=0$, only the current state is updated and the method is TD(0); larger $\lambda$ propagates the error to earlier states. For action values, the analogous SARSA form is

$$
\delta_t=R_{t+1}+\gamma Q_t(S_{t+1},A_{t+1})-Q_t(S_t,A_t),
$$

$$
e_t(s,a)=\gamma\lambda e_{t-1}(s,a)+\mathbf 1\{(s,a)=(S_t,A_t)\},\qquad
Q_{t+1}(s,a)=Q_t(s,a)+\alpha\delta_t e_t(s,a).
$$

The forward-view equivalent uses the $\lambda$-return $G_t^\lambda=(1-\lambda)\sum_{n\ge1}\lambda^{n-1}G_t^{(n)}$ (with the final term adjusted at termination) and updates $V(S_t)\leftarrow V(S_t)+\alpha(G_t^\lambda-V(S_t))$.

## [PER20S-AI3]

### Problem

(10 points) Which statements are true or false? Explain each answer.

1. Depth-first search always expands at least as many nodes as A* search with an admissible heuristic.
2. A* is of no use in robotics because percepts, states, and actions are continuous.
3. Breadth-first search is complete even if zero step costs are allowed.
4. A rook may move any number of squares in a straight line, vertically or horizontally, but cannot jump over other pieces. Is Manhattan distance admissible for moving the rook from square A to square B in the smallest number of moves?

### Solution

**中文解题主线。**

1. **结论：False。** “至少扩展一样多”是对所有问题和所有 admissible $h$ 的支配性断言，但 DFS 与 A* 的优先级完全不同。反例是：根节点的第一个子节点就是代价 $10$ 的目标，另有 $N$ 个代价为 $1$ 的子节点，其中只有最后一个子节点通向代价 $2$ 的目标，其余为死路；DFS 若先走目标分支，只扩展根和该目标就停止，而取 $h=0$ 的 A* 会先扩展低代价分支，至少扩展 $N$ 个节点后才看到代价 $2$ 的目标（取 $N>2$ 即可反驳断言）。易错点是把 A* 的最优性误当成“扩展节点数总不超过任何搜索”；admissibility 只约束返回路径的代价，不给出相对 DFS 的扩展数支配。

2. **结论：False。** A* 的输入是状态图及其 successor/cost 接口，并不要求物理世界本身离散。机器人规划通常把连续位姿、速度等离散化为 occupancy grid/state lattice，或用采样得到有限 motion graph，再在该图上运行 A*；也可以用适合连续动力学的 successor generator。此时完备性和最优性是相对于该离散/采样模型（或分辨率极限）的性质，不能据此说 A* “没有用”。易错点是混淆“连续原问题的精确求解”与“在可计算抽象上的搜索”。

3. **结论：True，但依赖标准完备性前提。** BFS 按深度逐层展开，而不是按累计 step cost 排序；零代价边不会把有限深度目标推到无限深度。因此在有限分支因子、目标位于有限深度，并且图搜索用 closed 集避免零代价环重复展开的通常设定下，BFS 仍会最终找到目标。零成本会影响 UCS 的正成本假设和“按代价最优”的结论，却不影响 BFS 的深度完备性。若允许无限分支或不做重复检测的无限零成本环，任何算法的完备性都需另行说明，这不是该标准命题的默认语境。

4. **结论：No（False）。** Manhattan 距离是 $|r_A-r_B|+|c_A-c_B|$，隐含每步最多改变一个坐标一格；rook 一次可沿同一行或列走任意多个空格。比如同一行相隔七列且没有阻挡时，真实最少动作数为 $1$，Manhattan 距离为 $7$，发生高估，故不 admissible。障碍只可能增加真实步数，不能修复这个无障碍反例；只有把代价改成 rook-move 数的下界（同格为 $0$、同一行/列为 $1$、否则至少为 $2$）才符合该动作模型。

**补充推导与公式。**

1. **False.** There is no expansion-count dominance between DFS and A*. Let the root have a first child that is a goal of cost $10$, and let it also have $N$ children of cost $1$; make only the last of these lead to a goal of cost $2$, with the other branches dead ends. DFS can follow the first child and stop after expanding the root and the cost-$10$ goal. A* with the admissible heuristic $h\equiv0$ expands the low-cost branches before selecting the cost-$2$ goal, and for $N>2$ expands more nodes than DFS. A*'s admissibility guarantee concerns solution cost, not a universal bound relative to DFS.

2. **False.** A* only needs a state representation, successor generator, and edge costs. A robot's continuous configuration space can be represented by an occupancy grid, a state lattice, or a sampled motion graph, and A* can then search that finite abstraction; continuous/kinodynamic variants use the same best-first idea with an appropriate successor routine. The resulting guarantee is relative to the chosen abstraction or sampling resolution, but continuity does not make A* useless.

3. **True under the standard finite-branching assumption.** BFS enumerates nodes by depth. A zero-cost edge does not change the finite depth of a reachable goal, so BFS still reaches that goal when the branching factor is finite (and graph search marks already expanded states to avoid zero-cost cycles). Positive step costs are needed for some cost-optimality statements, not for BFS completeness. With infinite branching or an unbounded duplicate-free zero-cost loop, the usual completeness assumptions would fail independently of the wording of this statement.

4. **False.** Manhattan distance can be larger than the number of rook moves. In an empty row, two squares separated by seven columns have Manhattan distance $7$ but are connected by one rook move. Since an admissible heuristic may not overestimate the true number of moves, Manhattan distance is not admissible for this action model; obstacles cannot eliminate the empty-board counterexample.

## [PER20S-AI4]

### Problem

(10 points) Let $x_i,y_i$ be an i.i.d. sample with design density $h(x)$, $y_i=f(x_i)+\epsilon_i$, and $\epsilon_i\sim\mathcal N(0,\sigma^2)$. Consider the estimator
$$
\hat f(x_0)=\sum_{i=1}^N \ell_i(x_0;X)y_i,
$$
where the weights depend on the whole design sequence $X$, but not on the $y_i$. (1) Show that linear regression and k-nearest-neighbor regression are in this class and give their weights. (2) Decompose the conditional mean-squared error into conditional squared bias and conditional variance. (3) Decompose the unconditional mean-squared error into squared bias and variance. (4) Establish the relationship between the squared biases and variances in the two decompositions.

### Solution

**中文解题主线。**

记设计样本为 $X=(x_1,\ldots,x_N)$，噪声独立且与 $X$ 独立。给定 $X$ 时，权重 $\ell_i$ 是常数，而

$$
\hat f(x_0)=\sum_i\ell_i f(x_i)+\sum_i\ell_i\varepsilon_i.
$$

1. **Weights for linear regression and kNN.** OLS 用增广特征 $\phi_i=(1,x_i^T)^T$，查询点为 $\phi_0$，所以 $\ell_i=\phi_0^T(\Phi^T\Phi)^{-1}\phi_i$。kNN 只在 $k$ 个最近邻上取 $1/k$，其余权重为零。

2. **Conditional bias and variance.** 因此条件偏差是 $B(X)=\sum_i\ell_i f(x_i)-f(x_0)$，条件方差是 $\sigma^2\sum_i\ell_i^2$。

3. **Unconditional bias and variance.** 再对 $X$ 取期望，设 $m(X)=\sum_i\ell_i f(x_i)$，全局偏差为 $\mathbb E_Xm(X)-f(x_0)$；全局方差通过全概率方差公式分成设计波动 $\operatorname{Var}_X(m(X))$ 和噪声项 $\sigma^2\mathbb E_X\sum_i\ell_i^2$。

4. **Relationship between decompositions.** 条件平方偏差的期望比全局平方偏差多一个设计偏差方差；全局方差比条件方差的期望也多同一个 $\operatorname{Var}_X(m(X))$，两者差值相等。

**补充推导与公式。**

Write $X=(x_1,\ldots,x_N)$ for the design and $f_0=f(x_0)$. Since

$$
y_i=f(x_i)+\varepsilon_i,\qquad \mathbb E[\varepsilon_i\mid X]=0,\qquad
\operatorname{Var}(\varepsilon_i\mid X)=\sigma^2,
$$

we have, conditional on $X$,

$$
\hat f(x_0)=m(X)+\sum_{i=1}^N\ell_i(x_0;X)\varepsilon_i,\qquad
m(X):=\sum_{i=1}^N\ell_i(x_0;X)f(x_i).
$$

1. **Weights for linear regression and kNN.** For ordinary least squares, let $\phi_i=(1,x_i^T)^T$, let $\Phi$ have rows $\phi_i^T$, and let $\phi_0=(1,x_0^T)^T$. Then

$$
\hat\beta=(\Phi^T\Phi)^{-1}\Phi^Ty,\qquad
\hat f(x_0)=\phi_0^T\hat\beta=\sum_i\underbrace{\phi_0^T(\Phi^T\Phi)^{-1}\phi_i}_{\ell_i(x_0;X)}y_i,
$$

assuming full column rank (use a pseudoinverse otherwise). Thus OLS belongs to the stated linear-in-$y$ class. For $k$-nearest-neighbor regression, if $N_k(x_0;X)$ is the set of $k$ nearest training points, then

$$
\ell_i(x_0;X)=\begin{cases}1/k,&i\in N_k(x_0;X),\\0,&\text{otherwise}.
\end{cases}
$$

2. **Conditional bias and variance.** The conditional bias and variance are

$$
B(X)=\mathbb E[\hat f(x_0)\mid X]-f_0=m(X)-f_0,
$$

$$
\operatorname{Var}(\hat f(x_0)\mid X)=\sigma^2\sum_i\ell_i(x_0;X)^2.
$$

Consequently,

$$
\mathbb E[(\hat f(x_0)-f_0)^2\mid X]
=B(X)^2+\sigma^2\sum_i\ell_i(x_0;X)^2.
$$

3. **Unconditional bias and variance.** For the unconditional decomposition, the law of total variance gives

$$
\begin{aligned}
\mathbb E_{X,Y}[(\hat f(x_0)-f_0)^2]
&=\underbrace{\left(\mathbb E_Xm(X)-f_0\right)^2}_{\text{unconditional squared bias}}\\
&\quad+\underbrace{\operatorname{Var}_X(m(X))
 +\sigma^2\mathbb E_X\sum_i\ell_i(x_0;X)^2}_{\text{unconditional variance}}.
\end{aligned}
$$

4. **Relationship between decompositions.** Taking expectation of the conditional decomposition gives the equivalent form

$$
\mathbb E_X[B(X)^2]+\sigma^2\mathbb E_X\sum_i\ell_i^2.
$$

Therefore the two decompositions are related by

$$
\boxed{\mathbb E_X[B(X)^2]-\left(\mathbb E_XB(X)\right)^2
=\operatorname{Var}_X(m(X))}
$$

and

$$
\boxed{V_{\mathrm{uncond}}-\mathbb E_X[V(\hat f\mid X)]
=\operatorname{Var}_X(m(X))}.
$$

The same design-induced variance appears once as the gap between conditional and unconditional squared biases and once as the extra component of unconditional variance.

## [PER20S-AI5]

### Problem

(10 points) You want to learn both parameters and structure for a Bayesian network over Boolean variables $A,B,C$, considering the eight structures shown in the source. Maximum-likelihood parameters are fit on training data, and the training and cross-validation likelihoods are:

| structure | a | b | c | d | e | f | g | h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $\ell_{train}$ | 0.0001 | 0.0005 | 0.0015 | 0.0100 | 0.0008 | 0.0015 | 0.0020 | 0.0100 |
| $\ell_{cross}$ | 0.0001 | 0.0004 | 0.0011 | 0.0009 | 0.0006 | 0.0011 | 0.0010 | 0.0009 |

(a) Which structure(s) perform best in expectation on test data? Justify. (b) Explain why two pairs of learned networks have identical likelihoods. (c) Explain why adding edges cannot decrease the training likelihood.

### Solution

**中文解题主线。**

**(a) 结论：$c$ 与 $f$ 并列最好。** 题目问期望测试表现，因而要把 $\ell_{cross}$ 当作 held-out likelihood 的估计，而不是选择训练 likelihood 最大的模型。表中 cross-validation 行为 $(0.0001,0.0004,0.0011,0.0009,0.0006,0.0011,0.0010,0.0009)$，最大值 $0.0011$ 由 $c,f$ 同时达到。这个判断依赖验证样本与未来测试样本同分布且未参与参数拟合；有限验证集仍有统计波动。$d,h$ 的训练值虽为 $0.0100$，但验证值仅为 $0.0009$，正是高自由度模型可能过拟合的提醒。

**(b) 两对相同 likelihood 的原因要分开。** 第一对为 $c,f$：$c$ 是 $A\to B,A\to C$，$f$ 是 $B\to A,A\to C$。它们共享无向骨架 $A-B,A-C$，且没有 collider/v-structure，所以属于 Markov equivalent DAG；二者都编码 $B\perp C\mid A$，在离散 BN 的 unrestricted CPT 下表示同一个 joint-distribution family。于是对任意固定数据，最大似然训练值以及同一拟合分布在验证集上的 likelihood 都相同。第二对为 $d,h$：二者都是三条边的 complete DAG，只是 $B\to C$ 与 $C\to B$ 的方向不同。三变量 complete DAG 没有任何 d-separation 约束，是 saturated model，可表示任意 $P(A,B,C)$；因此两者都达到 unrestricted empirical maximum，表中的训练 likelihood 同为 $0.0100$，验证 likelihood 也都为 $0.0009$。这里“相同”指最大化后的模型族/数值，不是任意参数化逐项相同。

**(c) 增边的单调性只对训练最大似然成立。** 若 $S_2$ 在保持 DAG 无环的前提下由 $S_1$ 增加边得到，则 $S_1$ 的任意分布都能嵌入 $S_2$：对新增父节点的每个取值使用同一个 conditional-probability row，使新增父变量在 CPT 中实际不起作用。因此 $\Theta(S_1)\subseteq\Theta(S_2)$，对固定训练数据 $D$ 有
$$
\max_{\theta_2\in\Theta(S_2)}L_D(\theta_2)
\ge
\max_{\theta_1\in\Theta(S_1)}L_D(\theta_1).
$$
所以加边后的 MLE 至少可以复用旧模型参数，训练 likelihood 不会下降；“higher”应理解为不小于，若新增边的最优 CPT 恰好忽略新父节点，数值可以相等。这个嵌套参数空间论证不适用于 cross-validation/test likelihood：验证集没有参与拟合，额外自由度可能只记住训练噪声并损害泛化；表中 $d,h$ 的训练值最高而 $c,f$ 的验证值更高正是该区别。

**补充推导与公式。**

**(a) Best expected test performance.** Compare the cross-validation row, because it estimates held-out/test likelihood under the i.i.d. validation assumption. Its maximum is $0.0011$, attained by structures $c$ and $f$, so they are tied. The larger training likelihood $0.0100$ of $d$ and $h$ is not the selection criterion and can reflect overfitting; their held-out value is only $0.0009$.

**(b) Equal likelihood pairs.** In the source diagram, $c$ is $A\to B,A\to C$, whereas $f$ is $B\to A,A\to C$. They have the same undirected skeleton and no v-structure, so they are Markov equivalent and encode $B\perp C\mid A$. Their CPT parameterizations describe the same joint-distribution family, hence their maximized likelihoods agree on any fixed data set. Structures $d$ and $h$ are complete three-edge DAGs. Each is saturated, so it can represent every joint distribution on $(A,B,C)$ and attain the same unrestricted empirical maximum ($0.0100$); their displayed cross-validation values also coincide at $0.0009$.

**(c) Adding an edge.** Let $S_2$ be an acyclic supergraph of $S_1$. Any distribution represented by $S_1$ is feasible in $S_2$ by making each new-parent argument of the enlarged conditional probability irrelevant. Thus $\Theta(S_1)\subseteq\Theta(S_2)$, and for fixed training data $D$,

$$
\max_{\theta_2\in\Theta(S_2)}L_D(\theta_2)
\ge
\max_{\theta_1\in\Theta(S_1)}L_D(\theta_1).
$$

Therefore the maximized training likelihood cannot decrease when edges are added; equality is possible if the added edge is unused by the optimum. This argument does not apply to cross-validation or test likelihood: the larger model may overfit the training fold and generalize worse, as the $d/h$ versus $c/f$ table illustrates.

## [PER20S-MLI1]

### Problem

(4 points) Consider minimizing the sum of absolute losses with a linear hypothesis:
$$
\min_w\sum_{i=1}^{m}|w^Tx^{(i)}-y^{(i)}|.
$$
Show that this is a convex optimization problem in $w$.

### Solution

**中文解题主线。**

对每个样本，残差 $r_i(w)=w^Tx^{(i)}-y^{(i)}$ 是 $w$ 的仿射函数，绝对值函数 $|u|$ 是凸函数，因此复合函数 $|r_i(w)|$ 仍凸。有限个凸函数求和保持凸性，所以目标是凸函数；不要求在残差为零处可微。也可引入辅助变量 $t_i$ 写成线性目标和线性不等式，得到等价的线性规划。

**补充推导与公式。**

For each example define the affine residual

$$
r_i(w)=w^Tx^{(i)}-y^{(i)}.
$$

The absolute-value function is convex, and the composition of a convex function with an affine map is convex. Thus $w\mapsto|r_i(w)|$ is convex for every $i$, and their sum

$$
F(w)=\sum_{i=1}^m|w^Tx^{(i)}-y^{(i)}|
$$

is convex. Equivalently, introduce variables $t_i$ and write the epigraph problem

$$
\min_{w,t}\sum_i t_i\quad\text{s.t.}\quad
-t_i\le w^Tx^{(i)}-y^{(i)}\le t_i,\quad t_i\ge0.
$$

This is a linear program, which also proves convexity. The objective is generally nondifferentiable when a residual is zero, but nondifferentiability does not affect convexity.

## [PER20S-MLI4]

### Problem

(10 points) Describe Gibbs sampling, including the condition under which it can be applied. Show why its stationary distribution is the desired joint distribution. Under what circumstance can Gibbs sampling be very slow?

### Solution

**中文解题主线。**

Gibbs sampling 适用于联合目标分布 $\pi(x)$ 已知至比例常数，且每个单变量（或坐标块）的 full conditional $\pi(x_i\mid x_{-i})$ 能够直接采样。固定其余坐标，轮流从条件分布更新一个坐标。证明平稳性时，只需观察更新 $i$ 后的分布：$\pi(x_{-i})\pi(x_i'\mid x_{-i})=\pi(x_{-i},x_i')$，所以单坐标 kernel 保持 $\pi$ 不变；各坐标 kernel 的复合仍保持它不变。若链不可约、非周期且满足常规正则条件，分布才会从任意初值收敛到 $\pi$。

单点更新在变量高度相关、后验有多个被低概率区域隔开的模态、狭长 funnel 或维度很高时会很慢：每次只能走一个坐标，链在一个模态内长时间徘徊，样本自相关很强。阻塞 Gibbs、重参数化或更大步长的 MCMC 可改善混合，但不改变基本条件。

**补充推导与公式。**

Let the target joint distribution be $\pi(x_1,\ldots,x_d)$, known up to a normalizing constant. Gibbs sampling is applicable when each full conditional

$$
\pi(x_i\mid x_{-i})
=\frac{\pi(x_i,x_{-i})}{\int\pi(u_i,x_{-i})\,du_i}
$$

can be sampled efficiently (with a sum in the discrete case). Starting from any state, repeatedly choose coordinates and draw

$$
x_i^{\mathrm{new}}\sim\pi(\cdot\mid x_{-i}),
$$

while keeping the other coordinates fixed.

To verify stationarity, consider updating coordinate $i$ with transition kernel $K_i$. If $x'_{-i}=x_{-i}$, then

$$
\begin{aligned}
\int \pi(x)K_i(x,dx')\,dx
&=\int \pi(x_{-i})\pi(x_i\mid x_{-i})
\pi(x_i'\mid x_{-i})\,dx_i\,dx_{-i}\\
&=\pi(x_{-i})\pi(x_i'\mid x_{-i})\,dx_{-i}
=\pi(x')\,dx'.
\end{aligned}
$$

Thus $\pi K_i=\pi$; composing the coordinate-update kernels in a sweep also leaves $\pi$ invariant. If the resulting Markov chain is irreducible and aperiodic (and satisfies the usual regularity conditions), this invariant distribution is the unique stationary distribution and the chain converges to it from almost every initial state.

Gibbs sampling can mix very slowly when coordinates are strongly correlated, when the target is high-dimensional with narrow valleys, or when it has separated modes and bottlenecks. Single-coordinate moves then make only small progress or cannot cross between modes, producing a large autocorrelation time. Block updates, reparameterization, or a different MCMC kernel may be needed in such cases.

## [PER22F-2]

### Problem

Problem 2. A* Search (7pt).

(1) What is the consistency heuristic in A* graph search algorithm?

(2) In A* algorithm, the first goal node that pops out from the open node list will be the optimal goal node. Can you prove this?

### Solution

**中文解题主线。**

(1) **一致性定义。** 对每条有代价 $c(n,n')$ 的有向边，启发式必须满足
$$
h(n)\le c(n,n')+h(n'),
$$
并通常规定目标 $g$ 的 $h(g)=0$。这是估计剩余代价的 triangle inequality；沿路径 $n\to n'$ 有
$$
f(n')=g(n')+h(n')=g(n)+c(n,n')+h(n')\ge g(n)+h(n)=f(n),
$$
所以 $f$ 沿每条路径不下降。将该不等式沿任意到目标的路径相加还得到 $h(n)\le h^*(n)$，即 consistency 蕴含 admissibility。对 graph-search A*，这个单调性保证一个状态以当前最小 $g$ 进入 closed 后，之后不会出现更优的回到该状态路径，因此不必 reopen。

(2) **首个弹出目标的最优性。** 假设图搜索 A* 每次从 open 取最小 $f=g+h$，分支因子有限、边代价为正（或至少有正下界）、目标测试在弹出时进行，且使用一致启发式和 closed 集不 reopen。设首个弹出的目标为 $G$，路径代价为 $C$；若 $C>C^*$，沿一条代价 $C^*$ 的最优路径取第一个尚未扩展的 frontier 节点 $n$。它的祖先已扩展，因此记录的 $g(n)$ 不大于该最优路径前缀代价；admissibility 给出
$$
f(n)=g(n)+h(n)\le C^*.
$$
目标的 $h(G)=0$，故 $f(G)=g(G)=C>C^*$。这与 A* 从 open 选择最小 $f$ 矛盾，所以首个弹出的目标必有 $C=C^*$；$f$ 相同的并列目标也都是最优。正边代价/有限分支是完备性所需，最优性反证的核心则是 admissibility 与一致性保证的 graph-search 行为。

**反条件：admissible 但不一致且不 reopen 时结论可失效。** 取边 $s\to A$ 代价 $2$、$s\to B$ 代价 $1$、$B\to A$ 代价 $0.5$、$A\to G$ 代价 $2$；最优路径 $s\to B\to A\to G$ 的代价为 $3.5$，直接路径代价为 $4$。令 $h(A)=0,h(B)=2.5,h(s)=3.5,h(G)=0$，各值都 admissible，但 $B\to A$ 违反一致性（$2.5>0.5+0$）。A* 先以 $f(A)=2$ 关闭 $A$，再由 $B$ 发现更便宜的 $g(A)=1.5$ 却不 reopen，最后弹出代价 $4$ 的 $G$。因此仅有 admissibility 时，图搜索必须允许 reopen；否则不能使用上述首目标证明。

**补充推导与公式。**

(1) A heuristic is consistent if, for every edge $n\to n'$ of cost $c(n,n')$,

$$
\boxed{h(n)\le c(n,n')+h(n')},
$$

and $h(g)=0$ at a goal. This is the triangle inequality for estimated remaining costs. Along an edge,
$$
f(n')=g(n)+c(n,n')+h(n')\ge g(n)+h(n)=f(n),
$$
so $f$ is nondecreasing along every path. Applying the inequality repeatedly to a path ending at a goal also gives $h(n)\le h^*(n)$, so consistency implies admissibility. In graph search this monotonicity means that, once a state is removed from OPEN with its smallest $g$ and put in CLOSED, a later path cannot improve it; reopening is unnecessary.

(2) Assume finite branching, positive edge costs (or a positive lower bound), goal testing when a node is popped, and graph-search A* that selects the smallest $f=g+h$ and does not reopen CLOSED states because $h$ is consistent. Let the first popped goal have cost $C$, and suppose for contradiction that $C>C^*$, where $C^*$ is the optimal goal cost. Consider an optimal path and let $n$ be its first node still in OPEN. Its ancestors have already been expanded, so the recorded prefix cost satisfies $g(n)\le g^*(n)$, and admissibility gives

$$
f(n)=g(n)+h(n)\le C^*.
$$

The popped goal has $f(G)=g(G)=C>C^*$ because $h(G)=0$. Therefore A* would have selected $n$ before $G$, a contradiction. Hence the first goal popped is optimal; tied goals at $C^*$ are also optimal.

Admissibility alone is insufficient for graph search without reopening. For example, use edges $s\to A$ of cost $2$, $s\to B$ of cost $1$, $B\to A$ of cost $0.5$, and $A\to G$ of cost $2$. Set $h(A)=0$, $h(B)=2.5$, $h(s)=3.5$, and $h(G)=0$. The heuristic is admissible, but inconsistent on $B\to A$ because $2.5>0.5+0$. A* first closes $A$ with $g=2$, later discovers $g(A)=1.5$ through $B$ but does not reopen it, and finally returns the cost-$4$ path although the optimum costs $3.5$. Reopening (or using consistency) is therefore required for the graph-search proof.

## [PER22F-3]

### Problem

Problem 3. Value Iteration (7pt).

(1) What is the value iteration algorithm?

(2) Can you prove the value iteration converges to the optimal policy in the tabular MDP case? (Hint: use the contraction property.)

### Solution

**中文解题主线。**

(1) **Value-iteration algorithm.** 有限状态、动作 MDP 且折扣因子 $0\le\gamma<1$ 时，Bellman 最优算子为

$$
(TV)(s)=\max_a\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V(s')].
$$

(2) **Convergence to the optimal policy.** 值迭代从任意有界 $V_0$ 反复应用 $T$。对 sup 范数，利用 $|\max u_a-\max v_a|\le\max_a|u_a-v_a|$ 和概率和为 1，可得 $\|TV-TW\|_\infty\le\gamma\|V-W\|_\infty$。压缩映射定理给出唯一不动点 $V^*$ 和几何收敛；选取 $\pi_k(s)\in\arg\max_a$ 的 greedy policy，在值函数收敛后得到最优策略。若 $\gamma=1$，需要额外的 episodic/proper 条件，不能直接使用该 contraction 结论。

**补充推导与公式。**

(1) **Value-iteration algorithm.** For a finite discounted tabular MDP, define the Bellman optimality operator

$$
(TV)(s)=\max_{a}\sum_{s'}P(s'\mid s,a)
\left[R(s,a,s')+\gamma V(s')\right],
\qquad 0\le\gamma<1.
$$

Value iteration is

$$
V_{k+1}=TV_k,
$$

started from any bounded $V_0$. For any bounded $V,W$ and every state,

$$
\begin{aligned}
|(TV)(s)-(TW)(s)|
&\le\max_a\left|\gamma\sum_{s'}P(s'\mid s,a)
\left(V(s')-W(s')\right)\right|\\
&\le\gamma\|V-W\|_\infty.
\end{aligned}
$$

(2) **Convergence to the optimal policy.** Thus $T$ is a $\gamma$-contraction:

$$
\|TV-TW\|_\infty\le\gamma\|V-W\|_\infty.
$$

By the Banach fixed-point theorem, $T$ has a unique fixed point $V^*$ and

$$
\|V_k-V^*\|_\infty\le\gamma^k\|V_0-V^*\|_\infty\to0.
$$

Choose a greedy policy after convergence,

$$
\pi^*(s)\in\arg\max_a\sum_{s'}P(s'\mid s,a)
\left[R(s,a,s')+\gamma V^*(s')\right].
$$

The fixed-point equation then says $V^{\pi^*}=V^*$, so $\pi^*$ is optimal. For $\gamma=1$, contraction is lost; convergence requires separate assumptions such as a finite proper episodic MDP with an appropriate undiscounted dynamic-programming theorem.

## [PER22F-4]

### Problem

Problem 4. Q-learning and SARSA (6pt).

(1) What is Q-learning and what is SARSA algorithms? Describe both of them.

(2) Can you highlight what is the major difference between them?

### Solution

**中文解题主线。**

(1) **Q-learning and SARSA updates.** Q-learning 是 off-policy 控制：更新目标使用下一状态所有动作中最大的 $Q$ 值，与实际采取的下一动作无关，因此直接逼近最优 Bellman 方程。SARSA 是 on-policy：更新五元组 $(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})$ 中实际策略选择的 $A_{t+1}$，逼近当前行为策略的动作价值。两者的更新分别为

$$
Q\leftarrow Q+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right],
$$

$$
Q\leftarrow Q+\alpha\left[r+\gamma Q(s',a')-Q(s,a)\right].
$$

(2) **Major difference.** 因此在 $\varepsilon$-greedy 探索下，Q-learning 通常学习贪心最优策略，SARSA 会把探索动作的风险纳入目标，可能得到更保守的策略。终止状态的 bootstrap 项取 $0$。

**补充推导与公式。**

(1) **Q-learning and SARSA updates.** For a transition $(s,a,r,s')$, Q-learning uses the off-policy target

$$
y_t^{Q}=r+\gamma\max_{a'}Q_t(s',a'),
$$

and updates

$$
\boxed{Q_{t+1}(s,a)=Q_t(s,a)+\alpha\left[y_t^Q-Q_t(s,a)\right]}.
$$

SARSA is on-policy. If the behavior policy chooses $a'$ in the next state, its target is

$$
y_t^{S}=r+\gamma Q_t(s',a'),
$$

and the update is

$$
\boxed{Q_{t+1}(s,a)=Q_t(s,a)+\alpha\left[y_t^S-Q_t(s,a)\right]}.
$$

(2) **Major difference.** The major difference is the next-action term: Q-learning uses the greedy maximum regardless of the action actually selected, whereas SARSA uses the action actually selected by the behavior policy. With exploratory behavior, Q-learning is off-policy and tends to learn greedy optimal action values; SARSA evaluates the behavior policy and can prefer safer actions. For a terminal $s'$, set the discounted next-value term to zero.

## [PER22F-5]

### Problem

Problem 5. KL divergence (4pt).

(a) (1pt) What is the entropy of a distribution $\{p(x_i)\}$.

(b) (1pts) $M$ is the number of states of $\{x_i\}$. Show that the entropy of the distribution $p(x_i)$ is maximized by $p(x_i)=1/M$.

(c) (1pt) What is the Kullback-Liebler divergence and why is it useful?

(d) (1pt) What is KL divergence of the two Gaussian distributions $N(0,1)$ and $N(1,1)$?

### Solution

**中文解题主线。**

(a) **Entropy.** 熵是单个分布的不确定性，$H(p)=-\sum_i p_i\log p_i$。

(b) **Uniform distribution maximizes entropy.** 令均匀分布 $u_i=1/M$，由 KL 散度非负性，

$$
D_{\mathrm{KL}}(p\|u)=\sum_i p_i\log\frac{p_i}{1/M}=\log M-H(p)\ge0.
$$

因此 $H(p)\le\log M$，且等号当且仅当 $p_i=1/M$，这就证明了均匀分布达到熵最大值。

(c) **KL divergence.** KL 散度是两个分布之间的非对称差异。

(d) **Gaussian KL value.** 对一维高斯 $P=\mathcal N(\mu_0,\sigma_0^2)$、$Q=\mathcal N(\mu_1,\sigma_1^2)$，

$$
D_{\mathrm{KL}}(P\|Q)=\log\frac{\sigma_1}{\sigma_0}+\frac{\sigma_0^2+(\mu_0-\mu_1)^2}{2\sigma_1^2}-\frac12.
$$

代入两方差均为 $1$、均值相差 $1$，结果为 $1/2$。由于方差相同，这个特例的反向 KL 也为 $1/2$；一般分布交换顺序会改变数值。

**补充推导与公式。**

(a) **Entropy.** The entropy of a discrete distribution $p$ is

$$
\boxed{H(p)=-\sum_i p_i\log p_i}.
$$

(b) **Uniform distribution maximizes entropy.** For the uniform-maximum claim, let $u_i=1/M$. Nonnegativity of KL divergence gives

$$
D_{\mathrm{KL}}(p\|u)=\sum_i p_i\log\frac{p_i}{1/M}=\log M-H(p)\ge0.
$$

Hence $H(p)\le\log M$, with equality exactly when $p_i=1/M$ for every $i$.

(c) **KL divergence.** For two distributions $P$ and $Q$, the Kullback--Leibler divergence is

$$
\boxed{D_{\mathrm{KL}}(P\|Q)=\int p(x)\log\frac{p(x)}{q(x)}\,dx},
$$

or a sum in the discrete case. It is nonnegative and equals zero exactly when $P=Q$ almost everywhere, so it measures the modeling or coding penalty of using $Q$ when data follow $P$. It is not generally symmetric.

(d) **Gaussian KL value.** For one-dimensional Gaussians,

$$
D_{\mathrm{KL}}\left(\mathcal N(\mu_0,\sigma_0^2)\middle\|\mathcal N(\mu_1,\sigma_1^2)\right)
=\log\frac{\sigma_1}{\sigma_0}+\frac{\sigma_0^2+(\mu_0-\mu_1)^2}{2\sigma_1^2}-\frac12.
$$

Therefore

$$
\boxed{D_{\mathrm{KL}}\left(\mathcal N(0,1)\middle\|\mathcal N(1,1)\right)=\frac12}.
$$

Because the variances are equal, the reverse divergence has the same value in this particular example.

## [PER22F-6]

### Problem

Problem 6. Kernel SVM (9pts).

> Source note: The original PER22F paper uses two consecutive `(b) (3pts)` labels in Problem 6; this transcription preserves that source labeling verbatim.

(a) (3pts) Explain what is the Kernel SVM method. You don't have to explain the algorithm for solving Kernel SVM method. Simply tell us what is the formulation.

(b) (3pts) Why one can even solve the problem even when the feature mapping can be infinite dimensional?

(b) (3pts) Write down the loss+regularization formulation for kernel SVM.

### Solution

**中文解题主线。**

(a) **Kernel SVM formulation.** 核 SVM 把输入通过 $\phi(x)$ 映射到可能无限维的特征空间，在该空间训练线性软间隔 SVM。原始形式使用 RKHS 范数正则化；对偶形式只出现核内积 $K(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle$。

(b) **Infinite-dimensional feature map.** 因此不需要显式存储或计算 $\phi(x)$，只需有限的 $n\times n$ Gram 矩阵。Mercer 正定性保证 Gram 矩阵半正定，凸二次规划仍可求解。

(b) **Loss plus regularization.** 损失加正则可写成 hinge loss 加 RKHS 范数：$\frac12\|f\|_{\mathcal H}^2+C\sum_i\max(0,1-y_if(x_i))$。若用平均损失，$C$ 的缩放随 $n$ 改变但等价。

**补充推导与公式。**

(a) **Kernel SVM formulation.** Let $K$ be a positive-semidefinite kernel with feature map $\phi$ satisfying

$$
K(x,x')=\langle\phi(x),\phi(x')\rangle.
$$

Kernel SVM solves a linear SVM in the feature space.

By the representer theorem, an optimum has the finite expansion

$$
f(\cdot)=\sum_{i=1}^n\alpha_i y_iK(x_i,\cdot)+b,
$$

and the dual is

$$
\max_{\alpha}\ \sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jK(x_i,x_j),
\quad 0\le\alpha_i\le C,\quad \sum_i\alpha_i y_i=0.
$$

(b) **Infinite-dimensional feature map.** The feature map may be infinite-dimensional, but the optimization only uses the finite Gram matrix $K_{ij}=K(x_i,x_j)$. Positive semidefiniteness makes the dual a finite convex quadratic program; kernel evaluations can be computed without ever constructing $\phi(x)$.

(b) **Loss plus regularization.** In RKHS form, one convenient soft-margin loss-plus-regularization objective is

$$
\boxed{\min_{f\in\mathcal H_K}\ \frac12\|f\|_{\mathcal H_K}^2
+C\sum_{i=1}^n\max\{0,1-y_if(x_i)\}}.
$$

## [PER22F-7]

### Problem

Problem 7. Gibbs Sampling (7pt).

(a) (3pts) Explain what is the Gibbs sampling algorithm (you need to state precisely what assumption the algorithm needs) and what problem it can solve.

(b) (4pts) Suppose the Gibbs sampling algorithm mixes (i.e., it converges to the stationary distribution). Show in mathematical language why this stationary distribution is the desired distribution we would like to sample from.

### Solution

**中文解题主线。**

(a) **Gibbs algorithm and assumption.** Gibbs 要求目标联合分布的每个 full conditional 能直接采样。固定其它坐标，按 $p(x_i\mid x_{-i})$ 逐坐标更新。题目已假设 mixing，所以不必再证明不可约性；该算法用于从只能通过 full conditionals 采样的高维联合分布生成样本。

(b) **Stationary distribution.** 验证平稳性可用详细平衡：对只改变第 $i$ 个坐标的状态 $x,x'$，$\pi(x)K_i(x,x')=\pi(x')K_i(x',x)$；不改变第 $i$ 个坐标时也成立。因此每个坐标 kernel 保持 $\pi$ 不变，轮流更新的复合 kernel 也保持它。题目已假设 mixing，所以极限分布就是该唯一平稳分布。

**补充推导与公式。**

(a) **Gibbs algorithm and assumption.** Let the target joint distribution be $\pi(x_1,\ldots,x_d)$, known up to a normalizing constant, and assume every full conditional $\pi(x_i\mid x_{-i})$ can be sampled. A Gibbs sweep updates each coordinate from its conditional distribution while keeping all other coordinates fixed.

(b) **Stationary distribution.** For a single-coordinate kernel $K_i$, if $x$ and $x'$ differ only in coordinate $i$,

$$
K_i(x,x')=\pi(x_i'\mid x_{-i}).
$$

Writing $\pi(x)=\pi(x_{-i})\pi(x_i\mid x_{-i})$ gives detailed balance:

$$
\pi(x)K_i(x,x')
=\pi(x_{-i})\pi(x_i\mid x_{-i})\pi(x_i'\mid x_{-i})
=\pi(x')K_i(x',x).
$$

Transitions that change other coordinates have zero probability for this kernel, and diagonal cases satisfy balance trivially. Hence $\pi K_i=\pi$. A full sweep is a composition of such kernels and also leaves $\pi$ invariant. Under the question's mixing assumption, the chain converges to its unique stationary distribution, so

$$
\lim_{t\to\infty}\mathcal L(X^{(t)})=\pi.
$$

Thus samples after burn-in target the desired joint distribution. Gibbs can mix slowly when coordinates are strongly correlated, the distribution has narrow valleys or separated modes, or single-coordinate moves face bottlenecks.

## [PER22F-TCS5-2]

### Problem

> Source note: Page 16 of `99_shared/PER_exams/PER_2022Fall.pdf`, under `Sub-area #1: TCS`. Only the PCA-related second bullet (5 pts) is included; the first and third JL-lemma bullets are outside the selected module scope.

Problem 5. Johnson-Lindenstrauss Lemma (15 pts).

(5 pts) Recall that Principal Component Analysis (PCA) tries to find the top eigen-vectors of the covariance matrix $X^TX$, where $X\in\mathbb{R}^{n\times d}$. PCA is also a widely used dimension reduction method. Please describe the difference between JL and PCA in terms of their objectives.

### Solution

**中文解题主线。**

PCA 是数据依赖的确定性线性投影：选择协方差矩阵最大特征值方向，使给定数据的投影方差最大、重构平方误差最小。JL 是随机线性嵌入，目标是在指定有限点集上近似保持所有两两 Euclidean 距离，通常把维度降到 $O(\log N/\varepsilon^2)$；它不使用数据协方差，也不针对最大方差方向。PCA 更适合解释主要变化和低秩重构，JL 更适合通用距离保持和近邻/几何算法预处理。

**补充推导与公式。**

PCA chooses a data-dependent $r$-dimensional subspace. For centered data with covariance $S$, it selects the eigenvectors of the largest eigenvalues, equivalently solving

$$
\max_{U^TU=I_r}\operatorname{tr}(U^TSU)
$$

or minimizing reconstruction error. Its objective is therefore variance preservation and reconstruction for the observed data distribution.

The Johnson--Lindenstrauss lemma instead chooses a usually random linear map $R:\mathbb R^d\to\mathbb R^m$ such that, for a prescribed finite set of $N$ points, all pairwise distances are approximately preserved:

$$
(1-\varepsilon)\|x_i-x_j\|_2^2
\le\|R x_i-R x_j\|_2^2
\le(1+\varepsilon)\|x_i-x_j\|_2^2
$$

with high probability, using $m=O(\log N/\varepsilon^2)$. JL does not estimate principal directions or optimize reconstruction variance, and it can preserve geometry even when the data covariance has no useful low-rank structure. Thus PCA is adaptive and interpretable but data-specific, whereas JL is randomized and task-agnostic for finite-set distance preservation.

## [PER22F-17]

### Problem

Problem 17. Deep Q Networks (7pt). Consider the Deep Q Networks (DQN) algorithm.

1. Is DQN on-policy or off-policy? Justify your answer. (2pt)

2. Please write down the learning objective of DQN. (3pt)

3. How is the parameter of the network updated? Please justify your answer with mathematical forms. (2pt)

### Solution

**中文解题主线。**

(1) **结论：off-policy。** DQN 可以用 $\epsilon$-greedy、旧策略或 replay buffer 中的历史行为策略 $\mu$ 产生 $(s_t,a_t,r_{t+1},s_{t+1})$，但 TD target 对下一动作使用 $\max_{a'}Q(s_{t+1},a';\theta^-)$，对应贪心 target policy，而不是行为轨迹实际采取的 $a_{t+1}$。因此更新目标与采样策略不必相同；即使 $\epsilon$ 很小或当前行为恰好贪心，算法按其 Bellman 最优 target 的定义仍归类为 off-policy。

(2) **学习目标。** 对 replay buffer 分布 $\mathcal D$ 中的 transition，令 terminal 指示量为 $m_t$，冻结 target network 参数为 $\theta^-$，则
$$
y_t=r_{t+1}+\gamma(1-m_t)\max_{a'}Q(s_{t+1},a';\theta^-).
$$
终止转移 $m_t=1$ 时没有未来回报，故 $y_t=r_{t+1}$；不能把终止状态的 Q 值继续 bootstrap。在线网络参数 $\theta$ 最小化 TD 平方误差
$$
L(\theta)=\frac12\mathbb E_{\mathcal D}\left[\bigl(y_t-Q(s_t,a_t;\theta)\bigr)^2\right],
$$
或在 minibatch 上取对应平均。关键是计算一个 batch 的 loss 时暂时固定 $\theta^-$；target network 周期性复制在线参数（或按给定规则软更新），但不把该同步步骤混入当前 loss 的反向传播。

(3) **参数更新与 stop-gradient。** 记 $\delta_t=y_t-Q(s_t,a_t;\theta)$，并把 $y_t$ 视为 $\operatorname{sg}(y_t)$。因为 target 不对 $\theta$ 求导，
$$
\nabla_\theta L_t=-\delta_t\nabla_\theta Q(s_t,a_t;\theta).
$$
所以一次 SGD 更新为
$$
\theta\leftarrow\theta-\eta\nabla_\theta L_t
=\theta+\eta\delta_t\nabla_\theta Q(s_t,a_t;\theta).
$$
minibatch 时把各样本的梯度取平均。若错误地对 $Q(s_{t+1},a';\theta^-)$ 反向传播，target 会随同一步在线网络移动，失去 DQN 的稳定 bootstrap 目标；标准 DQN 只在周期同步时令 $\theta^-\leftarrow\theta$。

**补充推导与公式。**

**(1) Off-policy.** DQN is off-policy because transitions may be generated by an $\varepsilon$-greedy behavior policy (or replayed from older policies), while the Bellman target uses the greedy action under the value estimate rather than the next action actually taken. The behavior distribution and the target policy therefore need not coincide.

**(2) Learning objective.** For a transition $(s_t,a_t,r_{t+1},s_{t+1})$, let $m_t=1$ when $s_{t+1}$ is terminal and let the target parameters be $\theta^-$. Define

$$
y_t=r_{t+1}+\gamma(1-m_t)\max_{a'}Q(s_{t+1},a';\theta^-),
$$

so $y_t=r_{t+1}$ at a terminal next state. The online network minimizes the replay-buffer TD loss

$$
\boxed{L(\theta)=\frac12\,\mathbb E_{(s,a,r,s')\sim\mathcal D}
\left[y_t-Q(s,a;\theta)\right]^2}.
$$

In practice the expectation is replaced by a minibatch average. The target network is held fixed while this loss is evaluated and is periodically copied from the online network (or updated by a specified soft-update rule).

**(3) Parameter update.** Since $y_t$ is treated as a stop-gradient target,

$$
\nabla_\theta L(\theta)
=-\mathbb E_{\mathcal D}\left[
\left(y_t-Q(s,a;\theta)\right)\nabla_\theta Q(s,a;\theta)\right].
$$

For one sample, writing $\delta_t=y_t-Q(s_t,a_t;\theta)$, SGD performs

$$
\boxed{\theta\leftarrow\theta-\eta\nabla_\theta L_t
=\theta+\eta\delta_t\nabla_\theta Q(s_t,a_t;\theta)}.
$$

The target network is periodically set to $\theta^-=\theta$ or softly updated; gradients are not propagated through $\theta^-$.

## [PER22F-18]

### Problem

Problem 18. Policy Gradient (8pt). In the REINFORCE algorithm, we are optimizing the objective function
$$
J(\theta) = \mathbb E_{\tau\sim p_\theta(\tau)}\left[\sum_{t=1}^T r(s_t,a_t)\right]
$$
using policy gradient $\theta \leftarrow \theta + \alpha\nabla_\theta J(\theta)$, where $p_\theta(\tau)=p_\theta(s_1,a_1,\ldots,s_T)$ represents the distribution of the trajectories rolled out by the policy $\pi_\theta$, which is parameterized by $\theta$. Please derive the policy gradient $\nabla_\theta J(\theta)$. (Hint: $p_\theta\nabla_\theta\log p_\theta=\nabla_\theta p_\theta$)

### Solution

**中文解题主线。**

把期望写成轨迹积分后用 log-derivative trick：$\nabla p=p\nabla\log p$。环境转移概率不依赖 $\theta$，轨迹概率中与参数有关的部分是策略概率乘积，因此 $\nabla\log p_\theta(\tau)=\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$。于是每个完整回报乘整条轨迹的 score；利用因果性可把从时刻 $t$ 开始的 reward-to-go 替代完整回报，得到 REINFORCE 无偏估计。可减去只依赖状态的 baseline，不改变期望但降低方差。

**补充推导与公式。**

Let $G(\tau)=\sum_{t=1}^T r(s_t,a_t)$. Then

$$
J(\theta)=\int p_\theta(\tau)G(\tau)\,d\tau.
$$

Using $\nabla p_\theta=p_\theta\nabla\log p_\theta$,

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\int p_\theta(\tau)G(\tau)\nabla_\theta\log p_\theta(\tau)\,d\tau\\
&=\mathbb E_{\tau\sim p_\theta}\left[G(\tau)\nabla_\theta\log p_\theta(\tau)\right].
\end{aligned}
$$

For parameter-independent initial-state and transition distributions,

$$
p_\theta(\tau)=\rho(s_1)\prod_{t=1}^T\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t),
$$

so $\nabla_\theta\log p_\theta(\tau)=\sum_{t=1}^T\nabla_\theta\log\pi_\theta(a_t\mid s_t)$. Therefore

$$
\boxed{\nabla_\theta J(\theta)=\mathbb E\left[\sum_{t=1}^T G(\tau)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right]}.
$$

By causality, an equivalent lower-variance form replaces $G(\tau)$ in the $t$th term by the reward-to-go $G_t=\sum_{u=t}^T r(s_u,a_u)$. An action-independent baseline $b(s_t)$ may be subtracted without changing the expectation.


## [PER23S-RL1]

### Problem

Recalled 2023 Spring RL/Search question: a simple game was given. Define the reward and transition functions, then complete an iteration table. The exact game, table, and iteration details are unavailable from the recall. The recalled paper states that this was the only RL question and that no search question was asked; wording remains pending verification.

### Solution

**中文解题主线。**

这道回忆题没有保留游戏状态、动作、终止条件、奖励数值或需要填写的迭代表，因此不能凭空恢复任何具体数字。能确认的通用建模是：用 $R(s,a,s')$（或期望奖励 $R(s,a)$）描述一步回报，用 $T(s'\mid s,a)$ 描述转移；若游戏是确定性的，$T$ 在唯一后继上取 $1$。给定折扣因子 $\gamma$ 和初值 $V_0$ 后，按 Bellman 最优备份填写每轮状态值；若是双人零和游戏，则在对手节点使用 $\min$ 而不是 $\max$。缺失的游戏图和表格需要原卷核验后才能给出数值迭代。

**补充推导与公式。**

The recall does not contain the game graph, state and action sets, rewards, transitions, discount factor, or the iteration table. Consequently, no unique numerical table can be reconstructed without inventing source information.

For a finite MDP, the formal entries to use once the missing game is supplied are

$$
R(s,a,s')=\text{the reward on the transition }s\xrightarrow{a}s',
\qquad T(s'\mid s,a)=P(S_{t+1}=s'\mid S_t=s,A_t=a),
$$

and

$$
V_{k+1}(s)=\max_a\sum_{s'}T(s'\mid s,a)
\left[R(s,a,s')+\gamma V_k(s')\right],\qquad V_0\text{ as specified}.
$$

For a deterministic transition to $s_a'$, the summation reduces to

$$
V_{k+1}(s)=\max_a\left[R(s,a,s_a')+\gamma V_k(s_a')\right].
$$

If the recalled game is adversarial, replace the backup at an opponent node by the corresponding minimum (or the minimax backup). Substituting the actual source table into these equations is the required completion; the missing source details prevent a defensible numeric answer here.

## [PER23S-RL-OPT1]

### Problem

Recalled 2023 Spring optional RL question 1 (wording incomplete): What is DQN? What techniques do dueling, double, and similar variants add? The source recall gives only this conceptual prompt.

### Solution

**中文解题主线。**

DQN 用神经网络 $Q(s,a;\theta)$ 近似动作价值函数，使用 replay buffer 打破连续样本相关性，并用冻结的 target network $\theta^-$ 构造稳定 TD 目标。基本损失是

$$
y=r+\gamma\max_{a'}Q(s',a';\theta^-),\qquad
L(\theta)=\mathbb E[(y-Q(s,a;\theta))^2].
$$

Double DQN 用在线网络选择动作、目标网络评估该动作，减轻 max 带来的过估计；Dueling DQN 把 $Q$ 分解成状态价值 $V(s)$ 和动作优势 $A(s,a)$，让网络分别学习“状态好坏”和“动作差异”。常见增强还包括 prioritized replay、multi-step return、noisy exploration 和 distributional value，但它们是可选变体。

**补充推导与公式。**

Deep Q-Network (DQN) approximates the action-value function by a neural network $Q(s,a;\theta)$. It stores transitions in a replay buffer and minimizes a squared temporal-difference loss. With a target network having parameters $\theta^-$,

$$
y_t=r_t+\gamma\max_{a'}Q(s_{t+1},a';\theta^-),\qquad
L(\theta)=\mathbb E_{(s,a,r,s')\sim\mathcal D}
\left[(y_t-Q(s,a;\theta))^2\right].
$$

The target network is held fixed for several updates and periodically copied (or softly updated) from the online network; the behavior policy is often $\varepsilon$-greedy.

Double DQN uses the online network to select the next action but the target network to evaluate it:

$$
y_t^{\mathrm{Double}}=r_t+\gamma Q\left(s_{t+1},
\arg\max_{a'}Q(s_{t+1},a';\theta);\theta^-\right),
$$

which reduces the positive bias caused by maximizing noisy estimates. Dueling DQN uses two streams and combines them, for example, as

$$
Q(s,a)=V(s)+A(s,a)-\frac1{|\mathcal A|}\sum_{a'}A(s,a'),
$$

so that state value and relative action advantage are learned separately. Other variants add prioritized replay, multi-step targets, noisy networks, or distributional value estimates; each changes a particular source of data inefficiency or estimation error while retaining the DQN backbone.

## [PER23S-RL-OPT2]

### Problem

Recalled 2023 Spring optional RL question 2 (wording incomplete): What is DDPG? The source recall gives only this conceptual prompt.

### Solution

**中文解题主线。**

DDPG 是面向连续动作的 off-policy actor--critic 算法。actor $\mu_\theta(s)$ 输出确定性动作，critic $Q_\phi(s,a)$ 评估它；经验回放和两套 target 网络分别稳定样本和 bootstrap。critic 用

$$
y=r+\gamma Q_{\phi^-}(s',\mu_{\theta^-}(s'))
$$

拟合，actor 沿确定性策略梯度上升；target 参数用软更新 $\tau$ 插值。训练时给 actor 动作加噪声探索，执行和学习可以解耦。

**补充推导与公式。**

Deep Deterministic Policy Gradient (DDPG) is an off-policy actor--critic method for continuous actions. The actor is a deterministic policy $a=\mu_\theta(s)$ and the critic is $Q_\phi(s,a)$. With a replay buffer and target networks $(\theta^-,\phi^-)$, the critic target is

$$
y_t=r_t+\gamma Q_{\phi^-}\left(s_{t+1},\mu_{\theta^-}(s_{t+1})\right),
$$

and $\phi$ minimizes

$$
\frac1B\sum_{t=1}^B\left(Q_\phi(s_t,a_t)-y_t\right)^2.
$$

The actor is updated by the deterministic policy gradient

$$
\nabla_\theta J(\theta)\approx
\frac1B\sum_{t=1}^B
\left.\nabla_aQ_\phi(s_t,a)\right|_{a=\mu_\theta(s_t)}
\nabla_\theta\mu_\theta(s_t).
$$

Target networks are commonly softly updated,

$$
\phi^-\leftarrow\tau\phi+(1-\tau)\phi^-,\qquad
\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-.
$$

Because the deterministic actor itself does not explore, Gaussian or Ornstein--Uhlenbeck noise is added to behavior actions during training. DDPG is therefore an off-policy continuous-control analogue of a target-network/replay-buffer Q-learning system, with the usual sensitivity to critic error and hyperparameters.

## [PER23S-RL-OPT3]

### Problem

Recalled 2023 Spring optional RL question 3 (wording incomplete): What is MCN? The acronym is retained exactly as written in the recall; its expansion and intended topic are unavailable.

### Solution

**中文解题主线。**

现有回忆只保留了缩写 MCN，没有展开、定义、上下文或子问题。机器学习与强化学习中存在多个同名缩写，无法从这条记录唯一确定算法或模型；任何具体展开都会凭空补题。因此本题只能标记为待核验，待原卷或可靠讲义确认后再补答案。

**补充推导与公式。**

The source record contains only the acronym “MCN” and does not provide its expansion, definition, or surrounding context. Since the acronym is ambiguous, a specific algorithmic explanation would be conjectural. The problem therefore remains pending source verification; no unique formal answer can be derived from the preserved statement.

## [PER23S-RL-OPT4]

### Problem

Recalled 2023 Spring optional RL question 4 (wording incomplete): What is MBRL, and when is it generally useful? The source recall gives only this conceptual prompt and does not expand the acronym.

### Solution

**中文解题主线。**

在强化学习语境中，MBRL 通常指 model-based reinforcement learning，即先学习或已知环境模型 $\hat T(s'\mid s,a)$ 和 $\hat R(s,a)$，再利用模型做规划、策略评估或生成模拟轨迹。它适合真实环境交互昂贵、奖励/转移可由数据较好拟合、且规划成本可接受的场景；若模型偏差很大，长时规划会产生 model bias，纯 model-free 方法反而可能更稳健。原始回忆没有展开缩写，也没有给出具体小问，以下仅给出这一标准概念说明。

**补充推导与公式。**

The acronym is conventionally expanded as **model-based reinforcement learning** (MBRL). An MBRL agent learns, or is given, a transition model $\hat T(s'\mid s,a)$ and a reward model $\hat R(s,a)$, and uses them for planning, policy evaluation, or simulated rollouts. For example, a finite-horizon model-predictive-control step chooses

$$
a_t=\arg\max_{a_{t:t+H-1}}
\mathbb E_{\hat T}\left[\sum_{j=0}^{H-1}\gamma^j\hat R(s_{t+j},a_{t+j})\right].
$$

MBRL is useful when real interactions are expensive, the dynamics can be learned accurately enough, and computation for planning is available. Its main limitation is model bias: an inaccurate model can make long simulated rollouts confidently wrong. The preserved recall does not expand the acronym or specify a further subquestion, so no more source-specific answer can be justified.

## [PER23S-ML1]

### Problem

Recalled 2023 Spring ML question 1 (same as the 2022 Fall entropy question). (a) What is the entropy of a distribution $\{p(x_i)\}$? (b) If $M$ is the number of states, show that entropy is maximized by $p(x_i)=1/M$. Wording is from the recalled source.

### Solution

**中文解题主线。**

(a) **Entropy.** 离散分布的 Shannon 熵为 $H(p)=-\sum_{i=1}^M p_i\log p_i$。

(b) **Uniform maximum.** 在 $\sum_i p_i=1$、$p_i\ge0$ 约束下，用拉格朗日乘子求导即可得到所有 $p_i$ 相等；二阶导数为负，说明这是严格凹目标的唯一最大点。也可直接用 $D_{\mathrm{KL}}(p\|u)\ge0$，其中 $u_i=1/M$，得到 $H(p)\le\log M$。

**补充推导与公式。**

(a) **Entropy.** For a discrete distribution $p=(p_1,\ldots,p_M)$, the Shannon entropy is

$$
\boxed{H(p)=-\sum_{i=1}^M p_i\log p_i}.
$$

(b) **Uniform maximum.** To maximize it subject to $\sum_i p_i=1$, consider

$$
\mathcal L(p,\lambda)=-\sum_i p_i\log p_i+\lambda\left(\sum_i p_i-1\right).
$$

For an interior optimum,

$$
\frac{\partial\mathcal L}{\partial p_i}=-(\log p_i+1)+\lambda=0,
$$

so all $p_i$ are equal. The constraint gives $p_i=1/M$. Since $-p\log p$ is strictly concave on $(0,1)$, this stationary point is the unique maximum (up to zero-probability boundary degeneracies when $M=1$). Equivalently, with $u_i=1/M$,

$$
D_{\mathrm{KL}}(p\|u)=\sum_i p_i\log\frac{p_i}{1/M}
=-H(p)+\log M\ge0,
$$

which proves $H(p)\le\log M$ with equality exactly at the uniform distribution.

## [PER23S-ML2]

### Problem

Recalled 2023 Spring ML question 2: describe bagging.

### Solution

**中文解题主线。**

Bagging（bootstrap aggregation）从原训练集独立有放回抽样得到多份 bootstrap 样本，在每份样本上训练同一种高方差基学习器，再对分类投票、回归平均。若单模型预测为 $\hat f_b$，平均器为 $\bar f=B^{-1}\sum_b\hat f_b$；其方差含有协方差项，独立化和去相关会降低这部分。bagging 主要降低方差，偏差通常变化不大；随机森林是在 bagging 的基础上每次分裂再随机抽取特征以进一步降低树间相关性。

**补充推导与公式。**

Bagging (bootstrap aggregation) constructs $B$ bootstrap data sets by sampling the training set with replacement. A base learner is fitted independently on each bootstrap sample, producing $\hat f_1,\ldots,\hat f_B$. The ensemble prediction is

$$
\bar f(x)=\frac1B\sum_{b=1}^B\hat f_b(x)
$$

for regression and a majority vote for classification. If each predictor has variance $\sigma^2$ and pairwise covariance $\rho\sigma^2$, then

$$
\operatorname{Var}(\bar f)
=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2.
$$

Thus averaging reduces the independent component of variance; the gain is largest for unstable, high-variance learners and for ensembles whose members are weakly correlated. Bagging does not generally remove bias and can be assessed with out-of-bag observations. A random forest adds random feature subsampling at each tree split, reducing correlation further while retaining bootstrap aggregation.

## [PER23S-ML3]

### Problem

Recalled 2023 Spring ML question 3: (1) give a mathematical description of kernel regression; (2) prove, for the Laplace kernel, that the norm of a function in the induced reproducing-kernel Hilbert space has the stated sum representation. The recall does not preserve the exact final summation formula.

### Solution

**中文解题主线。**

(1) **Kernel-regression description.** “Kernel regression”可能指 Nadaraya--Watson 局部加权回归，也可能指带平方正则的 kernel ridge；回忆题没有进一步限定。先给出两种标准数学形式，避免把不同课程约定混在一起。Nadaraya--Watson 用核权重对响应做归一化加权平均；kernel ridge 由 representer theorem 写成训练核矩阵的线性系统。

(2) **Laplace-kernel RKHS norm.** 对任意正定核（包括 Laplace 核），有限样本展开 $f=\sum_i\alpha_i k(x_i,\cdot)$ 的 RKHS 范数恒为 $\alpha^T K\alpha$。原回忆没有保留 Laplace 核“指定的最终求和式”，因此不能声称某个更特殊的坐标展开就是原题答案。

**补充推导与公式。**

(1) **Kernel-regression description.** For a positive kernel $k$, the Nadaraya--Watson kernel regressor is

$$
\hat f_{\mathrm{NW}}(x)
=\frac{\sum_{i=1}^n k(x,x_i)y_i}{\sum_{i=1}^n k(x,x_i)},
$$

whenever the denominator is nonzero. A second standard meaning is kernel ridge regression:

$$
\min_{f\in\mathcal H_k}\sum_{i=1}^n(y_i-f(x_i))^2+\lambda\|f\|_{\mathcal H_k}^2.
$$

The representer theorem gives $f(\cdot)=\sum_{i=1}^n\alpha_i k(x_i,\cdot)$. With Gram matrix $K_{ij}=k(x_i,x_j)$,

$$
\boxed{\alpha=(K+\lambda I)^{-1}y},\qquad
\hat f(x)=k_x^T(K+\lambda I)^{-1}y,
$$

up to the chosen scaling of the loss and regularizer.

(2) **Laplace-kernel RKHS norm.** For the Laplace kernel, for example $k(x,z)=\exp(-\|x-z\|_1/\sigma)$, let $K$ be its Gram matrix. The RKHS reproducing property gives, for every finite expansion $f=\sum_i\alpha_i k(x_i,\cdot)$,

$$
\|f\|_{\mathcal H_k}^2
=\sum_{i,j}\alpha_i\alpha_j k(x_i,x_j)
=\alpha^T K\alpha.
$$

Indeed, expand the inner product bilinearly and use
$\langle k(x_i,\cdot),k(x_j,\cdot)\rangle_{\mathcal H_k}=k(x_i,x_j)$. The preserved recall does not contain the exact final Laplace-specific summation requested in the original paper, so this universally valid finite-sample Gram representation is the strongest non-conjectural statement available.

## [PER23S-ML4]

### Problem

Recalled 2023 Spring ML question 4: describe AdaBoost and give application scenarios.

### Solution

**中文解题主线。**

AdaBoost 从均匀样本权重开始，每轮训练一个弱分类器 $h_t\in\{-1,1\}$，根据当前加权错误率 $\epsilon_t$ 计算其系数，再提高误分样本的权重。最终分类器是加法模型的符号。它适用于弱分类器略好于随机、特征可用于分类且希望降低偏差的任务，如文本/垃圾邮件、表格数据和人脸检测；对强噪声和异常点会不断提高其权重，容易过拟合。

**补充推导与公式。**

For labels $y_i\in\{-1,1\}$, AdaBoost initializes $D_1(i)=1/n$. At round $t$, train a weak learner $h_t$ using $D_t$ and compute

$$
\epsilon_t=\sum_iD_t(i)\mathbf 1\{h_t(x_i)\ne y_i\}.
$$

Choose

$$
\alpha_t=\frac12\log\frac{1-\epsilon_t}{\epsilon_t},
$$

and update

$$
D_{t+1}(i)=\frac{D_t(i)\exp[-\alpha_ty_ih_t(x_i)]}{Z_t}.
$$

The final additive classifier is

$$
F_T(x)=\sum_{t=1}^T\alpha_th_t(x),\qquad H(x)=\operatorname{sign}F_T(x).
$$

Correctly classified samples receive a factor $e^{-\alpha_t}$ and misclassified samples a factor $e^{\alpha_t}$, so later learners focus on hard examples. AdaBoost is useful for binary or multiclass classification on text, tabular, and detection features when weak learners have error below $1/2$. It can be sensitive to mislabeled or extreme observations because their weights may grow repeatedly; shrinkage, early stopping, or robust losses can mitigate this issue.

## [AI22F-1]

### Problem

(12 points) Short questions. (a) In a single-goal graph search problem, Uniform Cost Search uses hypothetical edge costs $d_{ij}$ instead of actual costs $c_{ij}$. Give $d_{ij}$ that makes it equivalent to Greedy Search and to A* Search, using a consistent heuristic $h$. (b) For the Bayesian network in Figure 1, write the Markov blanket of $X_3$, and check: (1) the blanket is exactly the parents and children; (2) conditioning on the blanket makes all remaining variables redundant for inferring the node. (c) For the Boltzmann policy $\pi(a\mid s)\propto e^{Q(s,a)/T}$, explain how temperature affects exploration and whether it should increase or decrease during training. For the supplied Cross-Entropy Method pseudocode, decide whether it is closed-loop planning and whether it is optimal in stochastic environments when the iteration count is large.

### Solution

**中文解题主线。**

**(a)(i), Greedy reweighting.** 取 $d_{ij}=h(j)-h(i)$，一条从起点 $s$ 到节点 $n$ 的路径的 UCS 累计假想代价望远镜相消为 $h(n)-h(s)$。对固定起点，减去的 $h(s)$ 是常数，所以优先级顺序与 Greedy 的 $h(n)$ 完全相同；在 single-goal 问题中，到同一目标的整条路径还只差同一个终点常数。易错点是该 $d_{ij}$ 可能为负，故这是“扩展顺序/返回路径等价”的重加权解释；若把 UCS 定义限制为非负边代价，就必须显式保留这个 caveat。

**(a)(ii), A* reweighting.** 取 $d_{ij}=c_{ij}+h(j)-h(i)$，路径累计值为 $g(n)+h(n)-h(s)=f(n)-h(s)$，因此 UCS 的最小累计代价顺序就是 A* 的最小 $f$ 顺序。启发式一致性 $h(i)\le c_{ij}+h(j)$ 正好保证 $d_{ij}\ge0$，所以这一项是真正满足非负边代价 UCS 假设的等价变换。不能只写 $d=c$ 或漏掉势函数差分；那样得到的是 UCS 而不是 A*。

**(b)(i), Markov blanket.** 从图逐条找边：$\operatorname{pa}(X_3)=\{X_2\}$，$\operatorname{ch}(X_3)=\{X_4\}$，而 $X_4$ 的另一位父节点是 $X_7$。因此还要加入共同子节点的 co-parent，得到 $\operatorname{MB}(X_3)=\{X_2,X_4,X_7\}$。只列父节点和子节点会漏掉 $X_7$，这是最常见的判断错误。

**(b)(ii).1, 判断：False。** 一般 Bayesian network 的 blanket 是 parents、children 以及 children 的其他 parents；只有当每个 child 没有 co-parent 时才恰好等于 parents 加 children。本图中 $X_7\to X_4\leftarrow X_3$ 是直接反例。

**(b)(ii).2, 判断：True。** Markov blanket 的定义就是 $X_3\perp\!\!\!\perp S\mathbin{\char"2216}\operatorname{MB}(X_3)\mid\operatorname{MB}(X_3)$，所以给定 $\{X_2,X_4,X_7\}$ 后，$X_1,X_5,X_6$ 对推断 $X_3$ 不再提供额外条件信息。这里的“redundant”是条件独立意义，不是说这些变量在未观测 blanket 时永远没有统计作用。

**(c)(i), Boltzmann temperature.** 对 $T>0$，除以 $T$ 放大或缩小 Q 值差异：$T\to0^+$ 时概率集中到最大 Q 的动作（近似 greedy），$T\to\infty$ 时各动作趋于均匀（高探索）。若 Q 值逐渐可靠，训练早期用较大 $T$ 探索，后期逐渐降低 $T$ 才能利用；若 Q 的尺度也在变化，实际应退火相对尺度而非机械按时间下降。

**(c)(ii).1, CEM 是否 closed-loop：No。** `sample_sequence` 一次产生整个时域的动作序列，`value_function` 对完整序列给分，`fit` 只据精英序列更新参数；执行过程中没有读取新状态并重新采样后缀。因此这是 open-loop sequence optimization。只有在每一步执行首动作、观察状态、再重新运行 CEM 的 MPC 版本才是 closed-loop。

**(c)(ii).2, stochastic optimality：No general guarantee。** 迭代次数 $T$ 很大只表示反复更新采样分布，不保证有限样本数 $N$ 覆盖全局最优序列，也不保证参数化分布能表达最优策略；随机环境下单次 rollout 的 value 还有 Monte Carlo 噪声，精英筛选可能锁定次优模式。若另加无限样本、精确期望评估、可表达的全体序列分布等理想条件，才能讨论渐近最优，题面并未给出这些条件。

**补充推导与公式。**

**(a)(i).** For Greedy Search, choose
$$
\boxed{d_{ij}=h(j)-h(i)}.
$$
Along a path from start $s$ to node $n$, the accumulated cost telescopes to $h(n)-h(s)$, so UCS ranks nodes exactly as Greedy Search ranks them.

This is an ordering equivalence. The reweighted edge can be negative for an arbitrary consistent heuristic, so if UCS is required to have nonnegative edge costs this construction should be understood as a potential reweighting that reproduces the priority order, not as an ordinary nonnegative-cost implementation.

**(a)(ii).** For A*, choose
$$
\boxed{d_{ij}=c_{ij}+h(j)-h(i)}.
$$
The accumulated value is $g(n)+h(n)-h(s)$, which has the same ordering as $f(n)=g(n)+h(n)$. Consistency gives $h(i)\le c_{ij}+h(j)$, hence these A*-reweighted edge costs are nonnegative. The Greedy reweighting need not be nonnegative for an arbitrary consistent heuristic; its statement is an ordering equivalence unless negative hypothetical edges are disallowed.

**(b)(i).** From the displayed Bayesian network,
$$
\operatorname{pa}(X_3)=\{X_2\},\qquad \operatorname{ch}(X_3)=\{X_4\},
$$
and the other parent of its child is $X_7$. Therefore
$$
\boxed{\operatorname{MB}(X_3)=\{X_2,X_4,X_7\}}.
$$

**(b)(ii).1. False.** A blanket is not generally only parents and children: co-parents of a child must also be included. Here $X_7$ is the other parent of $X_4$, so omitting it would violate the blanket definition.

**(b)(ii).2. True.** By the Bayesian-network Markov blanket property,
$$
X_3\perp\!\!\!\perp\{X_1,X_5,X_6\}\mid\{X_2,X_4,X_7\}.
$$
Thus the remaining variables are conditionally redundant for inferring $X_3$ once the full blanket is known.

**(c)(i).** For
$$
\pi(a\mid s)=\frac{\exp(Q(s,a)/T)}{\sum_{a'}\exp(Q(s,a')/T)},
$$
$T\to0^+$ approaches greedy selection, whereas $T\to\infty$ approaches a uniform policy. A typical training schedule therefore starts with a larger temperature for exploration and decreases it as the Q estimates improve.

**(c)(ii).1.** The supplied CEM samples a complete action sequence, scores that sequence, and fits a new distribution to the elite sequences. It never conditions a later action on an intermediate observation, so it is **open-loop**, not closed-loop planning.

**(c)(ii).2.** The claim of stochastic optimality is **false in general**. Large iteration count alone does not remove finite-sample rollout noise, restricted parameterization, or local concentration of the elite distribution; CEM is an approximate optimizer. A global-optimality statement would require extra idealizations such as exact expected-return evaluation and a distribution family with support over every optimal sequence.

## [AI22F-2]

### Problem

(21 points) Parallel A* Search. The source tree has nodes and f-values $A|0$; $B|1,C|8,D|2$; $E|7,F|10,H|6,I|9,J|5$; $K|4$; and goal $G|3$. (i) Complete the expansion-order table for one worker. (ii) Complete the tables for two and three workers. (iii) The master dispatches nonblocking `Worker-Expand` calls to a shared fringe and waits for idle workers. For each of the four supplied `Should-Return` implementations, state whether the resulting algorithm is complete and whether it is optimal under a finite state space and consistent heuristic, with justification.

### Solution

**中文解题主线。**

**(i) One worker.** 每次从 fringe 取最小 $f$：扩展 $A$ 后 fringe 为 $B|1,C|8,D|2$，所以接着是 $B,D$；随后 $D$ 产生 $I|9,J|5$，先扩展 $J$；$B$ 的 $H|6$ 再产生 $K|4$，于是顺序为 $A,B,D,J,H,K,G$。目标 $G|3$ 被弹出后立即终止，后续表格单元应留空。

**(ii) Worker batches.** 这里采用题目预填表隐含的同步批次：一批同时取当前 fringe 中至多 $w$ 个最小 $f$ 节点，等该批全部完成并写回子节点后才形成下一批。两 worker 为 $A;(B,D);(J,H);(K,E);G$；三 worker 为 $A;(B,C,D);(J,H,E);(K,I,F);G$。因为源码调用是 nonblocking 且没有给出每个 worker 的完成时间，若要求逐事件的异步顺序，答案会随调度改变；批次内不应强行排列先后。

**(iii) General termination invariant.** 一致启发式使沿每条边的 $f=g+h$ 不下降，且目标的 $h=0$，故在所有并发扩展结果都写回后，只有当目标的 $f$ 不大于当前 fringe 的最小 $f$ 时才能安全返回。有限状态空间和 closed 集保证不会无限地产生新状态；若 fringe 为空且所有 worker 都 idle，则确实没有尚未写回的后继，可以报告 failure。

**Implementation I: `return true`.** 结论是 complete，但不 optimal。它不丢弃任何已发现的目标，所以只要存在可达目标，有限搜索最终会返回某个目标；但其他 worker 可能正在扩展较小 $f$ 的节点，随后插入更便宜的目标。I 在这些插入发生前立即返回当前目标，因此可返回次优路径。易错点是把“第一个发现的目标”误当成一致 A* 的“第一个安全目标”。

**Implementation II: `return ALL-IDLE(workers)`.** 结论是 neither complete nor optimal。若取出目标时仍有 busy worker，函数返回 false；主循环随后把该目标加入 closed 并派发空的目标扩展，却没有把它放回 fringe，唯一目标可能因此被永久丢弃，导致 failure。即使另一个 worker 后来找到目标，已丢掉的较优目标也可能使算法返回更差目标，所以不能保证 optimality。

**Implementation III: reinsert then `ALL-IDLE`.** 结论是 complete and optimal（按题目所需的线程同步语义）。目标先插回共享 fringe；只要仍有 busy worker 就不返回，目标会在之后重新按 fringe 优先级取出。所有 worker idle 后不再有隐藏的插入，且该目标在上次取出时已是当时最小 $f$，因此在一致性条件下可安全终止；若有更小的节点在等待，下一轮会先取该节点。关键是“reinsert”避免了 II 的目标丢失。

**Implementation IV: wait, reinsert, compare.** 结论是 complete and optimal。它先等待所有 worker idle，确保所有并发生成的节点已在 fringe 中，再插入候选目标并检查 $f(\text{goal})=f(\operatorname{front}(\text{fringe}))$。等式成立时，候选目标与最小 frontier 节点并列；一致启发式下并列节点也只能导向同样的最优代价。若不成立则保留目标、继续搜索，既不丢解也不提前返回。

**补充推导与公式。**

**(i) One worker.** The one-worker expansion order is
$$
\boxed{A,B,D,J,H,K,G},
$$
with the table blank after $G$ is selected. For example, after expanding $A$ the fringe is $B|1,C|8,D|2$, so $B$ and then $D$ are selected; after $D$ and $B$ have generated their children, $J|5$ precedes $H|6$, and $H$ generates $K|4$ before $G|3$ is selected.

**(ii) Parallel tables.** Interpret each prefilled row as a synchronous batch: dispatch up to the worker count of smallest-$f$ fringe nodes, wait for those expansions to finish, insert all children, and then form the next batch. With two workers, the batches are
$$
\boxed{A\ ;\ (B,D)\ ;\ (J,H)\ ;\ (K,E)\ ;\ G},
$$
and with three workers they are
$$
\boxed{A\ ;\ (B,C,D)\ ;\ (J,H,E)\ ;\ (K,I,F)\ ;\ G}.
$$
After expanding $J,H$, the two smallest fringe nodes are $K|4$ and $E|7$. After expanding $J,H,E$, the three smallest are $K|4$, $I|9$, and $F|10$. Since the original calls are nonblocking and worker durations are unspecified, a literal event-by-event order is schedule-dependent; the displayed batches are the deterministic information supported by the source table.

**(iii) `Should-Return` classifications.** The classifications are:

$$
\begin{array}{c|cc}
\text{implementation}&\text{complete}&\text{optimal}\\\hline
\mathrm{I}&\text{yes}&\text{no}\\
\mathrm{II}&\text{no}&\text{no}\\
\mathrm{III}&\text{yes}&\text{yes}\\
\mathrm{IV}&\text{yes}&\text{yes}
\end{array}
$$

I is complete because it returns any discovered goal, but it is not optimal: a busy worker can still insert a cheaper goal. II is neither complete nor optimal because a candidate goal removed while another worker is busy is discarded when `Should-Return` is false. III is complete and optimal under the intended synchronized shared-fringe semantics: it reinserts the candidate, so it cannot be lost, and it waits for an all-idle point before returning. IV is complete and optimal: after waiting for all workers it reinserts the candidate and returns only when its $f$ equals the current minimum fringe $f$, which is the consistent-A* termination test. If the equality fails, the candidate remains available and search continues.

## [AI22F-4]

### Problem

(20 points) MDP Blackjack. States are $0,1,\ldots,8$ and `Done`; the player starts at state 2, may Stop or Roll, and Stop is forced at 0, 1, and 8. Stop from state $s$ gives reward $s$. Roll costs 2 dollars: a die outcome 1--4 has probability $1/8$ each and 5--6 has probability $1/4$ each; it transitions to $s+o-2$ when this is at most 8 and otherwise busts with zero reward. (i) Evaluate the supplied initial policy $\pi_0(2..7)=({\rm Roll,Stop,Roll,Stop,Stop,Stop})$ with $\gamma=1$, give the optimal policy, and justify policy iteration. (ii) The initial Q-table is
$$
\begin{array}{c|rrrrrr}
a\mathbin{\char"2216}s&2&3&4&5&6&7\\\hline
\mathrm{Roll}&0&0&5&3&4&2\\
\mathrm{Stop}&2&3&4&5&6&7
\end{array}
$$
Process the trajectory $(2,\mathrm{Roll},4,0),(4,\mathrm{Roll},7,0),(7,\mathrm{Stop},\mathrm{Done},7)$ with one Q-learning pass, $\alpha=0.5,\gamma=1$. (iii) For $Q_w(s,a)=w_0+w_1s+w_2a$, derive the gradient of the stated stop-gradient TD loss and update rule; decide whether this parameterization can express the optimal policy.

### Solution

**中文解题主线。**

(i) **Policy evaluation and improvement.** 按原始题面，$2$ 美元的 Roll 成本已经编码在转移状态 $s+o-2$ 中；Roll 本身没有另加即时奖励，bust 转入 Done 且奖励为 $0$，Stop 才把当前状态金额作为奖励。因此不能再额外扣一个 $-2$。停止状态的值为 $V(1)=1,V(3)=3,V(5)=5,V(6)=6,V(7)=7,V(8)=8$。保留 state-4 和 state-2 的 self-loop，Bellman 方程为
$$
V^{\pi_0}(4)=\frac{V(3)+V(4)+V(5)+V(6)}8+\frac{V(7)+V(8)}4,
\qquad
V^{\pi_0}(2)=\frac{V(1)+V(2)+V(3)+V(4)}8+\frac{V(5)+V(6)}4.
$$
所以 $V^{\pi_0}(4)=44/7$，且
$$
\frac78V^{\pi_0}(2)=\frac{26+V^{\pi_0}(4)}8,
\qquad
V^{\pi_0}(2)=\frac{26+44/7}{7}=\frac{226}{49}.
$$
用这些值比较初始策略下各动作：
$$
\begin{array}{c|rrrrrr}
s&2&3&4&5&6&7\\\hline
Q_{\pi_0}(s,\mathrm{Roll})&226/49&275/49&44/7&141/28&13/4&21/8\\
Q_{\pi_0}(s,\mathrm{Stop})&2&3&4&5&6&7
\end{array}
$$
特别地，self-loop 被保留时
$$
Q_{\pi_0}(2,\mathrm{Roll})=\frac{1+V^{\pi_0}(2)+3+V^{\pi_0}(4)}8+\frac{5+6}4=\frac{226}{49},
$$
$$
Q_{\pi_0}(3,\mathrm{Roll})=\frac{V^{\pi_0}(2)+3+V^{\pi_0}(4)+5}8+\frac{6+7}4=\frac{275}{49}.
$$
另外，$Q_{\pi_0}(5,\mathrm{Roll})=(V^{\pi_0}(4)+5+6+7+2\cdot8)/8=141/28>5$，所以 state 5 的首次改进应选 Roll。Roll 在 2、3、4、5 都优于 Stop，6、7 则 Stop 更好；后面的最优策略/值向量也只适用于这一 source-literal convention。

若另行把 Roll 解释为在上述状态转移之外再支付即时奖励 $-2$，则每个 Roll backup 应改为 $-2+\mathbb E[V(S')]$；同一初始 policy 下会得到 $V^{\pi_0}(4)=4$、$V^{\pi_0}(2)=2$，这是另一模型。原题明确把负 $2$ 写进 $s+o-2$ 的价格转移，因此下文采用前述 source-literal convention。

(ii) **One-pass Q-learning.** 一次 Q-learning pass 按轨迹顺序使用当前表的 bootstrap 值：第一次更新 $Q(2,\mathrm{Roll})=2.5$，第二次更新 $Q(4,\mathrm{Roll})=6$，终止转移使 $Q(7,\mathrm{Stop})$ 保持 7，其余条目不变。

(iii) **Linear Q parameterization.** 令 $\phi(s,a)=(1,s,a)^T$，TD target 为 $y=\operatorname{sg}(r+\gamma\max_{a'}Q_w(s',a'))$。停止梯度只作用于 target，所以 $\nabla_wL=(Q_w(s,a)-y)\phi(s,a)$，更新为 $w\leftarrow w+\alpha(y-Q_w(s,a))\phi(s,a)$。由于 Roll 和 Stop 的特征差只有 $a$ 一项，$Q_w(s,\mathrm{Roll})-Q_w(s,\mathrm{Stop})=w_2$ 与 $s$ 无关；该模型只能在所有状态都偏好同一动作（或处处并列），不能表达 2--5 Roll、6--7 Stop 的最优策略。

**补充推导与公式。**

 (i) **Policy evaluation and improvement.** The source encodes the two-dollar Roll cost in the next-state rule $s+o-2$: Roll has no additional immediate reward, while Stop at state $s$ pays $s$ and a bust goes to `Done` with reward $0$. Thus the forced/stop values are $V(1)=1$, $V(3)=3$, $V(5)=5$, $V(6)=6$, $V(7)=7$, and $V(8)=8$. Keeping the state-4 and state-2 self-loops, the Bellman equations are
$$
V^{\pi_0}(4)=\tfrac18V(3)+\tfrac18V(4)+\tfrac18V(5)+\tfrac18V(6)+\tfrac14V(7)+\tfrac14V(8),
$$
and
$$
V^{\pi_0}(2)=\tfrac18V(1)+\tfrac18V(2)+\tfrac18V(3)+\tfrac18V(4)+\tfrac14V(5)+\tfrac14V(6).
$$
They yield
$$
V^{\pi_0}(4)=\frac{44}{7},\qquad V^{\pi_0}(2)=\frac{226}{49},
$$
with $V^{\pi_0}(0)=0$. In particular,
$$
\frac78V^{\pi_0}(2)=\frac{26+V^{\pi_0}(4)}8,
\qquad
V^{\pi_0}(2)=\frac{26+44/7}{7}=\frac{226}{49},
$$
so the self-loop is not dropped. In particular,
$$
\frac78V^{\pi_0}(2)=\frac{26+V^{\pi_0}(4)}8,
\qquad
V^{\pi_0}(2)=\frac{26+44/7}{7}=\frac{226}{49},
$$
so the self-loop is not dropped. In particular,
$$
Q_{\pi_0}(2,R)=\frac{1+V^{\pi_0}(2)+3+V^{\pi_0}(4)}8+\frac{5+6}4=\frac{226}{49},
$$
and
$$
Q_{\pi_0}(3,R)=\frac{V^{\pi_0}(2)+3+V^{\pi_0}(4)+5}8+\frac{6+7}4=\frac{275}{49}.
$$
For the first improvement step, the action values under $\pi_0$ are
$$
\begin{array}{c|rrrrrr}
s&2&3&4&5&6&7\\\hline
Q_{\pi_0}(s,R)&226/49&275/49&44/7&141/28&13/4&21/8\\
Q_{\pi_0}(s,S)&2&3&4&5&6&7
\end{array}.
$$
In particular,
$$
Q_{\pi_0}(5,R)=\frac{V^{\pi_0}(4)+5+6+7+2\cdot8}{8}
=\frac{141}{28}>5=Q_{\pi_0}(5,S),
$$
so Roll is strictly better at state 5, not tied with Stop. Under this convention, the stable policy is
$$
\boxed{\pi^*(2)=\pi^*(3)=\pi^*(4)=\pi^*(5)=\mathrm{Roll},\qquad
\pi^*(6)=\pi^*(7)=\mathrm{Stop}.}
$$
Its values on states $2$--$5$ are
$$
\left(V^*(2),V^*(3),V^*(4),V^*(5)\right)
=\frac1{2239}(11550,13759,15114,11435),
$$
and the other stop values are as above. At each state the selected action attains the Bellman maximum under this source-literal convention. If a separate immediate $-2$ reward is added on top of the state transition $s+o-2$, the corresponding initial-policy values become $V^{\pi_0}(4)=4$ and $V^{\pi_0}(2)=2$; that is a different model and must not be mixed with the table above.

(ii) **One-pass Q-learning.** For the supplied Q-table, the sequential updates are
$$
\begin{aligned}
Q(2,R)&\leftarrow0+\tfrac12(\max\{Q(4,R),Q(4,S)\}-0)=2.5,\\
Q(4,R)&\leftarrow5+\tfrac12(\max\{Q(7,R),Q(7,S)\}-5)=6,\\
Q(7,S)&\leftarrow7+\tfrac12(7-7)=7.
\end{aligned}
$$
Thus the final table is
$$
\begin{array}{c|rrrrrr}
 &2&3&4&5&6&7\\\hline
R&2.5&0&6&3&4&2\\
S&2&3&4&5&6&7
\end{array}.
$$

 (iii) **Linear Q parameterization.** For $L(w)=\frac12[Q_w(s,a)-\operatorname{sg}(y)]^2$ with
$$
y=r+\gamma\max_{a'}Q_w(s',a'),\qquad \phi(s,a)=(1,s,a)^T,
$$
the gradient and update are
$$
\boxed{\nabla_wL=(Q_w(s,a)-y)\phi(s,a)},\qquad
\boxed{w_{new}=w-\alpha\nabla_wL
=w+\alpha(y-Q_w(s,a))\phi(s,a)}.
$$
Since $Q_w(s,R)-Q_w(s,S)=w_2$ is independent of $s$, this linear parameterization cannot realize a policy that switches from Roll at states $2$--$5$ to Stop at states $6$--$7$.

## [AI24F-1.1]

### Problem

(8 points) Consider alpha-beta search on the adversarial game tree in the source. The max player moves first. If the node variable $x=11$, what is the minimax value of the root? When is branch $l$ pruned? Write the answers directly.

### Solution

**中文解题主线。**

当前题单只保留了文字，原题所说的 adversarial game tree、叶节点数值和变量 $x$ 的位置均未被转录，现有来源文本也没有这张图。因此无法可靠计算 root 的 minimax 数值，也无法确定 branch $l$ 何时触发 $\alpha\ge\beta$ 或 $\beta\le\alpha$ 的剪枝。一般规则是：MAX 节点维护 $\alpha$，MIN 节点维护 $\beta$；遍历子节点后更新界，若当前节点的 $\alpha\ge\beta$（在 MIN 节点）或 $\beta\le\alpha$（在 MAX 节点），其余兄弟分支可剪掉。必须恢复原图后才能代入 $x=11$。

**补充推导与公式。**

The game tree referred to in the statement is not included in the preserved problem text, and the available source transcription does not specify the leaf values, the location of $x$, or the branch labeled $l$. Therefore a numerical minimax value and a source-specific pruning threshold cannot be determined without inventing the missing tree.

The applicable alpha--beta rule is the following. A MAX node updates

$$
\alpha\leftarrow\max(\alpha,\text{child value}),
$$

and a MIN node updates

$$
\beta\leftarrow\min(\beta,\text{child value}).
$$

At a MIN node, prune the remaining children when $\beta\le\alpha$; at a MAX node, prune them when $\alpha\ge\beta$. Once the original tree and its leaf values are supplied, evaluate children in the stated order, substitute $x=11$, and apply these inequalities to determine the root value and whether branch $l$ is pruned.

## [AI24F-1.2]

### Problem

(12 points) A* tree search has a limited fringe of size $M$. The priority is $g+h$, and larger nodes are discarded. Costs are positive, $h$ is admissible, and $h^*$ is the true cost to the nearest goal. (a) If $h=h^*$, find the least $M$ needed for an optimal path. (b) Given $\min_{u\ne v}|(g(u)+h(u))-(g(v)+h(v))|=\varepsilon>0$ and start $s$, determine whether each claim preserves optimality; prove or give a counterexample: (1) $M=\lceil h(s)/\varepsilon\rceil$; (2) $M=\lceil h^*(s)/\varepsilon\rceil$; (3) $h(n)\ge h^*(n)-d$, $M=\lfloor d/\varepsilon\rfloor+1$.

### Solution

**中文解题主线。**

记 $C^*=h^*(s)$ 为起点到任一目标的最优代价，并明确采用搜索题中通常的 $0\le h(n)\le h^*(n)$ 约定。令 $f(n)=g(n)+h(n)$；容量限制只会删除较大 $f$ 的 fringe 节点，所以证明的核心是上界“排在一条最优路径 frontier 之前的节点数”。

**(a) 结论：$M=1$。** 若 $h=h^*$，则 $f(n)=g(n)+h^*(n)$ 是经过节点 $n$ 的最便宜完整解代价。沿任意路径扩展一个子节点不会降低这个“最佳完成代价”，而最优路径上的每个 frontier 节点都有 $f=C^*$；任何只能导向更差目标的节点都有 $f>C^*$。因此保留一个当前最小节点就足够；若出现相同 $f=C^*$ 的并列，任取其一仍能完成一条最优路径。$M=0$ 没有可扩展节点，所以最小正容量确为 $1$。

**(b1) 结论：False。** $h(s)$ 可能远小于 $C^*$，所以用 $h(s)$ 计算的容量没有反映最优解的总长度。取 $\varepsilon=1$、$h(s)=1$，令 $s\to a$ 代价为 $1$、$s\to b$ 代价为 $2$，$h(a)=h(b)=1$；让 $a$ 再以 $99$ 到代价 $100$ 的目标，$b$ 以 $2$ 到代价 $4$ 的目标。相关优先级为 $f(s)=1,f(a)=2,f(b)=3,f(g_a)=100,f(g_b)=4$，满足 admissibility 和间隔条件。此时 $M=\lceil1/1\rceil=1$，扩展 $s$ 后保留 $a$、丢弃 $b$，最终只能返回代价 $100$，故不保最优。

**(b2) 结论：True（在上述非负 admissible 前提下）。** 在最优目标尚未弹出时，取一条最优路径上第一个尚未扩展的节点 $n^*$；admissibility 给出 $f(n^*)\le C^*$。根节点和 $n^*$ 都是 $[0,C^*]$ 内的已知、相异的优先级锚点；任何会排在 $n^*$ 前面的 fringe 节点也在该区间内，并且所有不同优先级至少相差 $\varepsilon$。长度为 $C^*$ 的区间最多容纳 $\lfloor C^*/\varepsilon\rfloor+1$ 个这样的值，扣除根节点和保留 $n^*$ 后，严格小于 $f(n^*)$ 的节点至多为 $\lceil C^*/\varepsilon\rceil-1$。故容量 $M=\lceil h^*(s)/\varepsilon\rceil$ 至少保留一个最优路径 frontier；反复应用即可到达一个最优目标。若允许负启发式，根锚点不再落在 $[0,C^*]$，该计数保证需要额外下界，不能无条件照搬。

**(b3) 结论：True，但需排除无有限完成的 dead-end（或为其另给界）。** 假设每个可能竞争的 fringe 节点都有有限 $h^*(n)$。由 $h(n)\ge h^*(n)-d$ 和任何经过 $n$ 的完整解代价至少为 $C^*$，有 $f(n)\ge C^*-d$；而最优路径 frontier $n^*$ 满足 $f(n^*)\le C^*$，同时也不低于 $C^*-d$。因此所有可能排在 $n^*$ 前面的值位于宽度为 $d$ 的区间 $[C^*-d,C^*]$，加上锚点 $n^*$ 后，$\varepsilon$-分离计数至多允许 $\lfloor d/\varepsilon\rfloor$ 个更小节点。容量 $M=\lfloor d/\varepsilon\rfloor+1$ 会保留 $n^*$，从而保持最优性；$d=0$ 时退化为 (a) 的 $M=1$。若 dead-end 使 $h^*(n)=\infty$ 且题面不规定如何处理，有限下界 $C^*-d$ 不适用，不能把该结论扩展到这种未说明情形。

**补充推导与公式。**

Let $C^*=h^*(s)$ be the optimal solution cost, and use the standard convention $0\le h(n)\le h^*(n)$. Write $f(n)=g(n)+h(n)$.

**(a) $M=1$.** If $h=h^*$, then $f(n)=g(n)+h^*(n)$ is the cost of the cheapest solution constrained to pass through $n$. It is nondecreasing along a path, every frontier node on an optimal path has priority $C^*$, and a node whose best completion is suboptimal has priority greater than $C^*$. Keeping only the smallest frontier node therefore preserves an optimal path; arbitrary tie-breaking is safe because a tie at $C^*$ also has an optimal completion. Since $M=0$ cannot expand the start node, the least positive capacity is

$$
\boxed{M=1}.
$$

Ties may be broken arbitrarily because a tied node also has an optimal completion.

**(b1) False.** Take $\varepsilon=1$, $h(s)=1$, and hence $M=\lceil h(s)/\varepsilon\rceil=1$. Let $s$ have children $a,b$ with edge costs $1$ and $2$, respectively, and set $h(a)=h(b)=1$. Let $a$ lead to a goal with an additional cost $99$ (total cost $100$), while $b$ leads to a goal with an additional cost $2$ (total cost $4$). Then $f(s)=1$, $f(a)=2$, $f(b)=3$, $f(g_a)=100$, and $f(g_b)=4$. All displayed heuristics are admissible and the priorities are separated by at least $1$. Capacity one discards $b$ after expanding $s$, so the algorithm returns cost $100$ although the optimum costs $4$.

**(b2) True under the stated convention.** Before the optimal goal is popped, let $n^*$ be the first unexpanded node on an optimal path. Admissibility gives $f(n^*)\le C^*$. The expanded root has $f(s)=h(s)\in[0,C^*]$, and $s$ and $n^*$ are distinct priority values. Every fringe node with priority below $f(n^*)$ lies in $[0,C^*)$; together with the two anchors, the pairwise-$\varepsilon$ gap bounds their number by at most $\lceil C^*/\varepsilon\rceil-1$. Thus a fringe capacity of $M=\lceil C^*/\varepsilon\rceil$ cannot discard every optimal-path frontier node. Repeating the argument until a goal is selected yields an optimal goal. Without a lower bound such as $h\ge0$, this interval count would need a different lower endpoint.

**(b3) True with admissibility under the finite-completion convention.** If every generated fringe node has a finite completion, then

$$
f(n)=g(n)+h(n)\ge g(n)+h^*(n)-d\ge C^*-d,
$$

where the last inequality uses that every complete solution through $n$ costs at least $C^*$. For the first unexpanded node $n^*$ on an optimal path, admissibility gives $f(n^*)\le C^*$ and the same lower bound gives $f(n^*)\ge C^*-d$. Hence all nodes that can precede $n^*$ lie in $[C^*-d,C^*]$. Counting $n^*$ itself as an $\varepsilon$-separated anchor leaves at most $\lfloor d/\varepsilon\rfloor$ lower-priority nodes, so a capacity of

$$
\boxed{\left\lfloor\frac d\varepsilon\right\rfloor+1}
$$

keeps $n^*$ and preserves optimality. If dead-end nodes with $h^*(n)=\infty$ are allowed, the displayed lower bound does not cover them, so the guarantee applies only after excluding such nodes or supplying a separate dead-end bound.

## [AI24F-2.1]

### Problem

(14 points) MDP conceptual questions. (a) Define first-order Markovian dynamics and full observability. (b) In the deterministic 3-by-3 grid world with walls at the four corners, rewards as shown below, and $\gamma=0.8$, perform two iterations of value iteration and write all values after each iteration.
$$
\begin{array}{|c|c|c|}\hline\text{wall}&-1&\text{wall}\\\hline0&0&0\\\hline\text{wall}&100&\text{wall}\\\hline\end{array}
$$
(c) In fewer than two sentences, state the benefit of a frozen target Q-network in DQN training.

### Solution

**中文解题主线。**

(a) 一阶 Markov dynamics 表示给定当前状态和动作后，下一状态分布与更早历史独立：$P(S_{t+1}\mid S_{0:t},A_{0:t})=P(S_{t+1}\mid S_t,A_t)$。完全可观测表示 agent 在每一步能观察到决定转移和奖励所需的真实 MDP 状态，而不是只能看到带噪声或部分信息的观测。

(b) 按题面把格子中的数字作为状态奖励，采用 $V_{k+1}(s)=R(s)+\gamma\max_{a}V_k(T(s,a))$，墙不参与更新，初始 $V_0=0$。第一轮只有底部中格得到 $100$，顶部中格为 $-1$；第二轮中间中格可走到底部中格，得到 $0.8\times100=80$。底部中格没有被题面标为 terminal，撞墙动作会在该格 self-loop，所以它的第二轮 backup 是 $100+0.8\times100=180$；其余非终止格仍为 $0$。如果课程另有把 $100$ 格视为 terminal 的约定，底部值才会保持 $100$；题面本身未指定这一点。若课程约定奖励在动作转移上发放，应另行给出 edge-reward 规则；这里采用上述 state-reward 版本。

(c) target Q-Net 固定若干步使 bootstrap 目标不随每次在线网络更新而同时漂移，降低反馈震荡并改善训练稳定性。

**补充推导与公式。**

(a) First-order Markovian dynamics means

$$
P(S_{t+1}\mid S_{0:t},A_{0:t})
=P(S_{t+1}\mid S_t,A_t).
$$

Thus the current state and action are sufficient statistics for predicting the next state; the earlier history contains no additional transition information. Full observability means that the agent observes the true underlying MDP state at each time, rather than only a partial or noisy observation.

(b) Use the state-reward Bellman backup

$$
V_{k+1}(s)=R(s)+\gamma\max_a V_k(T(s,a)),
\qquad V_0(s)=0.
$$

Walls are excluded from the value table. With the layout shown, the first iteration is

$$
\begin{array}{|c|c|c|}
\hline
\text{wall}&-1&\text{wall}\\
\hline
0&0&0\\
\hline
\text{wall}&100&\text{wall}\\
\hline
\end{array}
$$

and the second iteration is

$$
\begin{array}{|c|c|c|}
\hline
\text{wall}&-1&\text{wall}\\
\hline
0&80&0\\
\hline
\text{wall}&180&\text{wall}\\
\hline
\end{array}
$$

The center state can move to the bottom-middle state, giving $0.8\times100=80$. The bottom-middle state is not marked terminal: an action into a wall leaves the agent there, so its maximizing backup is $100+0.8\times100=180$. If the course instead declares that cell terminal, its second-round value would remain $100$; the source does not make that declaration. This uses the natural convention that the displayed number is the reward of the current state; a transition-reward convention would need an explicitly supplied reward-on-edge specification.

(c) A frozen target network keeps the bootstrap target fixed for several updates, reducing the moving-target feedback loop and making DQN optimization more stable.

## [AI24F-2.2]

### Problem

(15 points) Preference-based reinforcement learning. For trajectory pairs, use the Bradley-Terry model
$$
P(\tau_1\succ\tau_2)=\frac{e^{R(\tau_1)}}{e^{R(\tau_1)}+e^{R(\tau_2)}},\qquad R(\tau)=\sum_{(s_t,a_t)\sim\tau}\gamma^t r(s_t,a_t),
$$
with nonnegative rewards. (a) Prove transitivity when both pairwise probabilities exceed $0.5$, and prove $P(\tau_1\succ\tau_3)\le P(\tau_1\succ\tau_2)+P(\tau_2\succ\tau_3)$. (b) For concatenation $\tau_1\circ\tau_2$, compare it with $\tau_1,\tau_2,\tau_3$ when $\tau_1\succ\tau_2\succ\tau_3$. (c) In the deterministic grid-world instance where paired trajectories start at the same grid and end at distinct grids, Li Hua assigns only a terminal reward and uses Q-learning. For the four-state trajectory in the source, give the converged $Q(s_k,a_k)$ values in terms of terminal reward $r$ and discount $\gamma$. (d) Does this strategy always follow the preferred trajectory? Prove your answer; consider whether $Q(s_0,a_0)>R(\tau)$ can occur.

### Solution

**中文解题主线。**

**(a1) Bradley--Terry 的传递性。** 记 $R_i=R(\tau_i)$、$x_i=e^{R_i}>0$。由于
$$
P(\tau_i\succ\tau_j)>\frac12
\quad\Longleftrightarrow\quad
\frac{x_i}{x_i+x_j}>\frac12
\quad\Longleftrightarrow\quad x_i>x_j
\quad\Longleftrightarrow\quad R_i>R_j,
$$
两个前提给出 $R_1>R_2>R_3$，从而 $P(\tau_1\succ\tau_3)>1/2$。这里使用的是指数函数和分数的严格单调性，不需要假设三个偏好事件独立；非负 reward 也不是这一步传递性的必要条件。

**(a2) 概率和不等式。** 需要证明的是 Bradley--Terry 概率本身的代数不等式，而不是概率事件的 union bound。通分得到
$$
\begin{aligned}
&\frac{x_1}{x_1+x_2}+\frac{x_2}{x_2+x_3}-\frac{x_1}{x_1+x_3}\\
&=\frac{x_1^2x_2+x_1x_2x_3+x_1x_3^2+x_2^2x_3}
{(x_1+x_2)(x_1+x_3)(x_2+x_3)}\ge0.
\end{aligned}
$$
分母为正，分子每一项均非负，所以不等式对任意正的 $x_1,x_2,x_3$ 成立，不依赖 $R_1>R_2>R_3$ 或奖励非负。

**(b) Concatenation.** 假设各轨迹都有 $n+1$ 个 state-action 对，并令 $0\le\gamma\le1$。拼接后 $\tau_2$ 的第一项从指数 $0$ 移到指数 $n+1$，因此
$$
R(\tau_1\circ\tau_2)=R_1+\gamma^{n+1}R_2.
$$
由 $\tau_1\succ\tau_2\succ\tau_3$ 得 $R_1>R_2>R_3\ge0$。于是 $R(\tau_1\circ\tau_2)>R_2>R_3$，所以拼接轨迹严格偏好于 $\tau_2,\tau_3$；并且 $R(\tau_1\circ\tau_2)\ge R_1$，当 $\gamma>0$ 且 $R_2>0$ 时对 $\tau_1$ 也是严格偏好。若 $\gamma=0$ 或 $R_2=0$，与 $\tau_1$ 只能得到相等而非严格偏好；不能无条件写成“严格大于 $\tau_1$”。

**(c) Demonstrated-path Q values.** 只有最后一个 state-action 对得到终端奖励，且终止状态的后继最大 Q 取 $0$。在“沿这条固定轨迹传播、没有更高旁支动作”的解释下，Bellman backup 从末端向前逐次乘一个 $\gamma$：$Q(s_3,a_3)=r$，再向前得到 $\gamma r,\gamma^2r,\gamma^3r$。这些是示范动作沿该路径的回报；若 Q-learning 在状态上还看得到其他动作，严格的最优 $Q$ 还要对这些动作取最大值，不能仅凭轨迹标签断言所有动作都等于这四个数。

**(d) 结论：不一定。** 终端 reward 的排序只保证偏好轨迹的总回报排序，不保证每个中间 state 的贪心动作。为给出严格反例，以下取通常的严格折扣范围 $0<\gamma<1$。构造一个合法的确定性网格：原轨迹在 $s_1$ 选择 $a_1$，两步后到终端并得到 $r$，所以 $Q(s_1,a_1)=\gamma^2r$；另有动作 $a'$ 从 $s_1$ 一步到达一个未出现在偏好对中的终点，终端奖励为 $r'$，其中
$$
\gamma^2r<r'<r.
$$
则 $Q(s_1,a')=r'>Q(s_1,a_1)$，贪心策略会在 $s_1$ 偏离原轨迹。与此同时，前一动作还满足
$$
Q(s_0,a_0)\ge\gamma r'>\gamma^3r=R(\tau),
$$
这正说明 hint 中的现象可以发生：Q 值是从当前动作开始的最优折扣回报，可能利用旁支而超过原示范轨迹的回报。只有额外限制可行动作、覆盖所有旁支并施加行为克隆/逐步奖励等条件，才可能保证跟随偏好轨迹。
端点也不改变“不一定”的总判断：$\gamma=0$ 时可取 $0<r'<r$ 使 $s_1$ 偏离，但 $Q(s_0,a_0)=R(\tau)=0$；$\gamma=1$ 时可取 $r'>r$ 使其偏离，并有 $Q(s_0,a_0)\ge r'>R(\tau)=r$。

**补充推导与公式。**

**(a1) Transitivity.** Write $R_i=R(\tau_i)$ and $x_i=e^{R_i}>0$. Then
$$
P(\tau_i\succ\tau_j)>\tfrac12
\quad\Longleftrightarrow\quad x_i>x_j
\quad\Longleftrightarrow\quad R_i>R_j.
$$
Thus $P(\tau_1\succ\tau_2)>1/2$ and $P(\tau_2\succ\tau_3)>1/2$ imply $x_1>x_2>x_3$, hence $P(\tau_1\succ\tau_3)>1/2$. This is a pointwise algebraic implication and does not assume independent preference events.

**(a2) Probability inequality.** The second claim is the algebraic inequality
$$
\frac{x_1}{x_1+x_3}
\le \frac{x_1}{x_1+x_2}+\frac{x_2}{x_2+x_3}.
$$
After bringing the left-hand side to the right, the difference is
$$
\frac{x_1^2x_2+x_1x_2x_3+x_1x_3^2+x_2^2x_3}
{(x_1+x_2)(x_1+x_3)(x_2+x_3)}\ge0.
$$
All denominators are positive and every numerator term is nonnegative, so the inequality holds for arbitrary positive $x_i$; no independence assumption is involved.

**(b) Concatenation.** If both trajectories contain $n+1$ pairs, discounting the second trajectory after concatenation gives
$$
R(\tau_1\circ\tau_2)=R_1+\gamma^{n+1}R_2.
$$
For $0\le\gamma\le1$ and $R_1>R_2>R_3\ge0$, this is strictly greater than $R_2$ and $R_3$, and is at least $R_1$ (strictly greater when $\gamma>0$ and $R_2>0$). Therefore $\tau_1\circ\tau_2$ is preferred to $\tau_2$ and $\tau_3$, and it is weakly preferred to $\tau_1$ with the stated strictness conditions.

**(c) Demonstrated-path values.** For the four-pair trajectory, only $(s_3,a_3)$ receives the terminal reward. Under the fixed-path interpretation (no alternative action has a larger continuation value), the converged values on its demonstrated actions are
$$
\boxed{Q(s_3,a_3)=r,\quad Q(s_2,a_2)=\gamma r,\quad
Q(s_1,a_1)=\gamma^2r,\quad Q(s_0,a_0)=\gamma^3r.}
$$
These are the discounted returns along the demonstrated actions; a full Q-learning optimum takes a maximum over all available actions at each successor state, so the equalities need not hold if a higher-valued alternative exists.

**(d) No, not always.** For a strict counterexample, assume the usual discounted case $0<\gamma<1$. Suppose an alternative action at $s_1$ reaches a terminal reward $r'$ in one step. Then
$$
Q(s_0,a_0)\ge \gamma r'.
$$
Choose $\gamma^2r<r'<r$. Then $Q(s_1,a')=r'>Q(s_1,a_1)=\gamma^2r$, so the greedy policy deviates at $s_1$, while
$$
Q(s_0,a_0)\ge\gamma r'>\gamma^3r=R(\tau).
$$
Thus terminal-reward ordering alone does not enforce trajectory-level imitation; additional action coverage or behavior constraints would be needed. The endpoint cases do not restore the guarantee: at $\gamma=0$, choose $0<r'<r$ to make the greedy choice at $s_1$ deviate, although $Q(s_0,a_0)=R(\tau)=0$; at $\gamma=1$, choose $r'>r$, giving deviation and $Q(s_0,a_0)\ge r'>R(\tau)=r$.

## [AI24F-4.1]

### Problem

(24 points) Alice monitors a robot with hidden functionality $F_t$, error observation $E_t$, and slow-response observation $S_t$. Initially $P(F_1=1)=0.7$; $P(F_t=1\mid F_{t-1}=1)=0.8$, $P(F_t=1\mid F_{t-1}=0)=0.3$; $P(E_t=1\mid F_t=1)=0.2$, $P(E_t=1\mid F_t=0)=0.7$; $P(S_t=1\mid F_t=1)=0.1$, and $P(S_t=1\mid F_t=0)=0.3$. (a) Formulate these assumptions with conditional probabilities. (b) Reformulate as an HMM with one observation variable and give the probability tables. (c) For $T=2$, find the probability that both error and slow-response observations occur on both days. (d) Given observations $(e_t,s_t)$, derive the alpha-update recursion for $\alpha_t(x)=P(F_t=x,e_{1:t},s_{1:t})$ and explain how to obtain $P(e_{1:t},s_{1:t})$. (e) Design an efficient algorithm for the most likely hidden sequence $F_{1:T}$, using the max-product/Viterbi dynamic program for large $T$.

### Solution

**中文解题主线。**

(a) **Conditional-probability assumptions.** 初始分布为 $\pi=(P(F_1=0),P(F_1=1))=(0.3,0.7)$，转移矩阵（行是旧状态、列是新状态）为
$$
A=\begin{pmatrix}0.7&0.3\\0.2&0.8\end{pmatrix}.
$$
题面给出了 $E_t$ 和 $S_t$ 的边缘发射概率，但没有单独说明二者在给定 $F_t$ 后条件独立。以下 HMM 和数值计算采用标准的条件独立建模假设；若不作此假设，仅凭两组边缘概率不能唯一确定联合事件概率。

(b) **HMM reformulation and tables.** 把观测合并为 $O_t=(E_t,S_t)\in\{00,01,10,11\}$。在给定 $F_t$ 后条件独立时，$F=1$ 的四个发射概率（按 $00,01,10,11$ 排列）为 $(0.72,0.08,0.18,0.02)$，$F=0$ 时为 $(0.21,0.09,0.49,0.21)$。

(c) **Two-day joint probability.** 两天都出现错误且慢响应的概率为
$$
\sum_{x_1,x_2}\pi_{x_1}A_{x_1x_2}b_{x_1}(11)b_{x_2}(11)
=0.010451=\frac{10451}{10^6}.
$$

(d) **Forward recursion.** 令 $b_x(e,s)=P(E_t=e,S_t=s\mid F_t=x)$。前向变量满足
$$
\alpha_1(x)=\pi_xb_x(e_1,s_1),\qquad
\alpha_t(x)=b_x(e_t,s_t)\sum_{x'}\alpha_{t-1}(x')A_{x'x}.
$$
于是观测序列的似然为 $P(e_{1:t},s_{1:t})=\sum_x\alpha_t(x)$。二状态模型每一步只需常数次运算，总复杂度为 $O(TK^2)$，这里 $K=2$。

(e) **Most likely hidden sequence.** 最可能隐藏序列用 Viterbi 的 max-product 递推，并保存每个状态的回溯指针；用对数概率可避免长序列下溢。终点取最大分数状态，再沿指针反向恢复 $F_{1:T}$；并列最大值可保留多个指针。

**补充推导与公式。**

(a) **Conditional-probability assumptions.** Let $\pi_0=0.3$ and $\pi_1=0.7$. The transition probabilities are
$$
P(F_t=1\mid F_{t-1}=1)=0.8,\quad
P(F_t=0\mid F_{t-1}=1)=0.2,
$$
$$
P(F_t=1\mid F_{t-1}=0)=0.3,\quad
P(F_t=0\mid F_{t-1}=0)=0.7.
$$
The emission marginals are
$$
P(E=1\mid F=1)=0.2,\;P(E=1\mid F=0)=0.7,
\quad
P(S=1\mid F=1)=0.1,\;P(S=1\mid F=0)=0.3,
$$
with complementary probabilities for value $0$.

(b) **HMM reformulation and tables.** To obtain a single-observation HMM, define $O_t=(E_t,S_t)$ and assume $E_t\perp S_t\mid F_t$. Then
$$
A=\begin{array}{c|cc}&F_t=0&F_t=1\\\hline
F_{t-1}=0&0.7&0.3\\
F_{t-1}=1&0.2&0.8
\end{array},\qquad
\pi=(0.3,0.7),
$$
and, with columns ordered as $00,01,10,11$,
$$
B=\begin{array}{c|cccc}
 &00&01&10&11\\\hline
F=0&0.21&0.09&0.49&0.21\\
F=1&0.72&0.08&0.18&0.02
\end{array}.
$$

(c) **Two-day joint probability.** For the event $O_1=O_2=11$, set $q_0=0.7\cdot0.3=0.21$ and $q_1=0.2\cdot0.1=0.02$. Then
$$
\begin{aligned}
P(O_1=11,O_2=11)
&=0.7(0.8)q_1q_1+0.7(0.2)q_1q_0\\
&\quad+0.3(0.3)q_0q_1+0.3(0.7)q_0q_0\\
&=\boxed{0.010451}.
\end{aligned}
$$
If conditional independence of $E$ and $S$ given $F$ is not intended, the source gives insufficient information to evaluate this number uniquely.

(d) **Forward recursion.** For $b_x(e,s)=P(O_t=(e,s)\mid F_t=x)$, the forward recursion is
$$
\alpha_1(x)=\pi_xb_x(e_1,s_1),
\qquad
\alpha_t(x)=b_x(e_t,s_t)\sum_{x'\in\{0,1\}}
\alpha_{t-1}(x')A_{x'x}.
$$
The required marginal likelihood is
$$
\boxed{P(e_{1:t},s_{1:t})=\sum_{x\in\{0,1\}}\alpha_t(x)}.
$$

(e) **Most likely hidden sequence.** For the MAP hidden sequence, initialize
$$
\delta_1(x)=\pi_xb_x(o_1),
$$
and for $t\ge2$ compute
$$
\delta_t(x)=b_x(o_t)\max_{x'}\{\delta_{t-1}(x')A_{x'x}\},
\qquad
\psi_t(x)=\arg\max_{x'}\{\delta_{t-1}(x')A_{x'x}\}.
$$
Choose $F_T=\arg\max_x\delta_T(x)$ and follow the stored $\psi_t$ pointers backward. Log probabilities replace products by sums and improve numerical stability. The runtime is $O(TK^2)$ and the backpointer storage is $O(TK)$.

## [ML21-QA-1, ML23M-QA-1]

### Problem

(2 points) If an AI program passes the Turing test in real life, does that imply that it thinks like a human? Explain.

### Solution

**中文解题主线。**

Turing test 只检验在特定对话条件下的外在行为是否难以与人区分，不直接观察内部表征、意识或思维机制。因此通过测试可以说明行为层面具有人的拟态能力，但不能逻辑推出它以人类方式思考。

**补充推导与公式。**

No. Passing the Turing test is behavioral evidence: the program can produce responses that fool the evaluator in that setting. It does not establish human-like internal representations, consciousness, or reasoning mechanisms; a system could imitate the relevant behavior by a different process.

## [ML21-QA-2]

### Problem

(3 points) Explain the difference between the empirical distribution and the population distribution.

### Solution

**中文解题主线。**

总体分布是数据生成总体上的真实概率分布 $P$，通常未知；经验分布是给定有限样本后把质量 $1/n$ 放在每个观测点上的样本分布 $\hat P_n$。经验分布是总体分布的随机估计，样本增多时在常见条件下趋近总体分布，但二者不是同一个对象。

**补充推导与公式。**

The population distribution $P$ is the (usually unknown) distribution from which future examples are generated. Given samples $x_1,\ldots,x_n$, the empirical distribution is
$$
\hat P_n=\frac1n\sum_{i=1}^n\delta_{x_i},
$$
which assigns mass $1/n$ to each observed point (with multiplicity). It is a sample-dependent estimate of $P$ and converges to $P$ under standard sampling assumptions as $n$ grows.

## [ML21-QA-3]

### Problem

(3 points) Explain the difference between test loss, empirical loss, and population loss.

### Solution

设 predictor 为 $f$、loss 为 $\ell$。经验损失（这里通常指 training loss）是在观测到的训练样本上的平均损失：
$$
\widehat L_{\mathrm{emp}}(f)=\widehat L_{\mathrm{train}}(f)=\frac1n\sum_{i=1}^n\ell(f(x_i),y_i).
$$
它衡量模型对当前 sample 的拟合程度。若 $(x'_j,y'_j)_{j=1}^m$ 是与训练集独立的 test sample，则测试损失为
$$
\widehat L_{\mathrm{test}}(f)=\frac1m\sum_{j=1}^m\ell(f(x'_j),y'_j)
$$
是对未见数据表现的有限样本估计。总体损失（population loss）是在真实但通常未知的数据生成分布 $P$ 下的期望风险：
$$
L_P(f)=\mathbb E_{(X,Y)\sim P}[\ell(f(X),Y)],
$$
因此 population loss 是泛化目标，empirical loss 只反映训练样本上的 fit，独立 test loss 用来估计 population loss；测试集若被反复用于调参，也会发生信息泄漏并失去独立评估作用。

## [ML21-QA-4, ML23M-QA-5]

### Problem

(3 points) What is the difference between regression and classification?

### Solution

Regression 预测 continuous output space 中的数值 target，例如 price，通常用 squared error 或 absolute error 评价。Classification 预测有限个 discrete labels（也可以输出这些 labels 的 probability distribution），例如 spam/non-spam，通常用 $0$--$1$ loss 或 cross-entropy 评价。两类任务可以共享 features 或 model architecture，但 target space 与 evaluation loss 不同。

## [ML21-QA-5]

### Problem

(3 points) What is cross-validation? Describe one simple example.

### Solution

在 $k$-fold cross-validation 中，把 training set 划分为 $k$ 个 disjoint folds；轮流用一个 fold 作 held-out validation set，用其余 $k-1$ 个 folds training，并平均 $k$ 个 validation losses。比如 five-fold CV 训练五个模型，每次留出不同的 one-fifth，选择 mean validation loss 最小的 hyperparameter，再用全部 training data 重训 final model；test set 始终保持 untouched。Preprocessing、feature selection 和调参也必须在各 training fold 内完成，不能泄漏 validation fold 的信息。

## [ML21-QA-6, ML23M-QA-6]

### Problem

(3 points) What is the most natural loss function taught for classification? Why does it not work well?

### Solution

最自然的 classification loss 是 $0$--$1$ loss：
$$
\ell_{01}(\hat y,y)=\mathbf 1\{\hat y\ne y\},
$$
它直接计算 misclassification rate。可是它作为 model parameters 的函数通常 discontinuous、piecewise constant，几乎处处 gradient 为零，并在 decision boundary 不可微，所以 gradient-based optimization 无法有效利用它；实践中改用 cross-entropy 或 hinge loss 等 tractable surrogate loss。

## [ML21-QA-7, ML23M-QA-7]

### Problem

(3 points) What is memorization? Describe the simplest example.

### Solution

Memorization 是把 observed input--label associations 直接存储下来，而不是学习可推广的 rule。最简单的例子是 lookup table：遇到训练中记录的 input 就返回对应 label。它可以达到 zero training error，但对 unseen inputs 的 prediction 没有由该表决定的规律，因此 memorization 本身没有 generalization guarantee。

## [ML21-QA-8]

### Problem

(2 points) ReCAPTCHA displays two words for users to type. Why?

### Solution

在题目描述的 two-word reCAPTCHA 中，一个 word 有 known answer，用来检查用户是否能正确进行 human text recognition；另一个 word 来自尚未确认的 scanned text，暂时没有 label。若用户答对 known word，其对 unknown word 的回答就更可信；把许多通过检查的用户答案聚合后，系统可以为 unknown word 建立 label，同时完成 human verification。

## [ML21-QA-9]

### Problem

(2 points) Why do papers usually display training and test loss without population loss?

### Solution

Population loss 是在 unknown data-generating distribution 上的 expectation，通常无法直接计算，因为真实分布及其完整 support 不可得。论文可以报告 training sample 上的 empirical loss 和 held-out test sample 上的 finite-sample loss；test loss 在 test sample 具有代表性且保持独立时估计 population loss，但并不等于总体损失本身。

## [ML21-QA-10]

### Problem

(3 points) What is the classical view of overfitting, and what important piece is missing from it?

### Solution

经典 overfitting 观点认为，model capacity 增大可以降低 training error，但过于复杂的模型会拟合 noise，使 test error 上升，因此可用限制 hypothesis class 或 explicit regularization 控制复杂度。遗漏的重要因素是 learning procedure 的 inductive bias/implicit regularization：architecture、initialization、optimizer 和 training dynamics 会偏好某些 interpolating solutions。于是 nominal capacity 单独不能决定 generalization；过参数化模型也可能插值训练集并泛化良好。题目没有指定某一种具体 implicit-bias mechanism。

## [ML21-QA-11]

### Problem

(3 points) If a good cluster has been learned for the data points, why can it potentially speed up optimization?

### Solution

如果同一 cluster 内样本的 features、labels 或 per-example gradients 相似，就可以用 weighted cluster representative/aggregate 近似多个样本对 objective 的贡献，减少重复计算 loss 和 gradient；也可以用 cluster-aware minibatch 覆盖更有代表性的样本。因此 optimization 可能更快，但前提是 cluster 保留了 objective 的主要结构；poor clustering 会引入 gradient bias，并不保证收敛一定加速。

## [ML21-QA-12]

### Problem

(2 points) Why is a generative model important for machine learning?

### Solution

Generative model 描述 data distribution，例如 $p(x)$ 或 joint distribution $p(x,y)$。因此它不仅能学习 $p(y\mid x)$ 做 prediction，还能生成 synthetic examples、进行 density estimation、处理 missing variables，并支持 unsupervised/semi-supervised learning 和 data augmentation。它能利用 unlabeled data 中的结构；代价是 distribution fitting 与 inference 往往比纯 predictive model 更复杂。

## [ML21-QA-13, ML23M-QA-10]

### Problem

(3 points) How can a generative model describe a bizarre distribution?

### Solution

先从 tractable latent variable 采样，例如 $Z\sim\mathcal N(0,I)$，再学习 flexible nonlinear generator
$$
X=G_\theta(Z)
$$
使其 pushforward distribution 逼近 observed complex distribution。非线性 mapping 可以形成 multimodal、curved 或 concentrated-on-a-manifold 的 bizarre distribution。若只需 samples，implicit generator 即可；若还要求 exact likelihood，则使用可计算 Jacobian 的 invertible flow 等 tractable construction。题目没有限定具体 model family。

## [ML21-QA-14]

### Problem

(2 points) In PyTorch, why are modules such as `nn` in `torch.nn`, while activations such as `relu` are in `F` (`F.relu`)?

### Solution

`torch.nn` 中的 objects 遵循 `nn.Module` interface，可以封装 learnable parameters、buffers，并参与 model composition；`torch.nn.functional` 通常缩写为 `F`，提供直接作用于 tensors 的 functional operations。ReLU 没有 learnable parameters，因此 `F.relu(x)` 很方便；如果需要 module object，也可用 `nn.ReLU()`。这是 API organization 的差异，不是说每个 activation 只能放在 `F`。

## [ML21-QA-15]

### Problem

(2 points) In PyTorch, how do you move data from GPU to CPU?

### Solution

把 GPU tensor 移到 CPU 可写成 `x_cpu = x_gpu.cpu()` 或 `x_gpu.to("cpu")`。如果 tensor 正在 tracking gradients，且还要转成 NumPy array，应先 `detach()` 再 copy 到 CPU：`x_gpu.detach().cpu().numpy()`。

## [ML21-QA-16, ML23M-QA-13]

### Problem

(3 points) State the smoothness assumption.

### Solution

标准 $L$-smooth 假设是 gradient 为 $L$-Lipschitz：
$$
\|\nabla f(x)-\nabla f(y)\|\le L\|x-y\|\qquad\text{for all }x,y.
$$
它蕴含 descent lemma 的 quadratic upper bound
$$
f(y)\le f(x)+\langle\nabla f(x),y-x\rangle+\frac L2\|y-x\|^2.
$$
若 $f$ 二阶可微，等价地 Hessian operator norm 处处不超过 $L$。

## [ML21-QA-17]

### Problem

(3 points) What assumption weaker than smoothness is sufficient to ensure that gradient descent makes progress after every iteration?

### Solution

比 global smoothness 更弱的充分条件是沿实际 negative-gradient step 的 one-step descent：存在固定 $\eta>0,c>0$，每个 nonstationary iterate 满足
$$
f(w-\eta\nabla f(w))\le f(w)-c\eta\|\nabla f(w)\|^2.
$$
它只约束 GD 实际走的方向，不要求任意两点的 gradient 都 globally Lipschitz。若使用 backtracking，单纯 differentiability 在每个 nonzero-gradient 点也能给出足够小的下降步，但不保证全轨迹共享一个 fixed step size。

## [ML21-QA-18, ML23M-QA-15]

### Problem

(3 points) Describe the connection between smoothness/convexity and the eigenvalues of the Hessian.

### Solution

在二阶可微且 domain convex 时，$f$ convex 当且仅当 Hessian $\nabla^2f(x)\succeq0$，所以 eigenvalues 非负。$L$-smooth 等价于 Hessian operator norm 不超过 $L$，因此所有 eigenvalues 的 absolute value 不超过 $L$。所以 convex + $L$-smooth 时 spectrum 在 $[0,L]$；再加 $\mu$-strong convexity 时在 $[\mu,L]$。

## [ML21-QA-19]

### Problem

(3 points) What is a telescoping step? Give one example.

### Solution

Telescoping step 是把连续差值求和，使中间项逐一 cancellation，只留下 initial/final terms。例如
$$
\sum_{t=0}^{T-1}(a_t-a_{t+1})=a_0-a_T.
$$
在 convergence proof 中，$a_t$ 可是 objective value 或 squared distance；累加 one-step inequalities 后只剩首尾 potential（以及累积 error terms）。

## [ML21-QA-20]

### Problem

(2 points) What is the main difference between GD and SGD?

### Solution

GD 每一步用 empirical objective 的 exact full gradient 更新；SGD 用随机 sample 或 mini-batch 形成 stochastic gradient estimator。SGD 单步通常更便宜但有 noise；在 standard unbiased sampling 下，conditioned on current iterate，其 expectation 等于 full gradient。

## [ML21-QA-21]

### Problem

(2 points) Is a stochastic gradient always computed using a mini-batch? Explain.

### Solution

不一定。Stochastic gradient 的关键是依赖 sampling 或其他 randomness，并通常是 unbiased/controlled-bias estimator，而不是 batch 必须含多个样本。若 $f(w)=n^{-1}\sum_i f_i(w)$，单个 uniformly sampled example 给出 $g_t=\nabla f_{i_t}(w_t)$；uniform batch $B_t$ 给出
$$
g_t=\frac1{|B_t|}\sum_{i\in B_t}\nabla f_i(w_t),\qquad \mathbb E[g_t\mid w_t]=\nabla f(w_t).
$$
Random subset、importance sampling、randomized coordinates 或 zero-mean perturbation 也可构成 stochastic estimator；无 randomness 的 exact full gradient 仍是 deterministic step。

## [ML21-QA-22]

### Problem

(4 points) In SGD convergence analysis, why is the guarantee for the average iterate $\bar w_t$ rather than the last iterate $w_t$, unlike GD analysis? Identify the differing step.

### Solution

凸 SGD 中展开 $\|w_{t+1}-w^*\|^2$，取 expectation 并使用 unbiased gradient，可得到每步 suboptimality 加 variance term 的 inequality。对 $t$ 求和后距离项 telescoping，只直接控制 $\sum_t\mathbb E[f(w_t)-f(w^*)]$。再用 convexity/Jensen：
$$
\mathbb E f(\bar w_T)\le \frac1T\sum_{t=0}^{T-1}\mathbb E f(w_t),\qquad
\bar w_T=\frac1T\sum_{t=0}^{T-1}w_t.
$$
这一步产生 average-iterate guarantee。SGD 的 noisy update 不保证每一步 objective 单调下降，所以 average bound 不能自动推出 last iterate bound；递减步长等额外条件可另证 last-iterate convergence。

## [ML21-QA-23]

### Problem

(4 points) How does SVRG reduce variance? Describe where the reduction appears in the analysis; the algorithm need not be given.

### Solution

对 $f(w)=n^{-1}\sum_i f_i(w)$，SVRG 在 snapshot $\tilde w$ 使用 control variate：
$$
v_i=\nabla f_i(w)-\nabla f_i(\tilde w)+\nabla f(\tilde w).
$$
它仍满足 $\mathbb E_i[v_i]=\nabla f(w)$，但 variance 只来自同一 index 的 gradient difference：
$$
\mathbb E_i\|v_i-\nabla f(w)\|^2=\operatorname{Var}_i(\nabla f_i(w)-\nabla f_i(\tilde w))\le\mathbb E_i\|\nabla f_i(w)-\nabla f_i(\tilde w)\|^2.
$$
当 $w=\tilde w$ 时方差为零。分析中，改进出现在 one-step squared-distance recursion 的 variance term（通常乘 $\eta^2$）中，并可在 smooth/convex assumptions 下由 current/snapshot suboptimality 控制。

## [ML21-QA-24]

### Problem

(3 points) Does the perceptron algorithm always converge? Why or why not?

### Solution

Perceptron 不总是收敛。对 $y_i\in\{-1,1\}$，错分时更新 $w\leftarrow w+y_ix_i$。若存在 unit separator $u$、positive margin $\gamma$ 且 $\|x_i\|\le R$，每次 mistake 令 $\langle u,w\rangle$ 至少增加 $\gamma$，而 mistake condition 使范数平方每次至多增加 $R^2$，故 $M\gamma\le\|w_M\|\le R\sqrt M$，从而 $M\le(R/\gamma)^2$，有限次后停止更新。

若 data nonseparable 或没有 positive margin，上述 bound 不成立；标准 repeated full scans 可能持续更新，因此不保证 convergence。即使可分，perceptron 只找到某个 separating hyperplane，不解决 SVM 的 maximum-margin/soft-margin optimization，结果依赖顺序。

## [ML21-QA-25, ML23M-QA-20]

### Problem

(2 points) Both $\ell_1$ loss and cross-entropy can measure distance between probability distributions. Why is cross-entropy usually used in practice?

### Solution

对 target distribution $p$ 和 prediction $q$，
$$
H(p,q)=-\sum_y p(y)\log q(y)=H(p)+D_{\mathrm{KL}}(p\|q).
$$
固定 $p$ 时，最小化 cross-entropy 等价于最小化 KL，亦即最大化 target likelihood。One-hot label $y$ 时损失为 $-\log q(y)$，对把正确类别赋予很小概率的错误预测惩罚强，并与 softmax logits 结合产生实用 gradient。$\ell_1$ 是 probability vectors 的 genuine metric，但 cross-entropy 非对称且不是 metric；实践中选它是因为 likelihood interpretation 和 optimization behavior。

## [ML21-QA-26]

### Problem

(2 points) What is weight decay?

### Solution

Weight decay 是惩罚大参数的 regularization，常见 objective 为
$$
\widehat L(w)+\frac\lambda2\|w\|_2^2.
$$
对 plain gradient descent，它把 $\lambda w$ 加入 gradient，得到
$$
w_{t+1}=(1-\eta\lambda)w_t-\eta\nabla\widehat L(w_t).
$$
这会 shrink weights、控制 effective complexity、可能改善 generalization。对 adaptive optimizer，decoupled weight decay（如 AdamW）通常不等同于在 loss 中加入 $L_2$ penalty。

## [ML21-QA-27, ML23M-QA-21]

### Problem

(2 points) In Lasso, why use $\|w\|_1$ rather than $\|w\|_0$ as the regularizer?

### Solution

$\|w\|_0$ 直接计数 nonzero coordinates，确实表达 sparsity，但最小化它通常是 combinatorial、non-convex 且一般 NP-hard。Lasso 使用 convex $\ell_1$ penalty，仍可促进 sparse solutions，并允许 convex optimization、coordinate descent、proximal soft-thresholding 等 tractable algorithms。$\ell_1$ 是可计算 surrogate，不保证对所有 design/regularization strength 都等同于 exact $\ell_0$ solution。

## [ML21-QA-28, ML23M-QA-22]

### Problem

(3 points) Describe the compressed-sensing setting and the measurement matrix $A$.

### Solution

Compressed sensing 从 underdetermined linear measurements 恢复 sparse/compressible signal $x\in\mathbb R^d$：
$$
y=Ax,\qquad A\in\mathbb R^{m\times d},\quad m<d.
$$
$A$ 是已知 measurement/sensing operator，把高维 signal 映射为较少 observations；random Gaussian 或 structured sensing operator 都可作为例子。Sparsity 提供恢复所需结构，ideal formulation 是在 $Az=y$ 下最小化 $\|z\|_0$，实际常用 tractable $\ell_1$ relaxation。

## [ML21-QA-29, ML23M-QA-23, ML24F-SAI-8]

### Problem

(3 points) State the RIP condition.

### Solution

矩阵 $A$ 满足 order-$s$ 的 Restricted Isometry Property（RIP），若存在 $\delta_s\in(0,1)$，使每个 $s$-sparse vector $x$ 满足
$$
(1-\delta_s)\|x\|_2^2\le \|Ax\|_2^2\le(1+\delta_s)\|x\|_2^2.
$$
也就是说 $A$ 对 sparse vectors 近似保持 $\ell_2$ norm；当 sparse vector 的差仍至多 $s$-sparse 时，也可理解为近似保持距离。具体 recovery theorem 可能另需更高阶 RIP 或常数阈值，题目只要求陈述 RIP，不能额外假设某个阈值。

## [ML21-QA-30]

### Problem

(3 points) In the compressed-sensing proof, why split $h$ into $h_{T_{0,1}}$ and $h_{T_{0,1}^c}$? Give the intuition.

### Solution

把误差向量 $h$ 分为 sparse head 和 controlled tail。$T_0$ 取真实信号 $x$ 中绝对值最大的 $s$ 个坐标，$T_1$ 取 $h_{T_0^c}$ 中最大的 $s$ 个坐标，因此 $h_{T_{0,1}}$ 的 support 至多为 $2s$，可直接应用 order-$2s$ RIP。其余坐标按大小分成连续的 $s$-blocks，块间排序关系和 $\ell_1$ optimality 控制 tail 及与 head 的 cross terms。这样把无稀疏约束的 $h$ 转成可由 RIP 控制的头部和可由 sparsity/order information 控制的尾部。

## [ML21-QA-31, ML23M-QA-25]

### Problem

(3 points) If $U$ is orthonormal and $W$ is a random Gaussian matrix, then $WU$ is RIP with decent probability. Why is $U$ needed in practice?

### Solution

真实 signal 未必在 raw pixel coordinates 中 sparse，但可能在已知 orthonormal basis 的 coefficients 中 sparse/compressible。写成
$$
x=U\alpha,
$$
其中 $U$ 是 basis/synthesis matrix，$\alpha$ sparse；观测为
$$
y=Wx=WU\alpha.
$$
于是 $WU$ 的 RIP 作用于 sparse coefficient $\alpha$，恢复后再由 $U\alpha$ 重建原 signal。$U$ 编码 images 等自然信号的结构；若直接假设 $x$ 本身 sparse，很多真实信号不满足。

## [ML21-QA-32]

### Problem

(3 points) What is a limitation of hard-margin SVM?

### Solution

Hard-margin SVM 要求 chosen feature space 中的 training data linearly separable，并满足 $y_i(w^Tx_i+b)\ge1$。若数据不可分，这些 constraints 不能同时满足，optimization infeasible；mislabeled/outlying examples 也会破坏 margin，使模型敏感。Soft-margin SVM 用 slack variables 和 penalty parameter $C$ 放松这些约束。

## [ML21-QA-33]

### Problem

(2 points) What is hinge loss?

### Solution

对 binary label $y\in\{-1,+1\}$ 和 score $f(x)$，hinge loss 为
$$
\ell_{\mathrm{hinge}}(f(x),y)=\max\{0,1-yf(x)\}.
$$
当 signed margin $yf(x)\ge1$ 时 loss 为零；违反 margin constraint 时按线性增长。它是 soft-margin SVM 的标准 loss，通常与 weights 的 $L_2$ penalty 一起使用。

## [ML21-QA-34, ML23M-QA-27]

### Problem

(3 points) In the dual SVM program, how many variables are optimized?

### Solution

标准 SVM dual 对每个 training example 引入一个 Lagrange multiplier $\alpha_i$，因此 $n$ 个 samples 时优化
$$
\boxed{n\text{ dual variables}}.
$$
Hard margin 有 $\alpha_i\ge0$；soft margin 还有 $0\le\alpha_i\le C$。若 bias 未正则化，还满足 $\sum_i\alpha_i y_i=0$，但变量向量仍有 $n$ 个 coordinates，数量由 samples 而非 feature dimension 决定。

## [ML21-QA-35]

### Problem

(3 points) Why are we interested in the SVM dual problem?

### Solution

Dual SVM 的目标只通过 training-example inner products $\langle x_i,x_j\rangle$ 依赖 data。把它替换为 kernel $K(x_i,x_j)$ 后，可以在不显式构造 high/infinite-dimensional feature map 的情况下得到 nonlinear decision boundary。Primal weight 可写为
$$
w=\sum_{i=1}^n\alpha_i y_i x_i,
$$
所以 kernel decision function 只需 kernel evaluations，非零 $\alpha_i$ 对应 support vectors。若 samples 极多而 feature dimension 很低，primal 可能更便宜，dual 并非总更快。

## [ML21-QA-36]

### Problem

(3 points) What does Mercer's theorem indicate?

### Solution

在 classical Mercer conditions（compact domain、continuous symmetric positive-semidefinite kernel 与适当 measure）下，相关 integral operator 有非负 eigenvalue 的 spectral expansion：
$$
K(x,z)=\sum_j\lambda_j\psi_j(x)\psi_j(z),\qquad\lambda_j\ge0.
$$
机器学习含义是 valid PSD kernel 可表示 feature-space inner product：
$$
K(x,z)=\langle\phi(x),\phi(z)\rangle.
$$
因此 kernel method 不必显式构造 $\phi$；任意 finite Gram matrix 都必须 PSD。经典 theorem 的 regularity assumptions 不应和更一般 RKHS feature-map 表述混淆。

## [ML21-QA-37, ML23M-QA-30]

### Problem

(3 points) No-free-lunch says there is no universal learner. Why do models such as ResNet/DenseNet work well on almost all computer-vision applications?

### Solution

No-free-lunch 是把 learner 对所有 possible labeling functions 平均后的结论；natural images 来自高度 structured distribution。CNN 的 local connectivity、weight sharing 编码 locality 与 spatial structure，depth 再组合出 hierarchical features。ResNet 的 skip/residual connections 改善 optimization 和 gradient flow，DenseNet 的 dense connections 促进 feature reuse。这些 inductive biases 与常见 vision data/task 匹配，因此经验上有效，但不保证任意 distribution/task 都有效。

## [ML21-QA-38]

### Problem

(3 points) In the proof of no-free-lunch, functions are partitioned into pairs. Describe each pair.

### Solution

固定 training sample $S$ 和一个 unseen test point $x_*$。把 binary target functions 两两配对：一对中的 $f_0,f_1$ 在所有 training points 上相同，只在 $x_*$ 的 label 相反（其他点也保持相同）。Learner 对两者看到完全相同的 training data，因此在 $x_*$ 输出相同 prediction；该 prediction 至少对 pair 中一个函数错误。遍历这些 pairs 即可说明没有 learner 能对所有 target functions 都 uniformly 超过 chance。

## [ML21-QA-39]

### Problem

(3 points) What is the Bayes-optimal predictor?

### Solution

对指定 loss $\ell$，Bayes-optimal predictor 在每个 input 处最小化 conditional risk：
$$
f^*(x)\in\arg\min_a\;\mathbb E[\ell(a,Y)\mid X=x].
$$
在 $0$--$1$ classification loss 下，输出 posterior probability $P(Y=y\mid X=x)$ 最大的 class；在 squared-error regression 下，输出 conditional mean $\mathbb E[Y\mid X=x]$。它是相对于真实 distribution 和指定 loss 的理论最优，不保证有限 hypothesis class 或 finite data 能实现。

## [ML21-QA-40]

### Problem

(3 points) What is shattering?

### Solution

Hypothesis class $\mathcal H$ shatters finite set $S$，是指 $S$ 上每一种 binary labeling 都能由某个 $h\in\mathcal H$ 完全实现。等价地，restriction class 满足
$$
\{h|_S:h\in\mathcal H\}=\{0,1\}^S,
$$
即实现全部 $2^{|S|}$ 种 dichotomies。

## [ML21-QA-41, ML23M-QA-31]

### Problem

(3 points) What is VC dimension?

### Solution

Binary hypothesis class $\mathcal H$ 的 VC dimension 是它能 shatter 的最大有限点集大小。若某个 size-$d$ set 可被 shatter，但没有 size-$d+1$ set 可被 shatter，则 $\operatorname{VCdim}(\mathcal H)=d$；若可 shatter 任意大的 finite sets，则 VC dimension 为 infinity。它衡量 combinatorial capacity，不必等于 parameter 数量。

## [ML21-QA-42]

### Problem

(3 points) What is Rademacher complexity?

### Solution

对 sample $S=(z_1,\ldots,z_n)$ 和 real-valued function class $\mathcal F$，按 non-absolute convention 定义 empirical Rademacher complexity：
$$
\widehat{\mathfrak R}_S(\mathcal F)=\mathbb E_\sigma\left[\sup_{f\in\mathcal F}\frac1n\sum_{i=1}^n\sigma_i f(z_i)\right],
$$
其中 $\sigma_i$ 是 independent uniform signs。它衡量 function class 在 observed sample 上拟合 random labels/noise 的能力；再对 samples 取 expectation 得 expected complexity。在 bounded-loss assumptions 下，complexity 控制 uniform generalization gap，越小通常 bound 越紧；使用 absolute-value convention 时常数可能变化。

## [ML21-QA-43]

### Problem

(3 points) What is the contraction lemma, and how is it used?

### Solution

Contraction lemma 说明 Lipschitz scalar maps 不会显著增大 Rademacher complexity。按 non-absolute convention，若每个 $\phi_i:\mathbb R\to\mathbb R$ 满足 $\phi_i(0)=0$ 且为 $L$-Lipschitz，则
$$
\widehat{\mathfrak R}_S\bigl(\{(\phi_i(f(z_i)))_{i=1}^n:f\in\mathcal F\}\bigr)\le L\widehat{\mathfrak R}_S(\mathcal F).
$$
对 Lipschitz loss 取 $\phi_i(t)=\ell(t,y_i)-\ell(0,y_i)$；减去 constant 不改变 Rademacher expectation，因此可把 loss-class complexity 化到 prediction-class complexity，再代入 generalization bound。Absolute-value convention 常多 factor 2。

## [ML21-2]

### Problem

(5 points) A baby is accustomed to powdered milk and refuses real milk. Feeding tiny amounts is time-consuming. Use a technique learned in class to design a training strategy.

### Solution

使用 curriculum learning（也可看作 continuation strategy）：从婴儿已经熟悉的 powdered milk 开始，把 training distribution 逐步移向目标 real milk。每次提供正常 serving，只混入较小 fraction 的 real milk，接受后逐渐提高比例；若被拒绝，就重复当前 stage 或退回稍低难度再继续。这样是由 nearby、progressively harder examples 构成的 schedule，而非突然切换。

## [ML21-3]

### Problem

(10 points) If $f$ is $L$-smooth, prove that gradient descent with a suitable learning rate makes progress after every iteration, and state how to choose the learning rate.

### Solution

由 $L$-smoothness 的 descent lemma，
$$
f(v)\le f(u)+\langle\nabla f(u),v-u\rangle+\frac L2\|v-u\|^2.
$$
令 $g_t=\nabla f(w_t)$、$w_{t+1}=w_t-\eta g_t$，得到
$$
\begin{aligned}
f(w_{t+1})
&\le f(w_t)-\eta\|g_t\|^2+\frac{L\eta^2}{2}\|g_t\|^2\\
&=f(w_t)-\eta\left(1-\frac{L\eta}{2}\right)\|\nabla f(w_t)\|^2.
\end{aligned}
$$
因此非驻点上 $0<\eta<2/L$ 时每步严格下降；常用 $\eta=1/L$，于是
$$
f(w_{t+1})\le f(w_t)-\frac1{2L}\|\nabla f(w_t)\|^2.
$$
该 per-iteration descent 不需 convexity；convexity 与 lower bound 用于更强的 convergence theorem。

## [ML21-4]

### Problem

(10 points) Prove that the RIP condition implies the almost-orthogonality property.

### Solution

令 $u,v$ 的 supports disjoint、各至多 $s$-sparse，且 $A$ 满足 order-$2s$ RIP，常数为 $\delta_{2s}$。零向量情形显然；先假定二者 unit norm。由于 $\langle u,v\rangle=0$，$u\pm v$ 都 $2s$-sparse 且
$$
\|u+v\|_2^2=\|u-v\|_2^2=2.
$$
RIP 给出 $\|A(u\pm v)\|_2^2$ 各自与 2 的差不超过 $2\delta_{2s}$。利用 polarization
$$
4\langle Au,Av\rangle=\|A(u+v)\|_2^2-\|A(u-v)\|_2^2
$$
得到 unit case 的 $|\langle Au,Av\rangle|\le\delta_{2s}$；缩放回一般向量即
$$
|\langle Au,Av\rangle|\le\delta_{2s}\|u\|_2\|v\|_2.
$$

## [ML21-5]

### Problem

(5 points) What are PAC learning and agnostic PAC learning?

### Solution

PAC learnability 在 realizable setting 中要求：对任意 accuracy $\epsilon>0$ 和 confidence $\delta\in(0,1)$，learner 用有限 i.i.d. examples，以至少 $1-\delta$ 的概率输出 $h$，满足 population error $R_D(h)\le\epsilon$；并且 sample complexity 对精度、置信度和 problem complexity 是 polynomial。有限 class $|H|$ 的 realizable ERM sample bound 阶为 $(\log|H|+\log(1/\delta))/\epsilon$。

Agnostic PAC 不假定 realizability，保证
$$
R_D(\hat h)\le\inf_{h\in H}R_D(h)+\epsilon
$$
以至少 $1-\delta$ 成立；learner 与 class 内最优 hypothesis 比较，即使所有 hypothesis 都有非零 error。有限 class 的 agnostic bound 阶为 $(\log|H|+\log(1/\delta))/\epsilon^2$。关键区别是 realizable PAC 目标可接近零，而 agnostic PAC 目标是 best-in-class risk 加 $\epsilon$。

## [ML21-6]

### Problem

(5 points) State the theorem connecting representativeness and Rademacher complexity, and explain how it controls the generalization gap.

### Solution

令 $S=(z_1,\ldots,z_m)$ 为 i.i.d. sample，令 loss class
$$
\mathcal L=\{z\mapsto\ell(h,z):h\in H\},
$$
且 loss values 在 $[0,1]$。标准 one-sided Rademacher generalization theorem 说，以至少 $1-\delta$ 的概率，
$$
\sup_{h\in H}\{R_D(h)-\widehat R_S(h)\}
\le2\widehat{\mathfrak R}_S(\mathcal L)+3\sqrt{\frac{\log(2/\delta)}{2m}}.
$$
第一项衡量 loss class 拟合 random signs 的能力，第二项是 sampling/confidence term。因此小 Rademacher complexity 说明 sample 对整个 $H$ 更 representative，uniform generalization gap 更小，ERM 的 population risk 不会比 empirical risk 大很多。常数随 complexity convention/bound variant 略变。

## [ML22F-1]

### Problem

(71 points) Answer the following short questions.

1. What is the difference between population loss and empirical loss?
2. Why do papers display training/test loss but not population loss?
3. What is the difference between regression and classification?
4. ReCAPTCHA displays two words for the users to type. Why?
5. Given samples from a bizarre distribution, how can a generative model describe it?
6. State the smoothness assumption.
7. Is a stochastic gradient always computed with a mini-batch? Explain.
8. What is a compressed-sensing measurement matrix $A$? Give an example.
9. What differs between compressed sensing and Lasso settings?
10. In the dual SVM program, what is the dimension of the dual variable $a$?
11. What is the value of cross-entropy at its minimum?
12. What is the power method?
13. Why is back-pressure needed in streaming programs?
14. Why is k-NN non-parametric? What can go wrong for small or large $k$?
15. What does an $(R,cR,P_1,P_2)$-sensitive LSH family mean?
16. Give an LSH family for Hamming distance on $\{0,1\}^d$, and compute $(R,cR,P_1,P_2)$.
17. What is NCA, and why is it a relaxation of k-NN?
18. Describe stochastic depth, the technique used to train a 1202-layer network.
19. For a Boolean function in the Fourier basis, how is $\hat f_S$ computed?
20. What is the KM algorithm in Boolean analysis? (The estimate of $\mathbb E[f^2]$ need not be given.)
21. In the AdaBoost generalization proof, replacing $f(x)=\sum_t\alpha_t h_t(x)$ by its normalized version changes what, and does it change predictions?
22. State Danskin's theorem (expression only).
23. How can a model be attacked when its gradient cannot be explicitly computed?
24. With a uniform kernel on $B_r(0)$, write the randomized-smoothed predictions $g(x)$ and $g(x+\delta)$.
25. If histograms are available at both $x$ and a nearby $x'$, how does this affect randomized-smoothing robustness guarantees?
26. Describe adversarial training.
27. State two limitations of Bayesian optimization.
28. In successive-halving hyperparameter analysis, define the functions $\phi_i(t)$, $\phi_i^{-1}(\alpha)$, and the aggregate threshold.
29. Why can ProxylessNAS not directly compute $\partial L/\partial\alpha_i$, and how is it estimated?
30. Give the non-convex matrix-completion formulation and explain its non-convexity.
31. Give the graph Laplacian of a four-node unit-weight undirected cycle.
32. For an undirected weighted graph, prove $v^TLv=\frac12\sum_{i,j}w_{ij}(v_i-v_j)^2$.
33. Why use exponential search rather than binary search for a learned index?
34. State formal $(\varepsilon,\delta)$-differential privacy.
35. For a binary feature, how is its Gini index computed?

### Solution

1. **Population loss 与 empirical loss。** Population loss 是在 data-generating distribution $D$ 下的期望风险
   $$
   R_D(h)=\mathbb E_{z\sim D}[\ell(h,z)],
   $$
   通常未知；empirical loss 是 observed training sample $S=(z_1,\ldots,z_m)$ 上的平均值
   $$
   \widehat R_S(h)=\frac1m\sum_{i=1}^m\ell(h,z_i).
   $$

2. **为何不报告 population loss。** 真实 distribution 及其完整 support 通常未知，所以总体 expectation 不能精确计算。Training loss 和 held-out test loss 是可观测的 finite-sample estimates；test loss 可以估计 population loss，但不等于 population loss。

3. **Regression 与 classification。** Regression 预测 numerical/continuous target；classification 预测 finite label set 中的 label，或先输出 class probabilities 再决策。

4. **Two-word reCAPTCHA。** 一个 word 有 known label，用于检查用户能否识别文字；另一个是 scanned text 中尚未标注的 word。答对 known word 后，unknown-word response 更可信，聚合多个可靠用户的答案即可帮助建立该 word 的 label。

5. **描述 bizarre distribution 的 generative model。** 从简单 latent distribution（例如 $Z\sim\mathcal N(0,I)$）采样，再学习 flexible map
   $$
   X=G_\theta(Z),
   $$
   使其 pushforward distribution 匹配 observed samples。Nonlinear map 可以产生 multimodal、curved 或其他 irregular distribution；implicit generator 可以只提供 sampling，而不必提供 exact density。

6. **Smoothness。** $f$ 是 $L$-smooth，如果对所有 $x,y$ 有
   $$
   \|\nabla f(x)-\nabla f(y)\|_2\le L\|x-y\|_2.
   $$
   该 gradient-Lipschitz 条件蕴含 descent-lemma 的 quadratic upper bound。

7. **Stochastic gradient 是否一定使用 mini-batch。** 不一定。它可以来自一个 random example、random subset、其他 unbiased estimator，或在 full gradient 上加入 zero-mean noise。没有额外 randomness 的 exact full gradient 是 deterministic step，即使实现时分批累加也不变成 stochastic gradient。

8. **Compressed-sensing measurement matrix。** 对 sparse $x\in\mathbb R^d$，已知 sensing matrix $A\in\mathbb R^{m\times d}$ 将信号映射为较少的 measurements：
   $$
   y=Ax,\qquad m<d.
   $$
   Random Gaussian sensing matrix 或 structured Fourier/subsampling operator 都是例子。

9. **Compressed sensing 与 Lasso 的差异。** Compressed sensing 把 $x$ 当作 sparse unknown，使用或设计 $A$ 和 $y=Ax$ 来恢复它；Lasso 通常把 $A$ 当作给定的 data/design matrix，从 labels $y\approx Aw$ 估计 sparse coefficients $w$，并在 objective 中加入 $\ell_1$ regularization。

10. **SVM dual variable 的 dimension。** 每个 training example 对应一个 multiplier $\alpha_i$，所以有 $m$ 个 samples 时
    $$
    \alpha\in\mathbb R^m.
    $$
    Hard/soft-margin constraints 和可能的 equality constraint 不改变变量向量的 coordinate 数量；它由 sample 数而非 feature dimension 决定。

11. **Cross-entropy 的最小值。** 对 target distribution $p$ 和 prediction $q$，
    $$
    H(p,q)=H(p)+D_{\mathrm{KL}}(p\|q).
    $$
    因此在允许的 $q$ 中，$q=p$ 时最小值为 $H(p)$；single one-hot target 的 entropy 为 0。

12. **Power method。** 反复进行
    $$
    u_k=Ab_{k-1},\qquad b_k=\frac{u_k}{\|u_k\|_2}.
    $$
    如果矩阵的最大模 eigenvalue 唯一，且初始向量在对应 eigendirection 上有非零分量，则归一化迭代收敛到 dominant eigenvector。

13. **Streaming program 中的 back-pressure。** 如果 downstream stage 变慢，upstream 继续生产会让 queue/backlog 无界增长。Back-pressure 向上游传递减速或暂停信号，避免队列膨胀并维持 pipeline stability。

14. **k-NN 的 non-parametric 性和 $k$ 的影响。** k-NN 保留 training examples，按 local neighbors 做 prediction，而不是拟合固定维数的 parametric model。Small $k$ 对 noise 敏感，variance 高、容易 overfit；large $k$ 会把较远样本平均进来，过度平滑 local structure，bias 高并可能偏向 majority class。

15. **LSH sensitivity。** Random hash family $\mathcal H$ 是 $(R,cR,P_1,P_2)$-sensitive，若 $d(x,y)\le R$ 时
    $$
    \Pr_{h\sim\mathcal H}[h(x)=h(y)]\ge P_1,
    $$
    而 $d(x,y)\ge cR$ 时碰撞概率至多为 $P_2$，其中 $c>1$ 且 $P_1>P_2$。

16. **Hamming distance 的 LSH。** 在 $[d]$ 中均匀随机选坐标 $j$，令 $h_j(x)=x_j$。若 $d_H(x,y)=k$，则
    $$
    \Pr[h_j(x)=h_j(y)]=1-\frac{k}{d}.
    $$
    因而在 $cR\le d$ 时可取 $P_1=1-R/d$、$P_2=1-cR/d$。

17. **NCA。** Neighborhood Components Analysis 学习 embedding $g$ 和 soft neighbor probabilities，例如
    $$
    p_{ij}=\frac{\exp(-\|g(x_i)-g(x_j)\|_2^2)}{\sum_{k\ne i}\exp(-\|g(x_i)-g(x_k)\|_2^2)},\qquad j\ne i,
    $$
    并最大化同类留一邻居的期望准确率
    $$
    \sum_i\sum_{j\ne i:y_j=y_i}p_{ij}.
    $$
    Distance scale/temperature 可按 convention 改变；soft probabilities 让 hard k-NN 的离散 neighbour selection 变成可微 relaxation。

18. **Stochastic depth。** Training 时随机 drop residual blocks，把被 drop 的 block 替换为 skip/identity path，因此训练的是一组较浅的 subnetworks（可理解为 ensemble）。Inference 时恢复 full network，并采用实现约定的 scaling/convention。

19. **Boolean Fourier coefficient。** 对 $f:\{-1,+1\}^n\to\mathbb R$，在 uniform distribution 下令
    $$
    \chi_S(x)=\prod_{j\in S}x_j,
    \qquad \widehat f(S)=\mathbb E_x[f(x)\chi_S(x)].
    $$
    Uniform measure 使这些 characters 构成 orthonormal basis。

20. **KM algorithm。** Kushilevitz--Mansour algorithm 在 subsets 的 prefix tree 上搜索 heavy Fourier coefficients。对 prefix $\alpha$ 估计 descendant Fourier weight
    $$
    W_\alpha=\sum_{S\succeq\alpha}\widehat f(S)^2;
    $$
    若 $W_\alpha\le\epsilon$ 就 prune；到达 full-length index 就输出；否则递归到 $\alpha0$ 和 $\alpha1$。题目不要求给出 $\mathbb E[f^2]$ 的估计式。

21. **Normalized AdaBoost score。** 将
    $$
    F(x)=\sum_t\alpha_t h_t(x)
    $$
    换成 $F(x)/\sum_t\alpha_t$（假设分母为正）只乘一个 positive constant，所以 sign 和 predictions 不变；但 numerical margins 以及 generalization proof 使用的 normalization scale 会改变。

22. **Danskin theorem。** 若 $\delta^*(\theta)\in\arg\max_{\delta\in\Delta}L(\theta,\delta)$，并在 usual compactness/regularity 条件下 maximizer 唯一，则
    $$
    \nabla_\theta\max_{\delta\in\Delta}L(\theta,\delta)
    =\nabla_\theta L(\theta,\delta^*(\theta)),
    $$
    右侧求导时把 maximizing argument 固定。若 maximizer 不唯一，则使用相应的 subdifferential。

23. **不可显式求梯度时的攻击。** 对 $f(g(x))$ 中不可微 preprocessing $g$ 使用 BPDA：forward 保留真实 $g$，backward 用 differentiable approximation 替换 $g$ 的 derivative，常见是 $g(x)\approx x$ 时采用 identity。随后用 surrogate gradient 执行 FGSM/PGD 等 gradient attack。

24. **Uniform-ball randomized smoothing。** 若 base classifier 为 scalar $f$，且 $V\sim\operatorname{Unif}(B_r(0))$，则
    $$
    g(x)=\mathbb E[f(x+V)]=\frac1{\operatorname{Vol}(B_r)}\int_{B_r(0)}f(x+v)\,dv,
    $$
    $$
    g(x+\delta)=\frac1{\operatorname{Vol}(B_r)}\int_{B_r(0)}f(x+\delta+v)\,dv.
    $$

25. **在 $x$ 与邻点 $x'$ 都有 histogram。** 额外 histogram information 若能证明 $x'$ 周围 neighborhood 的 robustness，且该区域与 $x$ 的 certified region 延伸或重叠，就可能加强 certificate。它不会仅因作为额外信息而削弱已有 valid certificate，但是否改善取决于 neighbor histogram 与 geometry，不能无条件保证更强的 robustness。

26. **Adversarial training。** 对每个 minibatch，在允许的 perturbation set 内近似 maximize loss（例如用 FGSM/PGD），再用得到的 adversarial examples 更新 model parameters 以 minimize loss，可选地混合 clean examples。这是在近似
    $$
    \min_\theta\mathbb E_{(x,y)}\max_{\|\delta\|\le\epsilon}\ell(f_\theta(x+\delta),y).
    $$

27. **Bayesian optimization 的两个限制。** Vanilla BO 通常是 sequential 的，因为每次新 evaluation 依赖先前 evaluations 形成的 posterior；batch BO 虽可缓解，但需要额外 machinery。Gaussian-process BO 还依赖合适的 kernel/prior 假设，并且在 dimension 或 evaluation history 增大时常出现 poor scaling。

28. **Successive-halving hyperparameter analysis 的 envelope。** 按题目使用的符号，令 $\phi_i(t)$ 表示 resource $t$ 下 bound 所述 deviation $\|\ell_{i,j}-\nu_i\|$ 的 non-increasing envelope；其 generalized inverse 为
    $$
    \phi_i^{-1}(\alpha)=\min\{t\in\mathbb N:\phi_i(t)\le\alpha\}.
    $$
    resource $t$ 的 aggregate threshold 可写为
    $$
    \bar\phi(t)=\max_i\phi_i(t).
    $$
    原 source extraction 打印了 $\gamma_i$，且 deviation expression 有乱码；这里保留可恢复的 envelope/inverse/maximum 定义，不对缺失部分臆造。

29. **ProxylessNAS architecture gradient。** Architecture choice 是 discrete/one-path，因此不能直接对 $\alpha_i$ 使用普通 differentiable computation。ProxylessNAS 为每个 candidate gate 使用 probability $p_j(\alpha)$，再用 sampled path/gate gradient 构造近似 chain rule：
    $$
    \frac{\partial L}{\partial\alpha_i}\approx\sum_j\frac{\partial L}{\partial g_j}\frac{\partial p_j}{\partial\alpha_i}.
    $$
    这样无需同时评估所有 architectures。

30. **Non-convex matrix completion。** 对 observed entries $\Omega$，用 rank-$r$ factorization $UV^T$，求解
    $$
    \min_{U,V}\|\mathcal P_\Omega(UV^T-A)\|_F^2.
    $$
    $U,V$ 双线性耦合，所以 objective 对两者 jointly non-convex；任意 invertible $R$ 都有 $(UR)(VR^{-T})^T=UV^T$，产生 equivalent factor pairs（scalar 情形是 reciprocal rescaling）。这种 non-identifiability 与 bilinear factorization 正是非凸性的来源。

31. **四节点 unit-weight undirected cycle 的 graph Laplacian。** 按 cyclic order $1-2-3-4-1$，每个节点 degree 为 2，因此
    $$
    L=\begin{pmatrix}
    2&-1&0&-1\\
    -1&2&-1&0\\
    0&-1&2&-1\\
    -1&0&-1&2
    \end{pmatrix}.
    $$

32. **Graph Laplacian quadratic form。** 对 undirected graph，$L=D-W$ 且 $d_i=\sum_jw_{ij}$。利用 $w_{ij}=w_{ji}$，
    $$
    \begin{aligned}
    v^TLv&=\sum_i d_i v_i^2-\sum_{i,j}w_{ij}v_iv_j\\
    &=\frac12\sum_{i,j}w_{ij}(v_i^2+v_j^2-2v_iv_j)\\
    &=\boxed{\frac12\sum_{i,j}w_{ij}(v_i-v_j)^2}.
    \end{aligned}
    $$
    求和按 ordered pairs 计算，所以出现 factor $1/2$。

33. **Learned index 为什么用 exponential search。** Learned model 先预测 target key 的近似 position；从该位置向外 exponential probing，直到 bracket 住真实 position，再在 bracket 内 binary search。若 prediction error 为 $\Delta$，成本为 $O(\log(1+\Delta))$，不必对整个 array 做 $O(\log n)$ 搜索；若 bracket 扩展到全数组，worst-case 仍为 logarithmic。

34. **Formal differential privacy。** Randomized mechanism $M$ 是 $(\varepsilon,\delta)$-DP，若对任意 neighboring datasets $x,y$（只差一个 record）和任意 measurable output event $S$，有
    $$
    \Pr[M(x)\in S]\le e^\varepsilon\Pr[M(y)\in S]+\delta.
    $$

35. **Binary feature 的 Gini index。** 对 feature values $v\in\{\mathrm{Yes},\mathrm{No}\}$，令 $p_v=\Pr(X=v)$、$p_{c|v}=\Pr(Y=c\mid X=v)$。加权 split impurity 为
    $$
    \operatorname{Gini}(X)=\sum_{v\in\{\mathrm{Yes},\mathrm{No}\}}p_v\left(1-\sum_c p_{c|v}^2\right).
    $$
    若 labels 也是 binary，则每个条件 impurity 为 $2p_{1|v}(1-p_{1|v})$。

## [ML22F-2]

### Problem

(3 points) In SNE, state the KL-divergence objective, describe the two asymmetric errors it emphasizes/ignores, and explain how t-SNE addresses the problem.

### Solution

令 $P_i=(p_{j|i})_j$ 是 high-dimensional conditional neighbor distribution，$Q_i=(q_{j|i})_j$ 是 low-dimensional counterpart。SNE 最小化
$$
\mathcal L=\sum_iD_{\mathrm{KL}}(P_i\|Q_i)=\sum_i\sum_jp_{j|i}\log\frac{p_{j|i}}{q_{j|i}}.
$$
高维相近但低维分开时 $p$ 大、$q$ 小，惩罚很重；高维遥远却在低维拥挤时 $p$ 小、$q$ 大，惩罚较弱，形成 crowding。t-SNE 对 high-dimensional similarities 对称化，并在 low-dimensional space 使用 heavy-tailed Student-$t$，让远点更容易拉开以缓解拥挤。

## [ML22F-3]

### Problem

(4 points) In the two-layer neural-network analysis, write the update of $f_{W^{(t)}}(X)-y$ using $H^{(t)}=Z^{(t)T}Z^{(t)}$. Why cannot convergence be read off directly, and how does the wide-network assumption resolve this?

### Solution

令 $r_t=f_{W^{(t)}}(X)-y$，题目给出的 residual update 是
$$
r_{t+1}=(I-\eta H^{(t)})r_t,\qquad H^{(t)}=Z^{(t)T}Z^{(t)}.
$$
$H^{(t)}$ 随 network weights/activation features 改变，因此 recurrence 不是一个固定矩阵的 power，不能直接用 single spectral-radius calculation 得到 convergence。Sufficiently wide network 中 feature Gram matrix 训练时变化很小，可近似固定为 $H^{(0)}$；若 $H^{(0)}$ 在 residual space 上 positive definite 且 $0<\eta<2/\lambda_{\max}(H^{(0)})$，则 $I-\eta H^{(0)}$ contractive，residual geometric decay。宽度只给出 near-constancy premise，还需要 spectrum 和 step-size 条件。

## [ML22F-4]

### Problem

(3 points) Define the ratio-cut problem. For $k=2$, explain why spectral graph clustering is a relaxation, including the vector $v^A$, the relation $(v^A)^TLv^A=|V|\,\mathrm{RatioCut}(A,\bar A)$, and the second-eigenvector relaxation.

### Solution

对 weighted undirected graph $G=(V,E)$，
$$
\operatorname{RatioCut}(A,\bar A)=\operatorname{cut}(A,\bar A)\left(\frac1{|A|}+\frac1{|\bar A|}\right),\qquad\emptyset\ne A\ne V.
$$
令 $a=|A|,b=|\bar A|,n=|V|$，定义
$$
v_i^A=\begin{cases}\sqrt{b/a},&i\in A,\\-\sqrt{a/b},&i\in\bar A.\end{cases}
$$
则 $v^A\perp\mathbf1$、$\|v^A\|_2^2=n$，跨割边上的平方差为 $n^2/(ab)$，故
$$
(v^A)^TLv^A=|V|\operatorname{RatioCut}(A,\bar A).
$$
两层离散向量的优化是 combinatorial；放宽到所有满足 $v\perp\mathbf1$、$\|v\|_2^2=n$ 的 real vectors 后，Rayleigh quotient 的 minimizer 是 $L$ 的 second-smallest eigenvector（连通图为 Fiedler vector），再 threshold 得近似 cut。

## [ML22F-5]

### Problem

(4 points) Using the differential-privacy framework, explain why a mechanism can promise that a user's expected utility changes little regardless of what the user reports. Relate the bound to $e^{\varepsilon}$ (and $\delta$, if present).

### Solution

若 neighboring inputs $x,y$ 只在 user report 上不同，$(\varepsilon,\delta)$-DP 给出任意 event $S$ 的
$$
\Pr[M(x)\in S]\le e^\varepsilon\Pr[M(y)\in S]+\delta.
$$
若 utility $0\le u(a)\le U_{\max}$，把事件界应用到 level sets $\{a:u(a)\ge t\}$ 并在 $[0,U_{\max}]$ 积分，得到
$$
\mathbb E_{a\sim M(x)}u(a)\le e^\varepsilon\mathbb E_{a\sim M(y)}u(a)+\delta U_{\max}.
$$
交换 $x,y$ 可得 reverse bound。Pure DP（$\delta=0$）下 multiplicative change 至多为 $e^\varepsilon\approx1+\varepsilon$（small $\varepsilon$）；该 utility derivation 限于 nonnegative bounded utility。

## [ML22F-6]

### Problem

(4 points) Given AdaBoost weights $D_t$, weak learners $h_t$, errors $\epsilon_t$, $\alpha_t=\frac12\log((1-\epsilon_t)/\epsilon_t)$, normalization $Z_t$, and $H(x)=\operatorname{sign}(\sum_t\alpha_th_t(x))$, prove
$$
\frac1m\sum_i\mathbf1[H(x_i)\ne y_i]\le\prod_{t=1}^T Z_t.
$$

### Solution

令 $F(x)=\sum_{t=1}^T\alpha_th_t(x)$。若样本 $i$ 被最终 classifier $H=\operatorname{sign}(F)$ 错分，则 $y_iF(x_i)\le0$，所以
$$
\mathbf1[H(x_i)\ne y_i]\le e^{-y_iF(x_i)}.
$$
AdaBoost update 为
$$
D_{t+1}(i)=\frac{D_t(i)e^{-\alpha_ty_ih_t(x_i)}}{Z_t},\qquad D_1(i)=\frac1m.
$$
Unroll 得
$$
D_{T+1}(i)=\frac{e^{-y_iF(x_i)}}{m\prod_{t=1}^TZ_t}.
$$
因此
$$
\begin{aligned}
\frac1m\sum_{i=1}^m\mathbf1[H(x_i)\ne y_i]
&\le\frac1m\sum_i e^{-y_iF(x_i)}\\
&=\left(\prod_{t=1}^TZ_t\right)\sum_iD_{T+1}(i)
=\boxed{\prod_{t=1}^TZ_t},
\end{aligned}
$$
因为 $D_{T+1}$ 是 probability distribution。

## [ML22F-7]

### Problem

(3 points) Let $S=(x_1,\ldots,x_m)$ be vectors in a Hilbert space and
$$
H_2|_S=\{(\langle w,x_1\rangle,\ldots,\langle w,x_m\rangle):\|w\|_2\le1\}.
$$
Prove $\mathcal R(H_2|_S)\le c\max_i\|x_i\|_2/\sqrt m$ for a numerical constant $c$.

### Solution

按 normalized empirical Rademacher complexity，
$$
\begin{aligned}
\mathcal R(H_2|_S)
&=\mathbb E_\sigma\left[\sup_{\|w\|_2\le1}\frac1m\sum_{i=1}^m\sigma_i\langle w,x_i\rangle\right]\\
&=\frac1m\mathbb E_\sigma\left\|\sum_{i=1}^m\sigma_ix_i\right\|_2\\
&\le\frac1m\sqrt{\mathbb E_\sigma\left\|\sum_i\sigma_ix_i\right\|_2^2}\\
&=\frac1m\sqrt{\sum_{i=1}^m\|x_i\|_2^2}\\
&\le\frac{\max_i\|x_i\|_2}{\sqrt m}.
\end{aligned}
$$
上界使用 Jensen/Cauchy--Schwarz；等式使用 independent Rademacher signs 的 $\mathbb E[\sigma_i\sigma_j]=0$（$i\ne j$）和 $1$（$i=j$）。所以该 normalization 下 $c=1$；其他 normalization 只会改变 numerical constant。

## [ML22F-8]

### Problem

(4 points) Let $H$ be finite, $\delta\in(0,1)$, $\epsilon>0$, and $m\ge c\log(|H|/\delta)/\epsilon$. Under realizability, prove that with probability at least $1-\delta$, every ERM hypothesis has loss at most $c'\epsilon$, for numerical constants.

### Solution

Realizability 给出 $h^*\in H$ 的 zero population error，因此任何 ERM 的 empirical error 都为 zero。固定一个 $R_D(h)>\epsilon$ 的坏 hypothesis，它在 size-$m$ i.i.d. sample 上 zero error 的概率为
$$
(1-R_D(h))^m\le e^{-mR_D(h)}<e^{-m\epsilon}.
$$
对有限 $H$ 作 union bound：
$$
\Pr[\exists h\in H:R_D(h)>\epsilon\text{ 且 }\widehat R_S(h)=0]
\le|H|e^{-m\epsilon}.
$$
若
$$
m\ge\frac{\log|H|+\log(1/\delta)}{\epsilon},
$$
右侧至多为 $\delta$。因此以至少 $1-\delta$ 的概率，没有 high-risk hypothesis 能与 sample 完全一致；每个 ERM 的 population loss 至多为 $\epsilon$。所以在题目允许的 numerical constants 中可取 $c=c'=1$。

## [ML22F-9]

### Problem

(4 points) In SVRG, assume $L$-smoothness and $\mu$-strong convexity. At the start of epoch $s$, let $w_0=\tilde w_{s-1}$. Suppose each inner-loop step $t=1,\ldots,m$ satisfies the following one-step bound, where the expectation on the left is over the next stochastic update conditional on the current inner-loop history:
$$
\mathbb E\|w_t-w^*\|_2^2\le \|w_{t-1}-w^*\|_2^2
-2\eta(1-2L\eta)\bigl(f(w_{t-1})-f(w^*)\bigr)
+4L\eta^2\bigl(f(\tilde w_{s-1})-f(w^*)\bigr).
$$
Use Option II from Figure 1: after the inner loop, choose $\tilde w_s$ uniformly at random from $w_0,\ldots,w_{m-1}$. Prove the contraction bound
$$
\mathbb E[f(\tilde w_s)-f(w^*)]\le\left[\frac{1}{\mu\eta(1-2L\eta)m}+\frac{2L\eta}{1-2L\eta}\right]\mathbb E[f(\tilde w_{s-1})-f(w^*)].
$$

### Solution

取 $0<\eta<1/(2L)$，将题给 one-step inequality 对 $t=1,\ldots,m$ 求和，距离项 telescoping，得到
$$
\mathbb E\|w_m-w^*\|^2-\mathbb E\|w_0-w^*\|^2
\le -2\eta(1-2L\eta)\sum_{t=1}^m\mathbb E[f(w_{t-1})-f(w^*)]
+4L\eta^2m\mathbb E[f(\tilde w_{s-1})-f(w^*)].
$$
丢掉非负的 terminal distance。Option II 从 $w_0,\ldots,w_{m-1}$ 均匀抽 snapshot，所以
$$
\mathbb E[f(\tilde w_s)-f(w^*)]
=\frac1m\sum_{t=0}^{m-1}\mathbb E[f(w_t)-f(w^*)].
$$
因此
$$
2\eta(1-2L\eta)\mathbb E[f(\tilde w_s)-f(w^*)]
\le\frac1m\mathbb E\|w_0-w^*\|^2+4L\eta^2\mathbb E[f(\tilde w_{s-1})-f(w^*)].
$$
由 $\mu$-strong convexity 和 warm start $w_0=\tilde w_{s-1}$，
$$
\mathbb E\|w_0-w^*\|^2\le\frac2\mu\mathbb E[f(\tilde w_{s-1})-f(w^*)].
$$
代入并除以 $2\eta(1-2L\eta)$，得到
$$
\mathbb E[f(\tilde w_s)-f(w^*)]
\le\left[\frac{1}{\mu\eta(1-2L\eta)m}+\frac{2L\eta}{1-2L\eta}\right]
\mathbb E[f(\tilde w_{s-1})-f(w^*)],
$$
即所需 contraction bound。

## [ML23M-QA-2]

### Problem

(1 point) Why is the Dartmouth conference called the birth of AI?

### Solution

1956 年 Dartmouth Summer Research Project on Artificial Intelligence 把多位研究者集中到 machine intelligence 的系统讨论中；John McCarthy 与 proposal coauthors 使用并推广 “artificial intelligence” 这一研究议程名称，帮助 AI 作为独立研究领域正式建立。因此它常被称为 AI 的 birth，含义是 field 的 formal launch，并不是说此前完全没有相关思想或研究。

## [ML23M-QA-3]

### Problem

(2 points) Define the empirical distribution.

### Solution

给定 observations $x_1,\ldots,x_n$，empirical distribution 是把总概率质量 $1$ 平均放在 observations 上的 sample-dependent discrete distribution：
$$
\widehat P_n=\frac1n\sum_{i=1}^n\delta_{x_i},
$$
其中 $\delta_{x_i}$ 是集中在 $x_i$ 的 point mass。若某个 value 重复出现，其 probability mass 按 frequency 累积，因此经验概率等于 sample frequency。

## [ML23M-QA-4]

### Problem

(2 points) What is the difference between test loss and population loss?

### Solution

对固定 predictor $h$，population loss 是真实数据分布 $D$ 下的期望损失：
$$
R_D(h)=\mathbb E_{z\sim D}[\ell(h,z)]
$$
test loss 是在独立留出测试集 $S_{test}=\{z_i\}_{i=1}^m$ 上计算的有限样本平均：
$$
\widehat R_{S_{test}}(h)=\frac{1}{m}\sum_{i=1}^m\ell(h,z_i)
$$
因此，population loss 是总体风险，test loss 是对它的 empirical estimate，二者不应混同。若测试样本 i.i.d. 地来自 $D$，且测试集在模型训练和选择后仍保持独立，那么对固定的 $h$ 有 $\mathbb E[\widehat R_{S_{test}}(h)]=R_D(h)$；不过有限测试集仍会产生 sampling fluctuation。若反复依据 test loss 调参或选模型，测试集便不再独立，平均值会产生 selection bias。

## [ML23M-QA-8]

### Problem

(1 point) What is Mechanical Turk?

### Solution

Amazon Mechanical Turk 是一个 online crowdsourcing marketplace：requesters 发布小型 Human Intelligence Tasks (HITs)，human workers 有偿完成这些任务。机器学习中，它常用于收集 labels、judgments 和内容审核结果，尤其适合自动化程序难以可靠完成的人工判断。

## [ML23M-QA-9]

### Problem

(2 points) Compare explicit and implicit regularization under the classical and modern views of overfitting.

### Solution

Explicit regularization 在 training objective 中显式加入 penalty 或 constraint，例如 $L_2$ norm penalty，以控制 effective model complexity。经典 overfitting 观点强调 model capacity 与 sample size 的权衡，因而用显式约束抑制对 noise 的拟合。现代观点指出 overparameterized model 也可能插值 training data 后仍有良好 generalization；optimization algorithm、initialization、architecture 和 data structure 会产生 implicit regularization，偏好某些插值解。前者写在 objective 中，后者来自 learning procedure；二者都会影响解和泛化，但都不对任意 distribution 提供无条件保证。

## [ML23M-QA-11]

### Problem

(2 points) For what kind of data is PCA not very useful for dimension reduction?

### Solution

PCA 是 unsupervised 的 linear projection，主要保留 high-variance directions。因此，当数据的低维结构位于 strongly nonlinear manifold、不能由一个 linear subspace 表示时，PCA 可能无法保留邻域或流形结构。即使几何结构近似线性，若 downstream task 的判别信息位于 low-variance direction，PCA 也可能把重要信息丢掉；所以它不是对所有数据都有效的 dimension reducer。

## [ML23M-QA-12]

### Problem

(2 points) What is a zeroth-order method?

### Solution

Zeroth-order（derivative-free）method 只使用 objective 的 function-value evaluations，不直接获得或使用 gradients、Hessians。Random search 和 Nelder--Mead 是例子；finite-difference method 也能仅由函数值估计下降方向。它适用于 black-box、nondifferentiable 或 gradient 获取代价很高的 objective，但 function-evaluation noise 和 high dimension 往往使查询次数显著增加。

## [ML23M-QA-14]

### Problem

(2 points) Why is gradient descent essentially a greedy algorithm?

### Solution

GD 的每次 update 都来自当前位置的 local first-order approximation：
$$
f(w+d)\approx f(w)+\langle\nabla f(w),d\rangle.
$$
在 unit directions 中，$-\nabla f(w)/\|\nabla f(w)\|$ 给出最大的 instantaneous decrease。GD 只根据当前 gradient 和选定的 step size 向该方向走一步，不比较远处区域，也不规划 future iterates，因此是 local、逐步的 greedy optimization。对 nonconvex objective，这种局部贪心不保证得到 global optimum。

## [ML23M-QA-16]

### Problem

(2 points) State the SGD algorithm and update rule.

### Solution

对 finite-sum objective $F(w)=\frac1n\sum_{i=1}^n f_i(w)$，SGD 初始化 $w_0$。第 $t$ 步抽取一个 example 或一个 mini-batch，构造随机 gradient estimate $g_t$，并更新
$$
w_{t+1}=w_t-\eta_t g_t,
$$
其中单样本时 $g_t=\nabla f_{i_t}(w_t)$，mini-batch 时取批内 gradient average。若 index uniform sampling，则
$$
\mathbb E[g_t\mid w_t]=\nabla F(w_t),
$$
即 estimator 对当前 full gradient 无偏；step size $\eta_t$ 可以是 constant，也可以按 iteration schedule 衰减。

## [ML23M-QA-17]

### Problem

(3 points) State the convergence rates of SGD/GD for a convex smooth function.

### Solution

对 convex、$L$-smooth 且未额外假设 strong convexity 的 objective，basic GD 取 $\eta\le1/L$ 时有 $O(1/T)$ 的 objective-suboptimality rate，例如
$$
f(w_T)-f(w^*)\le\frac{L\|w_0-w^*\|_2^2}{2T}
$$
对 convex SGD，若 stochastic gradients 无偏且 variance bounded，使用 averaged iterate 并取 $\eta=O(T^{-1/2})$，可得 expected suboptimality 的标准 $O(T^{-1/2})$ rate。这是非强凸、未加速时的 baseline；strong convexity 或 acceleration 会改变 convergence rate，不能在题面未给定时混入上述结论。

## [ML23M-QA-18]

### Problem

(3 points) State the SVRG algorithm.

### Solution

令 $F(w)=\frac1n\sum_{i=1}^n f_i(w)$。一次 SVRG epoch 可按以下步骤进行：

1. 选取 snapshot $\tilde w$，计算 full gradient $\tilde\mu=\nabla F(\tilde w)$。
2. 令 $w_0=\tilde w$。对 $t=1,\ldots,m$，uniformly sample $i_t$，构造 control-variate estimator 并更新
$$
v_t=\nabla f_{i_t}(w_{t-1})-\nabla f_{i_t}(\tilde w)+\tilde\mu,
\qquad w_t=w_{t-1}-\eta v_t.
$$
3. 将 inner loop 的输出作为下一轮 snapshot，例如 $w_m$、uniformly sampled 的某个 $w_t$，或 averaged iterate variant 的平均值。

由于同一个 $i_t$ 出现在两个 component gradients 中，
$$
\mathbb E_{i_t}[v_t\mid w_{t-1}]=\nabla F(w_{t-1}).
$$
当 $w_{t-1}$ 接近 $\tilde w$ 时，control variate 会抵消大部分共同波动，使 estimator 的 variance 减小。

## [ML23M-QA-19]

### Problem

(3 points) State the perceptron algorithm and its loss function.

### Solution

二分类标签取 $y_i\in\{-1,+1\}$，初始化 $w=0$，反复扫描 labeled examples。若某样本的 signed margin 满足 $y_i\langle w,x_i\rangle\le0$，即错分或恰在 decision boundary 上，则更新
$$
w\leftarrow w+y_i x_i.
$$
对应的 perceptron loss 为
$$
\ell_{\mathrm{perc}}(w;(x,y))=\max\{0,-y\langle w,x\rangle\}.
$$
正 signed margin 的正确分类样本 loss 为零；signed margin 非正时 loss 按线性方式惩罚。该更新推动错误样本的 margin 变正，但不等同于显式最大化 geometric margin。

## [ML23M-QA-24]

### Problem

(3 points) State the inequality in the nonlinear compressed-sensing theorem and explain its three right-hand terms.

### Solution

ML23M 考卷 TXT 只保留了 recall prompt，没有给出定理 display；matching course cheat sheet 印出的逼近项是 $G(z^*-x^*)$。但若 $G:\mathbb R^k\to\mathbb R^n$、$z^*\in\mathbb R^k$ 且 $x^*\in\mathbb R^n$，该写法维度不一致。因此下面明确采用维度一致、也是标准 generative-model recovery theorem 所需的 $G(z^*)-x^*$；这是对 source printing error 的合理修正，而非声称原题印刷式本身正确。

设固定的 $d$-layer ReLU generator $G:\mathbb R^k\to\mathbb R^n$，measurement matrix $A\in\mathbb R^{m\times n}$ 的 entries 独立为 Gaussian、variance 为 $1/m$，观测为 $y=Ax^*+\eta$，并且 $m=O(kd\log n)$。若 $\hat z$ 对 latent-code objective $\|y-AG(z)\|_2$ 的最小值只差 additive optimization tolerance $\epsilon$，则以至少 $1-e^{-\Omega(m)}$ 的概率有
$$
\|G(\hat z)-x^*\|_2
\le 6\min_{z^*\in\mathbb R^k}\|G(z^*)-x^*\|_2+3\|\eta\|_2+2\epsilon.
$$
右侧三项依次为：$x^*$ 到 generator range 的 best approximation error；观测中的 measurement noise；以及 latent-code optimization 没有被精确求解所产生的 optimization error。题面未保留该不等式，因此上述公式与系数按匹配课程材料和维度一致性解释。

## [ML23M-QA-26]

### Problem

(3 points) Write the hard-margin SVM program.

### Solution

对 linearly separable training data $(x_i,y_i)$，其中 $y_i\in\{-1,+1\}$，hard-margin SVM 的 primal program 是
$$
\boxed{\min_{w,b}\;\frac12\|w\|_2^2\quad\text{subject to}\quad y_i(w^Tx_i+b)\ge1,\quad i=1,\ldots,n.}
$$
把每个样本的 functional margin 归一化为至少 $1$ 后，最小化 $\|w\|_2^2/2$ 等价于最大化 geometric margin。若数据在当前 feature space 中不可线性分割，该约束系统不可行，这时应改用 soft-margin SVM。

## [ML23M-QA-28]

### Problem

(3 points) What is the kernel trick for SVM?

### Solution

SVM 的 dual 只通过 training examples 的 inner products 交互。若存在 feature map $\phi$ 使
$$
K(x,z)=\langle\phi(x),\phi(z)\rangle
$$
且 $K$ 是合法的 positive-semidefinite kernel，就可以在 dual 中把每个显式的 feature-space inner product $\langle\phi(x_i),\phi(x_j)\rangle$ 替换为 kernel evaluation $K(x_i,x_j)$。这样无需构造可能极高维甚至 infinite-dimensional 的 $\phi(x)$，却得到 feature-space linear classifier 对应的 input-space nonlinear decision boundary。代价是需要计算和存储 kernel matrix；当样本数很大时，这一代价未必比显式 feature computation 更小。

## [ML23M-QA-29, ML24F-SAI-22]

### Problem

(3 points) State Mercer's theorem.

### Solution

在经典 Mercer theorem 的条件下，定义域是 compact，kernel $K$ continuous、symmetric 且 positive semidefinite，并配有 suitable measure。此时存在非负 eigenvalues $\lambda_j$ 与相应 eigenfunctions $\psi_j$，使
$$
K(x,z)=\sum_j\lambda_j\psi_j(x)\psi_j(z),\qquad \lambda_j\ge0.
$$
因此 $K$ 可以解释为某个 feature map 的 inner product：$K(x,z)=\langle\phi(x),\phi(z)\rangle$。等价的机器学习检验是：任意有限样本 $x_1,\ldots,x_m$ 形成的 Gram matrix $[K(x_i,x_j)]$ 都必须 positive semidefinite。compactness、continuity 等条件属于经典谱展开定理；不能据此把任意 similarity function 都当作 kernel。

## [ML23M-QA-32]

### Problem

(4 points) State Massart's lemma and explain its meaning.

### Solution

Massart finite-class lemma：若有限集合 $V\subset\mathbb R^m$ 满足 $|V|=N$ 且对每个 $v\in V$ 有 $\|v\|_2\le R$，而 $\sigma=(\sigma_1,\ldots,\sigma_m)$ 的 coordinates 是 independent Rademacher signs，则
$$
\mathbb E_\sigma\left[\max_{v\in V}\langle\sigma,v\rangle\right]
\le R\sqrt{2\log N}.
$$
若把有限 hypothesis class 在样本上的 bounded loss vectors 代入并除以 $m$，可得到 empirical Rademacher complexity 的量级上界 $O(\sqrt{\log N/m})$。这说明 finite class 与 random labels 的最大相关性只按 $\sqrt{\log N}$ 增长，而不是按 $N$ 线性增长；因此 class size 通过 logarithm 项进入 generalization bound。

## [ML23M-2]

### Problem

(6 points) For an $L$-smooth convex function, use
$$
f(w_{i+1})\le f(w_i)-\frac{1}{2L}\|\nabla f(w_i)\|^2,
\qquad f(w_i)\le f(w^*)+\langle\nabla f(w_i),w_i-w^*\rangle
$$
to prove
$$
f(w_{i+1})\le f(w^*)+\frac{1}{2L}\|w_i-w^*\|^2-\frac{1}{2L}\|w_{i+1}-w^*\|^2.
$$

### Solution

当前题单中的 premise 和 target 都写成了 $1/(2L)$，但原始 ML23M midterm 使用 step size $\eta$：descent premise 是 $f(w_{i+1})\le f(w_i)-\frac\eta2\|g_i\|^2$，目标势差系数应为 $1/(2\eta)$。在标准 update 下，按 source-consistent notation 令 $g_i=\nabla f(w_i)$、$w_{i+1}=w_i-\eta g_i$。由 convexity 与给定 descent inequality，
$$
f(w_{i+1})\le f(w^*)+\langle g_i,w_i-w^*\rangle-\frac\eta2\|g_i\|_2^2.
$$
又因为 $w_{i+1}-w^*=(w_i-w^*)-\eta g_i$，有平方范数恒等式
$$
\|w_i-w^*\|_2^2-\|w_{i+1}-w^*\|_2^2
=2\eta\langle g_i,w_i-w^*\rangle-\eta^2\|g_i\|_2^2.
$$
两边除以 $2\eta$ 并代回上式，得到 source 中应有的结论
$$
\boxed{f(w_{i+1})\le f(w^*)+\frac{1}{2\eta}\bigl(\|w_i-w^*\|_2^2-\|w_{i+1}-w^*\|_2^2\bigr).}
$$
因此，若把当前 Problem 中的 $1/(2L)$ 按字面理解，除非另有步长与常数约定，该系数并不是由所给 premise 推出的；这里保留这一 transcription caveat，而不静默改变题面。

## [ML23M-3]

### Problem

(6 points) Let $W$ be an $(\varepsilon,2s)$-RIP matrix, $y=Wx$, $x^*=\arg\min_{v:Wv=y}\|v\|_1$, and $h=x^*-x$. Let $T_0$ contain the largest $s$ entries of $x$, $T_1$ the largest $s$ entries of $h_{T_0^c}$, and define $T_{0,1}=T_0\cup T_1$ and subsequent blocks similarly. Prove
$$
\|Wh_{T_{0,1}}\|_2^2\le 2\varepsilon\|h_{T_{0,1}}\|_2\sum_{j\ge2}\|h_{T_j}\|_2.
$$

### Solution

由 $x^*$ 与 $x$ 可行且满足相同观测，$Wx^*=Wx$，所以 $Wh=0$。于是
$$
Wh_{T_{0,1}}=-\sum_{j\ge2}Wh_{T_j},
$$
从而
$$
\|Wh_{T_{0,1}}\|_2^2
=-\sum_{j\ge2}\langle Wh_{T_0}+Wh_{T_1},Wh_{T_j}\rangle.
$$
$T_0,T_1,T_j$ 的大小都至多为 $s$，且它们按定义互不相交。对每个 $j\ge2$，将 inner product 拆成 $(T_0,T_j)$ 与 $(T_1,T_j)$ 两项；每一对向量的 union support 大小至多 $2s$，因此 $(\varepsilon,2s)$-RIP 的 almost-orthogonality consequence 给出
$$
\left|\langle Wh_{T_0}+Wh_{T_1},Wh_{T_j}\rangle\right|
\le \varepsilon\bigl(\|h_{T_0}\|_2+\|h_{T_1}\|_2\bigr)\|h_{T_j}\|_2.
$$
求和并使用
$$
\|h_{T_0}\|_2+\|h_{T_1}\|_2
\le2\|h_{T_{0,1}}\|_2
$$
即可得到
$$
\|Wh_{T_{0,1}}\|_2^2
\le2\varepsilon\|h_{T_{0,1}}\|_2\sum_{j\ge2}\|h_{T_j}\|_2.
$$

## [ML23M-5]

### Problem

(6 points) In the proof relating representativeness and Rademacher complexity, prove
$$
\mathbb E_{S,S'}\sup_{f\in F}\sum_{i=1}^m(f'(z_i)-f'(z_i'))
=\mathbb E_{S,S',\sigma}\sup_{f\in F}\sum_{i=1}^m\sigma_i(f'(z_i)-f'(z_i')),
$$
where $S,S'$ are independent samples and $\sigma_i$ are Rademacher variables.

### Solution

固定任意 Rademacher vector $\sigma$。对所有满足 $\sigma_i=-1$ 的 coordinate，交换样本对 $z_i$ 与 $z_i'$；因为 $S,S'$ 独立且同分布，这些 pairwise swaps 不改变整组 $(S,S')$ 的 joint law。交换后
$$
f'(z_i)-f'(z_i')\quad\longmapsto\quad
\sigma_i\bigl(f'(z_i)-f'(z_i')\bigr).
$$
因此，对每个固定的 $\sigma$，右侧以 $f\in F$ 为 index 的 random process 与左侧 process 同分布。对两者取 supremum 不改变分布，再对样本与 Rademacher variables 取 expectation，得到
$$
\mathbb E_{S,S'}\sup_{f\in F}\sum_{i=1}^m(f'(z_i)-f'(z_i'))
=\mathbb E_{S,S',\sigma}\sup_{f\in F}\sum_{i=1}^m\sigma_i(f'(z_i)-f'(z_i')).
$$

## [ML24M-1]

### Problem

(56 points) Question-answering: (1) difference between classification and regression; (2) for a smooth function, give the lower and upper bounds at a point from $f(x_0),\nabla f(x_0)$; (3) difference between compressed sensing and linear regression; (4) for the SAG update
$$
w^{k+1}=w^k-\eta\left[\frac{f_j'(w^k)-f_j'(\phi_j^k)}n+\frac1n\sum_{i=1}^n f_i'(\phi_i^k)\right]
$$
with $\phi_j^{k+1}=w^k$ and unchanged other $\phi_i$, decide whether SAG is an SGD method and prove/explain; (5) from
$$
\mathbb E f(w_{i+1})\le f(w^*)+\frac{1}{2\eta}\mathbb E(\|w_i-w^*\|^2-\|w_{i+1}-w^*\|^2)+\eta\sigma^2
$$
derive an upper bound for $\mathbb E f(\bar w_t)$; (6) state SVRG with pseudocode; (7) continue the linear-coupling telescoping inequality to show the $1/T^2$ rate; (8) give the non-convex matrix-completion objective and explain its non-convexity; (9) define a strict saddle and a flat saddle and distinguish them; (10) state the no-free-lunch theorem; (11) determine whether a class with 100 hypotheses is agnostic PAC learnable and justify; (12) give a non-PAC-learnable hypothesis class and explain; (13) explain why cross-entropy is equivalent to KL divergence for loss design; (14) state the compressed-sensing measurement bound in terms of sparsity $s$, dimension $d$, failure probability $\delta$, and error $\epsilon$; (15) for differentiable convex $f$, prove $f(x')\ge f(x)+\nabla f(x)^T(x'-x)$.

### Solution

1. **Classification 与 regression。** Classification 预测离散 label，regression 预测 real-valued response（也可以是 response vector）。核心区别是 output space 与对应的 loss/预测目标不同。

2. **Smoothness bounds。** 若 $\nabla f$ 是 $L$-Lipschitz，则对任意 $x$ 有
$$
f(x_0)+\langle\nabla f(x_0),x-x_0\rangle-\frac L2\|x-x_0\|_2^2
\le f(x)\le
f(x_0)+\langle\nabla f(x_0),x-x_0\rangle+\frac L2\|x-x_0\|_2^2.
$$
这表示以 $f(x_0)$ 和 $\nabla f(x_0)$ 给出的 first-order Taylor approximation 为中心，remainder 的绝对值至多为 $L\|x-x_0\|_2^2/2$。若 $f$ 还 convex，则 tangent plane 另外给出下界
$$
f(x)\ge f(x_0)+\langle\nabla f(x_0),x-x_0\rangle.
$$

3. **Compressed sensing 与 linear regression。** Compressed sensing 观测 $y=Ax$，measurement matrix $A$ 主要为 recovery 设计，并利用未知 signal $x$ 的 sparsity 或 compressibility，通常允许 underdetermined system。Linear regression 则从 input--output examples 估计用于 prediction 的 coefficients；sparsity 可以作为额外 modeling assumption 或 regularizer，但不是其定义性结构。

4. **SAG 是否是 SGD。** 若按课程中 SGD 的定义，update direction 必须是当前 full gradient 的 unbiased stochastic estimate，则题中的 SAG 一般不是 SGD。SAG 保存 component gradients 在旧点 $\phi_i^k$ 的值；因此即使只重新计算一个 $j$ 的 gradient，conditioning on history 后其期望也不通常等于 $\nabla F(w^k)$。假设 $j$ uniform sampling，题面 bracket 的期望为
$$
\frac1{n^2}\sum_{j=1}^n\nabla f_j(w^k)
+\frac{n-1}{n^2}\sum_{i=1}^n\nabla f_i(\phi_i^k),
$$
而不是
$$
\nabla F(w^k)=\frac1n\sum_{j=1}^n\nabla f_j(w^k)
$$
（除非 stale gradients 恰好满足特殊关系）。所以 SAG 是带 stored gradients 的 variance-reduced incremental method；“每步只计算一个 fresh component”本身不足以把它称为 SGD。

5. **Averaged SGD bound。** 将题给不等式对 $i=0,\ldots,t-1$ 求和并取 expectation，距离平方项 telescopes。令
$$
\bar w_t=\frac1t\sum_{i=1}^t w_i.
$$
由 convexity，$f(\bar w_t)\le t^{-1}\sum_{i=1}^t f(w_i)$，因此在固定 step size $\eta$ 下
$$
\begin{aligned}
\mathbb E f(\bar w_t)
&\le \frac1t\sum_{i=0}^{t-1}\mathbb E f(w_{i+1})\\
&\le f(w^*)+\frac{\|w_0-w^*\|_2^2}{2\eta t}+\eta\sigma^2.
\end{aligned}
$$
这里使用了题给的 variance term $\eta\sigma^2$ 以及 averaged iterate 所需的 convexity。

6. **SVRG。** 对 $F(w)=n^{-1}\sum_{i=1}^n f_i(w)$，一个 epoch 可以写成：
```text
输入 snapshot tilde_w、step size eta、inner length m
full_grad = (1/n) sum_i grad f_i(tilde_w)
w_0 = tilde_w
for t = 0,...,m-1:
    uniform sample i_t from {1,...,n}
    v_t = grad f_{i_t}(w_t) - grad f_{i_t}(tilde_w) + full_grad
    w_{t+1} = w_t - eta v_t
选择一个 inner iterate（或在相应分析下选择 last iterate）作为下一个 snapshot
```
同一个 sampled index 同时出现在两个 component gradients 中，所以
$$
\mathbb E[v_t\mid w_t]=\nabla F(w_t).
$$
该 control variate 使 $w_t$ 接近 snapshot 时的 gradient variance 减小。

7. **题面给出的 linear coupling inequality。** 令 $\Delta_0=f(y_0)-f(x^\star)$，并假设 $V_{x_0}(x^\star)\le\Theta$、$V_{x_T}(x^\star)\ge0$。对题面 supplied inequality 求和并使用 convexity，可得到
$$
f(\bar x)-f(x^\star)
\le \frac{\alpha L\Delta_0+\Theta/\alpha}{T}.
$$
对固定 $\alpha$ 这是 $O(1/T)$；即便只优化常数 $\alpha$，仍是 $O(1/T)$。因此题面当前给出的 inequality 本身不能推出 $O(1/T^2)$。若目标确实是 accelerated $1/T^2$ rate，还需要 step-size schedule、更强的 per-iteration inequality 或另一个 linking relation；不能在缺少这些条件时补出该结论。

8. **Non-convex matrix completion objective。** 令 $P_\Omega$ 只保留 observed entries，一个标准 factorized objective 是
$$
\min_{U\in\mathbb R^{n\times r},\,V\in\mathbb R^{m\times r}}
\frac12\|P_\Omega(UV^T-M)\|_F^2.
$$
它对 $(U,V)$ 联合非 convex，因为 $UV^T$ 是 bilinear product；固定 $U$ 或固定 $V$ 时分别是另一个 factor 的 least-squares 问题，但这不推出 joint convexity。

9. **Strict saddle 与 flat saddle。** Strict saddle 是 stationary point，其 Hessian 同时具有 positive 与 negative eigenvalues，因此存在 negative-curvature direction。Flat saddle 是 saddle point，其 Hessian 可以 positive semidefinite 但含 zero eigenvalue，且该点并非 local minimum。前者的二阶信息已经显示下降方向；后者在 zero-curvature direction 上仅靠 Hessian 看不出 descent，需要更高阶结构或其他假设。

10. **No-free-lunch theorem。** 课程 notes 的一个 finite-domain 版本是：对任意 binary-classification learner $A$，若 sample size $m\le|X|/2$，存在一个 distribution $D$ 及其 zero-error target $f:X\to\{0,1\}$，使得以至少 $1/7$ 的概率（对 $S\sim D^m$）learner 的 population error 至少为 $1/8$。因此，若不限制 target/distribution class，就不存在对所有 distributions 都保证低风险的 universal learner。

11. **100 个 hypotheses。** 是。按 usual binary classification 与 $0$--$1$ loss，有限 hypothesis class 是 agnostic PAC learnable，例如使用 ERM；其 sample complexity 的典型量级为
$$
O\left(\frac{\log|H|+\log(1/\delta)}{\epsilon^2}\right).
$$
这里 $|H|=100$，所以复杂度中只出现常数 $\log100$。

12. **Non-PAC-learnable class。** 取 infinite domain $X$，令
$$
H=\{\mathbf1_A:A\subseteq X\},
$$
即包含 $X$ 上所有 binary labelings 的 hypothesis class。它能 shatter $X$ 的每个 finite subset，所以 $\operatorname{VCdim}(H)=\infty$，因而在 $0$--$1$ loss 下不是 distribution-free PAC learnable。

13. **Cross-entropy 与 KL divergence。** 对固定 target distribution $P$ 和 model distribution $Q$，有
$$
H(P,Q)=H(P)+D_{\mathrm{KL}}(P\|Q).
$$
其中 $H(P)$ 与 model parameters 无关。因此对 $Q$ 设计和最小化 loss 时，minimize cross-entropy 与 minimize $D_{\mathrm{KL}}(P\|Q)$ 具有相同的 optimizer。

14. **Compressed-sensing measurement bound。** 本地 course cheatsheet 印出的 sufficient condition 是
$$
n\ge100\,\frac{s\log(40d/(\delta\varepsilon))}{\varepsilon},
$$
它保证 Gaussian matrix 以至少 $1-\delta$ 的概率成为 $(\varepsilon,s)$-RIP。这里 $s$ 是 sparsity、$d$ 是 ambient dimension、$\delta$ 是 failure probability、$\varepsilon$ 是 RIP error。该 source 使用 $\varepsilon^{-1}$，不同于常见 Gaussian RIP 的 $\varepsilon^{-2}$ scaling；现有材料无法判断是课程公式的约定还是 typo，因此应保留这一 source caveat，而不擅自改写。

15. **Convex function 的一阶不等式。** 令 $d=x'-x$。对 $0<\lambda\le1$，convexity 给出
$$
f(x+\lambda d)\le(1-\lambda)f(x)+\lambda f(x').
$$
整理得
$$
f(x')\ge f(x)+\frac{f(x+\lambda d)-f(x)}{\lambda}.
$$
令 $\lambda\downarrow0$，由 differentiability，差商趋于 $\langle\nabla f(x),d\rangle$，于是
$$
f(x')\ge f(x)+\langle\nabla f(x),x'-x\rangle.
$$

## [ML24M-2]

### Problem

(8 points) Intuition of sticks. In the compressed-sensing proof, let $x$ be the unknown signal and $x^*$ its feasible $\ell_1$-minimizing reconstruction, so $\|x^*\|_1\le\|x\|_1$; set $h=x^*-x$. Let $s$ denote the sparsity level. The set $T_0$ indexes the $s$ largest coordinates of $x$ in absolute value; $T_1,T_2,\ldots$ are successive size-$s$ blocks of the remaining coordinates, ordered by decreasing $|h_i|$. Let $x_s$ be a best $s$-sparse approximation of $x$ in $\ell_1$ error. Prove
$$
\|h_{T_0^c}\|_1\le\|h_{T_0}\|_1+2\|x-x_s\|_1.
$$

### Solution

在标准 compressed-sensing setup 中，原信号 $x$ 对 measurement constraint 可行，而 $x^*$ 是 feasible set 上的 $\ell_1$ minimizer。令 $h=x^*-x$，则
$$
\|x+h\|_1=\|x^*\|_1\le\|x\|_1.
$$
保留 $x$ 的 $s$ 个最大绝对值坐标，取 $x_s=x_{T_0}$，于是 $\|x-x_s\|_1=\|x_{T_0^c}\|_1$。按 $T_0$ 与 $T_0^c$ 分解，并分别使用 reverse triangle inequality，
$$
\begin{aligned}
\|x\|_1&\ge\|x+h\|_1\\
&=\|x_{T_0}+h_{T_0}\|_1+\|x_{T_0^c}+h_{T_0^c}\|_1\\
&\ge\|x_{T_0}\|_1-\|h_{T_0}\|_1+\|h_{T_0^c}\|_1-\|x_{T_0^c}\|_1.
\end{aligned}
$$
又 $\|x\|_1=\|x_{T_0}\|_1+\|x_{T_0^c}\|_1$，移项得到
$$
\|h_{T_0^c}\|_1\le\|h_{T_0}\|_1+2\|x_{T_0^c}\|_1
=\|h_{T_0}\|_1+2\|x-x_s\|_1.
$$

## [ML24M-4]

### Problem

(8 points) Mirror descent guarantee. With
$$
 x_{k+1}=\operatorname{Mirr}_{x_k}(\alpha\nabla f(x_k)),\qquad \operatorname{Mirr}_x(\xi)=\arg\min_y\{V_x(y)+\langle\xi,y-x\rangle\},
$$
and a Bregman divergence strongly convex with respect to $\|\cdot\|_p$, prove for every $u$
$$
\alpha(f(x_k)-f(u))\le\frac{\alpha^2}{2}\|\nabla f(x_k)\|_q^2+V_{x_k}(u)-V_{x_{k+1}}(u),\qquad 1/p+1/q=1.
$$

### Solution

令 $g_k=\nabla f(x_k)$。mirror step 的 optimality condition 给出三点不等式
$$
\alpha\langle g_k,x_{k+1}-u\rangle
\le V_{x_k}(u)-V_{x_k}(x_{k+1})-V_{x_{k+1}}(u).
$$
由 convexity，$f(x_k)-f(u)\le\langle g_k,x_k-u\rangle$，并分解为
$$
\langle g_k,x_k-u\rangle
=\langle g_k,x_{k+1}-u\rangle+\langle g_k,x_k-x_{k+1}\rangle.
$$
若 $V_{x_k}$ 关于 $\|\cdot\|_p$ 是 1-strongly convex，则
$$
V_{x_k}(x_{k+1})\ge\frac12\|x_{k+1}-x_k\|_p^2.
$$
利用 Hölder 与 Young inequality，
$$
\begin{aligned}
\alpha\langle g_k,x_k-x_{k+1}\rangle-V_{x_k}(x_{k+1})
&\le\alpha\|g_k\|_q\|x_k-x_{k+1}\|_p-\frac12\|x_k-x_{k+1}\|_p^2\\
&\le\frac{\alpha^2}{2}\|g_k\|_q^2.
\end{aligned}
$$
将这些不等式合并，得到
$$
\alpha(f(x_k)-f(u))
\le\frac{\alpha^2}{2}\|\nabla f(x_k)\|_q^2+V_{x_k}(u)-V_{x_{k+1}}(u),
\qquad \frac1p+\frac1q=1.
$$
若 strong-convexity modulus 是 $\sigma$ 而不是 $1$，对应的 gradient term 系数为 $\alpha^2/(2\sigma)$。

## [ML24M-Advanced-1]

### Problem

(10 points) Let $f$ be $\mu$-strongly convex with $L$-Lipschitz gradients. Prove, for all $x,y$,
$$
f(x)\ge f(y)+\langle f'(y),x-y\rangle+\frac{\|f'(x)-f'(y)\|^2}{2(L-\mu)}+\frac{L\mu\|y-x\|^2}{2(L-\mu)}+\frac{\mu\langle f'(x)-f'(y),y-x\rangle}{L-\mu}.
$$

### Solution

假设 $L>\mu$，定义
$$
g(x)=f(x)-\frac\mu2\|x\|_2^2.
$$
强凸性使 $g$ convex，且其 gradient 的 Lipschitz constant 为 $L-\mu$。对 convex、$(L-\mu)$-smooth 的 $g$ 使用 gradient-difference interpolation inequality：
$$
g(x)\ge g(y)+\langle\nabla g(y),x-y\rangle+
\frac{\|\nabla g(x)-\nabla g(y)\|_2^2}{2(L-\mu)}.
$$
令 $d=x-y$、$r=\nabla f(x)-\nabla f(y)$。因为
$$
\nabla g(x)-\nabla g(y)=r-\mu d,
$$
代回 $g$ 并展开得到
$$
\begin{aligned}
f(x)-f(y)-\langle\nabla f(y),d\rangle
&\ge\frac\mu2\|d\|_2^2+\frac{\|r-\mu d\|_2^2}{2(L-\mu)}\\
&=\frac{\|r\|_2^2}{2(L-\mu)}
+\frac{L\mu}{2(L-\mu)}\|d\|_2^2
-\frac\mu{L-\mu}\langle r,d\rangle.
\end{aligned}
$$
最后将 $d=x-y$ 代回，$-\langle r,d\rangle=\langle\nabla f(x)-\nabla f(y),y-x\rangle$，于是得到题目中的 inequality。$L=\mu$ 时题目分母没有定义，因此必须单独处理或排除。

## [ML24M-Advanced-2]

### Problem

For the positive-definite quadratic $f(x)=\frac12x^THx+c^Tx+b$, give a tight convergence analysis of Newton's method with update $x_{new}=x-H^{-1}\nabla f(x)$. (The source notes that it converges in exactly one step.)

### Solution

梯度为
$$
\nabla f(x)=Hx+c.
$$
由于 $H$ positive definite，唯一 minimizer 满足 $Hx+c=0$，即
$$
x^*=-H^{-1}c.
$$
Newton update 使用的 Hessian 正好是常数矩阵 $H$，所以从任意初值出发
$$
x_{\mathrm{new}}=x-H^{-1}(Hx+c)=-H^{-1}c=x^*.
$$
因此该 quadratic 的 Newton method 恰好一步收敛。这个界是 tight 的：从非最优初值出发，零步不可能到达 minimizer。常数项 $b$ 不影响 gradient 或 update。

## [ML24M-Advanced-3]

### Problem

(10 points) If $d=\max\{\mathrm{VCdim}(H_1),\mathrm{VCdim}(H_2)\}$, prove $\mathrm{VCdim}(H_1\cup H_2)\le2d+1$. Determine whether this bound is tight and prove the claim.

### Solution

设某个 $m$-point set 被 $H_1\cup H_2$ shatter。它的每一种 labeling 至少由两个 hypothesis classes 之一实现，因此
$$
2^m\le\Pi_{H_1}(m)+\Pi_{H_2}(m),
$$
其中 $\Pi_H(m)$ 是 growth function。令 $d=\max\{\operatorname{VCdim}(H_1),\operatorname{VCdim}(H_2)\}$。由 Sauer lemma，当 $m\ge d$ 时
$$
\Pi_{H_1}(m)+\Pi_{H_2}(m)\le2\sum_{i=0}^d{m\choose i}.
$$
取 $m=2d+2$，利用 binomial coefficients 的 symmetry 可得
$$
2\sum_{i=0}^d{m\choose i}<2^m;
$$
更大的 $m$ 也不可能被 shatter。因此 $m\le2d+1$，即
$$
\operatorname{VCdim}(H_1\cup H_2)\le2d+1.
$$

该 bound 是 tight 的。令 domain $X$ 有 $2d+1$ 个点，取 $H_1$ 为 $X$ 中所有大小至多 $d$ 的 subsets，取 $H_2$ 为所有大小至少 $d+1$ 的 subsets。每个 class 都能 shatter 任意 $d$ 个点，但不能 shatter $d+1$ 个点，所以两者 VC dimension 都是 $d$。对 $X$ 的任意 subset，要么其大小至多 $d$、属于 $H_1$，要么其大小至少 $d+1$、属于 $H_2$；故 $H_1\cup H_2=2^X$，能够 shatter 全部 $2d+1$ 个点。

## [ML24M-Advanced-4]

### Problem

(10 points) Let $X\in\mathbb R^{n\times d}$ have full row rank with $n<d$, $y\in\mathbb R^n$, and $L(w)=\frac1{2n}\|Xw-y\|^2$. Starting from $w_0=0$, analyze the gradient-descent iterates $w_{t+1}=w_t-\eta_t\nabla L(w_t)$ and prove the claims stated in the source about implicit regularization. The original exam statement omits the explicit claim; retain this source note.

### Solution

原 exam statement 要求证明 source 中的 claims，但明确遗漏了这些 claims；因此下面只给出在明确 step-size assumption 下可直接证明的标准 implicit-regularization 结论。

梯度为
$$
\nabla L(w)=\frac1nX^T(Xw-y),
$$
始终属于 $\operatorname{range}(X^T)$。由于 $w_0=0$，归纳得到每个 iterate $w_t$ 都在 row space $\operatorname{range}(X^T)$ 中。$X$ full row rank，所以每个 interpolating solution 满足 $Xw=y$，而唯一位于 row space 的解为
$$
w^\dagger=X^T(XX^T)^{-1}y.
$$
它是 minimum-Euclidean-norm interpolant：任意其他 interpolant 都可写成 $w^\dagger+v$，其中 $v\in\ker X$，且 $v\perp w^\dagger$，故
$$
\|w^\dagger+v\|_2^2=\|w^\dagger\|_2^2+\|v\|_2^2.
$$

若使用 constant step size
$$
0<\eta<\frac{2n}{\sigma_{\max}(X)^2},
$$
则 gradient descent 在 $X^TX/n$ 的每个 positive-eigenvalue direction 上收缩，而 nullspace component 保持不变。由于初值为零，nullspace component 始终为零，故 $w_t$ 收敛到 $w^\dagger$。原文没有给出 claims 或任意 $\eta_t$ 的条件，因此该结论只在上述稳定 constant-step 假设下成立，不能无条件扩展到任意 step-size sequence。

## [ML24F-SAI-1]

### Problem

Let $f$ be smooth. Given $f(x_0)$ and $\nabla f(x_0)$, write the lower and upper bounds for $f(x)$ at an arbitrary point $x$.

### Solution

若 $\nabla f$ 是 $L$-Lipschitz，则 Taylor remainder 满足
$$
\left|f(x)-f(x_0)-\langle\nabla f(x_0),x-x_0\rangle\right|
\le\frac L2\|x-x_0\|_2^2.
$$
因此
$$
f(x_0)+\langle\nabla f(x_0),x-x_0\rangle-\frac L2\|x-x_0\|_2^2
\le f(x)\le
f(x_0)+\langle\nabla f(x_0),x-x_0\rangle+\frac L2\|x-x_0\|_2^2.
$$
题面只给 smoothness 时，下界是这个带负二次项的式子；若再假设 $f$ convex，才有更强的 tangent lower bound $f(x)\ge f(x_0)+\langle\nabla f(x_0),x-x_0\rangle$。

## [ML24F-SAI-2]

### Problem

For a smooth function, how should the learning rate $\eta$ be chosen so that the objective decreases at every gradient-descent step?

### Solution

由 $L$-smoothness 的 descent lemma，沿负梯度更新一步满足
$$
f(w-\eta\nabla f(w))
\le f(w)-\eta\left(1-\frac{L\eta}{2}\right)\|\nabla f(w)\|_2^2.
$$
所以取
$$
0<\eta<\frac2L
$$
时，只要 $\nabla f(w)\ne0$，objective 就严格下降。常见的保守选择是 $\eta=1/L$，此时下降量至少为 $\|\nabla f(w)\|_2^2/(2L)$。若当前点是 stationary point，梯度为零，update 不改变 $w$，因而不能要求严格下降。

## [ML24F-SAI-3]

### Problem

Compare the classical and modern views of overfitting.

### Solution

经典观点认为，随着 model complexity 增加，training error 通常持续下降，但 test error 可能先下降后上升，形成 U-shaped generalization curve。因此经典方法强调 capacity control 和 explicit regularization。现代观点指出，highly overparameterized model 也可能插值 training data 后仍具有良好 generalization；穿过 interpolation threshold 后 test error 甚至可能再次下降，形成 double descent。Optimization 的 implicit bias、data structure 和 learned margin 会影响最终选中的 interpolating solution。这个观点不等于 overfitting 消失，也不意味着 model size 越大一定越好。

## [ML24F-SAI-4]

### Problem

Let $S=\{x_1,\ldots,x_m\}$ be the training set and $v_1,\ldots,v_p$ ($p\ge m$) be examples in $\mathcal C$ absent from $S$. There are $T$ datasets $\mathcal D_i$, each with ground-truth $f_i:\mathcal C\to\{0,1\}$. Prove, for every algorithm $A$,
$$
\frac1T\sum_{i=1}^T\mathcal L_{\mathcal D_i}(A(S^i))\ge\frac12\min_{r\in[p]}\frac1T\sum_{i=1}^T\mathbf1_{A(S^i)(v_r)\ne f_i(v_r)}.
$$

### Solution

需要把 $\mathcal L_{\mathcal D_i}$ 理解为同一有限集合
$$
\mathcal C=S\cup\{v_1,\ldots,v_p\}
$$
上的 uniform empirical $0$--$1$ risk，并且每个 $S^i$ 的 labels 由 $f_i$ 给出。令
$$
e_{ir}=\mathbf1_{A(S^i)(v_r)\ne f_i(v_r)},\qquad
E_r=\frac1T\sum_{i=1}^T e_{ir}.
$$
训练点上的 errors 非负，所以
$$
\begin{aligned}
\frac1T\sum_{i=1}^T\mathcal L_{\mathcal D_i}(A(S^i))
&\ge\frac1{m+p}\sum_{r=1}^pE_r\\
&\ge\frac{p}{m+p}\min_{r\in[p]}E_r\\
&\ge\frac12\min_{r\in[p]}\frac1T\sum_{i=1}^T
\mathbf1_{A(S^i)(v_r)\ne f_i(v_r)},
\end{aligned}
$$
最后一步使用 $p\ge m$，即 $p/(m+p)\ge1/2$。若 $\mathcal D_i$ 不是该 uniform distribution，原式还需要假设 unseen points 的总 probability mass 至少为 $1/2$，并满足足以得到相同 minimum-column bound 的权重条件。

## [ML24F-SAI-5]

### Problem

Let $f(x)=n^{-1}\sum_i l_i(x)$, $\tilde u=\nabla f(\tilde w)$, and $w^*$ be a global optimum. Prove the SVRG inequality
$$
\mathbb E\|\nabla l_i(w_{t-1})-\nabla l_i(\tilde w)+\tilde u\|_2^2\le2\mathbb E\|\nabla l_i(w_{t-1})-\nabla l_i(w^*)\|_2^2+2\mathbb E\|\nabla l_i(\tilde w)-\nabla l_i(w^*)\|_2^2.
$$

### Solution

假设 $i$ uniform sampled，且 $w^*$ 是 unconstrained differentiable objective $f$ 的 global minimizer，因此 $\nabla f(w^*)=0$。令
$$
A_i=\nabla l_i(w_{t-1})-\nabla l_i(w^*),qquad
B_i=\nabla l_i(\tilde w)-\nabla l_i(w^*).
$$
则
$$
\mathbb E_iB_i=\nabla f(\tilde w)-\nabla f(w^*)=\tilde u,
$$
且左侧向量为 $A_i-(B_i-\mathbb E_iB_i)$。使用 $\|a-b\|_2^2\le2\|a\|_2^2+2\|b\|_2^2$，再用 variance 不大于 second moment，
$$
\begin{aligned}
\mathbb E_i\|A_i-(B_i-\mathbb E_iB_i)\|_2^2
&\le2\mathbb E_i\|A_i\|_2^2+2\mathbb E_i\|B_i-\mathbb E_iB_i\|_2^2\\
&\le2\mathbb E_i\|A_i\|_2^2+2\mathbb E_i\|B_i\|_2^2.
\end{aligned}
$$
代回 $A_i,B_i$ 就是题目中的 SVRG inequality。若 optimum 是 constrained，或 $i$ 非均匀抽样，上述 centering identity 需要相应的 first-order optimality condition 或 sampling weights。

## [ML24F-SAI-6]

### Problem

What is shattering, and what is the definition of VC dimension?

### Solution

Hypothesis class $H$ shatters a finite set $C\subseteq X$ if for every binary labeling $a:C\to\{0,1\}$，都存在某个 $h\in H$ 在 $C$ 上逐点实现该 labeling。VC dimension 定义为 $H$ 能 shatter 的 set 的最大 cardinality；如果任意大的 finite set 都能被 shatter，则
$$
\operatorname{VCdim}(H)=\infty.
$$

## [ML24F-SAI-7]

### Problem

Compare LASSO and Ridge regression.

### Solution

给定 design matrix $X\in\mathbb R^{m\times d}$、response $y\in\mathbb R^m$ 和 $\lambda>0$，取常见 normalization
$$
\hat w_{\mathrm{LASSO}}\in\arg\min_w\frac1{2m}\|y-Xw\|_2^2+\lambda\|w\|_1,
$$
$$
\hat w_{\mathrm{Ridge}}=\arg\min_w\frac1{2m}\|y-Xw\|_2^2+\frac\lambda2\|w\|_2^2.
$$
LASSO 的 $L_1$ penalty 有 corners，能把部分 coefficients 压成 exact zero，从而进行 sparse feature selection；目标 nonsmooth，通常没有 closed-form solution。Ridge 的 quadratic $L_2^2$ penalty 平滑地连续 shrink coefficients，并有
$$
\hat w_{\mathrm{Ridge}}=(X^TX/m+\lambda I)^{-1}X^Ty/m.
$$
因此 Ridge 对 ill-conditioned 或 collinear design 更稳定，但通常不会产生 exact zeros。不同教材可能对 penalty 和 $m$ 采用不同 scaling；intercept 通常不加 regularization。

## [ML24F-SAI-9]

### Problem

Let $\varepsilon<1$, let $W$ be an $(\varepsilon,2s)$-RIP matrix, let $x$ be $s$-sparse, and let $y=Wx$. Prove
$$
\{x\}=\arg\min_{v:Wv=y}\|v\|_0.
$$

### Solution

$x$ 本身是 feasible 且 $s$-sparse，因此 feasibility set 中的最小 support size 至多为 $s$。若存在另一个 $v\ne x$ 也达到该最小值，则 $\|v\|_0\le s$。令 $u=v-x$，则 $u\ne0$、$Wu=0$，并且
$$
\|u\|_0\le\|v\|_0+\|x\|_0\le2s.
$$
$(\varepsilon,2s)$-RIP 的 lower bound 给出
$$
0=\|Wu\|_2^2\ge(1-\varepsilon)\|u\|_2^2>0,
$$
其中最后一个严格不等式使用 $\varepsilon<1$ 和 $u\ne0$，矛盾。因此 $x$ 是唯一的 sparsest feasible vector，即
$$
\{x\}=\arg\min_{v:Wv=y}\|v\|_0.
$$

## [ML24F-SAI-10]

### Problem

State the soft-margin SVM.

### Solution

对 training examples $(x_i,y_i)$，其中 $y_i\in\{-1,+1\}$，soft-margin SVM 的 primal program 是
$$
\begin{aligned}
\min_{w,b,\xi}\quad &\frac12\|w\|_2^2+C\sum_{i=1}^m\xi_i\\
\text{subject to}\quad &y_i(w^Tx_i+b)\ge1-\xi_i,\qquad \xi_i\ge0\quad(i=1,\ldots,m),
\end{aligned}
$$
其中 $C>0$ 在 margin size 与 constraint violations 之间取 tradeoff。消去 slack variables 后等价于 hinge-loss objective
$$
\frac12\|w\|_2^2+C\sum_i\max\{0,1-y_i(w^Tx_i+b)\}.
$$
不同资料可能把 $C$ 按 sample size 归一化，因而其数值尺度会变化。

## [ML24F-SAI-11]

### Problem

State the AdaBoost algorithm.

### Solution

给定 labeled examples $(x_i,y_i)_{i=1}^m$，$y_i\in\{-1,+1\}$，初始化
$$
D_1(i)=\frac1m.
$$
对 $t=1,\ldots,T$ 重复：

1. 按 distribution $D_t$ 训练 weak classifier $h_t:X\to\{-1,+1\}$，计算 weighted error
$$
\epsilon_t=\sum_{i=1}^mD_t(i)\mathbf1[h_t(x_i)\ne y_i].
$$
2. 当 $0<\epsilon_t<1/2$ 时，设
$$
\alpha_t=\frac12\log\frac{1-\epsilon_t}{\epsilon_t},
$$
并更新
$$
D_{t+1}(i)=\frac{D_t(i)\exp(-\alpha_ty_ih_t(x_i))}{Z_t},
$$
其中 $Z_t$ 归一化权重使其总和为 $1$。该更新提高错分样本的权重，降低正确分类样本的权重。
3. 输出 weighted vote
$$
H(x)=\operatorname{sign}\left(\sum_{t=1}^T\alpha_th_t(x)\right).
$$

若某轮 weak classifier 的 training error 为零，可以直接停止并返回它；若 error 至少为 $1/2$，则在不翻转或替换预测的情况下不能产生正的 weak-learning weight。

## [ML24F-SAI-12]

### Problem

Suppose $h(x_1,\ldots,x_n)\in\{-1,1\}^n$ is a polynomial with degree at most $\log(s/\varepsilon)$ and $\|h\|_1\le s$. Prove that there is a polynomial $f$ with degree at most $\log(s/\varepsilon)$, $\|f\|_0\le s^2/\varepsilon$, and $\|h-f\|_2\le\varepsilon$.

### Solution

先澄清 source notation：标准证明把 $h$ 解释为 Boolean cube 上的 scalar function $h:\{-1,1\}^n\to\{-1,1\}$，并把 $\|h\|_1$ 解释为 Walsh--Fourier coefficients 的绝对值之和，把 $\|f\|_0$ 解释为非零 Fourier terms 的数量。令 $d\le\log(s/\varepsilon)$，写成
$$
h(x)=\sum_{|S|\le d}\widehat h(S)\chi_S(x).
$$
保留所有 $|\widehat h(S)|\ge\tau$ 的 terms，并令 $\tau=\varepsilon/s$。截断不会增加 degree，而且
$$
\|f\|_0\le\frac{\sum_S|\widehat h(S)|}{\tau}\le\frac{s^2}{\varepsilon}.
$$
由 Parseval，
$$
\|h-f\|_2^2
=\sum_{|\widehat h(S)|<\tau}\widehat h(S)^2
\le\tau\sum_S|\widehat h(S)|
\le\varepsilon.
$$
所以该阈值严格推出的是 squared $L_2$ error $\le\varepsilon$，等价于 standard $L_2$ error $\le\sqrt\varepsilon$。若题面中的 $\|h-f\|_2\le\varepsilon$ 使用 standard norm 的字面含义，则同一证明应取 $\tau=\varepsilon^2/s$，得到 $\|f\|_0\le s^2/\varepsilon^2$。因此题面的 support bound 与 squared-error convention 一致；source 的 function-domain 与 norm notation 需要按上述标准解释。

## [ML24F-SAI-14]

### Problem

What is cross-entropy?

### Solution

对离散 target distribution $P=(p_i)$ 和 model distribution $Q=(q_i)$，cross-entropy 定义为
$$
H(P,Q)=-\sum_i p_i\log q_i.
$$
若 target 是 one-hot label $y$，它退化为 model 对正确 class 分配的 negative log-likelihood：$-\log q_y$。此外
$$
H(P,Q)=H(P)+D_{\mathrm{KL}}(P\|Q),
$$
而 $H(P)$ 对固定 target 与 model parameters 无关，所以 minimize cross-entropy 等价于 minimize $D_{\mathrm{KL}}(P\|Q)$。

## [ML24F-SAI-15]

### Problem

Consider backward-pass differentiable approximation (BPDA). If a model uses JPEG compression, explain briefly how to attack it with BPDA.

### Solution

设 defended model 为 $F(x)=g(J(x))$，其中 $J$ 是 JPEG compression。JPEG 的 quantization/rounding 使 $J$ nondifferentiable 或产生无用梯度。BPDA 在 forward pass 中仍使用真实的 $J(x)$，但在 backward pass 中用 differentiable approximation 替代其 Jacobian，常见选择是 identity map，即近似 Jacobian 为 $I$。沿该 surrogate gradient 对输入做 PGD 等 projected update，每一步 forward loss 都用真实 JPEG-compressed input 评估。最后必须在真实 defended model 上检查 attack success，因为 BPDA 只是 gradient approximation。

## [ML24F-SAI-16]

### Problem

Give a scenario in which zeroth-order optimization is usable while first- and higher-order methods are not.

### Solution

例如，hyperparameters 通过一个包含 discrete choices 的 black-box training/validation pipeline 选择，而该 pipeline 只返回 validation score。我们可以在给定 candidate 上评估 objective，但无法穿过训练过程或离散操作获得解析 gradient 或 Hessian，因此 first- and higher-order methods 不能直接使用。Zeroth-order method 可以通过 random search 或 finite-difference estimates 比较 function values。若 search space high-dimensional 或 score noisy，查询成本可能很高，但方法仍然可用。

## [ML24F-SAI-17]

### Problem

How is the prior distribution defined in a Gaussian process for Bayesian optimization?

### Solution

Gaussian process prior 写作
$$
f\sim\mathcal{GP}(m,k),
$$
其中 $m(x)=\mathbb E[f(x)]$ 是 mean function，$k(x,x')=\operatorname{Cov}(f(x),f(x'))$ 是 positive-semidefinite covariance kernel。对任意 finite inputs $x_1,\ldots,x_n$，函数值向量满足
$$
(f(x_1),\ldots,f(x_n))^T\sim
\mathcal N\bigl((m(x_i))_{i=1}^n,[k(x_i,x_j)]_{i,j=1}^n\bigr).
$$
因此 prior 在 observations 之前编码对 objective 的 mean、smoothness 和 scale 等假设；observation noise 通常在另一个 likelihood model 中指定，而不是混入 latent-function prior。

## [ML24F-SAI-18]

### Problem

For the back-propagation framework for hyperparameter tuning with decay $\gamma$, express $w_{t+1}$ and $v_{t+1}$ in terms of $w_t,v_t$, and recover $w_t,v_t$ from $w_{t+1},v_{t+1}$.

### Solution

题面没有给出具体 momentum convention。采用常见约定
$$
v_{t+1}=\gamma v_t+\nabla\ell(w_t),\qquad
w_{t+1}=w_t-\eta v_{t+1}.
$$
已知 $(w_{t+1},v_{t+1})$ 时，先恢复
$$
w_t=w_{t+1}+\eta v_{t+1},
$$
再恢复
$$
v_t=\frac{v_{t+1}-\nabla\ell(w_t)}{\gamma}.
$$
这要求 $\gamma\ne0$、$\eta$ 和 loss/gradient function 已知，并且 minibatch 或其他 random state 能够被重放，使得在恢复的 $w_t$ 上能得到同一个 deterministic gradient。若 $\gamma=0$，$v_{t+1}$ 不含旧的 $v_t$ 信息，通常不可逆。若课程把 learning rate 吸收到 $v_t$ 的定义中，前向和反向公式会有相应的 scale/sign 变化。

## [ML24F-SAI-19]

### Problem

In Successive Halving with total budget $B$, how much budget does each surviving arm receive in round $r$?

### Solution

假设初始有 $n$ 个 arms 且 $n$ 是 2 的幂。令 $R=\log_2n$，round index 为 $r=0,\ldots,R-1$，则进入第 $r$ 轮的 survivor 数为
$$
n_r=\frac n{2^r}.
$$
总 budget $B$ 平均分给 $R$ 轮，所以每轮总支出为 $B/R$，每个 surviving arm 得到
$$
b_r=\frac{B}{n_rR}=\frac{B2^r}{n\log_2n}.
$$
确实有 $\sum_r n_rb_r=B$。若第一轮编号从 $r=1$ 开始，同一结果写作 $b_r=B2^{r-1}/(n\log_2n)$。当 $n$ 不是 2 的幂时，survivor count 和整数 allocation 需要取 floor/rounding，精确 per-arm budget 会有相应小偏差。

## [ML24F-SAI-20]

### Problem

State the Integrated Gradients algorithm and prove that it satisfies the completeness axiom.

### Solution

给定 baseline $x'$，straight path 为
$$
x(\alpha)=x'+\alpha(x-x'),\qquad 0\le\alpha\le1.
$$
第 $i$ 个 feature 的 Integrated Gradients attribution 是
$$
\operatorname{IG}_i(x;x')=(x_i-x_i')\int_0^1
\frac{\partial F(x'+\alpha(x-x'))}{\partial x_i}\,d\alpha.
$$
实际实现可用 Riemann sum，例如
$$
\operatorname{IG}_i^{(m)}(x;x')=
\frac{x_i-x_i'}{m}\sum_{j=1}^m
\frac{\partial F(x'+\frac jm(x-x'))}{\partial x_i}.
$$
假设路径函数 $F(x'+\alpha(x-x'))$ absolutely continuous，且 gradient 沿路径 integrable（例如 $F$ 在该线段邻域 continuously differentiable）。对 exact attributions 求和并用 chain rule，
$$
\begin{aligned}
\sum_i\operatorname{IG}_i(x;x')
&=\int_0^1\nabla F(x'+\alpha(x-x'))^T(x-x')\,d\alpha\\
&=\int_0^1\frac d{d\alpha}F(x'+\alpha(x-x'))\,d\alpha\\
&=F(x)-F(x').
\end{aligned}
$$
这就是相对于 baseline $x'$ 的 completeness axiom。有限 Riemann sum 只在存在 integration error 时近似满足该等式。

## [ML24F-SAI-21]

### Problem

Write down the rewiring process of rectified flow.

### Solution

题面只写了 “rewiring process”，没有指定 initial coupling、ODE discretization 或 reflow rounds。按 standard Rectified Flow reflow 解释：先从 source/target coupling 取得 paired samples $(X_0,X_1)$，用 linear interpolation
$$
X_t=(1-t)X_0+tX_1
$$
训练 velocity field
$$
\min_\theta\mathbb E\int_0^1
\|v_\theta(t,X_t)-(X_1-X_0)\|_2^2\,dt.
$$
然后从 source sample $X_0$ 出发求解 learned ODE $\dot X_t=v_\theta(t,X_t)$，得到生成 endpoint $\widehat X_1$。将每个 $X_0$ 与对应的 $\widehat X_1$ 重新配对，再对这些新 pairs 的 straight segments 重新训练 velocity field；这一 rewiring/reflow step 可以重复。目标是获得更 straight 的 coupling 和更简单的 trajectories。具体初始 coupling、离散化与轮数由 source prompt 无法确定。

## [ML24F-SAI-23]

### Problem

Define the Laplacian $L$ of a graph.

### Solution

对 undirected weighted graph，令 adjacency matrix 为 $A=(w_{ij})$，weighted degree matrix 为
$$
D_{ii}=\sum_jw_{ij},\qquad D_{ij}=0\quad(i\ne j).
$$
其 unnormalized graph Laplacian 定义为
$$
L=D-A,
$$
即 $L_{ii}=\sum_jw_{ij}$，$L_{ij}=-w_{ij}$（$i\ne j$）。它是 symmetric positive semidefinite，并满足
$$
x^TLx=\frac12\sum_{i,j}w_{ij}(x_i-x_j)^2.
$$
如果课程指定 normalized Laplacian，则相应定义是 $I-D^{-1/2}AD^{-1/2}$，不能与上述 unnormalized convention 混用。

## [ML24F-SAI-24]

### Problem

Recall Linear Coupling:
$$
x_0=y_0=z_0,\quad x_{k+1}=\tau z_k+(1-\tau)y_k,\quad y_{k+1}=x_{k+1}-\eta\nabla f(x_{k+1}),\quad z_{k+1}=\operatorname{Mirr}_{z_k}(\alpha\nabla f(x_{k+1})).
$$
Prove that with suitable $\alpha,\eta$,
$$
\alpha\langle\nabla f(x_{k+1}),x_{k+1}-u\rangle\le\alpha^2L(f(y_k)-f(y_{k+1}))+V_{z_k}(u)-V_{z_{k+1}}(u).
$$

### Solution

假设 $f$ convex、$L$-smooth，mirror divergence 关于 Euclidean norm 是 1-strongly convex，并选择
$$
\eta=\frac1L,\qquad \tau=\frac1{1+\alpha L}.
$$
记 $x=x_{k+1}$、$y=y_k$、$z=z_k$、$z'=z_{k+1}$、$g=\nabla f(x)$。mirror step 的三点不等式给出
$$
\alpha\langle g,z'-u\rangle
\le V_z(u)-V_z(z')-V_{z'}(u).
$$
由 $V_z(z')\ge\frac12\|z'-z\|_2^2$，分解 $z-u=(z-z')+(z'-u)$ 并用 Young inequality，得到
$$
\alpha\langle g,z-u\rangle
\le V_z(u)-V_{z'}(u)+\frac{\alpha^2}{2}\|g\|_2^2.
$$
coupling relation $x=\tau z+(1-\tau)y$ 给出
$$
\langle g,x-u\rangle
=\langle g,z-u\rangle+\frac{1-\tau}{\tau}\langle g,y-x\rangle.
$$
Convexity 使 $\langle g,y-x\rangle\le f(y)-f(x)$。又因 $y_{k+1}=x-g/L$，smoothness 的 descent lemma 给出
$$
f(y_{k+1})\le f(x)-\frac1{2L}\|g\|_2^2,
$$
因此 $\frac{\alpha^2}{2}\|g\|_2^2\le\alpha^2L(f(x)-f(y_{k+1}))$。最后 $(1-\tau)/\tau=\alpha L$，把这些界合并：
$$
\begin{aligned}
\alpha\langle g,x-u\rangle
&\le V_z(u)-V_{z'}(u)
+\alpha^2L(f(x)-f(y_{k+1}))
+\alpha^2L(f(y)-f(x))\\
&=V_z(u)-V_{z'}(u)+\alpha^2L(f(y_k)-f(y_{k+1})),
\end{aligned}
$$
即为题目所要求的 Linear Coupling inequality。

## [ML24F-SAII-1]

### Problem

Compute the Gini index for Weather and Humidity in the following data, decide which is larger, and state which feature should be the first decision-tree layer.

| Weather | Humidity | Decision |
|---|---|---|
| Sunny | High | Yes |
| Overcast | Low | Yes |
| Rain | Low | Yes |
| Sunny | High | No |
| Rain | Low | No |
| Rain | High | No |
| Overcast | High | Yes |
| Overcast | High | Yes |
| Sunny | Low | Yes |
| Overcast | Low | Yes |
| Sunny | High | No |
| Rain | High | No |
| Sunny | Low | Yes |
| Rain | Low | Yes |

### Solution

对一个 split feature，使用 weighted post-split Gini
$$
G=\sum_v\frac{|S_v|}{|S|}\left(1-\sum_{c\in\{\mathrm{Yes},\mathrm{No}\}}p(c\mid S_v)^2\right).
$$
Weather 的 Sunny 分支有 $(3,2)$ 个 Yes/No，Overcast 有 $(4,0)$，Rain 有 $(2,3)$，因此
$$
G_{\mathrm{Weather}}
=\frac5{14}\left(1-\frac9{25}-\frac4{25}\right)
+\frac4{14}(0)
+\frac5{14}\left(1-\frac4{25}-\frac9{25}\right)
=\frac{12}{35}\approx0.3429.
$$
Humidity 的 High 分支有 $(3,4)$，Low 分支有 $(6,1)$，所以
$$
G_{\mathrm{Humidity}}
=\frac7{14}\left(1-\frac9{49}-\frac{16}{49}\right)
+\frac7{14}\left(1-\frac{36}{49}-\frac1{49}\right)
=\frac{18}{49}\approx0.3673.
$$
因此 $G_{\mathrm{Weather}}<G_{\mathrm{Humidity}}$，第一层应选择 Weather。

## [ML24F-SAII-2]

### Problem

Gradient boosting learns the gradient of a loss with respect to the current weak learner $F$. Classical boosting uses square loss. Write the gradient-boosting algorithm when the loss is absolute difference ($\ell_1$ loss).

### Solution

令 $F_0$ 为 minimizing $\sum_i|y_i-c|$ 的常数，即 sample median。第 $m$ 轮根据当前 predictor $F_{m-1}$ 构造 $\ell_1$ loss 的 negative subgradient pseudo-residuals
$$
r_{im}=\operatorname{sign}(y_i-F_{m-1}(x_i)).
$$
当 residual 为零时，subgradient 可取 $[-1,1]$ 中任意值，例如 $0$。然后用 weighted/ordinary regression 拟合 weak learner，例如
$$
h_m\in\arg\min_{h\in\mathcal H}\sum_i(r_{im}-h(x_i))^2.
$$
对 absolute loss 做 line search：
$$
\rho_m\in\arg\min_\rho\sum_i
\left|y_i-F_{m-1}(x_i)-\rho h_m(x_i)\right|,
$$
并更新
$$
F_m(x)=F_{m-1}(x)+\nu\rho_mh_m(x),
\qquad0<\nu\le1.
$$
若 $h_m$ 是 regression tree，则每个 terminal region $R_{jm}$ 的 $\ell_1$-optimal leaf output 是该 region 内 residuals 的 median。

## [ML24F-SAII-3]

### Problem

Prove that SHAP satisfies efficiency. SHAP averages over all permutations with denominator $n!$. Can the denominator be changed to $2^n$, averaging over all subsets? If yes, prove efficiency for the new formula; if no, identify the step that fails.

### Solution

对固定 permutation $\pi=(\pi_1,\ldots,\pi_n)$，令
$$
P_k^\pi=\{\pi_1,\ldots,\pi_k\},\qquad P_0^\pi=\varnothing.
$$
position $k$ 的 player 的 marginal contribution 是
$$
v(P_k^\pi)-v(P_{k-1}^\pi).
$$
因此沿同一条 nested prefix chain 求和会 telescoping：
$$
\sum_{k=1}^n[v(P_k^\pi)-v(P_{k-1}^\pi)]=v(N)-v(\varnothing).
$$
对所有 $n!$ 个 permutations 平均，右侧不变，得到 Shapley efficiency。关键是所有玩家的 marginal terms 来自同一 permutation；Shapley coefficient $|S|!(n-|S|-1)!/n!$ 正是 $S$ 成为该玩家 predecessor set 的概率。

若改为对每个 player 独立地对 $S\subseteq N\mathbin{\char"2216}\{i\}$ 均匀平均，则得到 Banzhaf-type value
$$
\beta_i=\frac1{2^{n-1}}\sum_{S\subseteq N\mathbin{\char"2216}\{i\}}
[v(S\cup\{i\})-v(S)].
$$
不同玩家的 $S$ 不再是同一 permutation 的 successive prefixes，因而没有共同 chain 可以 telescoping；把 $2^{n-1}$ 改写为 $2^n$ 只会进一步缩放，不能恢复一般 efficiency。

反例取 $N=\{1,2,3\}$，令 unanimity game $v(S)=1$ 当且仅当 $S=N$，其余为 $0$。此时 $v(N)-v(\varnothing)=1$。对每个 player，只有 $S=N\mathbin{\char"2216}\{i\}$ 的 marginal 为 $1$，所以 $\beta_i=1/4$，总和为 $3/4\ne1$。若 literal 地对同一 predecessor-subset sum 使用 $2^n$ denominator，总和为 $3/8$；若把含 $i$ 的 subsets 也列出并赋零 marginal，仍不 efficiency。重新使用 Shapley 的 size-dependent weights 才能恢复效率，但那已经不是 uniform-subset formula。

## [ML24F-SAII-4]

### Problem

In the escaping-saddle-point setting, if initialization is at a local maximum, can the algorithm be guaranteed to escape? Use the assumptions from class to prove your answer.

### Solution

在 class assumptions 下，若 objective smooth、满足 strict-saddle property，且 SGD noise 以 constant probability 在每个 direction 都有 non-negligible variance，那么 local maximum 是具有 negative-curvature direction 的 strict stationary point。随机扰动会把 iterate 从精确 stationary point 推开，negative curvature 随后驱动它离开；因此该 noisy algorithm 能在相应 theorem 给出的 polynomial number of steps 内 escape。

这个结论依赖上述 stochastic-noise、smoothness 和 strict-saddle 假设。若换成 deterministic gradient descent，并且精确初始化在 stationary local maximum，则 $\nabla f=0$，每一步都保持原点，不能保证 escape。Flat 或其他 non-strict stationary points 也需要额外假设，不能直接套用该结论。

## [ML24F-SAII-5]

### Problem

RatioCut is NP-hard, yet the optimal $v^A$ minimizing $(v^A)^TLv^A$ appears to be a linear-algebra problem. Explain the additional relaxation/constraint step that transfers RatioCut to this quadratic program.

### Solution

令 $A\subset V$、$|A|=a$、$|\bar A|=b$、$n=a+b$，为 cut 构造两电平 vector
$$
v_i^A=
\begin{cases}
\sqrt{b/a},&i\in A,\\
-\sqrt{a/b},&i\in\bar A.
\end{cases}
$$
它满足
$$
\mathbf1^Tv^A=0,\qquad \|v^A\|_2^2=a(b/a)+b(a/b)=n.
$$
对 undirected graph Laplacian，每条 cut edge 在 $(v^A)^TLv^A$ 中贡献
$$
\left(\sqrt{b/a}+\sqrt{a/b}\right)^2=\frac{n^2}{ab},
$$
非 cut edge 贡献为零。因此
$$
(v^A)^TLv^A
=\operatorname{cut}(A,\bar A)\frac{n^2}{ab}
=n\,\operatorname{cut}(A,\bar A)\left(\frac1a+\frac1b\right)
=n\,\operatorname{RatioCut}(A,\bar A).
$$
精确优化的 feasible vectors 只能是这些 two-level vectors $v^A$，是指数大小的 discrete set，所以仍然是 NP-hard 的 combinatorial optimization。Spectral method 删除 two-level/discrete constraint，只在所有 real vectors $v$ 中优化
$$
v^T\mathbf1=0,\qquad\|v\|_2^2=n.
$$
若 graph connected，最小化该 Rayleigh quotient 的解是 second-smallest eigenvalue 的 scaled eigenvector，再通过 thresholding/rounding 得到 candidate cut。这个 relaxation 使 quadratic problem 易解，但一般不等于原始 RatioCut optimum。

## [ML24F-SAII-6]

### Problem

In RoPE, $\theta_i=10000^{-2(i-1)/d}$. What happens if 10000 is replaced by a larger integer, such as 50000?

### Solution

令底数为 $B$，则
$$
\theta_i(B)=B^{-2(i-1)/d}.
$$
当 $B$ 从 $10000$ 增加到 $50000$ 时，$\theta_1=1$ 不变；对每个 $i>1$，
$$
50000^{-2(i-1)/d}<10000^{-2(i-1)/d}.
$$
所以这些 coordinates 的 per-token rotation 更慢、wavelength 更长。对 position offset $\Delta$，phase difference 是 $\Delta\theta_i$，因此这些通道覆盖更长距离尺度，但对 nearby positions 的 phase variation 变小，短距离分辨率相应降低。是否改善 extrapolation 或 trained model 的 long-context performance 取决于其他 architecture/training choices，单独增大 base 并不保证性能提升。

## [ML24F-SAII-7]

### Problem

Prove the locality-sensitive property in $\ell_2$ for
$$
r\sim\mathcal N(0,I),\qquad b\sim\mathcal U(0,w),\qquad h(x)=\left\lfloor\frac{\langle r,x\rangle+b}{w}\right\rfloor.
$$

### Solution

固定 $r$，令
$$
t=\langle r,x-y\rangle.
$$
当 $b\sim\mathcal U(0,w)$ 时，两个 projected points 之间落入 bucket boundary 的 offset fraction 是 $|t|/w$（若 $|t|<w$），当 $|t|\ge w$ 时为 $1$。故
$$
\Pr_b[h(x)=h(y)\mid r]=\left(1-\frac{|t|}{w}\right)_+.
$$
令 $a=\|x-y\|_2$。由于 $r\sim\mathcal N(0,I)$，有 $t\sim\mathcal N(0,a^2)$，所以 collision probability 为
$$
p(a)=\mathbb E_{Z\sim\mathcal N(0,1)}
\left(1-\frac{a|Z|}{w}\right)_+
=\int_0^w\left(1-\frac{s}{w}\right)
\frac{\sqrt{2/\pi}}{a}\exp\left(-\frac{s^2}{2a^2}\right)\,ds
$$
（$a>0$），并且 $p(0)=1$。对每个固定 $|Z|$，$(1-a|Z|/w)_+$ 关于 $a$ nonincreasing；当 $a$ 增加时在正概率事件上严格下降，因此 $p(a)$ 随 Euclidean distance 单调下降。任取 $R>0,c>1$，令 $p_1=p(R)$、$p_2=p(cR)$，则 $p_1>p_2$，得到所需的 $\ell_2$ locality-sensitive property。

## [ML24F-LP-1]

### Problem

For Successive Halving on a multi-arm bandit with budget $B$, arm 1 best, $\Delta_i=v_1-v_i$, and $H_2=\max_{i\ge2}i/\Delta_i^2$, prove that in each round the probability of eliminating arm 1 is at most
$$
3\exp\left\{-\frac{B}{8\log_2 n\,H_2}\right\}.
$$

### Solution

题面没有指定 reward distribution。以下假设各 arm 的 rewards 独立且取值于 $[0,1]$，arm 1 是 unique best arm；若不唯一，则 $H_2=\infty$，结论平凡。先取 idealized power-of-two schedule $n=2^R$，其中 $R=\log_2n$。第 $r$ 轮有 $q_r=|S_r|=n/2^r$ 个 active arms，每个 arm 取得
$$
t_r=\frac{B}{q_rR}
$$
个 fresh samples，所以该轮总预算为 $B/R$。

先考虑 $q_r\ge4$。令 $i_r=q_r/4$，从 $S_r$ 中删除 true means 最大的 $i_r$ 个 arms，记剩余集合为 $S'_r$，则 $|S'_r|=3q_r/4$，其中每个 arm 的 global rank 至少为 $i_r+1$。定义
$$
N_r=\left|\{i\in S'_r:\hat v_{i,r}\ge\hat v_{1,r}\}\right|,
$$
其中 $\hat v_{i,r}$ 是本轮 empirical mean。若 arm 1 被淘汰，按 empirical mean 保留的 $q_r/2$ 个 arms 都至少不低于 arm 1；其中至多 $i_r=q_r/4$ 个属于被 true-mean top quarter 删除的 arms。因此
$$
N_r\ge q_r/2-q_r/4=q_r/4=|S'_r|/3.
$$
对 $i\in S'_r$，$\Delta_i\ge\Delta_{i_r+1}$。把 arm $i$ 与 arm 1 的 paired rewards 相减，所得变量在 $[-1,1]$ 中且均值为 $-\Delta_i$，由 Hoeffding
$$
\Pr(\hat v_{i,r}\ge\hat v_{1,r})
\le\exp\left(-\frac{t_r\Delta_i^2}{2}\right)
\le\exp\left(-\frac{t_r\Delta_{i_r+1}^2}{2}\right).
$$
故
$$
\mathbb EN_r\le|S'_r|\exp\left(-\frac{t_r\Delta_{i_r+1}^2}{2}\right).
$$
Markov inequality 给出
$$
\Pr(1\text{ is eliminated in round }r\mid1\in S_r)
\le3\exp\left(-\frac{t_r\Delta_{i_r+1}^2}{2}\right).
$$
由 $H_2=\max_{i\ge2}i/\Delta_i^2$，
$$
\Delta_{i_r+1}^2\ge\frac{i_r+1}{H_2}\ge\frac{i_r}{H_2},
\qquad
\frac{t_r\Delta_{i_r+1}^2}{2}\ge\frac{t_ri_r}{2H_2}=\frac{B}{8RH_2}.
$$
于是对这些 rounds 得到题目中的 bound。

最后处理 $q_r=2$ 的 round。若 arm 1 仍在，令另一个 active arm 的 global rank 为 $j\ge2$。淘汰 arm 1 需要 $\hat v_{j,r}\ge\hat v_{1,r}$，所以
$$
\Pr(1\text{ is eliminated})\le\exp\left(-\frac{t_r\Delta_j^2}{2}\right).
$$
由 $H_2\ge j/\Delta_j^2\ge2/\Delta_j^2$，$\Delta_j^2\ge2/H_2$；又 $t_r=B/(2R)$，所以该 exponent 至少为 $B/(2RH_2)$，从而
$$
\exp\left(-\frac{B}{2RH_2}\right)\le3\exp\left(-\frac{B}{8RH_2}\right).
$$
若 $n=1$ 没有淘汰 round。非 2 的幂与 integer sample budget 采用标准 rounding；上述证明对应理想 schedule。

## [ML24F-LP-2]

### Problem

Suppose $W$ is $(\varepsilon,2s)$-RIP and $I,J$ are disjoint sets of size $s$. Prove for every vector $\mu$,
$$
\langle W\mu_I,W\mu_J\rangle\le\varepsilon\|\mu_I\|\,\|\mu_J\|.
$$

### Solution

令 $u=\mu_I$、$v=\mu_J$。因为 $I,J$ disjoint，$u$ 与 $v$ 正交，且 $u+v$、$u-v$ 都是 $2s$-sparse。由 $(\varepsilon,2s)$-RIP 与 polarization，先有
$$
\left|\|W(u+v)\|_2^2-\|W(u-v)\|_2^2\right|
\le2\varepsilon(\|u\|_2^2+\|v\|_2^2),
$$
而左侧等于 $4|\langle Wu,Wv\rangle|$。若 $u,v\ne0$，对任意 $t>0$ 将 $u,v$ 替换为 $tu,t^{-1}v$，内积本身不变，故
$$
4|\langle Wu,Wv\rangle|
\le2\varepsilon\left(t^2\|u\|_2^2+t^{-2}\|v\|_2^2\right).
$$
在 $t^2=\|v\|_2/\|u\|_2$ 处最小化右侧，得到
$$
|\langle W\mu_I,W\mu_J\rangle|
\le\varepsilon\|\mu_I\|_2\|\mu_J\|_2.
$$
若任一向量为零，结论显然成立；绝对值版本立即推出题目要求的 one-sided inequality。

## [ML24F-LP-3]

### Problem

Prove that the InfoNCE loss in SimCLR is equivalent to minimizing cross-entropy for adjacency matrices generated by Markov random fields. State the data-augmentation procedure and define $\Omega$ for each MRF so that, with
$$
H_\pi^k(Z)=-\mathbb E_{W_X\sim P(\cdot;\pi)}\log P(W_Z=W_X;K_Z)
$$
and
$$
\mathrm{InfoNCE}=-\sum_i\log\frac{\exp(-\|f(X_i)-f(X_{i'})\|^2/(2\tau))}{\sum_j\exp(-\|f(X_i)-f(X_j)\|^2/(2\tau))},
$$
the two objectives coincide.

### Solution

取一个 batch $X_1,\ldots,X_N$。对每个 anchor $i$，根据 data-augmentation kernel $\pi(\cdot\mid X_i)$ 抽取 positive view $X_{i'}$。令
$$
\Omega_i=\{(i,j):j\text{ 出现在 anchor }i\text{ 的 InfoNCE denominator 中}\}.
$$
把 augmentation 产生的 observed adjacency row $W_X^{(i)}$ 定义为在 positive index $i'$ 处为 one-hot 的 vector。令 $Z_i=f(X_i)$，对 $(i,j)\in\Omega_i$ 定义 MRF potential
$$
K_{ij}(Z)=-\frac{\|Z_i-Z_j\|_2^2}{2\tau}.
$$
row-wise categorical MRF 分布为
$$
P(W_Z^{(i)}=e_j;K_Z)
=\frac{\exp(K_{ij}(Z))}
{\sum_{\ell:(i,\ell)\in\Omega_i}\exp(K_{i\ell}(Z))}.
$$
令各 rows 条件独立，使 joint distribution 为这些 categorical conditionals 的 product。对 augmentation-generated adjacency 的 cross-entropy 为
$$
\begin{aligned}
-\mathbb E_{W_X\sim P(\cdot;\pi)}\log P(W_Z=W_X;K_Z)
&=-\sum_i\log P(W_Z^{(i)}=e_{i'};K_Z)\\
&=-\sum_i\log
\frac{\exp(-\|f(X_i)-f(X_{i'})\|_2^2/(2\tau))}
{\sum_{j:(i,j)\in\Omega_i}\exp(-\|f(X_i)-f(X_j)\|_2^2/(2\tau))}.
\end{aligned}
$$
当 $\Omega_i$ 精确取题面 InfoNCE denominator 的 candidates 时，这就是 InfoNCE。若 convention 排除 self-pairs 或改变 negative set，两个 objectives 必须使用同一个 candidate set 才能保持等价。

## [ML24F-ADV-1]

### Problem

Design a two-dimensional RoPE matrix $R_{x,y}$ for every $(x,y)\in\mathbb N_+^2$ such that dot products after applying the matrices encode position differences $(x_1-x_2,y_1-y_2)$, and $(x,y)$ can be recovered from $R_{x,y}$.

### Solution

令
$$
Q(\theta)=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix},
$$
并定义 block-diagonal RoPE matrix
$$
R_{x,y}=
\begin{bmatrix}
Q(2\pi\sqrt2\,x)&0\\
0&Q(2\pi\sqrt3\,y)
\end{bmatrix}\in\mathbb R^{4\times4}.
$$
对于 positions $(x_1,y_1)$、$(x_2,y_2)$ 的 query/key vectors $q,k\in\mathbb R^4$，
$$
\begin{aligned}
\langle R_{x_1,y_1}q,R_{x_2,y_2}k\rangle
&=q^TR_{x_1,y_1}^TR_{x_2,y_2}k,\\
R_{x_1,y_1}^TR_{x_2,y_2}
&=\operatorname{diag}\left(
Q(2\pi\sqrt2\,(x_2-x_1)),
Q(2\pi\sqrt3\,(y_2-y_1))
\right).
\end{aligned}
$$
所以 dot product 中的位置作用只依赖 relative offsets $(x_2-x_1,y_2-y_1)$。要从 $R_{x,y}$ 恢复坐标，只需读取两个 $2\times2$ blocks。若第一 block 对 $x,x'$ 相同，则 $\sqrt2(x-x')\in\mathbb Z$；对整数 $x,x'$ 这只能在 $x=x'$ 时发生。第二 block 用 $\sqrt3$ 同理，因此 exact arithmetic 下 $(x,y)$ 编码是 injective。有限 precision 下，对任意大坐标的稳定解码不由该构造保证。

## [ML24F-ADV-2]

### Problem

Let $A$ be any binary-classification learning algorithm over domain $X$. For fixed $k\ge2$ and training size $m<|X|/k$, prove that there is a distribution $\mathcal D$ with a zero-loss target function $f:X\to\{0,1\}$ but
$$
\mathbb E_{S\sim\mathcal D^m}\mathcal L_{\mathcal D}(A(S))>\frac12-\frac1{2k}.
$$

### Solution

取 finite subset $C\subseteq X$，大小为 $N>km$（若 $X$ finite，可直接取 $C=X$）。在 $C$ 上随机生成 target $F:C\to\{0,1\}$：每个 point 的 label 独立且 uniform。把每个 realization 任意延拓到 $X$，并令 $\mathcal D_F$ 在 $C$ 上 uniform sampling、label 为 $Y=F(X)$。对于对应的 target，每个 sample 都满足 zero loss。

令 training inputs $X_1,\ldots,X_m$ i.i.d. uniform on $C$，并令 $U$ 为与 $F,S$ 独立的 learner internal random seed。再独立抽 test input $X$ uniform on $C$。在给定 training inputs、training labels、$U$ 和事件 $X\notin\{X_1,\ldots,X_m\}$ 后，$F(X)$ 仍是 independent fair bit，与 algorithm prediction 独立。因此
$$
\begin{aligned}
\mathbb E_{F,S,U}\mathcal L_{\mathcal D_F}(A_U(S))
&=\mathbb E_{F,S,U,X}\mathbf1[A_U(S)(X)\ne F(X)]\\
&\ge\frac12\Pr\left(X\notin\{X_1,\ldots,X_m\}\right)\\
&=\frac12\left(1-\frac1N\right)^m\\
&\ge\frac12\left(1-\frac mN\right)\\
&>\frac12-\frac1{2k}.
\end{aligned}
$$
其中倒数第二步是 Bernoulli inequality，最后一步使用 $N>km$。左侧是对有限个 target functions $F$ 的 average，所以至少存在一个固定 extension $f$ 满足

$$
\mathbb E_{S\sim\mathcal D_f^m,\,U}\mathcal L_{\mathcal D_f}(A_U(S))
>\frac12-\frac1{2k}.
$$

取 $\mathcal D=\mathcal D_f$ 即得题目结论，且 expectation 同时包括 sample randomness 与 algorithm internal randomness。
