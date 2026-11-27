# Basic Mathematics Problem List

## Source Scope

本文件按微积分、线性代数、概率统计、优化补充的顺序整理题目。

主要来源：`ENT26-M1`–`ENT26-M4`、`PER14S-7`、`PER22F-12`、`PER22F-NET3`–`PER22F-NET5`、`OPT25M-1`–`OPT25M-4`。优化题作为数学模块的补充内容整理。

## [ENT26-M1]

### Problem

*Reconstructed from post-exam recollections; wording may be approximate.*

**1. Multivariable Calculus (5 points)**

Let $u : \mathbb{R}^3 \to \mathbb{R}^3$ be differentiable. Prove that

$$
\frac{1}{2}\nabla(u \cdot u) = u^T \nabla u.
$$

### Solution

令 $x=(x_1,x_2,x_3)^T$，并写 $u(x)=(u_1(x),u_2(x),u_3(x))^T$。记 $u$ 的 Jacobian 为 $J=\nabla u$，其 entries 为 $J_{ij}=\partial u_i/\partial x_j$。下面采用 scalar gradient 的 row-vector convention，即 $\nabla f$ 是 $1\times 3$ 行向量；因此题目两边的维度一致。对任意 $j\in\{1,2,3\}$，对平方和使用 product rule：

$$
\left[\nabla(u\cdot u)\right]_j
=\frac{\partial}{\partial x_j}\left(\sum_{i=1}^3 u_i^2\right)
=2\sum_{i=1}^3 u_i\frac{\partial u_i}{\partial x_j}
=2(u^T J)_j.
$$

逐个 coordinate 合并可得 $\nabla(u\cdot u)=2u^T J$。由于 $J=\nabla u$，两边除以 $2$ 即得到

$$
\frac12\nabla(u\cdot u)=u^T\nabla u.
$$

这里的等式是在 row-gradient convention 下成立的：左边和右边都是 $1\times 3$ row vectors。若改用 scalar gradient 的 column-vector convention，则同一个逐坐标计算应写成维度一致的转置形式

$$
\frac12\nabla_{\!\mathrm{col}}(u\cdot u)=J^T u.
$$

因此，题面写法隐含的正是 row-gradient convention；column-gradient 版本只是同一 differential identity 的 transpose，并不改变证明。

## [ENT26-M2]

### Problem

*Reconstructed from post-exam recollections; wording may be approximate.*

**2. Linear Algebra (5 points)**

Define

$$
c(A) = (I - A)(I + A)^{-1},
$$

assuming all required inverses exist. Prove that

$$
c(c(A)) = A.
$$

### Solution

假设 $I+A$ 可逆，并令 $B=c(A)=(I-A)(I+A)^{-1}$。这里 $c$ 是题目定义的 Cayley transform；因此第一次应用要求的 inverse 已经存在。利用 $I=(I+A)(I+A)^{-1}$，并始终保持各因子的显示顺序，有

$$
I-B
=\bigl((I+A)-(I-A)\bigr)(I+A)^{-1}
=2A(I+A)^{-1},
$$

此外

$$
I+B
=\bigl((I+A)+(I-A)\bigr)(I+A)^{-1}
=2(I+A)^{-1}.
$$

所以 $I+B=2(I+A)^{-1}$ 也是可逆的，其 inverse 为 $(I+B)^{-1}=\frac12(I+A)$；这说明第二次应用 Cayley transform 所需的逆矩阵确实存在。注意这里不需要额外假设 $I-A$ 可逆，因为 $B$ 的定义只要求右侧的 $I+A$ 可逆。于是

$$
c(B)
=(I-B)(I+B)^{-1}
=2A(I+A)^{-1}\cdot\frac12(I+A)
=A.
$$

因此 $c(c(A))=c(B)=A$。最后一步只使用相邻因子的 inverse identity $(I+A)^{-1}(I+A)=I$；矩阵乘法 generally 不满足 commutativity，所以不能任意交换 $A$、$I+A$ 与 $(I+A)^{-1}$ 的次序。上面的排列已经直接给出所需的相邻消去，故证明成立。

## [PER14S-7]

### Problem

**7. Probability theory and probabilistic reasoning.**

**(a) (2 points)** Suppose that you are a developer that wants to know more about the market before developing your app for a new social network platform called TalkNow (T).

Market researchers have partitioned the population into three groups: Young people (Y), Adults (A), and senior citizens (S). The research indicates that among all young people, 80% use TalkNow. Among adults, 40% use TalkNow. Among the senior citizens, just 20% use TalkNow. There are as many adults as young people and senior citizens combined.

What is the probability that a person is a young person, given that we know this person uses TalkNow?

**(b) (1 point)** A Bayesian Network is a Directed Acyclic Graph (DAG) to represent the conditional dependencies for a set of random variables. A colleague has sent you an email explaining that she has a Bayesian Network with 12 nodes but she has not provided further details about it. Given $n$ random variables, how many possible Bayesian Networks could be constructed to represent their conditional dependencies?

**(c) (1 point)** Later, another colleague sends you a new Bayesian Network. In this network, there are only five nodes, for the random variables A, B, C, D, and E. All variables are Boolean. In the Bayesian Network, there is a directed edge from A to B, from A to C, from B to C, from C to D, and from C to E. There are no other edges in this network. In particular, there is no edge from A to D or from D to A. Does this network structure imply that D is independent from A? Explain why or why not.

The colleague sends you all the conditional probability tables (CPTs) for this Bayesian Network. How would you use them to compute the probability of E given A? Provide the formula.

**(d) (1 point)** Are smaller Markov blankets better when performing inference using Gibbs sampling? Briefly explain in one or two sentences why or why not.

### Solution

**(a). Bayes calculation.** 令

$$
y=\Pr(Y),\qquad a=\Pr(A),\qquad s=\Pr(S).
$$

题目给出的 population constraint 是 $a=y+s$，再结合 $y+a+s=1$，所以

$$
a=\frac12,\qquad y+s=\frac12.
$$

令 $T$ 表示使用 TalkNow 的 event。由 Bayes' rule，

$$
\Pr(Y\mid T)
=\frac{\Pr(T\mid Y)\Pr(Y)}{\Pr(T\mid Y)\Pr(Y)+\Pr(T\mid A)\Pr(A)+\Pr(T\mid S)\Pr(S)}
=\frac{0.8y}{0.8y+0.4a+0.2s}.
$$

代入 $a=1/2$、$s=1/2-y$，得到

$$
\Pr(Y\mid T)=\frac{0.8y}{0.6y+0.3}.
$$

因此，严格按题面，答案仍依赖于 young 与 senior 的 population split，并没有唯一 numerical value。若另加题面未写出的 equal-population assumption $y=s=1/4$，才有

$$
\Pr(Y\mid T)=\frac{0.8\cdot(1/4)}{0.8\cdot(1/4)+0.4\cdot(1/2)+0.2\cdot(1/4)}
=\frac{0.2}{0.45}=\frac49.
$$

所以 $4/9$ 只能作为该额外假设下的答案。

**(b). Labeled DAG count.** 令 $a_n$ 表示 $n$ 个 labeled vertices 上的 Bayesian-network DAG 数量。DAG 必须没有 directed cycle，因此不能把每个 ordered pair 的两种 edge choices 独立相乘。对 source vertices 的集合使用 inclusion--exclusion，得到 exact recurrence

$$
a_0=1,
\qquad
a_n=\sum_{k=1}^{n}(-1)^{k+1}\binom{n}{k}2^{k(n-k)}a_{n-k}
\quad(n\ge1).
$$

其中选择 $k$ 个 source vertices 后，从它们指向其余 $n-k$ 个 vertices 的 edges 有 $2^{k(n-k)}$ 种，剩余 vertices 上递归计数 $a_{n-k}$；alternating signs 负责 inclusion--exclusion 去除不满足 source 条件的 graphs。代入 $n=12$ 得

$$
a_{12}=521939651343829405020504063.
$$

故按 usual labeled-DAG convention，12 个 random variables 有上述数量的可能 Bayesian-network structures。

**(c). D-separation and CPT summation.** 图结构不蕴含 $D$ 与 $A$ 独立。虽然没有 direct edge $A\to D$，但存在 directed path $A\to C\to D$（以及 $A\to B\to C\to D$）。这些路径上的中间节点都是 non-collider，且没有被 conditioning，因此在 d-separation 中保持 active；所以不能推出 marginal independence $A\perp D$。特殊 CPT 数值可能产生 accidental independence，但那不是图结构保证的结论。

该 Bayesian network 的 factorization 为

$$
\Pr(a,b,c,d,e)
=\Pr(a)\Pr(b\mid a)\Pr(c\mid a,b)\Pr(d\mid c)\Pr(e\mid c).
$$

固定 Boolean values $A=a$、$E=e$，对未观测的 $B,C,D\in\{0,1\}$ 做 marginalization：

$$
\Pr(E=e\mid A=a)
=\sum_{b=0}^{1}\sum_{c=0}^{1}\sum_{d=0}^{1}
\Pr(b\mid a)\Pr(c\mid a,b)\Pr(d\mid c)\Pr(e\mid c).
$$

由于 $D$ 的 CPT 满足 $\sum_{d=0}^{1}\Pr(d\mid c)=1$，可以 sum out $D$，得到更简洁的 formula

$$
\Pr(E=e\mid A=a)
=\sum_{b=0}^{1}\sum_{c=0}^{1}
\Pr(b\mid a)\Pr(c\mid a,b)\Pr(e\mid c).
$$

**(d). Markov blanket size.** 只有当缩小后的集合仍是 correct Markov blanket 时，smaller blanket 才通常更好。Gibbs sampling 根据 Markov blanket conditional distribution 更新变量；变量较少通常意味着更少的 CPT factors 与更低的 single-update cost。但不能任意删除 required parent、child 或 child 的其他 parent（co-parent），否则 conditional distribution 会改变，Gibbs sampler 也就不再正确。
## [PER22F-NET3]

### Problem

> Source note: Page 12 of the `Fall 2022 IIIS Graduate Prelim Exam - Network Written Exam` confirms Problem 3 parts (a)--(b). The page-13 (b)--(d) items belong to Problem 4 and are not included here; this problem is mapped to Basic Mathematics because its content is probability and random variables.

3. (Exponential Random Variable (12pt - 6pt each)) Let $K$ be a random variable and let $X_1, X_2, ..., X_K$ be a set of i.i.d. exponential random variables with rate $\mu$ (independent of $K$).

(a) Compute

$$
\mathbb{E}\{X_1+2X_2\mid X_1+X_2+X_3+X_4\}.
$$

(b) Suppose $K$ takes values uniformly at random in $\{1,2,\ldots,100\}$. Compute $\operatorname{Var}(\min[X_1,X_2,\ldots,X_K])$, i.e., the variance of $\min[X_1,X_2,\ldots,X_K]$.

### Solution

**(a).** 题目中的 expression 涉及 $X_1,X_2,X_3,X_4$，因此以下假设 $K\ge4$（或者将 conditional expectation 理解为在事件 $K\ge4$ 上条件化）。令

$$
S=X_1+X_2+X_3+X_4.
$$

前四个变量是同 rate $\mu$ 的 independent exponential random variables。它们归一化后的 vector 与 $S$ independent，并服从 symmetric Dirichlet distribution：

$$
\left(\frac{X_1}{S},\frac{X_2}{S},\frac{X_3}{S},\frac{X_4}{S}\right)
\sim \operatorname{Dirichlet}(1,1,1,1).
$$

由 symmetry，在给定 $S$ 时每个 coordinate 的 conditional mean 都是 $1/4$。因此

$$
\begin{aligned}
\mathbb{E}[X_1+2X_2\mid S]
&=S\,\mathbb{E}\left[\frac{X_1}{S}+2\frac{X_2}{S}\,\middle|\,S\right]\\
&=S\left(\frac14+2\cdot\frac14\right)
=\frac34S.
\end{aligned}
$$

代回 $S$ 的定义，得到

$$
\boxed{\mathbb{E}[X_1+2X_2\mid X_1+X_2+X_3+X_4]
=\frac34\left(X_1+X_2+X_3+X_4\right).}
$$

**(b).** 令 $M=\min(X_1,\ldots,X_K)$。先固定 $K=k$。由 independent exponential variables 的 survival probabilities 相乘，

$$
\Pr(M>t\mid K=k)=\prod_{i=1}^k\Pr(X_i>t)=e^{-k\mu t},
\qquad t\ge0,
$$

所以 $M\mid(K=k)\sim\operatorname{Exp}(k\mu)$，从而

$$
\mathbb{E}[M\mid K=k]=\frac{1}{k\mu},
\qquad
\operatorname{Var}(M\mid K=k)=\frac{1}{k^2\mu^2}.
$$

由于 $K$ 在 $\{1,\ldots,100\}$ 上 uniform，应用 law of total variance：

$$
\begin{aligned}
\operatorname{Var}(M)
&=\mathbb{E}\left[\operatorname{Var}(M\mid K)\right]
 +\operatorname{Var}\left(\mathbb{E}[M\mid K]\right)\\
&=\frac{1}{100\mu^2}\sum_{k=1}^{100}\frac{1}{k^2}
 +\left[\frac{1}{100\mu^2}\sum_{k=1}^{100}\frac{1}{k^2}
 -\left(\frac{1}{100\mu}\sum_{k=1}^{100}\frac{1}{k}\right)^2\right]\\
&=\frac{2}{100\mu^2}\sum_{k=1}^{100}\frac{1}{k^2}
 -\left(\frac{1}{100\mu}\sum_{k=1}^{100}\frac{1}{k}\right)^2.
\end{aligned}
$$

令 harmonic sums

$$
H_{100}=\sum_{k=1}^{100}k^{-1},
\qquad
H_{100}^{(2)}=\sum_{k=1}^{100}k^{-2},
$$

则可将答案写成

$$
\boxed{\operatorname{Var}(M)=\frac{1}{\mu^2}\left(\frac{2H_{100}^{(2)}}{100}-\frac{H_{100}^2}{100^2}\right).}
$$

## [PER22F-NET4]

### Problem

> Source note: Pages 12--13 of the `Fall 2022 IIIS Graduate Prelim Exam - Network Written Exam` provide the complete transcribed problem; it is mapped here to Basic Mathematics because its content is a Poisson process and probability.

4. (Poisson Process (20pt - 5pt each)) The voters in a given town arrive at the place of voting according to a Poisson process $N(t)$ of rate $\lambda=100$ voters per hour. The voters independently vote for candidate $A$ and candidate $B$ each with probability $1/2$. Assume that the voting starts at time 0 and continues indefinitely.

(a) Conditioning on 1000 voters arriving during the first 10 hours of voting, find the probability that candidate $A$ receives $n$ of those votes.

(b) Let $T_n$ be the time of the $n$-th vote. Find the p.d.f. of $T_n$.

(c) Compute $\mathbb{E}\{T_4\mid N(1)=2\}$.

(d) Compute $\mathbb{E}\{N(4)-N(2)\mid N(1)=4\}$.

### Solution

**(a).** 在条件 $N(10)=1000$ 下，这 $1000$ 个 voters 的 candidate label 仍然相互 independent，且每个 voter 投给 candidate $A$ 的 probability 是 $1/2$。因此 $A$ 的 votes 数量 $Y_A$ 服从 Binomial distribution：

$$
Y_A\mid\{N(10)=1000\}\sim\operatorname{Binomial}(1000,1/2).
$$

所以对 $n=0,1,\ldots,1000$，

$$
\Pr\bigl(Y_A=n\mid N(10)=1000\bigr)
=\binom{1000}{n}\left(\frac12\right)^n\left(\frac12\right)^{1000-n}
=\binom{1000}{n}2^{-1000},
$$

而对其他 $n$，该 probability 为 $0$。

**(b).** 令 $W_i$ 表示第 $i$ 个 interarrival time。Poisson process 的 interarrival times $W_1,W_2,\ldots$ 是 i.i.d. $\operatorname{Exp}(\lambda)$，并且

$$
T_n=W_1+\cdots+W_n.
$$

因此 $T_n$ 服从 shape parameter 为 $n$、rate parameter 为 $\lambda$ 的 Gamma distribution，其 density 为

$$
f_{T_n}(t)=
\begin{cases}
\displaystyle\frac{\lambda^n t^{n-1}e^{-\lambda t}}{(n-1)!}, & t\ge0,\\
0, & t<0.
\end{cases}
$$

本题中 rate 是 $\lambda=100$ per hour。

**(c).** 条件 $N(1)=2$ 表示 time $1$ 之前恰好有两个 arrivals。由 Poisson process 的 independent increments，time $1$ 之后的过程是一个 rate 为 $\lambda$ 的 fresh Poisson process，并且与该 conditioning event independent。因此 $T_4-1$ 是这个 fresh process 的第二个 arrival time，从而

$$
T_4\mid\{N(1)=2\}\overset{d}=1+\operatorname{Gamma}(2,\lambda).
$$

于是

$$
\mathbb{E}[T_4\mid N(1)=2]
=1+\frac{2}{\lambda}
=1+\frac{2}{100}
=1.02\text{ hours}.
$$

**(d).** 增量 $N(4)-N(2)$ 统计 interval $(2,4]$ 内的 arrivals。由 independent increments，它与 $N(1)$ independent，并服从 mean 为 $\lambda(4-2)$ 的 Poisson distribution。因此

$$
\mathbb{E}[N(4)-N(2)\mid N(1)=4]
=\mathbb{E}[N(4)-N(2)]
=\lambda(4-2)=100\cdot2=200.
$$

## [PER22F-NET5]

### Problem

> Source note: This problem is from page 13 of the `Fall 2022 IIIS Graduate Prelim Exam - Network Written Exam`; it is mapped here to Basic Mathematics because its content is probability and random variables.

5. (Probability and Random Variable (24pt, 8pt each))

(a) Let $A$ and $B$ be two events with probabilities $\operatorname{Prob}\{A\}=3/4$ and $\operatorname{Prob}\{B\}=1/3$. Show that

$$
\frac{1}{12}\leq \operatorname{Prob}\{A\cap B\}\leq \frac{1}{3}. \tag{1}
$$

(b) Let $X$ be a random variable with mean 1 and variance 0.5. Show that

$$
\mathbb{E}\{2X+3X^2+X^4\}\geq 8.5. \tag{2}
$$

(c) Let $A_1,A_2,\ldots$ be a sequence of arbitrary events for which

$$
\sum_{m=1}^{\infty}\operatorname{Prob}\{A_m\}<\infty.
$$

Show that

$$
\operatorname{Prob}\left\{\bigcap_{n=1}^{\infty}\bigcup_{m=n}^{\infty}A_m\right\}=0. \tag{3}
$$

### Solution

**(a).** 因为 $A\cap B\subseteq A$ 且 $A\cap B\subseteq B$，交集的 upper bound 由 monotonicity 给出：

$$
\Pr(A\cap B)\le\min\{\Pr(A),\Pr(B)\}
=\min\left\{\frac34,\frac13\right\}=\frac13.
$$

再用 inclusion--exclusion identity 以及 $\Pr(A\cup B)\le1$，得到 lower bound：

$$
\Pr(A\cap B)=\Pr(A)+\Pr(B)-\Pr(A\cup B)
\ge\frac34+\frac13-1=\frac1{12}.
$$

因此

$$
\boxed{\frac1{12}\le\Pr(A\cap B)\le\frac13.}
$$

**(b).** 由 mean 和 variance 的关系，先计算 second moment：

$$
\mathbb{E}[X^2]=\operatorname{Var}(X)+(\mathbb{E}[X])^2
=0.5+1=1.5.
$$

若 $\mathbb E[X^4]=+\infty$，目标 inequality 立即成立。否则，对 random variable $X^2$ 使用 nonnegativity of variance：

$$
0\le\operatorname{Var}(X^2)
=\mathbb{E}[X^4]-\bigl(\mathbb{E}[X^2]\bigr)^2,
$$

所以 $\mathbb{E}[X^4]\ge(1.5)^2=2.25$。代入原表达式，

$$
\begin{aligned}
\mathbb{E}[2X+3X^2+X^4]
&=2\mathbb{E}[X]+3\mathbb{E}[X^2]+\mathbb{E}[X^4]\\
&\ge2+3(1.5)+2.25\\
&=8.75\ge8.5.
\end{aligned}
$$

故题目要求的 lower bound $8.5$ 成立；实际上 moment inequality 给出了更强的 bound $8.75$，不应把 $8.5$ 当作等号值。

**(c).** 定义 tail event

$$
E_n=\bigcup_{m=n}^{\infty}A_m.
$$

这些事件构成 decreasing sequence。由 union bound，

$$
\Pr(E_n)\le\sum_{m=n}^{\infty}\Pr(A_m).
$$

已知 $\sum_{m=1}^{\infty}\Pr(A_m)<\infty$，因此其 tail sum 趋于 $0$，从而 $\Pr(E_n)\to0$。再利用 probability measure 的 continuity from above，

$$
\Pr\left(\bigcap_{n=1}^{\infty}E_n\right)
=\lim_{n\to\infty}\Pr(E_n)=0.
$$

事件 $\bigcap_{n\ge1}E_n$ 正是 infinitely many of the $A_m$ occur 的事件，所以这就是 first Borel--Cantelli lemma；整个证明不需要 independence assumption。

## [ENT26-M3]

### Problem

*Reconstructed from post-exam recollections; wording may be approximate.*

**3. Probability and Statistics (15 points)**

**3(a). Conditional Expectation and Squared Loss (5 points)** Given a joint distribution of $(X,Y)$, prove that the function minimizing mean squared error is

$$
\operatorname*{arg\,min}_{f} \mathbb{E}\left[(f(X)-Y)^2\right] = \mathbb{E}[Y \mid X].
$$

**3(b). Linear Transformation of a Gaussian (5 points)** Let

$$
X \sim \mathcal{N}(2,1).
$$

Find the distribution of $3X + 4$.

**3(c). Difference of Two Uniform Random Variables (5 points)** Let $X,Y \overset{\mathrm{i.i.d.}}{\sim} U(0,1)$. Find the probability density function of

$$
Z = X - Y.
$$

### Solution

**3(a). Conditional expectation as the squared-loss minimizer.** 令 $m(X)=\mathbb{E}[Y\mid X]$，并假设 $\mathbb{E}[Y^2]<\infty$；优化范围是所有可测且 squared risk 有限的 predictor $f(X)$。将误差写成

$$
Y-f(X)=\bigl(Y-m(X)\bigr)+\bigl(m(X)-f(X)\bigr).
$$

由于 $m(X)-f(X)$ 是 $X$ 的函数，利用 conditional expectation 的 tower property 和 $\mathbb{E}[Y-m(X)\mid X]=0$，交叉项满足

$$
\begin{aligned}
\mathbb{E}\left[(Y-m(X))(m(X)-f(X))\right]
&=\mathbb{E}\left[\mathbb{E}\left[(Y-m(X))(m(X)-f(X))\mid X\right]\right]\\
&=\mathbb{E}\left[(m(X)-f(X))\mathbb{E}[Y-m(X)\mid X]\right]=0.
\end{aligned}
$$

因此得到 squared-loss 的 orthogonal decomposition：

$$
\begin{aligned}
\mathbb{E}\left[(f(X)-Y)^2\right]
&=\mathbb{E}\left[(Y-m(X))^2\right]
 +\mathbb{E}\left[(m(X)-f(X))^2\right].
\end{aligned}
$$

第一项与 $f$ 无关，第二项非负，所以 minimum 在 $f(X)=m(X)=\mathbb{E}[Y\mid X]$ 时取得。故

$$
\operatorname*{arg\,min}_{f}\mathbb{E}\left[(f(X)-Y)^2\right]=\mathbb{E}[Y\mid X],
$$

且 minimizer 在 $P_X$-almost surely 意义下唯一。

**3(b). Linear transformation of a Gaussian.** 采用 $\mathcal{N}(\mu,\sigma^2)$ 的第二个参数表示 variance 的约定。Gaussian affine transformation theorem 表明：若 $X\sim\mathcal{N}(\mu,\sigma^2)$，则 $aX+b\sim\mathcal{N}(a\mu+b,a^2\sigma^2)$。这里

$$
\mathbb{E}[3X+4]=3\cdot 2+4=10,\qquad
\operatorname{Var}(3X+4)=3^2\cdot 1=9.
$$

所以

$$
3X+4\sim\mathcal{N}(10,9).
$$

**3(c). Difference of two independent uniform random variables.** 因为 $X,Y$ independent 且各自在 $[0,1]$ 上的 density 为 $1$，对 $Z=X-Y$ 使用 difference 的 convolution formula：

$$
f_Z(z)=\int_{\mathbb{R}}f_X(x)f_Y(x-z)\,dx.
$$

被积函数非零当且仅当 $x\in[0,1]$ 且 $x-z\in[0,1]$，也就是 $x\in[0,1]\cap[z,z+1]$。因此 $f_Z(z)$ 等于这两个区间的 intersection length：

$$
f_Z(z)=
\begin{cases}
1+z, & -1\le z\le 0,\\
1-z, & 0<z\le 1,\\
0, & \text{otherwise}.
\end{cases}
$$

所以 support 是 $[-1,1]$，这是一个 symmetric triangular density；端点处的取值不影响分布。归一化检查为

$$
\int_{-1}^{0}(1+z)\,dz+\int_{0}^{1}(1-z)\,dz
=\frac12+\frac12=1,
$$

因此该 piecewise function 确实是 $Z$ 的 probability density function。

## [ENT26-M4]

### Problem

*Reconstructed from post-exam recollections; wording may be approximate.*

**4. Combinatorics (5 points)**

There are $n$ identical coins and $k$ distinct children. Each child must receive at least three coins. How many distributions are possible?

### Solution

假设 $n$ 是非负整数且 $k\ge 1$，令 $x_i$ 表示第 $i$ 个 distinct child 收到的 coins 数量。由于 coins identical 而 children distinct，问题等价于计数满足下列约束的 integer allocations：

$$
x_1+x_2+\cdots+x_k=n, \qquad x_i\ge 3 \quad (1\le i\le k).
$$

若 $n<3k$，每个 child 至少得到三枚 coins 所需的 minimum total 超过 $n$，因此不存在 valid distribution，答案为 $0$。若 $n\ge 3k$，先给每个 child 分配三枚 coins，再定义

$$
y_i=x_i-3\ge0.
$$

这个变量替换在 valid distributions $(x_1,\ldots,x_k)$ 与下列 nonnegative integer solutions 之间建立了一个 bijection：

$$
y_1+y_2+\cdots+y_k=n-3k.
$$

根据 combinatorics 中的 stars-and-bars theorem，右侧方程的解数为

$$
\binom{(n-3k)+k-1}{k-1}=\binom{n-2k-1}{k-1}.
$$

因此，所求 distributions 数量为

$$
\begin{cases}
\displaystyle\binom{n-2k-1}{k-1}, & n\ge 3k,\\
0, & n<3k.
\end{cases}
$$

<!-- 按主题和来源顺序整理题目。每道题保留 Problem 和 Solution。 -->

## [PER22F-12]

### Problem

> Source note: Page 8 of the `PER22F` Optional Problems section; included under Basic Mathematics as a convex-optimization supplement.

**Problem 12. convex optimization (7pts).**

For a function $f$, we define the proximal operation as follows:

$$
\operatorname{prox}_{\lambda f}(v) = \operatorname*{arg\,min}_{x}\left(f(x) + \frac{1}{\lambda}\|x-v\|^2\right)
$$

where $\lambda > 0$ is some constant. In many optimization algorithm (especially when $f$ is non-smooth), one may use proximal operation as a replacement of the gradient descent operation.

1. (2pts) Show that when $\lambda \to 0$, $\operatorname{prox}_{\lambda f}(v)$ is approximately a gradient descent operation (when $f$ is differentiable at $v$).

2. (2pts) For convex function $f$, show that $x^*$ minimizes $f$ iff $x^* = \operatorname{prox}_{f}(x^*)$. (the gradient descent operation also share this property)

3. (1pt) Suppose $B$ is a convex set and $I_B$ is the indicator function (0 in $B$ and infinity outside $B$). What is $\operatorname{prox}_{I_B}(v)$?

4. (2pts) Show how to compute $\operatorname{prox}_{I_B}(v)$ efficiently when $B$ is an $\ell_1$-ball in $\mathbb{R}^d$ (i.e., $\{x \in \mathbb{R}^d \mid \|x\|_1 \le 1\}$). You should not use general convex programming for this problem, which is not efficient enough. Write down your algorithm and its running time. (hint: try to solve the problem in 2d first).

### Solution

**(1) Small-$\lambda$ limit.** 令 $x_\lambda=\operatorname{prox}_{\lambda f}(v)$，并假设 $f$ 在 $v$ 附近可微，且当 $\lambda\to0$ 时该 proximal minimizer 满足 $x_\lambda\to v$。题面 objective 的 first-order condition 为

$$
\nabla f(x_\lambda)+\frac{2}{\lambda}(x_\lambda-v)=0.
$$

因此

$$
x_\lambda=v-\frac{\lambda}{2}\nabla f(x_\lambda)
=v-\frac{\lambda}{2}\nabla f(v)+o(\lambda).
$$

所以 proximal step 在一阶近似下就是一个 gradient-descent step，step size 为 $\lambda/2$。这里的 factor $1/2$ 由题面定义强制决定，因为题面使用 $\|x-v\|^2/\lambda$，而不是常见的 $\|x-v\|^2/(2\lambda)$。

**(2) Fixed points and minimizers.** 将 $\operatorname{prox}_{f}$ 解释为参数 $\lambda=1$ 时的 proximal operator，并假设 $f$ 是 proper、closed 且 convex。若 $x^*$ 是 $f$ 的 minimizer，则对任意 $x$，

$$
f(x)+\|x-x^*\|^2\ge f(x^*)+\|x^*-x^*\|^2=f(x^*),
$$

所以 $x^*=\operatorname{prox}_{f}(x^*)$。

反过来，若 $x^*=\operatorname{prox}_{f}(x^*)$，则函数

$$
x\mapsto f(x)+\|x-x^*\|^2
$$

在 $x=x^*$ 处满足 subgradient optimality condition：

$$
0\in\partial f(x^*)+2(x^*-x^*)=\partial f(x^*).
$$

对于 convex function，$0\in\partial f(x^*)$ 等价于 $x^*$ 是 global minimizer。因此

$$
x^*\text{ minimizes }f\quad\Longleftrightarrow\quad x^*=\operatorname{prox}_{f}(x^*).
$$

**(3) Proximal map of an indicator.** 若 $B$ 是 closed convex set，indicator function $I_B$ 在 $B$ 内为 $0$、在外为 $+\infty$，于是

$$
\operatorname{prox}_{I_B}(v)
=\operatorname*{arg\,min}_{x\in B}\|x-v\|^2
=P_B(v),
$$

这就是 $v$ 到 $B$ 的 Euclidean projection。proximal objective 中平方距离前的正系数不会改变 minimizer。

**(4) Projection onto the unit $\ell_1$ ball.** 需要求解下面的 constrained projection problem：

$$
\min_x \frac12\|x-v\|_2^2
\quad\text{subject to}\quad \sum_{i=1}^d|x_i|\le1.
$$

若 $\|v\|_1\le1$，直接 return $x=v$。否则约束 active；由 KKT conditions 可得 multiplier $\tau>0$，并得到 coordinatewise 的 soft-thresholding solution

$$
x_i=\operatorname{sign}(v_i)\max(|v_i|-\tau,0).
$$

将 $|v_1|,\ldots,|v_d|$ 按降序排列为 $\mu_1\ge\mu_2\ge\cdots\ge\mu_d$，并令 $S_j=\sum_{i=1}^j\mu_i$。设置

$$
\rho=\max\left\{j\in\{1,\ldots,d\}:\mu_j-\frac{S_j-1}{j}>0\right\},
\qquad
\tau=\frac{S_\rho-1}{\rho}.
$$

随后 return

$$
x_i=\operatorname{sign}(v_i)\max(|v_i|-\tau,0),\qquad i=1,\ldots,d.
$$

sorting step 的 cost 是 $O(d\log d)$，prefix scan 与 output construction 各需 $O(d)$。因此 total running time 为 $O(d\log d)$，auxiliary storage 为 $O(d)$。也可以使用 linear-time selection variant 来避免 sorting，但题目要求下排序算法已经足够。

## [OPT25M-1]

### Problem

**Problem 1. Polyhedron [20pts]** Consider the problem of minimizing $c^Tx$ over the set
$$
P=\{x\in\mathbb R^n\mid Ax=b,Dx\le f,Ex\le g\}
$$
Let $x^*\in P$ satisfy $Dx^*=f,Ex^*<g$. Show that the set of feasible directions at point $x^*$ is
$$
\{d\in\mathbb R^n\mid Ad=0, Dd\le 0\}
$$

### Solution

把 $x^*$ 处的 feasible direction 定义为：存在 $\varepsilon_0>0$，使得对所有 $\varepsilon\in[0,\varepsilon_0]$ 都有 $x^*+\varepsilon d\in P$。下面分别证明必要性和充分性。

**Necessity.** 设 $d$ 是 feasible direction。对任意足够小的正数 $\varepsilon$，等式约束给出

$$
A(x^*+\varepsilon d)=b=Ax^*.
$$

相减并利用 $\varepsilon>0$，得到 $Ad=0$。题设 $Dx^*=f$ 表示所有 $D$-inequality 都是 active；可行性要求

$$
Dx^*+\varepsilon Dd=D(x^*+\varepsilon d)\le f=Dx^*.
$$

因此 $Dd\le0$ componentwise。于是每个 feasible direction 都属于 $\{d:Ad=0,\ Dd\le0\}$。

**Sufficiency.** 反过来，设 $Ad=0$ 且 $Dd\le0$。对任意 $\varepsilon\ge0$，等式与 active inequalities 分别满足

$$
A(x^*+\varepsilon d)=Ax^*+\varepsilon Ad=b,
$$

以及

$$
D(x^*+\varepsilon d)=Dx^*+\varepsilon Dd\le Dx^*=f.
$$

还需保证 inactive $E$-inequalities $Ex\le g$。令第 $j$ 行的 slack 为

$$
s_j=g_j-(Ex^*)_j>0.
$$

记 $J_+=\{j:(Ed)_j>0\}$。当 $(Ed)_j\le0$ 时，该行对所有 $\varepsilon\ge0$ 自动成立，因为

$$
(Ex^*)_j+\varepsilon(Ed)_j\le(Ex^*)_j<g_j.
$$

当 $(Ed)_j>0$ 时，第 $j$ 行成立的条件是

$$
0\le\varepsilon\le\frac{s_j}{(Ed)_j}.
$$

由于 $E$ 只有有限行，且每个 $s_j>0$，可以选择统一的 positive step size：

$$
\varepsilon_0=
\begin{cases}
1, & J_+=\varnothing,\\
\displaystyle\min\left(1,\ \min_{j\in J_+}\frac{s_j}{(Ed)_j}\right), & J_+\ne\varnothing.
\end{cases}
$$

该 $\varepsilon_0$ 严格为正，并保证对所有 $\varepsilon\in[0,\varepsilon_0]$ 都有 $E(x^*+\varepsilon d)\le g$。因此 $d$ 确实是 feasible direction，两个包含关系合并得到

$$
\boxed{\mathcal F(x^*)=\{d\in\mathbb R^n:Ad=0,\ Dd\le0\}.}
$$

## [OPT25M-2]

### Problem

**Problem 2. Linear duality [20pts]** Consider a standard LP:
$$
\begin{aligned}
\min_x~~&~~c^Tx\\
\text{s.t.}~~~&~~Ax=b\\
			 &~~x\ge 0
\end{aligned}
$$

- Write out its dual form.
- Let $p^*$ be a known optimal dual solution. Explain how to compute the optimal primal solution by solving a linear system.

### Solution

先写出 primal LP：

$$
\min_x c^Tx\quad\text{subject to }Ax=b,\quad x\ge0.
$$

对 equality constraint 引入 free multiplier $p$，取如下 Lagrangian sign convention：

$$
L(x,p)=c^Tx+p^T(b-Ax)=b^Tp+(c-A^Tp)^Tx,
$$

由于 $x\ge0$，对 $x$ 取 infimum 时，只有在 $c-A^Tp\ge0$ 时结果有限；此时 infimum 等于 $b^Tp$。因此 LP dual 为

$$
\boxed{
\begin{aligned}
\max_p\quad & b^Tp\\
\text{subject to}\quad & A^Tp\le c,
\end{aligned}}
$$

其中 $p$ 不受符号限制（free），因为 primal constraint $Ax=b$ 是 equality。

下面给定一个 optimal dual solution $p^*$。定义 reduced-cost vector

$$
r=c-A^Tp^*\ge0.
$$

在 primal/dual feasibility 且 optimum attained 的 usual assumptions 下，complementary slackness 告诉我们：任意 primal optimum $x^*$ 都满足

$$
x_i^*r_i=0\qquad\text{for every }i.
$$

所以只要 $r_i>0$，就必有 $x_i^*=0$。令 zero reduced-cost support 为

$$
J=\{i:r_i=0\}.
$$

把 primal feasibility equations 限制到这些 columns，求解

$$
A_{:,J}x_J=b,\qquad x_J\ge0,
$$

并将 $i\notin J$ 的变量设为 $x_i=0$。如果该 restricted linear system 找到一个 nonnegative feasible solution，则其 objective value 为

$$
c^Tx=(A^Tp^*+r)^Tx=(p^*)^TAx+r^Tx=(p^*)^Tb,
$$

其中用了 $Ax=b$ 和 $r^Tx=0$。这个值等于 dual optimum；由 strong duality，所得 primal feasible vector 就是 optimal primal solution。

该 restricted system 可能有多个 solutions，也可能对某个 support choice 根本无解，因此必须实际求解并检查 nonnegativity。若要得到一个 basic optimal solution，可在 $J$ 中选取线性无关且 spanning 所需 rank 的列集合 $B\subseteq J$（当 $A$ full row rank 时，通常取 $|B|=\operatorname{rank}(A)$），求解

$$
A_{:,B}x_B=b,
$$

把其他 variables 全部设为 zero，并且只在 $x_B\ge0$ 时保留该解。由于 degeneracy 或多个 zero reduced costs，primal optimum 可能不唯一；因此仅凭 $p^*$ 通常不能确定唯一的 $x^*$。

## [OPT25M-3]

### Problem

**Problem 3. Lagrangian duality [20pts]** Let $f:\mathbb R^n\to\mathbf R$ be second-order differentiable, with positive definite Hessian $H:=\nabla^2f(x)\succ 0$. The *Newton decrement* at $x$ is
$$
\lambda(x)^2:=\nabla f(x)^TH^{-1}\nabla f(x)
$$

- Consider the quadratic program
  $$
  \begin{aligned}
  \max_{v\in\mathbb R^n}~~&~~-\nabla f(x)^Tv&\text{s.t.}~~&~~v^THv\le 1
  \end{aligned}
  $$
  Write the Lagrangian and KKT conditions. Show that any maximizer has the form
  $$
  v^*=-\dfrac{H^{-1}\nabla f(x)}{\sqrt{\nabla f(x)^TH^{-1}\nabla f(x)}}
  $$

- Prove the identity 
  $$
  \lambda(x)=\sup_{v\neq 0}\dfrac{-\nabla f(x)^Tv}{(v^THv)^{1/2}}
  $$

### Solution

令 $g=\nabla f(x)$，考虑以下 quadratic program：

$$
\max_v\ -g^Tv\qquad\text{subject to }v^THv\le1,
$$

其中 Hessian $H\succ0$。把 constraint 写成 $1-v^THv\ge0$，其 Lagrangian 为

$$
L(v,\nu)=-g^Tv+\nu(1-v^THv),\qquad \nu\ge0.
$$

对应的 KKT conditions 为

$$
\begin{aligned}
&v^THv\le1,\\
&\nu\ge0,\\
&-g-2\nu Hv=0,\\
&\nu(1-v^THv)=0.
\end{aligned}
$$

先考虑 non-degenerate case $g\ne0$。最优点不可能位于 feasible set 的 interior：从任意 interior feasible $v$ 沿 $-H^{-1}g$ 做足够小的移动，objective 会增加。因此 constraint 必须 active，且由 stationarity 可知 $\nu>0$。Stationarity 给出

$$
v=-\frac{1}{2\nu}H^{-1}g.
$$

代入 active constraint $v^THv=1$，得到

$$
1=\frac{1}{4\nu^2}g^TH^{-1}g.
$$

令 Newton decrement $\lambda=\sqrt{g^TH^{-1}g}>0$。于是 $2\nu=\lambda$，从而

$$
\boxed{v^*=-\frac{H^{-1}g}{\sqrt{g^TH^{-1}g}}}.
$$

若 $g=0$，则 $\lambda=0$ 且 objective 恒等于零，所有 feasible $v$ 都是最优解；此时 $v^*$ 公式的 denominator 为零而 undefined，因此不能在这个 degenerate case 使用该归一化表达式。

下面证明 supremum identity。由于 $H\succ0$，取其 symmetric positive-definite square root $H^{1/2}$，并令

$$
w=H^{1/2}v,\qquad q=H^{-1/2}g.
$$

当 $v\ne0$ 时，由 $H^{1/2}$ 可逆知 $w\ne0$，且

$$
\frac{-g^Tv}{(v^THv)^{1/2}}
=\frac{-q^Tw}{\|w\|_2}.
$$

应用 Cauchy--Schwarz inequality，得到

$$
\frac{-q^Tw}{\|w\|_2}\le\frac{\|q\|_2\|w\|_2}{\|w\|_2}
=\|q\|_2
=\sqrt{g^TH^{-1}g}
=\lambda.
$$

当 $g\ne0$ 时，取 $w=-q$（或其任意 positive multiple）即可达到 equality；等价地，$v$ 取与 $-H^{-1}g$ proportional 的向量。因此 supremum 等于 $\lambda$。当 $g=0$ 时，对每个 $v\ne0$，ratio 都是 $0$，其 supremum 同样为 $0=\lambda$。所以在所有情形下

$$
\boxed{\lambda(x)=\sup_{v\ne0}\frac{-\nabla f(x)^Tv}{(v^THv)^{1/2}}}.
$$

## [OPT25M-4]

### Problem

**Problem 4. Epigraphs of Convex Polynomials are SDR [40pts]** Fix an integer $k\ge 0$. For $y=(y_0,y_1,\cdots,y_{2k})\in \mathbb R^{2k+1}$ define the *Hankel map* $\mathcal M:\mathbb R^{2k+1}\to \mathbf S^{k+1}$ by 
$$
(\mathcal M(y))_{ij}=y_{i+j},~~~~~~~i,j=0,\cdots,k
$$
and equip $\mathbb R^{2k+1}$ with the standard dot product and $\mathbf S^{k+1}$ with the Frobenius inner product.

The *adjoint* $\mathcal M^*:\mathbf S^{k+1}\to \mathbb R^{2k+1}$ is the unique linear map satisfying $\langle \mathcal M(y),X\rangle = \langle y,\mathcal M^*X\rangle$ for all $y$ and $X$; explicitly, 
$$
(\mathcal M^*X)_{l} = \sum_{i=0}^{l}X_{i,l-i},~~~~~~~l=0,\cdots,2k
$$
Terms with indices outside the matrix range are omitted.
 A set $S\subseteq \mathbb R^{m}$ is *spectrahedrally representable (SDR)* if there are symmetric matrices $A_0,A_1,\cdots,A_m,B_1,\cdots,B_r$ such that
$$
S=\{x\in\mathbb R^m\mid \exists z\in\mathbb R^r: A_0+\sum_{i=1}^{m}x_iA_i+\sum_{j=1}^{r}z_jB_j\succeq 0\}
$$
Let $\pi(x)=\sum_{l=0}^{2k}\pi_lx^l$ be a real polynomial of even degree $2k$ that is convex on $\mathbb R$. Denote its epigraph by
$$
\text{epi}(\pi)=\{(t,x)\in\mathbb R^2:t\ge \pi(x)\}
$$
Define
$$
\mathcal X[\pi]=\{(t,x)\mid \exists y_2,\cdots,y_{2k}\text{ such that }\mathcal H(y)\succeq 0,\sum_{l=0}^{2k}\pi_ly_l\le t\}
$$
where $y_0=1,y_1=x$, and $\mathcal H(y)=\mathcal M(y)$ is the Hankel matrix
$$
\mathcal H(y)=\begin{pmatrix}1&x&y_2&\cdots&y_k\\x&y_2&y_3&\cdots&y_{k+1}\\y_2&y_3&y_4&\cdots&y_{k+2}\\\vdots&\vdots&\vdots&\ddots&\vdots\\y_k&y_{k+1}&y_{k+2}&\cdots&y_{2k}\end{pmatrix}
$$
**Assumption (Hilbert's problem).** You may use without proof: the image $\mathcal M^*(\mathbf S_+^{k+1})$ is precisely the set of coefficient vectors of real univariate polynomials of degree $\le 2k$ that are nonnegative on $\mathbb R$.

**1.** *(Express SDR as LMIs, 10pts)* Given symmetric matrices $A_i,B_j$ that define a set $S$. Explain how to check whether $S$ is empty through semidefinite programming.

**2.** *(Easy direction: $\text{epi}(\pi)\subseteq \mathcal X[\pi]$, 15pts)* Prove that $\text{epi}(\pi)\subseteq \mathcal X[\pi]$.

**3.** *(Hard direction: $\mathcal X[\pi]\subseteq \text{epi}(\pi)$, 15pts)* Prove that $\mathcal X[\pi]\subseteq \text{epi}(\pi)$. Hint: consider the tangent line at $x$ and the nonnegative polynomial $q(z):=\pi(z)-[\pi(x)+\pi'(x)(z-x)]$.

Putting 2 and 3 together proves
$$
\mathcal X[\pi]= \text{epi}(\pi)
$$
so the epigraph of any univariate convex polynomial of even degree is SDR.

### Solution

**(1) Checking whether an SDR set is empty.** 对给定的 spectrahedrally representable set $S$，把原变量 $x\in\mathbb R^m$ 和 auxiliary variable $z\in\mathbb R^r$ 一起作为 SDP decision variables，求解下面 objective 恒为 $0$ 的 semidefinite feasibility problem：

$$
\begin{aligned}
\text{minimize}\quad &0\\
\text{subject to}\quad
&A_0+\sum_{i=1}^m x_iA_i+\sum_{j=1}^r z_jB_j\succeq0.
\end{aligned}
$$

这里的约束是一个 LMI。若 SDP feasible，则可行解的 $x$ component 属于 $S$；若 SDP infeasible，则不存在任何 $(x,z)$，所以 $S=\varnothing$。零 objective 只是把问题写成标准 SDP 的 feasibility device，真正要读取的是 solver 的 feasibility status。

**(2) Proving $\operatorname{epi}(\pi)\subseteq\mathcal X[\pi]$.** 取任意 $(t,x)\in\operatorname{epi}(\pi)$，即 $t\ge\pi(x)$。选择 auxiliary moments

$$
y_l=x^l,\qquad l=0,1,\ldots,2k.
$$

这满足 $y_0=1$、$y_1=x$。令 $v=(1,x,x^2,\ldots,x^k)^T$，则 Hankel map 给出的矩阵逐项满足

$$
\mathcal H(y)_{ij}=y_{i+j}=x^{i+j}=v_iv_j,
$$

从而 $\mathcal H(y)=vv^T\succeq0$，即该 LMI constraint 满足 PSD condition。同时

$$
\sum_{l=0}^{2k}\pi_ly_l
=\sum_{l=0}^{2k}\pi_lx^l
=\pi(x)\le t.
$$

因此这个 moment choice 是 $\mathcal X[\pi]$ 所需的 certificate，得到 $(t,x)\in\mathcal X[\pi]$。

**(3) Proving $\mathcal X[\pi]\subseteq\operatorname{epi}(\pi)$.** 取 $(t,x)\in\mathcal X[\pi]$，并选取其 witnessing sequence $y$，满足

$$
y_0=1,\qquad y_1=x,\qquad \mathcal H(y)=\mathcal M(y)\succeq0,
\qquad \sum_{l=0}^{2k}\pi_ly_l\le t.
$$

固定该 $x$，考虑 tangent line 的 remainder polynomial

$$
q(z)=\pi(z)-\bigl[\pi(x)+\pi'(x)(z-x)\bigr].
$$

因为 $\pi$ 在 $\mathbb R$ 上 convex，故对每个 real $z$ 有 $q(z)\ge0$。根据题设的 Hilbert assumption，$q$ 的 coefficient vector $q_{\mathrm{coef}}$ 属于 $\mathcal M^*(\mathbf S_+^{k+1})$，所以存在 PSD matrix $Q\succeq0$ 使得

$$
q_{\mathrm{coef}}=\mathcal M^*(Q).
$$

利用 Hankel map 的 adjoint identity 以及两个 PSD matrices 的 Frobenius inner product 非负性，得到

$$
0\le\langle\mathcal H(y),Q\rangle
=\langle\mathcal M(y),Q\rangle
=\langle y,\mathcal M^*(Q)\rangle
=\sum_{l=0}^{2k}q_ly_l.
$$

另一方面，按 $q$ 的 coefficient relation

$$
q(z)=\sum_{l=0}^{2k}\pi_lz^l-\pi(x)-\pi'(x)(z-x),
$$

并代入 $y_0=1$ 与 $y_1=x$，可得

$$
\begin{aligned}
\sum_{l=0}^{2k}q_ly_l
&=\sum_{l=0}^{2k}\pi_ly_l-\pi(x)y_0-\pi'(x)(y_1-xy_0)\\
&=\sum_{l=0}^{2k}\pi_ly_l-\pi(x).
\end{aligned}
$$

于是

$$
t\ge\sum_{l=0}^{2k}\pi_ly_l\ge\pi(x),
$$

即 $(t,x)\in\operatorname{epi}(\pi)$。当 $k=0$ 时，$y\in\mathbb R^{2k+1}=\mathbb R$ 仅含 $y_0$；按此一维 moment-vector 的自然约定，题面写出的 $y_1=x$ 不进入 Hankel/moment vector，而 $x$ 保持为自由的 epigraph coordinate。此时 $\pi$ 是 constant polynomial，$q\equiv0$，Hankel matrix 退化为 $\mathcal H=[1]$，且 $\sum_l\pi_ly_l=\pi_0=\pi(x)$，所以 $\mathcal X[\pi]=\{(t,x):t\ge\pi_0\}=\operatorname{epi}(\pi)$；因此该 boundary case 也成立。结合 (2) 与 (3)，得到

$$
\mathcal X[\pi]=\operatorname{epi}(\pi).
$$

