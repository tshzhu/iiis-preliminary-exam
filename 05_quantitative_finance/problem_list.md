# Quantitative Finance Problem List

## Source Scope

本文件按期货与期权、GBM、Black-Scholes、Markowitz/CAPM、多因子模型、统计套利、订单簿、金融机器学习的顺序整理题目。

当前收录的 PER/QF 真题为 `PER22F-QF19` 和 `PER22F-QF20`，均来自第 11 页的 Machine Learning and Quantitative Finance section。`course_Quantitative Finance (Jian Li)` 目录目前只有讲义，没有明确命名的课程考试文件，因此不作为考试题来源。

<!-- 按主题和来源顺序整理题目。每道题使用 AGENTS.md 规定的四段格式。 -->

## [PER22F-QF19]

### Problem

**Problem 19. Statistical Arbitrage (9 pts).**

1. Explain what is co-integration. You need math (not just words) to explain this notion. (3pts)

2. Why and how it can be used for designing statistical arbitrage strategy? (2pts)

3. What are the major theoretical considerations for designing such strategy (theoretically, what parameters you need to optimize? and how)? (2pts)

4. What practical aspects you should consider before actually executing such a strategy? (2pts)

### Solution

**1. 协整（Cointegration）。**

令 $X_t$ 和 $Y_t$ 表示两个资产价格，实践中通常使用 adjusted log prices。若两个序列都为 $I(1)$，但存在不全为零的向量 $(a,b)$，使得

$$
Z_t=aX_t+bY_t
$$

为 $I(0)$，即 stationary，则称二者 cointegrated。两资产情形通常写成

$$
Z_t=X_t-\alpha-\beta Y_t,
$$

其中 $\beta$ 是 hedge ratio，$\alpha$ 是 long-run intercept。可以对 residual 使用 error-correction regression：

$$
\Delta Z_t=\kappa Z_{t-1}+\sum_{j=1}^{p}\phi_j\Delta Z_{t-j}+\varepsilon_t.
$$

在该 augmented regression 中，$\kappa$ 为负且 statistically significant，支持拒绝 residual 存在 unit root 的原假设；Engle--Granger residual test 的判断应使用对应的 nonstandard critical values。等价地，在简单模型 $Z_t=\rho Z_{t-1}+u_t$ 中，stationarity 要求 $|\rho|<1$。Cointegration 比单纯的 high correlation 更强：相关性本身不能证明存在稳定的线性组合。

**2. 用于 statistical arbitrage。**

这个 stationary residual 可以作为可交易的 spread。只使用交易时点可获得的信息估计 $\alpha$ 和 $\beta$，并将 residual 标准化为

$$
S_t=\frac{Z_t-\widehat\mu_t}{\widehat\sigma_t}.
$$

当 $S_t$ 足够高时，spread 相对偏贵，可以 short $X$、long approximately $\widehat\beta$ units of $Y$；当 $S_t$ 足够低时采取相反方向。spread 回到 estimated mean 附近时平仓，并设置 stop-loss 和 maximum holding time。仓位还应满足 dollar exposure、volatility、factor exposure、leverage 和 margin 等约束。

其逻辑是：stationary spread 具有向长期均值回归的倾向，较大偏离可能带来两条腿的正 expected trading profit after costs。但这属于 statistical arbitrage，而不是 guaranteed risk-free arbitrage，因为估计的关系可能变化或失效。交易方向必须服从 $Z_t$ 的定义；特别是 hedge ratio 为负时，不能机械套用多空方向。

**3. 理论设计与参数优化。**

需要确定的主要 theoretical choices 包括：asset universe 或 asset basket，intercept 与 hedge ratio，estimation/re-estimation windows，cointegration model 中的 deterministic terms，entry/exit thresholds，stop-loss，maximum holding period，以及 position sizing 和 risk limits。可以用 Engle--Granger residual test 或 Johansen procedure 筛选 candidate cointegration relations，并在 rolling windows 中检查 cointegration vector 的 stability；mean-reversion speed 决定策略是否具有经济可交易性。

若 $Z_t=\rho Z_{t-1}+u_t$，其 approximate half-life 为

$$
\tau_{1/2}=\frac{\log(1/2)}{\log|\rho|}.
$$

应将 entry thresholds 和 holding periods 与 expected gross reversion、volatility、tail loss、turnover 以及 financing/execution costs 一起比较确定。hedge ratio 和其他参数应使用按时间顺序的 training、validation 与 walk-forward testing 选择。评价应关注 out-of-sample net performance，并同时考虑 drawdown、turnover、tail risk 和 capacity；只优化 in-sample Sharpe ratio 或 cointegration-test $p$ value 会导致 overfitting，不能证明策略具有经济可行性。

**4. 实盘执行前的实际问题。**

执行前要检查 data construction 和 economic tradability：正确处理 dividends、splits、contract rolls 与 delistings，并排除 look-ahead bias、survivorship bias、timestamp misalignment 和 missing-data bias。还要检查 liquidity、bid--ask spread、short-sale availability、borrow fee、financing、price limits，以及两条腿能否近乎同时成交。

Backtest 必须计入 commissions、spread costs、market impact、slippage、latency、financing 和 borrow costs；同时设置 leverage、margin、concentration、position size、maximum holding time 与 loss limits，并在 price gaps 和 forced liquidation 情形下进行 stress testing。

策略上线后应监控 spread、hedge ratio、residual stationarity、execution quality、turnover 和 drawdown。如果出现 structural break、流动性损失、不稳定的 hedge ratio，或持续违背 mean-reversion assumptions，应暂停交易并重新评估、估计模型。Cointegration 提供的是 empirical equilibrium relation，不是 arbitrage-free guarantee。

## [PER22F-QF20]

### Problem

**Problem 20. Option (6 pts).**

1. What is the relation between the price of a option and the profit/loss of a hedge strategy? You can use European option as the example. (4pts)

2. How this is related to the absence of arbitrage? (2pts)

(hint: you need understand the proof of Black-Scholes-Merton theorem in order to answer this).

### Solution

**1. 期权价格与 dynamic hedging P&L 的关系。**

在无分红股票、constant risk-free rate $r$、continuous trading、无交易成本，并且 Black--Scholes model 成立的理想假设下，令股票满足

$$
dS_t=\mu S_t\,dt+\sigma S_t\,dW_t.
$$

设 European option 的 maturity 为 $T$，payoff 为 $H(S_T)$；European call 的 payoff 是 $H(S_T)=(S_T-K)^+$。若期权价格为 $V(S,t)$，由 Itô's lemma，

$$
dV=V_t\,dt+V_S\,dS+\frac12\sigma^2S^2V_{SS}\,dt.
$$

用 $\Delta_t$ 股股票和 cash/bond account $B_t$ 构造 replicating portfolio：

$$
\Delta_t=V_S(S_t,t).
$$

即用 option value 对 stock price 的 sensitivity 作为动态 hedge ratio。组合满足 self-financing condition，因此

$$
\Pi_t=\Delta_tS_t+B_t=V(S_t,t),
\qquad dB_t=rB_t\,dt.
$$

组合价值满足

$$
d\Pi_t=\Delta_t\,dS_t+r(\Pi_t-\Delta_tS_t)\,dt.
$$

令 $\Pi_t=V(S_t,t)$ 并代入 $\Delta_t=V_S$ 后，$dW_t$ 的 diffusion term 被完全抵消；比较 $dt$ 项得到 Black--Scholes--Merton PDE：

$$
V_t+\frac12\sigma^2S^2V_{SS}+rSV_S-rV=0,
\qquad V(S,T)=H(S).
$$

因此，初始时刻建立 continuously rebalanced replicating portfolio 的成本为 $V_0=V(S_0,0)$，并且在每一个 terminal state 都满足

$$
\Pi_T=H(S_T),
$$

若市场上的 option price 为 $C_0$，卖出期权并买入复制组合：收到 $C_0$，支付 $V_0$，将初始差额 $C_0-V_0$ 投资于 risk-free account。复制组合在 $T$ 支付 $H(S_T)$，恰好抵消 short option 的 liability，因此 terminal net P&L 为

$$
\mathrm{P\&L}_T=(C_0-V_0)e^{rT}.
$$

更一般地，从时刻 $t$ 到 $T$ 为 $(C_t-V_t)e^{r(T-t)}$。所以 $C_0=V_0$ 时对冲后的 net P&L 为零；若 $C_0>V_0$，short the overpriced option and buy its replicating portfolio 可获得确定的正收益；若 $C_0<V_0$，buy the underpriced option and take the opposite side of the replicating portfolio，可获得 $(V_0-C_0)e^{rT}$ 的确定正收益。

这里的 hedge 必须是 dynamic delta hedge：$\Delta_t$ 会随 $S_t$ 和 $t$ 变化，cash account 也要随调仓同步调整。固定持有一个 constant $\Delta$ 不是 exact replication。现实中的 discrete rebalancing、jumps、parameter misspecification、bid--ask spread、funding cost 等会产生 hedging error，因此上述确定性 P&L 是 frictionless continuous-trading limit 下的结论。

**2. 与 absence of arbitrage 的关系。**

无套利定价的核心是：如果两个 portfolio 在所有 terminal states 具有相同 payoff，它们在当前时刻必须具有相同 price。European option 和 replicating portfolio 都支付 $H(S_T)$，所以必须有

$$
C_t=V(S_t,t).
$$

若 $C_t>V(S_t,t)$，则 short the expensive option、long the cheaper replicating portfolio，并把初始价差投资于 risk-free account；若 $C_t<V(S_t,t)$，则执行相反交易。两种情形都能在初始时获得正现金流，并在到期时由相同的 payoff 完全抵消负债，因而形成 arbitrage。故 option price 被 replication cost 唯一确定，而不是由投资者的 physical drift $\mu$ 决定。

等价地，在风险中性测度 $\mathbb Q$ 下，复制价格可写为

$$
V(S,t)=e^{-r(T-t)}\mathbb{E}^{\mathbb Q}\!\left[H(S_T)\mid S_t=S\right].
$$

Delta hedging 消除了 diffusion risk，剩余 locally riskless portfolio 必须按 $r$ 增长，这正是 BSM PDE 和 risk-neutral pricing 的共同来源。该结论依赖 continuous trading、frictionless market、可借贷/卖空和模型正确等假设；实际离散 hedge 的 P&L 不必然为确定收益。
