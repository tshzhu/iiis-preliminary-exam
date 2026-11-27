# Quantitative Finance Knowledge List

**PDF 范围：** Sub-area #6 — Machine Learning and Quantitative Finance (15%).

本文件依据 `IIIS-preliminary-exam-202610版本.pdf`、`AGENTS.md` 和现有量化金融题单整理 Sub-area #6。PDF 中的 `future`、`Black-Sholes`、`Fractional Differentied`、`Deflated Sharped` 等拼写按标准术语写作 futures、Black--Scholes、fractional differentiation、deflated Sharpe ratio；原 PDF 不作修改。

本文件以官方列出的 quantitative finance 考点为主体；课程讲义中与这些考点直接相关、但官方 PDF 未明列的内容，统一放在标注“题单补充/非 PDF 明列”的区块。课程讲义中的利率、信用和其他无关主题暂不加入本版知识点文件。

## Futures and Options

### Futures Contracts

**PDF 原文：** Concepts of future, options. Geometric Brownian motion. Black-Sholes. Markowitz mean-variance analysis and efficient frontier. CAPM, Multi-factor model. Fama-French three factor model. Basic concept of statistical arbitrage and pairs trading. Limited order book. ETF tricks, Triple Barrier Methods, Fractional Differentied Features, Mean Decrease Impurity, Deflated Sharped Ratio, Hierarchical Risk Parity.

**PDF Reference Book：** Options, Futures, and Other Derivatives. John Hull.

- **核心概念：** futures 是在交易所标准化、约定未来以交割价买卖标的的合约；每日 mark-to-market 通过保证金账户结算盈亏。
- **公式/方法：** 在确定连续复利利率、无收入且无套利时，远期价格为 $F_0=S_0e^{rT}$；在确定利率下期货与远期的理论价格一致。连续股息率 $q_d$ 时 $F_0=S_0e^{(r-q_d)T}$；若已知现金收入的现值为 $I$，则 $F_0=(S_0-I)e^{rT}$；存储成本率 $u$ 与便利收益率 $y$ 进入净 carry $r+u-y$。
- **假设与风险：** 价格关系依赖融资利率、股息/收益率、存储和便利收益；期货价格还受每日结算和基差风险影响。
- **易错点：** 把 futures price 与 spot price 混同；忽略 long/short 方向；把远期到期一次结算和期货每日结算当成同一现金流。

### Option Payoffs and Positions

**PDF 原文对应：** options.

- **核心概念：** European call 到期 payoff 为 $(S_T-K)^+$，put 为 $(K-S_T)^+$；long/short 决定 payoff 的正负。
- **公式/方法：** put-call parity（无分红）为 $C-P=S_0-Ke^{-rT}$；组合策略可通过逐项相加 payoff 和初始成本分析。
- **假设与风险：** payoff 不等于当前价格；美式期权还涉及提前执行，分红和利率会改变 parity/边界。
- **易错点：** 忘记 short position 符号；把 strike $K$ 和 spot $S_0$ 互换；未说明到期日和现金结算时间。

### American versus European Options and Early Exercise

**主线推导：** 在无套利、可交易标的、确定连续复利利率 $r$ 和选定的风险中性测度 $\mathbb{Q}$（例如完整 BSM 市场中的唯一测度）下，美式期权可在到期前任意停止时刻行权，而欧式期权只能在 $T$ 行权。

- **价格排序：** 令 $C_t,P_t$ 为 American call/put，$c_t,p_t$ 为 European call/put，则 Snell 表达为
  $$
  C_t=\operatorname*{ess\,sup}_{\tau\in\mathcal T_{t,T}}
  \mathbb{E}^{\mathbb{Q}}\!\left[e^{-r(\tau-t)}(S_\tau-K)^+\mid\mathcal F_t\right],
  \qquad
  c_t=\mathbb{E}^{\mathbb{Q}}\!\left[e^{-r(T-t)}(S_T-K)^+\mid\mathcal F_t\right],
  $$
  对 put 同理。因为 American holder 可以选择 $\tau=T$，所以 $C_t\ge c_t$、$P_t\ge p_t$；早行权权利只给出弱不等式，不自动意味着严格溢价。
- **无股息看涨期权：** 假设无股息股票的贴现价格在所选 $\mathbb{Q}$ 下为鞅，且 $r\ge0$。对任意有界 stopping time $\theta\in\mathcal T_{t,T}$，令 $U=\theta-t$。由 optional sampling，$\mathbb{E}^{\mathbb{Q}}[e^{-rU}S_\theta\mid\mathcal F_t]=S_t$；再由 $(x-K)^+\ge x-K$ 得
  $$
  \begin{aligned}
  \mathbb{E}^{\mathbb{Q}}[e^{-rU}(S_\theta-K)^+\mid\mathcal F_t]
  &\ge S_t-K\,\mathbb{E}^{\mathbb{Q}}[e^{-rU}\mid\mathcal F_t].
  \end{aligned}
  $$
  因 $0<e^{-rU}\le1$，当 $S_t\ge K$ 时右端至少为 $S_t-K$；当 $S_t<K$ 时左端非负。因此每个 stopping time 都满足
  $$
  \mathbb{E}^{\mathbb{Q}}[e^{-r(\theta-t)}(S_\theta-K)^+\mid\mathcal F_t]\ge(S_t-K)^+.
  $$
  对任意时刻 $s$，同一条件论证给出 European value $c_s\ge(S_s-K)^+$；且 $e^{-r(s-t)}c_s$ 是鞅，所以
  $$
  \mathbb{E}^{\mathbb{Q}}[e^{-r(\theta-t)}(S_\theta-K)^+\mid\mathcal F_t]
  \le\mathbb{E}^{\mathbb{Q}}[e^{-r(\theta-t)}c_\theta\mid\mathcal F_t]=c_t.
  $$
  这是价值支配而非逐路径 payoff 支配；对所有 $\theta$ 取 essential supremum，且 $\theta=T$ 取到 $c_t$，故
  $$
  \boxed{C_t=c_t\quad\text{for a non-dividend American call }(r\ge0).}
  $$
  当 $r>0$ 且 $S_t>K$ 时等待的时间价值通常严格为正（除退化情形）；$r=0$ 时上述论证给出弱不等式。
- **边界：** 若 $r<0$，$Ke^{-r\tau}>K$，上述下界不再排除深度价内 call 的提前行权。若标的有连续股息率 $q_d>0$，相应凸性下界为 $c_t\ge S_te^{-q_d\tau}-Ke^{-r\tau}$，可能低于立即行权收益；离散股息也可能使除息日前提前行权最优。无论这些边界如何，$C_t\ge c_t$ 始终成立。

### No-Dividend Bounds for European and American Calls/Puts

**主线推导：** 假设标的不支付股息、市场无套利且无摩擦、$r\ge0$ 确定连续复利，令当前股价为 $S$、执行价为 $K$、剩余期限为 $\tau$；$c,p$ 为 European call/put，$C,P$ 为对应 American 价格。

- **European bounds：** 到期时 $(S_T-K)^+\le S_T$、$(K-S_T)^+\le K$，因此
  $$
  c\le S,\qquad p\le Ke^{-r\tau}.
  $$
  复制/支配组合 $(S_T-K)^++K\ge S_T$ 与 $(K-S_T)^++S_T\ge K$ 给出下界，故
  $$
  \max(S-Ke^{-r\tau},0)\le c\le S,
  \qquad
  \max(Ke^{-r\tau}-S,0)\le p\le Ke^{-r\tau}.
  $$
  无股息 European put-call parity 为 $c-p=S-Ke^{-r\tau}$。
- **American bounds：** 早行权权利给出 $C\ge c$、$P\ge p$ 及立即行权下界。由上一小节的无股息 call 结果，$C=c$，所以
  $$
  \max(S-Ke^{-r\tau},0)\le C=c\le S.
  $$
  对 put，立即行权与有限最大支付给出
  $$
  (K-S)^+\le P\le K.
  $$
  American put 可超过 European 上界 $Ke^{-r\tau}$，因为它可以立即取得 $K$。
- **American put-call parity inequality：** 在同一无股息假设下，早行权组合给出
  $$
  S-K\le C-P\le S-Ke^{-r\tau}.
  $$
  上界由 $C=c$、$P\ge p$ 和 European parity 得到；下界由买入 American call、卖出 American put、卖空一股并将初始现金 $K$ 投入无风险账户的无套利组合得到（若在 $\theta$ 行权，该账户增至 $Ke^{r(\theta-t)}$，并按行权时点自融资处理）。

### Dividend-Adjusted Option Bounds and Parity Memory

**主线推导：** 对连续股息率 $q_d$，令 $F=S e^{(r-q_d)\tau}$，则 prepaid forward value 为 $e^{-r\tau}F=S e^{-q_d\tau}$。以下 American 上界采用标准的 $r\ge0$、$q_d\ge0$、无套利无摩擦边界；若利率或 carry/dividend 为负，应重新检查上界。

- **European bounds：** 不重复上一小节的支配证明，直接用 prepaid forward 表示为
  $$
  e^{-r\tau}(F-K)^+\le c\le e^{-r\tau}F=S e^{-q_d\tau},
  \qquad
  e^{-r\tau}(K-F)^+\le p\le Ke^{-r\tau}.
  $$
  等价地，
  $$
  \max(S e^{-q_d\tau}-K e^{-r\tau},0)\le c\le S e^{-q_d\tau},
  $$
  $$
  \max(K e^{-r\tau}-S e^{-q_d\tau},0)\le p\le K e^{-r\tau}.
  $$
  European put-call parity 为
  $$
  c-p=S e^{-q_d\tau}-K e^{-r\tau}.
  $$
- **American bounds：** 早行权与 European ordering 合并后，在 $r\ge0,q_d\ge0$ 下可记为
  $$
  \max\!\left((S-K)^+,\ e^{-r\tau}(F-K)^+\right)\le C\le S,
  $$
  $$
  \max\!\left((K-S)^+,\ e^{-r\tau}(K-F)^+\right)\le P\le K.
  $$
  这些是 bounds 记忆框架，不是有股息 American 期权的完整定价公式；提前行权会破坏单一的 European parity equality。
- **已知离散股息：** 若期权期限内已知现金股息现值为 $D$，对 European bounds 可用 prepaid-forward spot $\bar S=S-D$ 替换 $S$（相当于 $q_d=0$）：
  $$
  \max(S-D-K e^{-r\tau},0)\le c\le S-D,
  \qquad
  \max(K e^{-r\tau}-(S-D),0)\le p\le K e^{-r\tau}.
  $$
  对 American 期权，该替换不是完整定价公式；可把 European $S-D$ bounds 与立即行权下界合并，并保留 $C\le S$、$P\le K$ 的标准非负利率边界。除息日前的提前行权价值需要单独分析。

### Futures and Options Hedging

- **核心概念：** futures 可锁定未来买卖价格，options 通过支付 premium 获得非对称保护；hedge ratio 决定对冲头寸规模。
- **方法：** 明确被对冲风险、相关标的、方向和 horizon；计算收益对风险因子的敏感度，再选择期货、期权或组合。
- **易错点：** 对冲减少价格风险但可能引入 basis、liquidity、margin 和 model risk；不要把无风险收益和保证收益混淆。

## Geometric Brownian Motion

### Brownian Motion and SDE

**PDF 原文：** Geometric Brownian motion.

- **标准 Brownian motion 定义：** 在带过滤概率空间 $(\Omega,\mathcal F,(\mathcal F_t)_{t\ge0},\mathbb P)$ 上，标准 Brownian motion $W=(W_t)_{t\ge0}$ 对给定 filtration $(\mathcal F_t)$ adapted，满足 $W_0=0$ a.s.、样本路径几乎处处连续；对 $0\le s<t$，增量 $W_t-W_s$ 与 $\mathcal F_s$ 独立且
  $$
  W_t-W_s\sim N(0,t-s).
  $$
  自然过滤为 $\mathcal F_t^W=\sigma(W_u:0\le u\le t)$，通常取其 usual augmentation。在自然过滤或其通常增广下，“增量独立于 $\mathcal F_s$”与“不相交时间区间的增量相互独立”可互相表述；对包含额外信息的一般过滤，应保留显式的 $\mathcal F_s$ 独立条件，不能直接宣称二者等价。
- **分布与协方差：** 取 $s=0$ 得
  $$
  W_t\sim N(0,t),\qquad \mathbb E[W_t]=0,\qquad \operatorname{Var}(W_t)=t.
  $$
  对任意 $s,t\ge0$，
  $$
  \operatorname{Cov}(W_s,W_t)=\min(s,t);
  $$
  $W_s,W_t$ 的水平值一般相关，但不相交区间的增量独立。
- **Martingale 与 Markov：** 在自然 filtration/通常增广，或更一般地在 $W$ adapted 且每个 $W_t-W_s$ 独立于 $\mathcal F_s$ 的合适过滤下，$0\le s\le t$ 时
  $$
  \mathbb E[W_t\mid\mathcal F_s]=W_s,
  \qquad
  W_t\mid\mathcal F_s\sim N(W_s,t-s).
  $$
  前者是 martingale 条件均值，后者体现 Markov 条件转移分布；二者不是同一概念。
- **Quadratic variation：** 对 $[0,t]$ 上网格步长趋于零的细化分割，
  $$
  [W]_t=\lim_{|\Pi|\to0}\sum_k(W_{t_{k+1}}-W_{t_k})^2=t
  $$
  （按标准意义收敛）。因此 Itô 记号 $(dW_t)^2=dt$ 记录非零二次变差，而 $dt\,dW_t$ 与 $(dt)^2$ 在 Itô 展开中忽略；连续路径也几乎处处不可微。

### Brownian Martingales

- **真鞅定义与设置：** 固定有限时间区间 $[0,T]$，并取 $W$ adapted 且未来增量独立于过去过滤的 $(\mathcal F_t)$。过程 $Y_t$ 是真鞅，若它 adapted、对每个 $t$ 满足 $\mathbb E[|Y_t|]<\infty$，且对 $0\le s\le t\le T$ 有
  $$
  \mathbb E[Y_t\mid\mathcal F_s]=Y_s.
  $$
  仅有 Itô 展开中的零漂移还不足以证明真鞅，还需检查可积性。
- **二次 Brownian 鞅：** 令 $M_t=W_t^2-t$。由 Itô lemma，
  $$
  d(W_t^2-t)=2W_t\,dW_t+(1-1)dt=2W_t\,dW_t,
  $$
  从而
  $$
  M_t-M_s=2\int_s^tW_u\,dW_u.
  $$
  在有限区间上
  $$
  \mathbb E\!\left[\int_s^tW_u^2\,du\right]=\int_s^t\mathbb E[W_u^2]\,du=\int_s^t u\,du<\infty,
  $$
  所以该 Itô 积分是平方可积鞅增量，条件均值为零，故
  $$
  \boxed{\mathbb E[W_t^2-t\mid\mathcal F_s]=W_s^2-s}.
  $$
  补偿项 $-t$ 正好抵消 $W_t^2$ 的 quadratic-variation drift。
- **指数鞅：** 对任意固定 $\lambda\in\mathbb R$，定义
  $$
  Z_t=\exp\!\left(\lambda W_t-\frac12\lambda^2t\right).
  $$
  它 adapted 且为正；由 $W_t\sim N(0,t)$ 和 Gaussian MGF
  $$
  \mathbb E\!\left[e^{\lambda W_t}\right]=e^{\frac12\lambda^2t},
  $$
  得 $\mathbb E[Z_t]=1$。令 $\Delta W=W_t-W_s$，由独立增量
  $$
  Z_t=Z_s\exp\!\left(\lambda\Delta W-\frac12\lambda^2(t-s)\right),
  $$
  且 $\Delta W\sim N(0,t-s)$ 独立于 $\mathcal F_s$，因此
  $$
  \mathbb E[Z_t\mid\mathcal F_s]
  =Z_s e^{-\frac12\lambda^2(t-s)}e^{\frac12\lambda^2(t-s)}=Z_s.
  $$
  所以 $Z_t$ 对任意实数 $\lambda$ 都是有限区间上的正真鞅，补偿项必须是 $-\frac12\lambda^2t$。
- **常见错误与边界：** 忘记 $d(W_t^2)$ 中的 $dt$；把“零漂移”当作真鞅充分条件；只验证与单个 $W_s$ 独立而没有验证与 $\mathcal F_s$ 独立；漏写指数补偿项或把 Gaussian MGF 的指数系数写错。停时、optional stopping、反射原理和 Girsanov 不在本小节范围内。

### Geometric Brownian Motion

- **GBM：** geometric Brownian motion（GBM）满足
  $$
  dS_t=\mu S_tdt+\sigma S_tdW_t.
  $$
- **公式/步骤：** Itô lemma 给出 $d\log S_t=(\mu-\sigma^2/2)dt+\sigma dW_t$，因此 $S_t=S_0\exp((\mu-\sigma^2/2)t+\sigma W_t)$。
- **假设与风险：** $\mu,\sigma$ 常数、连续交易、对数收益正态是理想化假设；真实市场存在 jumps、volatility clustering 和 leverage effects。
- **易错点：** 混淆 $W_t$ 的方差 $t$ 与增量方差 $t-s$；把水平值误认为独立；漏掉 Itô 修正项 $-\sigma^2/2$；把 $S_t$ 误认为正态而不是 lognormal；混淆 physical drift 和 risk-neutral drift。

### Stochastic Calculus and Risk-Neutral Measure

- **核心概念：** Itô integral 与普通 Riemann integral 不同，二次变差满足 $(dW_t)^2=dt$；risk-neutral measure 改变漂移使贴现资产成为 martingale。
- **公式/方法：** 对 $f(t,S_t)$ 使用 $df=f_tdt+f_SdS+\frac12f_{SS}(dS)^2$；在无套利定价中用 $e^{-rt}S_t$ 的 martingale 性质。
- **易错点：** 把 $(dW_t)^2$ 当作零；遗漏二阶项；把风险中性概率解释为真实世界概率。

## Black--Scholes

### Black--Scholes Assumptions and PDE

**PDF 原文：** Black-Sholes.

- **假设与符号：** 标的不支付股息，服从
  $$
  dS_t=\mu S_t\,dt+\sigma S_t\,dW_t,
  $$
  其中 $\sigma$ 和连续复利无风险利率 $r$ 为常数；市场连续、无摩擦、头寸可无限分割，可按 $r$ 借贷，股票可交易且市场无套利。令 $V(S,t)$ 为足够光滑的欧式衍生品价值，$V_t,V_S,V_{SS}$ 存在；$\mu$ 是 physical drift，推导后应被消去。
- **Itô 展开：** 对 $V(S_t,t)$ 应用 Itô lemma，得到
  $$
  dV=\left(V_t+\mu S_tV_S+\frac12\sigma^2S_t^2V_{SS}\right)dt
  +\sigma S_tV_S\,dW_t.
  $$
- **两部分 delta 对冲组合：** 持有一份衍生品并卖空 $\Delta_t=V_S(S_t,t)$ 股股票，组合价值为
  $$
  \Pi_t=V(S_t,t)-\Delta_tS_t.
  $$
  连续自融资调仓满足 $d\Pi_t=dV_t-\Delta_t\,dS_t$；调仓本身由组合内部融资，不额外加入 $S_t\,d\Delta_t$。代入 $\Delta_t=V_S$ 后
  $$
  \begin{aligned}
  d\Pi_t
  &=\left(V_t+\mu S_tV_S+\frac12\sigma^2S_t^2V_{SS}\right)dt
    +\sigma S_tV_S\,dW_t
    -V_S\left(\mu S_tdt+\sigma S_t\,dW_t\right)\\
  &=\left(V_t+\frac12\sigma^2S_t^2V_{SS}\right)dt.
  \end{aligned}
  $$
  扩散项和 $\mu$ 均消失，组合在模型下局部无风险。
- **无套利条件与 PDE：** 局部无风险、自融资组合必须按 $r$ 增长，因此
  $$
  d\Pi_t=r\Pi_tdt=r\left(V-S_tV_S\right)dt.
  $$
  与上式相等并整理得 Black--Scholes--Merton PDE：
  $$
  \boxed{V_t+rSV_S+\frac12\sigma^2S^2V_{SS}-rV=0}.
  $$
- **连续股息率约定：** 若标的支付连续股息率 $q_d$，持有股票头寸还会收到股息现金流；在风险中性测度下
  $$
  dS_t=(r-q_d)S_t\,dt+\sigma S_t\,dW_t^{\mathbb Q},
  $$
  相应 PDE 将 $rSV_S$ 替换为 $(r-q_d)SV_S$，而贴现项仍为 $-rV$。以下无股息公式取 $q_d=0$。
- **复制组合与 self-financing：** 令
  $$
  B_t=V(S_t,t)-\Delta_tS_t,
  \qquad
  \Pi_t^{\mathrm{rep}}=\Delta_tS_t+B_t=V(S_t,t).
  $$
  其中 $B_t$ 是 cash/bond account，满足 $dB_t=rB_tdt$。self-financing condition 表示调仓不额外注入或取出现金，因此
  $$
  d\Pi_t^{\mathrm{rep}}=\Delta_t\,dS_t+dB_t
  =\Delta_t\,dS_t+rB_tdt.
  $$
  同一关系也可写成持有期权并卖空 $\Delta_t$ 股股票的 delta-neutral 组合 $V-\Delta S=B$。若 $V$ 满足上述 PDE 和终端条件 $V(S,T)=H(S)$，连续再平衡的 replicating portfolio 在每个 terminal state 满足
  $$
  \Pi_T^{\mathrm{rep}}=H(S_T),
  $$
  所以其当前成本就是 $V_t=V(S_t,t)$。
- **期权价格与 hedge P\&L：** 设市场上同一期权的价格为 $C_t$，剩余期限为 $T-t$。若 $C_t>V_t$，short the overpriced option、long replicating portfolio，并将初始 surplus $C_t-V_t$ 投资于 risk-free account；到期时复制组合的 $H(S_T)$ 抵消期权负债，terminal net P\&L 为
  $$
  \mathrm{P\&L}_T=(C_t-V_t)e^{r(T-t)}>0.
  $$
  若 $C_t<V_t$，long the underpriced option、short replicating portfolio，初始 surplus 为 $V_t-C_t$，到期时两项 payoff 抵消，terminal net P\&L 为
  $$
  \mathrm{P\&L}_T=(V_t-C_t)e^{r(T-t)}>0.
  $$
  在 frictionless continuous-trading 的 exact replication 下，$C_t=V_t$ 时 hedge strategy 的 net P\&L 为零；因此相同 terminal payoff 的 option 与 replicating portfolio 必须具有相同 current price，这就是 law of one price 与 absence of arbitrage 的关系。期权价格由 replication cost 决定，而不由 physical drift $\mu$ 决定。
- **终端条件与适用边界：** 欧式衍生品若到期 payoff 为 $\Phi(S_T)$，需满足 $V(S,T)=\Phi(S)$；无分红欧式 call/put 分别为 $(S-K)^+$ 和 $(K-S)^+$。American claim 只在 continuation region 满足同一 PDE，并另外需要提前行权 obstacle/free-boundary 条件；股息、交易成本、随机利率/波动率、跳跃或不可借贷会改变模型或边界。
- **易错点：** 不要在对冲前把 $\mu$ 替换成 $r$；股票头寸是 $-V_S$ 而非 $+V_S$；不能遗漏 $\frac12\sigma^2S^2V_{SS}$、$rSV_S$ 或 $-rV$；$V_t$ 是固定 $S$ 的偏导，不是沿路径的总导数；局部无风险组合不等于衍生品本身无风险。

### Discounted Feynman--Kac Representation

**参考教材主线：** 在风险中性测度 $\mathbb{Q}$ 下，设一维 Markov 扩散满足
  $$
  dX_u=\beta(u,X_u)\,du+\gamma(u,X_u)\,dW_u^{\mathbb{Q}},
  \qquad t\le u\le T,
  $$
  短利率为确定函数 $r(u)$，终端 payoff 为 $f(X_T)$。在扩散存在且可积、贴现 payoff 可积、$V\in C^{1,2}$ 且满足相应增长/边界条件时，贴现 Feynman--Kac 表示为
  $$
  V(t,x)=\mathbb{E}^{\mathbb{Q}}\!\left[
  \exp\!\left(-\int_t^T r(u)\,du\right)f(X_T)\,\middle|\,X_t=x\right].
  $$
- **PDE 与终端条件：** 上述表示等价于
  $$
  \boxed{V_t+\beta(t,x)V_x+\frac12\gamma^2(t,x)V_{xx}-r(t)V=0},
  \qquad
  \boxed{V(T,x)=f(x)}.
  $$
  等价地，前三项之和等于 $r(t)V$。对固定初始时刻 $t_0$，真正的 martingale 是贴现价值过程
  $$
  M_u=\exp\!\left(-\int_{t_0}^{u}r(s)\,ds\right)V(u,X_u),
  \qquad t_0\le u\le T,
  $$
  而非一般的未贴现 $V(u,X_u)$（当 $r\ne0$ 时通常不是 martingale）。
- **代回 BSM：** 对无股息股票，在 $\mathbb{Q}$ 下
  $$
  dS_u=rS_u\,du+\sigma S_u\,dW_u^{\mathbb{Q}}.
  $$
  令 $X=S$、$\beta(u,S)=rS$、$\gamma(u,S)=\sigma S$，则
  $$
  V_t+rSV_S+\frac12\sigma^2S^2V_{SS}-rV=0,
  $$
  终端条件仍为 $V(S,T)=(S-K)^+$ 或 $V(S,T)=(K-S)^+$。这与前一小节的 delta-hedge PDE 相同，但此处由贴现 Feynman--Kac 的扩散代入得到；不需要在本小节推导闭式 call/put 公式。
  若有连续股息率 $q_d$，将风险中性漂移和 PDE 中的 $rS$ 分别替换为 $(r-q_d)S$；闭式价格中的现货项相应乘以 $e^{-q_d(T-t)}$。
- **易错点：** 不要把未贴现 $V(u,X_u)$ 直接称为 martingale；不要把 physical drift $\mu S$ 代入风险中性扩散；不要把扩散系数误写成 $\sigma^2S^2$ 后再平方；贴现积分符号应为负号；不能遗漏终端条件。

### Black--Scholes Formula and Greeks

- **风险中性看涨推导：** 对无分红 European call，令当前 $S_t=S$、$\tau=T-t$，在风险中性测度下
  $$
  dS_u=rS_u\,du+\sigma S_u\,dW_u^{\mathbb{Q}},\qquad
  C_t=e^{-r\tau}\mathbb{E}^{\mathbb{Q}}[(S_T-K)^+\mid S_t=S].
  $$
  对 $\log S_u$ 应用 Itô lemma，得
  $$
  d\log S_u=\left(r-\frac12\sigma^2\right)du+\sigma dW_u^{\mathbb{Q}},qquad
  S_T=S\exp\!\left(\left(r-\frac12\sigma^2\right)\tau+\sigma\sqrt\tau Z\right),\quad Z\sim N(0,1).
  $$
- **$d_1,d_2$ 与 ITM 阈值：** 定义
  $$
  d_2=\frac{\ln(S/K)+(r-\frac12\sigma^2)\tau}{\sigma\sqrt\tau},\qquad
  d_1=d_2+\sigma\sqrt\tau=\frac{\ln(S/K)+(r+\frac12\sigma^2)\tau}{\sigma\sqrt\tau}.
  $$
  看涨期权价内事件满足
  $$
  S_T>K\quad\Longleftrightarrow\quad Z>-d_2.
  $$
  记 $N(x)=\Phi(x)=\int_{-\infty}^{x}\phi(z)\,dz$ 为标准正态 CDF，$\phi(z)=(2\pi)^{-1/2}e^{-z^2/2}$ 为密度。
- **拆分 payoff 并平移正态密度：**
  $$
  \mathbb{E}^{\mathbb{Q}}[(S_T-K)^+\mid S_t=S]
  =\mathbb{E}[S_T\mathbf{1}_{\{Z>-d_2\}}]-K\mathbb{P}(Z>-d_2).
  $$
  其中 $\mathbb{P}(Z>-d_2)=N(d_2)$。令 $a=\sigma\sqrt\tau$，利用
  $$
  e^{az}\phi(z)=e^{a^2/2}\phi(z-a),
  $$
  并令 $y=z-\sigma\sqrt\tau$，则
  $$
  \begin{aligned}
  \mathbb{E}[S_T\mathbf{1}_{\{Z>-d_2\}}]
  &=Se^{(r-\frac12\sigma^2)\tau}\int_{-d_2}^{\infty}e^{\sigma\sqrt\tau z}\phi(z)\,dz\\
  &=Se^{r\tau}\int_{-d_1}^{\infty}\phi(y)\,dy
  =Se^{r\tau}N(d_1).
  \end{aligned}
  $$
- **外部贴现与结果：** 因此外部的单次贴现给出
  $$
  C_t=e^{-r\tau}\left(Se^{r\tau}N(d_1)-KN(d_2)\right)
  =\boxed{SN(d_1)-Ke^{-r\tau}N(d_2)}.
  $$
  $S$ 项不再显式贴现，是因为平移后的股票项带有 $e^{r\tau}$；只有 strike 项保留 $e^{-r\tau}$。无分红 European put 公式作为已知伴随结果为
  $$
  P_t=Ke^{-r\tau}N(-d_2)-SN(-d_1).
  $$
- **连续股息率闭式价格：** 若股息率为 $q_d$，则
  $$
  C_t=Se^{-q_d\tau}N(d_1)-Ke^{-r\tau}N(d_2),
  \qquad
  P_t=Ke^{-r\tau}N(-d_2)-Se^{-q_d\tau}N(-d_1),
  $$
  $$
  d_1=\frac{\ln(S/K)+(r-q_d+\tfrac12\sigma^2)\tau}{\sigma\sqrt\tau},
  \qquad d_2=d_1-\sigma\sqrt\tau.
  $$
- **Greeks 与易错点：** delta、gamma、vega、theta、rho 用于对冲和风险解释。风险中性漂移无股息时为 $rS$、有连续股息率 $q_d$ 时为 $(r-q_d)S$，不能使用 physical drift $\mu S$；不要把 ITM 事件写成 $Z>-d_1$，不要漏掉密度平移导致的 $-d_2\to-d_1$ 端点变化，也不要把外部贴现漏掉或对股票项二次贴现；区分 CDF $N$ 与密度 $\phi$，并保持 $\tau=T-t$ 一致。

### Implied Volatility and Model Limits

- **核心概念：** implied volatility 是使模型价格等于市场价格的参数反解，不是直接观测到的真实波动率。
- **方法/风险：** 用二分、Newton 或 secant 求隐含波动率；volatility smile/surface 反映常数波动率假设失效及供需、跳跃等因素。
- **易错点：** Newton 在 vega 很小时不稳定；把 implied vol 当作每个资产唯一常数；忽略利率、分红和执行方式。

## Markowitz Mean--Variance Analysis and Efficient Frontier

### Portfolio Return and Risk

**PDF 原文：** Markowitz mean-variance analysis and efficient frontier.

- **核心概念：** 权重向量 $w$ 满足预算约束 $\mathbf1^Tw=1$；期望收益为 $\mu_p=w^T\mu$，方差为 $\sigma_p^2=w^T\Sigma w$。
- **方法/性质：** 协方差决定分散化收益；相关性低的资产可在不同比例下降低风险。允许 short selling 时权重可为负，需明确约束。
- **易错点：** 把收益率的平均当作组合方差；漏掉协方差项；忽略权重和为一或现金资产约束。

### Efficient Frontier and Tangency Portfolio

- **最小方差前沿与有效前沿：** 对每个目标收益 $\mu_0$ 求解
  $$
  \min_w w^T\Sigma w\quad\text{subject to}\quad w^T\mu=\mu_0,\quad \mathbf1^Tw=1,
  $$
  所有解构成 minimum-variance frontier（可包含 GMVP 上、下两支）。在无约束且 $\Sigma$ 正定的经典情形，它在 $(\sigma,\mu)$ 平面呈双曲线、在 $(\sigma^2,\mu)$ 平面呈抛物线；加入 long-only 或限仓约束后边界可能被截断或改变。
- **GMVP：** global minimum-variance portfolio 是仅有预算约束时的全局方差最小组合：
  $$
  \min_w w^T\Sigma w\quad\text{subject to}\quad \mathbf1^Tw=1.
  $$
  当 $\Sigma$ 正定（因而可逆）且允许不受限权重时，令
  $$
  w_{\mathrm{GMVP}}=\frac{\Sigma^{-1}\mathbf1}{\mathbf1^T\Sigma^{-1}\mathbf1},\qquad
  \sigma^2_{\mathrm{GMVP}}=\frac{1}{\mathbf1^T\Sigma^{-1}\mathbf1},\qquad
  \mu_{\mathrm{GMVP}}=\mu^T w_{\mathrm{GMVP}}.
  $$
  若有 long-only、box 或其他线性不等式约束，GMVP 仍由上述二次规划定义，但逆矩阵闭式解一般不适用。
- **有效支：** efficient frontier 是 minimum-variance frontier 中满足 $\mu\ge\mu_{\mathrm{GMVP}}$ 的上支，并包含 GMVP；下支虽对给定收益实现最小方差，却被同风险而收益更高的组合支配。
- **两资产 GMVP 推导：** 设 $w_1+w_2=1$、$w_2=1-w_1$，且 $\sigma_{12}=\operatorname{Cov}(R_1,R_2)$。令
  $$
  D=\sigma_1^2+\sigma_2^2-2\sigma_{12}=\operatorname{Var}(R_1-R_2).
  $$
  对合法的方差--协方差矩阵有 $D\ge0$。组合方差为
  $$
  \sigma_p^2(w_1)=w_1^2\sigma_1^2+(1-w_1)^2\sigma_2^2+2w_1(1-w_1)\sigma_{12}.
  $$
  对 $w_1$ 求导并令其为零：
  $$
  \frac{d\sigma_p^2}{dw_1}=2w_1D-2(\sigma_2^2-\sigma_{12})=0.
  $$
  当 $D>0$ 时，二阶导数
  $$
  \frac{d^2\sigma_p^2}{dw_1^2}=2D>0,
  $$
  因而驻点是唯一的全局无约束最小值：
  $$
  w_1^*=\frac{\sigma_2^2-\sigma_{12}}{D},\qquad
  w_2^*=\frac{\sigma_1^2-\sigma_{12}}{D},
  $$
  且
  $$
  \sigma_{\mathrm{GMVP}}^2=\frac{\sigma_1^2\sigma_2^2-\sigma_{12}^2}{D}.
  $$
  若资产期望收益为 $\mu_1,\mu_2$，则 $\mu_{\mathrm{GMVP}}=w_1^*\mu_1+w_2^*\mu_2$。若 $D=0$，组合方差对 $w_1$ 不变，GMVP 权重不唯一，不能使用含 $1/D$ 的公式；$D<0$ 不可能来自合法协方差矩阵。上述闭式解允许 short selling；若另有 long-only 约束，$D>0$ 且 $w_1^*<0$ 时取 $w_1=0$，$w_1^*>1$ 时取 $w_1=1$（等价于比较两个端点方差）。
- **CAL 与切点：** 加入可按 $r_f$ 无限制借贷的无风险资产后，任意风险组合 $P$ 与无风险资产形成资本配置线（CAL）。若风险组合权重为 $y$，则
  $$
  E[R_c]=r_f+y\bigl(E[R_P]-r_f\bigr),\qquad \sigma_c=|y|\sigma_P.
  $$
  在风险组合中最大化 Sharpe ratio
  $$
  \frac{E[R_P]-r_f}{\sigma_P}
  $$
  得到切点组合；经过无风险资产和该组合的上切线是有效的 tangent CAL。
- **CML：** 只有在同质预期、均值--方差投资者、自由借贷、无摩擦市场和市场出清等均衡条件下，切点组合才被识别为市场组合 $M$，此时该 tangent CAL 才称为资本市场线（CML）：
  $$
  E[R_p]=r_f+\frac{E[R_m]-r_f}{\sigma_m}\sigma_p,
  $$
  当市场风险溢价 $E[R_m]-r_f>0$ 时，CML 的有效部分是由 $y\ge0$ 生成的上方射线：包括 $r_f$ 与 $M$ 的组合，以及 $y>1$ 时的杠杆组合；整条几何直线的下方射线不属于有效集。该结论要求无风险资产可用且允许自由借贷；若禁止借贷、施加 long-only 或其他权重约束，有效边界会被截断或改变。
- **假设与风险：** 均值和协方差估计误差会造成权重不稳定；交易成本、限仓和 turnover 约束需在实际优化中加入。
- **易错点：** 把 efficient frontier 的所有点都称为同样有效；忽略无风险资产改变 frontier；将样本最优组合当作真实最优组合。

## CAPM

### CAPM Assumptions and Beta

**PDF 原文：** CAPM,

- **核心概念：** CAPM 在均衡和均值--方差框架下将资产期望超额收益与市场 beta 联系起来。
- **公式：** $E[R_i]-r_f=\beta_i(E[R_m]-r_f)$，$\beta_i=\operatorname{Cov}(R_i,R_m)/\operatorname{Var}(R_m)$。SML 描述横截面期望收益与 beta 的关系。
- **假设与易错点：** 代表性投资者、同质预期、无摩擦和可分散 idiosyncratic risk 是理想化假设；beta 不等于波动率，也不等于因果敏感度。

### Security Market Line and Portfolio Interpretation

- **SML 与 CAPM：** CAPM 是均衡定价模型，SML 是其在 $(\beta,E[R])$ 坐标中的图形，写为
  $$
  E[R_i]=r_f+\beta_i\bigl(E[R_m]-r_f\bigr),\qquad
  \beta_i=\frac{\operatorname{Cov}(R_i,R_m)}{\operatorname{Var}(R_m)}.
  $$
  它适用于任何资产或组合（包括无效组合），横轴是系统风险 $\beta$，截距为 $r_f$，斜率为市场风险溢价，且 $\beta_M=1$。
- **CML 与 SML 的区别：** CML 的横轴是总波动率 $\sigma_p$，只适用于有效组合，斜率为市场组合 Sharpe ratio；SML 的横轴是 $\beta$，适用于所有资产和组合，斜率为市场风险溢价。CML 下方表示同一总风险下组合无效率，不直接表示资产高估；SML 下方表示相对 CAPM 要求收益的负 alpha，上方表示正 alpha，价格高估/低估的解释还需给定未来现金流并以 CAPM 为定价基准。
- **方法/边界：** 用时间序列回归估计 beta，用横截面比较检验 SML；样本窗口、频率和基准指数会显著影响估计。
- **易错点：** 将 SML 与 capital market line 混淆；CML 横轴是总波动率，SML 横轴是 beta；把 alpha 直接解释为稳定套利收益。

## Multi-Factor Models

### Factor Model Structure

**PDF 原文：** Multi-factor model.

- **一般因子模型：** 以超额收益为记号，多因子模型写成
  $$
  R_i-r_f=\alpha_i+\boldsymbol\beta_i^{\mathsf T}\boldsymbol f+\epsilon_i,
  $$
  其中 $\boldsymbol f$ 是共同因子收益（定价时通常取因子超额收益或零成本因子收益），$\boldsymbol\beta_i$ 是资产因子暴露，$\alpha_i$ 是截距，$\epsilon_i$ 是特质残差。它首先是收益和风险的线性分解；只有在加入无套利或均衡假设后，才得到相应的定价关系。
- **与 CAPM/SML 的关系：** CAPM 是单因子均衡模型的特例，取因子为市场超额收益 $R_m-r_f$，理论定价中的 $\alpha_i=0$，对应的横截面图形就是 SML。一般多因子模型可包含市场、规模、价值、动量等交易或统计因子，不必自动推出 CML，也不要求所有因子都可交易。
- **公式/方法：** 因子暴露可通过回归估计；在标准正交条件 $\operatorname{Cov}(\boldsymbol f,\epsilon_i)=\mathbf0$ 下，总超额收益风险分解为
  $$
  \operatorname{Var}(R_i-r_f)=\boldsymbol\beta_i^{\mathsf T}\Sigma_f\boldsymbol\beta_i+\operatorname{Var}(\epsilon_i).
  $$
- **假设与风险：** 线性关系、因子稳定性和残差结构决定模型有效性；因子选择、共线性和估计误差需要诊断。
- **易错点：** 把因子暴露当作因果效应；忽略 alpha 的估计偏差；没有说明因子收益是可交易还是统计构造。

### Factor Pricing and Portfolio Construction

- **因子定价：** 在无套利、因子结构成立且特质风险可分散的因子定价框架下，期望超额收益常写为
  $$
  E[R_i-r_f]=\boldsymbol\beta_i^{\mathsf T}\boldsymbol\lambda,
  $$
  其中 $\boldsymbol\lambda$ 是因子风险溢价；该关系属于 APT 等定价约束，不能由单纯的收益分解式自动推出。将 APT 限定为单因子且因子为市场超额收益时，可得到 CAPM 形式；APT 不保证市场组合有效，因而不单独推出 CML。Fama--French 是用特征排序构造经验因子的代表性模型，具体形式见下节。
- **方法：** 估计暴露后求解收益、风险和 turnover 的优化问题；样本外检验需要滚动窗口、交易成本和容量评估。
- **易错点：** 在样本内选择因子并直接报告 Sharpe；忽略因子之间相关性；将风险模型预测当作未来收益保证。

## Fama--French Three-Factor Model

### SMB and HML Factors

**PDF 原文：** Fama-French three factor model.

- **核心概念：** Fama--French 三因子模型在市场因子之外加入 SMB（small minus big）和 HML（high minus low book-to-market）。
- **公式：** $R_i-r_f=\alpha_i+\beta_M(R_M-r_f)+\beta_SSMB+\beta_HHML+\epsilon_i$。
- **方法/风险：** 按规模和账面市值比构造排序组合得到因子；定义、再平衡频率、样本期和交易成本都会影响结果。
- **易错点：** 把 SMB/HML 的符号或排序方向写反；把三因子模型当作 CAPM 的理论定理；忽略因子收益的可复制成本。

### Regression Interpretation

- **核心概念：** alpha 是控制因子暴露后的平均残差，beta 是对因子收益的线性敏感度；显著性要结合标准误和多重检验。
- **易错点：** 把高历史 alpha 当作未来收益；忽略异方差、自相关和因子挖掘；没有区分 gross 与 net of costs performance。

## Statistical Arbitrage and Pairs Trading

### Cointegration and Spread

**PDF 原文：** Basic concept of statistical arbitrage and pairs trading.

**PDF Reference Book：** *Advances in Financial Machine Learning*, Marcos López de Prado；*The Econometrics of Financial Markets*。

**规范化书目：** *Advances in Financial Machine Learning*, Marcos López de Prado；*The Econometrics of Financial Markets*。

- **协整定义（只考虑 $I(1)$）：** 设 $\mathbf X_t=(X_{1t},\ldots,X_{nt})^{\mathsf T}$ 的每个分量都是 $I(1)$。若存在非零向量 $\boldsymbol\beta$ 使
  $$
  z_t=\boldsymbol\beta^{\mathsf T}\mathbf X_t
  $$
  为 $I(0)$，则称这些序列协整；$\boldsymbol\beta$ 是协整向量，$z_t$ 是平稳的长期均衡误差或 spread。若有 $r$ 个线性无关的协整向量，则 $r$ 为协整秩。对两个序列可归一化为 $\boldsymbol\beta=(1,-\gamma)^{\mathsf T}$，从而 $z_t=X_{1t}-\gamma X_{2t}$。协整表示各水平序列含有随机趋势，但某些线性组合消除了这些趋势。
- **Engle--Granger 两步法：** 对两个 $I(1)$ 序列先固定方向估计长期关系
  $$
  X_t=\alpha+\beta Y_t+u_t,
  $$
  取得残差 $\hat u_t=X_t-\hat\alpha-\hat\beta Y_t$；再对 $\hat u_t$ 做单位根检验。原假设 $H_0$ 为“无协整”（残差有单位根），拒绝 $H_0$ 表示残差平稳、存在协整。由于残差由第一步估计得到，必须使用 Engle--Granger/MacKinnon 专用临界值；未拒绝 $H_0$ 只表示证据不足，不能反向证明一定不存在协整。该方法是单方程方法，在两序列情形至多识别一个独立协整关系。交换回归方向会改变归一化的 $\alpha,\beta$ 和 spread 表达，但应在交易方向判断中保持同一约定。
- **Johansen 检验：** 在 VECM 中用极大似然方法估计长期矩阵的秩。设特征根按 $\hat\lambda_1\geq\cdots\geq\hat\lambda_n$ 排列，迹统计量和最大特征根统计量分别为
  $$
  \operatorname{LR}_{\mathrm{trace}}(r_0)=-T\sum_{i=r_0+1}^{n}\ln(1-\hat\lambda_i),
  $$
  $$
  \operatorname{LR}_{\mathrm{max}}(r_0)=-T\ln(1-\hat\lambda_{r_0+1}).
  $$
  迹检验的假设为 $H_0:\operatorname{rank}(\Pi)\leq r_0$ 对 $H_1:\operatorname{rank}(\Pi)>r_0$；最大特征根检验的假设为 $H_0:\operatorname{rank}(\Pi)=r_0$ 对 $H_1:\operatorname{rank}(\Pi)=r_0+1$。通常从 $r_0=0$ 开始顺序检验，直到不能拒绝原假设，以确定协整秩；Johansen 可同时处理多个变量和多个协整关系。
- **VECM 与长期矩阵：** $n$ 变量的向量误差修正模型可写为
  $$
  \Delta\mathbf X_t=\mathbf c+\Pi\mathbf X_{t-1}+\sum_{i=1}^{p-1}\Gamma_i\Delta\mathbf X_{t-i}+\boldsymbol\varepsilon_t,
  $$
  其中
  $$
  \Pi\in\mathbb R^{n\times n},\qquad \Pi=\alpha\beta^{\mathsf T},\qquad \alpha,\beta\in\mathbb R^{n\times r},\qquad r=\operatorname{rank}(\Pi).
  $$
  $\beta^{\mathsf T}\mathbf X_{t-1}$ 给出长期均衡误差，$\alpha$ 给出各变量对偏离的调整载荷，$\Gamma_i$ 描述差分变量的短期动态。
- **$\operatorname{rank}(\Pi)$ 的含义：** 在所有水平变量均为 $I(1)$ 的前提下，
  $$
  r=\operatorname{rank}(\Pi)\in\{0,1,\ldots,n-1\}.
  $$
  $r=0$ 时 $\Pi=0$，不存在协整关系，模型退化为差分变量的 VAR；$0<r<n$ 时有 $r$ 个独立的平稳长期关系和 $n-r$ 个共同随机趋势，是通常的协整 VECM 情形；$r=n$ 与全体变量为 $I(1)$ 的前提不相容，因为满秩 $\Pi$ 会使水平向量平稳，此时应使用水平 VAR。对两个 $I(1)$ 序列，只有 $r=0$（无协整）或 $r=1$（存在一个协整关系）。

### Two-Series Stationarity and Model-Selection Workflow

- **步骤 1：检验水平序列。** 对 $\mathbf X_t=(X_{1t},X_{2t})^{\mathsf T}$ 的两条原始水平序列分别做平稳性检验。若两者均为 $I(0)$，直接对水平向量建立平稳 VAR：
  $$
  \mathbf X_t=\mathbf c+\sum_{i=1}^{p}A_i\mathbf X_{t-i}+\boldsymbol\varepsilon_t.
  $$
  VAR 的 lag system 仍需满足稳定性（companion matrix 的特征值模小于 $1$，并明确确定性项设定）；若只有一条序列平稳而另一条不平稳，则不属于下面的“两条 $I(1)$ 序列”协整流程。
- **步骤 2：确认 $I(1)$。** 若两条水平序列均不平稳，分别检验一级差分；只有在两条差分序列均平稳时，才确认
  $$
  X_{1t},X_{2t}\sim I(1),\qquad
  \Delta X_{1t},\Delta X_{2t}\sim I(0)
  $$
  并进入协整检验。不能只因差分平稳而跳过水平序列的非平稳性判定。
- **步骤 3：在原始水平序列上检验协整。** 协整检验应使用 $\mathbf X_t$ 的水平数据，因为它检验的是 $I(1)$ 水平序列的某个线性组合是否为 $I(0)$；可使用 Engle--Granger 或 Johansen 方法。若检验拒绝“无协整”原假设，则保留长期误差项并建立 VECM：
  $$
  \Delta\mathbf X_t=\mathbf c+\Pi\mathbf X_{t-1}
  +\sum_{i=1}^{p-1}\Gamma_i\Delta\mathbf X_{t-i}
  +\boldsymbol\varepsilon_t,\qquad
  \operatorname{rank}(\Pi)=1
  $$
  （两条 $I(1)$ 序列检测到一个协整关系）。若未拒绝“无协整”原假设，则把平稳的一级差分作为变量建立 VAR：
  $$
  \Delta\mathbf X_t=\mathbf c+\sum_{i=1}^{q}A_i\Delta\mathbf X_{t-i}
  +\boldsymbol\varepsilon_t.
  $$
  该差分 VAR 也需检查 lag system 稳定性和确定性项设定；“未拒绝”表示证据不足以建立协整，不等于逻辑上证明绝对不存在协整。

### Augmented Dickey--Fuller Unit-Root Test

- **基本判别式：** 从
  $$
  y_t=\rho y_{t-1}+\varepsilon_t
  $$
  出发，令 $\gamma=\rho-1$，则
  $$
  \Delta y_t=\gamma y_{t-1}+\varepsilon_t.
  $$
  因而 $\gamma=0$ 等价于 $\rho=1$，表示单位根。
- **ADF 回归式：** 为允许回归误差存在序列相关，在 Dickey--Fuller 回归中加入滞后差分项：
  $$
  \Delta y_t=\mu+\beta t+\gamma y_{t-1}
  +\sum_{i=1}^{k}\delta_i\Delta y_{t-i}+\varepsilon_t.
  $$
  根据确定性项设定，可省略常数 $\mu$ 和趋势项 $\beta t$，只保留常数，或同时保留常数与趋势；$k=0$ 时退化为相应的 DF 回归式。
- **单侧假设与统计量：** 这是左尾单侧检验：
  $$
  H_0:\gamma=0\quad\text{（单位根，非平稳）},
  \qquad
  H_1:\gamma<0\quad\text{（平稳）}.
  $$
  对 $\gamma$ 的估计系数使用
  $$
  \tau=\frac{\widehat{\gamma}}{\operatorname{SE}(\widehat{\gamma})}
  $$
  作为检验用的 $t$ 统计量；当 $\tau$ 足够负时拒绝 $H_0$。
- **临界值：** 虽然 $\tau$ 是 $t$ 比率，但其单位根原假设下的分布不是普通 Student $t$ 分布。应根据确定性项设定，与 Dickey--Fuller/MacKinnon 非标准左尾临界值比较。

### Strategy Design and Validation

- **Spread 与交易规则：** 沿用 $X_t=\alpha+\beta Y_t+z_t$ 的方向，在 training window 估计 $\hat\alpha,\hat\beta$，构造
  $$
  \hat z_t=X_t-\hat\alpha-\hat\beta Y_t,
  \qquad
  S_t=\frac{\hat z_t-\hat\mu_t}{\hat\sigma_t},
  $$
  其中 $S_t$ 是 standardised spread。若 $S_t$ 高于正的 entry threshold，做空 spread，即 short $X$、long $\hat\beta$ units of $Y$；若 $S_t$ 低于负的 entry threshold，做多 spread，即 long $X$、short $\hat\beta$ units of $Y$。当 $S_t$ 回到 exit band（通常接近均值）时平仓；同时设定 stop-loss、maximum holding period 和 position sizing。若 $\hat\beta<0$，第二条腿的实际买卖方向由 $-\hat\beta$ 的符号决定。
- **均值回复速度：** 若 spread 近似满足
  $$
  z_t=\rho z_{t-1}+u_t,\qquad 0<\rho<1,
  $$
  则 mean-reversion half-life 为
  $$
  \tau_{1/2}=\frac{\log(1/2)}{\log(\rho)}.
  $$
  若用 $\Delta z_t=\kappa z_{t-1}+u_t$ 估计，则 $\rho=1+\kappa$；在 $\kappa$ 较小时，$\tau_{1/2}\approx-\log(2)/\kappa$。half-life 将 entry/exit threshold 与 maximum holding period 和预期回归速度联系起来。
- **理论参数与优化：** 需要确定 asset universe/pair、deterministic terms、$\alpha$、$\beta$、estimation window、re-estimation frequency、entry/exit thresholds、stop-loss、maximum holding period、position sizing 以及 leverage、margin、dollar/volatility/factor exposure limits。可用 Engle--Granger residual test 或 Johansen procedure 筛选关系，并在 rolling windows 中检查 $\hat\beta$、residual stationarity 和 half-life 的稳定性。参数选择应遵循 training--validation--walk-forward 顺序：training window 用于估计 $\alpha,\beta$ 和 spread，validation window 用于选择 threshold、holding period 和 sizing，未参与选择的 out-of-sample window 用于评估。
  $$
  \hat\theta_t=\arg\max_{\theta\in\Theta}J_{\mathrm{val},t}(\theta),
  $$
  其中目标函数可使用成本后的 risk-adjusted return 或受约束的 expected P\&L；评价还应报告 drawdown、turnover、tail loss、capacity 和参数稳定性，不能只最大化 in-sample Sharpe 或只选择最小的 cointegration-test $p$ value。
- **实际执行与成本：** 数据需正确处理 dividends、splits、corporate actions、futures rolls 和 delistings，并对齐两条腿的 timestamp、timezone、sampling frequency 和 missing observations，以避免 look-ahead、survivorship 和 stale-price bias。成本后的收益可写为
  $$
  \mathrm{P\&L}_{\mathrm{net}}
  =\mathrm{P\&L}_{\mathrm{gross}}
  -\mathrm{commissions}-\mathrm{bid\text{-}ask\ and\ slippage}
  -\mathrm{market\ impact}-\mathrm{borrow\ fees}-\mathrm{financing\ costs}.
  $$
  执行前还需确认 liquidity、short-sale/borrow availability、margin、leverage、price limits 和 capacity；两腿应尽量同步处理 latency、partial fills、legging risk、order type、bid--ask spread 与 market impact。上线后监控 spread、residual stationarity、hedge ratio、half-life、fills、costs、turnover 和 drawdown；若出现 structural break、参数不稳定、成交质量下降或均值回复关系失效，应暂停或重新估计模型，并重新进行 walk-forward validation。Stationary spread 只提供均值回复的 statistical tendency，statistical arbitrage 不等于严格的 risk-free arbitrage。

## Limited Order Book

### Order Book Structure

**PDF 原文：** Limited order book.

- **核心概念：** limit order book 记录不同价格层级的 bid/ask 挂单；best bid、best ask、spread、depth 和 queue position 描述即时流动性。
- **方法/性质：** limit order 提供价格但承担不成交风险，market order 追求成交但承担 price impact；matching 通常按 price-time priority。
- **易错点：** 把 bid/ask 方向写反；忽略撤单和部分成交；把盘口可见深度等同于真实可交易流动性。

### Microstructure Risk

- **核心概念：** adverse selection、market impact、latency、inventory risk 和 queue uncertainty 影响订单执行和短周期收益。
- **方法/边界：** 评估 fill probability、effective spread、implementation shortfall 和订单取消策略；需区分回测盘口和真实撮合规则。
- **易错点：** 用收盘价假定所有订单可成交；忽略 bid-ask bounce；把短期价格变化直接归因于 alpha。

## ETF Tricks

### Exchange-Traded Products and ETFs (Hull Chapter 10)

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Options, Futures, and Other Derivatives 10th (John Hull).pdf`，Chapter 10, “Mechanics of Options Markets,” pp. 242--243）：** ETPs are listed on an exchange and traded like a share of a company’s stock. They are designed to replicate the performance of a particular market, often by tracking an underlying benchmark index. The most common ETP is an exchange-traded fund (ETF), usually designed to track an equity index or a bond index; other ETPs can track commodities or currencies.

- **定义：** ETP（exchange-traded product）是在交易所挂牌、像股票一样交易、通常复制某个市场或基准指数表现的产品；ETF 是最常见的 ETP，通常跟踪股票或债券指数，也可跟踪商品或货币。
- **与 synthetic ETF trick 的区分：** Hull 本章给出的是实际挂牌 ETP/ETF 的定义和标的暴露，不给出 AFML 中把多资产、期货或滚动合约收益按动态权重拼接为合成净值序列的 synthetic ETF trick，也没有相应的拼接算法或公式。后者仍见下一个小节。

### Synthetic ETF Representation

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Advances in Financial Machine Learning (Marcos López de Prado).pdf`，Chapter 2, §2.4.1 “The ETF Trick”）：** The goal is to transform any complex multi-product dataset into a single dataset that resembles a total-return ETF. The resulting series reflects the value of \$1 invested in a spread, so its changes reflect PnL, it remains strictly positive (at worst infinitesimal), and implementation shortfall is taken into account.

- **核心概念：** ETF trick 把动态权重的多资产篮子、期货 spread 或滚动合约转换为一条代表一美元投资价值的虚拟 ETF/NAV 序列。它把权重变化、合约到期、carry/dividend/coupon、FX 换算和执行成本纳入 PnL，避免把 raw spread 的权重收敛、负价格或 roll gap 误当作收益。
- **输入变量：** $o_{i,t}$、$p_{i,t}$ 分别为 instrument $i$ 在 bar $t$ 的 raw open/close；$\phi_{i,t}$ 是每点的美元价值（含 FX）；$v_{i,t}$ 是成交量；$d_{i,t}$ 是 carry、dividend 或 coupon，也可表示 margin/funding cost；$\omega_t$ 是在 bars $B$ 上 rebalance/roll 的 allocation vector。
- **一美元 NAV/PnL：** 令 $K_0=1$，$h_{i,t}$ 为持仓单位数，$\delta_{i,t}$ 为价格变动：
  $$
  h_{i,t}=
  \begin{cases}
  \displaystyle\frac{\omega_{i,t}K_t}
  {o_{i,t+1}\phi_{i,t}\sum_{j=1}^{I}|\omega_{j,t}|},&t\in B,\\[6pt]
  h_{i,t-1},&t\notin B,
  \end{cases}
  $$
  $$
  \delta_{i,t}=
  \begin{cases}
  p_{i,t}-o_{i,t},&(t-1)\in B,\\
  \Delta p_{i,t},&\text{otherwise},
  \end{cases}
  \qquad
  K_t=K_{t-1}+\sum_{i=1}^{I}h_{i,t-1}\phi_{i,t}\bigl(\delta_{i,t}+d_{i,t}\bigr).
  $$
  其中持仓按绝对权重和去杠杆；rebalance 时 PnL 重新投资，使 $K_t$ 保持为正的现金产品表示。
- **交易成本与流动性：** 令 $\tau_i$ 为 instrument $i$ 每交易一美元的成本，则 rebalance cost 可写为
  $$
  c_t=\sum_{i=1}^{I}\left(|h_{i,t-1}|p_{i,t}+|h_{i,t}|o_{i,t+1}\right)\phi_{i,t}\tau_i,\qquad t\in B.
  $$
  其中旧持仓按当前 raw close 平仓、新持仓按下一 bar 的 raw open 建仓；$c_t$ 是独立的负现金流/实施成本调整，不嵌入上面的 $K_t$ mark-to-market 主递推，否则在 allocation rebalance 时做空 spread 可能产生虚假利润。它与虚拟 ETF 买卖一单位的 bid--ask 成本 $\widetilde c_t$ 分开计量。
  虚拟 ETF 每买卖一单位时的 bid--ask 成本可写为
  $$
  \widetilde c_t=\sum_{i=1}^{I}|h_{i,t-1}|p_{i,t}\phi_{i,t}\tau_i,
  $$
  可交易篮子单位数由最不活跃成分决定：
  $$
  v_t=\min_i\left\{\frac{v_{i,t}}{|h_{i,t-1}|}\right\}.
  $$
  非线性交易成本、bid--ask、不同成分不同步和 latency 不能被忽略；否则虚拟 NAV 会夸大可实现 PnL。
- **与 Hull ETP 的区分：** Hull Chapter 10 的 ETP/ETF 是实际挂牌并跟踪基准的产品；本节 AFML ETF trick 是把复杂篮子变换成用于建模、产生信号和交易的 synthetic total-return series，不是交易所产品定义。

### Single Future Roll and Non-Negative Series

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Advances in Financial Machine Learning (Marcos López de Prado).pdf`，Chapter 2, §2.4.3 “Single Future Roll”）：** 对单一期货，可构造 cumulative roll gaps 并从价格序列中扣除；forward roll 对齐起点，backward roll 对齐终点。滚动价格用于 PnL/mark-to-market，raw price 仍用于仓位规模和资本占用。

- **Roll gap：** 在换月时，令旧合约前一 bar 的 close 为 $p^{\mathrm{old}}_{t-1}$、新合约当前 bar 的 open 为 $o^{\mathrm{new}}_t$，则
  $$
  g_t=o^{\mathrm{new}}_t-p^{\mathrm{old}}_{t-1},\qquad
  G_t=\sum_{\tau\le t}g_\tau,\qquad
  \widetilde p_t=p_t-G_t.
  $$
  forward roll 保持滚动序列起点与 raw series 起点一致；backward roll 保持终点一致。两种 convention 会改变历史价格水平，但应保持选定端点连续。
- **非负一美元序列：** additive gap adjustment 可能令 $\widetilde p_t$ 为负，尤其是期货长期 contango 且价格下跌时。先用滚动价格计算相对 raw 前收的收益
  $$
  r_t=\frac{\widetilde p_t-\widetilde p_{t-1}}{p^{\mathrm{raw}}_{t-1}},
  $$
  再构造
  $$
  K_t=\prod_{\tau\le t}(1+r_\tau),\qquad K_0=1.
  $$
  $K_t$ 是非负的累计投资价值；滚动价格可用于模拟 PnL，raw price 仍用于 sizing 和 capital consumption。

### Feature and Label Construction

- **核心概念：** ETF-style representation 可作为金融 ML 的输入，但必须保证 feature 在预测时点可获得，label 窗口不能与 feature 泄漏重叠。
- **易错点：** 用未来权重重建历史价格；将累计收益和价格水平混用；忽略缺失交易日和不同市场时区。

## Triple-Barrier Methods

### Three Barriers and Event Labels

**PDF 原文：** Triple Barrier Methods,

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Advances in Financial Machine Learning (Marcos López de Prado).pdf`，Chapter 3, §§3.3--3.5）：** The triple-barrier method labels an observation according to the first barrier touched out of three barriers. The two horizontal barriers are defined by profit-taking and stop-loss limits, which are a dynamic function of estimated volatility; the third barrier is an expiration limit defined by the number of bars elapsed.

- **核心概念：** 对每个事件设置上方 profit-taking barrier、下方 stop-loss barrier 和垂直 time barrier；首次触碰决定标签和持有期。
- **方法：** 以事件起点价格和波动率设定动态上下界；沿未来路径寻找最先触碰的 barrier，记录方向、收益和持续时间。
- **易错点：** 把上下界固定为绝对价格；忽略 barrier 先后关系；用事件结束后的波动率或信息形成 look-ahead leakage。
- **三条 barrier 与动态阈值：** 事件起点为 $t_{i,0}$，上方为 profit-taking、下方为 stop-loss，二者宽度由事件时点可得的波动率目标 $trgt_i$ 和非负倍数 $ptSl=(pt,sl)$ 决定；垂直 barrier 为 $t_{i,1}=t_{i,0}+h$ 或给定到期时间。阈值可用 realized 或 implied volatility 动态估计，不能使用事件结束后的信息。
- **首次触碰与路径依赖：** 在完整路径 $[t_{i,0},t_{i,1}]$ 上寻找首次触碰时间
  $$
  t_i^*=\min\{t:\text{upper or lower horizontal barrier or }t_{i,1}\text{ is reached}\}.
  $$
  记录首次触碰时间和对应收益 $r_i$；$t_i^*\le t_{i,1}$，标签取决于路径而非只取终点价格。若同一离散 bar 同时触碰上下 barrier，应预先规定 deterministic tie rule（或使用更细粒度路径），不能事后选择有利方向。
- **标签编码：** 上方 barrier 先触碰记为 $y_i=1$，下方 barrier 先触碰记为 $y_i=-1$；垂直 barrier 先触碰时，可取收益符号 $\operatorname{sign}(r_i)$，也可按任务将该事件记为 $0$。若只保留垂直 barrier，则退化为 fixed-time horizon。
- **可禁用配置：** `t1` 是垂直 barrier 时间戳，缺失表示禁用；`ptSl[0]=0` 禁用上方 barrier，`ptSl[1]=0` 禁用下方 barrier。用 $[pt,sl,t1]\in\{0,1\}^3$ 表示启用状态；常用配置为 $[1,1,1]$（完整三屏障）、$[0,1,1]$（到期或止损）、$[1,1,0]$（止盈或止损），$[0,0,1]$ 为固定期限。
- **Side 与 size：** 若外部模型已给定 long/short side，可用该 side 解释 profit-taking 与 stop-loss，并以首次触碰时的 realized return 作为 size 信号；若需要 ML 同时学习 side，则不能依赖不对称 horizontal barriers，通常禁用 horizontal barriers 或使用对称宽度。`trgt` 表示运行该事件搜索所需的目标收益，过小目标可被过滤。

### Meta-Labeling

- **核心概念：** primary model 产生方向信号，meta-model 预测是否执行或调整仓位；标签通常表示 primary signal 是否成功。
- **风险与易错点：** meta-label 仍需严格时间切分和 purging/embargo；不能把 primary signal 的未来表现作为当前特征。

## Fractional Differentiation

### Fractional Difference and Memory

**PDF 原文：** Fractional Differentied Features,

- **核心概念：** fractional differentiation 用非整数阶 $d$ 的差分在保持部分记忆的同时提高序列平稳性，介于原序列和一阶差分之间。
- **公式：** $(1-B)^d=\sum_{k=0}^{\infty}w_kB^k$，$w_k=-w_{k-1}(d-k+1)/k$；实际使用固定窗口或权重阈值截断。
- **易错点：** 把 $d$ 直接当作普通整数阶；截断后忘记丢弃开头缺失值；只看平稳性而不检查预测信息保留。

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Advances in Financial Machine Learning (Marcos López de Prado).pdf`，Chapter 5, §§5.2--5.5）：** Fractional differentiation seeks stationarity while preserving as much memory as possible; the fractional differencing degree $d$ is allowed to take real values.

- **平稳性--记忆权衡：** 价格序列通常含有长期记忆但非平稳；整数一阶差分得到的收益较易平稳，却会截断记忆。fractional differentiation 选择介于 $d=0$（保留原序列、可能非平稳）和 $d=1$（通常收益、记忆大幅丢失）之间的阶数，在满足平稳性的同时尽量保留预测信息。平稳性是 ML 特征的必要条件，但不是预测能力的充分条件。
- **Backshift 算子与权重：** 对 $BX_t=X_{t-1}$，分数阶算子为
  $$
  (1-B)^dX_t=\sum_{k=0}^{\infty}w_kX_{t-k},\qquad
  w_0=1,\qquad
  w_k=-w_{k-1}\frac{d-k+1}{k}.
  $$
  $d$ 为正整数时权重在有限阶后归零；$d=1$ 给出 $X_t-X_{t-1}$。非整数 $d$ 时权重渐近趋于零，保留长记忆。
- **窗口与截断：** expanding-window 方法随样本增加使用更多历史权重，但不同时间点的 weight loss 不同，初始观测应按容忍阈值 $\tau$ 处理或丢弃。fixed-width window fractional differentiation（FFD）在 $|w_k|<\tau$ 后截断，所有输出使用相同权重向量，减少 expanding window 的漂移。
- **参数选择：** 在候选 $d$ 网格上计算 FFD 序列，用 ADF 等平稳性检验找出通过平稳性要求的最小 $d^*$；若 $0<d^*\ll1$，使用 $d=1$ 会过度差分并丢失不必要的记忆。最终还应检查与原序列的相关性或样本外预测表现。

### Stationarity and Validation

- **核心概念：** 选择最小的 $d$ 使序列满足所需平稳性，同时保留可预测的长期记忆；需要结合单位根检验和样本外预测验证。
- **风险：** 检验结果受样本期、结构变化和多重尝试影响；差分不能消除所有非平稳来源。
- **易错点：** 把拒绝单位根当作经济关系成立；在全样本选择 $d$ 再评估样本外表现；忽略边界权重。

## Mean Decrease Impurity

### Tree-Based Feature Importance

**PDF 原文：** Mean Decrease Impurity,

- **核心概念：** MDI 将决策树每次分裂带来的 impurity decrease 按到达该节点的样本权重累加，再在森林中平均。
- **公式/方法：** 对节点 $t$ 的分裂，贡献近似为 $p(t)I(t)-p_LI(L)-p_RI(R)$；按特征汇总并归一化。
- **风险与易错点：** MDI 偏好取值多、连续或高基数特征，也会在相关特征间分摊；不能直接解释因果重要性，最好与 permutation importance 对比。

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Advances in Financial Machine Learning (Marcos López de Prado).pdf`，Chapter 8, §8.3.1 “Mean Decrease Impurity”）：** MDI is a fast, explanatory-importance (in-sample) method specific to tree-based classifiers; impurity decreases are assigned to features at each node and averaged across the forest.

- **节点与森林公式：** 若节点 $t$ 使用特征 $j$ 分裂为左、右子节点 $L,R$，该分裂的 impurity decrease 为
  $$
  \Delta I_{t,j}=p(t)I(t)-p(L)I(L)-p(R)I(R),
  $$
  其中 $I(\cdot)$ 是 impurity，$p(\cdot)$ 是节点到达样本在根节点样本中的比例。特征 $j$ 的树内重要性为所有由 $j$ 分裂的节点贡献之和，森林 MDI 为各树重要性的平均并通常归一化为
  $$
  \operatorname{MDI}_j=\frac{\overline{\operatorname{MDI}}_j}{\sum_k\overline{\operatorname{MDI}}_k},
  \qquad \sum_j\operatorname{MDI}_j=1,\quad 0\le\operatorname{MDI}_j\le1.
  $$
- **性质与范围：** MDI 是快速的 in-sample explanatory importance，专用于 decision tree/random forest 等树模型，不能直接推广到非树模型，也不能把重要性解释成因果效应。
- **Masking 与 substitution：** 若树在有相关特征时系统性优先使用某些特征，其他特征可能被 masking；相关或重复特征会产生 substitution effect，使重要性在可替代特征之间稀释，两个相同特征可能各获得约一半重要性。高类别数特征也可能因 impurity 选择机制获得偏高重要性。
- **与 MDA/SFI 的区别：** MDI 依赖树的训练分裂并衡量 in-sample explanatory importance；MDA 通过置换单列后观察 out-of-sample 性能下降，属于较慢的 predictive importance；SFI 单独训练/评估每个特征的 out-of-sample 预测能力。MDA 和 SFI 可适用于非树模型，但 MDA 仍可能受相关特征替代影响，SFI 会遗漏特征交互。

## Deflated Sharpe Ratio

### Sharpe Ratio and Multiple Testing

**PDF 原文：** Deflated Sharped Ratio,

- **核心概念：** 普通 Sharpe ratio 在多次试验、非正态收益、自相关和选择偏差下容易被高估；deflated Sharpe ratio（DSR）估计在这些条件下观察到的 Sharpe 是否真正显著。
- **方法：** 结合试验数量、收益偏度/峰度、有效样本量和最大期望 Sharpe 的基准，计算经过 deflation 的显著性或概率。
- **易错点：** 把 DSR 当作新的收益率；只报告最高 Sharpe 而不记录试验数量；忽略 overlapping returns 和交易成本。

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Advances in Financial Machine Learning (Marcos López de Prado).pdf`，Chapter 14, §§14.7.1--14.7.4）：** SR measures risk-adjusted performance; PSR adjusts SR for non-Normal returns and track-record length; DSR is a PSR whose rejection threshold is adjusted for the multiplicity of trials.

- **普通 Sharpe：** 对超额收益 $r_t$，样本均值 $\hat\mu$ 和样本标准差 $\hat\sigma$，普通样本 Sharpe 为
  $$
  \widehat{SR}=\frac{\hat\mu}{\hat\sigma}.
  $$
  真正的 $\mu,\sigma$ 未知，短样本下 $\widehat{SR}$ 存在较大估计误差；年化时还需明确收益频率与 IID 假设。
- **PSR：** 给定用户指定的 benchmark $SR^*$、观测 $\widehat{SR}$、样本长度 $T$、收益偏度 $\hat\gamma_3$ 和峰度 $\hat\gamma_4$，PSR 估计真实 Sharpe 超过 benchmark 的概率，常用形式为
  $$
  \operatorname{PSR}(SR^*)=
  \Phi\!\left(
  \frac{(\widehat{SR}-SR^*)\sqrt{T-1}}
  {\sqrt{1-\hat\gamma_3\widehat{SR}
  +\frac{\hat\gamma_4-1}{4}\widehat{SR}^{\,2}}}
  \right),
  $$
  其中 $\Phi$ 是标准正态 CDF；该推导以收益独立或近似 IID 为基准，非正态偏度/峰度和较短 $T$ 会改变 SR 的显著性。
- **依赖收益的边界：** 对 serially dependent 或 overlapping returns，普通 $T$ 会高估独立信息量；应以依赖结构估计有效样本量 $T_{\mathrm{eff}}$，或采用自相关/重叠收益稳健的方差与 PSR 修正。$T_{\mathrm{eff}}$ 是单条收益轨迹的有效观测量，而 DSR 中的 $N$ 是被比较的策略/试验数量，二者不能混用。
- **DSR 与选择偏差：** DSR 将 PSR 的 $SR^*$ 从用户指定阈值改为多次试验后的最大期望 Sharpe benchmark。若试验间估计 SR 的方差为 $\widehat V_{SR}$、独立试验数为 $N$，教材的近似 benchmark 可写为
  $$
  SR^*_{\mathrm{max}}\approx\sqrt{\widehat V_{SR}}
  \left[(1-\gamma)\Phi^{-1}\!\left(1-\frac1N\right)
  +\gamma\Phi^{-1}\!\left(1-\frac1{N e}\right)\right],
  $$
  其中 $\gamma$ 是 Euler--Mascheroni 常数。随后将 $SR^*_{\mathrm{max}}$ 代入 PSR 得到 DSR。
- **解释：** 即使真实 $SR=0$，从很多试验中挑最大值也会得到正的最高 SR；$N$ 越大或试验间 SR 方差越大，最大期望 benchmark 越高。DSR 应与试验数量、偏度/峰度、track record 和成本后样本外结果一起报告；教材以 DSR/PSR $>0.95$ 作为常用 5% 显著性判断参考。

### Robust Performance Evaluation

- **核心概念：** 评估应同时报告 Sharpe、DSR/PSR、最大回撤、尾部损失、样本外结果和成本后收益。
- **易错点：** 把统计显著当作经济可交易；重复调参后仍用未经调整的置信度；用未来数据确定风险阈值。

## Hierarchical Risk Parity (HRP)

### Correlation Distance and Clustering

**PDF 原文：** Hierarchical Risk Parity.

- **核心概念：** HRP 用相关矩阵构造距离 $d_{ij}=\sqrt{(1-\rho_{ij})/2}$，再做 hierarchical clustering 和 quasi-diagonalization，使相似资产相邻。
- **步骤：** 计算相关/协方差；形成距离并聚类；重排协方差矩阵；沿聚类树递归分配风险。
- **易错点：** 距离矩阵不满足对称/对角为零；将相关系数直接当欧氏距离；聚类前忽略缺失值和估计窗口。

**教材原文（`05_quantitative_finance/materials/2018-[Book]-Advances in Financial Machine Learning (Marcos López de Prado).pdf`，Chapter 16, §16.4 “From Geometric to Hierarchical Relationships”, §§16.4.1--16.4.3）：** HRP uses tree clustering, quasi-diagonalization, and recursive bisection to allocate from covariance information without requiring covariance-matrix inversion or positive definiteness.

- **相关距离与树聚类：** 对收益矩阵 $X\in\mathbb{R}^{T\times N}$，先计算合法的相关矩阵 $\rho$（对称、半正定且对角为一），再把每对资产映射为
  $$
  d_{ij}=\sqrt{\frac{1-\rho_{ij}}{2}},
  $$
  从而得到距离矩阵 $D$；在该合法相关矩阵条件下，$d_{ij}\in[0,1]$，且该构造具有非负、对称和三角不等式等度量性质。仅有逐对 $\rho_{ij}\in[-1,1]$ 而不满足相关矩阵一致性时，不能直接断言三角不等式。随后按 linkage criterion 反复合并距离最近的资产或簇，形成 hierarchical/tree clustering；聚类方法和 linkage 会影响最终资产顺序。
- **Quasi-diagonalization：** 沿 linkage tree 递归展开最后形成的簇，把原协方差矩阵 $\Sigma$ 的行列按聚类叶节点重排，使相似资产相邻、较大的相关协方差项靠近对角线。这个过程只是 permutation，不改变基底；它为后续对相邻子簇做二分提供结构。

### Recursive Bisection and Risk Allocation

- **核心概念：** 对每个聚类二分，使用子簇 inverse-variance 或 cluster variance 分配资本；递归直到单资产，通常不需要矩阵求逆。
- **性质/风险：** HRP 对协方差病态和估计误差较稳健，但结果仍依赖距离、聚类方法、协方差估计和再平衡频率。
- **易错点：** 把 HRP 当作等权或单纯 inverse-volatility；二分权重未归一化；忽略 turnover、限仓和交易成本。

- **递归二分：** 对 quasi-diagonalized 后的每个有序簇 $L$，保持资产顺序将其二分为 $L^{(1)}$ 和 $L^{(2)}$。在子簇内使用 inverse-variance 权重 $w^{(j)}\propto\operatorname{diag}(\Sigma^{(j)})^{-1}$，并以
  $$
  V_j=(w^{(j)})^{\mathsf T}\Sigma^{(j)}w^{(j)}
  $$
  计算 cluster variance；再按簇风险的逆比例分配父簇权重，例如 $\alpha=V_2/(V_1+V_2)$，将 $\alpha$ 和 $1-\alpha$ 分别乘到两个子簇，并递归至单资产。对角协方差时，inverse-variance allocation 是对应的最优分配；实际 HRP 通过簇方差的 top-down split 保留层级约束。
- **矩阵条件与边界：** HRP 不需要求协方差矩阵的逆，也不要求矩阵 positive definite，因此协方差奇异或 ill-conditioned 时仍可计算权重；这降低了高相关、多重共线和有限样本下矩阵求逆的敏感性。它并不消除估计误差，仍需检查缺失值、协方差窗口、linkage 选择、换手、限仓和交易成本。

## 课程讲义补充（非 PDF 明列）

### Quantitative Investment Definition and Workflow

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec1-intro.pdf`，第 10 页）：** 量化投资是指运用数学、统计、计算机技术以及系统化的投资策略来进行投资决策的一种方式。

- **定义与三要素：** 量化投资用数学、统计和计算方法把可得信息转化为系统化、可重复的投资决策；典型过程包括采集价格、交易量和财务指标等数据并用模型分析，算法化并自动执行交易，以及实时监控和控制风险敞口。
- **方法边界：** 模型输出是条件预测或风险估计，不等于收益保证；交易成本、流动性、容量和执行约束会影响实际结果。

### Efficient Market Hypothesis and Information Set

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec1-intro.pdf`，第 16 页）：** 从数学角度来看，价格过程是一个近似鞅（martingale）过程；量化投资的工作在于从 $F_t$（即可得信息集）中提取信息并进行预测。

- **核心公式：** 令 $\mathcal F_t$ 表示时点 $t$ 可得的信息集，讲义中的近似鞅条件写为
  $$
  \mathbb{E}[P_{t+1}-P_t\mid\mathcal F_t]\approx 0.
  $$
  精确鞅则满足 $\mathbb{E}[P_{t+1}\mid\mathcal F_t]=P_t$。
- **含义：** 在给定信息集下，价格的条件期望增量接近零，新增公开信息会迅速反映到价格中；该条件描述条件均值，不表示价格没有波动，也不保证具体策略无风险盈利。

### Quantitative Analysis Method Categories

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec1-intro.pdf`，第 17--19 页）：** 传统方法基于金融理论和经验法则；统计方法基于概率统计理论；机器学习方法直接从大数据中学习规律，能处理非线性、高维度和海量数据。

- **传统方法：** 技术分析从价格和成交量构造均线、布林带、MACD、RSI 等指标，以趋势延续、支撑位和阻力位形成交易信号；基本面分析根据财务报表和企业内在价值估计形成判断，常用 PE、PB 和 DCF。
- **时间序列模型：** 令 backshift 算子 $B x_t=x_{t-1}$，$\varepsilon_t$ 为 innovation，$p,q$ 为 lag orders。ARIMA 可写成
  $$
  \phi(B)(1-B)^d x_t=c+\theta(B)\varepsilon_t,
  $$
  其中 $\phi(B)$、$\theta(B)$ 的次数分别为 $p,q$（MA 符号约定可相应改变）；对差分后的序列要求通常的平稳性条件，并在需要时检查可逆性。GARCH 的基本形式为
  $$
  \sigma_t^2=\omega+\sum_{i=1}^{p}\alpha_i\varepsilon_{t-i}^2+\sum_{j=1}^{q}\beta_j\sigma_{t-j}^2,
  $$
  其中 $\omega>0$、$\alpha_i,\beta_j\ge 0$，基础标量模型常用 $\sum_i\alpha_i+\sum_j\beta_j<1$ 保证协方差平稳。VAR($p$) 为
  $$
  \mathbf{x}_t=\mathbf{c}+\sum_{i=1}^{p}A_i\mathbf{x}_{t-i}+\boldsymbol\varepsilon_t,
  $$
  要求滞后系统平稳；若不平稳，应明确差分或协整处理。
- **应用与易错点：** ARIMA、GARCH、VAR 可分别用于收益率、波动率或多变量动态预测；不能把 $B$、$\varepsilon_t$ 或 lag order 留作未定义，也不能把非平稳价格序列直接套用平稳模型。
- **多因子模型：** 统计方法还可把收益表示为多个因子的线性组合；常见因子包括 PE、PB、动量和均值回归，Fama--French 三因子模型是代表例子。
- **机器学习方法：** 深度学习用神经网络处理高维非线性关系，常见模型包括 LSTM 和 CNN；强化学习把交易视为与环境交互并优化长期回报，常见算法包括 Q-learning 和 Deep Q Network（DQN），应用于资产配置和动态策略优化；语言大模型可从新闻、公告等非结构化数据提取事件或情绪信息，用于分析、因子构造和交易决策辅助。

### Machine-Learning Investment Workflow and Model Risks

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec1-intro.pdf`，第 60--62 页）：** 基于机器学习的标准投研和交易框架包括数据、因子池、风险模型、成本模型、优化模型、投资组合、交易执行和风控程序；金融机器学习流程还包括数据准备、特征重要性衡量、特征选择、模型训练和参数调优。

- **流程：** 可概括为
  $$
  \text{数据}\to\text{因子池}\to(\text{风险/成本/优化模型})\to\text{投资组合}\to\text{交易执行}\to\text{实时监控与风控}.
  $$
  机器学习阶段通常依次进行数据补全、筛选和增强，自动化特征挖掘及重要性/选择，模型训练，再进行参数和超参数选择。
- **收益与风险：** 讲义强调机器学习可组合非线性特征、处理非结构化或另类数据、自动挖掘因子并优化执行成本；同时需警惕过拟合、模型鲁棒性不足，以及深度学习和强化学习的复杂性与可解释性问题。

### Basic Market Instruments

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec2-quant basics(2).pdf`，第 8--9 页）：** ETF 像股票一样交易，通常跟踪某个指数；股指期货约定未来按约定价格对指数进行结算；期权给予持有人买入或卖出标的的权利而非义务。

- **ETF：** exchange-traded fund 在交易所连续交易，通常持有或跟踪一篮子资产；其基本作用是以单一证券获得一组资产的暴露。
- **股指期货：** 以股票指数为标的的 futures contract；合约到期按约定规则结算，可用于获取指数暴露或对冲市场暴露。
- **期权：** call 赋予按执行价买入标的的权利，put 赋予按执行价卖出标的的权利；买方有权利但无义务，卖方承担相应履约义务。

### TWAP and VWAP Execution Benchmarks

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec2-quant basics(2).pdf`，第 17 页）：** TWAP（Time Weighted Average Price）是一段时间的加权平均价格；VWAP（Volume Weighted Average Price）是一段时间的成交量加权平均价格。

- **定义与公式：** 若等时间间隔的参考价格为 $p_1,\ldots,p_n$，则
  $$
  \operatorname{TWAP}=\frac{1}{n}\sum_{i=1}^{n}p_i;
  $$
  若成交价格和成交量为 $(p_i,q_i)$，则
  $$
  \operatorname{VWAP}=\frac{\sum_i q_i p_i}{\sum_i q_i}.
  $$
- **执行含义：** TWAP 将大额订单拆分并在预定时间内较均匀地执行；VWAP 根据预期成交量分布，在成交量较大的时段分配更多订单，目标是降低相对市场成交基准的冲击。

### Performance and Signal Evaluation Metrics

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec2-quant basics(2).pdf`，第 19--25 页）：** 讲义列出 annualized return、excess return、maximum drawdown、annualized volatility、Sharpe ratio、Calmar ratio、IC、ICIR、IR、分层回测及其他交易表现指标。

- **收益与回撤：** 若净值从 $V_0$ 变为 $V_T$，一年含 $A$ 个计息周期，则年化收益率为
  $$
  R_{\mathrm{ann}}=\left(\frac{V_T}{V_0}\right)^{A/T}-1.
  $$
  超额收益为 $R_p-R_b$，其中 $R_b$ 可以是无风险收益或基准组合收益。令运行峰值 $H_t=\max_{u\le t}V_u$，回撤为 $D_t=1-V_t/H_t$，最大回撤为 $\operatorname{MDD}=\max_tD_t$。
- **波动率与风险调整收益：** 在独立同分布的周期收益假设下，年化波动率为 $\sigma_{\mathrm{ann}}=\sigma_{\mathrm{period}}\sqrt A$；Sharpe ratio 为超额收益除以波动率，
  $$
  \operatorname{SR}_{\mathrm{ann}}=\frac{R_{\mathrm{ann}}-R_{f,\mathrm{ann}}}{\sigma_{\mathrm{ann}}}.
  $$
  Calmar ratio 通常定义为 $R_{\mathrm{ann}}/\operatorname{MDD}$。
- **因子评价：** 给定时点 $t$ 的因子值 $f_t$ 和下一期收益 $r_{t+1}$，IC 为
  $$
  \operatorname{IC}_t=\operatorname{Corr}(f_t,r_{t+1}),
  $$
  RankIC 用秩相关替代原值相关；按常用定义，ICIR 为 $\mathbb{E}[\operatorname{IC}_t]/\operatorname{Std}(\operatorname{IC}_t)$。Information Ratio 衡量相对基准的稳定性：
  $$
  \operatorname{IR}=\frac{\mathbb{E}[R_p-R_b]}{\operatorname{Std}(R_p-R_b)},
  $$
  分母即 tracking error。
- **分层回测：** 在每个调仓时点按因子值排序并划分为若干 quantile portfolios，分别计算各组未来收益，再比较收益随因子分位的变化或最高组与最低组的多空收益。
- **交易表现指标：** 胜率为盈利交易数除以交易总数；盈亏比为盈利交易的平均盈利除以亏损交易的平均亏损绝对值。持仓时间分布描述每笔头寸从开仓到平仓的持续时间；turnover 衡量一段时间内交易名义金额相对组合规模的比例；slippage 是实际成交价相对决策价或理论价的执行偏差，通常用 basis points（bp）衡量，$1\,\mathrm{bp}=0.0001$。

### Technical Indicators

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec2-quant basics(2).pdf`，第 26--35 页）：** 讲义介绍 MA、EMA、RSI 和 Bollinger Band 等技术指标及双均线、超买超卖和均值回归信号。

- **移动平均：** $N$ 期简单移动平均为
  $$
  \operatorname{MA}_t^{(N)}=\frac{1}{N}\sum_{i=0}^{N-1}P_{t-i}.
  $$
  指数移动平均递归地提高近期价格权重，常写为 $\operatorname{EMA}_t=\alpha P_t+(1-\alpha)\operatorname{EMA}_{t-1}$，其中 $0<\alpha<1$。
- **双均线信号：** 短期均线上穿长期均线称为 golden cross，可形成做多信号；短期均线下穿长期均线称为 death cross，可形成卖出或做空信号。
- **平滑与滞后：** 较长窗口的 MA/EMA 通常更平滑但滞后更大，较短窗口更灵敏但噪声和假信号更多；双均线在趋势行情中可能有效，在震荡行情中容易频繁交叉。
- **RSI：** 令 $RS$ 为平均上涨幅度与平均下跌幅度之比，标准形式为
  $$
  \operatorname{RSI}=100-\frac{100}{1+RS}.
  $$
  讲义中的经典阈值为 RSI 小于 30 时偏超卖、RSI 大于 70 时偏超买；这些阈值是启发式信号，在强趋势行情中可能持续钝化或失效。
- **Bollinger Band：** $N$ 期中轨、上轨和下轨分别为
  $$
  MB=\operatorname{SMA}_N,\qquad UB=MB+k\sigma,\qquad LB=MB-k\sigma,
  $$
  其中 $\sigma$ 是 $N$ 期标准差，$k$ 常取 2 或 3；价格触及下轨/上轨可构成均值回归的买入/卖出信号，但 Bollinger Band 也可用于突破策略。波动率突然放大时触轨可能产生假信号，波动率很小时的窄带则可能预示随后突破。

### Martingale and Grid Strategies

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec2-quant basics(2).pdf`，第 33--34 页）：** Martingale strategy 在亏损后加倍下注，Grid strategy 在预设价格网格上进行交易；两者都可能有较高胜率但较差的盈亏比。

- **Martingale：** 每次亏损后增加下注规模，试图用一次盈利收回此前累计亏损；有限资金下连续亏损会耗尽资金，因此高胜率不等于可接受的尾部风险。
- **Grid：** 在价格区间内预设多个价位，价格下行时逐级买入、上行时逐级卖出，以区间震荡和均值回复为主要适用场景；若价格持续趋势性突破区间，网格头寸可能累积亏损。

### Strategy Taxonomy and Market-Neutral Portfolio

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec2-quant basics(2).pdf`，第 39--48 页）：** 讲义将策略分为截面策略、时序策略和配对策略，并给出股票中性策略的 $\alpha+\beta$ 与 $-\beta$ 对冲关系以及跨期配对交易示例。

- **截面策略：** 在同一时点按因子或指标对多个资产排序，买入高排名资产、卖出或不持有低排名资产，主要获取相对基准的 alpha。
- **时序策略：** 对单个资产比较当前状态与自身历史，依据趋势、动量或均值回复信号决定开仓和平仓；CTA 的趋势跟踪属于典型时序策略。
- **配对策略：** 同时交易两个相关资产或两个期货合约，通过价差偏离和回归获取收益；同一商品不同交割月份合约的跨期套利是配对策略的例子。
- **股票中性组合：** 若多头股票组合收益可分解为 $\alpha+\beta R_m$，卖出相应市场期货获得近似 $-\beta R_m$，则对冲前后的组合收益近似为
  $$
  (\alpha+\beta R_m)-\beta R_m=\alpha,
  $$
  忽略基差、融资和交易成本时，组合主要暴露于选股 alpha。

### CTA Trend Following

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec2-quant basics(2).pdf`，第 44--46 页）：** CTA（Commodity Trading Advisors）主要采用期货趋势跟踪；趋势跟踪“不预测，只跟随”，可用 moving-average crossover 作为基本信号，并进行双向交易。

- **核心方法：** 趋势上涨时做多、趋势下跌时做空；短期均线上穿长期均线时做多，下穿时平仓并可反手做空。CTA 属于时序策略，震荡行情中可能选择休息或试错。
- **收益特征与边界：** 典型 CTA 具有低胜率、高盈亏比，收益可能与股票市场低相关；均线交叉会有滞后，频繁反转还会产生交易成本和假信号。

### Factor Model Roles and Estimation

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec3-FinancialML-1(2).pdf，第 3--9 页）：** 因子投资关注与高回报相关的可衡量特征；因子模型分为解释过去收益的归因模型（Ex-post）和预测未来收益的预测模型（Ex-ante）。

- **因子角色与统一框架：** exposure 表示资产或组合对因子的敏感度，premium 表示因子的平均或已实现回报。收益可分解为截距、因子暴露乘因子收益和特质项；对组合可写为
  $$
  r_{p,t}=\alpha_{p,t}+\boldsymbol{x}_{p,t}^{\mathsf T}\boldsymbol{f}_t+\epsilon_{p,t}.
  $$
  其中 $x_{p,k,t}f_{k,t}$ 是因子 $k$ 的收益贡献，$\alpha_{p,t}$ 是截距贡献，$\epsilon_{p,t}$ 是特质或未解释收益。
- **CAPM 回归形式：** 讲义写作
  $$
  E[R_i]-r_f=\alpha_i+\beta_i\bigl(E[R_m]-r_f\bigr),
  $$
  其中 $\beta_i$ 衡量资产对市场因子的敏感度，$\alpha_i$ 是控制市场因子后的残差收益；理论 CAPM 通常将定价 alpha 设为零。
- **Fama--French 的估计顺序：** 先按规模、账面市值比等特征进行 portfolio sort，构造可交易的多空组合收益作为因子收益 $\boldsymbol f_t$（SMB、HML 等的具体公式见下节）；再对每个资产做时间序列回归
  $$
  r_{i,t}-r_{f,t}=\alpha_i+\boldsymbol{\beta}_i^{\mathsf T}\boldsymbol f_t+\epsilon_{i,t}.
  $$
  因子收益/溢价由排序组合直接构造，$\boldsymbol{\beta}_i$ 是回归估计的因子暴露，$\alpha_i$ 是截距项。
- **Barra 的估计顺序：** 先定义并标准化资产属性暴露 $x_{i,k,t}$，例如 industry dummy 和 size、value、momentum 等 style attributes，组成暴露矩阵 $X_t$；再在每个交易日对资产横截面回归以估计因子收益。常见的加权最小二乘实现为
  $$
  \boldsymbol r_t=a_t\boldsymbol 1+X_t\boldsymbol f_t+\boldsymbol\varepsilon_t,
  \qquad
  (\widehat a_t,\widehat{\boldsymbol f}_t)
  =\mathop{\arg\min}_{a,\boldsymbol f}
  (\boldsymbol r_t-a\boldsymbol 1-X_t\boldsymbol f)^{\mathsf T}
  W_t(\boldsymbol r_t-a\boldsymbol 1-X_t\boldsymbol f).
  $$
  这里 $\widehat{\boldsymbol f}_t$ 是当日横截面估计的因子收益，残差是 specific return；具体权重和约束随风险模型实现而定，Barra 因子不必都是可交易组合。
- **组合归因：** 若资产权重为 $\boldsymbol w_t$，则 Barra 组合暴露为
  $$
  \boldsymbol x_{p,t}=X_t^{\mathsf T}\boldsymbol w_t,
  $$
  因子归因为 $\boldsymbol x_{p,t}^{\mathsf T}\widehat{\boldsymbol f}_t$，并与截距贡献及特质归因相加得到组合收益。
- **APT 关联：** Ross（1976）的 Arbitrage Pricing Theory（APT）在无套利和特质风险可分散的条件下，将资产期望超额收益表示为系统因子风险溢价的线性组合，常写为
  $$
  E[R_i]-r_f\approx\boldsymbol{\beta}_i^{\mathsf T}\boldsymbol{\lambda},
  $$
  其中 $\boldsymbol{\lambda}$ 是因子风险溢价；具体因子及其统计构造取决于模型。APT 是无套利定价框架，Fama--French 则是用可投资排序组合构造经验因子的具体模型。

### Fama--French Extensions and Factor Neutralization

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec3-FinancialML-1(2).pdf，第 11--15 页）：** Fama--French 三因子模型使用市场、SMB 和 HML；Carhart 加入动量因子，Fama--French 五因子模型加入盈利和投资因子。

- **三因子模型：**
  $$
  R_{i,t}-r_f=\alpha_i+\beta_{M,i}(R_{m,t}-r_f)+\beta_{S,i}SMB_t+\beta_{H,i}HML_t+\epsilon_{i,t}.
  $$
  按规模分为 small/big、按 book-to-market 分为 low/medium/high 后形成六个交叉组合；常用市值加权收益构造
  $$
  SMB_t=\frac{SL_t+SM_t+SH_t}{3}-\frac{BL_t+BM_t+BH_t}{3},
  $$
  $$
  HML_t=\frac{SH_t+BH_t}{2}-\frac{SL_t+BL_t}{2}.
  $$
- **Carhart 四因子模型：** 在三因子基础上加入动量因子 UMD，显式写为
  $$
  R_{i,t}-r_f=\alpha_i+\beta_{M,i}(R_{m,t}-r_f)+\beta_{S,i}SMB_t+\beta_{H,i}HML_t+\beta_{U,i}UMD_t+\epsilon_{i,t}.
  $$
  UMD（Up minus Down）通常是高过去收益组合减低过去收益组合。
- **Fama--French 五因子模型：** 在三因子基础上加入盈利和投资因子，写为
  $$
  R_{i,t}-r_f=\alpha_i+\beta_{M,i}(R_{m,t}-r_f)+\beta_{S,i}SMB_t+\beta_{H,i}HML_t+\beta_{R,i}RMW_t+\beta_{C,i}CMA_t+\epsilon_{i,t}.
  $$
  $RMW=R_{\mathrm{robust}}-R_{\mathrm{weak}}$ 表示盈利因子，$CMA=R_{\mathrm{conservative}}-R_{\mathrm{aggressive}}$ 表示投资因子；实际构造通常在规模分组后再按盈利或投资特征形成组合。
- **因子中性化：** 使目标因子对 Size、Industry 或 Market 等风险因子的暴露为零或接近零。分组去均值只能降低暴露；将目标因子对风险因子回归后取残差，可在样本内实现与回归因子协方差为零。
- **正交化：** 令两个因子样本协方差为零；多个因子可用 Gram--Schmidt 或多元线性回归逐步残差化。中性化关注风险暴露，正交化关注因子间统计相关性。

### Academic and Industry Factor Definitions

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec3-FinancialML-1(2).pdf，第 19--23 页）：** 学术界将因子定义为风险补偿且必须是可交易组合；业界因子是资产属性或变量，只要与未来收益相关即可用于预测。

- **估计范式：** 学术研究偏重时间序列估计、portfolio sort 和 Fama--MacBeth 回归，要求可解释性和统计显著性；工业实践偏重横截面预测、IC/ICIR、Sharpe、回撤和交易成本。
- **Alpha 含义：** 学术模型中的 alpha 是未被模型因子解释的残差；工业语境中的 alpha 通常指相对 benchmark 的可交易超额收益。
- **因子类别：** 常见类别包括估值、盈利、营运、成长、现金流、分析师预期、技术/高频和另类因子。示例公式有 $PB=\text{price}/\text{book value}$、$PE=\text{price}/\text{earnings}$、$ROE=\text{net income}/\text{average equity}$。
- **因子生命周期：** 因子通常利用市场非有效性，其预测效力会随时间衰减；应持续监控 IC/ICIR、暴露和交易成本，并用滚动或样本外验证识别因子退化。

### Factor Zoo and Multiple Hypothesis Testing

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec3-FinancialML-1(2).pdf，第 33--38 页）：** 在大量变量中反复检验并只报告显著结果会产生 data mining 或 p-hacking；Factor Zoo 环境下传统 $t>2$ 标准可能过宽，讲义提到 $t>3$ 的更严格门槛以及 Bonferroni、Benjamini--Hochberg（BH）程序。

- **核心问题：** 同时检验 $m$ 个假设会增加至少一个假阳性的概率，即使每个单独检验的显著性水平固定；样本内挑选最高显著性因子会高估样本外表现。
- **校正方法：** Bonferroni 可把单个检验水平设为 $\alpha/m$ 以控制 family-wise error rate；BH 程序按排序后的 $p$ 值控制 false-discovery rate。因子报告还应记录尝试数量并进行样本外复现。

### Financial ML Framework and Factor Mining

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec3-FinancialML-1(2).pdf，第 40--41 页）：** 金融机器学习框架包括数据准备、特征重要性衡量、特征选择、特征变换、损失函数/标签设计、模型训练、风险建模、信号到决策和回测过拟合判断。

- **流程：** 先按信息可用时点整理数据和特征，再定义预测标签 $y_t$（例如未来持有期收益），训练模型并评估特征增量，最后把信号映射为组合决策并进行样本外回测。
- **因子挖掘：** 自动因子挖掘在预定义表达式空间中搜索因子，并用预测损失、IC 或组合表现评价增量；搜索空间过大或因子高度相关时容易陷入局部最优和数据挖掘偏差。
- **风险建模：** 金融 ML 的预测信号需要与风险度量、风险因子和组合优化器连接；模型训练指标的提升不等于扣除成本后的组合收益提升。

### Agent Reinforcement Learning Objective

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec4-Intro to Agent(1).pptx，Slide 19--20）：** Reinforcement Learning directly learns what action should be taken from the current state and the reward; the goal is to maximize the cumulative or discount reward.

- **MDP 定义：** 用五元组 $\mathcal{M}=(\mathcal{S},\mathcal{A},P,R,\gamma)$ 描述序贯决策，其中 $\mathcal{S}$ 是状态空间，$\mathcal{A}$ 是动作空间，$P(s'\mid s,a)$ 是转移核，$R(s,a,s')$ 是即时奖励，$\gamma\in[0,1]$ 是折扣因子。
- **策略与目标：** 策略 $\pi(a\mid s)$ 给出状态下动作的条件分布，折扣回报为
  $$
  G_t=\sum_{k=0}^{\infty}\gamma^kR_{t+1+k},
  $$
  RL 最大化 $J(\pi)=\mathbb{E}_{\pi}[G_t]$。量化投资中，状态可包含市场信息、持仓和资金，动作可表示调仓，奖励可用扣除交易成本后的组合收益。
- **策略梯度直觉：** 参数化策略 $a_t\sim\pi_\theta(\cdot\mid s_t)$ 通过
  $$
  \theta\leftarrow\theta+\eta\nabla_\theta J(\theta)
  $$
  提高高奖励轨迹的概率；PPO、GRPO 是具体策略优化方法。

### ReAct and RAG Agent Loop

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec4-Intro to Agent(1).pptx，Slide 13--17、24--28）：** Chain-of-Thought uses step-by-step reasoning; Tree of Thoughts is like Monte-Carlo Tree Search; a ReAct agent alternates reasoning, action and observation. RAG（Retrieval-Augmented Generation）用外部检索上下文增强生成。

- **抽象流程：** agent 接收任务和上下文/记忆，依次进行 reasoning -> action -> observation -> reasoning，达到终止条件后输出结果；action 可以是环境中的决策，observation 是执行后返回的新信息。
- **搜索关系：** CoT 沿单条推理路径展开，ToT 保留多个候选分支并进行评估；MCTS 类比通过选择、扩展、模拟和回传在搜索树中平衡探索与利用。RAG 在推理前或推理过程中检索相关上下文，减少仅依赖参数记忆。

### Agent-Based Factor Mining

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec4-Intro to Agent(1).pptx，Slide 39--44）：** Agent for Factor Mining frames alpha mining as a reasoning and search problem; an LLM can generate and refine formulas, while MCTS navigates the search and an alpha repository stores effective candidates.

- **问题抽象：** 将因子表达式视为搜索状态，将新增或修改表达式视为动作，将样本外 IC、收益风险指标或损失改进视为评价信号；搜索结果还需满足量纲、可解释性和风险约束。
- **组件分工：** LLM 负责提出或改写候选公式，树搜索负责探索候选空间，多智能体可通过分工、合作或辩论筛选候选因子；这些是概念框架，不等于具体代码实现。

### LLM Limitations in Financial Decisions

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec4-Intro to Agent(1).pptx，Slide 34--36）：** 大模型存在 hallucination、没有实时信息、难以精确计算和优化等问题，金融决策可结合 RAG、CoT、Agent 或外部计算工具缓解。

- **限制：** LLM 可能生成不真实内容，无法自动获得决策时点之后的信息，对精确数值计算、约束优化和个性化组合状态也不可靠；解释文本正确不代表金融预测正确。
- **使用边界：** LLM/agent 可辅助信息整理、事件与情绪分析、因子构思和决策解释，但最终信号仍需用可复现的数值计算、风险模型和样本外检验确认。

### Quant Agent and Multi-Agent Research Loop

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec5-Quant agents(1).pptx，Slide 1--7、26、98、106）：** 量化探索型 Agent 在长期任务中积累状态、基于反馈进化；未来 Quant Agents 将研究、决策、执行和风控连接起来。

- **角色分工：** 量化 agent 可分别承担研究假设、因子构造、模型分析、交易决策和风险控制，再由调度层汇总 Alpha、Beta、事件信息和风险预算。
- **反馈闭环：** specification 明确目标和约束，synthesis 生成候选因子/模型，implementation 将研究方案转化为可执行的因子或模型规格，validation 再用预测和交易指标筛选，analysis 根据结果更新下一轮研究方向；每轮结果成为下一轮 agent 状态的一部分。
- **多智能体协作：** 多个 agent 可以通过分工、辩论或互相批评提高候选方案的可解释性和稳健性，但最终评价仍应基于统一的样本外标准。

### Multi-Agent Factor Mining and Evaluation

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec5-Quant agents(1).pptx，Slide 65--74）：** 多智能体辩论框架通过结构化批评和迭代改进因子；因子开发流程包括 generation、validation、correction 和 evaluation。

- **因子开发流程：** 研究 agent 提出假设，factor agent 生成可解释表达式，evaluation agent 检查实现一致性、重复性、预测能力和复杂度，再把反馈传回下一轮 refinement。
- **多期标签：** 若用未来持有期 $\Delta$ 的收益作监督目标，可定义
  $$
  y_t^{(\Delta)}=\frac{P_{t+\Delta}}{P_t}-1,
  $$
  对多个 $\Delta$ 分别评价短、中、长期预测能力；标签必须只使用决策时点之后的收益。
- **评估指标：** predictive performance 可用 IC、RankIC、MSE、AUC；组合层面可用 annualized return、Information Ratio 和最大回撤。预测指标提升不等于扣除成本后的交易表现提升。

### LLM--MCTS Alpha Search

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec5-Quant agents(1).pptx，Slide 76--89）：** Alpha factor mining 可被表述为 reasoning and search problem；LLM 作为 generator 提出和改写公式，MCTS 作为 navigator 使用 UCT 引导搜索，Alpha Zoo 保存候选因子。

- **搜索目标：** 从金融字段和算子组成的表达式空间中寻找能预测未来收益的显式因子；相较黑箱神经表示，公式因子更易检查经济含义、复杂度和可解释性。
- **UCT 选择：** 对搜索树节点 $i$，典型上置信界为
  $$
  \operatorname{UCT}(i)=\overline{X}_i+c\sqrt{\frac{\ln N}{N_i}},
  $$
  其中 $\overline{X}_i$ 是节点 $i$ 的当前平均得分，$N$ 是父节点或当前搜索节点的访问次数，$N_i$ 是子节点 $i$ 的访问次数，$c>0$ 是探索常数。第一项利用当前平均评价，第二项鼓励探索访问较少的节点；MCTS 通过选择、扩展、模拟和回传迭代搜索。
- **搜索关系：** LLM 提供具有语义和金融知识的生成先验，MCTS 提供目标导向的树搜索；GP/RL 等方法在讲义中作为自动搜索的已有方法或比较基线，不能据此推断 AlphaHunter 另行训练了未展示的 RL 算法。
- **多维反馈与正则：** 候选评价不应只有 IC，还可同时考虑稳定性、多样性、turnover 和过拟合风险；因子表达式长度、参数数量、与因子库的结构/数值相似度及假设一致性都可作为约束或惩罚。

### Quant Agent Limitations and Live-Trading Gap

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec5-Quant agents(1).pptx，Slide 95、106）：** 因子挖掘离实盘较远，简化回测难以反映市场冲击、流动性变化和执行约束；因子研究与交易决策割裂，快速变化市场中历史因子会衰减。

- **评估缺口：** 仅基于日频 OHLCV 的历史回测可能遗漏盘口、冲击、融资、容量和成交约束；必须把预测有效性、风险暴露、成本后收益和执行可行性放在同一评估流程。
- **决策集成：** 实时新闻、公告和舆情可作为事件状态输入，研究/分析/交易/风控 agent 共同决定仓位；风险预算、限仓、止损和异常监控应与 Alpha 信号同时生效。
- **适应性：** 市场状态和事件分布变化会导致因子衰减；滚动样本外评估、因子去重和重新估计用于识别失效，不能把历史最优结果当作长期保证。

### Futures Basis, Term Structure and Roll Yield

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec6-CTA(1).pptx，Slide 3--8）：** 商品期货是交易所集中交易的标准化合约；基差定义为现货价格减期货价格；Contango/Backwardation 可分别用于描述期货相对现货的升贴水和远近月合约的期限结构。

- **基差：** 令现货价为 $S_t$、期货价为 $F_t$，则
  $$
  B_t=S_t-F_t,\qquad b_t=\frac{S_t-F_t}{F_t}.
  $$
- **Contango 与 backwardation：** 两种常用比较需区分。现货与期货比较时，$F_t>S_t$ 为期货升水（contango），$F_t<S_t$ 为期货贴水（backwardation）；期限结构比较时，对 $T_2>T_1$，$F_{t,T_2}>F_{t,T_1}$ 表示远月高于近月的 contango，$F_{t,T_2}<F_{t,T_1}$ 表示远月低于近月的 backwardation。按本课件的基差约定，$B_t>0$ 表示正基差、现货高于期货，通常对应贴水/backwardation；$B_t<0$ 表示负基差、现货低于期货，通常对应升水/contango。
- **到期收敛：** 交割临近时，期货价格通常向到期日现货价格收敛：
  $$
  F_{T^-,T}\longrightarrow S_T,\qquad B_{T^-}=S_T-F_{T^-,T}\longrightarrow0.
  $$
  收敛路径受利率、持有成本、便利收益、分红和交割约束影响。
- **主力与连续合约：** 主力合约（main contract）是某品种在特定时点成交量、持仓量等最活跃的到期月份；连续合约把不同时间段的主力合约依次串联起来。换月时必须明确价差、比例或收益率调整 convention；直接拼接新旧合约会把换月价差误当成真实收益，造成非经济价格跳跃。
- **期限结构：** 近月与远月价差可用于描述期限结构，并作为期限结构因子。
- **展期收益：** 持有合约并从近月换到远月时，因合约价格差异产生 roll yield。Contango 下多头通常卖出较便宜的近月、买入较贵的远月，展期收益为负，空头相反；backwardation 下多头通常卖高买低，展期收益为正，空头相反。将不同主力合约直接拼接会产生非经济价格跳空，应区分换月收益与价格序列调整。
- **期货对冲：** 现货未来买入者可买入期货锁定采购价格，未来卖出者可卖出期货锁定销售价格；对冲降低价格风险但仍有基差、展期、保证金和流动性风险。

### Futures Fundamental States

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec6-CTA(1).pptx，Slide 11--32）：** 期货基本面关注基差与期限结构、仓单、库存和供需；库存是表征商品供需的重要状态变量。

- **库存与库存消费比：** 供给大于需求时库存通常累积，供给小于需求时库存通常去化；库存消费比为
  $$
  \text{Inventory-to-Consumption}=\frac{\text{Inventory}}{\text{Consumption}}.
  $$
  低库存背景下继续去库、或高库存背景下继续累库，往往比单独观察库存绝对水平更有信息。
- **仓单：** warehouse receipt 是已入指定仓库、符合交易所质量/规格/数量标准并完成注册的可交割库存凭证；仓单不等于全部库存。仓单增加通常表示可交割供给更宽松，仓单减少可能表示近月交割资源趋紧。
- **基差方向：** $B_t>0$（$S_t>F_t$）表示期货贴水、通常对应 backwardation，可能反映现货供给紧张或 convenience yield；$B_t<0$（$S_t<F_t$）表示期货升水、通常对应 contango，可能反映供给充足或库存较高。基差、库存、仓单和期限结构共同反映供需与交割约束；升贴水方向仍需结合预期变化、持仓量、成交量和临近交割约束，不能单独作为交易规则。

### CTA Trend Following and Risk Parity

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec6-CTA(1).pptx，Slide 36--43）：** CTA 主流策略基于趋势跟踪，是时序策略；趋势跟踪“不预测，只跟随”，可用均线交叉产生双向交易信号；风险平价使每个资产对组合总风险的贡献相等。

- **趋势跟踪：** 短期均线上穿长期均线时做多，下穿时平仓并可反手做空；CTA 可在上涨和下跌趋势中交易，典型特征是低胜率、高盈亏比和潜在危机 alpha。
- **多资产与多周期：** 多品种覆盖降低单一市场状态和重复宏观暴露，多周期组合在灵敏度、滞后和交易成本之间折中；高相关品种同时重仓并不等于真正分散。
- **风险平价：** 设资产权重为 $w=(w_1,\ldots,w_n)^\mathsf{T}$，收益协方差矩阵满足 $\Sigma=\Sigma^\mathsf{T}\succeq0$，组合波动率为
  $$
  \sigma_p(w)=\sqrt{w^\mathsf{T}\Sigma w}>0.
  $$
  资产 $i$ 的边际风险贡献（marginal risk contribution, MRC）是组合波动率对权重的偏导；由 $\Sigma$ 对称性，
  $$
  \operatorname{MRC}_i=\frac{\partial\sigma_p}{\partial w_i}
  =\frac{(\Sigma w)_i}{\sigma_p}.
  $$
  总风险贡献（total risk contribution, TRC）为权重乘以边际风险贡献：
  $$
  \operatorname{TRC}_i=w_i\operatorname{MRC}_i
  =\frac{w_i(\Sigma w)_i}{\sigma_p}.
  $$
  因为 $\sigma_p(w)$ 是权重的一次齐次函数，Euler 分解给出
  $$
  \sum_{i=1}^n\operatorname{TRC}_i
  =\frac{w^\mathsf{T}\Sigma w}{\sigma_p}
  =\sigma_p.
  $$
  Risk parity 要求各资产的总风险贡献相等，即 $\operatorname{TRC}_1=\cdots=\operatorname{TRC}_n=\sigma_p/n$。按截图，权重可通过最小化 TRC 的两两差平方求得：
  $$
  w^*=\arg\min_w\sum_{i=1}^n\sum_{j=1}^n
  \left(\operatorname{TRC}_i(w)-\operatorname{TRC}_j(w)\right)^2
  $$
  subject to
  $$
  \sum_{i=1}^n w_i=1,\qquad 0\le w_i\le1\quad(i=1,\ldots,n).
  $$
  该目标对 TRC 向量是二次的，但代入 $\operatorname{TRC}_i(w)$ 后通常是依赖 $\Sigma$ 的非线性权重优化；上述条件要求 $\sigma_p(w)>0$，以使 MRC 和 TRC 有定义。

### CTA Drawdown and Dynamic De-Risking

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec6-CTA(1).pptx，Slide 41--43）：** 尖头反转无法完全消灭，只能通过更早减速、更少拥挤、更分散持仓和更动态降风险来钝化；高波动、相关性上升或跳变时应立即降低风险。

- **风险信号：** 短周期反转信号可用于提前退出；波动率、相关性和跳跃同时上升时减少杠杆或仓位；移动止盈、跟踪止损和分层止盈用于保护浮盈。
- **风险管理目标：** 趋势系统要同时控制单品种、板块、宏观因子和组合层面的暴露，避免把多品种表面分散误当成独立风险。
- **绩效解释：** 低胜率策略需要较高的平均盈亏比和严格的尾部风险控制；Sharpe、最大回撤、成本后收益和危机期间表现应联合评价。

### Futures Spread and Calendar Arbitrage

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec6-CTA(1).pptx，Slide 46--53）：** 配对交易在价差偏离时做空相对昂贵的一方、做多相对便宜的一方；跨期套利同时交易同一商品不同交割月份合约。

- **价差规则：** 令 $spread_t=A_t-B_t$，以历史均值 $\mu$ 和标准差 $\sigma$ 为基准时，可用
  $$
  spread_t>\mu+2\sigma\Rightarrow\text{卖出价差},\qquad
  spread_t<\mu-2\sigma\Rightarrow\text{买入价差},
  $$
  价差回到 $\mu$ 附近平仓。该规则依赖价差平稳和均值回复假设。
- **协整检验：** 若两个 $I(1)$ 价格序列存在使线性组合为 $I(0)$ 的系数，则可构造平稳 spread；Engle--Granger 方法先 OLS 回归再对残差做 ADF 检验，Johansen 检验可处理多个变量。
- **风险：** 相关关系或交割逻辑可能在极端行情中失效，价差不回归且相关性可能同步上升；杠杆、保证金、流动性和交割约束会放大损失。

### Limit Order Book and Order Imbalance

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-1(1).pptx，Slide 3--5）：** Bid--ask spread 是 ask 1 price 减 bid 1 price；订单不平衡衡量特定时刻买方和卖方力量的差异。

- **盘口量：** 令 best bid 为 $b_1$、best ask 为 $a_1$，则
  $$
  \operatorname{Spread}=a_1-b_1,\qquad
  \operatorname{Mid}=\frac{a_1+b_1}{2}.
  $$
  spread 越小通常表示即时交易成本越低；depth 和 queue position 描述可成交数量及排队位置。
- **订单类型：** limit order 指定价格并承担不成交风险，market order 追求立即成交但承担 spread 和 price impact；maker 提供流动性，taker 消耗流动性。
- **做市风险边界：** 流动性提供者承担库存风险和逆向选择风险；当波动率或单边订单流上升时，可能扩大报价或减少显示深度。盘口稀疏、显示深度很小时，order-imbalance 信号也更容易失真或减弱。
- **多档不平衡：** 对 $k$ 个价位及权重 $w_i$，可定义
  $$
  OI_k=\frac{\sum_{i=1}^{k}w_iV_i^{B}-\sum_{i=1}^{k}w_iV_i^{A}}{\sum_{i=1}^{k}w_iV_i^{B}+\sum_{i=1}^{k}w_iV_i^{A}},
  $$
  其中 $V_i^B,V_i^A$ 是 bid/ask 挂单量；权重可随档位递减。

### Lee--Ready Trade Direction Classification

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-1(1).pptx，Slide 24--26）：** Lee--Ready 方法根据成交价与盘口报价及 tick test 推断主动买卖方向。

- **报价规则：** 成交价在或高于 ask 时标为 buyer-initiated，在或低于 bid 时标为 seller-initiated。
- **Tick test：** 成交价位于 bid--ask 之间时，与上一笔成交价比较；上涨标为买方主动，下跌标为卖方主动，价格不变则沿用上一笔方向。若缺少可用报价且无法完成 tick test，方向标记为 undefined。
- **适用边界：** Lee--Ready 适合用 level-1 报价和成交数据进行方向推断；level-2 数据若直接提供订单方向信息，可减少这种推断误差。该方法是分类规则，不等于真实交易者身份的确定观测。

### Liquidity and Price Impact Models

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-1(1).pptx，Slide 7--8、18--21）：** 流动性约束表示市场无法在不显著改变价格的情况下吸收大量交易；Kyle's Lambda、Amihud Illiquidity 和 square-root impact law 用于刻画价格冲击。

- **Kyle's lambda：** 局部线性冲击可写为
  $$
  \Delta p_t=\lambda u_t+\epsilon_t,
  $$
  其中 $u_t$ 是带符号的订单量；这里的 $u_t$ 与 Roll model 中仅表示买卖方向的 $q_t\in\{-1,+1\}$ 不同。$\lambda$ 越大，单位订单量引起的价格变化越大，市场越不流动。Kyle 的 $\lambda$ 近似描述局部或瞬时线性冲击；平方根定律描述执行区间内母单的聚合冲击。
- **Amihud illiquidity：** 用单位成交金额带来的绝对收益衡量非流动性，常见形式为
  $$
  \operatorname{ILLIQ}=\frac{1}{T}\sum_{t=1}^{T}\frac{|r_t|}{\operatorname{DollarVolume}_t}.
  $$
- **平方根冲击定律：** 母单数量 $Q$ 在时段 $T$ 内执行、该时段成交量为 $V_T$、波动率为 $\sigma_T$ 时，经验冲击的一般形式为
  $$
  I(Q,T)\approx Y\sigma_T\left(\frac{Q}{V_T}\right)^\alpha,
  \qquad \alpha\approx0.5,
  $$
  课件给出的经验指数范围约为 $0.4$--$0.7$；取 $\alpha=1/2$ 得常用的平方根形式
  $$
  I(Q,T)\approx Y\sigma_T\sqrt{\frac{Q}{V_T}},
  $$
  其中 $I(Q,T)$ 为冲击幅度，$Q$ 为母单数量，$T$ 为执行持续时间，$V_T$ 为同一时段市场成交量，$\sigma_T$ 为该时段波动率，$Y$ 为无量纲比例常数。冲击随参与率 $Q/V_T$ 呈次线性增长。

### Roll Model and Bid--Ask Bounce

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-1(1).pptx，Slide 14--16）：** Roll model 建立成交价格序列与买卖价差的关系，在缺少订单簿时可用成交价自相关估计 spread。

- **模型：** 成交价写为
  $$
  p_t=m_t+cq_t,\qquad q_t\in\{-1,+1\},\qquad c=\frac{\operatorname{Spread}}{2},
  $$
  其中 $m_t$ 是有效中间价，$q_t$ 表示主动买卖方向。
- **估计：** 假设有效中间价为随机游走 $m_t=m_{t-1}+\eta_t$，其中 midpoint innovations $\eta_t$ 独立同分布、均值为零且与交易方向独立；$q_t$ 独立同分布且
  $$
  E[q_t]=0,\qquad E[q_tq_{t-1}]=0,
  $$
  即买卖方向等概率。在此条件下
  $$
  \Delta p_t=\Delta m_t+c(q_t-q_{t-1}),
  $$
  相邻价格变化受 bid--ask bounce 影响，满足
  $$
  \operatorname{Cov}(\Delta p_t,\Delta p_{t-1})=-c^2.
  $$
  令带帽的一阶样本协方差为
  $$
  \widehat{\gamma}_1=\widehat{\operatorname{Cov}}(\Delta p_t,\Delta p_{t-1})<0,
  $$
  则 spread 的 Roll 估计为
  $$
  \widehat{s}=2\sqrt{-\widehat{\gamma}_1},
  \qquad s=\operatorname{Spread}.
  $$
- **限制：** order-flow clustering 或知情交易会使交易方向不再满足上述独立同分布假设，此时该 Roll 估计不能直接使用。

### VPIN and Order-Flow Toxicity

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-1(1).pptx，Slide 23--26）：** VPIN（Volume-Synchronized Probability of Informed Trading）按固定成交量划分区间，用买卖成交量差异衡量 order toxicity。

- **固定成交量分桶：** 将交易序列划分为 $B$ 个等成交量桶，每桶总量为 $V$，记第 $i$ 桶主动买量和主动卖量为 $V_i^B,V_i^S$。
- **VPIN：** 常见形式为
  $$
  \operatorname{VPIN}=\frac{1}{B}\sum_{i=1}^{B}\frac{|V_i^B-V_i^S|}{V}.
  $$
  VPIN 越高表示买卖量越不平衡，订单流毒性和潜在知情交易压力越高。
- **市场含义：** 高毒性订单流会侵蚀做市和套利收益，使流动性提供者扩大 spread、减少报价或暂停做市，也可能加速私有信息进入价格。

### Trading Order Flow Features and Execution Risk

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-1(1).pptx，Slide 28--40）：** 订单流通过主动买卖量判断供需变化；Delta、累计 Delta 和 VOI 可用于构造微观结构特征。

- **订单流 Delta：** 单根 bar 的
  $$
  \Delta_t=V_t^{\mathrm{buy}}-V_t^{\mathrm{sell}},
  $$
  累计 Delta 为多个时段 Delta 的和，Delta/Volume 用于比较净主动成交与总成交规模。
- **VOI：** 多档盘口的 volume order imbalance 可写为
  $$
  VOI_k=\sum_{i=1}^{k}V_i^B-\sum_{i=1}^{k}V_i^A,
  $$
  或用挂单变化 $\Delta V_i^B-\Delta V_i^A$ 构造动态版本；正负号分别表示买卖盘相对压力。
- **执行风险：** 订单流、spread、depth 和 price impact 共同决定成交成本；流动性突然收缩会使 spread 扩大、冲击上升、订单难以成交，回测必须区分决策价、成交价和实际滑点。

### Propagator Model and Transient Impact

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-2.pptx，Slide 9--16）：** 若每笔 market order 的冲击永久存在且只依赖最近订单，订单方向的持久性会导致可预测的收益自相关；propagator model 让冲击随时间衰减。

- **动态冲击：** 令 $\epsilon_n\in\{-1,+1\}$ 为订单方向，$G(\ell)$ 为经过 $\ell$ 笔交易后的冲击核，可写为
  $$
  m_t=m_0+\sum_{n<t}G(t-n)\epsilon_n+\xi_t,
  $$
  其中 $m_t$ 是中间价，$\xi_t$ 是噪声。永久冲击对应 $G(\ell)$ 为常数，衰减冲击对应 $G(\ell)$ 随 $\ell$ 减小。
- **效率条件：** 订单方向可存在长记忆，但价格收益仍应接近扩散过程；若订单方向相关性 $C(\ell)\propto\ell^{-\gamma}$、冲击核 $G(\ell)\propto\ell^{-\beta}$，讲义给出的平衡关系为
  $$
  \beta=\frac{1-\gamma}{2}.
  $$
  冲击衰减抵消订单流持久性，从而避免由订单方向直接产生可预测超额收益。

### Queue Dynamics and LOB Models

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-2.pptx，Slide 18--25）：** Single-Queue Dynamics 用排队论建模 bid/ask 队列；限价单、market order 和撤单可假设为独立 Poisson 过程；The Santa Fe Model 扩展到多档 LOB。

- **Santa Fe 模型扩展：** The Santa Fe Model 将单队列扩展为具有多个 bid/ask 价格层级的 LOB，显式考虑 tick size；不同队列上的限价单、market order 和撤单事件可用跨队列的 Poisson 到达过程作概念建模。
- **单队列状态：** 令 $V_t$ 为队列订单量，限价单到达率、market order 到达率和撤单率分别为 $\lambda,\mu,\nu$；若订单单位大小为 1，则队列由到达增加、成交或撤单减少。
- **平稳性：** 在最简单的常数速率模型中，若限价单到达率大于离开率，即 $\lambda>\mu+\nu$，不存在平稳队列分布；可行的平稳状态通常要求 $\lambda\le\mu+\nu$，边界和补充机制需另行设定。
- **模型边界：** 真实 LOB 中速率随市场状态变化，订单到达存在时间聚集，bid/ask 队列相互影响，挂单、成交和撤单也并非独立；简单 Poisson 队列适合展示建模思路，不等于完整市场模拟。

### LOB Impact and Volatility Signatures

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-2.pptx，Slide 23--34）：** LOB 具有高维价格层级和队列量状态；gap-to-spread 影响大市价单冲击，volatility signature plot 用不同采样滞后观察价格波动行为。

- **Gap-to-spread：** best quote 与次优价位之间的 gap 决定市价单穿透盘口后的额外冲击；spread 大或 gap 大时，成交量相同的 market order 可能产生更大的 price impact。
- **波动率签名：** 对滞后 $\ell$，可用
  $$
  D(\ell)=\operatorname{Var}\!\left(p_{t+\ell}-p_t\right)
  $$
  或相应的单位时间归一化量比较采样频率。高频微观结构噪声、均值回复和价格跳动会使短滞后与长期随机游走的波动特征不同。
- **建模含义：** 采样频率、tick size、spread、队列到达和撤单率都会改变估计波动率；不能把某一采样频率的波动率直接当作真实连续时间波动率。

### High-Frequency Order-Flow Factors

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 7-Microstructure-2.pptx，Slide 36--43）：** 高频因子可由 metaorder 的净方向、订单不平衡和成交不平衡构造，并用未来收益相关性评价。

- **挂单不平衡：** 令窗口内买卖挂单量为 $B_t,A_t$，可定义
  $$
  OI_t=\frac{B_t-A_t}{B_t+A_t}.
  $$
  成交不平衡可将 $B_t,A_t$ 换为主动买成交量和主动卖成交量；分母使用订单总量或成交总量会得到不同的标准化因子。
- **Metaorder 特征：** 将固定时间窗口内的净买卖量、订单总量或成交量视为带方向的 metaorder；未来窗口成交量 $V_T$ 和波动率 $\sigma_T$ 只能作为事后冲击分析或归一化量，实时因子必须使用决策时点可获得的历史回看估计，不能把未来实现值作为输入以免 look-ahead leakage。应明确回看窗口、预测窗口和因子符号。
- **评价：** 用 IC/RankIC 或未来收益相关性检验因子，并与不同采样粒度、不同分母、挂单/成交定义比较；预测相关性不自动等于可交易收益，还需计入 spread、impact、turnover 和容量。

### Option Payoffs, Intrinsic Value and Time Value

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec8-Option(1).pptx，Slide 7--17）：** 期权赋予 holder 在未来按 strike price 买入或卖出标的的权利而非义务；call 的 payoff 是买入权，put 的 payoff 是卖出权。

- **到期收益与利润：** European call 和 put 的到期 payoff 分别为
  $$
  C_T=(S_T-K)^+,\qquad P_T=(K-S_T)^+,
  $$
  long position 的利润为 payoff 减 premium，short position 的利润为 premium 减 payoff。
- **内在价值：** 当前立即行权的价值为
  $$
  I_C=(S-K)^+,\qquad I_P=(K-S)^+.
  $$
  期权价格等于内在价值与时间价值之和，时间价值为 option price 减 intrinsic value；到期临近时，在其他条件不变下时间价值衰减。
- **ITM/OTM：** call 在 $S>K$ 时为 ITM，put 在 $S<K$ 时为 ITM；反向情形为 OTM。深度 OTM 的权利金可能较低，但卖方承担尾部损失，买方也承担时间价值归零风险。

### Binomial Replication and Risk-Neutral Pricing

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec8-Option(1).pptx，Slide 19--21）：** 期权价格由无套利复制原则决定；用股票和现金组合复制上涨/下跌两个状态的期权收益，复制组合成本必须等于期权价格。

- **单期模型与对冲组合：** 在 $t=0$ 无分红股票价格为 $S_0$，到期 $T$ 只有 $S_u>S_d$ 两个状态，期权价值分别为 $V_u,V_d$。假设可按同一确定连续复利利率 $r$ 借贷、允许卖空且无交易成本。持有一份期权并卖空 $\Delta$ 股股票，构造
  $$
  \Pi_0=V_0-\Delta S_0,\qquad
  \Pi_u=V_u-\Delta S_u,\qquad
  \Pi_d=V_d-\Delta S_d.
  $$
  令两状态下的组合价值相同，使 $\Pi$ 成为到期支付确定的无风险债券：
  $$
  \Pi_u=\Pi_d
  \quad\Longrightarrow\quad
  \boxed{\Delta=\frac{V_u-V_d}{S_u-S_d}}.
  $$
  共同的到期现金支付为
  $$
  B_T=\Pi_u=\Pi_d
  =\frac{S_uV_d-S_dV_u}{S_u-S_d}.
  $$
- **无套利定价与复制：** 无风险组合的当前价值等于其到期支付的贴现值，因此
  $$
  V_0-\Delta S_0=e^{-rT}B_T,
  $$
  从而
  $$
  \boxed{V_0=\Delta S_0+e^{-rT}B_T}.
  $$
  这也可解释为用 $\Delta$ 股股票和初始价值为 $e^{-rT}B_T$ 的债券复制期权：两种终端状态的组合支付分别等于 $V_u,V_d$，所以复制组合的成本就是期权价格。若初始节点为一般时刻 $t$，将 $T$ 替换为 $T-t$，并将 $S_0,V_0$ 换为 $S_t,V_t$。
- **风险中性概率：** 为避免与连续股息率记号混淆，令 $p^*$ 表示风险中性上涨概率，使股票的贴现价格满足无套利关系
  $$
  S_0=e^{-rT}\bigl(p^*S_u+(1-p^*)S_d\bigr),\qquad
  p^*=\frac{e^{rT}S_0-S_d}{S_u-S_d}.
  $$
  将该关系代入复制价格可得
  $$
  \boxed{V_0=e^{-rT}\bigl(p^*V_u+(1-p^*)V_d\bigr)}.
  $$
  若 $S_u=uS_0$、$S_d=dS_0$ 且 $R=e^{rT}$，则 $p^*=(R-d)/(u-d)$。通常的严格无套利条件为 $d<R<u$（等价于 $S_d<e^{rT}S_0<S_u$），此时 $0<p^*<1$；$p^*$ 是无套利定价权重，不是现实世界概率或收益预测概率。多期二叉树在每个节点重复上述复制并重新计算节点 $\Delta$。
- **与 BSM 对冲统一：** 二叉树中的 $\Delta=(V_u-V_d)/(S_u-S_d)$ 是期权价值关于股票价格的有限差分；连续时间 BSM 中取 $\Delta=V_S$，用连续再平衡的 $\Pi=V-\Delta S$ 消除扩散风险并按无风险利率增长，得到前述 BSM PDE。因此，二叉树复制是 BSM delta-neutral 定价逻辑的有限状态版本。

### GBM, BSM PDE and Closed-Form Pricing

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec8-Option(1).pptx，Slide 22--31）：** Geometric Brownian Motion 用 SDE 描述标的价格；Black--Scholes--Merton 假设连续、无摩擦、波动恒定和无套利市场，并通过 delta hedge 得到 PDE。

- **GBM：**
  $$
  dS_t=\mu S_t\,dt+\sigma S_t\,dW_t,\qquad
  S_t=S_0\exp\!\left((\mu-\tfrac12\sigma^2)t+\sigma W_t\right).
  $$
  $\mu$ 是 physical drift，$\sigma$ 是常数波动率；Itô 修正项 $-\sigma^2/2$ 使 $S_t$ 保持 lognormal 形式。
- **BSM 基准假设：** 下述 PDE 和闭式公式对应 European exercise、无分红标的、常数无风险利率和波动率、连续交易、无交易摩擦、可无限细分头寸、允许借贷和卖空以及无套利市场；美式行权、分红或随机利率/波动率会改变公式或边界条件。
- **BSM PDE：** 对期权价值 $V(S,t)$ 构造 $\Delta$ 对冲组合并令无风险组合按 $r$ 增长，得到
  $$
  V_t+\frac12\sigma^2S^2V_{SS}+rSV_S-rV=0,
  $$
  欧式 call 的终端条件为 $V(S,T)=(S-K)^+$，put 的终端条件为 $V(S,T)=(K-S)^+$。
- **闭式价格：** 无分红欧式期权为
  $$
  C=S_0N(d_1)-Ke^{-rT}N(d_2),\qquad
  P=Ke^{-rT}N(-d_2)-S_0N(-d_1),
  $$
  $$
  d_1=\frac{\ln(S_0/K)+(r+\tfrac12\sigma^2)T}{\sigma\sqrt{T}},\qquad
  d_2=d_1-\sigma\sqrt{T}.
  $$
  其中 $N$ 是标准正态 CDF；风险中性定价把 physical drift $\mu$ 替换为 $r$。

### Implied Volatility Smile and Surface

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec8-Option(1).pptx，Slide 32--35）：** Implied Volatility 是将市场期权价格代入 Black--Scholes 公式反解得到的波动率；若 Black--Scholes 的恒定波动率假设完全成立，不同行权价反推的 IV 应相同。

- **隐含波动率：** 给定市场价格 $V_{\mathrm{mkt}}$，$\sigma_{\mathrm{imp}}$ 满足
  $$
  V_{\mathrm{BS}}(S_0,K,T,r,\sigma_{\mathrm{imp}})=V_{\mathrm{mkt}}.
  $$
  它是模型参数的市场反解，不等于 physical volatility，也不等于直接观测到的未来波动率。
- **Smile/skew：** IV 随 strike 或 moneyness 变化形成 volatility smile/skew，反映收益厚尾、偏度、跳跃、供需和风险溢价；股票/股指期权常见低行权价一侧 IV 较高的 skew。
- **Volatility surface：** 以 strike 或 moneyness、到期时间和 IV 为三个维度；短期限对事件冲击更敏感，期限结构可呈 contango 或短端飙升的 backwardation。Smile/surface 表明常数波动率 BSM 是基准模型而非完整现实描述。

### Option Strategies, Greeks and Dynamic Hedging

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec8-Option(1).pptx，Slide 37--50）：** 期权组合可按趋势、低波盘整、高波突破和多波动率目标分类；动态对冲通过调整期货或标的仓位，使组合保持目标 Delta。

- **Greeks：** 对期权价值 $V$，常用敏感度为
  $$
  \Delta=V_S,\qquad \Gamma=V_{SS},\qquad
  \mathrm{Vega}=V_\sigma,\qquad \Theta=V_t,\qquad \rho=V_r.
  $$
  Delta 描述标的价格敏感度，Gamma 描述 Delta 的变化速度，Vega 描述波动率敏感度，Theta 描述时间变化带来的价值变化。这里 $\Theta=V_t$ 是 PDE 中对日历时间 $t$ 的偏导；实践中常把 theta 报告为剩余期限减少一天时的价值变化，符号可能相反，必须明确时间方向和 convention。
- **典型组合：** bull call spread 为买入低 strike call、卖出高 strike call，风险和收益均有限；covered call 为持有现货并卖出 call，以放弃部分上行换取 premium；collar 为持有现货、买入 put、卖出 call，以限制下行和上行。
- **波动率组合：** short strangle/short spread 通常正 Theta、负 Gamma、负 Vega，收取时间价值但承担尾部风险；long straddle/long strangle 通常负 Theta、正 Gamma、正 Vega，要求实际波动足以覆盖时间损耗。
- **Gamma scalping：** 以 long straddle 等组合建立近似 Delta-neutral 头寸，随标的变化重新平衡 Delta；正 Gamma 可在上涨减仓、下跌补仓的动态过程中获利，但需要 realized volatility 和再平衡收益覆盖 Theta、spread 与交易成本。
- **动态对冲：** 根据 $\Delta_t$ 调整标的或期货头寸，使组合对一阶价格变化近似中性；离散调仓、跳跃、参数误差、交易成本和流动性会造成实际 hedge error。

### Return Distribution and Higher Moments

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 8-FinancialML-moment-info-stat.pptx，Slide 3--7、22--26）：** 矩提供收益率分布的简洁描述；均值和方差刻画中心与离散程度，偏度和峰度捕捉正态分布之外的不对称性与尾部风险。

- **前四阶矩：** 对收益 $R$、均值 $\mu=\mathbb{E}[R]$ 和标准差 $\sigma$，方差、偏度和超额峰度可写为
  $$
  \sigma^2=\mathbb{E}[(R-\mu)^2],\qquad
  \operatorname{Skew}(R)=\frac{\mathbb{E}[(R-\mu)^3]}{\sigma^3},
  $$
  $$
  \operatorname{ExKurt}(R)=\frac{\mathbb{E}[(R-\mu)^4]}{\sigma^4}-3.
  $$
  正偏度表示右尾更长；高峰度表示极端观测相对正态分布更常见。
- **金融含义：** i.i.d. Gaussian 假设只由均值和方差刻画，无法解释金融收益的 fat tails、leptokurtosis 和 volatility clustering；ARCH/GARCH 等模型用于描述条件波动率变化。
- **协方差与相关：** 对 $X,Y$，
  $$
  \operatorname{Cov}(X,Y)=\mathbb{E}[(X-\mu_X)(Y-\mu_Y)],\qquad
  \rho_{XY}=\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}.
  $$
  相关性决定分散化效果，但相关系数不等于因果关系，且危机期间相关性可能上升。

### Utility Expansion and Partial Moments

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 8-FinancialML-moment-info-stat.pptx，Slide 13--16、22、28--31）：** 期望效用理论用效用函数刻画风险偏好；下偏矩只关注目标以下的损失，上偏矩关注目标以上的潜在收益。

- **期望效用：** 决策目标为最大化 $\mathbb{E}[u(R)]$；风险厌恶、风险中性和风险偏好分别对应 $u''<0$、$u''=0$ 和 $u''>0$。围绕均值的 Taylor 展开可写成
  $$
  \mathbb{E}[u(R)]\approx u(\mu)+\frac{u''(\mu)}{2}\mu_2+\frac{u'''(\mu)}{6}\mu_3+\frac{u''''(\mu)}{24}\mu_4,
  $$
  其中 $\mu_k=\mathbb{E}[(R-\mu)^k]$；二阶项体现风险厌恶，三阶项体现对偏度的偏好，四阶项体现对尾部厚度的惩罚。
- **下偏矩：** 给定目标收益 $\tau$，$n$ 阶 lower partial moment 为
  $$
  LPM_n(\tau)=\mathbb{E}\!\left[(\max(\tau-R,0))^n\right].
  $$
  $LPM_0=P(R<\tau)$ 是 shortfall probability；$LPM_1$ 是低于目标时损失幅度的无条件、概率加权期望。若 $P(R<\tau)>0$，条件下行损失均值应写为 $LPM_1/P(R<\tau)$；$LPM_2$ 对应 downside variance/semivariance。
- **上偏矩：** upper partial moment 为
  $$
  UPM_n(\tau)=\mathbb{E}\!\left[(\max(R-\tau,0))^n\right],
  $$
  可用于刻画胜率、目标以上的平均超额收益和上行尾部潜力。

### Systematic and Idiosyncratic Risk

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 8-FinancialML-moment-info-stat.pptx，Slide 33--41）：** 系统性风险由市场整体波动引起，特质风险由公司或资产自身因素引起；经典理论认为足够分散可消除特质风险，但特质波动率与未来收益之间存在经验之谜。

- **因子分解：** 单因子形式可写为
  $$
  r_i=\beta_iR_m+\epsilon_i,\qquad
  \operatorname{Var}(\epsilon_i)=\sigma_{\epsilon,i}^2.
  $$
  $R_m$ 的风险属于系统性风险，$\epsilon_i$ 是相对于所选因子模型的特质成分。
- **分散化：** 若等权组合有 $N$ 个资产且 $\epsilon_i$ 独立同方差，则特质部分方差为
  $$
  \operatorname{Var}\!\left(\frac{1}{N}\sum_{i=1}^{N}\epsilon_i\right)=\frac{\sigma_\epsilon^2}{N}\to0.
  $$
  相关特质冲击、流动性约束和集中暴露会使实际消除速度低于该理想结果。
- **特质波动率之谜：** 高 idiosyncratic volatility 资产在经验上可能对应较低未来平均收益；卖空限制和投资者对彩票型收益的偏好会削弱高估资产的套利修正。

### Entropy and Lempel--Ziv Complexity

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 8-FinancialML-moment-info-stat.pptx，Slide 43--50）：** 熵衡量不确定性，Lempel--Ziv 通过重复模式和压缩效率衡量序列结构复杂度；金融连续数据需先离散化。

- **Shannon entropy：** 离散分布 $P=(p_1,\ldots,p_m)$ 的熵为
  $$
  H(P)=-\sum_{i=1}^{m}p_i\log p_i.
  $$
  概率越均匀，不确定性越高；高概率集中时熵较低。平均无损编码长度受熵下界约束。
- **Lempel--Ziv：** LZ 通过发现序列重复子串进行无损压缩；重复结构明显时压缩效率高、复杂度低，接近随机时重复少、复杂度高。连续价格或收益需通过 binary、quantile 或 sigma encoding 等方式离散化后再计算。
- **区别：** Shannon entropy 依赖概率分布估计，LZ complexity 直接利用序列结构；复杂度衡量可预测结构，不等于波动率大小。

### Hurst Exponent and Time-Series Memory

**课程讲义原文（05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec 8-FinancialML-moment-info-stat.pptx，Slide 57--58）：** Hurst exponent measures long-term memory of a time series；$H>0.5$ 表示持久性，$H<0.5$ 表示反持久性，$H=0.5$ 接近随机游走。

- **解释：** $H>0.5$ 时上涨后更可能延续，支持趋势跟踪；$H<0.5$ 时上涨后更可能反转，支持均值回复；$H=0.5$ 对应布朗运动式无长期记忆。
- **几何关系：** Hurst 指数与分形维数满足
  $$
  D=2-H,\qquad 1<D<2.
  $$
  Hurst 估计受窗口、非平稳性和结构变化影响，不能单独作为交易信号或因果结论。

### Automated Factor Mining: AutoAlpha and OpenFE

**课程讲义原文（`05_quantitative_finance/materials/course_Quantitative Finance (Jian Li)/Lec3-FinancialML-1(2).pdf`，第 41--48 页）：** AutoAlpha 使用层级式遗传搜索进行因子挖掘；OpenFE 使用 expand-and-reduce 框架和 feature boosting 进行自动化特征工程。

- **AutoAlpha：** 从有效子公式出发构造候选基因池，按层级进行筛选、交叉演化和质量多样性搜索，以减少普通遗传算法反复落入相似局部最优；候选表达式还需保持量纲一致。
- **OpenFE：** 先生成一元/二元候选特征并计算基础预测，再用加入新特征后的损失下降衡量增量价值；逐步删去单因子贡献较小的候选，评估剩余特征的交互作用，最后选择重要性最高的特征。
- **适用边界：** 自动搜索提高特征发现效率，但仍需时间切分、样本外验证、风险约束和交易成本评估，不能把训练损失改善直接当作可交易收益。
