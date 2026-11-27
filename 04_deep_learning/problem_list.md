# Deep Learning Problem List

## Source Scope

本文件按反向传播、优化与正则化、CNN、RNN、Attention/Transformer、GNN、生成模型、扩散模型的顺序整理题目。

主要来源：`ENT26-AI1`–`ENT26-AI4`、`PER20S-MLI2/3`、`PER22F-8/9/15/16`、`PER23S-DL1` 中明确回忆的内容、`AI22F-3/5`、`AI24F-3.1` 和 `DL24F-1`–`DL24F-7`。来自 AI/ML/CV 等来源的题目仅在其内容对应 Deep Learning 范围时收录。

<!-- 按主题和来源顺序整理题目。每道题使用 AGENTS.md 规定的四段格式。 -->

## [PER20S-MLI2]

### Problem

2. (8 pts) Describe GAN (the high level idea, the objective, and the training algorithm).

### Solution

GAN 由两个 neural networks 组成：generator $G_\theta(z)$ 从简单 latent prior $z\sim p_z$ 生成 fake sample，discriminator $D_\phi(x)\in(0,1)$ 估计输入来自 real data 的 probability。Discriminator 希望 real sample 的 output 接近 $1$、generated sample 的 output 接近 $0$；generator 则试图让 $G_\theta(z)$ 被 discriminator 判为 real，从而使生成分布接近 $p_{data}$。

经典 minimax objective 是

$$
\min_\theta\max_\phi\;V(D_\phi,G_\theta)
=\mathbb E_{x\sim p_{data}}[\log D_\phi(x)]
+\mathbb E_{z\sim p_z}[\log(1-D_\phi(G_\theta(z)))].
$$

实际训练采用 alternating minibatch updates：

1. 从 $p_{data}$ sample real examples $x$，从 $p_z$ sample latent variables $z$，生成 fake examples $G_\theta(z)$。固定 $\theta$，通过 gradient ascent 最大化 discriminator objective；等价地，使用 binary cross-entropy，把 real labels 设为 $1$、fake labels 设为 $0$，更新 $\phi$。
2. 固定 discriminator parameters $\phi$，更新 generator parameters $\theta$，使 fake samples 被判为 real。实践中常用 non-saturating generator loss

$$
L_G(\theta)=-\mathbb E_{z\sim p_z}\log D_\phi(G_\theta(z)),
$$

而不是直接最小化 minimax 中的 $\mathbb E_z\log(1-D_\phi(G_\theta(z)))$。两者的 desired equilibrium 相同，但当 discriminator 初期很强时，non-saturating loss 通常提供更强的 generator gradient。交替重复上述 updates，直到训练停止或达到所需收敛状态。

每次 discriminator update 需要对 real 和 fake minibatches 各做一次 forward/backward（通常合并在同一个 loss 中）；generator update 需要经过 $G$ 和 discriminator 的 forward/backward，具体成本乘以每轮 alternating updates 的次数。实践中不能把 discriminator 先永久训练到 complete convergence 后才训练 generator；若 discriminator 完全饱和，原始 minimax generator loss 的 gradient 可能很小，因此可限制 discriminator steps，或采用 non-saturating、Wasserstein 等改进。

标准 GAN 是 **implicit generative model**：它定义了 sampling procedure，可以生成 $G_\theta(z)$，但通常没有一个对任意 data point 都 exactly tractable/evaluable 的 explicit likelihood $p_\theta(x)$，所以不能把上述 objective 解释为直接最大化 data likelihood。

## [PER20S-MLI3]

### Problem

3. (8 pts) Describe the attention mechanism. Show an application in a sequence to sequence problem (such as translation).

### Solution

Attention 的核心是：用 query 与每个 key 计算 similarity score，把 scores 经 softmax 变成 normalized weights，再对 values 做 weighted sum。对 decoder time step $t$ 和 encoder position $j$，使用 scaled dot-product attention：

$$
s_{tj}=\frac{q_t^\top k_j}{\sqrt{d_k}},
\qquad
\alpha_{tj}=\frac{\exp(s_{tj})}
{\displaystyle\sum_{r=1}^{S}\exp(s_{tr})},
$$

并得到 context vector

$$
c_t=\sum_{j=1}^{S}\alpha_{tj}v_j.
$$

缩放因子 $\sqrt{d_k}$ 用来控制 key dimension 较大时点积 score 的 variance，避免 softmax 过度 saturation；padding 或 causal 等 invalid positions 可在 softmax 前把对应 score mask 为 $-\infty$。Attention 是对 keys/values 的 soft selection，不是 hard argmax。

在 **self-attention** 中，Q/K/V 通常都来自同一 sequence；在 encoder--decoder **cross-attention** 中，query 来自 decoder，key/value 来自 encoder。下面给出 translation application。

令 encoder 把 source sentence $x$ 编码成 hidden states

$$
h_1,\ldots,h_S.
$$

在 decoder 的第 $t$ 步，previous decoder state 为 $s_{t-1}$，可以构造

$$
q_t=W_Qs_{t-1},qquad
k_j=W_Kh_j,qquad
v_j=W_Vh_j.
$$

把这些 Q/K/V 代入上面的 score、softmax 和 weighted-sum equations 得到 $c_t$，再结合 decoder state 与 context 预测下一个 target token：

$$
p_\theta(y_t\mid y_{<t},x)=
\operatorname{softmax}\bigl(W_o[s_{t-1};c_t]+b_o\bigr).
$$

训练时采用 **teacher forcing**：在预测 $y_t$ 时输入真实的 previous target tokens，并最小化 token-level cross-entropy

$$
\mathcal L(\theta)=-\sum_{t=1}^{T}
\log p_\theta(y_t\mid y_{<t},x).
$$

推理时从 `<BOS>` 开始，逐步把模型生成的 token feed back 给 decoder，直到 `<EOS>`；可以使用 greedy decoding、sampling 或 beam search。不能在 test-time 持续喂入真实目标句，否则会把 teacher forcing 与实际 autoregressive generation 混淆。

若 source length 为 $S$、target length 为 $T$，key dimension 为 $d_k$，且 $d_v=O(d_k)$，一次 cross-attention 的 score computation 与 value aggregation 主要需要

$$
O(TS d_k)
$$

的 arithmetic，attention matrix 的存储为 $O(TS)$；这还不包括 Q/K/V projections、decoder feed-forward 和 encoder 的成本。

## [PER22F-8]

### Problem

Problem 8. True-or-False (18pt).

> Source note: Pages 5--6 of `99_shared/PER_exams/PER_2022Fall.pdf` confirm all 18 statements below.

Please answer the following questions with T or F. If you correctly answer one question, you can get 1pt; if you make a wrong answer, you lose 1pt. Leave the answer blank if you are unsure.

1. Deep learning is a sub-field of machine learning, whose core idea is to use neural networks to learning representations directly from data.
2. VAE uses the re-parameterization trick for parameter learning instead of policy gradient. This is because policy gradient is biased when learning parameters of continuous distributions, e.g., Gaussian.
3. We can project varying-length sequences into a fixed-size vector using an LSTM.
4. Auto-regressive language model can be viewed as a special flow model since it has tractable likelihood.
5. We cannot use ReLU activation in normalizing flow models since it is not a bijection.
6. Both BERT and GPT are autoregressive language models.
7. When the number of nodes grows, we cannot reuse a trained graph convolution network (GCN) since the GCN embedding dimension depends on the graph size.
8. We cannot compute the likelihood of samples generated by GAN.
9. Restricted Boltzmann Machine is faster to sample from than Boltzmann Machine.
10. Layer Normalization normalizes the parameters of the layer.
11. Metropolis-Hastings algorithm is a special variant of MCMC algorithm that always producing a sample acceptance ratio of 1.
12. VAE adopts variational inference to optimize model parameters. The objective of variational inference is $KL(p_{\mathrm{data}}\|q_\theta)$, where $p_{\mathrm{data}}$ is the data distribution while $q_\theta$ denotes the proposal distribution.
13. Truncated BPTT (backpropagation-through-time) helps reduce the issue of gradient vanishing in RNN training.
14. RMSProp method does not leverage the momentum technique.
15. In multi-head attention, when the number of heads increases, the number of parameters will grow accordingly.
16. If the training loss decreases while the validation loss increases, we can try to add batch normalization layer to the model.
17. When designing an energy-based model, we need to ensure the neural network output is non-negative, since the density function is non-negative.
18. The latent space of a VAE model cannot be discrete, since re-parameterization trick only works on Gaussian distribution.

### Solution


以下按来源页确认的 18 个原题编号作答；采用课程中最常见的 standard model definitions，并在依赖实现、模型宽度或措辞强度的地方显式写出限定条件。

$$
(\mathrm{T},\mathrm{F},\mathrm{T},\mathrm{F},\mathrm{T},\mathrm{F},
\mathrm{F},\mathrm{T},\mathrm{T},\mathrm{F},\mathrm{F},\mathrm{F},
\mathrm{F},\mathrm{T},\mathrm{F},\mathrm{T},\mathrm{F},\mathrm{F}).
$$

1. **T。** Deep learning 是 machine learning 的一个 subfield，通常用 multilayer neural networks 通过 data 和 loss function 学习 representations 与 predictions。“directly from data”是相对于手工设计固定 features 而言，并不表示不需要 architecture、preprocessing 或 supervision；在该基础定义下判断为真。

2. **F。** 连续 VAE 常用 Gaussian posterior

$$
q_\phi(z\mid x)=\mathcal N\!\left(\mu_\phi(x),
\operatorname{diag}\sigma_\phi^2(x)\right),
\qquad
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,
\quad \epsilon\sim\mathcal N(0,I).
$$

Reparameterization 提供 pathwise derivative，通常比 score-function（题面称 policy-gradient）estimator variance 更低。对 continuous Gaussian，score-function 在常规正则条件下可以 unbiased；其主要问题是 high variance 和训练不稳定，而不是必然 biased。因此题干给出的因果理由错误。

3. **T。** LSTM 在任意长度序列上重复同一个 recurrent cell；若 hidden/cell size 为固定的 $d_h$，每个 $h_t,c_t$ 都在固定维度空间。取最后 hidden state、masked pooling 或固定维度 readout，就能把 varying-length sequence 映射到 fixed-size vector。若把所有 time-step states 直接 concatenate，维度才会随 length 改变；实际 batch 处理还需要 padding 和 mask。

4. **F。** Autoregressive language model 确实有 tractable factorization

$$
p(x_{1:n})=\prod_{t=1}^{n}p(x_t\mid x_{<t}),
$$

所以可逐项计算 sequence likelihood。但 normalizing flow 还要求从 base variable 到 data variable 的 same-dimensional invertible mapping，以及 tractable Jacobian determinant。一般 discrete-token LM 没有这种 continuous bijection，也没有 flow 所需的 inverse；只有专门构造的 continuous autoregressive flow（如 MAF/IAF variants）才可称为 flow。tractable likelihood 不是 flow 的充分条件。

5. **T（针对 ordinary ReLU）。** 普通

$$
r(x)=\max(0,x)
$$

把整个 negative half-line 映射到 $0$，是 many-to-one，因而没有 inverse；其 Jacobian 在负区间也为 $0$。标准 normalizing flow 需要 bijective transform 和可计算 log-determinant，所以不能直接把 ordinary ReLU 放在 flow 的主变换路径中。带 non-zero slope 的 leaky/invertible activation 是不同构造，不改变本题对 ordinary ReLU 的判断。

6. **F。** GPT 使用 causal mask 和 next-token objective，联合 probability 按 prefix factorization，因此是 autoregressive language model。原始 BERT 的 pretraining objective 是 masked language modeling：每个 mask 可以同时利用左右 context，属于 bidirectional encoder，不定义标准 left-to-right joint generation probability。BERT 可经额外改造用于 generation，但不改变其原始模型不是 autoregressive LM。

7. **F。** 典型 GCN layer 为

$$
H^{(\ell+1)}
=\sigma\!\left(\widehat D^{-1/2}\widehat A\widehat D^{-1/2}
H^{(\ell)}W^{(\ell)}\right).
$$

$W^{(\ell)}$ 的 shape 由 feature dimensions $d_\ell,d_{\ell+1}$ 决定，与 node count $n$ 无关；$H^{(\ell)}$ 只是从 $n\times d_\ell$ 变为 $n\times d_{\ell+1}$。因此 shared message-passing weights 可以复用到更大的 graph，只要 node-feature semantics、adjacency handling、data distribution 兼容且 memory 足够。若把所有 node embeddings flatten 成一个向量，readout dimension 才会依赖 $n$；标准 node embedding 或 permutation-invariant pooling 不会。

8. **T（针对 vanilla GAN 的 exact likelihood）。** GAN 的 generator 定义从 $z\sim p_z$ 到 $x=G_\theta(z)$ 的 sampling map，但通常不是 same-dimensional invertible map，也没有 tractable normalizing constant。因此即使知道生成某个 sample 的 latent $z$，也通常不能计算 marginalized data density $p_\theta(x)$ 的 exact tractable likelihood。可以使用 density-ratio、importance approximation 或额外的 explicit model，也可以设计带 likelihood 的 hybrid model，但这些不是 vanilla GAN 的一般能力；题目中的 “cannot compute”应理解为 exact tractable likelihood 通常不可得。

9. **T（按 standard computational comparison）。** RBM 是 bipartite graph，给定 visible units 后 hidden units 条件独立，反之亦然：

$$
p(h\mid v)=\prod_jp(h_j\mid v),
\qquad
p(v\mid h)=\prod_ip(v_i\mid h).
$$

因此一轮 block Gibbs 可以先并行更新一侧，再并行更新另一侧。Fully connected Boltzmann Machine 中同侧 units 仍相互作用，通常只能逐 unit 或使用更昂贵的近似 update；在相同规模和实现下，RBM sampling 通常更快。这里是结构带来的 per-sweep computational advantage，不是对所有 hardware、mixing time 或 implementation 的严格 runtime guarantee。

10. **F。** LayerNorm 对每个 sample 在指定 feature dimensions 上 normalize activation：

$$
\operatorname{LN}(a)=\gamma\odot
\frac{a-\mu(a)}{\sqrt{\sigma^2(a)+\epsilon}}+\beta.
$$

$\gamma,\beta$ 是 learned scale/shift parameters，但被归一化的是 intermediate activation $a$，不是 layer 的 weights 或 parameters。与 BatchNorm 的另一个区别是 LayerNorm 的统计量通常不跨 batch 聚合；题目混淆了 layer output 与 layer parameters。

11. **F。** Metropolis--Hastings 是 MCMC 的一种构造，给定 current state $x$、candidate $x'$ 和 proposal $q$，acceptance probability 为

$$
\alpha(x,x')=\min\!\left(1,
\frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\right).
$$

当 ratio 小于 $1$ 时只以该 probability 接受，否则 reject 并留在 current state，所以一般 acceptance ratio 并不总是 $1$。Gibbs 用 exact full conditional 作为 proposal，是 MH 的特殊情形（在 support 条件满足时每次接受），不能推广到一般 MH。

12. **F。** VAE 的 generative model 通常是 $p_\theta(z)p_\theta(x\mid z)$，inference network 是 $q_\phi(z\mid x)$。每个 data point 的 ELBO 为

$$
\mathcal L_{\mathrm{ELBO}}
=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-KL\!\left(q_\phi(z\mid x)\,\|\,p(z)\right),
$$

也可写出 posterior approximation gap

$$
\log p_\theta(x)
-KL\!\left(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\right).
$$

$KL(p_{\mathrm{data}}\|q_\theta)$ 是另一种 distribution-fitting/maximum-likelihood 表述，不是 VAE 的 variational-inference objective；而 $q_\phi(z\mid x)$ 是 approximate posterior，不是题干所说的 proposal $q_\theta$。错误来自 KL direction、parameter subscript 和 data distribution/posterior 的混淆。

13. **F（按课程中的通常 truncated-BPTT 语义）。** Truncated BPTT 只在长度 $K$ 的 window 内展开 RNN，并在 window boundary 对 hidden state 做 stop-gradient。它降低 time/memory cost，也可能限制 exploding-gradient accumulation；但窗口外的 gradient 被截断，不能恢复长时间 Jacobian product 造成的 vanishing gradient，甚至会使 long-term dependency 更难学习。LSTM/GRU gating、合适 initialization、residual/skip 或 attention 才是更直接的缓解手段。某些实现因截短减少数值下溢属于间接 engineering effect，不改变标准判断。

14. **T（按 classical RMSProp definition）。** RMSProp 维护 squared-gradient 的 exponential moving average：

$$
v_t=\rho v_{t-1}+(1-\rho)g_t^2,
\qquad
\theta_{t+1}=\theta_t-\eta\frac{g_t}{\sqrt{v_t}+\epsilon}.
$$

它用 second-moment estimate 做 coordinate-wise scaling，没有 classical momentum 的 first-moment velocity

$$
m_t=\beta m_{t-1}+g_t.
$$

一些 software 允许额外设置 momentum，形成 RMSProp-with-momentum extension；但 basic RMSProp definition 不包含该可选项，所以题干在标准口径下为真。

15. **F（固定 $d_{\mathrm{model}}$ 的 standard multi-head attention）。** 若有 $h$ 个 heads，通常令每个 head 的维数 $d_k=d_{\mathrm{model}}/h$，并使用合并 projection

$$
W_Q,W_K,W_V\in\mathbb R^{d_{\mathrm{model}}\times d_{\mathrm{model}}},
\qquad
W_O\in\mathbb R^{d_{\mathrm{model}}\times d_{\mathrm{model}}}.
$$

主 projection parameter count 约为 $4d_{\mathrm{model}}^2$，不随 $h$ 改变；增加 heads 主要改变 grouping 和 parallel softmax 数量。若人为保持每个 head width 不变并同时扩大 total model width，参数当然会增加，但那不是 fixed-width 的 standard comparison。

16. **T（“can try”的弱存在语义）。** Training loss 下降而 validation loss 上升通常提示 overfitting、train/validation distribution difference 或 evaluation noise。BatchNorm 的 batch statistics 可带来一定 stochastic regularization 并改善 optimization conditioning，所以把它作为一个可能的 experiment 在逻辑上成立；但它不是 guaranteed cure，尤其 batch 很小或分布不稳定时可能无益。更直接的 options 包括 weight decay、dropout、data augmentation、early stopping 或降低 model capacity。题干的 “can try” 不能读成“必然修复”。

17. **F。** Energy-based model 通常定义

$$
p_\theta(x)=\frac{\exp[-E_\theta(x)]}{Z_\theta},
\qquad
Z_\theta=\int\exp[-E_\theta(u)]\,du
$$

（discrete case 用 sum）。Energy $E_\theta(x)$ 可以是任意 real-valued function；即使 energy 为负，$\exp(-E)$ 仍为正。真正需要的是 finite partition function，从而 density 可归一化，而不是要求 neural network output non-negative。只有 network 直接 parameterize density/rate 时才通常施加 non-negative constraint；题干混淆了两种 parameterization。

18. **F。** Standard continuous VAE 常使用 Gaussian reparameterization，但这不意味着 latent space 不能是 discrete。Categorical latent 可以使用 Gumbel--Softmax/Concrete relaxation、straight-through estimator、score-function estimator，或在 state space 很小时直接 enumeration。不同方法的 gradient bias/variance 性质不同，但 discrete latent 并非不可训练；reparameterization 的关键是能否把 randomness 表示为固定 noise 经可微 transform，而不只限于 Gaussian。
## [PER22F-9]

### Problem

Problem 9. Language Modeling (7pt).

> Source note: Pages 6--7 confirm the introduction and subparts (a)--(b) below.

Alice just took the deep learning course and would like develop an AI-based writing assistant. The software will provide writing suggestions to the user based on a prefix and a suffix. More specifically, a concrete example of the software interface looks like the following:

I live in a ___ ___ called Beijing.

The user types in a prefix, e.g., *I live in a*, and a suffix, e.g., *called Beijing*. Then based on the prefix and suffix, the software will give writing suggestions, like *large city* or *beautiful place*, of length 2 for the blankets.

Alice plans to leverage the techniques of large language models to develop her software. Note that in the conventional setting of language model, we learn an auto-regressive probability model $P_{\mathrm{LM}}(x_i|x_1...x_{i-1})$ for word $x_i$ at position $i$ depending on the prefix. Here, we also need to ensure that the model depends on the given suffix as well.

(a) BERT (3 pt) Alice learned BERT from the deep learning course. In BERT training, we randomly mask a few words in a training sentence $x_1, ..., x_n$ and then ask the model to predict those masked words. In Alice's application, the software predicts the middle chunk of a sentence. So Alice proposes the following BERT-style model:

1. For a sentence $x_1, ..., x_n$, randomly masked a middle chunk $x_i, ..., x_j$.
2. Use an *unmasked* transformer module to process the masked input sentences, i.e., $x_1, ..., x_{i-1}, [\mathrm{MASK}]\times(j-i+1), x_{j+1}, ..., x_n$. Then a sequence of embeddings are obtained, i.e., $h_1, ..., h_n$.
3. For each masked words $x_t$ for $i\le t\le j$, apply a classification head based on embedding $h_t$ and perform supervised training using $x_t$ as label.
4. Then Alice obtains a BERT-style model $P_{\mathrm{BERT}}(x_i, ..., x_j|x_1...x_{i-1},x_{j-1}...x_n)$ outputting probabilities for missing words based on a given suffix and prefix.

We remark that a major difference between BERT-style model $P_{\mathrm{BERT}}$ and conventional auto-regressive model $P_{\mathrm{LM}}$ is that $P_{\mathrm{LM}}$ predicts each word one by one while $P_{\mathrm{LM}}$ outputs all the words simultaneously (i.e., all at the same time) based on the context.

Alice plans to use $P_{\mathrm{BERT}}$ as her software backend to generate writing suggestions. What can be possible issues for using $P_{\mathrm{BERT}}$ to generate texts? Raise a concrete example to reflect the issue and propose a solution to fix it.

(b) Adapt API (4pt) With your help, Alice acknowledges that $P_{\mathrm{BERT}}$ may not be appropriate for text generation. So, she decides to use the GPT-3 API instead. However, GPT-3 is an auto-regressive language model that can only generate texts based on a prefix. Now suppose you have the full access of GPT-3 model denoted by $P_{\mathrm{LM}}$ (e.g., you can evaluate the likelihood of any sentence). Without changing the model weights, can you adapt $P_{\mathrm{LM}}$ to support Alice's software?

Write down your algorithm. For your convenience, you can assume sentence length $n$ and the missing chunk range $(i,j)$ are always fixed.

### Solution

设 missing chunk 为 $x_i,\ldots,x_j$，长度

$$
m=j-i+1,
$$

记 fixed prefix 和 suffix 为

$$
p=x_{1:i-1},
\qquad
s=x_{j+1:n}.
$$

题面 BERT probability expression 中出现的 $x_{j-1}\ldots x_n$ 应按上下文语义理解为右侧未缺失的 $x_{j+1}\ldots x_n$；下面统一使用 $s=x_{j+1:n}$。

**(a) BERT-style all-mask 的问题与修复。** 把整个 span 都替换为 `[MASK]` 后，每个 masked position 看到相同的 prefix、suffix 和其他 mask，classification heads 通常同时输出各位置的 marginal/pseudo-conditional predictions。后一个 missing word 不会 condition on 前一个刚生成的 word，因此这些 predictions 不保证组成 coherent joint sample。比如

```text
I live in a [MASK] [MASK] called Beijing.
```

两个位置可能独立选出高概率词 `city`，得到 `city city`，或者生成 number agreement、grammar 或 semantics 不一致的组合；训练时只 mask 少量 isolated words、推理时 mask 连续整段也会造成 train--test mismatch。

一种 inference-time 修复是 **iterative mask-and-predict**：先用 masks（或 random tokens）初始化 span；每轮选择一个 missing position，只 mask 该位置、把其他当前 guesses 保留为 visible context，依据 BERT conditional sample 新 token，重复若干 sweeps 后保留候选。更直接的 solution 是训练 span-infilling encoder--decoder（如 BART/T5 风格）：用 contiguous-span corruption 和 teacher forcing 让 decoder autoregressively 建模 span 内部依赖。

**(b) 只用 prefix 的 GPT API 适配。** 目标是固定 prefix/suffix 下 missing span 的 posterior。对 candidate span $u=(u_i,\ldots,u_j)$ 定义

$$
\pi(u)=\frac{P_{LM}(p,u,s)}{\sum_vP_{LM}(p,v,s)},
$$

其中求和遍历固定长度 $m$ 的所有 possible spans。GPT 只能从 prefix 自回归生成，因此使用 independent proposal

$$
q(u)=\prod_{t=i}^{j}
P_{LM}(u_t\mid p,u_i,\ldots,u_{t-1}).
$$

算法如下：

1. 初始化 span $u^{(0)}$，例如从 $q$ 进行一次 ordinary autoregressive generation。
2. 在第 $r$ 次 iteration 从 prefix $p$ 独立生成 $u'\sim q$。
3. 以

$$
\alpha(u^{(r)},u')=\min\left\{1,
\frac{P_{LM}(p,u',s)q(u^{(r)})}
     {P_{LM}(p,u^{(r)},s)q(u')}
\right\}
$$

接受 proposal；否则保持 $u^{(r)}$。burn-in 后可以返回 accepted samples，或从 samples 中选 full likelihood 最高的 candidates。

关键在于 GPT 的 autoregressive factorization：

$$
P_{LM}(p,u,s)=P_{LM}(p)q(u)P_{LM}(s\mid p,u).
$$

因此 MH ratio 中的 proposal $q$ 与 prefix probability $P_{LM}(p)$ 抵消，得到更直观的 acceptance probability

$$
\boxed{\alpha(u,u')=
\min\left\{1,
\frac{P_{LM}(s\mid p,u')}
     {P_{LM}(s\mid p,u)}\right\}.}
$$

API 只要能 evaluate arbitrary full-sentence likelihood，就可以计算 suffix conditional（或用 full likelihood 与已知 prefix/middle likelihood 的比值），全程无需改变 GPT weights。不能只比较 prefix 到 middle 结束的 likelihood，否则 suffix 根本不会影响 proposal acceptance；MH 中的 reverse proposal probability 也不能省略。固定 $n,i,j$ 使 state space 和 proposal length 相同，从而可以直接使用该 independence proposal。

若一次完整 sentence likelihood evaluation 的成本为 $C(n)$，运行 $R$ 个 MH proposals 的总成本约为 $O(RC(n))$ 加上 proposal generation；缓存 autoregressive states 可以减少 repeated prefix work，但这仍是 inference-only adaptation。

## [PER22F-15]

### Problem

> Source note: Page 9 of `99_shared/PER_exams/PER_2022Fall.pdf` confirms the complete question.

Problem 15. Object Detection (3 pts).

Describe what is RCNN, fast RCNN and faster RCNN. Please emphasize their method difference and their rough running time breakdown.

### Solution

设一幅 image 产生 $R$ 个 region proposals，整幅图像 backbone/CNN 的一次 convolution pass cost 为 $C$，每个 proposal 的 RoI classification 与 bounding-box regression heads cost 为 $H$。下面的 $RC$、$RH$ 只是按 proposal 数量的 rough breakdown，不是固定毫秒数；实际时间还依赖 backbone、image size、proposal count 和 implementation。

**R-CNN。**

1. 先用 Selective Search 等 external traditional algorithm 在原图上产生约 $R\approx2000$ 个 region proposals。
2. 每个 proposal 单独 crop/warp，再独立通过一次 CNN，得到 region feature。
3. 用 class-specific linear SVM 做 classification，并用 class-specific bounding-box regressor 对位置做 refinement。

因此 inference 的主要成本约为

$$
RC+RH,
$$

外加 Selective Search 的 CPU time 和 feature storage；最慢的部分是对每个 proposal 重复执行 CNN。Original R-CNN training 也是 staged 的：先 fine-tune CNN，再训练 SVM，最后训练 bounding-box regressors。

**Fast R-CNN。** 整张 image 只通过 CNN 一次，得到 shared convolutional feature map；再把每个 proposal 映射到 feature map，用 RoI Pooling（或同类 RoI operation）提取 fixed-size region feature，最后由 shared fully connected classification/regression heads 输出 class scores 与 box offsets。其粗略 inference cost 为

$$
C+RH.
$$

与 R-CNN 相比，CNN feature 不再按 proposal 重复计算，且 classifier 与 box regressor 可以和 CNN 通过 multi-task loss 联合优化。但 proposals 仍由外部 Selective Search 提供，该 CPU-heavy step 仍是明显 bottleneck；不能把 Fast R-CNN 误说成已经消除了 Selective Search。

**Faster R-CNN。** 用与 detection network 共享 convolution feature 的 Region Proposal Network（RPN）替代 Selective Search。RPN 在 feature map 的每个 spatial location 和多个 anchors 上预测 objectness score 与 bounding-box offset，把生成的 proposals 送入 RoI Pooling 和 Fast R-CNN heads。粗略 cost 为

$$
C+C_{\mathrm{RPN}}+RH,
$$

其中 $C_{\mathrm{RPN}}$ 是在 shared feature map 上运行 RPN 的成本，通常远小于重新执行 $R$ 次 CNN。它不依赖外部 proposal algorithm，backbone features 在 RPN 与 detection heads 之间共享，因此可以进行 nearly end-to-end training。

三代方法的 method progression 是：**每个 proposal 独立跑 CNN**（R-CNN）→ **一次 shared CNN + external proposals**（Fast R-CNN）→ **一次 shared CNN + learned RPN**（Faster R-CNN）。具体实现还可能包含 NMS、proposal filtering 和其他开销，不能把上述分解当作所有硬件上的 exact runtime。

## [PER22F-16]

### Problem

> Source note: Page 9 of `99_shared/PER_exams/PER_2022Fall.pdf` confirms the complete question and both subparts.

Problem 16. Convolutional Neural Networks (4 pts).

(1) What is the Batch-Norm layer? Describe its behavior during training time and during test time respectively. (2 points)

(2) What is a good way of initializing a convolution layer? Suppose you have a convolution kernel of size $H \times W \times C_{in} \times C_{out}$. Please also explain why you think it is a good initialization. (2 points)

### Solution

**(1) Batch Normalization。** 对一个 mini-batch，在 convolutional layer 中通常对每个 channel 跨 batch dimension 和 spatial locations 计算 statistics：

$$
\mu_B=\frac1m\sum_{r=1}^{m}x_r,
\qquad
\sigma_B^2=\frac1m\sum_{r=1}^{m}(x_r-\mu_B)^2,
$$

并进行 affine normalization

$$
y_r=\gamma\frac{x_r-\mu_B}
{\sqrt{\sigma_B^2+\varepsilon}}+\beta,
$$

其中 $\gamma$、$\beta$ 是 learned scale/shift parameters。

- **Training mode：** 使用当前 mini-batch 的 $\mu_B$ 和 $\sigma_B^2$ 做 forward normalization，并用 momentum 更新 running mean/running variance；因此一个 sample 的 activation 会暂时依赖同一 batch 中其他 samples 的 statistics。
- **Test/evaluation mode：** 使用 training 阶段积累并冻结的 running mean/running variance，而不是重新用当前 test batch 计算统计量；$\gamma,\beta$ 仍照常使用。这样同一个 input 的 output 不依赖它和哪些 examples 一起组成 test batch。

易错点是把 inference 也写成 current-batch normalization，或说 BatchNorm “normalize layer parameters”；实际被 normalize 的是 activations。

**(2) Convolutional-layer initialization。** 对 kernel shape

$$
H\times W\times C_{in}\times C_{out},
$$

单个 output activation 的 fan-in 是

$$
n_{in}=HWC_{in}.
$$

若后接 ReLU，一个合适的默认选择是 He/Kaiming initialization：

$$
W_{h,w,c_{in},c_{out}}\overset{\mathrm{i.i.d.}}\sim
\mathcal N\left(0,\frac{2}{HWC_{in}}\right).
$$

等价地，也可用均匀分布

$$
W_{h,w,c_{in},c_{out}}\sim
U\left(-\sqrt{\frac{6}{HWC_{in}}},
\sqrt{\frac{6}{HWC_{in}}}\right),
$$

其 variance 同样为 $2/(HWC_{in})$。若 input activation variance 为 $v$，假设 inputs 近似 zero-mean 且 weights independent，convolution pre-activation variance 约为

$$
(HWC_{in})\frac{2}{HWC_{in}}v=2v.
$$

ReLU 近似保留一半的 second moment/variance，因此 output scale 约回到 $v$：

$$
(HWC_{in})\frac{2}{HWC_{in}}\frac v2=v.
$$

这能在深层传播中减少 activation/gradient 逐层爆炸或衰减。若 activation 近似 linear、symmetric 或不是 ReLU，则应选相应的 Xavier/Glorot 或其他 He variant，而不能无条件使用同一 variance。

## [PER23S-DL1]

### Problem

According to the recalled 2023 Spring paper, the Deep Learning section contained 20 true/false questions with penalties for incorrect answers. Two remembered statements were:

1. A large model is more robust than a small model.
2. A diffusion model is theoretically superior to a GAN.

The other 18 statements are not available from the recalled source.

> Source note: This is an incomplete recalled version of the paper. Only the 20-question count and the two examples above are confirmed; the remaining statements are not reconstructed.

### Solution

这是一个 **incomplete recalled source**：目前只确认 Deep Learning 部分共有 20 道带 penalty 的 T/F 题，并能看到下面两条 statements；其余 18 条以及它们的原始编号/内容都不可恢复。因此不能凭课程常识补写，也不应为缺失题目猜测 T/F，尤其原题答错会扣分。

对两条可见陈述，按其 literal unconditional wording 判断如下：

1. **False：** “A large model is more robust than a small model.” Model size/parameter count alone does not define robustness。必须先指定 robustness 的对象和 metric，例如 natural distribution shift、$\ell_p$ adversarial perturbation、corruption/occlusion、calibration 或 out-of-distribution generalization；还要说明 architecture、training data、optimization、regularization、attack strength 等条件。Large model 在足够 data 和合适 training 下可能改善某些 accuracy 或 robustness metrics，但容量变大本身不是对 every large model versus every small model 的 theorem；训练不足、distribution change、data quality 或过拟合都可能使大模型更脆弱。因此该无条件全称命题取 `F`。

2. **False：** “A diffusion model is theoretically superior to a GAN.” `Superior` 没有指定比较维度，不能把生成质量、mode coverage、exact likelihood、training stability、sampling steps、latency 和 memory cost 压成一个无条件序关系。Diffusion models 通常使用逐步 denoising/score/ELBO objectives，训练往往较稳定、coverage 较好，但 sampling 需要多步 reverse process；GANs 通过 generator--discriminator adversarial objective 训练，通常可以 single forward pass 采样并生成 sharp samples，但可能有 mode collapse、minimax instability 或缺少 tractable likelihood。上述是经验上的 trade-off，不是对所有 data distributions、model classes 和 implementations 的理论保证。因此该无条件命题取 `F`。

复习时只记录这两题的暂定判断：`F, F`。其余 18 项应标记为 `unrecoverable from the recalled source / leave blank`，不能把两个例句扩展成不存在的完整试卷，也不能将“通常训练更稳定”误写成“理论上全面更优”。
## [ENT26-AI1]

### Problem

1. Softmax Cross-Entropy Gradient (5 points)

Let

$$
z = Wx+b,\qquad p=\operatorname{softmax}(z),
$$

and let the loss be cross-entropy with a one-hot target $y$:

$$
L=-\sum_i y_i\log p_i.
$$

Compute $\partial L/\partial W$ and $\partial L/\partial b$.

### Solution

先对 logits $z$ 求 gradient，再通过 linear layer $z=Wx+b$ 使用 chain rule 回传。Softmax Jacobian 为

$$
\frac{\partial p_i}{\partial z_j}
=p_i\bigl(\mathbf 1_{i=j}-p_j\bigr).
$$

因此

$$
\frac{\partial L}{\partial z_j}
=-\sum_i y_i\frac1{p_i}\frac{\partial p_i}{\partial z_j}
=p_j\sum_i y_i-y_j
=p_j-y_j,
$$

其中 one-hot target 满足 $\sum_i y_i=1$。令

$$
g=p-y,
$$

则对单个 sample，$z=Wx+b$ 的 gradients 为

$$
\boxed{\frac{\partial L}{\partial W}=g x^T=(p-y)x^T},
\qquad
\boxed{\frac{\partial L}{\partial b}=g=p-y}.
$$

这里 $gx^T$ 是 outer product，shape 与 $W$ 一致；不要误写成 $x(p-y)^T$，那是 transpose direction 错误。对 mini-batch，把每个 sample 的 outer products 按 batch loss 定义求和或取平均；对应的 $b$ gradient 也按同样规则聚合。

## [ENT26-AI2]

### Problem

2. Regularization (5 points)

Recall the following definitions for a parameter vector or matrix $W$:

- $L_2$ regularization adds $\frac{\lambda}{2}\lVert W\rVert_2^2$ to the original loss.
- $L_1$ regularization adds $\lambda\lVert W\rVert_1$ to the original loss.

2(a). Suppose $L_2$ regularization is used together with vanilla SGD with learning rate $\eta$. Instead of viewing the regularizer as an additional term in the loss, what equivalent direct operation is applied to each parameter during every update?

2(b). Suppose we want to obtain the effect of $L_1$ regularization, but we do not want to modify the loss function by explicitly adding a term such as $\lambda\lVert W\rVert_1$. Instead, after performing the ordinary gradient update for the original loss, we want to manually modify the parameters themselves. How should each parameter be changed so that the resulting update has the effect of $L_1$ regularization?

### Solution


令 $L_0(W)$ 表示 unregularized loss，普通 gradient step 为

$$
\widetilde W=W-\eta\nabla L_0(W).
$$

**2(a) $L_2$ regularization。** 因为

$$
\nabla_W\left(\frac\lambda2\|W\|_2^2\right)=\lambda W,
$$

带 $L_2$ 的 vanilla-SGD update 是

$$
W^+=W-\eta\left(\nabla L_0(W)+\lambda W\right)
=(1-\eta\lambda)W-\eta\nabla L_0(W).
$$

所以每一步对 old parameter 应用 factor $1-\eta\lambda$，同时加入 ordinary gradient update；这就是 coupled weight decay 的 direct operation。注意若把已经完成 ordinary update 的 $\widetilde W$ 再整体乘以 $1-\eta\lambda$，那是另一种 decoupled operation，除非重新定义 update，否则不能直接声称与题设的 vanilla-SGD $L_2$ regularization 逐步完全等价。

**2(b) $L_1$ regularization 的 explicit subgradient update。** 对 scalar parameter $w$，$L_1$ subgradient 为

$$
s\in\partial|w|=\begin{cases}
\{+1\},&w>0,\\
[-1,1],&w=0,\\
\{-1\},&w<0.
\end{cases}
$$

如果题目要求“先对 original loss 做 ordinary gradient update，再手动补一次显式 $L_1$ correction”，应在 **old parameter** $w$ 处取 subgradient：

$$
\widetilde w=w-\eta\nabla_wL_0(w),
\qquad
w^+=\widetilde w-\eta\lambda s,
\quad s\in\partial|w|.
$$

对 $w\ne0$，就是从 ordinary-update result 中减去 $\eta\lambda\operatorname{sign}(w)$；在 $w=0$ 不能强行把 sign 规定成 $+1$。矩阵/向量参数按 coordinates 独立应用同一规则。

**Proximal soft-threshold alternative。** 更标准的 proximal-gradient 做法是先计算普通 gradient result $\widetilde w$，再逐坐标应用

$$
\boxed{
w^+=\operatorname{sign}(\widetilde w)
\max\left\{|\widetilde w|-\eta\lambda,0\right\}.}
$$

当 $|\widetilde w|\le\eta\lambda$ 时 weight 被设为 exactly zero；否则向 zero shrink $\eta\lambda$。这个 boxed formula 是 proximal update，不能与前面的 explicit old-parameter subgradient correction 逐项混同；两者都体现 $L_1$ sparsity，但 update rule 和零点行为不同。
## [ENT26-AI3]

### Problem

3. Vanishing Gradients (5 points)

What is the vanishing-gradient problem? Give at least two techniques that alleviate it in deep learning.

### Solution

在 deep network 的 back-propagation 中，靠前层的 gradient 包含许多 layer Jacobians 的 product。若这些 Jacobians 的 typical singular values 小于 $1$，其 product 会随 depth 近似 exponential decay，导致 early layers 收到接近 zero 的 gradient、学习非常慢；在 RNN 中同样的 effect 会沿 time steps 累积，使 long-term dependencies 难以学习。这就是 **vanishing-gradient problem**。相反，典型 singular values 大于 $1$ 时会产生 exploding gradients；vanishing 不等于 loss 一定不下降，而是特定层/时间位置的 gradient 数值过小。

至少可以使用以下 techniques：

1. **Non-saturating activation。** 使用 ReLU 或 Leaky ReLU，避免 sigmoid/tanh 落在饱和区时 derivative 接近 zero；Leaky ReLU 在负区也保留非零 slope。
2. **Variance-preserving initialization。** 对 approximately linear 或 symmetric activation 使用 Xavier/Glorot initialization；对 ReLU network 使用 He/Kaiming initialization，使 forward activations 与 backward gradients 的 scale 在层间更稳定。
3. **Residual/skip connection。** 加入 approximate identity path，例如 $h_{\ell+1}=F_\ell(h_\ell)+h_\ell$，gradient 可以沿较短的 identity path 传播，减少长 Jacobian product 的衰减。
4. **Gated recurrent architecture。** 在 sequence model 中使用 LSTM 或 GRU；其 gated cell-state path 可以在多个 time steps 中保留接近 identity 的 gradient，从而改善长期依赖学习。

这些方法直接改善 gradient product 的 conditioning。Gradient clipping 主要用于限制 exploding gradients，不能单独作为 vanishing-gradient 的充分解决方案；同样，单列 dropout 或 batch-size 而不说明其如何改变 Jacobian product，不能替代上述针对性方法。

## [ENT26-AI4]

### Problem

4. True/False Questions (15 points total)

Scoring: +1 point for each correct answer, -1 point for each incorrect answer, and 0 points for an unanswered question.

> Source note: The source states that only reconstructed statements are listed below; no justification was required on the original exam.

1. Deep learning is a subfield of machine learning whose central idea is to learn representations directly from data. T / F
2. Training a GAN is a minimax / saddle-point optimization problem, which can make optimization more difficult than ordinary minimization. T / F
3. With vanilla SGD, weight decay is equivalent to $L_2$ regularization. T / F
4. Second-order optimization methods can compute or use Hessian information even when the objective is non-convex. T / F
5. Normalization layers such as BatchNorm and LayerNorm normalize activations. T / F
6. A graph convolution layer can be implemented using masked self-attention when the graph structure determines the mask and suitable graph-normalized weights are used. T / F
7. Pooling in CNNs reduces feature-map complexity/spatial resolution and provides some degree of translation invariance. T / F
8. Sinusoidal positional encoding automatically guarantees generalization to sequence lengths not seen during training. T / F
9. Dropout should normally remain enabled during inference in order to improve robustness. T / F

### Solution

答案向量为

$$
\boxed{1\ T,\quad 2\ T,\quad 3\ T,\quad 4\ T,\quad 5\ T,\quad
6\ T,\quad 7\ T,\quad 8\ F,\quad 9\ F.}
$$

1. **T。** Deep learning 是 machine learning 的 subfield，通常用 multilayer compositions 从 data 学习 intermediate representations，而不是要求所有 features 都由人工设计。Training objective 可以是 supervised、unsupervised 或 self-supervised；“directly from data”不表示完全没有 architecture 或 prior。

2. **T。** Standard GAN 使用 adversarial minimax objective

$$
\min_G\max_D\;
\mathbb E_{x\sim p_{\rm data}}\log D(x)
+\mathbb E_{z\sim p(z)}\log(1-D(G(z))).
$$

Generator 与 discriminator 共同寻找 saddle point，而不是同一个 single-objective minimum。该 non-convex/non-concave interaction 可能导致 oscillation、instability 和 mode collapse，所以通常比 ordinary minimization 更难优化；实际使用 alternating updates 和 non-saturating generator loss 只是改进训练方式，仍属于 adversarial minimax setting。

3. **T（限定为 vanilla SGD 与 coupled weight decay）。** 若

$$
L(W)=L_0(W)+\frac\lambda2\lVert W\rVert_2^2,
$$

则

$$
W^+=W-\eta\left(\nabla L_0(W)+\lambda W\right)
=(1-\eta\lambda)W-\eta\nabla L_0(W).
$$

这等价于每一步对 old parameter 乘 $1-\eta\lambda$，再叠加 ordinary gradient term，即 coupled weight decay。对 adaptive optimizer 或 decoupled AdamW-style decay，不能不加限定地声称与 $L_2$ regularization 等价。

4. **T。** Second-order methods 可以计算、采样或近似 non-convex objective 的 Hessian information，例如 Newton 使用

$$
H=\nabla^2L.
$$

Non-convexity 可能使 $H$ indefinite、Newton step 不一定是 descent direction，但不禁止形成或使用 Hessian；实践中可用 damping、line search 或 trust region 来提高稳定性。因此“objective non-convex”不等于不能使用 second-order information。

5. **T。** BatchNorm 和 LayerNorm 都 normalize activations，并通常施加 learned affine transform：

$$
\widehat h=\frac{h-\mu}{\sqrt{\sigma^2+\varepsilon}},
\qquad y=\gamma\widehat h+\beta.
$$

二者的 statistics axes 不同：BatchNorm 通常按 batch（CNN 中还聚合 spatial positions）对 channel 统计，并在 inference 使用 running statistics；LayerNorm 通常在每个 sample 的 feature dimensions 内统计。

6. **T（存在性陈述，需要 graph mask 与 matching normalization）。** 一种 graph-convolution update 是

$$
h'_i=\phi\!\left(
\sum_{j\in\mathcal N(i)\cup\{i\}}
\widetilde A_{ij}h_jW\right),
$$

其中 $\widetilde A$ 是带 self-loop 的 graph-normalized adjacency。若 masked self-attention 只允许 query $i$ attend 到 graph neighbors（通常包含 $i$ 自身），并把 normalized attention coefficients 固定或 parameterize 为 $\widetilde A_{ij}$，就可以表达同样的 neighbor weighted sum。普通 unconstrained dot-product attention 并不会自动等于 GCN；graph mask 和正确 normalization 是必要条件。

7. **T（仅有限局部 translation robustness）。** Pooling 会降低 feature-map spatial resolution 和后续 layers 的 computation cost；将 local window 聚合为一个 value 后，小于 window scale 的 translation 有时仍落在同一 window，因此 output 对小平移不太敏感。但 pooling 不是 strict translation invariance，boundary、stride、window alignment 仍会改变结果，过度 pooling 还会丢失 localization detail。

8. **F。** Sinusoidal positional encoding 例如

$$
PE_{p,2k}=\sin\!\left(p/10000^{2k/d}\right),
\qquad
PE_{p,2k+1}=\cos\!\left(p/10000^{2k/d}\right)
$$

可以在训练长度之外按公式计算新 positions，但“能计算 encoding”不等于 learned attention function 一定能外推。Training distribution、context/attention length、model capacity 和 optimization 都可能限制未见 sequence lengths 上的表现，因此没有 automatic generalization guarantee。

9. **F。** Standard dropout 在 training 中以 probability $p$ 随机 mask units；inverted dropout 对保留 units 做 $1/(1-p)$ scaling，使 train-time expectation 与 test-time scale 一致。Inference 时应关闭 random masks，使用完整 network（或 equivalent expected-value scaling）得到稳定 prediction。为了 uncertainty estimation 可以特意使用 Monte Carlo dropout 并在 test 时保持随机性，但这是 optional special use，不是 normally 的 inference rule。

## [AI22F-3]

### Problem

3. Initialization of Neural Networks (25 pts)

In this question we will discuss what kind of initialization is reasonable for training neural
networks. Consider a deep feed-forward network with ReLU activation. Note that we do not
use bias, so it can be writen as

$$
x_i^l=\sum_{j=1}^{N_{l-1}}W_{ij}^l f(x_j^{l-1}),\qquad
1\le i\le N_l,\ 1\le l\le D. \tag{1}
$$

where $x^0=(x_i^0)_{i=1}^{N_0}$ denotes the input, $x^D$ denotes the output, and
$f(x)=\max(x,0)$ is the ReLU function. The weights $W=\{W_{ij}^l\}$ are initialized with
independent normal distributions:

$$
p_{\mathrm{init}}(W)=\prod_{l,i,j}\mathcal{N}(W_{ij}^l\mid 0,\sigma_l^2). \tag{2}
$$

(i) (15 pts) Under a reasonable initialization scheme, the variance of the network output
$$
\operatorname{Var}_{\mathrm{init}}[x^D]\mathrel{\mathop:}=
\operatorname{Var}_{W\sim p_{\mathrm{init}},x^0}[x^D]
$$
should neither explode nor vanish when the network depth or width grow unbounded. A
sufficient condition for this is:

$$
\operatorname{Var}_{\mathrm{init}}[x_i^l]
=\operatorname{Var}_{\mathrm{init}}[x_j^{l-1}],
\qquad \forall l>1,\ i,j. \tag{3}
$$

Suppose that $\{x_i^0\}$ are i.i.d. and symmetric (i.e.,
$P(x_i^0>a)=P(x_i^0<-a)$), $\{W_{ij}^l\}$, $l=1,\ldots,D$ and $\{x_i^0\}$ are
independent. Further suppose $\sigma_l=\frac{\alpha}{\sqrt{N_{l-1}}}$. Find $\alpha$ such
that Eq. 3 holds.

Note: The PDF of $x_i^l$ might not be well-defined. Even if we assume $x_j^0$ follow
continuous probability distribution, e.g. $U(-1,1)$, due to the ReLU, $x_i^1$ are not
continuous random variables since $p(x_i^1=0)\ge\frac{1}{2^{N_0}}$.

Hint: We only take i.i.d and symmetric assumptions of the input $x^0$. Please show that
these properties also hold for $l\ge1$. Then prove that
$\mathbb{E}[f(x_i^l)^2]=\frac{1}{2}\operatorname{Var}(x_i^l)$.

(ii) (10 pts) Another condition the initialization scheme should satisfy is that, as the
network depth or width grows unbounded, the back-propagated gradient signal,

$$
\operatorname{Var}_{\mathrm{init}}\left[
\frac{\partial\operatorname{Loss}(W)}{\partial x_i^l}
\right] \tag{4}
$$

should neither explode nor vanish (so that the gradient w.r.t. weights will not explode
or vanish).

Assume that $N_l=N_{l+1}$, $\left\{\frac{\partial\operatorname{Loss}(W)}{\partial x_j^{l+1}}\right\}$ are i.i.d. with zero mean,
$\left\{\frac{\partial\operatorname{Loss}(W)}{\partial x_j^{l+1}}\right\}$,
$\{W_{ji}^{l+1}\}$ and $\{x_i^l\}$ are independent, and $\{x_i^l\}\sim U(-1,1)$.

Above assumption might be implausible, but you can safely use it. Show that the
initialization scheme determined in the previous problem also satisfies this condition, whose
sufficient condition is:

$$
\operatorname{Var}_{\mathrm{init}}\left[
\frac{\partial\operatorname{Loss}(W)}{\partial x_i^l}
\right]
=\operatorname{Var}_{\mathrm{init}}\left[
\frac{\partial\operatorname{Loss}(W)}{\partial x_j^{l+1}}
\right].
$$

### Solution

记

$$
v_l=\operatorname{Var}(x_i^l),
$$

并按题设使用 $\sigma_l=\alpha/\sqrt{N_{l-1}}$。下面先证明 forward variance preservation，再检查 backward gradient variance。

**(i) Forward variance。** 输入 coordinates $\{x_i^0\}$ 是 i.i.d. 且 symmetric。假设 $x^{l-1}$ 的 coordinates 具有相同的 symmetric marginal law，则因为 $W_{ij}^l$ 关于 zero 对称、与 $x_j^{l-1}$ independent，product

$$
W_{ij}^l f(x_j^{l-1})
$$

仍关于 zero symmetric，且 mean 为 zero。对固定 output index $i$，给定上一层 $x^{l-1}$ 时，各 summands 对 $j$ conditionally independent；不同 weight rows 也具有相同的 conditional law。因此每个 output coordinate 具有相同的 symmetric marginal law，可以继续进行 variance calculation。严格地说，积分掉共享的随机上一层后，不同 output rows 未必 marginally independent；下面只需要同一 row 内 summands 的 independence，采用题目 intended 的 i.i.d./mean-field convention。

对任意 zero-symmetric、finite-second-moment random variable $X$，ReLU $f(X)=\max(X,0)$ 满足

$$
\mathbb E[f(X)^2]
=\mathbb E\left[X^2\mathbf 1_{\{X>0\}}\right]
=\frac12\mathbb E[X^2]
=\frac12\operatorname{Var}(X).
$$

这里最后一步使用 symmetry 给出的 $\mathbb E[X]=0$；不需要 $X$ 有 continuous density，因此 ReLU 在 zero 产生 atom 也不影响结论。

由于 weights mean 为 zero，展开 square 后的 cross terms vanish，于是

$$
\begin{aligned}
v_l
&=\sum_{j=1}^{N_{l-1}}
\operatorname{Var}\left(W_{ij}^l f(x_j^{l-1})\right)\\
&=N_{l-1}\sigma_l^2\mathbb E\left[f(x_j^{l-1})^2\right]\\
&=N_{l-1}\frac{\alpha^2}{N_{l-1}}\frac12v_{l-1}
=\frac{\alpha^2}{2}v_{l-1}.
\end{aligned}
$$

要求每层的 variance 不变，即 $v_l=v_{l-1}$，需要

$$
\frac{\alpha^2}{2}=1.
$$

取 positive scale 得

$$
\boxed{\alpha=\sqrt2}.
$$

**(ii) Backward gradient variance。** 令

$$
\delta_i^l=\frac{\partial\operatorname{Loss}(W)}{\partial x_i^l}.
$$

忽略 ReLU 在 zero 的不可导点（题设 $x_i^l\sim U(-1,1)$ 时该点 probability 为 zero），chain rule 给出

$$
\delta_i^l
=f'(x_i^l)\sum_{j=1}^{N_{l+1}}
W_{ji}^{l+1}\delta_j^{l+1}.
$$

注意 backward weight index 是 $W_{ji}^{l+1}$，因为 forward 中 $x_j^{l+1}$ 使用 $W_{ji}^{l+1}f(x_i^l)$。由于 $x_i^l\sim U(-1,1)$，ReLU derivative

$$
f'(x_i^l)=\mathbf 1_{\{x_i^l>0\}}
$$

是 probability $1/2$ 的 Bernoulli variable，并按题设与括号内的 sum independent。令

$$
q_{l+1}=\operatorname{Var}(\delta_j^{l+1}).
$$

在 $\delta_j^{l+1}$ i.i.d.、zero mean 且与 weights independent 的条件下，sum 的 variance 为

$$
\operatorname{Var}\left(\sum_{j=1}^{N_{l+1}}
W_{ji}^{l+1}\delta_j^{l+1}\right)
=N_{l+1}\sigma_{l+1}^2q_{l+1}.
$$

该 sum mean 为 zero，所以乘上 Bernoulli gate 后

$$
q_l=\frac12N_{l+1}\sigma_{l+1}^2q_{l+1}.
$$

题设 $N_l=N_{l+1}$，且

$$
\sigma_{l+1}^2=\frac{\alpha^2}{N_l},
$$

故

$$
q_l=\frac12N_{l+1}\frac{\alpha^2}{N_l}q_{l+1}
=\frac{\alpha^2}{2}q_{l+1}.
$$

使用 forward 得到的 $\alpha=\sqrt2$，有 $q_l=q_{l+1}$；因此在题设 independence/width assumptions 下，该 initialization 同时保持 forward activations 和 back-propagated gradients 的 variance，避免随 depth/width 增长而系统性 exploding 或 vanishing。

## [AI22F-5]

### Problem

5. Diffusion Probabilistic Models (22 pts)

Diffusion Probabilistic Models (DPMs) have attracted lots of attention recently due to their
impressive data-generating performance. Popular image generation models like Dall-E 2 and
StableDiffusion are all built upon DPMs. In this part, you will be asked to investigate some of
their properties based on the knowledge of probabilistic models. It is OK that you are
unfamiliar with DPMs. We will only focus on its probabilistic formulation and ignore
sophisticated implementation details. Meanwhile, the background required will be provided
in the context.

$$
x_0\longrightarrow\cdots\longrightarrow x_{t-1}
\xrightarrow{p(x_t\mid x_{t-1})}x_t
\longrightarrow\cdots\longrightarrow x_T
$$

Figure 3: Diffusion process.

A DPM consists of a forward process $x_0\to x_T$ (or diffusion process), in which a datum
(generally an image) is progressively noised, and a reverse process $x_T\to x_0$ (or reverse
diffusion process), in which noise is transformed back into a sample from the target
distribution. DPMs follow Markov assumptions. Figure 3 depicts the forward process.

We first look at the forward process. At every time step, we gradually corrupt $x_{t-1}$ by
additive Gaussian noise and get $x_t$. In particular, each step of the forward process adds
Gaussian noise according to some variance schedule given by $\beta_t\in\mathbb{R}$:

$$
p_{x_t\mid x_{t-1}}(x_t\mid x_{t-1})
:=\mathcal{N}\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I\right).
$$

Hereafter we omit subscripts of probabilities if there is no ambiguity, e.g.,
$p_{x_t\mid x_{t-1}}(x_t\mid x_{t-1})$ will be denoted by $p(x_t\mid x_{t-1})$.

(i) (8 pts) **Forward process.** Please write $x_t$ in the form of a linear combination of
$x_{t-1}$ and a standard Gaussian noise $\epsilon_t\sim\mathcal{N}(0,I)$. I.e.,
$x_t=ax_{t-1}+b\epsilon_t$, where you should derive parameter $a$ and $b$. (2 pts) Then
please apply this recursively to derive $x_t$ in the form of a linear combination of $x_0$
and $\epsilon\sim\mathcal{N}(0,I)$. (4 pts) Finally, show that

$$
p(x_t\mid x_0)=\mathcal{N}\left(x_t;\sqrt{\bar{\alpha}_t}\,x_0,
(1-\bar{\alpha}_t)I\right),
$$

where $\alpha_t=1-\beta_t$, $\bar{\alpha}_t=\prod_{s=1}^t\alpha_s$. (2 pts)

(ii) (6 pts) **Reverse process.** From the last part, we know that with a proper setting of
$\beta_t$ and sufficiently large steps $T$, we will ultimately have
$x_T=\mathcal{N}(x_T;0,I)$. Thus for the reverse process, we start at the standard
Gaussian noise.

Then we wish to denoise $x$ step by step to reach the target distribution from which we
sample realistic data. A straightforward method is to sample from the forward process
posteriors. However, these posteriors are only tractable when conditioned on $x_0$.

Please show that $p(x_{t-1}\mid x_t,x_0)$ is Gaussian. (4 pts)

Moreover, previous literature has proved that if $\beta_t\to0$,
$p(x_{t-1}\mid x_t)$ will be Gaussian as well. Inspired by this, we use neural networks to
parameterize the reverse process as a Markov chain with learned Gaussian transitions:

$$
p(x_{t-1}\mid x_t;\theta)
=\mathcal{N}\left(x_{t-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)\right).
$$

This can be interpreted as we predict $x_0$ from $x_t$ and $t$ using neural networks.
After training, we learn a reasonable $\theta$. Given the learned $\theta$, we are ready for
sampling.

Please complete Algorithm 1. (2 pts)

Here, $x_T\in\mathbb{R}^d$ is a vector sample from the distribution of random variable
$x_T$, i.e., $\mathcal{N}(0,I)$. Note that $\mu_\theta$ and $\Sigma_\theta$ are both given
as trained neural networks. For $x_t\in\mathbb{R}^d$, the output of the neural networks are
$\mu_\theta(x_t,t)\in\mathbb{R}^d$ and $\Sigma_\theta(x_t,t)\in\mathbb{R}^{d\times d}$.

**Algorithm 1 Sampling**

$$
\begin{array}{l}
x_T\sim\mathcal{N}(0,I)\\
\textbf{for }t=T,\ldots,1\textbf{ do}\\
\quad\text{Your line 1}\\
\quad\text{Your line 2}\qquad\triangleright\ \text{You may use less or more than 2 lines}\\
\textbf{end for}\\
\text{return }x_0
\end{array}
$$

(iii) (8 pts) **Classifier guidance sampling.** We have already completed the sampling
process. However, it is *unconditioned*. The generated data is realistic but may not be what
we want. Hereafter we will investigate classifier guidance sampling to drive the reverse
process to generate data with desired class labels.

The conditioned forward process's probabilistic graph is
$y\to x_0\to\cdots\to x_T$, where $y$ is the class label.

Please show the following equality holds. (3 pts)

$$
p(x_t\mid x_{t+1},y)
=\frac{p(x_t\mid x_{t+1})p(y\mid x_t)}
{p(y\mid x_{t+1})}. \tag{5}
$$

Hint: You may first prove that $y$ and $x_{t+1}$ are independent conditioned on $x_t$.

Provided with Equation 5, we can sample from

$$
p(x_t\mid x_{t+1},y)=Zp(x_t\mid x_{t+1})p(y\mid x_t)
$$

where $Z$ is a normalizing constant. This is because when sampling $x_t$,
$p_{y\mid x_{t+1}}(y\mid x_{t+1};\phi)$ is given as constant (see the for-loop of Algorithm 1).
Now we can derive classifier guidance sampling.

In practice, we use a trained neural network classifier
$p_{y\mid x_t}(y\mid x_t;\phi)$ as $p(y\mid x_t)$. Thus we assume
$p_{y\mid x_t}(y\mid\cdot;\phi)$ is smooth enough to have first-order Taylor expansion with
Lagrange's form of remainder, and the norm of its Hessian matrix has an upper bound
$k\lVert\Sigma^{-1}\rVert$, since $\lVert\Sigma\rVert\to0$ when $T$ is sufficiently large.
The definition of matrix norms and vector norms satisfies
$\lVert A\rVert=\sup_{x\ne0}\frac{\lVert Ax\rVert}{\lVert x\rVert}$ and
$|u^Tv|\le\lVert u\rVert\cdot\lVert v\rVert$.

Please show that there exists $\delta>0$ such that
$|e|\le k\lVert\Sigma^{-1}\rVert\cdot\lVert x-\mu\rVert^2$ for all $x$ satisfying
$\lVert x-\mu\rVert<\delta$ in the following equation (5 pts)

$$
\log\left(p_{x_t\mid x_{t+1}}(x\mid x_{t+1};\theta)
p_{y\mid x_t}(y\mid x;\phi)\right)
=\log\mathcal{N}(x;\mu+g\Sigma,\Sigma)+C+e, \tag{6}
$$

where $\mu=\mu_\theta(x_{t+1},t+1)$,
$\Sigma=\Sigma_\theta(x_{t+1},t+1)$,
$g=\left.\nabla_x\log p_{y\mid x_t}(y\mid x)\right|_{x=\mu}$, and $C$ is a constant
w.r.t. $x$.

Hint: It might be useful to take logarithms over Gaussian PDF:

$$
\log p_{x_t\mid x_{t+1}}(x\mid x_{t+1})
=-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)+C_1.
$$

### Solution


以下记 $q$ 为 forward diffusion process，$p_\theta$ 为 learned reverse process。取

$$
0<\beta_t\le1,
\qquad \alpha_t=1-\beta_t,
\qquad \bar\alpha_t=\prod_{s=1}^{t}\alpha_s,
\qquad \bar\alpha_0=1.
$$

通常 intermediate steps 取 $\beta_t<1$ 以保持 non-degenerate Gaussian；若终点允许 $\beta_T=1$，则 $\alpha_T=0$，表示特殊的 standard-Gaussian terminal case。

**(i) Forward process。** 由

$$
q(x_t\mid x_{t-1})
=\mathcal N\left(x_t;\sqrt{\alpha_t}x_{t-1},\beta_t I\right)
$$

可直接 reparameterize 为

$$
x_t=\sqrt{\alpha_t}\,x_{t-1}
+\sqrt{\beta_t}\,\epsilon_t,
\qquad \epsilon_t\sim\mathcal N(0,I).
$$

递归展开得到

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+
\sum_{s=1}^{t}\sqrt{\beta_s}
\left(\prod_{r=s+1}^{t}\sqrt{\alpha_r}\right)\epsilon_s.
$$

因为 $\epsilon_s$ independent，第二项是 zero-mean Gaussian，其 covariance 为

$$
\left(\sum_{s=1}^{t}\beta_s\prod_{r=s+1}^{t}\alpha_r\right)I
=(1-\bar\alpha_t)I,
$$

其中最后的 equality 是 telescoping identity。因此可以把整项标准化写成一个 $\epsilon\sim\mathcal N(0,I)$，得到

$$
\boxed{
q(x_t\mid x_0)=
\mathcal N\left(x_t;\sqrt{\bar\alpha_t}\,x_0,
(1-\bar\alpha_t)I\right).}
$$

**(ii) Reverse process。** 由 Markov property，给定 $x_0,x_t$ 时

$$
q(x_{t-1}\mid x_t,x_0)
\propto q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0).
$$

其中

$$
q(x_t\mid x_{t-1})
=\mathcal N(x_t;\sqrt{\alpha_t}x_{t-1},\beta_tI),
$$

$$
q(x_{t-1}\mid x_0)
=\mathcal N\left(x_{t-1};\sqrt{\bar\alpha_{t-1}}x_0,
(1-\bar\alpha_{t-1})I\right).
$$

Multiplying the two Gaussian kernels and completing the square shows that posterior 仍为 Gaussian：

$$
\boxed{
q(x_{t-1}\mid x_t,x_0)
=\mathcal N(x_{t-1};\widetilde\mu_t,
\widetilde\beta_t I),}
$$

where

$$
\boxed{
\widetilde\beta_t
=\frac{\beta_t(1-\bar\alpha_{t-1})}
{1-\bar\alpha_t},}
$$

and

$$
\boxed{
\widetilde\mu_t
=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}
{1-\bar\alpha_t}x_0
+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}
{1-\bar\alpha_t}x_t.}
$$

Equivalent precision form is

$$
\widetilde\beta_t^{-1}
=\frac{\alpha_t}{\beta_t}
+\frac1{1-\bar\alpha_{t-1}},
$$

$$
\widetilde\mu_t=\widetilde\beta_t\left(
\frac{\sqrt{\alpha_t}}{\beta_t}x_t
+\frac{\sqrt{\bar\alpha_{t-1}}}
{1-\bar\alpha_{t-1}}x_0\right).
$$

该 precision form 适用于 $t\ge2$。当 $t=1$ 时，题目讨论的是 **已知真实 $x_0$** 条件下的 $q(x_0\mid x_1,x_0)$，它是在 $x_0$ 处的 point mass；闭式系数的 limiting value 是 $\widetilde\mu_1=x_0$、$\widetilde\beta_1=0$，不能把 precision form 中 $1-\bar\alpha_0=0$ 直接当作普通 denominator。实际采样不知道 $x_0$，所以 learned reverse model

$$
p_\theta(x_{t-1}\mid x_t)
=\mathcal N\left(x_{t-1};\mu_\theta(x_t,t),
\Sigma_\theta(x_t,t)\right)
$$

用 neural network 近似 reverse transition；它与已知 $x_0$ 的 forward posterior 是不同对象，不会因为后者是 point mass 就自动变成 deterministic。

给定训练好的 $\mu_\theta,\Sigma_\theta$，sampling algorithm 为

$$
\begin{array}{l}
x_T\sim\mathcal N(0,I),\\
\textbf{for }t=T,\ldots,1\textbf{ do}\\
\quad \epsilon_t\sim\mathcal N(0,I),\\
\quad x_{t-1}=\mu_\theta(x_t,t)
+\Sigma_\theta(x_t,t)^{1/2}\epsilon_t,\\
\textbf{end for}\\
\textbf{return }x_0.
\end{array}
$$

即每步从 $\mathcal N(\mu_\theta(x_t,t),\Sigma_\theta(x_t,t))$ sample；$\Sigma^{1/2}$ 表示 positive-semidefinite covariance 的 symmetric square root。若某个 final step 设为 deterministic，可将对应 noise 置零。

**(iii) Classifier guidance。** 在 conditional graph $y\to x_0\to\cdots\to x_t\to x_{t+1}$ 中，给定 $x_t$ 后 $y$ 与 $x_{t+1}$ conditionally independent，即

$$
p(y\mid x_t,x_{t+1})=p(y\mid x_t).
$$

因此

$$
\begin{aligned}
p(x_t\mid x_{t+1},y)
&=\frac{p(x_t,x_{t+1},y)}{p(x_{t+1},y)}\\
&=\frac{p(x_t\mid x_{t+1})p(y\mid x_t)}
{p(y\mid x_{t+1})},
\end{aligned}
$$

which proves Eq. (5)。在固定 sampling step 中，$p(y\mid x_{t+1})$ 对 $x_t$ 是 constant，所以可以写成

$$
p(x_t\mid x_{t+1},y)=Z\,p(x_t\mid x_{t+1})p(y\mid x_t).
$$

下面用 column-vector convention：$x,\mu,g\in\mathbb R^d$，$\Sigma\in\mathbb R^{d\times d}$，并令

$$
\ell(x)=\log p_{y\mid x_t}(y\mid x;\phi),
\qquad
g=\nabla_x\ell(\mu).
$$

对 $x$ 在 $\mu$ 附近做 Taylor expansion：

$$
\ell(x)=\ell(\mu)+g^T(x-\mu)+e.
$$

Gaussian transition 的 log density 为

$$
\log p_{x_t\mid x_{t+1}}(x\mid x_{t+1};\theta)
=-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)+C_1.
$$

将 linear guidance term 与 Gaussian quadratic term 完成平方：

$$
\begin{aligned}
&-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)+g^T(x-\mu)\\
&=-\frac12(x-\mu-\Sigma g)^T\Sigma^{-1}
(x-\mu-\Sigma g)+\frac12g^T\Sigma g.
\end{aligned}
$$

因此

$$
\boxed{
\log\left(p_{x_t\mid x_{t+1}}(x\mid x_{t+1};\theta)
p_{y\mid x_t}(y\mid x;\phi)\right)
=\log\mathcal N(x;\mu+\Sigma g,\Sigma)+C+e.}
$$

若将 $g$ 写成 row vector，则同一 shift 写成 $\mu+g\Sigma$；两种写法只是 vector convention 不同，必须保持 dimensions 一致。

题面给出的 Hessian bound 是 **额外假设**：不能仅由 $\|\Sigma\|\to0$ 自动推出。假设在 $\mu$ 的某个 neighborhood 内 classifier log-probability twice differentiable 且

$$
\|\nabla^2\ell(u)\|\le k\|\Sigma^{-1}\|.
$$

同时需要该 neighborhood 内 $p_{y\mid x_t}(y\mid u;\phi)>0$，以便 $\log p$ 有定义（standard softmax classifier 通常满足）。由 continuity 可选取 $\delta>0$，使所有 $\|x-\mu\|<\delta$ 的 line segment 都留在该 neighborhood。Taylor theorem 的 Lagrange remainder 给出某个 segment 上的 $\xi$：

$$
e=\frac12(x-\mu)^T\nabla^2\ell(\xi)(x-\mu).
$$

利用题设 matrix norm 定义和 $|u^Tv|\le\|u\|\,\|v\|$，得到

$$
\begin{aligned}
|e|
&\le\frac12\|\nabla^2\ell(\xi)\|\,\|x-\mu\|^2\\
&\le\frac{k}{2}\|\Sigma^{-1}\|\,\|x-\mu\|^2\\
&\le k\|\Sigma^{-1}\|\,\|x-\mu\|^2.
\end{aligned}
$$

最后一步只是放宽常数 $k/2$ 到题目要求的 $k$，因此所需 bound 成立。
## [AI24F-3.1]

### Problem

3.1 (27 pts) Bob's Graph Neural Networks

#### 3.1.1 Background

Bob is a biology student who was deeply shocked upon learning that this year's Nobel Prize in Biology was awarded to Al rescarchers. As a result, he decided to switch to the field of Al. Recently, he has been fascinated by a particular type of neural network: Graph Neural Networks (GNNs). Here is a brief introduction of GNN's:

Graphs provide a powerful way to represent arbitrary relational structures between entities, More importantly, many natural objects, such as protein structures, biomolecules, and chemical compounds, are inherently graph-structured. Therefore, graphs are particularly suited for representing biological and chemical elements. To design a ncural network that can process such structures, we need to develop specialized frameworks, collectively known as Graph Neural Networks (GNNs).

#### 3.1.2 Introduction

The core component of GNNs is Message Passing, which will perform $K$ iterations. To start,
let's define some notations. A graph $G = (V, E)$ is the combination of a node set $V$ and a edge set $E$. $V$ contains $||V||$ nodes, while $E$ contains $||B||$ edges $(u, v)$, each edge links two node from $||V||$. For each node, it contains a feature $X_u\in R^d$, where $d$ is the feature dimension. During each message passing iteration in a GNN, a hidden feature $h_u^{(k)}$ is generated, representing the updated feature of node $u\in V$ in the $k$ iteration, based on the information aggregated from $u$'s graph neighborhood $N(u)$ (the set of nodes connected with $u$). In its most general form, a message passing update can be expressed as

$$
h_u^{(k)} = \Phi^{(k)}\left(h_u^{(k-1)}, \oplus_{v\in N(u)}\Psi^{(k)}(h_u^{(k-1)}, h_v^{(k-1)})\right)\\
= \Phi^{(k)}\left(h_u^{(k-1)}, \oplus_{v\in N(u)}\left(m_{u\to v}^{(k)}\right)\right)\\
= \Phi^{(k)}\left(h_u^{(k-1)}, m_u^{(k)}\right)
$$

where $\Phi^{(k)}$ (update function), $\Psi^{(k)}$ (message function) are arbitrary differentiable functions (e.g. neural network), $\oplus$ is an (aggregation operator), typically a nonparametric function e.g. summation or maximum. For notational simplicity, we use $m_{u\to v}^{(k)}=\Psi^{(k)}(h_u^{(k-1)}, h_v^{(k-1)})$ to denote the message from a sender node $v$ to receive node $u$, and $m_u^{(k)}$ to denote aggregated messages from all of $u$'s neighbors. The superscript $(k)$ on functions and $(k-1)$ is used to distinguish between different rounds of message passing. A single GNN layer may include $K$ rounds of message passing.

Message construction, aggregation and update can be considered the three main building blocks of a message passing layer. The initial embeddings at $k=0$ are set to the input feature of each node: $h_u^{(0)}=X_u\in R^d,\forall u\in V$. After $K$ iterations of message passsing, the feature $h_u^{(K)}$ of each node $u$ might node $u$ might encode all information relevant for the training objective, which may be used downstream application e.g. classification, regression or unsupervised learning.

#### 3.1.3 Perceptron GNNs

The general formulation above is quite abstract. Let's instantiate it concretely by considering a basic GNN message passing block, Perceptron, as below:

$$
h_u^{(k)} = \sigma\left(W_{self}^{(k)}h_u^{(k-1)} + W_{neigh}^{(k)}\sum_{v\in N(u)}h_v^{(k-1)}+b^{(k)}\right)
$$

where $W_{self}^{(k)}, W_{neigh}^{(k)}\in R^{d^{(k)}\times d^{(k-1)}}$ are trainable parameter matrices, $\sigma$ is an activate function (e.g. ReLU) and $b^{(k)}\in R^{d^{(k)}}$ is the trainable bias parameters.

Question 3.1(a) (6 pts): Please identify the function that instantiate the message function $\Psi^{(k)}$, the aggregation operator $\oplus$, and the update function $\Phi^{(k)}$.

#### 3.1.4 CNNs are GNNs

Actually, mcssage passing is a fairly general formalism. Let's now consider the convolutional flavor of massage passing. We may define that:

$$
h_u^{(k)} = \phi\left(h_u^{(k-1)}, \oplus_{v\in N(u)}\left(W^{(k)}h_v^{(k-1)}\right)\right)
$$

We can express our familiar 2D convolution layer as convolutional message passing on a graph. Consider an input $I\in R^{H\times W\times d^{(k-1)}}$, where $H\times W$ is the image size and $d^{(k-1)}$ is the input channels of the $k$-th layers of CNNs.

Question 3.1(b) (3 pts): Suppose the kernel size of CNNs is $h = 3,w = 3$, and the windows
stride step is 1. There is no padding. If we use Equation 6 to reformulate CNNs as GNNs.
what is the graph $G = (E,V)$ of CNNs ?

Question 3.1(c) (6 pts): If we use sigmoid as the activation function, based on your answer in Question (b), write down the definition of $\phi^{(k)}$, $\oplus$.

#### 3.1.5 Attention is All You Need

One of the main design methods for modern neural network is the attention mechanism, which has become the cornerstone of the popular Large Language Models (LLMs). Given feature sets $\{q_i\}_{i=1}^N,\{k_i\}_{i=1}^N,\{v_i\}_{i=1}^N$, where $q_i\in R^{D},k_i\in R^{D},v_i\in R^{D}$, the attention mechanism output:

$$
o_i=\sum_{j=1}^N\frac{sim(q_i,k_j)}{Z_i}v_j\quad s.t. \quad Z_i=\sum_{j=1}^Nsim(q_i,k_j)
$$

where sim is a measurement of the similarity betwcen two elements. Usually, people set $sim(x,y)=x^Ty$. The attention mechanism in Equation is called so because it uses the "query" feature $q_i$ of element $i$ to compare with a set of "key" features $\{k_j\}_{j=1}^N$. The similarity $sim(q_i, k_j)$ serves as the weight (attention) for the corresponding "value" $v_j$, which is then used to combine the values based on their relevance.

Question 3.1(d) (5 pts): Design a method to merge the attention mechanism above to GNNs to create a new type of GNNs called "Graph Attention Networks (GAT)".

Hint: You may refer to the general formulation of GNNs in Equation 2, 3, 4. There may be multiple solutions. You shouldn't hesitate for too long. Just write down one reasonable solution you think.

#### 3.1.6 Graph Anything Model

Through your analysis, Bob sees the power of GNNs. It seems that GNNs are a general network architecture that can encompass perceptrons, convolutional networks, attention-based networks, and more. However, he wonder when he should use GNNs.

Question 3.1(e) (7 pts): Do you think we should use GNNs all the time? Use a comparison with CNN's as an example and provide at least two reasons for your conclusion.

### Solution

**(a) Perceptron GNN。** 统一按“neighbor $v$ 向 receiver $u$ 发送 message”的方向理解题面记号。对给出的 perceptron layer，一种直接的 message-passing instantiation 是

$$
\Psi^{(k)}(h_u,h_v)=W_{neigh}^{(k)}h_v,
\qquad \oplus=\sum,
$$

以及

$$
\Phi^{(k)}(h_u,m)=
\sigma\left(W_{self}^{(k)}h_u+m+b^{(k)}\right).
$$

代入一般形式即可得到

$$
h_u^{(k)}=\Phi^{(k)}\left(h_u^{(k-1)},
\sum_{v\in N(u)}\Psi^{(k)}(h_u^{(k-1)},h_v^{(k-1)})\right),
$$

也就是题目给出的

$$
h_u^{(k)}=\sigma\left(W_{self}^{(k)}h_u^{(k-1)}
+W_{neigh}^{(k)}\sum_{v\in N(u)}h_v^{(k-1)}+b^{(k)}\right).
$$

这里 sum aggregation 对 unordered neighborhood 是 permutation invariant；center-node term 放在 update function 中。也可以把 center 看成带 self-loop 的 message，但必须保持同样的参数含义。

**(b) 用 GNN 表示 valid 3×3 CNN。** 对输入尺寸 $H\times W$、stride $1$、no padding 的 valid convolution，使用 tagged、disjoint 的两类节点：

$$
V_{in}=\{\operatorname{in}(r,c):1\le r\le H,\ 1\le c\le W\},
$$

$$
V_{out}=\{\operatorname{out}(r,c):2\le r\le H-1,\ 2\le c\le W-1\},
\qquad
V=V_{in}\mathbin{\dot\cup}V_{out}.
$$

输出 feature map 的空间尺寸是 $(H-2)\times(W-2)$，所以 $|V_{out}|=(H-2)(W-2)$；no padding 正是边界位置不产生 output 的原因。对每个 output node $\operatorname{out}(r,c)$ 和 offset $\delta_1,\delta_2\in\{-1,0,1\}$，加入有向 edge

$$
\operatorname{in}(r+\delta_1,c+\delta_2)
\longrightarrow
\operatorname{out}(r,c).
$$

因此每个 output node 接收其 3×3 receptive field 的 9 个 input nodes；消息方向是 **input 到 output**。若使用无向图记号，也必须额外说明聚合时采用这个 receiver-oriented direction，不能把边方向反写成 output 到 input。

**(c) CNN message aggregation 与 activation。** 令 $h_{\operatorname{in}(r,c)}$ 是 input feature，并用 $W_\delta$ 表示 relative offset $\delta=(\delta_1,\delta_2)$ 对应的 kernel matrix。对 output position $(r,c)$，定义

$$
m_{\operatorname{out}(r,c)}
=\bigoplus_{\delta_1,\delta_2\in\{-1,0,1\}}
W_{(\delta_1,\delta_2)}
h_{\operatorname{in}(r+\delta_1,c+\delta_2)},
\qquad
\bigoplus=\sum.
$$

若 output node 没有上一层的独立 self feature，使用 sigmoid activation 可以写为

$$
\phi^{(k)}(m)=\operatorname{sigmoid}(m+b).
$$

在保留一般 GNN 的 two-argument notation 时，也可写成

$$
\phi^{(k)}(h_{out},m)=\operatorname{sigmoid}(m+b),
$$

或在 output self feature 被使用时写成 $\operatorname{sigmoid}(W_{self}h_{out}+m+b)$。关键是 3×3 的九个 relative offsets 通常对应九个不同的 edge labels/parameters $W_\delta$；不能把它们误写成所有 edges 共享的单一 $W$。若把 center offset 从 neighborhood 中排除，则等价地将其 self contribution 写入 update：

$$
\phi(h,m)=\operatorname{sigmoid}(W_0h+m+b).
$$

**(d) 构造 Graph Attention Network。** 对每个 node $u$ 定义带 self-loop 的 neighborhood

$$
\widetilde N(u)=N(u)\cup\{u\}.
$$

先把 node feature 投影为 query、key、value：

$$
q_u=W_Qh_u,\qquad
k_v=W_Kh_v,\qquad
v_v=W_Vh_v.
$$

使用 scaled dot-product score，并只在 local neighborhood 上做 softmax：

$$
\alpha_{uv}=
\frac{\exp\left(q_u^\top k_v/\sqrt{d_k}\right)}
{\displaystyle\sum_{w\in\widetilde N(u)}
\exp\left(q_u^\top k_w/\sqrt{d_k}\right)},
\qquad v\in\widetilde N(u).
$$

聚合 attention-weighted messages 并更新 receiver：

$$
m_u=\sum_{v\in\widetilde N(u)}\alpha_{uv}v_v,
\qquad
h'_u=\sigma\left(W_Oh_u+W_mm_u+b\right).
$$

这就是一种 valid GAT layer；也可以使用 additive attention score 或 multi-head attention。Self-loop 保证 node 自身 feature 不会被邻居信息完全覆盖；softmax 的 normalization 使 weights 对邻居集合求和为 $1$，并且因为 sum/softmax 都是对集合操作，重新排列 $N(u)$ 的顺序不会改变 output（neighbor permutation invariance）。

**(e) 不应对所有任务都使用 GNN。** GNN 适合 input 本身是 irregular graph、edges 表示主要关系的任务，例如 molecular/protein relational structure；message passing 可以在不同 node 数量的 graph 上共享 parameters。对 image，规则 grid、local receptive field 和 translation structure 已经被 CNN 的 weight sharing 直接利用，通常更适合使用 highly optimized dense convolution。

至少有以下差异：

1. **Data geometry。** CNN 对规则网格有天然的 translation equivariance 和固定 local kernel；generic GNN 需要显式 graph/edge representation，无法自动获得同样高效的 grid locality。
2. **Computation cost。** $K$ 层 GNN 的 message passing 通常约为 $O(K|E|d)$（忽略具体 feature dimensions），还要存储和遍历 edges；CNN 在 dense image tensor 上可使用 highly optimized convolution kernels。把规则 image 硬改写成 GNN 往往增加 edge storage 与 aggregation overhead。
3. **Optimization limits。** 深层 GNN 可能出现 over-smoothing 或 over-squashing，远距离信息难以传播；这不是选择 CNN 时同样程度的主要问题。

因此 architecture 应匹配 data geometry 和 relational inductive bias；“GNN 能表达 CNN”只说明表达范围广，不代表任何任务都应该优先选择 GNN。
## [DL24F-1]

### Problem

1. T/F Questions (30*1 pt=30pts, wrong answer will lead to -1pt)

> Source note: The source header specifies 30 true/false questions, but the source file contains only statements 1--22. The missing statements are not reconstructed here.

1. This course has 3 TAs
2. In high dimension(e.g.1000), dict embedding is better than Gumbel softmax.
3. Skip connection is a common technique in neural network design, e.g. ResNet, DenseNet, Transformers.
4. Flamingo, gpt-4v, llava are LLMs that support interleaved images in texts.
5. There's no safety issue to use generative models as the things they generated are fake.
6. In normalizing flow, the term log p($z_0$) can be ignored in training since it is a constant.
7. AF has fast training speed and low inference speed, in contrast, IAF has fast inference speed and high traing speed.
8. In GAN training, we should first train the discriminator to make it converge, then train the generator.
9. Intuitively, methods like Adam, ADaGrad are making the learning rate different and disentangled in different dimension.
10. Intuitively, large $\beta$ in $\beta-VAE$ make the latent space disentangled.
11. Since we need bijection in normalizing flows, we can't use ReLU as activation function.
12. Although Nestrov Momentum have no convergence gurantee, it's commonly used in real training.
13. When training a CNN with batchnorm, it's equivalent to use batchsize 32 for one step and use batchsize 1 for 32 steps while accumulating the gradient.
14. SGD and GD have equal mean and variance in training.
15. In evaluation, batchnorm normalizes the input by the mean and variance of a batch.
16. LoRA makes it possible to do fine-tuning with limited GPU memory.
17. When batchsize is 1, batchnorm and layernorm are equivalent.
18. The likelihood is tractable in both normalizing flow and diffusion models.
19. When doing inpainting with VAE, we can just randomly mask out pixels and do generation.
20. EBM is hard to scale-up because the restriction of the model structure.
21. Gibbs Sampling is a special case of the MH algorithm, where the acceptance rate is always 1.
22. We want to fit a multimodal distribution by normal distribution and using KL loss function, but this results in collapsing to one mode. Change the loss function to JSD can fix this problem.

### Solution

题面标题写着 “30 T/F questions”，但当前来源只提供原编号 1--22；23--30 的 statements 没有给出，因此不凭空重构。下面的答案向量和逐题说明都沿用原题号。`Unknown` 表示现有材料不足以判定，`T*` 表示只在所写课程语境和假设下取真。

1. **Unknown（行政事实）**。这是关于班级配置的 administrative fact；给定题面和课程文件没有 TA 名单、课程公告或学期信息，所以无法由 Deep Learning 知识判断 “This course has 3 TAs”。考试若要求确定 T/F，应查课程公告，不能用技术知识猜测。

2. **T（限定为高维 discrete-latent 的通常工程比较）**。若 `dict embedding` 指从大小为 $K$ 的 codebook 直接 lookup 一个 embedding，而 Gumbel--Softmax 需要维护并对 $K$ 个 category logits 反向传播，则在 $K$ 很大时，前者通常只需一次 index lookup，计算和 memory cost 更低。这里的 “better” 是 implementation/task-dependent 的经验判断，不是无条件 theorem；$K$、hardware、temperature、是否需要 differentiable soft assignment，以及 codebook 是否覆盖真实 data 的 codes 都会影响结论。

3. **T（skip connection 的定义）**。Skip connection 让输入绕过一个或多个 transformation，与变换分支相加或拼接。例如 ResNet 使用

$$
y=F(x)+x,
$$

DenseNet 做 feature concatenation，Transformer sublayer 使用 residual addition。它提供较短的 gradient path，帮助深层网络优化；若 tensor shape 不匹配，通常先加 projection 或 linear layer 对齐形状。

4. **T（按课程术语和模型版本限定）**。Flamingo、GPT-4V 和 LLaVA 都是能联合处理 visual input 与 language 的 multimodal language/vision-language models；在本题语境中，“support interleaved images in texts” 指 image 和 text 可以交错作为 context 输入。不同 model version 的 image 数量、位置、resolution 和 interface format 可能不同，因此不能把该判断扩展成所有产品接口都满足完全相同的 specification。

5. **F（synthetic 不等于 risk-free）**。Generated output 虽然不是直接复制的原始观测，仍可能造成 misinformation、bias、privacy leakage、copyright infringement、fraud 或其他 misuse。Safety risk 取决于 model、data、deployment 和 use case，不会因为内容是 fake 就自动消失。

6. **F（flow 的换元公式）**。对 $x=f_\theta(z)$，精确对数似然为

$$
\log p_\theta(x)=\log p_Z\!\left(f_\theta^{-1}(x)\right)+\log\left|\det J_{f_\theta^{-1}}(x)\right|.
$$

虽然基分布 $p_Z$ 的形式固定，但 $z_0=f_\theta^{-1}(x)$ 随参数 $\theta$ 改变，因此 $\log p_Z(z_0)$ 通常对训练有梯度，不能当作常数删掉。只有在某个与参数无关的固定 $z_0$ 上评价时才可称其为常数；这不是 normalizing-flow 训练的情形。

7. **T（通常的 AF/IAF 方向约定）**。Autoregressive Flow（AF）在给定观测 $x$ 时可并行计算各维条件参数和 log-determinant，因而密度评估/训练较快，但从基变量采样往往要按维度顺序生成，推理较慢。Inverse Autoregressive Flow（IAF）把易并行的方向放在采样，使生成较快，却让反向密度评估带有顺序依赖。掩码网络的具体实现可能改变常数开销，但题目所述的训练--推理权衡是标准结论。

8. **F（GAN 的交替博弈）**。GAN 通常在每轮交替更新判别器和生成器，判别器只需在当前生成器附近提供有用梯度；把判别器先训练到完全收敛并不是一般要求。若判别器在假样本上输出接近 $0$，原始 minimax 生成器目标的 sigmoid 梯度会饱和而变小，生成器反而难以学习；非饱和生成器损失可以缓解该问题，但仍不意味着应先把判别器永久训练到收敛。

9. **T（只按优化器的字面含义）**。AdaGrad 的典型更新为 $\theta_i\leftarrow\theta_i-\eta g_i/(\sqrt{\sum_{s\le t}g_{s,i}^2}+\epsilon)$，RMSProp/Adam 也为每个坐标维护不同的二阶梯度尺度，因此不同参数维度有不同的有效步长。这里的 “disentangled” 只能理解为坐标级学习率被分开调节；它不表示 Adam 或 AdaGrad 自动学出了语义上 disentangled 的潜表示。

10. **T（$\beta$-VAE 的经验趋势）**。$\beta$-VAE 常用目标

$$
\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\beta\,KL\!\left(q_\phi(z\mid x)\,\|\,p(z)\right).
$$

增大 $\beta$ 提高独立先验正则的相对权重，通常会压低潜变量间的统计耦合并促进因子化表示，所以按题面 “intuitively” 可判真。但这不是严格的语义因素分离保证：过大的 $\beta$ 会损害重建质量、降低信息容量，甚至导致 posterior collapse，结果还取决于数据和训练设置。

11. **F（可逆性只约束 principal transform）**。Normalizing flow 要求 overall mapping 是 bijection 且 Jacobian 可计算，但 coupling layer 中生成 scale/shift 的 conditioner network 不需要 invertible。例如 RealNVP 可写为

$$
y_a=x_a,\qquad y_b=x_b\odot\exp s(x_a)+t(x_a),
$$

其中 $s$、$t$ 的 subnetwork 完全可以使用 ReLU；只有直接位于被求逆 principal path 上的 activation 才需要满足相应 invertibility constraint。

12. **T*（scope-dependent）**。Nesterov momentum 在 smooth convex 或 strongly convex objective 上有标准 convergence rate，但对一般 non-convex deep network 没有 “必然达到 global optimum” 的统一 guarantee。它仍被广泛用于 practical training，因为经验上可加速下降并改善 optimization。因此按题目把 “no convergence guarantee” 理解为没有一般 non-convex global-optimum guarantee 时取真；若把命题理解为“在所有数学假设下完全没有任何 convergence result”，则题面缺少范围条件。

13. **F（BatchNorm statistics 不能由 gradient accumulation 替代）**。BatchNorm 在每次 forward 中按当前 mini-batch 计算 mean/variance，并更新 running statistics。一次 batch size 32 的 normalization 使用 32 个样本的共同统计量；改成 32 次 batch size 1，即使最后累加 gradients，每次 forward 仍使用不同 statistics，得到不同 activations 和 running mean/variance，因此训练不等价。除非另行实现跨 step 的 synchronized statistics，否则不能这样替换。

14. **F（mean 可相同但 variance 通常不同）**。给定 parameters 和完整 dataset，full-batch GD gradient 是 deterministic，conditional variance 为零；随机抽取 mini-batch 的 SGD gradient 通常是 full gradient 的 unbiased 或近似 unbiased estimator，但具有 sampling noise 和非零 variance。只有所有 sample gradients 完全相同或 batch 覆盖 full dataset 等特殊情形才可能方差也相同，所以 “equal mean and variance” 不是一般结论。

15. **F（training/evaluation mode 不同）**。Training mode 下 BatchNorm 使用当前 batch 的 mean/variance；evaluation mode 下通常冻结并使用 training 期间累计的 running mean 和 running variance，使同一个 input 的输出不依赖 evaluation batch 中的其他 samples。若把 layer 错留在 training mode，才会重新使用当前 batch statistics，那不是标准 evaluation behavior。

16. **T（LoRA 的 low-rank adaptation 节省 memory）**。LoRA 冻结 pretrained weight $W$，只学习

$$
\Delta W=BA,
$$

其中 rank $r$ 远小于原矩阵的 dimensions。可训练 parameters 从约 $d_{out}d_{in}$ 降至

$$
r(d_{out}+d_{in}),
$$

对应的 gradients 和 optimizer states 也大幅减少，因此在 limited GPU memory 下更容易 fine-tune。冻结 backbone 不代表 activations 或 forward-computation memory 完全为零。

17. **F（normalization axes 不同）**。BatchNorm 通常跨 batch（CNN 中还跨 spatial positions）统计每个 channel；LayerNorm 则在单个 sample 内对 feature dimensions 做统计。batch size 为 1 时，BatchNorm 的统计可能退化或仍包含 spatial positions，而 LayerNorm 仍对该 sample 的 feature vector 归一化；二者的 aggregation set、mean/variance 和 affine parameters 都不同，不能因此认为等价。

18. **F（区分 exact likelihood 与 ELBO）**。Normalizing flow 在 mapping 可逆且 Jacobian 可计算时，使用 change-of-variables 直接得到 exact likelihood。标准 diffusion model 通常训练 noise-prediction、score objective 或 variational lower bound（ELBO）；data marginal likelihood 还需要 ELBO、离散求和近似，或 continuous model 的 numerical ODE 等额外计算。若把 “tractable” 宽泛地理解成“有一个可优化的 lower bound”，会改变题意；按标准的 direct exact-likelihood reading，不能说 flow 和 diffusion 都具备同一种 tractable likelihood。

19. **F（vanilla VAE 不是自动的 inpainting model）**。仅在 test time 随机 mask pixels，再把带洞 image 输入一个按完整 image 训练的 vanilla VAE，不能保证 decoder 尊重 observed pixels，也不能保证正确填补 missing region。要做 inpainting，通常需要用 random masks 训练 encoder/decoder，把 mask 与 observed pixels 作为 conditioning information，或使用专门的 masked/conditional VAE 以及相应 reconstruction loss；“just mask and generate”遗漏了这一 training condition。

20. **F（EBM 的 scaling bottleneck 不是 model structure restriction）**。Energy-based model 可以用相当 flexible 的 neural architecture 定义 energy $E_\theta(x)$，其概率为

$$
p_\theta(x)=\frac{\exp(-E_\theta(x))}{Z_\theta}.
$$

主要困难来自 partition function $Z_\theta$ 通常无法 tractably 计算，以及 negative phase 需要 MCMC/Langevin 等 sampling，导致 training 和 inference cost 很高；这与“模型结构只能很受限”不是一回事。

21. **T（在 usual assumptions 下，Gibbs 是 MH 特例）**。更新 coordinate $x_i$ 时，若 proposal 使用目标分布的 exact full conditional

$$
q(x_i\mid x_{-i})=\pi(x_i\mid x_{-i}),
$$

则 Metropolis--Hastings ratio 中的 target-density 与 proposal-density terms 会抵消，acceptance probability 为 $1$（前提是 full conditional 可采样且满足 support 条件）。但 Gibbs chain 仍可能 mixing 很慢；acceptance rate 为 $1$ 不等于 samples independent，也不等于快速 convergence。

22. **F（KL direction 与 JSD 的限制）**。若拟合目标 $p_{data}$，forward

$$
KL(p_{data}\|q)
$$

通常会惩罚遗漏任一真实 mode，具有 mode-covering 倾向；reverse

$$
KL(q\|p_{data})
$$

则更容易 mode-seeking。JSD 是 symmetric 且 bounded 的 divergence，但把 loss 换成 JSD 并不能在所有 models、optimizers 或 finite-sample settings 下保证消除 mode collapse，因此原题无条件的 “can fix” 过强，应判 **F**。

## [DL24F-2]

### Problem

2. Short Response Questions(2pts+(4+2)pts+2pts=10pts)

1. After training a VQ-VAE, can we sample the latent $z$ from a uniform distribution and do generation? If not, what should we do?

2.
(1) Suppose we have a dataset with labels $\{x_i,y_i\}$, show how can we use these data to train a conditioned VAE and GAN.

(2) Suppose we have another dataset without labels, show the training process now for VAE and GAN using both the labels and unlabeled data.

3. Suppose you trained a LLM and put it weight on the internet. Somebody just downloaded it and do small modification, saying it's his model. How can you show the plagiarization? (Hint: small modification means adding small Gaussian to the weights, or do neuron permutation that don't affect the result. We can assume that he didn't do any training on the model.)

### Solution

1. **VQ-VAE prior：不能直接 uniform sampling。** 训练好的 VQ-VAE 并不会自动在离散 code indices 上诱导 uniform distribution。令

$$
v=E_{VQ}(x)
$$

表示 training example 提取出的 code sequence；VQ-VAE 的 reconstruction、codebook 和 commitment losses 只保证表示与重建相关，不保证每个 code 或每种 code sequence 的 empirical frequency 相同。因此直接从 uniform distribution 采样，可能大量取到 training data 中从未出现的 codes 或不自然的 code combinations，decoder 没有质量保证。

应先 freeze 已训练的 VQ-VAE，再在 training set 的 code sequences 上另训一个 prior $p_\eta(v)$，例如 autoregressive Transformer。对序列长度为 $L$ 的 codes，可以最小化

$$
\mathcal L_{prior}(\eta)=-\sum_i\sum_{t=1}^{L}\log p_\eta(v_{i,t}\mid v_{i,<t}).
$$

生成时先采样 $v\sim p_\eta$，再 lookup 对应的 code vectors，并送入 frozen VQ-VAE decoder。只有在能够额外确认 learned code distribution 确实 uniform 时，uniform sampling 才有依据；一般不能作此假设。

2(1). **Labeled data：训练 conditional VAE 和 cGAN。** 对每个 labeled pair $(x,y)$，把 condition $y$ 同时提供给 encoder 和 decoder，使用

$$
q_\phi(z\mid x,y),\qquad p_\theta(x\mid z,y),\qquad p(z\mid y),
$$

其中 prior 常取与 $y$ independent 的 $\mathcal N(0,I)$。通过 reparameterization trick 从 $q_\phi(z\mid x,y)$ 采样，并最小化 negative conditional ELBO

$$
\mathcal L_{\mathrm{CVAE}}(x,y)
=-\mathbb E_{q_\phi(z\mid x,y)}\log p_\theta(x\mid z,y)
+KL\!\left(q_\phi(z\mid x,y)\,\|\,p(z\mid y)\right).
$$

这等价于最大化 reconstruction term 减去 KL regularization；若 prior 设为 fixed $\mathcal N(0,I)$，其参数不需要训练。

对于 conditional GAN，generator 使用 $G_\theta(z,y)$，discriminator 使用 $D_\psi(x,y)\in(0,1)$。判别器把真实配对 $(x_i,y_i)$ 与生成配对 $(G_\theta(z,y),y)$ 区分开，可以写为

$$
\max_\psi\; \mathbb E_{(x,y)\sim p_{data}}\log D_\psi(x,y)
+\mathbb E_{z\sim p(z),\,y\sim p(y)}
\log\bigl(1-D_\psi(G_\theta(z,y),y)\bigr).
$$

Generator 可以最小化对应的 minimax objective，也可以使用更常见的 non-saturating loss

$$
-\mathbb E_{z,y}\log D_\psi(G_\theta(z,y),y).
$$

生成时的 $y$ 可以从 empirical class prior 采样，也可以由用户指定目标 condition。

2(2). **Labeled plus unlabeled data：VAE 的半监督训练。** 对 unlabeled example $x$，不能把未知 label 当作固定常数；应引入 label posterior $q_\phi(y\mid x)$，并对离散 labels marginalize。一个适用于离散 $y$ 的 unlabeled ELBO 为

$$
\mathcal L_u(x)=\sum_y q_\phi(y\mid x)\left[
\mathbb E_{q_\phi(z\mid x,y)}\log p_\theta(x\mid z,y)
-KL\!\left(q_\phi(z\mid x,y)\,\|\,p(z\mid y)\right)\right]
-KL\!\left(q_\phi(y\mid x)\,\|\,p(y)\right).
$$

这里采用 maximize ELBO 的 convention。对 labeled example，继续最大化已观测 $y$ 的 conditional ELBO；可额外加入 supervised classification term $+\lambda\log q_\phi(y\mid x)$。等价地，若统一最小化 negative ELBO，则对应加入 cross-entropy $\lambda[-\log q_\phi(y\mid x)]$。最后把 labeled 和 unlabeled objectives 按数据集样本相加（必要时设置权重）进行 joint training。

**Semi-supervised cGAN。** 可让 discriminator 输出 $K+1$ 个 classes：$1,\ldots,K$ 表示 $K$ 个真实类别，第 $K+1$ 类表示 fake。训练信号应区分三种数据：

- labeled real $(x,y)$：训练 discriminator 把 $x$ 判为其正确 real category $y$；
- unlabeled real $x$：训练其属于任一 real class，例如使用 aggregate probability $\sum_{k=1}^{K}D_k(x)$，不能把它们全部标为 fake；
- generated sample $G_\theta(z,y)$：训练其属于 fake class $K+1$。

Generator 则试图让 generated samples 被判为某个 real category（可按 sampled condition $y$ 约束目标类别），从而同时利用 labeled 和 unlabeled real data。

3. **Plagiarism test：使用预先承诺的 secret fingerprint。** 逐元素比较 public weights 不是可靠方法：小 Gaussian perturbation

$$
\widetilde W=W+\Delta W
$$

会改变每个参数但通常保留相近的 function；hidden-neuron permutation 甚至可以在不改变 function 的情况下改变权重排列。因此应在模型 release 前构造 secret challenge--response fingerprint：选取固定的 secret inputs $\{u_r\}_{r=1}^{m}$，记录原模型的 outputs（可同时记录若干 intermediate activations），并对该记录做 cryptographic commitment，附带 timestamp 和可信的 release/provenance record。

面对 suspect model $\widetilde F$，先处理 hidden-neuron permutations，例如匹配 neurons，或使用 permutation-invariant statistics；随后在相同 secret inputs 上比较 outputs/activations。可以计算

$$
\mathrm{err}(\widetilde F,F)=\frac1m\sum_{r=1}^{m}
\|\widetilde F(u_r)-F(u_r)\|^2.
$$

若可疑模型只做了小 perturbation 且没有进一步 training，network continuity 给出对合适的 network-dependent constant $L_u$ 的界

$$
\|\widetilde F(u)-F(u)\|\le L_u\|\Delta W\|,
$$

所以它在许多 secret challenges 上的 responses 应保持接近原模型；一个 independent model 同时匹配足够多的 secret responses 的概率通常很低。Neuron permutation 可能使 $F$ 完全不变，因此 exact weight equality 不能作为 plagiarism test。若发布前没有保存 secret fingerprint 或可信 provenance record，之后只能提供 statistical similarity evidence，不能仅凭公开权重严格证明 plagiarism。

## [DL24F-3]

### Problem

3. Back Propagation of Attention (2pts+4pts+3pts=9pts)

Suppose $x_i(1\le i \le n)$ are inputs of d-dimension and the q-k-v vectors are calculated by $q_i = W_Q x_i$, $k_i = W_K x_i$, $v_i = W_V x_i$. The attention weight is $\alpha_{ij}=\frac{\exp(q_i^Tk_j)}{\sum_t\exp(q_i^Tk_t)}$, and $y_i=\sum_j \alpha_{ij} v_j$. Let $L$ be a scalar loss function.

> Source note: The source writes the output and first given gradient with index $j$; the indexed form above uses the consistent query index $i$ and explicit summation over keys.

> Source note: The source labels all three subparts below as `1.`; those labels are retained verbatim.

1. Compute $\frac {\partial L}{\partial v_i}$ and $\frac {\partial L}{\partial \alpha_{ij}}$, given $\frac {\partial L}{\partial y_i}$
1. Compute $\frac {\partial L}{\partial q_i}$ and $\frac {\partial L}{\partial k_i}$, given $\frac {\partial L}{\partial \alpha_{ij}}$
1. Compute $\frac {\partial L}{\partial W_Q}$, $\frac {\partial L}{\partial W_V}$ and $\frac {\partial L}{\partial W_K}$, given $\frac {\partial L}{\partial q_i},\frac {\partial L}{\partial k_i},\frac {\partial L}{\partial v_i}$

### Solution

题面把三个小问都标成 `1.`；以下按出现顺序标为 `1(a)`、`1(b)`、`1(c)`。采用 column-vector convention，记

$$
g_i=\frac{\partial L}{\partial y_i},\qquad
b_{ij}=\frac{\partial L}{\partial\alpha_{ij}},\qquad
s_{ij}=q_i^Tk_j.
$$

下面默认 loss 没有通过其他路径直接依赖 $q,k,v$；若存在额外路径，应把对应 gradient 加回最终结果。

1(a). **Gradients with respect to $v_i$ and $\alpha_{ij}$.** 因为

$$
y_r=\sum_{j=1}^{n}\alpha_{rj}v_j,
$$

每个 value $v_j$ 会被所有 query rows 使用，所以其 gradient 必须对 query index $r$ 求和；而 $\alpha_{ij}$ 只出现在第 $i$ 个 output 中。于是

$$
\frac{\partial L}{\partial v_j}
=\sum_{r=1}^{n}\alpha_{rj}g_r,
\qquad
\frac{\partial L}{\partial\alpha_{ij}}
=g_i^Tv_j.
$$

将第一式中的 $j$ 替换为 $i$，即可得到题目要求的

$$
\frac{\partial L}{\partial v_i}=\sum_{r=1}^{n}\alpha_{ri}g_r.
$$

1(b). **Gradients with respect to $q_i$ and $k_i$.** 对固定 query $i$，$\alpha_i$ 是 logits $s_i$ 的 row-wise softmax。softmax Jacobian 为

$$
\frac{\partial\alpha_{i\ell}}{\partial s_{ij}}
=\alpha_{i\ell}\bigl(\mathbf 1_{\ell=j}-\alpha_{ij}\bigr).
$$

因此不能只保留同一个 $j$ 的 $\partial L/\partial\alpha_{ij}$；同一 query row 中不同 keys 通过 softmax denominator 相互耦合。按 chain rule，

$$
\frac{\partial L}{\partial s_{ij}}
=\sum_{\ell=1}^{n}b_{i\ell}
\alpha_{i\ell}\bigl(\mathbf 1_{\ell=j}-\alpha_{ij}\bigr)
=\alpha_{ij}\left(b_{ij}-\sum_{\ell=1}^{n}\alpha_{i\ell}b_{i\ell}\right).
$$

令

$$
e_{ij}:=\frac{\partial L}{\partial s_{ij}}
=\alpha_{ij}\left(b_{ij}-\sum_{\ell=1}^{n}\alpha_{i\ell}b_{i\ell}\right).
$$

由于 $s_{ij}=q_i^Tk_j$，双线性微分给出

$$
\frac{\partial L}{\partial q_i}=\sum_{j=1}^{n}e_{ij}k_j,
\qquad
\frac{\partial L}{\partial k_i}=\sum_{r=1}^{n}e_{ri}q_r.
$$

第二个式子必须对所有 query $r$ 求和，因为同一个 $k_i$ 会出现在 attention matrix 的每一行。

1(c). **Gradients with respect to $W_Q,W_V,W_K$.** 由

$$
q_i=W_Qx_i,\qquad k_i=W_Kx_i,\qquad v_i=W_Vx_i,
$$

每个 linear map 的 parameter gradient 是 vector gradient 与 input transpose 的 outer product，再对所有 positions 求和：

$$
\frac{\partial L}{\partial W_Q}
=\sum_{i=1}^{n}\frac{\partial L}{\partial q_i}x_i^T,
\qquad
\frac{\partial L}{\partial W_V}
=\sum_{i=1}^{n}\frac{\partial L}{\partial v_i}x_i^T,
\qquad
\frac{\partial L}{\partial W_K}
=\sum_{i=1}^{n}\frac{\partial L}{\partial k_i}x_i^T.
$$

若 query/key/value width 为 $d$，materialize attention weights 时，forward 和 backward 的 attention contractions 时间复杂度为 $O(n^2d)$，memory complexity 为 $O(n^2+nd)$。以上公式采用 column-vector convention；若采用 row-vector convention，则相应 outer products 需要转置。

## [DL24F-4]

### Problem

4. The State-Space Model(2pts+2pts+2pts+3pts=9pts)

Let a state-space model defined as $h_t=Ah_{t-1}+Bx_t, y_t=Ch_t$, where $x_t$ are **scalar** inputs, and $B$ be $d\times 1$ matrix, $A$ is a $d\times d$ matrix, $C$ is a $1\times d$ matrix. For simplicity $h_{-1}$=**0**.

1. Compute $y_T$ respect to $A,B,C,\{x_t\}$
2. To reduce to computational complexity to calculate the power of $A$, we want a new parameter $h_t=Dh_{t-1}+\tilde{B}x_t, y_t=\tilde{C}h_t$ where $D$ is a diag. matrix. If $A$ can be diagnolized as $V^{-1}DV$, show that there exist $\tilde{B},\tilde{C}$ such that the new model is equivalent to the previous one.
3. Show that this model can do the copy task: make $y_{t+k} = x_t$, where $k$ is small compared to $d$,(for simplicity, let k=3). structure and each update should remain linear time.
4. Show that this model can do the restrict copy task: The input sequence is $(x_0,x_1,x_2,x_3,x_4,4,...,4,x_T=5,x_{T+1}=5,x_{T+2}=5,x_{T+3}=5,x_{T+4}=5)$. $T$ is unknown to the model. The task is to make $ y_{T+i}=x_i(i=0,1,2,3,4) $ Show the design of the model, you can do small modification, but should remain the structure and each update should remain linear time.

### Solution

以下保留四个小问的顺序。第 3 问的 copy construction 使用原始 sparse state transition $A$；它不等同于第 2 问通过 similarity transform 得到的严格 diagonal matrix $D$。第 4 问采用题目允许的 input-dependent controller modification。

1. **展开 $y_T$ 并求对 $A,B,C,\{x_t\}$ 的 derivatives。** 由 $h_{-1}=0$ 反复代入得到

$$
h_T=\sum_{t=0}^{T}A^{T-t}Bx_t,
\qquad
y_T=C\sum_{t=0}^{T}A^{T-t}Bx_t.
$$

令 $m=T-t$。矩阵幂的 differential 为

$$
d(A^m)=\sum_{r=0}^{m-1}A^r(dA)A^{m-1-r}.
$$

由于 output 是 scalar，gradient 可以写为

$$
\nabla_C y_T=h_T^T,
\qquad
\nabla_B y_T=\sum_{t=0}^{T}x_t(A^{T-t})^TC^T,
\qquad
\frac{\partial y_T}{\partial x_t}=CA^{T-t}B.
$$

对 $A$ 使用上述 matrix-power differential，得到

$$
\nabla_A y_T
=\sum_{t=0}^{T}x_t\sum_{r=0}^{T-t-1}
(A^r)^TC^TB^T(A^{T-t-1-r})^T.
$$

当 $t=T$ 时，最新输入在到达 $y_T$ 前没有经过 $A$，因此对应的 inner sum 为空。这里 $x_t$ 是 scalar、$B$ 是 $d\times1$、$C$ 是 $1\times d$，上述 outer-product 维度与 $A,B,C$ 一致。

2. **通过 similarity transform 对角化。** 令 transformed state

$$
\widetilde h_t=Vh_t.
$$

若 $A=V^{-1}DV$，则

$$
\widetilde h_t=Vh_t
=VAh_{t-1}+VBx_t
=D\widetilde h_{t-1}+(VB)x_t.
$$

同时

$$
y_t=Ch_t=CV^{-1}\widetilde h_t.
$$

所以取

$$
\widetilde B=VB,
\qquad \widetilde C=CV^{-1}
$$

即可得到与原模型对每个 input sequence 具有完全相同 output 的 diagonal-state model；若 $\widetilde h_{-1}=0$，初始状态也保持一致。一般 dense $A$ 的 state multiplication 每步为 $O(d^2)$，diagonal $D$ 只需逐坐标乘法，每步为 $O(d)$；预先求 eigenvector matrix $V$ 的成本是 separate preprocessing cost，不计入每个 time step。

3. **Copy task：使用 sparse shift register。** 假设 $d\ge k+1$，令 $e_j$ 为 standard basis，并使用原始 sparse transition $A$：

$$
A e_j=e_{j+1}\quad(1\le j\le k),
\qquad B=e_1,
\qquad C=e_{k+1}^T,
$$

其余 entries of $A$ 为 zero。这样在 negative-index inputs 取 zero 时，更新后的 state 为

$$
h_t=(x_t,x_{t-1},\ldots,x_{t-k},0,\ldots,0)^T,
\qquad y_t=x_{t-k},
$$

因此直接得到 $y_{t+k}=x_t$。例如 $k=3$ 时，active four-dimensional block 为

$$
A=\begin{bmatrix}0&0&0&0\\1&0&0&0\\0&1&0&0\\0&0&1&0\end{bmatrix},\quad
B=\begin{bmatrix}1\\0\\0\\0\end{bmatrix},\quad
C=\begin{bmatrix}0&0&0&1\end{bmatrix}.
$$

这个构造是 structured nilpotent shift register，实际只访问 $k$ 条 nonzero subdiagonals，所以每步 update 为 $O(k)\subseteq O(d)$，而不是 dense multiplication 的 $O(d^2)$。它使用的是原始 sparse $A$，不能把它描述成第 2 问的严格 diagonal $D$。严格 diagonal system 的 impulse response 通常只是若干 exponential sequences 的 linear combination，不能对任意长度 sequence 实现 exact finite delay。若只要求 bounded finite horizon，可以使用 cyclic shift，再通过 Fourier transform 将其 diagonalize；得到的是 finite-window、periodic delay representation，而不是无限序列上的一般 exact delay。

4. **Restricted/selective copy：加入 input-driven controller。** 固定的 input-independent LTI recurrence 只能实现固定 convolution，不能在未知长度的 $4$ 区间内保留前五个任意 values，并在观察到 delimiter $5$ 后才开始按顺序读出。因此使用题目允许的 small modification：由 finite-state controller 根据当前 input 选择 sparse transition。约定 controller 先读取 $x_t$，再选择 transition 并更新 $h_{t+1}$；在 marker time，output 读取 marker 覆盖前保存的 memory。

写成

$$
h_{t+1}=A(u_t)h_t+B(u_t)x_t,
\qquad y_t=C(u_t)h_t,
$$

其中 controller state $u_t$ 包含 `WRITE`、`WAIT`、`READ`。在 $h$ 中放入五维 memory $m$，令 $e_0,\ldots,e_4$ 是其 one-hot coordinates。处于 `WRITE` 且当前 position 为 $j=0,\ldots,4$ 时，执行

$$
m_{t+1}=(I-e_je_j^T)m_t+e_jx_t,
$$

并将 write counter 加一。写完第五个 value 后进入 `WAIT`；在 `WAIT` 中遇到 input $4$ 时保持 $m$ 不变。第一次在未知时间 $T$ 观察到 input $5$ 时，controller 切换到 `READ`，设置 one-hot read pointer $r_T=e_0$，并让

$$
y_T=e_0^Tm_T=x_0.
$$

接下来保持 $m$ 不变，依次输出

$$
y_{T+i}=e_i^Tm_T=x_i,\qquad i=0,1,2,3,4,
$$

并用 shift operator 更新 pointer：

$$
r_{T+i+1}=Sr_{T+i},
\qquad Se_i=e_{i+1}\quad(i<4).
$$

输出五个 values 后可以 output zero 或进入 end state。controller 必须让 marker transition 优先于普通 input update，使得 delimiter value $5$ 不被写入 memory；这正是 $y_T$ 读取 $x_0$ 而不是 marker 的原因。这里假设 $4,5$ 是保留的 delimiter tokens，不会与 prefix data values 混淆；若 delimiter 也可能是合法数据，则需要额外 delimiter token 或 explicit mask。

每个 selected matrix 都是 sparse 的，每步只做有限次 memory write、保持或 pointer shift，因此每步至多触碰 $O(d)$ 个 state coordinates，完整 sequence scan 为 $O(dT)$，在 fixed state width 下对 sequence length 是 linear time。

## [DL24F-5]

### Problem

5. Mutual Information and VAE/GAN (3pts+1pts+2pts+2pts+2pts=10pts)

The mutual information is defined as
$$
I(X,Z)=\sum_{x,z} p(X=x,Z=z)\log \left(\frac{p(X=x,Z=z)}{p(X=x)p(Z=z)}\right)
$$
(It's just the definition on the exam paper, but later it will use the mutual information of continuious case.)

1. Consider a VAE, where $p_{data}$ is the data distribution and $z$ is the latent variable. Let $E(z|x)$ be the encoder distribution. Prove: If $x \sim p_{data}$, $z \sim E(z|x)$, then $I(X,Z)\le \mathbb{E}_{x\sim p_{data}} KL(E(z|x)||R(z))$, where $R$ denote the standard normal distribution.

2. Suppose we are doing Lagrange form on training. Deduce the training objective. (comment: I don't fully understand this question, so it may be wrong)

3. Consider a GAN, prove that the optimal discriminator will output possiblity $D_{\phi}^*(x) = \frac{p_{data}(x)}{p_{data}(x)+p_{\theta}(x)}$.

4. Prove that when the discriminator is too strong, the generator will face the issue of gradient vanishing. You can assume that $D_{\phi}(x)=\sigma(D_{\phi}'(x))$, where $\sigma$ is the sigmoid function, and $D_{\phi}'(x)$ << 0.
The generator loss is $\mathbb{E}_{z\sim N(0,1)} \log D_{\phi}(G_{\theta}(z))$

5. To deal with the issue above, we want to make the discriminator don't achieve 100% accuracy(say 70%). Use mutual information to modify the training objective, and explain your loss function and training procedure.

### Solution

1. **Mutual-information upper bound。** 由 data distribution 和 encoder $E_\phi(z\mid x)$ 诱导 joint distribution

$$
q(x,z)=p_{data}(x)E_\phi(z\mid x),
\qquad q(z)=\int q(x,z)\,dx
$$

（离散情形把 integral 换为 sum）。因此对 continuous 或 discrete variables 都有

$$
I(X;Z)=\mathbb E_{x\sim p_{data}}
KL\bigl(E_\phi(z\mid x)\,\|\,q(z)\bigr).
$$

将 standard normal reference distribution $R(z)$ 插入 logarithm：

$$
\begin{aligned}
\mathbb E_x KL(E_\phi(z\mid x)\|R)
&=\mathbb E_{x,z}\log\frac{E_\phi(z\mid x)}{q(z)}
 +\mathbb E_{x,z}\log\frac{q(z)}{R(z)}\\
&=I(X;Z)+KL(q(z)\|R(z))\\
&\ge I(X;Z).
\end{aligned}
$$

最后一步使用 KL divergence 的 non-negativity。只要这些 divergence well-defined，上式证明题目不等式；若出现不可积情形，则按 extended-value interpretation 理解。

2. **Information-budget 下的一种 Lagrangian 推导。** 题面没有给出具体 constraint constant 或明确 training objective，因此下面声明一种自然的 information-bottleneck/VAE interpretation：在重建质量和 latent information 之间加入 budget

$$
\max_{\theta,\phi}\quad
\mathbb E_{x\sim p_{data},\,z\sim E_\phi(z\mid x)}
\log p_\theta(x\mid z)
\quad\text{s.t.}\quad I(X;Z)\le C.
$$

对应的 Lagrangian（$\lambda\ge0$）为

$$
\mathcal J(\theta,\phi,\lambda)
=\mathbb E\log p_\theta(x\mid z)
-\lambda\bigl(I(X;Z)-C\bigr).
$$

利用第 1 问的可计算 upper bound，可得到一个 beta-VAE 型 maximize objective：

$$
\max_{\theta,\phi}\quad
\mathbb E_{x,z}\log p_\theta(x\mid z)
-\beta\,\mathbb E_{x\sim p_{data}}
KL\bigl(E_\phi(z\mid x)\,\|\,R(z)\bigr).
$$

等价的 minimization loss 是

$$
\mathcal L_{\beta\text{-VAE}}
=-\mathbb E_{x,z}\log p_\theta(x\mid z)
+\beta\,\mathbb E_x KL\bigl(E_\phi(z\mid x)\,\|\,R\bigr).
$$

这里 $\beta$ 是 information penalty/Lagrange weight；$\beta=1$ 时得到 standard VAE 形式的一种特例（结合通常的 prior interpretation）。由于题目第 2 问未指定 $C$ 或 multiplier，不能声称这是唯一推导；考试作答应先说明该 interpretation。

3. **Optimal discriminator。** 固定 generator（因此固定 $p_\theta$）后，GAN value function 可以按 $x$ 分解：

$$
V(D)=\int\left[p_{data}(x)\log D(x)
+p_\theta(x)\log(1-D(x))\right]dx.
$$

对每个 $x$ 令 $a=p_{data}(x)$、$b=p_\theta(x)$，逐点最大化

$$
a\log D+b\log(1-D).
$$

其 derivative 为

$$
\frac{a}{D}-\frac{b}{1-D},
$$

令其为 zero 得到 $D=a/(a+b)$；second derivative

$$
-\frac{a}{D^2}-\frac{b}{(1-D)^2}
$$

在 $a+b>0$ 时为 negative，因此这是 pointwise maximum：

$$
D_\phi^*(x)=\frac{p_{data}(x)}{p_{data}(x)+p_\theta(x)}.
$$

若 $p_{data}(x)=p_\theta(x)=0$，该点对 objective 没有贡献，$D(x)$ 任取；若只有一个 density 非零，则相应 boundary value 为 $1$ 或 $0$。

4. **Discriminator 过强时的 gradient：先指出题面 loss 不一致。** 令

$$
a_\theta(z)=D_\phi'(G_\theta(z)),
\qquad D_\phi(G_\theta(z))=\sigma(a_\theta(z)).
$$

题面字面给出的 generator loss 是 $\mathbb E_z\log D_\phi(G_\theta(z))$。对它求导：

$$
\nabla_\theta\log D
=\frac{1}{D}D(1-D)\nabla_\theta a_\theta
=(1-D)\nabla_\theta a_\theta.
$$

当 $a_\theta\ll0$ 时，$D\approx0$ 而 $1-D\approx1$，所以 gradient 约为 $\nabla_\theta a_\theta$，并不会因为 sigmoid saturation 自动趋于 zero。最大化 $\log D$（或最小化 $-\log D$）正是 non-saturating generator loss。

题目想考的通常是 original minimax generator loss

$$
J_G^{\mathrm{sat}}
=\mathbb E_z\log\left(1-D_\phi(G_\theta(z))\right).
$$

此时

$$
\nabla_\theta J_G^{\mathrm{sat}}
=\mathbb E_z\left[-D_\phi(G_\theta(z))\nabla_\theta a_\theta(z)\right].
$$

因为 $D=\sigma(a)\approx e^a\to0$（$a\ll0$），前面的 sigmoid factor 使 gradient vanish，除非 logit Jacobian 无界。因此 “too strong discriminator causes vanishing gradient” 对 $\log(1-D)$ 成立，但对题面 literal 的 $\log D$ 不成立；正式答案应保留这个 source inconsistency。

5. **用 mutual information 约束 discriminator 强度。** 令 binary variable $S\in\{0,1\}$ 表示 sample 来自 generator 还是 real data，例如 $S=1$ 表示 real、$S=0$ 表示 generated，并取 balanced prior $p(S=0)=p(S=1)=1/2$。令 $\widehat S$ 是 discriminator 的 binary output；为了可微，可令

$$
\widehat S\mid x\sim\operatorname{Bernoulli}(D_\phi(x)).
$$

定义

$$
I_\phi=I(S;\widehat S).
$$

Perfect discriminator 时 $I_\phi=H(S)=\log2$。但 “70% accuracy” 不能无条件转换成一个 MI 数值：在 **balanced binary classifier 且 errors 近似 symmetric** 的条件下，accuracy $a=0.7$ 相当于 binary symmetric channel error $1-a=0.3$，可用 proxy target

$$
C=H(S)-h_b(1-a)=\log2-h_b(0.3),
$$

其中

$$
h_b(u)=-u\log u-(1-u)\log(1-u).
$$

因此可以把 discriminator 训练写成 information-constrained objective

$$
\max_\phi\quad V_D(\phi,\theta)
\quad\text{s.t.}\quad I_\phi\le C,
$$

其中

$$
V_D=\mathbb E_{x\sim p_{data}}\log D_\phi(x)
+\mathbb E_z\log\left(1-D_\phi(G_\theta(z))\right).
$$

一种 practical Lagrangian/penalty 形式是

$$
\max_\phi\;V_D(\phi,\theta)-\lambda[I_\phi-C]_+,
\qquad \lambda\ge0,
$$

或者在希望贴近 target 而不是只满足 upper bound 时使用 $-\lambda(I_\phi-C)^2$。每个 balanced mini-batch（或 moving average）估计 $(S,\widehat S)$ 的 joint frequency，计算 $I_\phi$，再对 $\phi$ 做 gradient ascent；upper-bound formulation 下还可以更新 multiplier：

$$
\lambda\leftarrow[\lambda+\rho(I_\phi-C)]_+.
$$

随后用 non-saturating generator loss

$$
-\mathbb E_z\log D_\phi(G_\theta(z))
$$

更新 generator。训练时必须另行监控 empirical accuracy 和 confusion matrix，并根据实际结果调节 $C$ 或 penalty，使 discriminator 大致维持在期望水平。$I_\phi$ 是 mutual-information proxy，不保证 accuracy 恰好等于 70%；类别不平衡或错误不对称时，上述 $C=\log2-h_b(0.3)$ 不再适用。

## [DL24F-6]

### Problem

6.Discrete Diffusion(2pts+2pts+2pts+4pts=10pts)

Consider a diffusion model on discrete space $\{1,2,...,K\}$, at each time step, the forward process can be defined as a matrix $Q_t$, where $q(x_{t}|x_{t-1}) = Cat(x_t; x_{t-1}Q_t)$, here $x_0$ is represented by a one-hot vector.

1. Calculate $q(x_T|x_0)$
2. Calculate $q(x_{T-1}|x_T,x_0)$
3. Design a set of $Q_i$ that makes the input more and more noisy (e.g. $\mathcal{H}(q(x_1|x_0))<...<\mathcal{H}(q(x_T|x_0))$), and calculate $q(x_T|x_0)$ correspond to your construction.
4. Briefly discuss how this model can be used to train on sentences with small length. You should show the training procedure and the loss function.

### Solution

以下统一采用 **row one-hot vector** convention：$x_t=e_i$ 是行向量，$Q_t$ 的每一行是合法 categorical distribution。若采用 column-vector convention，矩阵乘法顺序和 transpose 需要相应调整。

1. **计算 $q(x_T\mid x_0)$。** 定义 cumulative transition

$$
\bar Q_t=\prod_{s=1}^{t}Q_s=Q_1Q_2\cdots Q_t,
\qquad \bar Q_0=I.
$$

由 Markov property，任意多步 transition 都是矩阵乘积，因此

$$
q(x_T\mid x_0)=\operatorname{Cat}(x_T;\,x_0\bar Q_T).
$$

2. **计算 $q(x_{T-1}\mid x_T,x_0)$。** 令 $x_0=e_i$、观测到 $x_T=e_l$，对 $x_{T-1}=e_j$ 使用 Bayes rule：

$$
q(x_{T-1}=e_j\mid x_T=e_l,x_0=e_i)
=\frac{(e_i\bar Q_{T-1})_j(Q_T)_{jl}}
       {(e_i\bar Q_T)_l},
\qquad j=1,\ldots,K.
$$

分子是

$$
q(x_{T-1}=e_j\mid x_0=e_i)\,q(x_T=e_l\mid x_{T-1}=e_j),
$$

分母是对所有 $j$ 的 sum。注意 transition 的方向是 $(Q_T)_{jl}$，不是 $(Q_T)_{lj}$；后验必须对 $x_{T-1}$ 的所有 states 归一化。

3. **设计逐渐增加 noise 的 $Q_t$。** 令 uniform transition matrix

$$
U=\frac1K\mathbf 1\mathbf 1^T,
$$

并取

$$
Q_t=(1-\beta_t)I+\beta_t U,
\qquad 0<\beta_t<1\quad(t<T),
\qquad 0<\beta_T\le1.
$$

前 $T-1$ 步取 $0<\beta_t<1$ 可保持每一步继续加噪；终点允许 $\beta_T=1$，此时 $Q_T=U$ 是完全 uniform 的特殊终点。不要把所有 step 都无条件写成严格 $0<\beta_t<1$ 后又声称可以在终点取 $Q_T=U$。

记

$$
a_t=\prod_{s=1}^{t}(1-\beta_s).
$$

因为 $U^2=U$ 且 $IU=UI=U$，有

$$
\bar Q_t=a_tI+(1-a_t)U.
$$

于是给定 $x_0=e_i$，原 token 的 probability 为

$$
p_1=\frac{1+(K-1)a_t}{K},
$$

其余每个 state 的 probability 都是

$$
p_0=\frac{1-a_t}{K}.
$$

对应 entropy 为

$$
H(a_t)=-p_1\log p_1-(K-1)p_0\log p_0,
$$

并且当 $a_t>0$ 时

$$
\frac{dH}{da_t}=\frac{K-1}{K}\log\frac{p_0}{p_1}<0.
$$

由于 $\beta_t>0$ 使 $a_t$ 随 $t$ 下降，$H(q(x_t\mid x_0))$ 随时间上升；在 schedule 继续加 noise 且尚未到 uniform 的情况下是 strict increase。若某一步取 $\beta_T=1$，则 $a_T=0$ 且最后分布恰好 uniform。最终边缘分布为

$$
q(x_T\mid x_0)=\operatorname{Cat}\left(x_T;
x_0\left[a_TI+(1-a_T)U\right]\right).
$$

这比只说“添加 noise”更完整，因为它显式证明了 entropy monotonicity。

4. **在短句子上训练 discrete diffusion。** 对 sentence

$$
x_0=(x_{0,1},\ldots,x_{0,L})
$$

可以把每个 non-padding position 看作一个 discrete diffusion chain，给 token 加 position embeddings，并随机 sample time step $t$。用 $\bar Q_t$ 独立 corrupt 每个 non-padding token，得到 noisy sentence $x_t$；Transformer denoiser 根据 $(x_t,t)$（以及 position information）预测 clean token $x_{0,r}$，或预测一步 reverse posterior。

最直接的 token-wise denoising cross-entropy 是

$$
\mathcal L_{\mathrm{denoise}}(\theta)=
\mathbb E_{x_0,t,x_t\sim q(\cdot\mid x_0)}
\left[-\sum_{r=1}^{L}m_r\log p_\theta(x_{0,r}\mid x_t,t)\right],
$$

其中 $m_r$ 是 padding mask，padding positions 不进入 loss；$t$ 可以在 $\{1,\ldots,T\}$ 上 uniform sample。这个 objective 是实用的 simplified denoising loss，并不自动等于完整 discrete-diffusion ELBO。

若写完整的 variational objective，reverse model 训练的是 $p_\theta(x_{t-1}\mid x_t,t)$，其 per-sequence negative ELBO 可写成

$$
\begin{aligned}
\mathcal L_{\mathrm{ELBO}}(\theta)= {}&
\mathbb E_q\left[-\log p_\theta(x_0\mid x_1)\right]\\
&+\sum_{t=2}^{T}\mathbb E_q
\left[KL\left(q(x_{t-1}\mid x_t,x_0)\,\|\,
p_\theta(x_{t-1}\mid x_t,t)\right)\right]\\
&+\mathbb E_{q(x_0)}KL\left(q(x_T\mid x_0)\,\|\,p_T\right).
\end{aligned}
$$

token-wise independent chains 时，上式按 non-padding positions 求和，并对每项使用同一 padding mask。第一项是 $t=1$ 的 reconstruction term，中间项是各 reverse step 的 posterior KL，最后一项要求 terminal prior $p_T$ 与 forward process 的终点匹配；因此不能只写 denoising CE 就声称得到了完整 ELBO。

Generation 时先从预先选定的 $p_T$ sample $x_T$，再按 $t=T,T-1,\ldots,1$ 逐步 sample learned reverse kernels。若最后一步选择 $Q_T=U$（即 $\beta_T=1$），则对 every $x_0$ 都有 $q(x_T\mid x_0)=U$，所以可取 $p_T=U$ 并且完全匹配。若 schedule 只有 finite noise、终点只是 approximately uniform，则应使用 data-marginal terminal distribution（或其 uniform approximation），不能使用未知的 $x_0$ 作为 prior。

对 variable-length sentences，可以固定 maximum length，加入 `[PAD]` 和 length token，并在 corruption、Transformer attention 以及 loss 中正确 mask padding；position embeddings 仍需保留，否则 denoiser 无法区分 token positions。离散 $x_t$ 的 sampling 本身不可直接反传，训练通过 cross-entropy/KL target 更新 denoiser parameters。token corruption 和 output loss 对 sentence length 是 linear 的，额外计算成本主要来自 Transformer。

## [DL24F-7]

### Problem

7."Fill in the middle"(2pts+2pts+2pts+2pts+2pts=10pts)

Suppose you have a pretrained BERT model, and say the probability distribution of it is $p^{BERT}$. You are given a sentence with middle part missing, say $x_1...x_l???x_r...x_n$ and you want to reconstruct it.

1. The vanilla approach is just set all the middle words to be the mask token and sample from the model. However, this might be problematic. Explain why and show a failure case.

2. You want to do Metropolis-Hasting Algorithm. Design a proposal distribution, and show the process of using this alogrithm to do the filling task.

3. Calculate the acceptance rate of your algorithm, your answer should be as simple as possible.

4. Can you think of other approaches to do this task? Show the method together with the training procedure.

5. If the length of the missing part is unknown, can the above approaches still work? If yes, explain how it can work; if not, show how to modify to make it work.

### Solution

设 missing span 的位置为 $i,\ldots,j$，长度

$$
m=j-i+1,
$$

候选中间串为 $u=(u_1,\ldots,u_m)$，左右 context 合并为

$$
c=(x_1,\ldots,x_{i-1},x_{j+1},\ldots,x_n).
$$

1. **Vanilla all-mask 的问题。** 把整个 missing span 都设成 `[MASK]` 后，模型对每个 $u_r$ 都只看到相同的 masked context，并通常并行做 independent token classification；这些 marginal predictions 不保证组成一个具有 global joint probability 的 span，也不会看到刚刚生成的其他 missing words。因此容易出现 repeated words、grammar conflict 或 semantic inconsistency。例如

```text
I live in a [MASK] [MASK] called Beijing.
```

两个位置可能分别独立选择高概率词 `city`，得到 `city city`；也可能选出 agreement 或上下文语义不兼容的词。另一个 train--test mismatch 是：BERT 训练通常只随机 mask 少量 isolated tokens，而推理时连续 mask 整个 span，导致 model 面对未覆盖的 corruption pattern。

2. **固定长度下的 Metropolis--Hastings/Gibbs proposal。** 先假设 $p^{BERT}$ 表示一个 coherent normalized joint distribution，并定义目标 distribution

$$
\pi(u)=p^{BERT}(u\mid c).
$$

从任意当前 span $u$ 开始，均匀选择 position $r\in\{1,\ldots,m\}$。令 $u'$ 只在 position $r$ 与 $u$ 不同，并用“只 mask position $r$、其余中间词保留为当前 candidate”的 BERT conditional 提出新 token：

$$
q(u'\mid u)=\frac1m p^{BERT}(u'_r\mid c,u_{-r}).
$$

这里 $u_{-r}$ 表示当前 span 中除第 $r$ 个位置外的 tokens；每次只做一个-site update，避免 simultaneous all-mask 的独立采样问题。

3. **Acceptance rate。** 按一般 MH rule 接受 $u'$ 的 probability 为

$$
\alpha(u,u')=\min\left\{1,
\frac{\pi(u')q(u\mid u')}{\pi(u)q(u'\mid u)}\right\}.
$$

若 $q$ 确实是同一个 target $\pi$ 的 exact full conditional，则这是 Gibbs update，proposal ratio 与 target ratio 抵消：

$$
\frac{\pi(u')q(u\mid u')}{\pi(u)q(u'\mid u)}=1,
\qquad \alpha(u,u')=1.
$$

但真实 BERT 的 masked-token outputs 是 pseudo-conditionals，不一定彼此 compatible，也不一定来自一个 normalized joint distribution。此时应使用一个可计算的 target score $\widetilde\pi(u)$ 和一般 MH ratio，不能无条件声称每一步 acceptance rate 都是 $1$。一次 single-site proposal 需要一次 BERT conditional evaluation；若一个 full sweep 依次更新 $m$ 个 positions，通常约需 $m$ 次 evaluation。实际运行若使用 MH，应在 burn-in 后保留多个 states 作为填空 suggestions。

4. **其他方法：span-infilling encoder--decoder。** 一个更直接的 generative approach 是 BART/T5 风格的 span-corruption encoder--decoder。训练时 sample 一个 contiguous span，用 sentinel 或 `[MASK]` 替换它；encoder 读取 prefix、sentinel 和 suffix，decoder 在 teacher forcing 下 autoregressively 生成原 span，最小化

$$
\mathcal L(\theta)=-\sum_{r=1}^{m}
\log p_\theta(u_r\mid c,u_{<r}).
$$

由于 decoder 每一步都 condition on 已生成的 $u_{<r}$，它能学习 missing words 之间的 conditional dependence。推理时可用 greedy decoding、beam search 或 sampling 生成 $u_1,u_2,\ldots$，直到 `[EOS]`，而不是同时对所有 mask positions 做 independent classification。

5. **Missing length unknown 时的处理。** 上述方法可以扩展，但必须让 length 进入 model/state。对 span-infilling decoder，训练 length marker 或 `[EOS]`，生成到 `[EOS]` 时停止；也可以预留 maximum span length 并使用 `[PAD]`，同时在 loss 中 mask padding positions。这样不同长度的候选由同一个 length/EOS model 进行比较。

对 MH，定义包含 length prior/EOS probability 的目标，例如

$$
\pi(m,u\mid c)=p_{model}(m,u\mid c).
$$

除了 token-replacement proposal 外，再加入 reversible birth/death proposals（插入或删除一个 token）。对 proposal $q(m',u'\mid m,u)$，接受率必须保留 proposal ratio：

$$
\alpha=\min\left\{1,
\frac{\pi(m',u')q(m,u\mid m',u')}
     {\pi(m,u)q(m',u'\mid m,u)}\right\}.
$$

因此 decoder 通过 EOS/length model、MH 通过 reversible insertion/deletion moves，都能处理 unknown span length；不能只把中间串简单设成任意数量的 `[MASK]` 而忽略不同长度的 probability。若 maximum length 为 $L$，span decoder 每个 sample 需要 $O(L)$ 次 token prediction；一次 single-site MH proposal 成本为一次 BERT conditional evaluation，而一个 full sweep（约 $m$ 个 positions）成本约为 $m$ 次 evaluation。
