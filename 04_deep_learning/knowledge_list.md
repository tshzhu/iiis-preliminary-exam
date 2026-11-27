# Deep Learning Knowledge List

**PDF 范围：** General requirements — Deep Learning (25%).

本文件依据 `IIIS-preliminary-exam-202610版本.pdf`、`AGENTS.md`、`04_deep_learning/problem_list.md`、官方 CS231n 课程范围和用户指定的矩阵求导网页整理。官方范围包括 CS231n lectures 1--8、13--14，指定的网络架构、基础组件、序列建模和生成模型；GNN 与 diffusion models 作为现有题单对应的补充知识。

## Stanford CS231n Lectures 1--8 and 13--14

### Lecture 1: Introduction and Vision Pipeline

**PDF 原文：** 1) `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_1_part_1.pdf`; 2) `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_1_part_2.pdf`; 3) https://cs231n.stanford.edu/schedule.html (lecture 1-8, 13-14)

- **视觉输入与任务：** 彩色图像可表示为张量 $x\in\mathbb{R}^{H\times W\times C}$。image classification 为整幅图像预测一个标签；semantic segmentation 为每个像素预测类别；object detection 为每个目标预测类别与 bounding box；instance segmentation 为每个目标实例预测独立 mask。
- **数据驱动流程：** 给定带标签样本 $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^N$，在 training set 上学习模型参数，在 validation set 上选择超参数和模型设定，最后在只使用一次的 held-out test set 上估计泛化性能。
- **视觉变化与表示：** viewpoint、illumination、occlusion、deformation、background clutter 和 intra-class variation 造成像素空间与语义空间的差异；模型通过学习表示和任务相关的归纳偏置获得所需的鲁棒性。
- **模型与输出：** MLP、CNN、RNN 和 attention/Transformer 是不同的函数族；模型、损失函数和优化算法共同定义从输入到预测的训练管线。
- **多模态模型：** multimodal language model 将视觉编码与语言建模结合，可把 image 与 text token 交错作为上下文；Flamingo、GPT-4V、LLaVA 是此类 vision-language model 的例子。是否支持 interleaved inputs 是具体模型接口的属性，而非所有 language model 的必然性质。

### Lecture 2: Linear Classifiers and Losses

**PDF 原文：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_2.pdf`; SVM appendix: `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_3.pdf`

- **k-nearest neighbor：** 给定距离 $d$，kNN 对查询 $x$ 找到训练集中的 $k$ 个最近样本，并以多数表决预测标签。常用距离为 $d_1(x,x_i)=\sum_m|x_m-x_{i,m}|$ 和 $d_2(x,x_i)=\sqrt{\sum_m(x_m-x_{i,m})^2}$。朴素实现只记忆数据，训练成本为 $O(1)$，单个查询成本为 $O(Nd)$（固定维度时写作 $O(N)$）；$k$ 和距离度量用 validation set 或 cross-validation 选择。
- **线性分类器：** 对展平输入 $x\in\mathbb{R}^{D}$，$W\in\mathbb{R}^{C\times D}$、$b\in\mathbb{R}^{C}$，类别分数为 $s=Wx+b$，预测为 $\hat y=\arg\max_j s_j$。任意两类的决策边界是线性的，不能表示 XOR、环形区域或多模态等非线性分界。
- **多类 SVM 损失：** 对真实类别 $y_i$ 和 margin $\Delta>0$，
  $$
  L_i^{\mathrm{SVM}}=\sum_{j\ne y_i}\max\bigl(0,s_{i,j}-s_{i,y_i}+\Delta\bigr),\qquad
  L_{\mathrm{data}}=\frac{1}{N}\sum_{i=1}^N L_i^{\mathrm{SVM}}.
  $$
  当正确类别分数至少比所有错误类别高出 $\Delta$ 时，样本损失为零；零损失的 $W$ 通常不唯一，因此完整目标可加入正则项。
- **Softmax 与交叉熵：** logits 的概率解释为
  $$
  p_{i,j}=\frac{e^{s_{i,j}}}{\sum_{k=1}^{C}e^{s_{i,k}}},\qquad L_i^{\mathrm{CE}}=-\log p_{i,y_i}=\log\sum_k e^{s_{i,k}}-s_{i,y_i}.
  $$
  加上同一常数不改变 $p$；等 logits 时 $p_{i,j}=1/C$、$L_i=\log C$；损失下界为 $0$，上界无穷。计算时用 $\operatorname{logsumexp}(s)=m+\log\sum_k e^{s_k-m}$（$m=\max_k s_k$）避免溢出，且 $\partial L_i/\partial s_{i,j}=p_{i,j}-\mathbf{1}[j=y_i]$。

### Lecture 3: Regularization and Optimization

**PDF 原文：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_3.pdf`

- **正则化目标：** 将数据损失与复杂度偏好合并为
  $$
  L(W)=\frac{1}{N}\sum_{i=1}^{N}L_i(W)+\lambda R(W),\qquad \lambda\ge0.
  $$
  $R_2(W)=\tfrac12\|W\|_F^2$ 给出梯度 $W$ 并倾向于分散权重；$R_1(W)=\|W\|_1$ 使用次梯度并倾向于产生稀疏权重；elastic net 为二者的加权和。
- **Dropout：** 训练时以 Bernoulli mask $m$ 保留单元，并用 inverted dropout $\tilde h=m\odot h/q$（保留率 $q$）保持期望不变；推理时使用完整激活，不再随机屏蔽。
- **梯度与梯度下降：** 梯度 $\nabla_WL$ 是局部一阶变化率，负梯度是最速下降方向。解析梯度精确且与一次前向同阶；有限差分梯度近似为 $[L(W+he)-L(W-he)]/(2h)$，适合小规模 gradient check 而非训练。
- **Mini-batch SGD：** 对批次 $B_t$ 用
  $$
  g_t=\frac{1}{|B_t|}\sum_{i\in B_t}\nabla_W L_i(W_t),\qquad W_{t+1}=W_t-\eta_t g_t.
  $$
  它以随机估计替代全数据梯度。
- **Momentum、RMSProp 与 Adam：** 一种一致的 momentum 约定为 $v_t=\rho v_{t-1}+g_t$、$W_{t+1}=W_t-\eta v_t$。RMSProp 维护 $r_t=\rho r_{t-1}+(1-\rho)g_t\odot g_t$，并更新 $W_{t+1}=W_t-\eta g_t/(\sqrt{r_t}+\epsilon)$。Adam 同时维护
  $$
  m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t\odot g_t,
  $$
  做偏差修正 $\hat m_t=m_t/(1-\beta_1^t)$、$\hat v_t=v_t/(1-\beta_2^t)$，再用 $W_{t+1}=W_t-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$。
  Vanilla RMSProp 的指数平均只平滑逐坐标平方梯度，并不维护 momentum 的一阶梯度状态；Adam 才同时结合一阶 momentum 与二阶尺度。
- **学习率与二阶方法：** step、cosine、linear 和 inverse-square-root schedules 都通过 $\eta_t$ 随训练阶段变化控制步长。Newton 近似使用 $W_{t+1}=W_t-H_t^{-1}g_t$，其中 $H_t$ 是 Hessian；对 $P$ 个参数存储 Hessian 需 $O(P^2)$，直接求逆约需 $O(P^3)$。
- **Weight decay：** 在目标中加入 L2 项会把其梯度纳入优化器；AdamW 则将参数收缩 $W\leftarrow(1-\eta\lambda)W$ 与自适应梯度更新解耦。

### Lecture 4: Neural Networks and Backpropagation

**PDF 原文：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_4.pdf`

- **多层感知器：** 两层 fully connected network 可写为
  $$
  h=\phi(W_1x+b_1),\qquad s=W_2h+b_2.
  $$
  多层网络是 affine maps 与 nonlinear activations 的复合；若去掉所有 activation，多个 affine maps 仍可合并为一个 affine map，不能增加线性表达能力。
- **计算图与反向模式：** forward 计算节点值并保存反向所需的中间量；backward 从标量损失 $L$ 出发，按 chain rule 将 upstream gradient 与 local Jacobian 相乘。多个后继路径对同一变量的梯度相加，参数共享时也必须累加各使用位置的贡献；反向传播的时间复杂度与前向计算同阶，显式构造大 Jacobian 没有必要。
- **基本门的梯度：** add gate 将上游梯度复制给各输入；multiply gate 将上游梯度乘以另一个输入（交换乘数）；copy gate 将各分支梯度相加；max gate 只把梯度路由到取得最大值的输入。
- **仿射层反向：** 对行批次 $X\in\mathbb{R}^{N\times D}$、$W\in\mathbb{R}^{D\times M}$、$b\in\mathbb{R}^{M}$、$Y=XW+b$，若上游梯度为 $dY$，则
  $$
  dX=dY W^T,\qquad dW=X^T dY,\qquad db=\sum_{n=1}^{N}dY_{n,:}.
  $$
  单样本时求和退化为 $db=dY$。
- **两层网络反向：** 对 $z_1=W_1x+b_1$、$h=\phi(z_1)$、$s=W_2h+b_2$，给定 $ds$，
  $$
  dW_2=ds\,h^T,\quad db_2=ds,\quad dh=W_2^Tds,\quad dz_1=dh\odot\phi'(z_1),\quad dW_1=dz_1x^T,\quad db_1=dz_1.
  $$
- **逐层反向递推：** 对 $z^{(l)}=W^{(l)}h^{(l-1)}+b^{(l)}$、$h^{(l)}=f_l(z^{(l)})$，令 $\delta^{(l)}=\nabla_{z^{(l)}}L$，则
  $$
  \delta^{(l)}=f_l'(z^{(l)})\odot W^{(l+1)T}\delta^{(l+1)},\qquad
  \nabla_{W^{(l)}}L=\delta^{(l)}h^{(l-1)T},\qquad
  \nabla_{b^{(l)}}L=\delta^{(l)}.
  $$
  参数共享时，同一参数在所有使用位置的梯度贡献相加。

### Lecture 5: CNN Image Classification

**PDF 原文：** *Lecture 5: Image Classification with CNNs*；来源：`04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_5.pdf`

- **卷积层尺寸与参数：** Conv2d 将输入
  $X\in\mathbb{R}^{N\times C_{\mathrm{in}}\times H\times W}$
  映射为
  $Y\in\mathbb{R}^{N\times C_{\mathrm{out}}\times H_{\mathrm{out}}\times W_{\mathrm{out}}}$。
  有效核尺寸为
  $$
  K_{\mathrm{eff},h}=D_h(K_h-1)+1,\qquad
  K_{\mathrm{eff},w}=D_w(K_w-1)+1,
  $$
  因而
  $$
  H_{\mathrm{out}}=\left\lfloor\frac{H+2P_h-K_{\mathrm{eff},h}}{S_h}\right\rfloor+1,\qquad
  W_{\mathrm{out}}=\left\lfloor\frac{W+2P_w-K_{\mathrm{eff},w}}{S_w}\right\rfloor+1.
  $$
  令 groups 为合法整数 $g$，需满足
  $C_{\mathrm{in}}\bmod g=C_{\mathrm{out}}\bmod g=0$。权重和偏置形状为
  $$
  W\in\mathbb{R}^{C_{\mathrm{out}}\times(C_{\mathrm{in}}/g)\times K_h\times K_w},\qquad
  b\in\mathbb{R}^{C_{\mathrm{out}}}.
  $$
  bias=True 时参数量为
  $C_{\mathrm{out}}(C_{\mathrm{in}}/g)K_hK_w+C_{\mathrm{out}}$，bias=False 时去掉最后一项；dilation 只改变有效感受野，不改变权重元素个数。
- **感受野：** 令 $r_l$ 为第 $l$ 层一个位置在原输入上的感受野宽度，$j_l$ 为相邻位置在原输入上的间隔，则
  $$
  r_l=r_{l-1}+(K_l-1)j_{l-1},\qquad j_l=j_{l-1}S_l,\qquad r_0=j_0=1.
  $$
  当所有层 stride 为 $1$ 且 kernel 为 $K\times K$ 时，$r_L=1+L(K-1)$。
- **池化与下采样：** MaxPool/AvgPool 对
  $(N,C_{\mathrm{in}},H,W)$
  输出
  $(N,C_{\mathrm{in}},H_{\mathrm{out}},W_{\mathrm{out}})$，$N$ 和通道数不变；在默认 ceil_mode=False 且 pool dilation 为 $1$ 时，
  $$
  H_{\mathrm{out}}=\left\lfloor\frac{H+2P_h-K_h}{S_h}\right\rfloor+1,\qquad
  W_{\mathrm{out}}=\left\lfloor\frac{W+2P_w-K_w}{S_w}\right\rfloor+1.
  $$
  池化按通道独立聚合且没有可学习参数，参数量为 $0$。ceil_mode=True 使用 ceiling-style 输出规则；adaptive pooling 直接指定输出空间尺寸，不使用上述固定窗口公式。
- **平移性质：** 忽略边界填充效应时，卷积满足 $f(T_\delta X)=T_\delta f(X)$。stride 大于 $1$ 的卷积或池化只在与采样格对齐的平移下保持离散等变关系。

### Lecture 6: CNN Training and Architectures

**PDF 原文：** *Lecture 6: Training CNNs and CNN Architectures*；来源：`04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_6.pdf`

- **CNN 组件：** 典型 CNN 由 convolution、pooling、normalization、dropout、activation 和 fully-connected 层组成；卷积提取局部共享特征，池化或 stride 改变分辨率，线性层在末端完成任务读出。
- **归一化：** 一般形式为
  $$
  \hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}},\qquad y=\gamma\hat{x}+\beta,
  $$
  其中 $\gamma,\beta$ 为可学习参数。BatchNorm 按 batch（CNN 中通常还沿空间位置）对每个通道统计；LayerNorm 在单个样本的特征轴上统计。
- **Dropout：** 令保留率为 $p$，inverted dropout 在训练时取 $m_i\sim\operatorname{Bernoulli}(p)$ 并令 $\tilde{x}_i=m_i x_i/p$，推理时使用完整激活；若训练时不做 $1/p$ 缩放，则推理时乘以 $p$，两种约定都保持相同的期望激活。
- **激活函数：** 课件重点包括 $\operatorname{sigmoid}(x)=1/(1+e^{-x})$、$\operatorname{ReLU}(x)=\max(0,x)$ 和 $\operatorname{GELU}(x)=x\Phi(x)$；activation 通常接在线性或卷积算子之后以提供非线性。
- **VGG：** 通过堆叠 stride-one 的 $3\times3$ 卷积获得大感受野。相同通道宽度 $C$ 下，三层 $3\times3$ 卷积的有效感受野为 $7\times7$，卷积权重约为 $3\cdot9C^2$，少于一层 $7\times7$ 卷积的 $49C^2$，且中间包含更多非线性。
- **训练和迁移：** 权重初始化、归一化、正则化、数据预处理与增强共同影响优化。图像预处理通常按通道中心化和标准化 $x'_c=(x_c-\mu_c)/\sigma_c$；data augmentation 在训练时采样保持标签的变换；transfer learning 从大规模相关数据的预训练模型初始化，在小数据时替换任务头并冻结或少量微调骨干，在数据更多或更相似时微调整个模型。

### Lecture 7: Recurrent Neural Networks

**PDF 原文：** *Lecture 7: Recurrent Neural Networks*；来源：`04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_7.pdf`

- **Vanilla RNN：** 在每个时间步共享同一组参数，
  $$
  h_t=\phi(W_{xh}x_t+W_{hh}h_{t-1}+b_h),\qquad o_t=W_{hy}h_t+b_y,
  $$
  分类或语言模型可令 $p(y_t\mid\cdot)=\operatorname{softmax}(o_t)$。many-to-many、many-to-one 和 one-to-many 只改变输入/输出读出的时间位置。
- **BPTT：** 将递归展开为时间计算图，对 $L=\sum_tL_t$ 从后向前传播；同一参数在不同时间步的梯度贡献相加。truncated BPTT 在固定长度的 chunk 内反向传播，并在 chunk 边界对传递的 hidden state 停止梯度。
- **梯度传播：** 时间方向的 Jacobian 是 $\operatorname{diag}(\phi'(\cdot))W_{hh}$ 的连乘；若其长期乘积的奇异值衰减则出现 vanishing gradients，增长则出现 exploding gradients。全局范数裁剪可写为
  $$
  g\leftarrow g\min\left(1,\frac{\tau}{\lVert g\rVert}\right).
  $$
- **LSTM：** 将输入与前一 hidden state 拼接后计算
  $$
  i_t=\sigma(a_i),\quad f_t=\sigma(a_f),\quad o_t=\sigma(a_o),\quad g_t=\tanh(a_g),
  $$
  其中 $[a_i;a_f;a_o;a_g]=W[x_t;h_{t-1}]+b$；再更新
  $$
  c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad h_t=o_t\odot\tanh(c_t).
  $$
  cell-state 路径的局部导数为 $\partial c_t/\partial c_{t-1}=f_t$，当 forget gate 接近 $1$ 且 input gate 接近 $0$ 时可长期保留信息。

### Lecture 8: Attention and Transformers

**PDF 原文：** *Lecture 8: Attention and Transformers*；来源：`04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_8.pdf`

- **RNN encoder--decoder：** encoder 和 decoder 可写为
  $$
  h_t=f_W(x_t,h_{t-1}),\qquad s_t=g_U(y_{t-1},s_{t-1},c),
  $$
  并按 $p(y_{1:T'}\mid x)=\prod_{t=1}^{T'}p(y_t\mid y_{<t},x)$ 自回归生成。仅用 $c=h_T$ 会形成固定长度的 encoder bottleneck；teacher forcing 在训练时输入真实前缀，推理时逐步反馈已生成 token。
- **Seq2seq additive attention：** 对 decoder 状态和 encoder 状态计算
  $$
  e_{t,i}=f_{\mathrm{att}}(s_{t-1},h_i),\qquad
  \alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_j\exp(e_{t,j})},\qquad
  c_t=\sum_i\alpha_{t,i}h_i,
  $$
  再以 $c_t$ 更新 decoder；$\alpha_{t,i}\ge0$ 且 $\sum_i\alpha_{t,i}=1$。
- **Scaled dot-product attention：** 对 $Q\in\mathbb{R}^{N_q\times d_k}$、$K\in\mathbb{R}^{N_k\times d_k}$、$V\in\mathbb{R}^{N_k\times d_v}$，
  $$
  E=\frac{QK^T}{\sqrt{d_k}}\in\mathbb{R}^{N_q\times N_k},\qquad
  A=\operatorname{softmax}_{\mathrm{keys}}(E),\qquad Y=AV\in\mathbb{R}^{N_q\times d_v}.
  $$
  cross-attention 使用 decoder 的 query 与 encoder 的 key/value；self-attention 的 $Q,K,V$ 均由同一序列投影得到。若 source length 为 $S$、target length 为 $T$, 则 cross-attention 的 score 与 value aggregation 计算量为 $O(TS(d_k+d_v))$, 当 $d_v=O(d_k)$ 时可写为 $O(TS d_k)$; attention weights 内存为 $O(TS)$, 不计 Q/K/V projections、encoder 和 decoder 的其他开销。
- **因果 mask 与位置：** 自回归 masked self-attention 在 softmax 前将未来位置 $j>i$ 的 $E_{ij}$ 设为 $-\infty$。不加入位置信息时，self-attention 对输入置换满足 $F(\Pi X)=\Pi F(X)$；加入可学习或固定的 positional encoding $p_i$ 后，输入表示为 $x_i+p_i$，从而表达顺序。
- **Multi-head 与 Transformer：** 令 $d_{\mathrm{model}}=H d_h$，第 $r$ 个 head 为 $\operatorname{Attention}(QW_Q^r,KW_K^r,VW_V^r)$；拼接 $H$ 个 head 后乘输出投影 $W_O$。Transformer block 将 self-attention 与逐位置前馈层
  $$
  \operatorname{FFN}(x)=W_2\,\sigma(W_1x+b_1)+b_2
  $$
  置于 residual connection 和 LayerNorm 结构中。
- **序列长度复杂度：** 完整 self-attention 显式形成 $N\times N$ 的 score/weight 矩阵, 计算量为 $O(N^2d_{\mathrm{model}})$, 注意力矩阵内存为 $O(N^2)$; 对固定 hidden width 的 vanilla RNN, 若推理只保留当前 hidden state, recurrent working memory 为 $O(d_h)$, 即关于序列长度 $N$ 为 $O(1)$; 标准 full BPTT 为反向传播缓存约 $O(Nd_h)$ 的 hidden activations (truncated BPTT 的 chunk 长度为 $K$ 时约为 $O(Kd_h)$); 卷积可并行但需要堆叠层扩大感受野。

### Lectures 13--14: Generative Models

**PDF 原文：** Generative Models (part 1); Generative Models (part 2)

**课程来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_13.pdf`; `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_14.pdf`

- **核心概念：** generative model 学习无条件分布 $p(x)$ 或条件分布 $p(x\mid y)$，从而能够对新样本进行采样；discriminative model 学习 $p(y\mid x)$。密度函数在连续情形满足 $\int p(x)\,dx=1$，不同样本对概率质量形成竞争。
- **生成模型分类：** explicit-density 模型能写出 $p(x)$（如 autoregressive）；若密度可计算则为 tractable density，若只能优化近似则为 approximate density（如 VAE）。implicit-density 模型不能直接计算 $p(x)$ 但能采样（如 GAN）；diffusion 通过迭代去噪近似采样。
- **目标：** likelihood、ELBO、adversarial objective 和 score/velocity matching 分别对应不同生成建模路线；条件生成通过建模 $p(x\mid y)$ 表达同一条件下的多种可能输出。

## Deep Neural Network Architectures

### Multi-Layer Perceptron

**PDF 原文：** 2) Deep neural network architectures, including multi-layer perceptron, Autoencoders, Convolutional neural network, AlexNet, ResNet, DenseNet; 3) `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_4.pdf`

- **结构：** MLP 由 affine layer 和 activation 交替组成，通用层写作 $h^l=\phi(W^lh^{l-1}+b^l)$；宽度与深度增加可表示的函数族，但训练目标仍需由数据损失和正则化共同确定。
- **输出层：** 回归通常使用线性输出；互斥多类分类使用 logits 加 softmax；二分类可使用 sigmoid 概率。输出 activation 由目标变量和损失函数决定。

### Autoencoders

**PDF 原文：** Autoencoders

- **核心概念：** encoder $z=f_\theta(x)$ 将输入压缩到 latent code，decoder $\hat x=g_\phi(z)$ 重构输入；训练目标通常是 reconstruction loss。
- **方法/性质：** bottleneck 或 regularization 防止恒等复制；denoising/contractive/variational variants 改变 latent 约束和生成能力。

### Convolutional Neural Networks

**PDF 原文：** Convolutional neural network

**课件来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_5.pdf`

- **定义：** CNN 通过局部连接、权重共享和层级 receptive field 处理网格数据；卷积产生多通道 feature maps，stride 或 pooling 改变空间分辨率。
- **核心公式：** 对标准 dense Conv2d (`groups=1`, `dilation=1`, 对称显式 padding, `bias=True`), 输入 $C_{in}\times H\times W$、$C_{out}$ 个 $K_h\times K_w$ 滤波器的输出尺寸和参数量分别为
  $$
  H'=\left\lfloor\frac{H+2P_h-K_h}{S_h}\right\rfloor+1,\quad
  W'=\left\lfloor\frac{W+2P_w-K_w}{S_w}\right\rfloor+1,\qquad
  \#\mathrm{params}=C_{out}(C_{in}K_hK_w+1).
  $$
  `groups`, non-unit `dilation`, and `bias=False` use the general Conv2d formula in the Lecture 5 entry above.
- **性质：** 在忽略边界效应时卷积具有平移等变性；连续卷积层扩大 receptive field，池化以无参数的固定聚合实现下采样。
- **分类读出：** 多个 convolution/residual/dense blocks 后可对每个通道做 global average pooling，得到 $C$ 维特征，再由 MLP 输出最终 logits。

### AlexNet

**PDF 原文：** AlexNet

- **核心概念：** AlexNet 代表深层 CNN 在大规模图像分类中的成功范式，使用 ReLU、dropout、数据增强和 GPU 训练。
- **方法/性质：** 相比 sigmoid/tanh，ReLU 缓解正区间梯度消失；dropout 和 augmentation 抑制过拟合。

### ResNet

**PDF 原文：** ResNet

**课件来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_6.pdf`

- **残差映射：** ResNet 不直接拟合 $H(x)$，而是学习 $F(x)=H(x)-x$，残差块输出
  $$
  y=F(x)+x.
  $$
- **shortcut：** identity shortcut 为信息和梯度提供直接路径；当空间尺寸或通道数不匹配时，用可学习投影 $P$ 对齐，写作 $y=F(x)+P x$。通过堆叠残差块并周期性 stride-2 下采样可构成更深网络。

### DenseNet

**PDF 原文：** DenseNet

- **密集连接：** 第 $l$ 层接收此前所有层的特征拼接：
  $$
  x_l=H_l([x_0,x_1,\ldots,x_{l-1}]).
  $$
  这种 concatenation 促进特征复用和梯度传递；若每层产生 $k$ 个新通道，通道数随深度按增长率 $k$ 增加。
- **Transition layer：** 在 dense block 之间用通道压缩和 pooling 控制特征图通道数与空间分辨率；连接操作是拼接，不是逐元素相加。

## Basic Components

### Backpropagation

**PDF 原文：** 3) Basic components of deep learning [see [DL book] Ch.7-15] Backpropagation, Activation functions, Regularization for Deep Learning, Optimization Algorithms for Training Deep Model; course source: `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_4.pdf`

**PDF Reference：** [DL book] Deep Learning. Ian Goodfellow and Yoshua Bengio and Aaron Courville. https://www.deeplearningbook.org/

- **定义：** backpropagation 是在计算图上执行 reverse-mode chain rule 的动态规划。对节点 $z=f(x)$ 和标量损失 $L$，若上游梯度为 $dL/dz$，则
  $$
  \frac{dL}{dx}=\left(\frac{\partial z}{\partial x}\right)^T\frac{dL}{dz}.
  $$
- **计算流程：** forward 保存局部导数所需的中间值；backward 从 $L$ 反向计算每个输入和参数的梯度。共享参数或多条路径对同一变量的梯度求和，梯度张量与对应变量形状相同。
- **复杂度：** 反向模式避免显式存储 Jacobian，通常与前向计算同阶；有限差分仅用于小规模数值校验。

### Matrix Differential Calculus and Vectorization（题单补充）

**参考：** [矩阵求导术（上 / 下）](https://kg.darstib.cn/note/DMA/appendix-martirx_derivation/)

- **微分表示与分母布局：** 对标量 $f(\boldsymbol{x})$，$\boldsymbol{x}\in\mathbb{R}^{n\times1}$，梯度 $\nabla_{\boldsymbol{x}}f\in\mathbb{R}^{n\times1}$，有
  $$
  df=(\nabla_{\boldsymbol{x}}f)^T d\boldsymbol{x},\qquad d\boldsymbol{x}\in\mathbb{R}^{n\times1}.
  $$
  对标量 $f(X)$，$X\in\mathbb{R}^{m\times n}$，矩阵梯度 $\nabla_Xf\in\mathbb{R}^{m\times n}$，有
  $$
  df=\operatorname{tr}\left((\nabla_Xf)^T dX\right),\qquad dX\in\mathbb{R}^{m\times n}.
  $$
  对向量函数 $\boldsymbol{g}(\boldsymbol{x})\in\mathbb{R}^{p\times1}$，采用分母布局 $\partial\boldsymbol{g}/\partial\boldsymbol{x}\in\mathbb{R}^{n\times p}$，则
  $$
  d\boldsymbol{g}=\left(\frac{\partial\boldsymbol{g}}{\partial\boldsymbol{x}}\right)^T d\boldsymbol{x}\in\mathbb{R}^{p\times1}.
  $$
  对矩阵函数 $F(X)\in\mathbb{R}^{p\times q}$，定义
  $$
  \frac{\partial F}{\partial X}:=\frac{\partial\operatorname{vec}(F)}{\partial\operatorname{vec}(X)}\in\mathbb{R}^{mn\times pq},\qquad
  \operatorname{vec}(dF)=\left(\frac{\partial F}{\partial X}\right)^T\operatorname{vec}(dX),
  $$
  其中 $X\in\mathbb{R}^{m\times n}$，$\operatorname{vec}(dF)\in\mathbb{R}^{pq\times1}$，$\operatorname{vec}(dX)\in\mathbb{R}^{mn\times1}$。

- **逆、行列式与逐元素微分：** 对可逆方阵 $X\in\mathbb{R}^{n\times n}$，
  $$
  d(X^{-1})=-X^{-1}(dX)X^{-1},\qquad
  d\det X=\operatorname{tr}(\operatorname{adj}(X)dX)=\det(X)\operatorname{tr}(X^{-1}dX),
  $$
  $$
  d\log\det X=\operatorname{tr}(X^{-1}dX),\qquad \det X>0.
  $$
  在 $\Sigma\succ0$ 等对数有定义的情形，$d\log|\Sigma|=\operatorname{tr}(\Sigma^{-1}d\Sigma)$。对逐元素标量函数 $\sigma$ 及同尺寸矩阵 $X,Y$，
  $$
  d\sigma(X)=\sigma'(X)\odot dX,\qquad
  d(X\odot Y)=(dX)\odot Y+X\odot(dY).
  $$
  这里 $\odot$ 表示 Hadamard 乘法。

- **迹与 Hadamard 恒等式：** 对维度相容的矩阵，$\operatorname{tr}(AB)=\operatorname{tr}(BA)$；同尺寸矩阵满足
  $$
  \operatorname{tr}(A^TB)=\langle A,B\rangle_F,\qquad
  \operatorname{tr}\left(A^T(B\odot C)\right)=\operatorname{tr}\left((A\odot B)^TC\right).
  $$
  对向量有 $\boldsymbol{1}^T(\boldsymbol{u}\odot\boldsymbol{v})=\boldsymbol{u}^T\boldsymbol{v}$。

- **vec 与 Kronecker：** $\operatorname{vec}$ 按列堆叠矩阵元素；若 $A\in\mathbb{R}^{r\times m}$、$X\in\mathbb{R}^{m\times n}$、$B\in\mathbb{R}^{n\times s}$，则
  $$
  \operatorname{vec}(AXB)=(B^T\otimes A)\operatorname{vec}(X),\qquad
  \operatorname{vec}(A\odot X)=\operatorname{diag}(\operatorname{vec}A)\operatorname{vec}(X),
  \quad A,X\text{ 同尺寸}.
  $$
  对 $X\in\mathbb{R}^{m\times n}$，交换矩阵 $K_{mn}\in\mathbb{R}^{mn\times mn}$ 满足
  $$
  \operatorname{vec}(X^T)=K_{mn}\operatorname{vec}(X),\qquad
  K_{mn}=K_{nm}^T,\qquad K_{mn}^{-1}=K_{nm},\qquad K_{mn}K_{nm}=I_{mn}.
  $$
  Kronecker 积 $A\otimes B$ 的尺寸为 $(rp)\times(ms)$（若 $A\in\mathbb{R}^{r\times m}$、$B\in\mathbb{R}^{p\times s}$），并满足
  $$
  (A\otimes B)^T=A^T\otimes B^T,\qquad
  (A\otimes B)(C\otimes D)=(AC)\otimes(BD),\qquad
  \operatorname{vec}(\boldsymbol{a}\boldsymbol{b}^T)=\boldsymbol{b}\otimes\boldsymbol{a}.
  $$
  若 $A\in\mathbb{R}^{m\times n}$、$B\in\mathbb{R}^{p\times q}$，则
  $$
  K_{pm}(A\otimes B)K_{nq}=B\otimes A,\qquad K_{mn}K_{nm}=I_{mn}.
  $$

- **例 4【线性回归】：** 对 $\ell(\boldsymbol{w})=\lVert X\boldsymbol{w}-\boldsymbol{y}\rVert_2^2$，其中 $X\in\mathbb{R}^{m\times n}$、$\boldsymbol{w}\in\mathbb{R}^{n\times1}$、$\boldsymbol{y}\in\mathbb{R}^{m\times1}$，
  $$
  d\ell=2(X\boldsymbol{w}-\boldsymbol{y})^TXd\boldsymbol{w},\qquad
  \nabla_{\boldsymbol{w}}\ell=2X^T(X\boldsymbol{w}-\boldsymbol{y}).
  $$
  正规方程为 $X^TX\boldsymbol{w}=X^T\boldsymbol{y}$；若 $X^TX$ 可逆，$\hat{\boldsymbol{w}}=(X^TX)^{-1}X^T\boldsymbol{y}$，一般情形写作 $\hat{\boldsymbol{w}}=X^\dagger\boldsymbol{y}$。

- **例 5【方差的最大似然估计】：** 若 $\boldsymbol{x}_i\overset{\mathrm{i.i.d.}}{\sim}\mathcal{N}(\boldsymbol{\mu},\Sigma)$，$\boldsymbol{\mu}$ 未知且 $\Sigma\succ0$，令
  $$
  \bar{\boldsymbol{x}}=\frac1N\sum_{i=1}^N\boldsymbol{x}_i,\qquad
  S=\frac1N\sum_{i=1}^N(\boldsymbol{x}_i-\bar{\boldsymbol{x}})(\boldsymbol{x}_i-\bar{\boldsymbol{x}})^T.
  $$
  去掉常数后的平均负对数似然为
  $$
  \ell(\Sigma)=\log|\Sigma|+\operatorname{tr}(\Sigma^{-1}S)
  =\log\det\Sigma+\operatorname{tr}(\Sigma^{-1}S),
  $$
  其微分为
  $$
  d\ell=\operatorname{tr}\left((\Sigma^{-1}-\Sigma^{-1}S\Sigma^{-1})d\Sigma\right).
  $$
  因而
  $$
  \nabla_\Sigma\ell=(\Sigma^{-1}-\Sigma^{-1}S\Sigma^{-1})^T,
  $$
  若 $S\succ0$, 则正定域内唯一驻点为 $\hat\Sigma=S$, 联合 MLE 为 $\hat{\boldsymbol{\mu}}=\bar{\boldsymbol{x}},\hat\Sigma=S$; 若 $S$ 奇异, 则 $S\not\succ0$ 不属于 $\Sigma\succ0$ 域, 且标准 Gaussian likelihood 在 $\Sigma\succ0$ 上沿 $S$ 的零空间方向无界增大, 因而不存在有限的正定域 MLE; $\Sigma=S$ 只能表示退化的边界协方差, 不是普通非退化 Gaussian MLE. 上述样本协方差的分母仍为 $N$。

- **例 6【多元 logistic 回归】：** 令 $z=W\boldsymbol{x}$、$p=\operatorname{softmax}(z)$，其中 $W\in\mathbb{R}^{C\times d}$、$\boldsymbol{x}\in\mathbb{R}^{d\times1}$、$p,y,z\in\mathbb{R}^{C\times1}$，$y$ 为 one-hot 列向量，$L=-y^T\ln p$（$\ln$ 逐元素作用）。对标准基向量 $e_j$，
  $$
  \frac{dp_j}{p_j}=(e_j-p)^Tdz,\qquad j=1,\ldots,C.
  $$
  因而 $d(\ln p)=(I-\boldsymbol{1}p^T)dz$，且
  $$
  dL=-y^T d\ln p=-y^T(I-\boldsymbol{1}p^T)dz=(p-y)^Tdz.
  $$
  若 $[p,\ldots,p]=p\boldsymbol{1}^T$ 表示以 $p$ 为每一列的矩阵，则
  $$
  \nabla_zL=([p,\ldots,p]-I)y=p-y,
  $$
  固定 $\boldsymbol{x}$ 时 $dz=dW\boldsymbol{x}$，从而
  $$
  dL=\operatorname{tr}\left(\boldsymbol{x}(p-y)^TdW\right),\qquad
  \nabla_WL=(p-y)\boldsymbol{x}^T.
  $$

### Activation Functions

**PDF 原文：** Activation functions; course source: `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_4.pdf`

- **定义与导数：**
  $$
  \sigma(z)=\frac{1}{1+e^{-z}},\quad \sigma'(z)=\sigma(z)(1-\sigma(z));\qquad
  \tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}},\qquad \tanh'(z)=1-\tanh^2(z).
  $$
  ReLU 为 $\max(0,z)$，其导数在 $z>0$ 为 $1$、在 $z<0$ 为 $0$，$z=0$ 处取一个约定的次梯度；Leaky ReLU 为 $\max(\alpha z,z)$（$0<\alpha<1$），负半轴导数为 $\alpha$。
- **作用：** activation 向层叠加引入非线性；若所有层只含 affine map，整体仍是 affine map。softmax 将 logits 映射为和为 $1$ 的类别概率，通常用于分类输出层。

### Regularization for Deep Learning

**PDF 原文：** Regularization for Deep Learning; course source: `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_3.pdf`

- **目标与方法：** regularization 在经验损失之外加入复杂度偏好，以限制有效容量并改善泛化。常见方法包括 L1/L2 weight penalty、dropout、early stopping、data augmentation 和 label smoothing。
- **公式：** L2 项常写作 $\lambda\|W\|_F^2/2$；dropout 使用 Bernoulli mask，inverted 形式为 $\tilde h=m\odot h/q$，其中 $q$ 是保留率，推理时关闭随机 mask。
- 训练损失下降而 validation 损失上升表示泛化误差增大；可尝试正则化、数据增强或归一化等方法，但单独加入 BatchNorm 并不保证解决过拟合。

### Initialization and Normalization

- **核心概念：** 初始化应维持层间激活和梯度的合理方差；normalization 重新缩放中间表示，改善条件数和训练稳定性。
- **公式/方法：** Xavier 适合近似线性/tanh，He initialization 常取 $\operatorname{Var}(W)=2/n_{in}$ 配合 ReLU；一般归一化写为
  $$
  \hat x=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y=\gamma\hat x+\beta.
  $$
- **PyTorch-style BatchNorm：** 对输入 $x\in\mathbb R^{N\times C\times H\times W}$，每个 channel $c$ 沿 $(N,H,W)$ 统计，令 $m=NHW$：
  $$
  \mu_{\mathcal B,c}=\frac1m\sum_{i=1}^{m}x_{i,c},\qquad
  \sigma^2_{\mathcal B,c}=\frac1m\sum_{i=1}^{m}(x_{i,c}-\mu_{\mathcal B,c})^2.
  $$
  训练前向使用当前 batch 的 biased variance，并施加逐 channel affine parameters：
  $$
  \widehat x_{i,c}
  =\frac{x_{i,c}-\mu_{\mathcal B,c}}
  {\sqrt{\sigma^2_{\mathcal B,c}+\epsilon}},\qquad
  y_{i,c}=\gamma_c\widehat x_{i,c}+\beta_c.
  $$
  当 track_running_stats=True 时，PyTorch 的 momentum $\mu$ 是新 batch 统计量的权重：
  $$
  \operatorname{running\_mean}_c\leftarrow
  (1-\mu)\operatorname{running\_mean}_c+\mu\mu_{\mathcal B,c},
  $$
  $$
  \operatorname{running\_var}_c\leftarrow
  (1-\mu)\operatorname{running\_var}_c+\mu\widetilde\sigma^2_{\mathcal B,c},
  \qquad
  \widetilde\sigma^2_{\mathcal B,c}
  =\frac{m}{m-1}\sigma^2_{\mathcal B,c}\quad(m>1).
  $$
  训练归一化仍使用 biased variance；running_mean、running_var 是无梯度 buffers，随 state_dict 保存而非 optimizer parameters。$m=1$ 时无偏修正无定义，单元素 per-channel 的 BatchNorm training 统计退化。eval 模式且 track_running_stats=True 时使用冻结 running statistics：
  $$
  y_{i,c}=\gamma_c
  \frac{x_{i,c}-\operatorname{running\_mean}_c}
  {\sqrt{\operatorname{running\_var}_c+\epsilon}}+\beta_c,
  $$
  即固定的逐 channel affine transform；track_running_stats=False 时不维护 running buffers，训练和评估都使用当前输入的 batch statistics。LayerNorm 在每个样本的 feature axis 上统计；InstanceNorm 将每个样本的每个 channel 作为一组，GroupNorm 将每个样本的 channel 分成 $G$ 组，$G=1$ 退化为 LayerNorm、$G=C$ 退化为 InstanceNorm。

### Optimization Algorithms for Training Deep Models

**PDF 原文：** Optimization Algorithms for Training Deep Model; course source: `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_3.pdf`

- **更新规则：** SGD 使用 $W_{t+1}=W_t-\eta_tg_t$；momentum 使用 $v_t=\rho v_{t-1}+g_t$、$W_{t+1}=W_t-\eta_tv_t$；AdaGrad 以历史平方梯度的逐坐标累积缩放步长；RMSProp 将该累积替换为指数加权平均。
- **更新规则补充：** Nesterov 在 look-ahead 参数处计算梯度：
  $$
  \widetilde W_t=W_t+\rho(W_t-W_{t-1}),\qquad
  W_{t+1}=\widetilde W_t-\eta_t\nabla L(\widetilde W_t).
  $$
  AdaGrad 令 $G_t=G_{t-1}+g_t\odot g_t$，并按坐标更新
  $$
  W_{t+1}=W_t-\eta_t\frac{g_t}{\sqrt{G_t}+\epsilon}.
  $$
  RMSProp 将 $G_t$ 换为指数移动平均 $r_t=\rho r_{t-1}+(1-\rho)g_t\odot g_t$，从而避免 AdaGrad 学习率持续衰减。
- **Adam：** Adam 将 momentum 的一阶矩和 RMSProp 的二阶矩结合，并使用 $\hat m_t=m_t/(1-\beta_1^t)$、$\hat v_t=v_t/(1-\beta_2^t)$ 后更新 $W_{t+1}=W_t-\eta_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$。
- **学习率与实践：** step、cosine、linear、inverse-square-root、decay 和 warmup schedule 通过改变 $\eta_t$ 控制训练阶段的步长；mini-batch SGD 用批次平均梯度替代全数据梯度以降低每步计算量。Newton 方法利用 Hessian 的二阶局部近似，更新 $W_{t+1}=W_t-H_t^{-1}g_t$，在非凸目标上不保证稳定。
- Nesterov momentum 在光滑凸/强凸问题上有标准收敛率；对一般非凸深度网络不能保证到达全局最优，但仍可作为实践中的加速更新。若 full-batch gradient 为 $g_{GD}$、随机 mini-batch gradient 为 $g_{SGD}$，通常 $\mathbb E[g_{SGD}]=g_{GD}$ 而 $\operatorname{Var}(g_{GD})=0$、$\operatorname{Var}(g_{SGD})>0$。BatchNorm 每次 forward 使用当前 batch 统计量，因此 batch size 32 一次更新与 batch size 1 的 32 次梯度累积不等价；batch size 为 1 时，BatchNorm 的统计轴（CNN 还含 spatial positions）也不等于 LayerNorm 的 per-sample feature 轴。
- **光滑性与凸性：** $L$-smooth 表示 $\lVert\nabla f(u)-\nabla f(v)\rVert\le L\lVert u-v\rVert$；$\mu$-strongly convex 表示
  $$
  f(v)\ge f(u)+\nabla f(u)^T(v-u)+\frac{\mu}{2}\lVert v-u\rVert_2^2.
  $$
  $L$-smooth 函数满足 descent lemma
  $$
  f(v)\le f(u)+\nabla f(u)^T(v-u)+\frac{L}{2}\lVert v-u\rVert_2^2,
  $$
  这是步长选择、条件数和 Newton/accelerated gradient 分析的基础。

## Sequence Modelling

### Recurrent Nets

**PDF 原文：** Recurrent Neural Networks

**课件来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_7.pdf`

- RNN 在每个时间步复用同一递归函数：
  $$
  h_t=\phi(W_{xh}x_t+W_{hh}h_{t-1}+b_h),\qquad o_t=W_{hy}h_t+b_y.
  $$
  考试语境中通常取 $\phi=\tanh$；时间 Jacobian 的连乘在长期依赖下会导致 vanishing 或 exploding gradients。many-to-many、many-to-one 和 one-to-many 由输出读出的时间位置决定。
- BPTT 将递归展开并对各时刻损失求和；共享参数的梯度是各时间步贡献之和。truncated BPTT 只在有限窗口内传播梯度，并在窗口边界停止对历史 hidden state 的反向传播。
- 长时间 Jacobian 的连乘导致 vanishing 或 exploding gradients；全局范数裁剪将过大的梯度缩放到阈值以内。
- GRU 使用 sigmoid reset/update gates 和 tanh candidate：
  $$
  r_t=\sigma(W_{xr}x_t+W_{hr}h_{t-1}+b_r),\qquad
  z_t=\sigma(W_{xz}x_t+W_{hz}h_{t-1}+b_z),
  $$
  $$
  \widetilde h_t=\tanh\left(W_{xh}x_t+W_{hh}(r_t\odot h_{t-1})+b_h\right),\qquad
  h_t=z_t\odot h_{t-1}+(1-z_t)\odot\widetilde h_t.
  $$
  reset/update gates 使用 sigmoid，candidate 使用 tanh；reset gate 控制候选状态使用的历史信息，update gate 在旧状态和候选状态之间形成近似 identity 的 convex path，从而缓解 vanilla RNN 的长期梯度衰减并保留长程依赖。
- LSTM 用 input、forget、output gates 和 cell state 实现
  $$
  i_t=\sigma(a_i),\quad f_t=\sigma(a_f),\quad o_t=\sigma(a_o),\quad
  g_t=\tanh(a_g),
  $$
  $$
  c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad h_t=o_t\odot\tanh(c_t),
  $$
  其中 $a_i,a_f,a_o,a_g$ 是 $[x_t;h_{t-1}]$ 的 affine projections；input/forget/output gates 使用 sigmoid，candidate 和输出使用 tanh。forget gate 接近 $1$ 时，cell state 可保存长期信息并缓解梯度消失。在 gate values held fixed 时，cell-state memory path 的局部导数为 $\partial c_t/\partial c_{t-1}=f_t$，full total Jacobian 还可包含 gate-dependence terms。

### Seq2seq Models

**PDF 原文：** Sequence to Sequence with RNNs: Encoder--Decoder

**课件来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_8.pdf`

- encoder 递归生成 $h_t=f_W(x_t,h_{t-1})$；decoder 以 $s_t=g_U(y_{t-1},s_{t-1},c)$ 自回归生成输出。若固定 $c=h_T$，输入序列必须通过一个固定大小向量传递。
- 条件序列概率分解为
  $$
  p(y_{1:T'}\mid x)=\prod_{t=1}^{T'}p(y_t\mid y_{<t},x).
  $$
  decoder logits 可写为 $o_t=W_os_t+b_o$、$p_\theta(y_t\mid y_{<t},x)=\operatorname{softmax}(o_t)$；teacher forcing 的训练损失为
  $$
  \mathcal L_{\mathrm{seq2seq}}
  =-\sum_{t=1}^{T'}\log p_\theta(y_t\mid y_{<t},x).
  $$
  训练时使用真实前缀，推理时从 BOS 开始逐步反馈生成 token，直到 EOS。
- **BLEU-$N$：** 对 candidate 与 reference，clipped n-gram precision 为
  $$
  p_n=
  \frac{\sum_{g\in\mathcal G_n}
  \min\{\operatorname{count}_{\mathrm{cand}}(g),\operatorname{count}_{\mathrm{ref}}(g)\}}
  {\sum_{g\in\mathcal G_n}\operatorname{count}_{\mathrm{cand}}(g)}.
  $$
  令 candidate 长度为 $c$、reference 长度为 $r$，brevity penalty 为
  $$
  BP=\begin{cases}
  1,&c>r,\\
  \exp(1-r/c),&c\le r.
  \end{cases}
  $$
  则
  $$
  \operatorname{BLEU}_N
  =BP\cdot\exp\left(\sum_{n=1}^{N}w_n\log p_n\right),
  \qquad \sum_{n=1}^{N}w_n=1,
  $$
  此通用加权式可取常用均匀权重 $w_n=1/N$；指数约定不同：D2L 本章该页使用 $\operatorname{BLEU}_N=BP\cdot\prod_{n=1}^{N}p_n^{1/2^n}$，原论文常见写法为 $BP\cdot\prod_{n=1}^{N}p_n^{1/n}$。

### Autoregressive Language Models and Embeddings

- **Language model：** 对有限 token 集合的序列，autoregressive model 分解为
  $$
  p_\theta(y_{1:L}\mid x)=\prod_{t=1}^{L}p_\theta(y_t\mid x,y_{<t}),
  \qquad
  L_{\mathrm{NLL}}=-\sum_{t=1}^{L}\log p_\theta(y_t\mid x,y_{<t}).
  $$
  这等价于 next-token prediction；RNN、LSTM 和 causal Transformer 都可参数化条件分布。
- GPT 使用 causal mask 按 prefix 自回归预测；原始 BERT 使用 masked-language-model objective，同时利用左右 context，不能直接视为标准 left-to-right autoregressive language model。
- **Word embedding：** token 通过可学习向量表示 $e_w\in\mathbb{R}^{d}$；CBOW 用上下文向量预测中心词，Skip-Gram 用中心词预测窗口内上下文词，典型条件概率为
  $$
  p(w\mid c)=\frac{\exp(e_w^T e_c)}{\sum_{w'}\exp(e_{w'}^T e_c)}.
  $$
- **Beam search：** 自回归解码时维护 $K$ 个累计 log-probability 最高的部分序列，每步扩展后保留 top-$K$；它是近似最大概率序列的搜索过程，不等同于按模型分布独立采样。

### Attention in Sequence Models

**PDF 原文：** Attention and Transformers

**课件来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_8.pdf`

- additive seq2seq attention 计算 $e_{t,i}=f_{\mathrm{att}}(s_{t-1},h_i)$，归一化为 $\alpha_{t,i}=\operatorname{softmax}_i(e_{t,i})$，再形成上下文 $c_t=\sum_i\alpha_{t,i}h_i$。
- scaled dot-product attention 对 $Q,K,V$ 计算
  $$
  A=\operatorname{softmax}_{\mathrm{keys}}\left(\frac{QK^T}{\sqrt{d_k}}\right),\qquad Y=AV.
  $$
  cross-attention 的 query 来自 decoder，key/value 来自 encoder；self-attention 的三者来自同一序列。
- **维度与反向：** $Q\in\mathbb{R}^{N_q\times d_k}$、$K\in\mathbb{R}^{N_k\times d_k}$、$V\in\mathbb{R}^{N_k\times d_v}$，因此 $A\in\mathbb{R}^{N_q\times N_k}$、$Y\in\mathbb{R}^{N_q\times d_v}$。对一行 softmax，Jacobian 为 $\operatorname{diag}(\alpha)-\alpha\alpha^T$；attention 的梯度沿 $Y=AV$、$A=\operatorname{softmax}(QK^T/\sqrt{d_k})$ 和线性投影逐层反向传播。
- causal mask 将未来位置的 score 置为 $-\infty$ 后再归一化；positional encoding 为输入提供顺序信息。multi-head attention 将模型维度分成多个 head，拼接后经输出投影；Transformer 将其与前馈层、残差连接和 LayerNorm 组合。若 $d_{\mathrm{model}}$ 固定且每个 head 宽度为 $d_{\mathrm{model}}/H$，标准 Q/K/V/O 投影参数量近似与 $H$ 无关；若每个 head 宽度固定而增大 $H$，则 $d_{\mathrm{model}}$ 同时增大，参数量才随之增加。

## Generative Models

### Basic Generative-Model Concepts

**PDF 原文：** 5) Generative models: basic concepts of generative model; basic definition and idea of energy-based model, flow model, VAE and GAN

- **核心概念：** generative model 估计 $p(x)$、$p(x,z)$ 或可采样的隐式分布；discriminative model 直接估计 $p(y\mid x)$ 或决策边界。
- **Forward 与 reverse KL：** 令 $p$ 为 data/reference distribution、$q_\theta$ 为 model distribution，
  $$
  D_{\mathrm{KL}}(p\|q_\theta)
  =\mathbb E_{p}\log\frac{p(x)}{q_\theta(x)},\qquad
  D_{\mathrm{KL}}(q_\theta\|p)
  =\mathbb E_{q_\theta}\log\frac{q_\theta(x)}{p(x)}.
  $$
  两者均非负且在分布几乎处处相等时取零，但通常不对称。有限 forward KL 必须满足
  $\operatorname{supp}(p)\subseteq\operatorname{supp}(q_\theta)$，有限 reverse KL 必须满足
  $\operatorname{supp}(q_\theta)\subseteq\operatorname{supp}(p)$；前者是 zero-avoiding，后者是 zero-forcing。受限 unimodal family 中常把两者分别称为 mode-covering 和 mode-seeking，但这不是对任意 expressive model 的无条件结论。MLE 对应
  $$
  \arg\min_\theta D_{\mathrm{KL}}(p_{\mathrm{data}}\|q_\theta)
  =\arg\max_\theta\mathbb E_{p_{\mathrm{data}}}\log q_\theta(x),
  $$
  而 VAE 的 variational inference 通过
  $$
  \log p_\theta(x)=\operatorname{ELBO}(q_\phi;x)
  +D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\middle\|p_\theta(z\mid x)\right)
  $$
  最小化 reverse posterior KL。
- **Jensen--Shannon divergence：** 令 $m=(p+q)/2$，则
  $$
  \operatorname{JSD}(p\|q)
  =\frac12D_{\mathrm{KL}}(p\|m)+\frac12D_{\mathrm{KL}}(q\|m).
  $$
  当熵项有限或有定义时，
  $$
  \operatorname{JSD}(p\|q)
  =H(m)-\frac12H(p)-\frac12H(q).
  $$
  若 $Z\sim\operatorname{Bernoulli}(1/2)$ 且 $X\mid Z=0\sim p$、$X\mid Z=1\sim q$，则
  $\operatorname{JSD}(p\|q)=I(X;Z)$。JSD 对称、非负，使用 natural logarithm 时
  $$
  0\le\operatorname{JSD}(p\|q)\le\log2,
  $$
  且支撑集不交时取上界 $\log2$。原始 GAN 的最优 discriminator
  $$
  D^*(x)=\frac{p_{\mathrm{data}}(x)}
  {p_{\mathrm{data}}(x)+p_g(x)}
  $$
  使
  $$
  V(D^*,G)=-\log4+2\,\operatorname{JSD}(p_{\mathrm{data}}\|p_g).
  $$
  在支撑分离且局部保持分离时，JSD 已饱和，optimal-discriminator minimax 对 generator 的局部梯度可为零。
- 生成样本虽为 synthetic data，仍可能继承或放大训练数据与部署过程中的偏差、隐私、版权、误导和滥用问题；“非真实观测”不等价于“无使用风险”。
- **方法/评价：** maximum likelihood、ELBO、adversarial objective 和 score matching 对应不同训练目标；评价要同时考虑 sample quality、diversity 和 likelihood/coverage。
- **Score matching：** 令 $s_\theta(x)=\nabla_x\log p_\theta(x)$，其中 $x\in\mathbb{R}^{d}$ 且 $s_\theta:\mathbb{R}^{d}\to\mathbb{R}^{d}$；Fisher divergence 的等价目标（忽略与参数无关的常数）为
  $$
  L(\theta)=\mathbb{E}_{p_{\mathrm{data}}}\left[\frac12\lVert s_\theta(x)\rVert_2^2+\operatorname{tr}\left(\nabla_xs_\theta(x)\right)\right]+C,
  $$
  其中 $\nabla_xs_\theta(x)\in\mathbb{R}^{d\times d}$ 是 score 的 Jacobian，trace 为其对角线元素之和。

### Energy-Based Models

**PDF 原文：** basic definition and idea of energy-based model

- **核心概念：** 用能量函数 $E_\theta(x)$ 表示相对偏好，概率形式为
  $$
  p_\theta(x)=\frac{\exp[-E_\theta(x)]}{Z_\theta},\qquad
  Z_\theta=\int\exp[-E_\theta(u)]\,du,
  $$
  离散状态把 integral 换为 sum，并要求 $0<Z_\theta<\infty$。
- **Boltzmann 二次能量：** 对 $x\in\mathbb{R}^{d}$、$W\in\mathbb{R}^{d\times d}$，二次能量可写为 $E_\theta(x)=-\tfrac12x^TWx$。若 $W$ 作为无约束矩阵参数，则
  $$
  dE_\theta=-\frac12\operatorname{tr}(xx^T dW),\qquad
  \nabla_W E_\theta=-\frac12xx^T\in\mathbb{R}^{d\times d}.
  $$
  对连续 $x$, 要求 $\operatorname{sym}(W)$ negative definite（等价于 $E$ coercive）以保证 $Z<\infty$；有限离散 Boltzmann 状态不需要这一连续可积性条件。
- **训练梯度：** 负对数似然
  $\mathcal L(\theta)=-\mathbb E_{p_{\mathrm{data}}}\log p_\theta(x)$
  的梯度为
  $$
  L(\theta)=\mathbb{E}_{x\sim p_{\mathrm{data}}}E_\theta(x)+\log Z_\theta,\qquad
  \nabla_\theta\log Z_\theta=-\mathbb{E}_{x\sim p_\theta}\nabla_\theta E_\theta(x),
  $$
  因而
  $$
  \nabla_\theta L
  =\mathbb{E}_{p_{\mathrm{data}}}\nabla_\theta E_\theta
  -\mathbb{E}_{p_\theta}\nabla_\theta E_\theta.
  $$
- **采样：** Metropolis--Hastings 从 $q(x\to x')$ 提议候选点，并以
  $$
  a(x\to x')=\min\left\{1,\frac{p_\theta(x')q(x'\to x)}{p_\theta(x)q(x\to x')}\right\}
  $$
  接受；当 $p_\theta(x)\propto e^{-E_\theta(x)}$ 时归一化常数在比值中抵消。Gibbs sampling 每次选择一个坐标并从条件分布 $p_\theta(x_i\mid x_{-i})$ 重采样，保留其他坐标。Langevin dynamics 使用 score $s_\theta(x)=\nabla_x\log p_\theta(x)$ 更新
  $$
  x_{k+1}=x_k+\epsilon s_\theta(x_k)+\sqrt{2\epsilon}\,\xi_k,\qquad \xi_k\sim\mathcal{N}(0,I).
  $$
- **Hopfield 与 Boltzmann machine：** 对称权重的 Hopfield 网络把记忆模式设为局部低能量状态；二部图结构的 Restricted Boltzmann Machine 允许可见层与隐藏层交替、并行地进行 Gibbs 更新。相同规模下，RBM 的 block-Gibbs sweep 通常比同侧存在相互作用、需逐坐标更新的 Boltzmann Machine 更快。
- **Hopfield、Boltzmann machine 与 RBM 公式：** 二值 Hopfield 状态 $s\in\{-1,+1\}^d$ 使用对称 $W=W^T$ 的能量
  $$
  E(s)=-\frac12s^TWs-b^Ts,
  $$
  异步更新 $s_i\leftarrow\operatorname{sign}(\sum_jW_{ij}s_j+b_i)$。一般 Boltzmann Machine 是无向随机二值图模型，用同类能量和逐坐标 Gibbs 条件采样；其最大似然梯度是 data phase 与 model phase 的期望差。RBM 是 visible $v$ 与 hidden $h$ 之间有边、同层无边的二部图：
  $$
  E(v,h)=-a^Tv-b^Th-v^TWh,
  $$
  $$
  p(h_j=1\mid v)=\sigma(b_j+W_{:j}^Tv),\qquad
  p(v_i=1\mid h)=\sigma(a_i+W_{i:}h).
  $$
  因而一个 block-Gibbs sweep 可并行更新整个 hidden layer，再并行更新整个 visible layer；contrastive divergence 近似其 negative phase。
- **方法/代价：** 训练常需 MCMC、contrastive divergence 或近似负样本；难点是计算/估计 $Z_\theta$ 和有效采样。

### Autoregressive Generative Models

**PDF 原文：** Autoregressive Models; Maximum Likelihood Estimation; Autoregressive Models of Images

**课程来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_13.pdf`

- **核心概念：** 把数据写成有序序列 $x=(x_1,\ldots,x_T)$，用 chain rule 分解联合分布：
  $$
  p_\theta(x)=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t}),\qquad x_{<t}=(x_1,\ldots,x_{t-1}).
  $$
- **最大似然：** 对独立训练样本 $\{x^{(i)}\}_{i=1}^{N}$，
  $$
  \theta^*=\arg\max_\theta\prod_{i=1}^{N}p_\theta(x^{(i)})
  =\arg\max_\theta\sum_{i=1}^{N}\log p_\theta(x^{(i)}).
  $$
  每个条件分布可由 RNN 或 masked Transformer 参数化。
- **图像序列化：** 可按 scanline 顺序把图像表示为 8-bit subpixel 序列，每个位置预测 256 类分类分布；训练能并行计算各条件项，生成必须按序采样，序列长度越大采样代价越高。

### Flow Models

**PDF 原文：** flow model

- **核心概念：** normalizing flow 用可逆变换 $x=f_\theta(z)$ 将简单先验映射到数据分布，并通过 change of variables 计算精确 likelihood。
- **公式：** $\log p_X(x)=\log p_Z(f^{-1}(x))+\log|\det J_{f^{-1}}(x)|$；结构通常要求逆变换和 Jacobian determinant 可高效计算。
- 主变换路径上的普通 ReLU 将整个负半轴映射到零，非一一映射，不能直接作为 flow 的 bijective transform；conditioner network 本身不必可逆。
- **复合变换：** 若 $f=f_K\circ\cdots\circ f_1$ 是 $\mathbb{R}^{d}\to\mathbb{R}^{d}$ 的双射，$z_0=z$、$z_i=f_i(z_{i-1})$、$x=z_K$，则
  $$
  p_X(x)=p_Z(z_0)\left|\det J_f(z_0)\right|^{-1},\qquad
  \log p_X(x)=\log p_Z(z_0)-\sum_{i=1}^{K}\log\left|\det J_{f_i}(z_{i-1})\right|,
  $$
  其中 $J_{f_i}(z_{i-1})\in\mathbb{R}^{d\times d}$。
- **典型结构：** NICE 使用加性 coupling，$x_a=z_a$、$x_b=z_b+\mu_\theta(z_a)$，其 Jacobian determinant 为 $1$；Real-NVP 的 forward map 为
  $$
  x_a=z_a,\qquad x_b=z_b\odot\exp(\alpha_\theta(z_a))+\mu_\theta(z_a),qquad
  \log|\det J_{x\leftarrow z}|=\sum_i\alpha_\theta(z_a)_i,
  $$
  inverse map 为 $z_a=x_a$、$z_b=(x_b-\mu_\theta(x_a))\odot\exp(-\alpha_\theta(x_a))$，且 $\log|\det J_{z\leftarrow x}|=-\sum_i\alpha_\theta(x_a)_i$。Glow 的可逆 $1\times1$ 卷积对每个空间位置使用 $W$，若特征图为 $h\times w$，则 $\log|\det J|=hw\log|\det W|$。
- **Autoregressive flow：** AF 的 $x\to z$ 变换可并行计算 likelihood、训练较快，而 $z\to x$ 采样需按坐标顺序进行；IAF 的 $z\to x$ 采样可并行、但 $x\to z$ 训练较慢。两者通过三角 Jacobian 在保持可逆的同时降低行列式计算成本。
- **Continuous normalizing flow：** 对 ODE $dz_t=f_\theta(z_t,t)\,dt$，瞬时 change-of-variables 为
  $$
  \frac{d}{dt}\log p(z_t)
  =-\operatorname{tr}\left(\frac{\partial f_\theta}{\partial z_t}\right).
  $$
  不显式计算完整 Jacobian 时，若随机向量 $v$ 满足 $\mathbb{E}[vv^T]=I$，Hutchinson 恒等式给出
  $$
  \operatorname{tr}(J)=\mathbb{E}_v[v^TJv].
  $$
- **与 Rectified Flow 的区别：** Lecture 14 的 rectified flow 学习从噪声分布到数据分布的时间依赖 velocity field，并用数值积分采样；它的训练式不等同于上述可逆变换的 change-of-variables 精确 likelihood。

### Variational Autoencoders

**PDF 原文：** Variational Autoencoders (VAEs); Variational Autoencoders (ELBO); Variational Autoencoders: Training; Variational Autoencoders: Sampling

**课程来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_13.pdf`; `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_14.pdf`

- **概率模型：** 先验 $p(z)$ 与 decoder $p_\theta(x\mid z)$ 定义联合分布 $p_\theta(x,z)=p_\theta(x\mid z)p(z)$；encoder $q_\phi(z\mid x)$ 是对不可直接计算后验 $p_\theta(z\mid x)$ 的变分近似。常用设定为 $p(z)=\mathcal N(0,I)$、$q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x)))$。
- **ELBO 与 Jensen 推导：** 对任意归一化的 $q_\phi(z\mid x)$，
  $$
  \mathcal L_{\mathrm{ELBO}}(x)
  =\mathbb E_{q_\phi(z\mid x)}
  \left[\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right].
  $$
  由 $\log$ 的凹性，
  $$
  \begin{aligned}
  \mathcal L_{\mathrm{ELBO}}(x)
  &\le \log\mathbb E_{q_\phi}
  \left[\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right]
  =\log p_\theta(x),\\
  \log p_\theta(x)
  &=\mathcal L_{\mathrm{ELBO}}(x)
  +D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\middle\|p_\theta(z\mid x)\right).
  \end{aligned}
  $$
  右侧 KL 是 variational gap，且当 $q_\phi(z\mid x)=p_\theta(z\mid x)$ 几乎处处成立时取零。展开联合分布得到
  $$
  \mathcal L_{\mathrm{ELBO}}
  =\mathbb E_{q_\phi}[\log p_\theta(x\mid z)]
  -D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\middle\|p(z)\right).
  $$
- **VAE loss 与 Gaussian decoder：** 最大化 ELBO 等价于最小化负 ELBO
  $$
  \mathcal L_{\mathrm{VAE}}
  =\underbrace{-\mathbb E_{q_\phi}[\log p_\theta(x\mid z)]}_{\mathrm{reconstruction\ NLL}}
  +\underbrace{D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z))}_{\mathrm{prior\ regularization}}.
  $$
  令 $\epsilon\sim\mathcal N(0,I)$，重参数化为
  $$
  z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon.
  $$
  对角高斯先验下，
  $$
  D_{\mathrm{KL}}(q_\phi\|p)=\frac12\sum_j\left(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\right).
  $$
- **Gaussian reconstruction coefficient：** 若 $x\in\mathbb R^d$ 且
  $p_\theta(x\mid z)=\mathcal N(\mu_\theta(z),\sigma_x^2I)$，其中 $\sigma_x^2$ 固定，则
  $$
  -\log p_\theta(x\mid z)
  =\frac d2\log(2\pi\sigma_x^2)
  +\frac{1}{2\sigma_x^2}\lVert x-\mu_\theta(z)\rVert_2^2.
  $$
  因而取 $q_\phi$ 期望后，平方和的系数仍为 $1/(2\sigma_x^2)$；若 MSE 定义为按坐标平均的 $\lVert x-\mu_\theta(z)\rVert_2^2/d$，其系数为 $d/(2\sigma_x^2)$。
- **梯度估计：** score-function estimator 在正则条件下满足
  $$
  \nabla_\phi\mathbb E_{q_\phi(z\mid x)}[f(z)]
  =\mathbb E_{q_\phi}[f(z)\nabla_\phi\log q_\phi(z\mid x)],
  $$
  通常无偏但方差较高；连续高斯 latent 的重参数化 $z=\mu_\phi+\sigma_\phi\odot\epsilon$ 使用 pathwise gradient，通常更稳定。离散 latent 可用 Gumbel--Softmax 或 VQ/straight-through 近似。
- **VAE 与 beta-VAE：** 标准 VAE 对应 $\beta=1$，而 beta-VAE 使用
  $$
  \mathcal L_{\beta\text{-VAE}}
  =-\mathbb E_{q_\phi}[\log p_\theta(x\mid z)]
  +\beta D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z)).
  $$
  当 $\beta>1$ 时，目标对 KL/rate 的惩罚更强，在 reconstruction trade-off 下倾向减少保留的信息，但这不是对所有数据和优化过程的单调定理。令 aggregated posterior
  $q_\phi(z)=\int p_{\mathrm{data}}(x)q_\phi(z\mid x)\,dx$，且 prior factorizes 为 $p(z)=\prod_jp(z_j)$，则
  $$
  \mathbb E_{p_{\mathrm{data}}(x)}
  D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\middle\|p(z)\right)
  =I_q(X;Z)
  +D_{\mathrm{KL}}\!\left(q_\phi(z)\middle\|\prod_jq_\phi(z_j)\right)
  +\sum_jD_{\mathrm{KL}}\!\left(q_\phi(z_j)\middle\|p(z_j)\right).
  $$
  第二项是 total correlation；该分解说明 beta-VAE 同时约束 rate、total correlation 和边缘先验匹配，但不保证 semantic disentanglement，过强正则化可导致 posterior collapse。条件 VAE 将条件 $y$ 输入 encoder/decoder，并使用相应的 conditional ELBO。
- **Labeled 条件 VAE/GAN：** 对 labeled pair $(x,y)$，conditional VAE 定义
  $$
  p_\theta(x\mid y)=\int p_\theta(x\mid z,y)p(z\mid y)\,dz,\qquad
  q_\phi(z\mid x,y),
  $$
  其 conditional ELBO 与负 ELBO 分别为
  $$
  \log p_\theta(x\mid y)\ge
  \mathbb E_{q_\phi(z\mid x,y)}\log p_\theta(x\mid z,y)
  -D_{\mathrm{KL}}\!\left(q_\phi(z\mid x,y)\middle\|p(z\mid y)\right),
  $$
  $$
  \mathcal L_{\mathrm{cVAE}}
  =-\mathbb E_q\log p_\theta(x\mid z,y)
  +D_{\mathrm{KL}}\!\left(q_\phi(z\mid x,y)\middle\|p(z\mid y)\right).
  $$
  条件 $y$ 同时进入 encoder 的 $q_\phi(z\mid x,y)$ 和 decoder 的 $p_\theta(x\mid z,y)$；采样时先指定或按 $\widehat p(y)$ 采样 $y$，再取 $z\sim p(z\mid y)$、$x\sim p_\theta(x\mid z,y)$。Conditional GAN 使用同一条件构造 real/fake pair：
  $$
  \min_\theta\max_\phi\ 
  \mathbb E_{(x,y)\sim p_{\mathrm{data}}}\log D_\phi(x,y)
  +\mathbb E_{z\sim p_z,\;y\sim\widehat p(y)}
  \log\left(1-D_\phi(G_\theta(z,y),y)\right).
  $$
  因而 cGAN 在 generator 与 discriminator 的输入中都注入 $y$，按目标 $y$ 和 $z\sim p_z$ 生成 $G_\theta(z,y)$。
- **离散 latent：** Gumbel-softmax 用 $g_i$ 为独立 Gumbel 噪声的 logits 重参数化
  $$
  \widetilde z_i=\operatorname{softmax}\left(\frac{\ell_i+g_i}{\tau}\right),
  $$
  当 $\tau\to0$ 时趋近 one-hot。VQVAE 以 codebook $\{e_k\}$ 做最近邻量化 $v_i=\arg\min_k\lVert z_{e,i}-e_k\rVert_2$、$z_{q,i}=e_{v_i}$，并用 straight-through 估计器
  $$
  z_q\leftarrow z_e+\operatorname{sg}(z_q-z_e)
  $$
  其中 $\operatorname{sg}$ 为 stop-gradient，直通估计器只把重构梯度传回 $z_e$；典型量化损失为
  $$
  \lVert\operatorname{sg}(z_e)-z_q\rVert_2^2+\beta\lVert z_e-\operatorname{sg}(z_q)\rVert_2^2.
  $$
  dictionary/codebook embedding 是按离散 index 直接 lookup；Gumbel--Softmax 需要对所有 category logits 做可微 soft assignment。高维时 lookup 可能更省计算，但两者的优劣依赖 codebook 大小、temperature 和是否需要可微训练。生成时先训练离散 latent 的 autoregressive prior $p(v)=\prod_t p(v_t\mid v_{<t})$，再从该 prior 采样并解码。
- **一般高斯 KL：** 对 $q_0=\mathcal N(\mu_0,\Sigma_0)$、$q_1=\mathcal N(\mu_1,\Sigma_1)$，其中 $\mu_i\in\mathbb{R}^{d}$、$\Sigma_i\in\mathbb{R}^{d\times d}$ 且 $\Sigma_i\succ0$，
  $$
  D_{\mathrm{KL}}(q_0\|q_1)=\frac12\left[\operatorname{tr}(\Sigma_1^{-1}\Sigma_0)+(\mu_1-\mu_0)^T\Sigma_1^{-1}(\mu_1-\mu_0)-d+\log\frac{\det\Sigma_1}{\det\Sigma_0}\right].
  $$
- **Gaussian identities：** 若 $X$ 的均值和协方差为 $\mu,\Sigma$，则
  $$
  \operatorname{Cov}(AX+b)=A\Sigma A^T,\qquad
  \mathbb{E}\left[(X-a)^TM(X-a)\right]
  =\operatorname{tr}(M\Sigma)+(\mu-a)^TM(\mu-a).
  $$
- **采样：** 训练完成后从 $z\sim p(z)$ 采样，再由 decoder 采样或取均值生成 $x$；对角 prior 提供独立坐标的先验，但不保证每个坐标对应真实语义因素。

### Generative Adversarial Networks

**PDF 原文：** Generative Adversarial Networks; Generative Adversarial Networks: Training Objective; Generative Adversarial Networks: Summary

**课程来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_14.pdf`

- **模型：** 从简单先验 $z\sim p(z)$ 采样，经 generator $x=G(z)$ 得到分布 $p_G$；discriminator $D(x)\in(0,1)$ 估计输入来自 $p_{\mathrm{data}}$ 的概率。
- **minimax 目标：**
  $$
  \min_{\theta}\max_{\phi} V(\phi,\theta)
  =\mathbb E_{x\sim p_{\mathrm{data}}}\log D_\phi(x)
  +\mathbb E_{z\sim p_z}\log\left(1-D_\phi(G_\theta(z))\right).
  $$
  这是 discriminator 最大化、generator 最小化的 zero-sum objective。
- **理想最优性：** 固定 $p_G$ 且逐点最优训练 discriminator 时，
  $$
  D_\phi^*(x)=\frac{p_{\mathrm{data}}(x)}
  {p_{\mathrm{data}}(x)+p_G(x)}.
  $$
  代回 value function 得
  $$
  V(D^*,G)=-\log 4+
  2\,\operatorname{JSD}(p_{\mathrm{data}}\|p_G).
  $$
  因而理想容量和优化条件下的分布均衡为
  $p_G=p_{\mathrm{data}}$、$D_\phi^*(x)=1/2$。
- **实际 D-step：** 对 real minibatch $x$ 和 latent minibatch $z$，令 fake sample 为
  $\operatorname{detach}(G_\theta(z))$，最小化 binary cross-entropy
  $$
  \mathcal L_D
  =-\mathbb E_{x\sim p_{\mathrm{data}}}\log D_\phi(x)
  -\mathbb E_{z\sim p_z}
  \log\left(1-D_\phi(\operatorname{detach}(G_\theta(z)))\right).
  $$
  real target 为 $1$、fake target 为 $0$；detach 使该步只更新 $\phi$，梯度不传回 $\theta$。
- **实际 G-step：** original saturating minimax generator loss 为
  $$
  \mathcal L_G^{\mathrm{sat}}
  =\mathbb E_{z\sim p_z}\log\left(1-D_\phi(G_\theta(z))\right),
  $$
  practical non-saturating loss 为
  $$
  \mathcal L_G^{\mathrm{NS}}
  =-\mathbb E_{z\sim p_z}\log D_\phi(G_\theta(z)).
  $$
  G-step 不更新 discriminator 参数 $\phi$，但 fake sample 不 detach，计算图中的梯度仍须穿过 $D_\phi$ 到达 generator 参数 $\theta$。
- **Alternating training：** 每轮使用 fresh minibatches 重复 $k$ 次 D-step，再执行一次 G-step：
  $$
  \underbrace{\mathrm{D\text{-}step},\ldots,\mathrm{D\text{-}step}}_{k\ \mathrm{times}}
  \longrightarrow \mathrm{G\text{-}step}.
  $$
  D-step 使用 detached fake；随后 G-step 固定 $\phi$ 做参数更新并最小化 $\mathcal L_G^{\mathrm{NS}}$。
- **WGAN：** 对具有有限一阶矩的分布 $P_r,P_g$，Wasserstein-1 目标为
  $$
  W_1(P_r,P_g)
  =\inf_{\gamma\in\Pi(P_r,P_g)}
  \mathbb E_{(x,y)\sim\gamma}\lVert x-y\rVert.
  $$
  Kantorovich--Rubinstein 对偶为
  $$
  W_1(P_r,P_g)
  =\sup_{\lVert f\rVert_L\le1}
  \left(\mathbb E_{x\sim P_r}f_\phi(x)
  -\mathbb E_{\widetilde x\sim P_g}f_\phi(\widetilde x)\right).
  $$
  对偶要求 critic $f_\phi$ 为 $1$-Lipschitz，且输出任意实数，不使用 sigmoid 或 probability interpretation。令 $\widetilde x=G_\theta(z)$，critic 可最大化
  $$
  \mathcal J_D=\mathbb E_{x\sim P_r}f_\phi(x)-\mathbb E_{z\sim p_z}f_\phi(G_\theta(z)),
  $$
  或最小化其相反数；generator 最小化
  $$
  \mathcal L_G=-\mathbb E_{z\sim p_z}f_\phi(G_\theta(z)),
  $$
  即提高 fake sample 的 critic score。
- **概念性评价：** Inception Score 以生成样本的类别置信度与边际类别分布的 KL 衡量质量和多样性；FID 在特征空间比较真实与生成分布的均值和协方差：
  $$
  \operatorname{FID}=\lVert\mu_r-\mu_g\rVert_2^2+
  \operatorname{tr}\left(\Sigma_r+\Sigma_g-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\right).
  $$
- **潜变量插值：** 对 $z_0,z_1$ 可取 $z_t=t z_0+(1-t)z_1$，再计算 $G(z_t)$，得到潜空间中的连续样本轨迹。

## GNN and Diffusion Models（题单补充；课程讲义另有覆盖）

### Message Passing and Graph Neural Networks

**PDF 原文：** Message passing and graph neural networks

- **核心概念：** GNN 在图上通过 message、aggregation、update 传播节点表示：$h_v^{(l+1)}=U_l(h_v^{(l)},A_l(\{h_u^{(l)}:u\in\mathcal N(v)\}))$。
- **GCN 矩阵传播：** 对通常的无向非负图，令行式节点特征 $H^{(l)}\in\mathbb R^{n\times d_l}$、邻接矩阵 $A\in\mathbb R^{n\times n}$，加入 self-loop 后
  $$
  \widetilde A_0=A+I_n,\qquad
  \widetilde D_{ii}=\sum_j(\widetilde A_0)_{ij},\qquad
  \widetilde A=\widetilde D^{-1/2}\widetilde A_0\widetilde D^{-1/2}.
  $$
  对每个节点先做加权邻居聚合：
  $$
  h_v^{(l+1)}
  =\sigma\left(\sum_{u=1}^{n}\widetilde A_{vu}h_u^{(l)}W^{(l)}+b^{(l)}\right).
  $$
  将所有节点结果按行堆叠即得矩阵传播式。Renormalization trick 将直接传播算子
  $I+D^{-1/2}AD^{-1/2}$ 替换为 $\widetilde D^{-1/2}(A+I_n)\widetilde D^{-1/2}$，其中 $\widetilde D$ 由加自环后的 $A+I_n$ 重新计算。
  标准传播为
  $$
  H^{(l+1)}
  =\sigma\left(\widetilde A H^{(l)}W^{(l)}+b^{(l)}\right),
  \qquad
  W^{(l)}\in\mathbb R^{d_l\times d_{l+1}},\quad
  b^{(l)}\in\mathbb R^{d_{l+1}},
  $$
  其中 $b^{(l)}$ 沿 $n$ 个节点行 broadcast，输出为 $\mathbb R^{n\times d_{l+1}}$。对无向非负图，未作 renormalization 的传播算子谱半径至多为 $2$，而 self-loop 后的对称归一化算子特征值位于 $[-1,1]$，控制反复传播的谱尺度并保留自身特征；对有向或带符号的 $A$，这些对称谱界不自动成立。随机游走归一化也可取 $\widehat A=\widetilde D^{-1}\widetilde A_0$，维度相同。
- GCN 的参数矩阵只由 feature dimensions 决定，与 node count $n$ 无关，因此可复用于节点数不同的图；若把所有节点 embedding flatten 成固定向量，readout 才会引入对 $n$ 的依赖。将 graph convolution 写成 masked self-attention 时，mask 只允许邻居（通常含 self-loop），并把 attention weights 固定或约束为图归一化系数 $\widetilde A_{uv}$：
  $$
  h'_v=\sigma\left(\sum_{u\in\widetilde{\mathcal N}(v)}\widetilde A_{vu}Wh_u\right).
  $$
- **性质/代价：** 聚合应对邻居置换不变；每层计算通常与边数和隐藏维度相关。层数增加感受野，但可能出现 oversmoothing 和 oversquashing。

### Diffusion, Denoising and Score-Based Ideas

**PDF 原文：** Diffusion Models: Intuition; Diffusion Models: Rectified Flow; Classifier-Free Guidance (CFG); Latent Diffusion Models (LDMs); Diffusion is a Latent Variable Model; Diffusion Learns the Score Function; Diffusion Solves Stochastic Differential Equations

**课程来源：** `04_deep_learning/materials/course_Stanford CS231n Deep Learning for Computer Vision (Spring 2026)/lecture_14.pdf`

- **基本过程：** 取数据 $x\sim p_{\mathrm{data}}$ 和简单噪声 $z\sim p_{\mathrm{noise}}$，构造一族带噪变量 $x_t$；训练网络根据 $(x_t,t)$ 预测去噪方向，采样时从 $x_1\sim p_{\mathrm{noise}}$ 逐步回到 $x_0$。
- **Rectified Flow：** 令 $t\sim\operatorname{Uniform}(0,1)$，
  $$
  x_t=(1-t)x+t z,\qquad v^*=z-x.
  $$
  用平方损失训练 velocity predictor：
  $$
  \min_\theta\;\mathbb E\left[\|f_\theta(x_t,t)-v^*\|_2^2\right].
  $$
  以 $x_1\sim p_{\mathrm{noise}}$ 为起点，用 Euler 近似沿反向时间积分，例如步长 $1/T$ 时 $x\leftarrow x-f_\theta(x_t,t)/T$。
- **条件与 CFG：** 条件 rectified flow 将 $y$ 输入网络以学习 $p(x\mid y)$。训练时随机丢弃 $y$，使同一网络得到无条件方向 $v_{\varnothing}$ 和条件方向 $v_y$；采样使用
  $$
  v_{\mathrm{cfg}}=v_{\varnothing}+w(v_y-v_{\varnothing}),
  $$
  以增强条件信号, 其中 $w=0$ 为 unconditional、$w=1$ 为 conditional。
- **Classifier guidance 与 CFG score：** 对每个噪声级 $t$，令
  $$
  s_t(x_t)=\nabla_{x_t}\log p_t(x_t).
  $$
  在前向 Markov 图 $y\to x_0\to\cdots\to x_t\to x_{t+1}$ 中, 给定 $x_t$ 时 $y$ 与 $x_{t+1}$ 条件独立, 因此
  $$
  p(x_t\mid x_{t+1},y)=
  \frac{p(x_t\mid x_{t+1})p(y\mid x_t)}{p(y\mid x_{t+1})}.
  $$
  Bayes 分解
  $$
  p_t(x_t\mid y)=\frac{p_t(x_t)p_t(y\mid x_t)}{p_t(y)}
  $$
  给出
  $$
  \nabla_{x_t}\log p_t(x_t\mid y)
  =s_t(x_t)+\nabla_{x_t}\log p_t(y\mid x_t).
  $$
  Classifier guidance 使用独立的 noisy classifier $p_\phi(y\mid x_t,t)$，令
  $g_\phi=\nabla_{x_t}\log p_\phi(y\mid x_t,t)$，并取
  $$
  s_{\mathrm{CG}}=s_t+\lambda g_\phi,\qquad
  \widehat\epsilon_{\mathrm{CG}}
  =\epsilon_\theta-\lambda\sigma_t g_\phi
  $$
  （当 $s_t=-\epsilon_\theta/\sigma_t$）。对应每噪声级目标为
  $\widehat p_{t,\lambda}(x_t\mid y)\propto p_t(x_t)p_t(y\mid x_t)^\lambda$；$\lambda=1$ 才对应精确 classifier posterior 的理想情形。
  Classifier-free guidance 不另训 classifier，而由同一 conditional model 的 null branch 和 condition branch 得到
  $$
  s_{\varnothing}=\nabla_{x_t}\log p_t(x_t),\qquad
  s_y=\nabla_{x_t}\log p_t(x_t\mid y),\qquad
  s_y-s_{\varnothing}=\nabla_{x_t}\log p_t(y\mid x_t).
  $$
  以 unconditional branch 为基准时
  $$
  s_{\mathrm{CFG}}=s_{\varnothing}+w(s_y-s_{\varnothing}),\qquad
  \widehat\epsilon_{\mathrm{CFG}}
  =\epsilon_{\varnothing}+w(\epsilon_y-\epsilon_{\varnothing}),
  $$
  其中 $w=0$ 为 unconditional、$w=1$ 为 conditional，对应
  $\widehat p_{t,w}(x_t\mid y)\propto p_t(x_t)p_t(y\mid x_t)^w$。若以 conditional branch 为基准，另用 scale $u$ 写成
  $$
  s_{\mathrm{CFG}}^{\mathrm{cond}}
  =s_y+u(s_y-s_{\varnothing}),\qquad
  \widehat\epsilon_{\mathrm{CFG}}^{\mathrm{cond}}
  =\epsilon_y+u(\epsilon_y-\epsilon_{\varnothing}).
  $$
  这里 $u=w_{\mathrm{uncond}}-1$，即 conditional-base 的 scale 是 unconditional-base convention 的 scale 减 $1$；对应目标为
  $p_t(x_t\mid y)^{1+u}/p_t(x_t)^u$，两种 convention 的 scale 符号不可混用。
- **Latent diffusion：** 先用 encoder 将高维图像 $x$ 压缩为低维 latent，扩散模型在 latent 空间中去噪，最后由 decoder 还原图像；这样把主要迭代计算从像素空间转移到较低维表示空间。
- **变分与 score 观点：** diffusion 的前向过程是逐步加 Gaussian noise 的 latent-variable model，反向模型可通过 variational lower bound 训练。分布 $p(x)$ 的 score 定义为
  $$
  s(x)=\nabla_x\log p(x),
  $$
  指向密度增大的方向；连续 noising 可写成 SDE
  $$
  d x=f(x,t)\,dt+g(t)\,d w.
  $$
- **Score-based sampling and training：** Langevin dynamics 使用 $x_{k+1}=x_k+\epsilon s_\theta(x_k)+\sqrt{2\epsilon}\xi_k$。直接 score matching 的 Fisher-divergence 目标可写成
  $$
  \mathbb{E}_{p_{\mathrm{data}}}\left[\frac12\lVert s_\theta(x)\rVert_2^2+\operatorname{tr}(\nabla_xs_\theta(x))\right]+C.
  $$
  对高斯扰动 $\widetilde x=x+\sigma\epsilon$，denoising score matching 使用
  $$
  \frac12\mathbb{E}_{x,\epsilon}\left\lVert s_\theta(x+\sigma\epsilon)+\frac{\epsilon}{\sigma}\right\rVert_2^2.
  $$
  使用多个递减噪声尺度训练 noise-conditional score network，并在采样时从大噪声到小噪声进行 annealed Langevin dynamics。
- **DDPM：** 令 $\alpha_t=1-\beta_t$、$\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$，前向过程的闭式分布为
  $$
  q(x_t\mid x_0)=\mathcal{N}\left(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I\right),
  $$
  即 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$。常用 epsilon-prediction 损失为
  $$
  \mathbb{E}_{x_0,\epsilon,t}\left\lVert\epsilon-\epsilon_\theta(x_t,t)\right\rVert_2^2,
  $$
  反向模型为 $p_\theta(x_{t-1}\mid x_t)=\mathcal{N}(\mu_\theta(x_t,t),\sigma_t^2I)$，并有 $s_\theta(x_t,t)\approx-\epsilon_\theta(x_t,t)/\sqrt{1-\bar\alpha_t}$。

### Problem-mapped additions

- **R-CNN 粗略代价（题单补充）：** 令 $R$ 为候选区域数，$C$ 为一次共享 backbone 的代价，$H$ 为一个区域 head 的代价，$C_{\mathrm{RPN}}$ 为 RPN 代价。R-CNN 对每个区域重复卷积，代价约为 $RC+RH$；Fast R-CNN 共享卷积特征，代价约为 $C+RH$；Faster R-CNN 再加入共享 RPN，代价约为 $C+C_{\mathrm{RPN}}+RH$。Selective Search、NMS 和实现常数不计入这些粗略式。

- **Softmax、$L_1$、He 初始化：** 对 $z=Wx+b$、$p=\operatorname{softmax}(z)$ 和 one-hot $y$，交叉熵满足
  $$
  \nabla_zL=p-y,\qquad \nabla_WL=(p-y)x^T,\qquad \nabla_bL=p-y.
  $$
  显式 $L_1$ 更新使用旧参数的次梯度 $s_t\in\partial|w_t|$：
  $$
  w_{t+1}=w_t-\eta\bigl(g_t+\lambda s_t\bigr),\qquad
  s_t=\operatorname{sign}(w_t)\ (w_t\ne0),\quad s_t\in[-1,1]\ (w_t=0).
  $$
  proximal 更新先取 $\widetilde w=w_t-\eta g_t$，再作 soft-threshold：
  $$
  w_{t+1}=\operatorname{sign}(\widetilde w)\max\{ |\widetilde w|-\eta\lambda,0\}.
  $$
  对零均值对称变量 $X$，$\mathbb E[\operatorname{ReLU}(X)^2]=\tfrac12\operatorname{Var}(X)$；因此独立零均值权重和 $\sigma_l=\alpha/\sqrt{N_{l-1}}$ 给出下面的 forward/backward 方差递推。
  对 $h_l=\alpha W_lh_{l-1}$ 的 ReLU 层，若输入和反向梯度方差分别为 $v_l,q_l$，则
  $$
  v_l=\frac{\alpha^2}{2}v_{l-1},\qquad q_l=\frac{\alpha^2}{2}q_{l+1};
  $$
  同时保持两者稳定给出 He 缩放 $\alpha=\sqrt2$。

- **LoRA 与判定边界：** LoRA 冻结基座矩阵 $W_0$，只学习低秩增量
  $$
  W=W_0+\Delta W,\qquad \Delta W=BA,
  $$
  其中 $B\in\mathbb{R}^{d_{out}\times r}$、$A\in\mathbb{R}^{r\times d_{in}}$，新增参数量为 $r(d_{out}+d_{in})$。普通 VAE 在随机 mask 后不能直接保证 inpainting，需 masked/conditional training；exact flow likelihood 与 diffusion ELBO 是不同目标；JSD 的有界性不保证消除 mode collapse。sinusoidal positional encoding 也不单独保证 unseen-length generalization。

- **DDPM 后验与 classifier guidance：** 对 $\alpha_t=1-\beta_t$、$\bar\alpha_t=\prod_{s\le t}\alpha_s$，
  $$
  q(x_{t-1}\mid x_t,x_0)=\mathcal{N}(\widetilde\mu_t,\widetilde\beta_t I),\qquad
  \widetilde\beta_t=\frac{\beta_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},
  $$
  $$
  \widetilde\mu_t=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0
  +\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t.
  $$
  $t=1$ 时条件后验是已知 $x_0$ 的点质量 $\delta_{x_0}$，不等同于学习到的 reverse model。若 base reverse density 为 $\mathcal N(\mu,\Sigma)$ 且 $g=\nabla_x\log p(y\mid x)|_{x=\mu}$，令 $\ell(x)=\log p(y\mid x)$、$\delta=x-\mu$，在局部 Hessian 假设下
  $$
  \ell(x)=\ell(\mu)+g^T\delta+e,\qquad
  e=\tfrac12\delta^T\nabla^2\ell(\xi)\delta,qquad
  |e|\le \tfrac{k}{2}\|\Sigma^{-1}\|\|\delta\|^2.
  $$
  忽略 $e$ 后平方完成给出列向量约定的均值 $\mu+\Sigma g$；行向量约定写作 $\mu+g\Sigma$。该 Hessian 界是额外假设，不能由 $\|\Sigma\|\to0$ 自动推出。若 $D=\sigma(a)$，则 $\nabla_x\log D=(1-D)\nabla_xa$，而 $\nabla_x\log(1-D)=-D\nabla_xa$；literal $\log D$ 与 minimax 的 $\log(1-D)$ 不可混写。

- **Discrete $Q$ diffusion：** 采用 row one-hot convention，$Q_t$ 的每行是 categorical distribution，则
  $$
  \bar Q_t=Q_1\cdots Q_t,\qquad q(x_t\mid x_0)=\operatorname{Cat}(x_t;x_0\bar Q_t),
  $$
  $$
  q(x_{t-1}=e_j\mid x_t=e_l,x_0=e_i)
  =\frac{(e_i\bar Q_{t-1})_j(Q_t)_{jl}}{(e_i\bar Q_t)_l}.
  $$
  取 $U=\mathbf1\mathbf1^T/K$、$Q_t=(1-\beta_t)I+\beta_tU$，令 $a_t=\prod_{s\le t}(1-\beta_s)$，则 $\bar Q_t=a_tI+(1-a_t)U$；$0<\beta_t<1$ 可用于中间步，终点允许 $\beta_T=1$。给定 $x_0=e_i$，原 token 概率为 $p_1=[1+(K-1)a_t]/K$，其余各类为 $p_0=(1-a_t)/K$，且
  $$
  \frac{d}{da_t}\left[-p_1\log p_1-(K-1)p_0\log p_0\right]
  =\frac{K-1}{K}\log\frac{p_0}{p_1}<0
  $$
  （$0<a_t<1$），所以熵随 $a_t$ 下降而上升。句子训练需保留 non-padding mask 和位置编码；token-wise denoising cross-entropy 只拟合 $p_\theta(x_0\mid x_t,t)$，完整 discrete diffusion ELBO 还包含 reconstruction、各步 posterior KL 与 terminal prior KL。

- **CNN as GNN 与 GAT：** 对 valid $3\times3$ convolution，设
  $$
  V_{\mathrm{in}}=\{\mathrm{in}(r,c):1\le r\le H,1\le c\le W\},\qquad
  V_{\mathrm{out}}=\{\mathrm{out}(r,c):2\le r\le H-1,2\le c\le W-1\},
  $$
  $V=V_{\mathrm{in}}\mathbin{\dot\cup}V_{\mathrm{out}}$，输入节点与输出节点不相交，输出节点数为 $(H-2)(W-2)$。边方向为输入节点到输出节点，若输入位置为 $v+\delta$，则边标签为 offset weight $W_\delta$，
  $$
  h_v=\sigma\left(\sum_{\delta\in\{-1,0,1\}^2}W_\delta x_{v+\delta}+b\right).
  $$
  GAT 对局部邻居计算 $e_{uv}=a(Wh_u,Wh_v)$，加入 self-loop 后
  $$
  \alpha_{uv}=\frac{\exp(e_{uv})}{\sum_{w\in\mathcal N(v)\cup\{v\}}\exp(e_{wv})},\qquad
  h'_v=\sigma\left(\sum_{u\in\mathcal N(v)\cup\{v\}}\alpha_{uv}Wh_u\right).
  $$
  局部 softmax 和邻居聚合对邻居排列不变。

- **Attention 反向：** 对 $g_i=\nabla_{y_i}L$、$b_{ij}=g_i^Tv_j$、$\alpha_{ij}=\operatorname{softmax}_j(q_i^Tk_j)$（column-vector convention），
  $$
  \nabla_{v_i}L=\sum_r\alpha_{ri}g_r,\qquad
  \frac{\partial L}{\partial\alpha_{ij}}=b_{ij},
  $$
  $$
  e_{ij}=\alpha_{ij}\left(b_{ij}-\sum_l\alpha_{il}b_{il}\right),\quad
  \nabla_{q_i}L=\sum_j e_{ij}k_j,\quad
  \nabla_{k_i}L=\sum_r e_{ri}q_r.
  $$
  参数梯度由相应 outer products 对所有位置求和。

- **State-space model（题单补充）：** 对标量输入
  $h_t=Ah_{t-1}+Bx_t$、$y_t=Ch_t$、$h_{-1}=0$，有
  $$
  h_T=\sum_{t=0}^{T}A^{T-t}Bx_t,
  \qquad y_T=C\sum_{t=0}^{T}A^{T-t}Bx_t.
  $$
  令 $m=T-t$，$d(A^m)=\sum_{r=0}^{m-1}A^r(dA)A^{m-1-r}$，则
  $$
  \nabla_Cy_T=h_T^T,\qquad
  \nabla_By_T=\sum_{t=0}^{T}x_t(A^{T-t})^TC^T,\qquad
  \frac{\partial y_T}{\partial x_t}=CA^{T-t}B,
  $$
  $$
  \nabla_Ay_T=\sum_{t=0}^{T-1}x_t\sum_{r=0}^{T-t-1}
  (A^r)^TC^TB^T(A^{T-t-1-r})^T.
  $$
  若 $A=V^{-1}DV$ 且 $D$ 对角，取 $\widetilde h_t=Vh_t$、$\widetilde B=VB$、$\widetilde C=CV^{-1}$，即可得到等价的
  $\widetilde h_t=D\widetilde h_{t-1}+\widetilde Bx_t$、$y_t=\widetilde C\widetilde h_t$；每步状态乘法由 $O(d^2)$ 降为 $O(d)$。copy task 可用原始稀疏 shift-register $A$（不等同于对角 $D$）：令 $B=e_1$、$C=e_{k+1}^T$、$Ae_j=e_{j+1}$，则 $y_{t+k}=x_t$，每步 $O(k)\subseteq O(d)$。严格对角模型只能在有限周期 horizon 中借助 cyclic/Fourier 表示 delay，不能把它当作无限序列上的一般精确 delay。
  对未知 marker 的 restricted copy，可使用读取输入后再更新的 controller：`WRITE` 阶段把前五个值写入 memory，`WAIT` 阶段保持 memory，首次读取 marker $5$ 时切换到 `READ` 并优先输出 $x_0$，随后用 pointer 输出 $x_1,\ldots,x_4$；每一步只执行稀疏 write/hold/shift，保持线性时间。

- **Mutual information 与 GAN/VAE：** 令 $q(x,z)=p_{data}(x)E_\phi(z\mid x)$、$q(z)=\int q(x,z)\,dx$、$R(z)$ 为 reference prior，则
  $$
  I(X;Z)=\mathbb E_x KL(E_\phi(z\mid x)\|q(z)),
  $$
  $$
  \mathbb E_xKL(E_\phi(z\mid x)\|R)
  =I(X;Z)+KL(q(z)\|R)\ge I(X;Z).
  $$
  在信息预算解释下，
  $$
  \max_{\theta,\phi}\mathbb E_{x,z}\log p_\theta(x\mid z)
  \quad\mathrm{s.t.}\quad I(X;Z)\le C
  $$
  的 Lagrangian 为 $\mathbb E\log p_\theta(x\mid z)-\lambda(I-C)$；用上界替换 $I$ 得到 beta-VAE 型目标。固定 generator 时，GAN 的逐点最优 discriminator 为
  $$
  D^*(x)=\frac{p_{data}(x)}{p_{data}(x)+p_\theta(x)}.
  $$
  若 $D=\sigma(a)$，则 $\nabla_\theta\log D=(1-D)\nabla_\theta a$，而 minimax 项 $\log(1-D)$ 的梯度含 $-D\nabla_\theta a$；二者不可混写。若以 balanced binary classifier、近似 symmetric error 为前提把 accuracy $0.7$ 当作 binary-symmetric-channel proxy，则目标 mutual information 可取 $C=\log2-h_b(0.3)$，其中 $h_b(u)=-u\log u-(1-u)\log(1-u)$；这只是 proxy，不是一般 accuracy 约束。

- **BERT/GPT fill-in-middle：** 对固定 span $u=(u_1,\ldots,u_m)$、prefix $p$ 和 suffix $s$，全 mask 的 BERT 位置预测不是 global joint。固定长度的 autoregressive proposal 可取
  $$
  \pi(u)\propto P_{\mathrm{LM}}(p,u,s),\qquad
  q(u)=\prod_{t=1}^{m}P_{\mathrm{LM}}(u_t\mid p,u_{<t}),
  $$
  并用
  $$
  \alpha(u,u')=\min\left\{1,\frac{\pi(u')q(u)}{\pi(u)q(u')}\right\}.
  $$
  对固定 span 长度 $m$, 均匀选择位置 $r$、只 mask 该位置并提出 $u'$ 时,
  $q_{\mathrm{BERT}}(u'\mid u)=m^{-1}p_{\mathrm{BERT}}(u'_r\mid c,u_{-r})$, 且
  $$
  \alpha=\min\left\{1,\frac{\pi(u')q_{\mathrm{BERT}}(u\mid u')}{\pi(u)q_{\mathrm{BERT}}(u'\mid u)}\right\}.
  $$
  BERT 单点更新只有在 pseudo-conditional 来自同一 normalized joint 时才是 Gibbs（接受率为 1）；未知长度时用 EOS/PAD，或加入 reversible birth/death proposal 并保留 proposal ratio。

- **VQ、条件 VAE/GAN 与 fingerprint：** VQ-VAE 量化后的 code 使用 autoregressive prior
  $$
  p(v)=\prod_t p(v_t\mid v_{<t}).
  $$
  半监督 conditional VAE 可用 $q_\phi(y\mid x)$ 加权 conditional ELBO：
  $$
  \sum_y q_\phi(y\mid x)\left[\mathbb E_{q_\phi(z\mid x,y)}\log p_\theta(x\mid z,y)-D_{\mathrm{KL}}(q_\phi(z\mid x,y)\|p(z))+\log p(y)-\log q_\phi(y\mid x)\right].
  $$
  若最大化 ELBO，标注分类项可写为 $+\lambda\log q_\phi(y\mid x)$；若最小化负 ELBO，则写成对应 cross-entropy。K 个真实条件类别的 cGAN 可用 $K+1$ 个 discriminator 类别（$K$ 个 real 类与一个 fake 类）：labeled real 训练到对应 real class，unlabeled real 训练其属于任一 real class，generated samples 训练到 fake class，generator 则使生成样本进入目标 real class。模型 fingerprint 保存 secret challenge-response 对，发布后用相同 challenge 检验响应相似性；没有事先 commitment 或 provenance 时只能形成统计证据。
