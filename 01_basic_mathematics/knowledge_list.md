# Basic Mathematics Knowledge List

## Multivariable Calculus and Linear Algebra

### Vector-valued derivatives

For $u:\mathbb{R}^n\to\mathbb{R}^m$, the Jacobian is

$$
J_u(x)_{ij}=\frac{\partial u_i}{\partial x_j}.
$$

If the gradient of a scalar is written as a row vector, the product rule gives

$$
\left[\nabla(u^Tu)\right]_j
=\frac{\partial}{\partial x_j}\sum_i u_i^2
=2\sum_i u_i\frac{\partial u_i}{\partial x_j}
=2(u^TJ)_j.
$$

$$
\frac12\nabla\bigl(u(x)^Tu(x)\bigr)=u(x)^T J_u(x).
$$

With the column-gradient convention, the equivalent identity is

$$
\frac12\nabla_{\mathrm{col}}\bigl(u(x)^Tu(x)\bigr)=J_u(x)^Tu(x).
$$

The convention must be fixed before comparing the dimensions of a gradient, a Jacobian, and a matrix product.

### Matrix Cayley transform

For a square matrix $A$ such that $I+A$ is invertible, define

$$
c(A)=(I-A)(I+A)^{-1}.
$$

Writing $B=c(A)$ and keeping matrix factors in order,

$$
I-B=2A(I+A)^{-1},\qquad I+B=2(I+A)^{-1}.
$$

The second identity shows that $I+B$ is invertible, with

$$
(I+B)^{-1}=\frac12(I+A),
$$

Hence

$$
c(B)=(I-B)(I+B)^{-1}=A.
$$

## Probability, Combinatorics and Stochastic Processes

### Conditional expectation and squared loss

Assume $\mathbb{E}[Y^2]<\infty$ and restrict predictors to square-integrable
functions of $X$. Let $m(X)=\mathbb{E}[Y\mid X]$. For any measurable $f(X)$ with finite squared risk,

$$
\mathbb{E}[(Y-f(X))^2]
=\mathbb{E}[(Y-m(X))^2]+\mathbb{E}[(m(X)-f(X))^2].
$$

The cross term vanishes because $\mathbb{E}[Y-m(X)\mid X]=0$. Hence the minimum mean squared error is attained by

$$
f^*(X)=\mathbb{E}[Y\mid X],
$$

uniquely up to equality almost surely.

### Gaussian affine transformations

If $X\sim\mathcal{N}(\mu,\sigma^2)$, then for constants $a,b$,

$$
aX+b\sim\mathcal{N}(a\mu+b,a^2\sigma^2).
$$

### Difference of two uniform random variables

For independent $X,Y\sim U(0,1)$ and $Z=X-Y$,

$$
f_Z(z)=
\begin{cases}
1+z,&-1\le z\le0,\\
1-z,&0<z\le1,\\
0,&\text{otherwise}.
\end{cases}
$$

This follows from the convolution identity

$$
f_Z(z)=\int_{\mathbb{R}}f_X(x)f_Y(x-z)\,dx
$$

and the length of the interval $[0,1]\cap[z,z+1]$.

### Stars and bars with lower bounds

The number of nonnegative integer solutions of

$$
y_1+\cdots+y_k=N
$$

is $\binom{N+k-1}{k-1}$. If $x_i\ge r$ and $x_1+\cdots+x_k=n$, set $y_i=x_i-r$. The number of distributions is

$$
\begin{cases}
\displaystyle\binom{n-rk+k-1}{k-1},&n\ge rk,\\
0,&n<rk.
\end{cases}
$$

### Exponential variables and random minima

If $X_1,\ldots,X_k$ are independent $\operatorname{Exp}(\mu)$ variables and $S=\sum_{i=1}^kX_i$, then

$$
\left(\frac{X_1}{S},\ldots,\frac{X_k}{S}\right)\mid S
\sim\operatorname{Dirichlet}(1,\ldots,1),
$$

so $\mathbb{E}[X_i\mid S]=S/k$. The minimum satisfies

$$
\min_{1\le i\le k}X_i\sim\operatorname{Exp}(k\mu),
$$

because, for $t\ge0$,

$$
\Pr\!\left(\min_{1\le i\le k}X_i>t\right)
=\prod_{i=1}^k e^{-\mu t}=e^{-k\mu t}.
$$

More generally, if $T\sim\operatorname{Exp}(r)$ with rate $r>0$, then

$$
f_T(t)=r e^{-rt}\mathbf{1}_{\{t\ge0\}},
\qquad
\mathbb{E}[T]=\frac1r,
\qquad
\operatorname{Var}(T)=\frac1{r^2}.
$$

Any expression involving $X_4$ presupposes at least four variables (in a
random-$K$ formulation, $K\ge4$).

For a random number $K$ of variables, use

$$
\operatorname{Var}(M)=\mathbb{E}[\operatorname{Var}(M\mid K)]
\; + \;\operatorname{Var}(\mathbb{E}[M\mid K]).
$$

### Poisson processes

For a Poisson process $N(t)$ with rate $\lambda$,

$$
N(t)\sim\operatorname{Poisson}(\lambda t),
$$

and, for $0\le u<v$,

$$
N(v)-N(u)\sim\operatorname{Poisson}(\lambda(v-u)),
\qquad
\mathbb{E}[N(v)-N(u)]=\lambda(v-u),
$$

with increments on disjoint time intervals independent. If each arrival is independently assigned to category $A$ with probability $p$, then, conditional on $N(T)=m$,

$$
\Pr(N_A(T)=j\mid N(T)=m)
=\binom{m}{j}p^j(1-p)^{m-j},
\qquad 0\le j\le m,
$$

and this probability is $0$ outside that range.

The $n$-th arrival time is a sum of $n$ independent $\operatorname{Exp}(\lambda)$ waiting times:

$$
T_n\sim\operatorname{Gamma}(n,\lambda),\qquad
f_{T_n}(t)=\frac{\lambda^nt^{n-1}e^{-\lambda t}}{(n-1)!}\mathbf{1}_{\{t\ge0\}}.
$$

In the shape--rate convention, $\mathbb{E}[T_n]=n/\lambda$.

Conditioning on the count up to time $s$ leaves the process after $s$ as an independent fresh Poisson process.

### Event bounds, moments and Borel--Cantelli

For any events $A,B$,

$$
\max\{0,\Pr(A)+\Pr(B)-1\}
\le\Pr(A\cap B)\le\min\{\Pr(A),\Pr(B)\}.
$$

The second-moment inequality

$$
\mathbb{E}[X^4]\ge\bigl(\mathbb{E}[X^2]\bigr)^2
$$

follows from $\operatorname{Var}(X^2)\ge0$. For finite second moment,

$$
\operatorname{Var}(X)=\mathbb{E}[X^2]-\bigl(\mathbb{E}[X]\bigr)^2,
$$

so the stated mean and variance determine $\mathbb{E}[X^2]$. If

$$
\sum_{m=1}^{\infty}\Pr(A_m)<\infty,
$$

then the first Borel--Cantelli lemma gives

$$
\limsup_{m\to\infty}A_m
=\bigcap_{n\ge1}\bigcup_{m\ge n}A_m,
\qquad
\Pr\left(\limsup_{m\to\infty}A_m\right)=0,
$$

without an independence assumption: for $E_n=\bigcup_{m\ge n}A_m$,
$\Pr(E_n)\le\sum_{m\ge n}\Pr(A_m)\to0$, and continuity from above gives
$\Pr(\bigcap_nE_n)=0$.

## Bayesian Networks

### Bayes rule

For events $A,B$ with $\Pr(B)>0$,

$$
\Pr(A\mid B)=\frac{\Pr(B\mid A)\Pr(A)}{\Pr(B)}.
$$

For a partition $(A_i)$,

$$
\Pr(B)=\sum_i\Pr(B\mid A_i)\Pr(A_i).
$$

### Counting labeled DAGs

Let $a_n$ be the number of directed acyclic graphs on $n$ labeled vertices. The exact recurrence is

$$
a_0=1,\qquad
a_n=\sum_{k=1}^{n}(-1)^{k+1}\binom{n}{k}2^{k(n-k)}a_{n-k}.
$$

For a fixed $k$-set of vertices required to be sources, no edge may enter the
selected set, the edges from it to the remaining $n-k$ vertices have
$2^{k(n-k)}$ choices, and the remaining vertices contribute $a_{n-k}$.
Inclusion--exclusion over the possible source sets gives the recurrence.

### d-separation and Bayesian-network factorization

A Bayesian network is a DAG whose joint distribution factorizes as

$$
p(x_1,\ldots,x_n)=\prod_{i=1}^n p(x_i\mid x_{\operatorname{pa}(i)}).
$$

The absence of a direct edge does not by itself imply independence. A conditional independence is implied by the graph only when every path between the variables is blocked by the conditioning set under d-separation.
With an empty conditioning set, a path whose internal vertices are non-colliders
is active; in particular, $A\to C\to D$ does not imply $A\perp D$.

### CPT inference and Markov blankets

To compute a marginal or conditional probability, multiply the local conditional probability tables and sum over unobserved variables. For example,

$$
p(e\mid a)=\sum_{b,c,d}p(b\mid a)p(c\mid a,b)p(d\mid c)p(e\mid c).
$$

The Markov blanket of a node consists of its parents, children, and the other parents of its children. Gibbs sampling updates a node from its conditional distribution given this blanket.
A smaller conditioning set is useful only if it remains a valid Markov blanket
under the model; deleting a required parent, child, or co-parent changes the
full conditional and hence the target distribution, even if it lowers the
computational cost.

## Convex Optimization, Linear Programming and Semidefinite Representation

### Proximal operators and projections

With the convention in the problem,

$$
\operatorname{prox}_{\lambda f}(v)
=\operatorname*{arg\,min}_x\left(f(x)+\frac{1}{\lambda}\|x-v\|_2^2\right).
$$

If $f$ is differentiable near $v$, $x_\lambda=\operatorname{prox}_{\lambda f}(v)$,
and $x_\lambda\to v$ as $\lambda\downarrow0$, the first-order condition is

$$
0=\nabla f(x_\lambda)+\frac{2}{\lambda}(x_\lambda-v).
$$

Thus, with sufficient continuity of the gradient near $v$,

$$
x_\lambda=v-\frac{\lambda}{2}\nabla f(x_\lambda)
=v-\frac{\lambda}{2}\nabla f(v)+o(\lambda).
$$

For a proper closed convex $f$, where $\operatorname{prox}_f$ means the
$\lambda=1$ operator,

$$
x^*\text{ minimizes }f
\quad\Longleftrightarrow\quad
0\in\partial f(x^*)
\quad\Longleftrightarrow\quad
x^*=\operatorname{prox}_{f}(x^*).
$$

If $I_B$ is the indicator of a closed convex set $B$, then

$$
\operatorname{prox}_{I_B}(v)=\operatorname{proj}_B(v).
$$

The common alternative objective $\frac12\|u-x\|_2^2+\eta\|u\|_1$ uses the soft threshold $S_\eta$. Under the present convention, $\operatorname{prox}_{\eta|\cdot|}(x)=S_{\eta/2}(x)$; the threshold $\tau$ below is instead selected by the unit $\ell_1$-ball constraint.

For the unit $\ell_1$ ball, the projection has the soft-threshold form

$$
x_i=\operatorname{sign}(v_i)\max\{|v_i|-\tau,0\},
$$

If $\|v\|_1\le1$, return $x=v$. Otherwise the constraint is active and
$\tau>0$ is chosen so that

$$
\sum_{i=1}^d(|v_i|-\tau)_+=1.
$$

Let $\mu_1\ge\cdots\ge\mu_d$ be the sorted values of $|v_i|$ and
$S_j=\sum_{i=1}^j\mu_i$. Then

$$
\rho=\max\left\{j:\mu_j-\frac{S_j-1}{j}>0\right\},
\qquad
\tau=\frac{S_\rho-1}{\rho},
$$

and the displayed soft-threshold formula gives the projection. Sorting costs
$O(d\log d)$, while the prefix scan and construction cost $O(d)$, with
$O(d)$ auxiliary storage.

### KKT conditions

For the differentiable problem

$$
\min_x f_0(x)\quad\text{s.t.}\quad g_i(x)\le0,\quad h_j(x)=0,
$$

use the Lagrangian

$$
L(x,\lambda,\nu)=f_0(x)+\sum_i\lambda_i g_i(x)+\sum_j\nu_jh_j(x),
\qquad \lambda_i\ge0,
$$

where equality multipliers $\nu_j$ are free. At a candidate $x^*$, the four KKT conditions are

$$
\begin{aligned}
&g_i(x^*)\le0,\qquad h_j(x^*)=0 &&\text{(primal feasibility)},\\
&\lambda_i^*\ge0 &&\text{(dual feasibility)},\\
&\nabla f_0(x^*)+\sum_i\lambda_i^*\nabla g_i(x^*)+\sum_j\nu_j^*\nabla h_j(x^*)=0 &&\text{(stationarity)},\\
&\lambda_i^*g_i(x^*)=0 &&\text{(complementary slackness)}.
\end{aligned}
$$

For convex objectives and constraints with affine equalities, Slater's strict-feasibility condition is a standard qualification ensuring KKT multipliers at an attained optimum. Any feasible tuple satisfying these KKT conditions is globally optimal with zero duality gap; this sufficiency does not require Slater.

### Lagrangian duality and LP forms

For

$$
p^*=\inf_x[f_0(x):g_i(x)\le0, h_j(x)=0],
$$

define the Lagrangian dual function

$$
q(\lambda,\nu)=\inf_x L(x,\lambda,\nu).
$$

For every primal-feasible $x$ and $\lambda_i\ge0$, $q(\lambda,\nu)\le f_0(x)$, so the dual supremum is a lower bound on the primal infimum. Under the usual convexity and qualification conditions, strong duality and KKT provide the corresponding certificate. The standard $Ax=b$, $x\ge0$ LP convention and reduced-cost recovery are recorded in the dedicated section below.

### Feasible directions of a polyhedron

For

$$
P=\{x:Ax=b,\ Dx\le f,\ Ex\le g\},
$$

if $Dx^*=f$ and $Ex^*<g$, the feasible directions at $x^*$ are

$$
\{d:Ad=0,\ Dd\le0\}.
$$

Define a feasible direction by the existence of $\varepsilon_0>0$ such that
$x^*+\varepsilon d\in P$ for every $0\le\varepsilon\le\varepsilon_0$.
Equality constraints impose $Ad=0$, and active inequalities impose
$Dd\le0$. Conversely, for such a $d$, let

$$
s_j=g_j-(Ex^*)_j>0,
\qquad
J_+=\{j:(Ed)_j>0\}.
$$

Rows with $(Ed)_j\le0$ remain feasible for every nonnegative step, while the
other rows are feasible whenever

$$
0<\varepsilon_0\le
\min_{j\in J_+}\frac{s_j}{(Ed)_j}
$$

when $J_+\ne\varnothing$ (take any positive $\varepsilon_0$ if it is empty).
Finitely many rows therefore give a common positive step, proving that the
feasible directions are exactly $\{d:Ad=0,\ Dd\le0\}$.

### Linear-programming duality and reduced costs

For

$$
\min_x c^Tx\quad\text{s.t.}\quad Ax=b,\quad x\ge0,
$$

use the free multiplier $p$ and

$$
L(x,p)=c^Tx+p^T(b-Ax)=b^Tp+(c-A^Tp)^Tx.
$$

Since $x\ge0$, the infimum over $x$ is finite exactly when
$c-A^Tp\ge0$, in which case it equals $b^Tp$. Hence

the dual is

$$
\max_p b^Tp\quad\text{s.t.}\quad A^Tp\le c.
$$

Given an optimal dual solution $p^*$, define the reduced costs
$r=c-A^Tp^*\ge0$. Assume primal feasibility, a finite optimum, and the
strong-duality/attainment conditions needed for complementary slackness. Then
$x_i^*r_i=0$. Thus, with $J=\{i:r_i=0\}$, solve

$$
A_{:,J}x_J=b,\qquad x_J\ge0,
$$

and set the other coordinates to zero. If this restricted system has a
nonnegative feasible solution, then

$$
c^Tx=(A^Tp^*+r)^Tx=(p^*)^Tb,
$$

so its objective certifies primal optimality. The system need not have a unique
solution or even be feasible for an arbitrary support; zero reduced costs and
degeneracy can yield multiple primal optima.

### Newton decrement

Let $g=\nabla f(x)$ and $H=\nabla^2f(x)\succ0$. The Newton decrement is

$$
\lambda(x)^2=g^TH^{-1}g.
$$

For

$$
\max_v\{-g^Tv:v^THv\le1\},
$$

write the maximization constraint as $1-v^THv\ge0$. Its Lagrangian and KKT
conditions are

$$
L(v,\nu)=-g^Tv+\nu(1-v^THv),\qquad \nu\ge0,
$$

$$
v^THv\le1,\qquad \nu\ge0,\qquad -g-2\nu Hv=0,
\qquad \nu(1-v^THv)=0.
$$

For $g\ne0$ the constraint is active and
$2\nu=\sqrt{g^TH^{-1}g}$, yielding the normalized maximizer below. If $g=0$,
every feasible $v$ is optimal.

The nondegenerate maximizer is

$$
v^*=-\frac{H^{-1}g}{\sqrt{g^TH^{-1}g}}.
$$

The $H$-weighted Cauchy--Schwarz inequality gives

$$
\lambda(x)=\sup_{v\ne0}\frac{-g^Tv}{(v^THv)^{1/2}}.
$$

### Hankel moment matrices and SDR epigraphs

For $y=(y_0,\ldots,y_{2k})$, define the Hankel map

$$
(\mathcal{M}(y))_{ij}=y_{i+j},\qquad 0\le i,j\le k.
$$

Its adjoint satisfies

$$
(\mathcal{M}^*X)_l=\sum_{i=0}^{l}X_{i,l-i},
$$

with out-of-range entries omitted. If $\mathcal{M}(y)\succeq0$, then every coefficient vector in $\mathcal{M}^*(\mathbb{S}^{k+1}_+)$ pairs nonnegatively with $y$. By the stated Hilbert theorem, this image is exactly the coefficient set of real univariate polynomials nonnegative on $\mathbb{R}$.

The adjoint identity follows by reindexing the Frobenius product:

$$
\langle\mathcal{M}(y),X\rangle
=\sum_{i,j}y_{i+j}X_{ij}
=\sum_l y_l\sum_{i+j=l}X_{ij}
=\langle y,\mathcal{M}^*X\rangle.
$$

An SDR set has the form

$$
S=\left\{x:\exists z,\ A_0+\sum_i x_iA_i+\sum_jz_jB_j\succeq0\right\}.
$$

To test emptiness, treat both $x$ and $z$ as SDP variables, set the objective
to $0$, and solve the resulting LMI feasibility problem.

For a convex polynomial $\pi(x)=\sum_{l=0}^{2k}\pi_lx^l$ and $k\ge1$, its
epigraph can be represented by

$$
\exists y_2,\ldots,y_{2k}:\quad
\mathcal{M}(y)\succeq0,\qquad
\sum_{l=0}^{2k}\pi_ly_l\le t,
$$

with $y_0=1$ and $y_1=x$. For the easy inclusion, choose

$$
y_l=x^l,\qquad v=(1,x,\ldots,x^k)^T,\qquad
\mathcal{M}(y)=vv^T\succeq0,
$$

so $\sum_l\pi_ly_l=\pi(x)\le t$. Conversely, for a witnessing $y$ and

$$
q(z)=\pi(z)-[\pi(x)+\pi'(x)(z-x)]\ge0,
$$

Hilbert's assumption gives $Q\succeq0$ with
$q_{\mathrm{coef}}=\mathcal{M}^*(Q)$. Therefore

$$
0\le\langle\mathcal{M}(y),Q\rangle
=\sum_lq_ly_l
=\sum_l\pi_ly_l-\pi(x),
$$

because $y_0=1$ and $y_1=x$. Thus $t\ge\pi(x)$, proving the hard inclusion.
For $k=0$, use the separate constant-polynomial convention
$\mathcal{M}(y)=[1]$, $\pi\equiv\pi_0$, and
$\mathcal{X}[\pi]=\{(t,x):t\ge\pi_0\}$; the visible $x$ remains the free
epigraph coordinate and no $y_1$ is introduced.
