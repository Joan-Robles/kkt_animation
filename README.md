# KKT animation

An interactive matplotlib game that makes the **Karush–Kuhn–Tucker (KKT) conditions** visible.
Six variables share a fixed budget, each one boxed between a lower and an upper bound.
Projected gradient ascent drives them to the optimum. You can then drop a "bomb" that throws
the state to a random infeasible point, and watch it return to the feasible set and
converge again. At the optimum, every point on screen shows one KKT condition.

<p align="center">
  <img src="docs/img/kkt_run.gif" alt="Optimization, bomb, repair and re-convergence to the KKT point" width="720">
</p>

## Quick start

```bash
pip install numpy matplotlib
```

```bash
python kkt_animation.py
```

In Jupyter, use an interactive backend: `%matplotlib qt`, then `%run kkt_animation.py`.

| Control | Action |
|---|---|
| **Drop bomb** | Sends $x$ to a random point of the box $[5,30]^6$ (generally off the budget hyperplane) |
| ↻ | Restart from $x^0$ (enabled once the optimum is reached) |
| ⏸ / ▶ | Pause / resume |
| ℹ | Show the objective, the constraints, $Q$, $b$, $x^\star$, $\nu^\star$ and the animation settings |

Sounds use `winsound` and only play on Windows. Other systems run silently.

---

## 1. The optimization problem

```math
\begin{aligned}
\underset{x\in\mathbb{R}^6}{\text{maximize}}\quad & f(x) = b^\top x - \tfrac12\, x^\top Q x \\
\text{subject to}\quad & \ell \le x_i \le u, \qquad i = 1,\dots,6, \\
& \mathbf 1^\top x = T,
\end{aligned}
\qquad \ell = 5,\; u = 30,\; T = 100 .
```

$Q$ is symmetric tridiagonal plus a corner coupling (`Q` in `kkt_animation.py`). Its eigenvalues
lie in $[0.0677,\,0.1423]$, so $Q \succ 0$ and $f$ is **strictly concave**.
The feasible set

```math
\mathcal P = \{x : \ell\mathbf 1 \le x \le u\mathbf 1,\ \mathbf 1^\top x = T\}
```

is a compact polytope. The problem therefore has a **unique** maximizer.
Written as minimizing $f_0 = -f$, it is a convex quadratic program in the standard form of
Boyd & Vandenberghe [BV, §4.4].

## 2. KKT conditions

**Lagrangian.** Write the problem as minimizing $-f$, with inequality multipliers
$\lambda^L,\lambda^U \in \mathbb R^6$ for $\ell - x \le 0$ and $x - u \le 0$, and an equality
multiplier $\nu\in\mathbb R$ for $\mathbf 1^\top x - T = 0$:

```math
L(x,\lambda^L,\lambda^U,\nu) = -f(x) + (\lambda^L)^\top(\ell\mathbf 1 - x) + (\lambda^U)^\top(x - u\mathbf 1) + \nu\,(\mathbf 1^\top x - T).
```

**Conditions** [BV, §5.5.3]. A point $x^\star$ with multipliers $(\lambda^{L\star},\lambda^{U\star},\nu^\star)$ satisfies the KKT conditions when

```math
\begin{aligned}
&\text{primal feasibility:} && \ell \le x^\star_i \le u,\quad \mathbf 1^\top x^\star = T \\
&\text{dual feasibility:} && \lambda^{L\star}_i \ge 0,\quad \lambda^{U\star}_i \ge 0 \\
&\text{complementary slackness:} && \lambda^{L\star}_i\,(\ell - x^\star_i) = 0,\quad \lambda^{U\star}_i\,(x^\star_i - u) = 0 \\
&\text{stationarity:} && \nabla_x L = 0 \iff \nabla f(x^\star) - \nu^\star\mathbf 1 = \lambda^{U\star} - \lambda^{L\star}.
\end{aligned}
```

**Decisive step: the per-coordinate sign rule.** Stationarity is separable. Combined with
complementary slackness, it leaves three cases for each coordinate $i$:

```math
\frac{\partial f}{\partial x_i}(x^\star) - \nu^\star \;
\begin{cases}
= -\lambda^{L\star}_i \le 0 & \text{if } x^\star_i = \ell \quad(\text{wants to decrease, blocked by the lower bound}),\\
= 0 & \text{if } \ell < x^\star_i < u \quad(\text{both } \lambda_i = 0),\\
= +\lambda^{U\star}_i \ge 0 & \text{if } x^\star_i = u \quad(\text{wants to increase, blocked by the upper bound}).
\end{cases}
```

The bounds are $\ell < u$, so a coordinate cannot sit at both bounds. Hence at most one of $\lambda^L_i,\lambda^U_i$ is nonzero.

**Why KKT is necessary *and* sufficient here.**
- *Sufficient:* the problem is convex (concave objective maximized, affine constraints).
  For convex problems, any KKT point is primal–dual optimal [BV, §5.5.3, "KKT conditions for convex problems"].
- *Necessary:* every constraint is affine. Slater's condition then reduces to plain feasibility
  [BV, §5.2.3, refined Slater condition], and $x^0 = (T/6)\mathbf 1$ is feasible.
  So strong duality holds, dual optimal multipliers exist, and every optimum satisfies KKT.

## 3. The KKT certificate at $x^\star$

The code fixes $x^\star = (5, 5, 12, 18, 30, 30)$ and $\nu^\star = 1$. With the given $b$ and $Q$:

| $i$ | $x^\star_i$ | status | $\partial_i f(x^\star) = (b - Qx^\star)_i$ | $\partial_i f - \nu^\star$ | $\lambda^{L\star}_i$ | $\lambda^{U\star}_i$ |
|---|---|---|---|---|---|---|
| 1 | 5  | lower bound | −2 | −3 | 3 | 0 |
| 2 | 5  | lower bound |  0 | −1 | 1 | 0 |
| 3 | 12 | interior    |  1 |  0 | 0 | 0 |
| 4 | 18 | interior    |  1 |  0 | 0 | 0 |
| 5 | 30 | upper bound |  3 |  2 | 0 | 2 |
| 6 | 30 | upper bound |  5 |  4 | 0 | 4 |

All four conditions hold: $\sum_i x^\star_i = 100$, all multipliers are $\ge 0$, each multiplier is
nonzero only on its own active bound, and the signs match the rule above.

<p align="center">
  <img src="docs/img/kkt_multipliers.png" alt="Sign pattern of grad f(x*) - nu* per variable" width="640">
</p>

Two consequences worth noting:

- **$\nu^\star$ is pinned by the interior coordinates.** For an interior $i$, stationarity gives
  $\nu^\star = \partial_i f(x^\star)$. Here $\partial_3 f = \partial_4 f = 1$, so $\nu^\star = 1$ is the only
  possible multiplier.
- **$\nu^\star$ is the shadow price of the budget.** Under strong duality, the optimal value moves
  with the constraint right-hand side at the rate of the multiplier [BV, §5.6]. In this sign convention,
  $\mathrm d f^\star/\mathrm dT = \nu^\star$. *Checked numerically:* re-solving at $T = 100 \pm 10^{-3}$
  with SLSQP gives a central difference of $1.0000000000$. The extra budget goes entirely to the interior coordinates $x_3, x_4$.

The constraint structure is the one in the **water-filling** problem [BV, Example 5.2]: bounds plus
one budget constraint, whose multiplier sets a common "level" that every interior coordinate's marginal
utility must equal. Water-filling has a separable objective. Here $Q$ couples the variables, but the
role of $\nu^\star$ is the same.

Independent check: SLSQP on the original problem, started from $x^0$, returns
$x = (5, 5, 12, 18, 30, 30)$ and $f^\star = 423.335$.

## 4. What the picture shows

### Vertical axis: net marginal utility

For each coordinate, the chart plots a finite difference with $h = 10^{-3}$, net of the shadow
price of the budget (`net_marginal_delta`). Because $f$ is quadratic, the expansion is **exact**:

```math
y_i(x) \;=\; f(x + h e_i) - f(x) - \nu^\star h \;=\; h\big(\partial_i f(x) - \nu^\star\big) \;-\; \tfrac12 h^2 Q_{ii}.
```

The second term is at most $6.5\times10^{-8}$. So $y_i$ is, to plotting accuracy, $h$ times the
quantity in the KKT sign rule. At the optimum the sign rule becomes geometric:

- points on the line $x = 5$ sit **below** zero ($x_1$: $-0.003$, $x_2$: $-0.001$),
- points on the line $x = 30$ sit **above** zero ($x_5$: $+0.002$, $x_6$: $+0.004$),
- interior points sit **on** zero ($x_3$, $x_4$: $\approx -5\times10^{-8}$).

Arrows point along $\operatorname{sign}(\partial_i f - \nu^\star)$, the direction each coordinate "wants" to move.
At the optimum, the arrows of the bound coordinates point into the bound that blocks them.

| Start: $x^0 = (100/6,\dots,100/6)$ | Converged: KKT satisfied |
|---|---|
| ![start](docs/img/start.png) | ![optimum](docs/img/optimum.png) |

### Side bar: normalized objective

```math
p(x) = \operatorname{clip}\!\left(\frac{f(x) - f_{\min}}{f^\star - f_{\min}},\,0,\,1\right),\qquad f_{\min} = \min_{x\in\mathcal P} f(x).
```

$f$ is concave, so its minimum over the polytope $\mathcal P$ is attained at a vertex
[Rockafellar, §32]. A vertex of $\mathcal P$ has five coordinates at a bound and the sixth fixed by
the budget. `enumerate_vertices_box_sum` enumerates the $6\cdot 2^5 = 192$ candidates and finds
60 vertices. The minimum is $f_{\min} = -1.75$ at $(30,30,25,5,5,5)$. The point transparency follows $p(x)$.

### Metrics line

- objective gap $f^\star - f(x)$,
- budget violation $\mathbf 1^\top x - T$,
- KKT residual at the **known** multiplier $\nu^\star$:
  $r(x) = \max_i r_i$, with $r_i = \max(0, g_i)$ at the lower bound, $\max(0,-g_i)$ at the upper bound,
  and $\lvert g_i \rvert$ in the interior, where $g = \nabla f(x) - \nu^\star\mathbf 1$.
  This measures how far $x$ is from satisfying the sign rule with $\nu^\star$ held fixed.
  It is not a residual with $\nu$ re-estimated at the current $x$.

## 5. The dynamics

The state machine in `KKTStoneGame.update` cycles through `optimize → stone (bomb) → repair → optimize → … → done`.

### 5.1 Euclidean projection onto $\mathcal P$ (`project_box_sum`)

```math
P(y) = \arg\min_{x\in\mathcal P} \tfrac12\lVert x - y\rVert_2^2
```

This is the Euclidean projection onto $\mathcal P$ [BV, §8.1].

*Derivation (decisive step).* Dualize only the budget constraint with multiplier $\tau$. For fixed
$\tau$ the problem separates into six 1-D problems:

```math
\min_{\ell\le x_i\le u}\ \tfrac12 (x_i - y_i)^2 + \tau x_i \;\;\Longrightarrow\;\; x_i(\tau) = \operatorname{clip}(y_i - \tau,\ \ell,\ u).
```

The unconstrained minimizer is $y_i - \tau$. A 1-D convex quadratic restricted to an interval is
minimized at the clipped point. $\tau$ must then satisfy $\varphi(\tau) = \sum_i \operatorname{clip}(y_i - \tau, \ell, u) = T$.
$\varphi$ is continuous, piecewise linear and non-increasing, with
$\varphi(\min_i y_i - u) = 6u \ge T$ and $\varphi(\max_i y_i - \ell) = 6\ell \le T$. Bisection on that bracket
therefore finds the root. The code runs 100 halvings, which reaches machine precision.
*Checked:* agrees with SLSQP to $10^{-6}$ on a random $y\in[0,40]^6$.

### 5.2 Projected gradient ascent (`step_optimize`)

```math
\tilde x^{k+1} = P\big(x^k + \eta_k \nabla f(x^k)\big),
```

followed by a cap on the move, $\lVert x^{k+1} - x^k\rVert_\infty \le 0.1$, re-projected to stay on $\mathcal P$.

The fixed points of this map are exactly the KKT points: $x^\star = P(x^\star + \eta\nabla f(x^\star))$
for any $\eta > 0$ if and only if $x^\star$ satisfies the conditions in §2 [Bertsekas, §2.3].
*Checked:* the fixed-point error at $x^\star$ is $<10^{-14}$ for $\eta\in\{0.1, 1, 6\}$.

**What is exact and what is an animation device.** The projection and the gradient step are the
textbook method. Three things are added for pacing and use the *known* $x^\star$. They are not part
of a practical solver:

| Device | Rule |
|---|---|
| Step-size schedule | $\eta_k = 0.075 + (6 - 0.075)\cdot\min\!\big(\lVert x^k - x^\star\rVert_\infty / 12,\ 1\big)$ |
| Landing | once $\lVert x^k - x^\star\rVert_\infty < 1$: move along $(x^\star - x^k)/m$ for the remaining $m \le 10$ steps (still capped at 0.1) |
| Stop | when $\lVert x^k - x^\star\rVert_\infty < 0.004$ and $\lvert \mathbf 1^\top x^k - T\rvert < 10^{-6}$, or when the landing steps run out: snap to $x^\star$ |

### 5.3 Bomb and repair (`throw_stone`, `step_stone`, `step_repair`)

The bomb flies for 0.25 s of wall-clock time and the state does not move during the flight. On impact,
$x \sim \mathcal U([5,30]^6)$. The point satisfies the box but almost surely not the budget.
Repair then moves toward the projection of the impact point, $\bar x = P(x_{\text{impact}})$:

```math
x \leftarrow x + 0.1\,(\bar x - x) \quad\Longrightarrow\quad \lVert x^{k} - \bar x\rVert = 0.9^{k}\,\lVert x_{\text{impact}} - \bar x\rVert .
```

Each iterate is a convex combination of two points of the box, so it stays in the box. Only the
budget is violated, and that violation decays geometrically. Repair ends once both the budget error and $\lVert x - \bar x\rVert_\infty$ are below 0.02. Optimization then resumes from $\bar x$.

| Bomb in flight | Impact: off the hyperplane, $\mathbf 1^\top x = 122.4$ |
|---|---|
| ![bomb](docs/img/bomb_flight.png) | ![repair](docs/img/repair.png) |

## 6. Code map

| Math | Function / constant in `kkt_animation.py` |
|---|---|
| $Q,\ b,\ \ell,\ u,\ T$ | `Q`, `b`, `LOWER`, `UPPER`, `TOTAL` |
| $x^\star,\ \nu^\star,\ x^0$ | `X_OPT`, `NU_OPT`, `X0` |
| $f,\ \nabla f$ | `f`, `grad_f` |
| $P(y)$ | `project_box_sum` |
| $y_i(x)$ (vertical axis) | `net_marginal_delta` |
| vertices of $\mathcal P$, $f_{\min}$ | `enumerate_vertices_box_sum`, `find_feasible_minimum` |
| $p(x)$, transparency | `progress_value`, `alpha_from_value` |
| KKT residual $r(x)$ | `kkt_residual` |
| arrow direction $\nabla f - \nu^\star\mathbf 1$ | `arrow_gradient` |
| projected ascent, repair, bomb | `KKTStoneGame.step_optimize`, `step_repair`, `step_stone` |

## 7. Regenerating the figures

```bash
python docs/make_figures.py
```

The script runs the game headlessly (Agg backend, fixed seed) and writes all images in `docs/img/`.
It needs Pillow, which ships with matplotlib. The pause glyph ⏸ needs a font that contains it
(e.g. Symbola). Without one, matplotlib draws a placeholder box on that button.

## References

- **[BV]** S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004.
  Main reference: §4.4 (quadratic programs), §5.2.3 (Slater's condition and its refinement for affine
  constraints), §5.5.3 (KKT conditions; KKT for convex problems), Example 5.2 (water-filling),
  §5.6 (perturbation and sensitivity, multipliers as shadow prices), §8.1 (projection on a set).
  Free PDF from the authors: <https://web.stanford.edu/~boyd/cvxbook/>.
- **[Bertsekas]** D. P. Bertsekas, *Nonlinear Programming*, 2nd ed., Athena Scientific, 1999.
  §2.3 (gradient projection methods).
- **[Rockafellar]** R. T. Rockafellar, *Convex Analysis*, Princeton University Press, 1970.
  §32 (a convex function attains its maximum over a polytope at an extreme point; applied to $-f$).
