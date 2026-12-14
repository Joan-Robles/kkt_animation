# KKT animation

Interactive matplotlib game that shows the **Karush–Kuhn–Tucker (KKT) conditions**. Projected gradient ascent drives six variables to the optimum. A "bomb" throws them to an infeasible point, and they repair and converge again.

<p align="center">
  <img src="docs/img/kkt_run.gif" alt="Optimization, bomb, repair and re-convergence" width="720">
</p>

```bash
pip install numpy matplotlib
```

```bash
python kkt_animation.py
```

## Problem

```math
\max_{x\in\mathbb R^6}\ f(x) = b^\top x - \tfrac12 x^\top Q x
\quad\text{s.t.}\quad 5 \le x_i \le 30,\qquad \mathbf 1^\top x = 100,
```

with $Q \succ 0$, so $f$ is strictly concave and the maximizer is unique.

## KKT conditions [BV, §5.5.3]

With multipliers $\lambda^L,\lambda^U \ge 0$ for the bounds and $\nu$ for the budget, stationarity reads

```math
\nabla f(x^\star) - \nu^\star \mathbf 1 = \lambda^{U\star} - \lambda^{L\star}.
```

Complementary slackness turns it into a sign rule per coordinate:

```math
\partial_i f(x^\star) - \nu^\star \;
\begin{cases}
\le 0 & x^\star_i = 5,\\
= 0 & 5 < x^\star_i < 30,\\
\ge 0 & x^\star_i = 30.
\end{cases}
```

The constraints are affine, so Slater's condition reduces to feasibility [BV, §5.2.3]. Since the problem is convex, KKT is necessary and sufficient.

## Certificate at $x^\star = (5,5,12,18,30,30)$, $\nu^\star = 1$

<p align="center">
  <img src="docs/img/kkt_multipliers.png" alt="Sign pattern of grad f(x*) - nu* per variable" width="640">
</p>

This gives $\lambda^{L\star} = (3,1,0,0,0,0)$ and $\lambda^{U\star} = (0,0,0,0,2,4)$. $\nu^\star$ is the shadow price of the budget: $\mathrm d f^\star/\mathrm dT = 1$ [BV, §5.6].

In the animation, the vertical axis is $f(x+he_i) - f(x) - \nu^\star h \approx h\,(\partial_i f - \nu^\star)$ with $h = 10^{-3}$. At the optimum, points on the lower bound sit below zero, points on the upper bound sit above zero, and interior points sit on zero.

## Reference

[BV] S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004. <https://web.stanford.edu/~boyd/cvxbook/>
