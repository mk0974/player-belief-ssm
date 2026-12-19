# Unifying Individual and Ensemble Football Metrics with Player-Belief State-Space Models

## Abstract

#### Introduction

Football metrics are built separately for players (view, pressure, marking distance) and teams (pitch control, Voronoi, compactness, expected threat (xT), expected possession value (EPV)), so individual numbers rarely add up to collective ones. We extrapolate these methods into one constrained state-space formulation in which each is a per-player term with an explicit map to its team value: a sum, a mean or a limit. Vision and memory become metrics of the same kind: what players see and remember sums to what a team sees and remembers, as ownership sums to team control.

#### Methods

The model composes observation, arrival, ownership and value:

```math
B=\mathcal O(X,H),\qquad \pi=\mathcal R(X),\qquad P=\mathcal A(\pi,B),\qquad \mathrm{EPV}=\mathcal V(P,B,x).
```

Player $`i`$ sees a mask $`m_i`$ (120° cone, 35 m, occlusion). Memory is constraint satisfaction: player $`j`$ must lie in the feasible set $`F_{ij}=D_{ij}\setminus\{k:m_i(k)=1\}`$, the reachable disc since the last sighting minus the cells in view, and belief is its maximum-entropy distribution, $`b_{ij}=\mathbf 1_{F_{ij}}/|F_{ij}|`$. Spearman arrival and competing claims give ownership; defenders' claim rates are weighted by $`w_j(k)=\kappa`$ outside their recent view:

```math
P_j(k)=\int_0^\infty \lambda_j\,w_j(k)\,\pi_j(k,t)\,S(k,t)\,dt,\qquad \sum_{j}P_j(k)=1 .
```

Everything is constrained: perception by the view, motion by top speed and reaction time, memory by a 3 s window, head turns by $`|u|\le100^\circ`$ per 0.5 s, probability by conservation, and data by 10 Hz broadcast tracking and two matches of head pose (orientation, not gaze).

| Family | Method | Player term | Team map |
|---|---|---|---|
| See | coverage | view $`m_j`$ | sum |
| Remember | belief | believed opponent density | mean |
| Win the ball | Voronoi, pitch control, pressure | region, $`P_j`$, $`P_j`$ at the carrier | limit, sum, sum |
| Stay close | marking, compactness | distance, distance² to centroid | soft-min, mean |
| Value | xT, EPV | $`\langle P_j,x\rangle`$, share $`e_j`$ | sum, sum |
| Act | head turn | belief gain $`G_i(u)`$ | coverage gain |

#### Results

All thirteen checks pass on real frames, including Spearman equivalence (within 5×10⁻⁵), the Voronoi and marking limits, pressure conservation and exact EPV shares on 1,704 passes. Memory adds information: for 53,986 recently seen, now unseen players, the belief mean located them within 1.66 m, against 2.36 m for the last-seen position. Defenders moved toward the target within 1 s less often with the ball outside their modelled view (19.5% vs 29.6%; adjusted −6.0 points, 95% interval −8.1 to −3.9). Head turns favoured larger belief gain (56.6%), though newly visible area predicted them slightly better (58.5%).

![Player and team fields](figures/unify.png)

#### Conclusion

Existing metrics and vision-memory fit one constrained formulation in which team values are sums, means or limits of player terms, and memory follows from the same motion constraints as arrival. Future work: estimating κ, memory and the cone from more pose data; negative evidence from every view since the last sighting; arrival under belief; carries, shots and team scanning; the attack–defence game over feasible sets; and eye-tracking validation.

## Prior work

Player motion follows Fujimura and Sugihara (2005). Ownership is Spearman et al. (2017) pitch control, the full-view case of the model. Value uses xT (Singh 2018) and the expected-possession-value idea of Fernández, Bornn and Cervone (2021). The view cone is related to Bekkers (2026, Wide Open Gazes), and head turns as actions to the scanning work of Jordet et al. (2020). Amar Shah's 2025 Analytics Cup winner combined xT and pitch control to place defenders. Data: SkillCorner open data, read with kloppy.
