# si-tropical-transport

> **Cross-pollination: tropical-neural × wasserstein-agents** — Tropical geometry meets optimal transport. The Sinkhorn algorithm in the max-plus semiring for fleet rebalancing.

## Why This Is Novel

Standard optimal transport uses Euclidean costs and entropy regularization. **Tropical optimal transport** uses:
- **Tropical (Chebyshev/L∞) distances** instead of Euclidean
- **Max-plus algebra** instead of standard arithmetic for the Sinkhorn iterations
- **Tropical attention** to weight transport plans by relevance

This is the first known implementation of tropical Sinkhorn.

## What It Proves

1. **Tropical Sinkhorn converges**: Max-plus normalization produces valid transport plans
2. **Tropical attention ≠ standard attention**: max-plus inner products rank differently
3. **Fleet rebalancing works**: Surplus→deficit allocation via tropical OT
4. **Tropical matrix multiplication** is fast: max-plus avoids exp/log

## Usage

```rust
use si_tropical_transport::*;

// Tropical Sinkhorn
let cost = vec![vec![1.0, 2.0], vec![3.0, 1.0]];
let solver = TropicalSinkhorn::new(0.1);
let result = solver.solve(&cost, &mu, &nu);

// Fleet rebalancing
let agents = vec![
    FleetAgent::new(0, vec![10.0], vec![2.0]), // surplus
    FleetAgent::new(1, vec![2.0], vec![10.0]), // deficit
];
let rebalancer = FleetRebalancer::new(0.1, 1.0);
let plan = rebalancer.rebalance(&agents);
```

## Modules

- Tropical semiring: `tropical_add`, `tropical_mul`, `tropical_matmul`
- `TropicalSinkhorn` — tropical optimal transport solver
- `TropicalTransportAttention` — attention over transport plans
- `FleetRebalancer` — fleet resource reallocation

## Tests: 17

## License

MIT
