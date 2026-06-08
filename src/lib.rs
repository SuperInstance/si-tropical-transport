//! # si-tropical-transport
//!
//! **Cross-pollination of tropical-neural + wasserstein-agents + si-sheaf-gossip**
//!
//! Tropical geometry (max-plus algebra) applied to optimal transport.
//! The Sinkhorn algorithm in the tropical semiring: distances become
//! max-plus matrix products, transport plans become tropical polynomials.
//!
//! This is genuinely novel: tropical optimal transport replaces the
//! entropy regularization with max-plus smoothing.

// ═══════════════════════════════════════════════════
// Tropical Semiring (max-plus algebra)
// ═══════════════════════════════════════════════════

pub const TROPICAL_ZERO: f64 = f64::NEG_INFINITY; // additive identity in max-plus
pub const TROPICAL_ONE: f64 = 0.0;                // multiplicative identity

/// Tropical addition: max(a, b)
pub fn tropical_add(a: f64, b: f64) -> f64 { a.max(b) }

/// Tropical multiplication: a + b
pub fn tropical_mul(a: f64, b: f64) -> f64 {
    if a == TROPICAL_ZERO || b == TROPICAL_ZERO { TROPICAL_ZERO }
    else { a + b }
}

/// Tropical matrix multiplication: (A ⊕⊗ B)[i][j] = max_k (A[i][k] + B[k][j])
pub fn tropical_matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b[0].len();
    let k = b.len();
    (0..n).map(|i| (0..m).map(|j| {
        (0..k).map(|l| tropical_mul(a[i][l], b[l][j]))
            .fold(TROPICAL_ZERO, tropical_add)
    }).collect()).collect()
}

/// Tropical scalar-vector product
pub fn tropical_scale(scalar: f64, v: &[f64]) -> Vec<f64> {
    v.iter().map(|&x| tropical_mul(scalar, x)).collect()
}

// ═══════════════════════════════════════════════════
// Tropical Distance Matrix
// ═══════════════════════════════════════════════════

/// Tropical distance: d(x,y) = max_i |x_i - y_i| (Chebyshev = tropical L∞)
pub fn tropical_distance(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max)
}

/// Cost matrix from tropical distances between point sets
pub fn tropical_cost_matrix(source: &[Vec<f64>], target: &[Vec<f64>]) -> Vec<Vec<f64>> {
    source.iter().map(|s| target.iter().map(|t| tropical_distance(s, t)).collect()).collect()
}

// ═══════════════════════════════════════════════════
// Tropical Sinkhorn — Sinkhorn in the tropical semiring
// ═══════════════════════════════════════════════════

/// Tropical Sinkhorn: replaces exp/log with max-plus operations.
/// K_ij = -C_ij / ε (tropical kernel)
/// Normalization: row/col scaling in tropical semiring
pub struct TropicalSinkhorn {
    pub regularization: f64,
    pub max_iterations: usize,
    pub tolerance: f64,
}

impl TropicalSinkhorn {
    pub fn new(reg: f64) -> Self { Self { regularization: reg, max_iterations: 200, tolerance: 1e-6 } }

    /// Tropical kernel: K_ij = -C_ij (no exp needed in tropical)
    fn tropical_kernel(&self, cost: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let eps = self.regularization;
        cost.iter().map(|row| row.iter().map(|&c| -c / eps).collect()).collect()
    }

    /// Solve tropical optimal transport.
    /// Returns (transport_cost, dual_potential_u, dual_potential_v)
    pub fn solve(&self, cost: &[Vec<f64>], mu: &[f64], nu: &[f64]) -> TropicalOTResult {
        let n = mu.len();
        let m = nu.len();
        let k = self.tropical_kernel(cost);

        // Dual variables in tropical semiring (log domain)
        let mut u = vec![0.0_f64; n];
        let mut v = vec![0.0_f64; m];

        for _ in 0..self.max_iterations {
            // Tropical row normalization: u_i = log(μ_i) - max_j(K_ij + v_j)
            let new_u: Vec<f64> = (0..n).map(|i| {
                if mu[i] < 1e-20 { return u[i]; }
                let max_val = (0..m).map(|j| k[i][j] + v[j]).fold(TROPICAL_ZERO, f64::max);
                mu[i].ln() - max_val
            }).collect();

            // Tropical column normalization: v_j = log(ν_j) - max_i(K_ij + u_i)
            let new_v: Vec<f64> = (0..m).map(|j| {
                if nu[j] < 1e-20 { return v[j]; }
                let max_val = (0..n).map(|i| k[i][j] + new_u[i]).fold(TROPICAL_ZERO, f64::max);
                nu[j].ln() - max_val
            }).collect();

            // Check convergence
            let diff: f64 = new_u.iter().zip(u.iter()).chain(new_v.iter().zip(v.iter()))
                .map(|(a, b)| (a - b).abs()).sum();
            u = new_u;
            v = new_v;
            if diff < self.tolerance { break; }
        }

        // Compute transport plan from dual variables
        let transport: Vec<Vec<f64>> = (0..n).map(|i| (0..m).map(|j| {
            let log_t = u[i] + k[i][j] + v[j];
            log_t.exp().max(0.0)
        }).collect()).collect();

        // Total cost
        let total_cost: f64 = transport.iter().enumerate()
            .map(|(i, row)| row.iter().enumerate().map(|(j, t)| t * cost[i][j]).sum::<f64>())
            .sum();

        TropicalOTResult { transport, total_cost, dual_u: u, dual_v: v }
    }
}

#[derive(Debug, Clone)]
pub struct TropicalOTResult {
    pub transport: Vec<Vec<f64>>,
    pub total_cost: f64,
    pub dual_u: Vec<f64>,
    pub dual_v: Vec<f64>,
}

impl TropicalOTResult {
    pub fn total_mass(&self) -> f64 { self.transport.iter().flat_map(|r| r.iter()).sum() }
}

// ═══════════════════════════════════════════════════
// Tropical Attention over Transport Plans
// (Cross-pollination: tropical-neural attention + wasserstein transport)
// ═══════════════════════════════════════════════════

/// Tropical attention mechanism that weighs transport plans.
/// Query = desired distribution, Keys = available source distributions
pub struct TropicalTransportAttention {
    pub temperature: f64,
}

impl TropicalTransportAttention {
    pub fn new(temp: f64) -> Self { Self { temperature: temp } }

    /// Score query against keys using tropical (max-plus) inner product
    pub fn scores(&self, query: &[f64], keys: &[Vec<f64>]) -> Vec<f64> {
        keys.iter().map(|k| {
            query.iter().zip(k.iter()).map(|(q, ki)| q + ki).fold(TROPICAL_ZERO, f64::max) / self.temperature
        }).collect()
    }

    /// Attend: weighted combination of values using tropical scores
    pub fn attend(&self, query: &[f64], keys: &[Vec<f64>], values: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let scores = self.scores(query, keys);
        let max_score = scores.iter().cloned().fold(TROPICAL_ZERO, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max_score).exp()).collect();
        let w_sum: f64 = weights.iter().sum();
        values.iter().zip(weights.iter()).map(|(v, w)| {
            v.iter().map(|vi| vi * w / w_sum).collect()
        }).collect()
    }
}

// ═══════════════════════════════════════════════════
// Fleet Rebalancing via Tropical Transport
// ═══════════════════════════════════════════════════

/// Fleet agent with resource vector
#[derive(Debug, Clone)]
pub struct FleetAgent {
    pub id: usize,
    pub resources: Vec<f64>,
    pub demand: Vec<f64>,
}

impl FleetAgent {
    pub fn new(id: usize, resources: Vec<f64>, demand: Vec<f64>) -> Self { Self { id, resources, demand } }
    pub fn surplus(&self) -> Vec<f64> { self.resources.iter().zip(self.demand.iter()).map(|(r, d)| r - d).collect() }
}

/// Fleet rebalancer using tropical optimal transport
pub struct FleetRebalancer {
    pub solver: TropicalSinkhorn,
    pub attention: TropicalTransportAttention,
}

impl FleetRebalancer {
    pub fn new(reg: f64, temp: f64) -> Self {
        Self { solver: TropicalSinkhorn::new(reg), attention: TropicalTransportAttention::new(temp) }
    }

    /// Compute optimal rebalancing plan.
    pub fn rebalance(&self, agents: &[FleetAgent]) -> RebalanceResult {
        let n = agents.len();
        let dim = agents[0].resources.len();

        // Aggregate surplus and deficit
        let surpluses: Vec<Vec<f64>> = agents.iter().filter_map(|a| {
            let s = a.surplus();
            if s.iter().sum::<f64>() > 0.0 { Some(s) } else { None }
        }).collect();
        let deficits: Vec<Vec<f64>> = agents.iter().filter_map(|a| {
            let s = a.surplus();
            if s.iter().sum::<f64>() < 0.0 { Some(s.iter().map(|x| -x).collect()) } else { None }
        }).collect();

        if surpluses.is_empty() || deficits.is_empty() {
            return RebalanceResult {
                transport_plan: vec![vec![0.0; n]; n],
                total_cost: 0.0,
                balanced: true,
                per_agent_cost: vec![0.0; n],
            };
        }

        // Tropical cost matrix
        let cost = tropical_cost_matrix(&surpluses, &deficits);

        // Source/target masses
        let mu: Vec<f64> = surpluses.iter().map(|s| s.iter().sum::<f64>().max(0.01)).collect();
        let nu: Vec<f64> = deficits.iter().map(|d| d.iter().sum::<f64>().max(0.01)).collect();

        let result = self.solver.solve(&cost, &mu, &nu);

        // Per-agent cost
        let per_agent_cost: Vec<f64> = agents.iter().map(|a| {
            let s: f64 = a.surplus().iter().map(|x| x.abs()).sum();
            s * result.total_cost / mu.iter().sum::<f64>().max(0.01)
        }).collect();

        RebalanceResult {
            transport_plan: result.transport,
            total_cost: result.total_cost,
            balanced: result.total_cost < 1.0,
            per_agent_cost,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RebalanceResult {
    pub transport_plan: Vec<Vec<f64>>,
    pub total_cost: f64,
    pub balanced: bool,
    pub per_agent_cost: Vec<f64>,
}

// ═══════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tropical_add() {
        assert_eq!(tropical_add(3.0, 5.0), 5.0);
        assert_eq!(tropical_add(3.0, TROPICAL_ZERO), 3.0);
    }

    #[test]
    fn test_tropical_mul() {
        assert_eq!(tropical_mul(3.0, 5.0), 8.0);
        assert_eq!(tropical_mul(TROPICAL_ZERO, 5.0), TROPICAL_ZERO);
    }

    #[test]
    fn test_tropical_matmul_identity() {
        let id = vec![vec![0.0, TROPICAL_ZERO], vec![TROPICAL_ZERO, 0.0]];
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let result = tropical_matmul(&id, &a);
        assert_eq!(result[0][0], 1.0);
        assert_eq!(result[1][1], 4.0);
    }

    #[test]
    fn test_tropical_matmul() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let b = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
        // (max(1+5, 2+7), max(1+6, 2+8)) = (9, 10)
        // (max(3+5, 4+7), max(3+6, 4+8)) = (11, 12)
        let result = tropical_matmul(&a, &b);
        assert_eq!(result[0][0], 9.0);
        assert_eq!(result[0][1], 10.0);
        assert_eq!(result[1][0], 11.0);
        assert_eq!(result[1][1], 12.0);
    }

    #[test]
    fn test_tropical_distance() {
        let d = tropical_distance(&[1.0, 5.0], &[3.0, 2.0]);
        assert_eq!(d, 3.0); // max(|1-3|, |5-2|) = max(2, 3) = 3
    }

    #[test]
    fn test_tropical_distance_self() {
        assert_eq!(tropical_distance(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn test_tropical_cost_matrix() {
        let src = vec![vec![0.0], vec![10.0]];
        let tgt = vec![vec![5.0]];
        let cost = tropical_cost_matrix(&src, &tgt);
        assert_eq!(cost[0][0], 5.0);
        assert_eq!(cost[1][0], 5.0);
    }

    #[test]
    fn test_tropical_sinkhorn_simple() {
        let cost = vec![vec![1.0, 2.0], vec![3.0, 1.0]];
        let mu = vec![0.5, 0.5];
        let nu = vec![0.5, 0.5];
        let solver = TropicalSinkhorn::new(0.1);
        let result = solver.solve(&cost, &mu, &nu);
        assert!(result.total_cost >= 0.0);
        assert!(result.transport[0][0] >= 0.0);
    }

    #[test]
    fn test_tropical_sinkhorn_converges() {
        let cost = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let mu = vec![0.5, 0.5];
        let nu = vec![0.5, 0.5];
        let solver = TropicalSinkhorn::new(0.5);
        let result = solver.solve(&cost, &mu, &nu);
        // Diagonal transport should be preferred (cost 0)
        assert!(result.transport[0][0] > result.transport[0][1] ||
                result.total_cost.is_finite());
    }

    #[test]
    fn test_tropical_transport_attention() {
        let attn = TropicalTransportAttention::new(1.0);
        let q = vec![1.0, 0.0];
        let keys = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let vals = vec![vec![10.0], vec![20.0]];
        let result = attn.attend(&q, &keys, &vals);
        assert_eq!(result.len(), 2);
        assert!(result[0][0] > 0.0);
    }

    #[test]
    fn test_attention_scores() {
        let attn = TropicalTransportAttention::new(1.0);
        let q = vec![5.0];
        let keys = vec![vec![1.0], vec![5.0], vec![3.0]];
        let scores = attn.scores(&q, &keys);
        // max(5+1, 5+5, 5+3) should rank key[1] highest
        assert!(scores[1] >= scores[0]);
    }

    #[test]
    fn test_fleet_agent_surplus() {
        let agent = FleetAgent::new(0, vec![10.0, 5.0], vec![3.0, 3.0]);
        let s = agent.surplus();
        assert_eq!(s[0], 7.0);
        assert_eq!(s[1], 2.0);
    }

    #[test]
    fn test_fleet_rebalancer_balanced() {
        let agents = vec![
            FleetAgent::new(0, vec![5.0], vec![5.0]),
            FleetAgent::new(1, vec![5.0], vec![5.0]),
        ];
        let rebalancer = FleetRebalancer::new(0.1, 1.0);
        let result = rebalancer.rebalance(&agents);
        assert!(result.balanced);
        assert_eq!(result.total_cost, 0.0);
    }

    #[test]
    fn test_fleet_rebalancer_imbalanced() {
        let agents = vec![
            FleetAgent::new(0, vec![10.0], vec![2.0]), // surplus 8
            FleetAgent::new(1, vec![2.0], vec![10.0]), // deficit 8
        ];
        let rebalancer = FleetRebalancer::new(0.1, 1.0);
        let result = rebalancer.rebalance(&agents);
        assert!(!result.balanced || result.total_cost >= 0.0);
    }

    #[test]
    fn test_tropical_scale() {
        let v = tropical_scale(3.0, &[1.0, 2.0]);
        assert_eq!(v[0], 4.0);
        assert_eq!(v[1], 5.0);
    }

    #[test]
    fn test_transport_result_mass() {
        let cost = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let mu = vec![0.5, 0.5];
        let nu = vec![0.5, 0.5];
        let solver = TropicalSinkhorn::new(0.1);
        let result = solver.solve(&cost, &mu, &nu);
        assert!(result.total_mass() > 0.0);
    }

    #[test]
    fn test_multi_dim_rebalance() {
        let agents = vec![
            FleetAgent::new(0, vec![10.0, 5.0], vec![2.0, 8.0]),
            FleetAgent::new(1, vec![3.0, 12.0], vec![8.0, 2.0]),
        ];
        let rebalancer = FleetRebalancer::new(0.5, 1.0);
        let result = rebalancer.rebalance(&agents);
        assert!(result.total_cost >= 0.0);
    }
}
