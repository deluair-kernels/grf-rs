//! Evaluation on held-out observations. Nuisance functions and rankings should be
//! estimated independently of the evaluation outcomes (or cross-fitted).
use crate::{Matrix, Result};
use std::collections::HashMap;

/// Binary-treatment augmented inverse probability scores. `e` is P(W=1|X).
pub fn dr_scores(y: &[f64], w: &[f64], e: &[f64], mu0: &[f64], mu1: &[f64]) -> Result<Vec<f64>> {
    let n = y.len();
    if n == 0 || [w, e, mu0, mu1].iter().any(|a| a.len() != n) {
        return Err("score input lengths differ or are empty");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if !(e[i] > 0. && e[i] < 1.) {
            return Err("propensity must lie strictly between zero and one");
        }
        let correction = match w[i] {
            1. => (y[i] - mu1[i]) / e[i],
            0. => (mu0[i] - y[i]) / (1. - e[i]),
            _ => return Err("expected binary treatment"),
        };
        let score = mu1[i] - mu0[i] + correction;
        if !score.is_finite() {
            return Err("nonfinite treatment score");
        }
        out.push(score);
    }
    Ok(out)
}

fn groups(n: usize, clusters: Option<&[usize]>) -> Result<(Vec<usize>, usize)> {
    let Some(ids) = clusters else {
        return Ok(((0..n).collect(), n));
    };
    if ids.len() != n {
        return Err("wrong cluster vector length");
    }
    let mut map = HashMap::new();
    let rows = ids
        .iter()
        .map(|&id| {
            let next = map.len();
            *map.entry(id).or_insert(next)
        })
        .collect();
    if map.len() < 2 {
        return Err("at least two independent clusters required");
    }
    Ok((rows, map.len()))
}

#[derive(Debug)]
pub struct Projection {
    pub coefficients: Vec<f64>,
    /// Column-major sandwich covariance.
    pub covariance: Vec<f64>,
    pub se: Vec<f64>,
}

fn solve(r: &[f64], b: &mut [f64]) {
    let p = b.len();
    for j in (0..p).rev() {
        let row = &r[j * p..(j + 1) * p];
        b[j] = (b[j] - dot(&row[j + 1..], &b[j + 1..])) / row[j];
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Best linear projection of scores on the supplied columns. Include a constant
/// column for an intercept. Uses HC1 for independent units and CR1 for clusters.
pub fn blp(x: Matrix<'_>, scores: &[f64], clusters: Option<&[usize]>) -> Result<Projection> {
    let (n, p) = (x.n, x.p);
    if p == 0
        || n <= p
        || n != scores.len()
        || !scores.iter().all(|v| v.is_finite())
        || n.checked_mul(p) != Some(x.data.len())
    {
        return Err("invalid projection design or scores");
    }
    let (group, g) = groups(n, clusters)?;
    let mut q = x.data.to_vec();
    let mut r = vec![0.; p * p];
    let mut beta = vec![0.; p];
    let mut residual = scores.to_vec();
    // Twice-orthogonalized modified Gram-Schmidt avoids forming X'X.
    for j in 0..p {
        let (basis, tail) = q.split_at_mut(j * n);
        let col = &mut tail[..n];
        let original = dot(col, col).sqrt();
        for _ in 0..2 {
            for (k, u) in basis.chunks_exact(n).enumerate() {
                let a = dot(u, col);
                r[k * p + j] += a;
                for (v, b) in col.iter_mut().zip(u) {
                    *v -= a * b;
                }
            }
        }
        let norm = dot(col, col).sqrt();
        if !norm.is_finite() || norm <= original * f64::EPSILON * n as f64 {
            return Err("singular or ill-conditioned projection design");
        }
        r[j * p + j] = norm;
        for v in col.iter_mut() {
            *v /= norm;
        }
        beta[j] = dot(&residual, col);
        for (v, b) in residual.iter_mut().zip(col) {
            *v -= beta[j] * *b;
        }
    }
    solve(&r, &mut beta);
    let mut influences = vec![0.; g * p];
    for (j, col) in q.chunks_exact(n).enumerate() {
        for i in 0..n {
            influences[group[i] * p + j] += col[i] * residual[i];
        }
    }
    let mut covariance = vec![0.; p * p];
    for b in influences.chunks_exact_mut(p) {
        solve(&r, b);
        for j in 0..p {
            for k in 0..=j {
                covariance[j * p + k] += b[j] * b[k];
            }
        }
    }
    let scale = g as f64 / (g - 1) as f64 * (n - 1) as f64 / (n - p) as f64;
    for j in 0..p {
        for k in 0..=j {
            covariance[j * p + k] *= scale;
            covariance[k * p + j] = covariance[j * p + k];
        }
    }
    if !covariance.iter().chain(&beta).all(|a| a.is_finite()) {
        return Err("nonfinite projection");
    }
    let se = (0..p).map(|j| covariance[j * p + j].sqrt()).collect();
    Ok(Projection {
        coefficients: beta,
        covariance,
        se,
    })
}

#[derive(Debug)]
pub struct Rate {
    pub autoc: f64,
    pub autoc_se: f64,
    pub qini: f64,
    pub qini_se: f64,
}

/// Integrals of TOC(u) and u TOC(u) on [0,1], respectively. Higher priority
/// ranks first. Fractional selection within ties is uniform. Standard errors
/// differentiate the empirical functional, including the estimated rank CDF.
pub fn rate(priority: &[f64], scores: &[f64], clusters: Option<&[usize]>) -> Result<Rate> {
    let n = scores.len();
    if n < 2 || priority.len() != n || !priority.iter().chain(scores).all(|x| x.is_finite()) {
        return Err("invalid ranking or treatment scores");
    }
    let (group, g) = groups(n, clusters)?;
    let mut idx: Vec<_> = (0..n).collect();
    idx.sort_unstable_by(|&i, &j| priority[j].partial_cmp(&priority[i]).unwrap());
    let mut influence = vec![[0.; 2]; n];
    let mut shift = [0.; 2];
    let mut center = [0.; 2];
    let mut value = [0.; 2];
    let mut prev_mean = 0.;
    let mut left = 0;
    let size = n as f64;
    while left < n {
        let mut right = left + 1;
        while right < n && priority[idx[right]] == priority[idx[left]] {
            right += 1;
        }
        let rows = &idx[left..right];
        let mean = rows.iter().map(|&i| scores[i]).sum::<f64>() / rows.len() as f64;
        let a = left as f64 / size;
        let b = right as f64 / size;
        // H'(u) = [-ln(u)-1, 1/2-u]. A jump in the conditional mean
        // contributes (previous-current)*H'(a) to all preceding ranks.
        if left != 0 {
            let diff = prev_mean - mean;
            value[0] -= diff * a * a.ln();
            value[1] += diff * 0.5 * a * (1. - a);
            shift[0] += diff * (a.ln() + 1.);
            shift[1] -= diff * (0.5 - a);
        }
        let avg = [
            if left == 0 {
                -b.ln()
            } else {
                -b.ln() - a * ((b - a) / a).ln_1p() / (b - a)
            },
            0.5 * (1. - a - b),
        ];
        for &i in rows {
            for k in 0..2 {
                let v = shift[k] + (scores[i] - mean) * avg[k];
                influence[i][k] = v;
                center[k] += v;
            }
        }
        prev_mean = mean;
        left = right;
    }
    let mut cluster_sum = vec![[0.; 2]; g];
    for (v, id) in influence.iter().zip(group) {
        for k in 0..2 {
            cluster_sum[id][k] += v[k] - center[k] / size;
        }
    }
    let se = |k: usize| {
        (cluster_sum.iter().map(|v| v[k] * v[k]).sum::<f64>() * g as f64 / (g - 1) as f64).sqrt()
            / size
    };
    let (autoc_se, qini_se) = (se(0), se(1));
    if ![value[0], value[1], autoc_se, qini_se]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err("nonfinite rank statistic");
    }
    Ok(Rate {
        autoc: value[0],
        autoc_se,
        qini: value[1],
        qini_se,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} versus {b}");
    }
    #[test]
    fn augmented_scores() {
        assert_eq!(
            dr_scores(&[4., 2.], &[1., 0.], &[0.25, 0.5], &[1., 1.], &[3., 3.]).unwrap(),
            [6., 0.]
        );
        assert!(dr_scores(&[1.], &[1.], &[1.], &[0.], &[1.]).is_err());
    }
    #[test]
    fn two_group_projection() {
        let x = Matrix::new(&[1., 1., 1., 1., 0., 0., 1., 1.], 4).unwrap();
        let y = [1., 3., 4., 8.];
        let p = blp(x, &y, None).unwrap();
        near(p.coefficients[0], 2.);
        near(p.coefficients[1], 4.);
        near(p.covariance[1], -1.);
        near(p.se[1], 5f64.sqrt());
        let c = blp(x, &y, Some(&[42, 9, 42, 9])).unwrap();
        near(c.se[1], 1.5f64.sqrt());
        assert!(blp(Matrix::new(&[1.; 8], 4).unwrap(), &y, None).is_err());
    }
    #[test]
    fn fractional_ranking() {
        let l = std::f64::consts::LN_2;
        let r = rate(&[1., 0.], &[2., 0.], None).unwrap();
        near(r.autoc, l);
        near(r.autoc_se, 1. - l);
        near(r.qini, 0.25);
        near(r.qini_se, 0.);
        let t = rate(&[1., 1., 0., 0.], &[3., 1., 1., -1.], Some(&[1, 2, 2, 1])).unwrap();
        near(t.autoc, l);
        near(t.autoc_se, l);
        near(t.qini, 0.25);
        near(t.qini_se, 0.25);
        let tied = rate(&[1.; 3], &[3., 1., 2.], None).unwrap();
        near(tied.autoc, 0.);
        near(tied.autoc_se, 0.);
        near(tied.qini, 0.);
        near(tied.qini_se, 0.);
    }
}
