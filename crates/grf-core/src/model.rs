use crate::{
    forest::{self, Config, Forest, Moment, Tree},
    Matrix, Result,
};
use rayon::prelude::*;
use std::collections::HashMap;

/// Sum cached [Z*Y, Z*W] residual products in one structure node or honest leaf.
#[inline]
pub fn products(cache: &[[f64; 2]], rows: &[usize]) -> [f64; 2] {
    let (chunks, tail) = rows.as_chunks::<4>();
    let mut lanes = [[0.; 2]; 4];
    for chunk in chunks {
        for j in 0..4 {
            let v = cache[chunk[j]];
            lanes[j][0] += v[0];
            lanes[j][1] += v[1];
        }
    }
    for &i in tail {
        lanes[0][0] += cache[i][0];
        lanes[0][1] += cache[i][1];
    }
    std::array::from_fn(|j| (lanes[0][j] + lanes[1][j]) + (lanes[2][j] + lanes[3][j]))
}

#[derive(Clone, Copy)]
pub enum Method {
    Mean,
    Causal,
    Instrumental,
    Quantile(f64),
    MultiArm,
    Survival,
}

struct Scores {
    cache: Vec<[f64; 2]>,
    y: Vec<f64>,
    w: Vec<f64>,
    z: Vec<f64>,
    k: usize,
    quantile: Option<f64>,
}

fn binary(v: f64) -> bool {
    v == 0. || v == 1.
}
fn probability(v: f64) -> bool {
    v > 0. && v < 1.
}
impl Scores {
    fn new(m: Method, d: Matrix) -> Result<Self> {
        let n = d.n;
        let mut s = Self {
            cache: vec![],
            y: d.col(0).to_vec(),
            w: vec![],
            z: vec![],
            k: 1,
            quantile: None,
        };
        match m {
            Method::Mean if d.p == 1 => {}
            Method::Quantile(q) if d.p == 1 && probability(q) => s.quantile = Some(q),
            Method::Causal | Method::Instrumental | Method::Survival
                if d.p
                    == match m {
                        Method::Causal => 4,
                        Method::Instrumental => 6,
                        _ => 8,
                    } =>
            {
                for i in 0..n {
                    let w = d.at(i, 1);
                    let e = d.at(i, 3);
                    if !matches!(m, Method::Instrumental) && (!binary(w) || !probability(e)) {
                        return Err("invalid treatment or propensity");
                    }
                    if matches!(m, Method::Survival) {
                        let (event, g, q, h) = (d.at(i, 4), d.at(i, 5), d.at(i, 6), d.at(i, 7));
                        if !binary(event) || g <= 0. || g > 1. || s.y[i] < 0. || q < 0. || h < 0. {
                            return Err("invalid survival inputs");
                        }
                        s.y[i] = (event * s.y[i] + (1. - event) * q) / g - h;
                    }
                    s.y[i] -= d.at(i, 2);
                    s.w.push(w - e);
                    if matches!(m, Method::Instrumental) {
                        s.z.push(d.at(i, 4) - d.at(i, 5))
                    }
                }
            }
            Method::MultiArm if d.p >= 5 => {
                s.k = d.p - 3;
                for i in 0..n {
                    let arm = d.at(i, 1);
                    if arm < 0. || arm > s.k as f64 || arm.fract() != 0. {
                        return Err("invalid arm");
                    }
                    s.y[i] -= d.at(i, 2);
                    let mut total = 0.;
                    for j in 0..s.k {
                        let p = d.at(i, 3 + j);
                        if !probability(p) {
                            return Err("invalid propensity");
                        }
                        total += p;
                        s.w.push((arm as usize == j + 1) as u8 as f64 - p)
                    }
                    if total >= 1. {
                        return Err("no baseline overlap");
                    }
                }
            }
            _ => return Err("invalid method inputs"),
        }
        if !s.y.iter().chain(&s.z).all(|v| v.is_finite()) {
            return Err("nonfinite residual");
        }
        if s.k == 1 && s.quantile.is_none() {
            s.cache = (0..n)
                .map(|i| [s.z(i, 0) * s.y[i], s.z(i, 0) * s.w(i, 0)])
                .collect();
            if !s.cache.iter().flatten().all(|v| v.is_finite()) {
                return Err("nonfinite moment");
            }
        }
        Ok(s)
    }
    fn w(&self, i: usize, j: usize) -> f64 {
        if self.w.is_empty() {
            1.
        } else {
            self.w[i * self.k + j]
        }
    }
    fn z(&self, i: usize, j: usize) -> f64 {
        if self.z.is_empty() {
            self.w(i, j)
        } else {
            self.z[i]
        }
    }
    // Accumulate [Z'Y | Z'W] with equal weight per leaf.
    fn add(&self, rows: &[usize], a: &mut [f64]) {
        let k = self.k;
        let scale = 1. / rows.len() as f64;
        if k == 1 {
            let [u, v] = products(&self.cache, rows);
            a[0] += u * scale;
            a[1] += v * scale;
            return;
        }
        for &i in rows {
            for j in 0..k {
                let z = self.z(i, j) * scale;
                a[j] += z * self.y[i];
                for l in 0..k {
                    a[k + j * k + l] += z * self.w(i, l)
                }
            }
        }
    }
    fn solve(&self, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let k = self.k;
        let mut mat = a[k..].to_vec();
        let mut inv = vec![0.; k * k];
        for j in 0..k {
            inv[j * k + j] = 1.
        }
        for j in 0..k {
            let pivot = mat[j * k + j];
            if !pivot.is_finite() || pivot.abs() < 1e-12 {
                return Err("singular local moment");
            }
            for l in 0..k {
                mat[j * k + l] /= pivot;
                inv[j * k + l] /= pivot
            }
            for r in 0..k {
                if r == j {
                    continue;
                }
                let v = mat[r * k + j];
                for l in 0..k {
                    mat[r * k + l] -= v * mat[j * k + l];
                    inv[r * k + l] -= v * inv[j * k + l]
                }
            }
        }
        let theta = inv
            .chunks_exact(k)
            .map(|r| r.iter().zip(a).map(|(x, y)| x * y).sum())
            .collect();
        Ok((theta, inv))
    }
    fn influence(&self, i: usize, t: &[f64], inv: &[f64], out: &mut [f64]) {
        let mut r = self.y[i];
        for (j, b) in t.iter().enumerate() {
            r -= b * self.w(i, j)
        }
        for (row, value) in inv.chunks_exact(self.k).zip(out) {
            *value = r * row
                .iter()
                .enumerate()
                .map(|(j, b)| b * self.z(i, j))
                .sum::<f64>()
        }
    }
}
impl Moment for Scores {
    fn dimensions(&self) -> usize {
        self.k
    }
    fn gradient(&self, rows: &[usize], out: &mut [f64]) -> Result<()> {
        if let Some(q) = self.quantile {
            for (v, &i) in out.iter_mut().zip(rows) {
                *v = self.y[i]
            }
            let idx = (q * out.len() as f64).ceil() as usize - 1;
            let cut = *out.select_nth_unstable_by(idx, f64::total_cmp).1;
            for (&i, o) in rows.iter().zip(out) {
                *o = q - (self.y[i] <= cut) as u8 as f64
            }
        } else if self.k == 1 {
            let [num, den] = products(&self.cache, rows);
            if den.abs() < 1e-12 * rows.len() as f64 {
                return Err("singular node");
            }
            let beta = num / den;
            let scale = rows.len() as f64 / den;
            for (&i, v) in rows.iter().zip(out) {
                let [u, w] = self.cache[i];
                *v = (u - beta * w) * scale
            }
        } else {
            let mut a = vec![0.; self.k * (1 + self.k)];
            self.add(rows, &mut a);
            let (t, inv) = self.solve(&a)?;
            for (&i, o) in rows.iter().zip(out.chunks_exact_mut(self.k)) {
                self.influence(i, &t, &inv, o)
            }
        }
        Ok(())
    }
}

pub struct Model {
    forest: Forest,
    s: Scores,
    groups: Vec<usize>,
    g: usize,
    p: usize,
}
pub struct Prediction {
    pub estimate: Vec<f64>,
    pub se: Vec<f64>,
}
impl Model {
    pub fn fit(
        x: Matrix,
        data: Matrix,
        method: Method,
        clusters: Option<&[usize]>,
        cfg: Config,
    ) -> Result<Self> {
        if x.n != data.n || clusters.is_some_and(|c| c.len() != x.n) {
            return Err("row mismatch");
        }
        // Short input layouts request cluster-out-of-bag nuisance estimates.
        let raw = matches!(method, Method::Causal) && data.p == 2
            || matches!(method, Method::Instrumental) && data.p == 3;
        if raw {
            let is_binary = data.col(1).iter().copied().all(binary);
            let mut augmented = Vec::with_capacity(data.p * 2 * x.n);
            augmented.extend_from_slice(&data.data[..2 * x.n]);
            for j in 0..data.p {
                if j == 2 {
                    augmented.extend_from_slice(data.col(j));
                    if data.col(2) == data.col(1) {
                        augmented.extend_from_within(3 * x.n..4 * x.n);
                        continue;
                    }
                }
                let nuisance = Self::fit(
                    x,
                    Matrix::new(data.col(j), x.n)?,
                    Method::Mean,
                    clusters,
                    Config {
                        seed: cfg
                            .seed
                            .wrapping_add((j as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)),
                        ..cfg
                    },
                )?;
                for pred in nuisance.oob(x)? {
                    let v = pred.estimate[0];
                    augmented.push(if j == 1 && is_binary {
                        v.clamp(1e-6, 1. - 1e-6)
                    } else {
                        v
                    });
                }
            }
            return Self::fit(x, Matrix::new(&augmented, x.n)?, method, clusters, cfg);
        }
        let mut map = HashMap::new();
        let groups: Vec<_> = match clusters {
            None => (0..x.n).collect(),
            Some(c) => c
                .iter()
                .map(|&id| {
                    let n = map.len();
                    *map.entry(id).or_insert(n)
                })
                .collect(),
        };
        let g = if clusters.is_none() { x.n } else { map.len() };
        let s = Scores::new(method, data)?;
        let forest = forest::fit(x, &groups, cfg, &s)?;
        Ok(Self {
            forest,
            s,
            groups,
            g,
            p: x.p,
        })
    }
    pub fn predict(&self, x: Matrix, se: bool) -> Result<Vec<Prediction>> {
        self.batch(x, se, false)
    }
    /// x must be the original training matrix, in original order.
    pub fn oob(&self, x: Matrix) -> Result<Vec<Prediction>> {
        self.batch(x, false, true)
    }
    fn batch(&self, x: Matrix, se: bool, oob: bool) -> Result<Vec<Prediction>> {
        if x.p != self.p || (oob && x.n != self.groups.len()) {
            return Err("invalid prediction shape");
        }
        if se && self.forest.trees.len() < 2 {
            return Err("IJ requires multiple trees");
        }
        if se && self.s.quantile.is_some() {
            return Err("quantile SE unavailable");
        }
        (0..x.n)
            .into_par_iter()
            .map(|i| self.one(x, i, se, oob))
            .collect()
    }
    fn one(&self, x: Matrix, i: usize, se: bool, oob: bool) -> Result<Prediction> {
        let trees = || {
            self.forest
                .trees
                .iter()
                .filter(|t| !oob || t.groups.binary_search(&self.groups[i]).is_err())
        };
        let k = self.s.k;
        let mut scalar = [0.; 2];
        let mut multi;
        let a = if k == 1 {
            &mut scalar[..]
        } else {
            multi = vec![0.; k * (k + 1)];
            &mut multi[..]
        };
        let mut b = 0;
        let mut values = Vec::new();
        for t in trees() {
            let rows = t.leaf(x, i);
            if self.s.quantile.is_some() {
                values.extend(rows.iter().map(|&j| (self.s.y[j], 1. / rows.len() as f64)))
            } else {
                self.s.add(rows, a)
            }
            b += 1;
        }
        if b == 0 {
            return Err("no eligible trees");
        }
        if let Some(q) = self.s.quantile {
            values.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut sum = 0.;
            let mut quant = 0.;
            for (v, w) in values {
                sum += w;
                quant = v;
                if sum >= q * b as f64 {
                    break;
                }
            }
            return Ok(Prediction {
                estimate: vec![quant],
                se: vec![],
            });
        }
        for v in a.iter_mut() {
            *v /= b as f64
        }
        let (estimate, inv) = if k == 1 {
            if a[1].abs() < 1e-12 {
                return Err("singular local moment");
            }
            (vec![a[0] / a[1]], if se { vec![1. / a[1]] } else { vec![] })
        } else {
            self.s.solve(a)?
        };
        let se = if se {
            self.ij(x, i, &estimate, &inv, &self.forest.trees)?
        } else {
            vec![]
        };
        if !estimate.iter().chain(&se).all(|v| v.is_finite()) {
            return Err("nonfinite prediction");
        }
        Ok(Prediction { estimate, se })
    }
    fn ij(&self, x: Matrix, i: usize, t: &[f64], inv: &[f64], trees: &[Tree]) -> Result<Vec<f64>> {
        let k = t.len();
        let mut cov = vec![0.; self.g * k];
        let mut u = vec![0.; k];
        let mut score = vec![0.; k];
        for tree in trees {
            let rows = tree.leaf(x, i);
            score.fill(0.);
            for &j in rows {
                self.s.influence(j, t, inv, &mut u);
                for l in 0..k {
                    score[l] += u[l]
                }
            }
            for v in &mut score {
                *v /= rows.len() as f64
            }
            // Tree influences have mean zero by the forest estimating equation.
            for &g in &tree.groups {
                for l in 0..k {
                    cov[g * k + l] += score[l]
                }
            }
        }
        let g = self.g as f64;
        let scale = (g * (g - 1.)).sqrt() / (g - trees[0].groups.len() as f64) / trees.len() as f64;
        let mut se = vec![0.; k];
        for row in cov.chunks_exact(k) {
            for j in 0..k {
                se[j] += row[j] * row[j]
            }
        }
        for v in &mut se {
            *v = v.sqrt() * scale
        }
        Ok(se)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_ij_matches_explicit_covariance() {
        // Identity design. With four clusters, each estimation leaf contains
        // exactly one complete pair. Each tree ratio is that pair's contrast.
        let ids = [1, 1, 3, 3, 5, 5, 7, 7];
        let r: Vec<_> = (0..8).map(|i| i as f64).collect();
        let x = Matrix::new(&r, 8).unwrap();
        let data: Vec<_> = r
            .iter()
            .map(|v| v * v)
            .chain(r.iter().map(|v| v % 2.))
            .chain([0.; 8])
            .chain([0.5; 8])
            .collect();
        let model = Model::fit(
            x,
            Matrix::new(&data, 8).unwrap(),
            Method::Causal,
            Some(&ids),
            Config {
                trees: 127,
                ..Config::default()
            },
        )
        .unwrap();
        let query = Matrix::new(&r[..1], 1).unwrap();
        let pred = model.predict(query, true).unwrap();
        let trees = &model.forest.trees;
        let b = trees.len() as f64;
        let contrast = |t: &Tree| {
            let rows = t.leaf(query, 0);
            assert_eq!(rows.len(), 2);
            data[rows[1]] - data[rows[0]]
        };
        let avg = trees.iter().map(contrast).sum::<f64>() / b;
        let mut var = 0.;
        for g in 0..4 {
            let freq = trees.iter().filter(|t| !t.is_oob(g)).count() as f64 / b;
            let cov = trees
                .iter()
                .map(|t| {
                    let included = (!t.is_oob(g)) as u8 as f64;
                    (included - freq) * (contrast(t) - avg)
                })
                .sum::<f64>()
                / b;
            var += 3. * cov * cov;
        }
        assert!((avg - pred[0].estimate[0]).abs() < 1e-12);
        assert!((var.sqrt() - pred[0].se[0]).abs() < 1e-12);
        let oob = model.oob(x).unwrap();
        for (i, p) in oob.iter().enumerate() {
            let rows: Vec<_> = trees
                .iter()
                .filter(|t| t.is_oob(i / 2))
                .map(contrast)
                .collect();
            assert!((p.estimate[0] - rows.iter().sum::<f64>() / rows.len() as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn censoring_augmentation_and_overlap() {
        // Algebraic check of the event, censoring and compensator terms.
        let d = [
            2., 1., 0., 1., 1., 1., 0.5, 0.5, 1., 0., 0.5, 0.25, 3., 2., 1., 4.,
        ];
        let s = Scores::new(Method::Survival, Matrix::new(&d, 2).unwrap()).unwrap();
        assert_eq!(s.y, [2., 3.]);
        let mut invalid = d;
        invalid[10] = 0.;
        assert!(Scores::new(Method::Survival, Matrix::new(&invalid, 2).unwrap()).is_err());
        invalid = d;
        invalid[6] = 1.;
        assert!(Scores::new(Method::Survival, Matrix::new(&invalid, 2).unwrap()).is_err());
    }

    #[test]
    fn reject_unidentified_iv() {
        let x = Matrix::new(&[0., 1., 2., 3.], 4).unwrap();
        let data = Matrix::new(&[0.; 24], 4).unwrap();
        let model = Model::fit(
            x,
            data,
            Method::Instrumental,
            None,
            Config {
                trees: 8,
                ..Config::default()
            },
        )
        .unwrap();
        assert!(model.predict(x, false).is_err());
    }
}
