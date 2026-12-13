//! Probability that two count vectors have the same *unique* modal class.
//! Small counts are integrated exactly. Deeper pairs use a coupled Pólya urn.
use std::slice;

const B: usize = 8;
const D: usize = 8;
const SIDE: usize = D + 1;
type Poly = [f64; SIDE * SIDE];

// Unnormalised DM coefficients, rising(z, x+y)/(x! y!).
fn coefficients(z: f64, n: usize, m: usize) -> Poly {
    let mut c = [0.; SIDE * SIDE];
    c[0] = 1.;
    for x in 0..=n {
        let i = x * SIDE;
        if x > 0 {
            c[i] = c[i - SIDE] * (z + (x - 1) as f64) / x as f64;
        }
        for y in 1..=m {
            c[i + y] = c[i + y - 1] * (z + (x + y - 1) as f64) / y as f64;
        }
    }
    c
}

// Multiply a partial product by one other class, retaining only counts below
// the proposed winner counts. X,Y are the remaining counts across all rivals.
fn multiply(prev: &Poly, c: &Poly, x: usize, y: usize, rx: usize, ry: usize) -> Poly {
    let mut next = [0.; SIDE * SIDE];
    for i in 0..=x.min(rx) {
        for j in 0..=y.min(ry) {
            let factor = c[i * SIDE + j];
            for a in 0..=(x - i) {
                let u = a * SIDE;
                let v = (i + a) * SIDE + j;
                for b in 0..=(y - j) {
                    next[v + b] += factor * prev[u + b];
                }
            }
        }
    }
    next
}

// If m=0, return single-well probabilities for each possible unique winner.
// Otherwise return the probabilities of a common unique winner in both wells.
fn winners(coeff: &[Poly], n: usize, m: usize, norm: f64) -> Vec<f64> {
    let k = coeff.len();
    let mut probs = vec![0.; k];
    let mut prefix = vec![[0.; SIDE * SIDE]; k];
    prefix[0][0] = 1.;
    for r in 2.min(n)..=n {
        for s in 2.min(m)..=m {
            let (x, y) = (n - r, m - s);
            let (rx, ry) = (r - 1, s.saturating_sub(1));
            if rx * (k - 1) < x || ry * (k - 1) < y {
                continue;
            }
            // Product of all factors except j = prefix[j] times suffix.
            for j in 1..k {
                prefix[j] = multiply(&prefix[j - 1], &coeff[j - 1], x, y, rx, ry);
            }
            let mut suffix = prefix[0];
            for j in (0..k).rev() {
                let mut other = 0.;
                for a in 0..=x {
                    for b in 0..=y {
                        other += prefix[j][a * SIDE + b] * suffix[(x - a) * SIDE + y - b];
                    }
                }
                probs[j] += coeff[j][r * SIDE + s] * other;
                if j > 0 {
                    suffix = multiply(&suffix, &coeff[j], x, y, rx, ry);
                }
            }
        }
    }
    for p in &mut probs {
        *p /= norm;
    }
    probs
}

fn exact(p: &[f64], alpha: f64, n: usize, m: usize) -> (f64, f64) {
    if n == 1 {
        let u = p.iter().map(|x| x * x).sum::<f64>();
        return (u, (1. + alpha * u) / (1. + alpha));
    }
    let coeff = p.iter().map(|q| coefficients(q * alpha, n, m)).collect::<Vec<_>>();
    let norm = coefficients(alpha, n, m);
    let a = winners(&coeff, n, 0, norm[n * SIDE]);
    let b = if n == m { a.clone() } else { winners(&coeff, m, 0, norm[m * SIDE]) };
    let ind = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let shared = winners(&coeff, n, m, norm[n * SIDE + m]).iter().sum::<f64>();
    (ind, shared)
}

// xoshiro256** with SplitMix64 seeding. Each draw consumes one 64-bit word
// per captured observation regardless of the model, outcomes, or tie status.
struct Rng([u64; 4]);
impl Rng {
    fn new(mut seed: u64) -> Self {
        let mut state = [0; 4];
        for s in &mut state {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            *s = z ^ (z >> 31);
        }
        Self(state)
    }
    #[inline(always)]
    fn next(&mut self) -> f64 {
        let s = &mut self.0;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        (out >> 11) as f64 * (1. / 9007199254740992.)
    }
}

struct Urn {
    alpha: f64,
    cdf: Vec<f64>,
    bins: [usize; 256],
}
impl Urn {
    fn new(p: &[f64], alpha: f64) -> Self {
        let mut z = 0.;
        let mut cdf = Vec::new();
        for &q in p {
            z += q;
            cdf.push(z * 256.);
        }
        *cdf.last_mut().unwrap() = f64::INFINITY;
        let mut bins = [0; 256];
        let mut k = 0;
        for (b, j) in bins.iter_mut().enumerate() {
            while cdf[k] <= b as f64 {
                k += 1;
            }
            *j = k;
        }
        Self { alpha, bins, cdf }
    }
    #[inline(always)]
    fn draw(&self, past: &[usize], t: usize, u: f64) -> usize {
        let r = u * (self.alpha + t as f64);
        if t > 0 && r >= self.alpha {
            return past[((r - self.alpha) as usize).min(t - 1)];
        }
        let x = r * (256. / self.alpha);
        let mut j = self.bins[(x as usize).min(255)];
        while self.cdf[j] <= x {
            j += 1;
        }
        j
    }
}

#[inline]
fn unique(counts: &[u32]) -> Option<usize> {
    let mut win = None;
    let mut high = 0;
    for (j, &v) in counts.iter().enumerate() {
        if v > high {
            high = v;
            win = Some(j);
        } else if v == high {
            win = None;
        }
    }
    win
}

fn simulate(p: &[f64], alpha: f64, n: usize, m: usize, seed: u64, draws: usize,
            ind: &mut [f64], shared: &mut [f64]) {
    let urn = Urn::new(p, alpha);
    let mut rng = Rng::new(seed);
    let mut history = vec![0; n + m];
    let mut separate = vec![0; m];
    let mut a = vec![0u32; p.len()];
    let mut bi = a.clone();
    let mut bs = a.clone();
    let per = draws / B;
    for block in 0..B {
        let mut i_hits = 0;
        let mut s_hits = 0;
        for _ in 0..per {
            a.fill(0);
            for t in 0..n {
                let j = urn.draw(&history, t, rng.next());
                history[t] = j;
                a[j] += 1;
            }
            let Some(winner) = unique(&a) else {
                for _ in 0..m { rng.next(); }
                continue;
            };
            bi.fill(0);
            bs.fill(0);
            for t in 0..m {
                let u = rng.next();
                let i = urn.draw(&separate, t, u);
                let s = urn.draw(&history, n + t, u);
                separate[t] = i;
                history[n + t] = s;
                bi[i] += 1;
                bs[s] += 1;
            }
            i_hits += (unique(&bi) == Some(winner)) as u64;
            s_hits += (unique(&bs) == Some(winner)) as u64;
        }
        ind[block] = i_hits as f64 / per as f64;
        shared[block] = s_hits as f64 / per as f64;
    }
}

// The Python binding checks shapes, dtypes, contiguity and domains first.
#[no_mangle]
pub unsafe extern "C" fn event_blocks(
    rows: usize, k: usize, p: *const f64, alpha: f64, n1: *const u32, n2: *const u32,
    seeds: *const u64, draws: usize, ind: *mut f64, shared: *mut f64,
) {
    for row in 0..rows {
        let q = slice::from_raw_parts(p.add(row * k), k);
        let i = slice::from_raw_parts_mut(ind.add(row * B), B);
        let s = slice::from_raw_parts_mut(shared.add(row * B), B);
        let u = *n1.add(row) as usize;
        let v = *n2.add(row) as usize;
        let (n, m) = (u.max(v), u.min(v));
        if n <= D {
            let (pi, ps) = exact(q, alpha, n, m);
            i.fill(pi.clamp(0., 1.));
            s.fill(ps.clamp(0., 1.));
        } else {
            simulate(q, alpha, n, m, *seeds.add(row), draws, i, s);
        }
    }
}
