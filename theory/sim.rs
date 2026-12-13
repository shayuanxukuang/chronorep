//! Synthetic experiment with known family means. No external Rust crates.
//! Input lines are "n1 n2 p1 ... pK". Each design row has equal probability.
use std::{
    env,
    io::{self, Read},
};

#[derive(Clone)]
struct Design {
    n: usize,
    m: usize,
    p: Vec<f64>,
}
struct Pair<'a> {
    d: &'a Design,
    x: Vec<usize>,
    y: Vec<usize>,
}

// SplitMix64. Each setting receives a separate hashed initial state.
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / 9007199254740992.
    }
    fn pair<'a>(&mut self, designs: &'a [Design], alpha: f64, w: f64) -> Pair<'a> {
        let d = &designs[(self.unit() * designs.len() as f64) as usize];
        let shared = self.unit() < w;
        let mut history = Vec::<usize>::with_capacity(d.n + d.m);
        let mut x = vec![0; d.p.len()];
        let mut y = vec![0; d.p.len()];
        for (depth, counts) in [(d.n, &mut x), (d.m, &mut y)] {
            if !shared {
                history.clear();
            }
            for _ in 0..depth {
                let r = self.unit() * (alpha + history.len() as f64);
                let j = if r < alpha {
                    let mut u = r / alpha;
                    let mut j = 0;
                    while j + 1 < d.p.len() && u >= d.p[j] {
                        u -= d.p[j];
                        j += 1;
                    }
                    j
                } else {
                    history[((r - alpha) as usize).min(history.len() - 1)]
                };
                counts[j] += 1;
                history.push(j);
            }
        }
        Pair { d, x, y }
    }
}

// Up to constants, a marginal DM log likelihood contains +log(alpha + h/p)
// for h=0..x-1 and -log(alpha + h) for h=0..n-1. Terms in log(alpha)
// cancel. Coalesce repeated offsets before the one-dimensional optimization.
fn concentration(rows: &[Pair]) -> f64 {
    let mut terms = Vec::new();
    for r in rows {
        for (counts, depth) in [(&r.x, r.d.n), (&r.y, r.d.m)] {
            for (&v, &q) in counts.iter().zip(&r.d.p) {
                for h in 1..v {
                    terms.push((h as f64 / q, 1.));
                }
            }
            for h in 1..depth {
                terms.push((h as f64, -1.));
            }
        }
    }
    if terms.is_empty() {
        return 1e5;
    } // both wells singleton throughout
    terms.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut weights = vec![(terms[0].0, 0.)];
    for (x, k) in terms {
        if weights.last().unwrap().0 != x {
            weights.push((x, k));
        } else {
            weights.last_mut().unwrap().1 += k;
        }
    }
    let obj = |t: f64| {
        let scale = (-t).exp();
        weights
            .iter()
            .map(|&(x, k)| k * (1. + x * scale).ln())
            .sum::<f64>()
    };
    let (mut lo, mut hi) = (0.005_f64.ln(), 1e5_f64.ln());
    let g = (5_f64.sqrt() - 1.) / 2.;
    let (mut a, mut b) = (hi - g * (hi - lo), lo + g * (hi - lo));
    let (mut u, mut v) = (obj(a), obj(b));
    while hi - lo > 1e-7 {
        if u < v {
            lo = a;
            a = b;
            u = v;
            b = lo + g * (hi - lo);
            v = obj(b);
        } else {
            hi = b;
            b = a;
            v = u;
            a = hi - g * (hi - lo);
            u = obj(a);
        }
    }
    ((lo + hi) * 0.5).exp()
}

// log(shared/independent). Combinatorial constants cancel exactly.
fn cross(a: f64, n: usize, m: usize) -> f64 {
    let mut s = 0.;
    for i in 0..n.min(m) {
        s += (1. + n.max(m) as f64 / (a + i as f64)).ln();
    }
    s
}
fn ratio(row: &Pair, alpha: f64) -> f64 {
    let mut d = -cross(alpha, row.d.n, row.d.m);
    for ((&a, &b), &p) in row.x.iter().zip(&row.y).zip(&row.d.p) {
        d += cross(alpha * p, a, b);
    }
    d
}

// Joint log likelihood is concave in w. Normalize S and I by their maximum.
fn weight(rows: &[Pair], alpha: f64) -> f64 {
    let vals = rows
        .iter()
        .map(|r| {
            let z = ratio(r, alpha);
            ((-z.max(0.)).exp(), z.min(0.).exp())
        })
        .collect::<Vec<_>>();
    let score = |w: f64| {
        vals.iter()
            .map(|&(i, s)| (s - i) / ((1. - w) * i + w * s))
            .sum::<f64>()
    };
    if score(0.) <= 0. {
        return 0.;
    }
    if score(1.) >= 0. {
        return 1.;
    }
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..38 {
        let mid = (lo + hi) * 0.5;
        if score(mid) > 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}
fn loss_delta(r: &Pair, alpha: f64, w: f64) -> f64 {
    let z = ratio(r, alpha);
    let (i, s) = ((-z.max(0.)).exp(), z.min(0.).exp());
    ((i + s) * 0.5).ln() - ((1. - w) * i + w * s).ln()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let alpha: f64 = args[1].parse().unwrap();
    let w: f64 = args[2].parse().unwrap();
    let mut rng = Rng(args[3].parse().unwrap());
    let repeats: usize = args[4].parse().unwrap();
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let designs: Vec<_> = text
        .lines()
        .map(|l| {
            let mut parts = l.split_whitespace();
            let n = parts.next().unwrap().parse().unwrap();
            let m = parts.next().unwrap().parse().unwrap();
            let p: Vec<f64> = parts.map(|x| x.parse().unwrap()).collect();
            assert!(
                n > 0
                    && m > 0
                    && p.iter().all(|&q| q > 0.)
                    && (p.iter().sum::<f64>() - 1.).abs() < 1e-10
            );
            Design { n, m, p }
        })
        .collect();
    println!("trial,m,alpha_fit,w_fit,delta,all_singletons");
    for trial in 0..repeats {
        let pairs: Vec<_> = (0..384).map(|_| rng.pair(&designs, alpha, w)).collect();
        let test = &pairs[128..];
        for m in [8, 16, 32, 64, 128] {
            let tr = &pairs[..m];
            let a = concentration(tr);
            let h = weight(tr, a);
            let delta = test.iter().map(|r| loss_delta(r, a, h)).sum::<f64>() / test.len() as f64;
            assert!(delta.is_finite());
            let flat = tr.iter().all(|r| r.d.n == 1 && r.d.m == 1);
            println!("{trial},{m},{a},{h},{delta},{}", flat as u8);
        }
    }
}
