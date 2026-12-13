// Shared and independent Pólya prediction on coupled draws. The shared path
// follows the original precapture/marginal.rs stream, including depth selection.
use std::slice;

fn draw(z: &mut u64) -> f64 {
    *z = z.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((x ^ (x >> 31)) >> 11) as f64 / 9007199254740992.
}

fn leader(v: &[u32]) -> usize {
    let mut top = 0;
    let mut best = v.len();
    for (j, &count) in v.iter().enumerate() {
        if count > top {
            top = count;
            best = j;
        } else if count == top {
            best = v.len();
        }
    }
    best
}

#[inline(always)]
fn sample(u: f64, a: f64, cdf: &[f64], path: &mut [usize], t: usize) -> usize {
    let y = u * (a + t as f64);
    let j = if t > 0 && y >= a {
        path[((y - a) as usize).min(t - 1)]
    } else {
        let mut j = 0;
        while cdf[j] <= y { j += 1; }
        j
    };
    path[t] = j;
    j
}

// Called with validated contiguous arrays from predict.py. Results are
// hit counts by family, block and component (shared then independent).
#[no_mangle]
pub unsafe extern "C" fn integrate(
    n: usize, k: usize, m: usize, seed: u64, alpha: f64, block: usize,
    p: *const f64, group_cdf: *const f64, sizes: *const u32, ptr: *const u32,
    out: *mut u32,
) {
    let pp = slice::from_raw_parts(p, n * k);
    let mass = slice::from_raw_parts(group_cdf, n * 5);
    let counts = slice::from_raw_parts(sizes, m * 2);
    let ptr = slice::from_raw_parts(ptr, 6);
    let hits = slice::from_raw_parts_mut(out, 4 * n);
    let max_cells = counts.chunks(2).map(|c| c[0] + c[1]).max().unwrap();
    let mut path = vec![0usize; max_cells as usize];
    let mut second = path.clone();
    let mut state = seed;
    for i in 0..n {
        let mut cdf = vec![0.; k];
        let mut sum = 0.;
        for j in 0..k {
            sum += pp[i * k + j] * alpha;
            cdf[j] = sum;
        }
        cdf[k - 1] = f64::INFINITY;
        let mut first = vec![0u32; k];
        let mut shared = first.clone();
        let mut independent = first.clone();
        for r in 0..2 {
            for _ in 0..block {
                let u = draw(&mut state);
                let mut g = 0;
                while g < 4 && mass[i * 5 + g] <= u { g += 1; }
                let row = ptr[g] as usize
                    + (draw(&mut state) * (ptr[g + 1] - ptr[g]) as f64) as usize;
                let n1 = counts[2 * row] as usize;
                let n2 = counts[2 * row + 1] as usize;
                first.fill(0);
                shared.fill(0);
                independent.fill(0);
                for t in 0..n1 {
                    first[sample(draw(&mut state), alpha, &cdf, &mut path, t)] += 1;
                }
                // Reuse uniforms to reduce variance without sharing any prior
                // draws between the wells on the independent path.
                for t in 0..n2 {
                    let u = draw(&mut state);
                    shared[sample(u, alpha, &cdf, &mut path, n1 + t)] += 1;
                    independent[sample(u, alpha, &cdf, &mut second, t)] += 1;
                }
                let best = leader(&first);
                if best < k {
                    hits[4 * i + 2 * r] += (leader(&shared) == best) as u32;
                    hits[4 * i + 2 * r + 1] += (leader(&independent) == best) as u32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unique_leaders() {
        assert_eq!(leader(&[3, 1, 3]), 3);
        assert_eq!(leader(&[0, 0, 0]), 3);
        assert_eq!(leader(&[3, 3, 4]), 2);
    }

    #[test]
    fn one_cell_per_well() {
        let p = [0.05, 0.25, 0.70];
        let mass = [1.; 5];
        let sizes = [1, 1];
        let index = [0, 1, 1, 1, 1, 1];
        let mut out = [0u32; 4];
        let a = 1.75;
        unsafe { integrate(1, 3, 1, 1421, a, 500000, p.as_ptr(), mass.as_ptr(),
                           sizes.as_ptr(), index.as_ptr(), out.as_mut_ptr()); }
        let ip: f64 = p.iter().map(|v| v*v).sum();
        let sp = (1. + a*ip) / (1. + a);
        for chunk in out.chunks(2) {
            assert!((chunk[0] as f64 / 500000. - sp).abs() < 0.003);
            assert!((chunk[1] as f64 / 500000. - ip).abs() < 0.003);
        }
    }
}
