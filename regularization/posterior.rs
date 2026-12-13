// Integrate a Beta(2,2) prior by summing over the number k of shared draws.
// d[k] is the posterior probability of k shared indicators so far.
// Each next indicator has a beta-binomial predictive probability.
fn beta_mean(rows: &[Pair], alpha: f64) -> f64 {
    let mut d = vec![0.0; rows.len()+1];
    d[0] = 1.;
    for (n,row) in rows.iter().enumerate() {
        let z = ratio(row, alpha);
        let (i,s) = ((-z.max(0.)).exp(), z.min(0.).exp());
        let mut total = 0.;
        for k in (0..=n+1).rev() {
            let from_i = d[k] * (n + 2 - k) as f64 * i;
            let from_s = if k == 0 {0.} else {d[k-1] * (k+1) as f64 * s};
            d[k] = from_i + from_s;
            total += d[k];
        }
        for a in &mut d[..=n+1] { *a /= total; }
    }
    let mean = d.iter().enumerate().map(|(k,v)| v*(k+2) as f64).sum::<f64>()
        / (rows.len()+4) as f64;
    assert!(mean > 0.0 && mean < 1.0);
    mean
}