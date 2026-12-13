// Integrate under a shared Dirichlet composition by predictive Polya sampling.
// The two blocks and the two hurdle arms use independent SplitMix64 streams.
use std::slice;
fn draw(z:&mut u64) -> f64 {
    *z = z.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *z;
    x = (x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    ((x^(x>>31))>>11) as f64 / 9007199254740992.
}
fn unique(v:&[u32]) -> usize {
    let mut top=0;
    let mut best=v.len();
    for (i,&x) in v.iter().enumerate(){
        if x>top { top=x; best=i; }
        else if x==top { best=v.len(); }
    }
    best
}
#[no_mangle]
pub unsafe extern "C" fn integrate(n:usize, k:usize, m:usize, seed:u64, alpha:f64,
  p:*const f64, pmf:*const f64, counts:*const u32, boundaries:*const u32, ans:*mut f64){
    let pp=slice::from_raw_parts(p,n*k);
    let mass=slice::from_raw_parts(pmf,n*5);
    let sizes=slice::from_raw_parts(counts,m*2);
    let ptr=slice::from_raw_parts(boundaries,6);
    let out=slice::from_raw_parts_mut(ans,2*n);
    let biggest=sizes.chunks(2).map(|c| c[0]+c[1]).max().unwrap();
    let mut path=vec![0usize;biggest as usize];
    let mut state=seed;
    for i in 0..n {
        let mut cdf=vec![0.;k];
        let mut sum=0.;
        for j in 0..k {
            sum+=pp[i*k+j]*alpha;
            cdf[j]=sum;
        }
        cdf[k-1]=f64::INFINITY;
        let mut a=vec![0u32;k];
        let mut b=a.clone();
        for r in 0..2 {
            let mut hits=0;
            for _ in 0..4096 {
                let u=draw(&mut state);
                let mut g=0;
                while g<4 && mass[i*5+g]<=u { g+=1; }
                let row=ptr[g] as usize + (draw(&mut state)*(ptr[g+1]-ptr[g]) as f64) as usize;
                let n1=sizes[row*2] as usize;
                let n2=sizes[row*2+1] as usize;
                a.fill(0);
                b.fill(0);
                for t in 0..n1+n2 {
                    let y=draw(&mut state)*(alpha+t as f64);
                    let j=if t>0 && y>=alpha { path[((y-alpha) as usize).min(t-1)] }
                          else { let mut j=0; while cdf[j]<=y { j+=1; } j };
                    path[t]=j;
                    if t<n1 { a[j]+=1; } else { b[j]+=1; }
                }
                let j=unique(&a);
                hits+=(j<k && unique(&b)==j) as u32;
            }
            out[2*i+r]=hits as f64/4096.;
        }
    }
}
