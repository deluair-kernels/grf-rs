use grf_core::model::products;
use std::{env, fs, hint::black_box, time::Instant};

fn main() {
    let args: Vec<_> = env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let width: usize = args[2].parse().unwrap();
    let bytes = fs::read(&args[3]).unwrap();
    let (points, indices) = bytes.split_at(n * 16);
    let pairs: Vec<_> = points
        .as_chunks::<16>()
        .0
        .iter()
        .map(|b| {
            [
                f64::from_ne_bytes(b[..8].try_into().unwrap()),
                f64::from_ne_bytes(b[8..].try_into().unwrap()),
            ]
        })
        .collect();
    let rows: Vec<_> = indices
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_ne_bytes(*b) as usize)
        .collect();
    assert_eq!(rows.len() % width, 0);
    let mut out = vec![0.; rows.len() / width];
    for rep in 0..12 {
        let start = Instant::now();
        for (o, leaf) in out.iter_mut().zip(black_box(&rows).chunks_exact(width)) {
            let [a, b] = products(&pairs, leaf);
            *o = a / b;
        }
        black_box(&out);
        let ns = start.elapsed().as_nanos();
        if rep >= 3 {
            println!("{} {}", ns, out.iter().sum::<f64>())
        }
    }
    fs::write(
        &args[4],
        out.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
}
