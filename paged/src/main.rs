use std::{collections::VecDeque, env, fs, io, time::Instant};
const L: usize = 5;
const D: usize = 64;
const KV: usize = 32;
const V: usize = 512;
type Row = [f32; D];
type Entry = [[f32; KV]; 2];
type Slot = [Entry; L];
struct Pool {
    size: usize,
    slots: Vec<Slot>,
    free: Vec<usize>,
    peak: usize,
}
#[derive(Default)]
struct Sequence {
    pages: Vec<usize>,
    len: usize,
}
impl Pool {
    fn new(size: usize, count: usize) -> Self {
        Self {
            size,
            slots: vec![[[[0.; KV]; 2]; L]; size * count],
            free: (0..count).rev().collect(),
            peak: 0,
        }
    }
    fn append(&mut self, s: &mut Sequence) -> Option<usize> {
        if s.len % self.size == 0 {
            s.pages.push(self.free.pop()?);
            self.peak = self
                .peak
                .max(self.slots.len() - self.free.len() * self.size);
        }
        let i = self.index(s, s.len);
        s.len += 1;
        Some(i)
    }
    fn index(&self, s: &Sequence, t: usize) -> usize {
        s.pages[t / self.size] * self.size + t % self.size
    }
    fn release(&mut self, s: &mut Sequence) {
        self.free.append(&mut s.pages);
        s.len = 0;
    }
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn mul<const N: usize>(w: &[f32], x: &[f32]) -> [f32; N] {
    std::array::from_fn(|i| dot(&w[i * x.len()..][..x.len()], x))
}
fn norm(x: &Row, w: &[f32]) -> Row {
    let scale = 1. / (dot(x, x) / 64. + 1e-5).sqrt();
    std::array::from_fn(|i| x[i] * scale * w[i])
}
fn rotate(x: &mut [f32], pos: usize) {
    for (i, p) in x.chunks_exact_mut(2).enumerate() {
        let (sin, cos) = (pos as f32 / 10000f32.powf((i % 4) as f32 / 4.)).sin_cos();
        let a = p[0];
        p[0] = a * cos - p[1] * sin;
        p[1] = a * sin + p[1] * cos;
    }
}
fn attention(pool: &Pool, s: &Sequence, l: usize, q: Row) -> Row {
    let mut out = [0.; D];
    for (h, head) in out.chunks_exact_mut(8).enumerate() {
        let offset = h / 2 * 8;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.;
        for t in 0..s.len {
            let [k, v] = &pool.slots[pool.index(s, t)][l];
            let score = dot(&q[h * 8..][..8], &k[offset..][..8]) / 8f32.sqrt();
            let next = max.max(score);
            let old = (max - next).exp();
            let weight = (score - next).exp();
            sum = sum * old + weight;
            for i in 0..8 {
                head[i] = head[i] * old + weight * v[offset + i];
            }
            max = next;
        }
        for x in head {
            *x /= sum;
        }
    }
    out
}
struct Model(Vec<f32>);
impl Model {
    fn load(path: &str) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let header = [64u32, 172, 5, 8, 4, 512, 512].map(u32::to_le_bytes);
        if bytes.len() != 1056540 || !bytes.starts_with(header.as_flattened()) {
            return Err(io::Error::other("Expected llama2.c stories260K.bin"));
        }
        Ok(Self(
            bytes[28..]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
        ))
    }
    fn step(&self, p: &mut Pool, s: &mut Sequence, id: usize) -> Option<[f32; V]> {
        let pos = s.len;
        if pos >= 512 || id >= V {
            return None;
        }
        let slot = p.append(s)?;
        let (embedding, w) = self.0.split_at(V * D);
        let mut x: Row = embedding[id * D..][..D].try_into().unwrap();
        for l in 0..L {
            // Legacy llama2.c stores all layers of one projection together.
            let mut cursor = 0;
            let mut take = |width: usize| {
                let start = cursor + width * l;
                cursor += width * L;
                &w[start..start + width]
            };
            let a = norm(&x, take(D));
            let mut q: Row = mul(take(D * D), &a);
            let mut k: [f32; KV] = mul(take(KV * D), &a);
            let v = mul(take(KV * D), &a);
            rotate(&mut q, pos);
            rotate(&mut k, pos);
            p.slots[slot][l] = [k, v];
            let att = attention(p, s, l, q);
            let update: Row = mul(take(D * D), &att);
            for i in 0..D {
                x[i] += update[i];
            }
            let b = norm(&x, take(D));
            let mut hidden: [f32; 172] = mul(take(172 * D), &b);
            let down = take(D * 172);
            let gate: [f32; 172] = mul(take(172 * D), &b);
            for i in 0..172 {
                hidden[i] *= gate[i] / (1. + (-hidden[i]).exp());
            }
            let delta: Row = mul(down, &hidden);
            for i in 0..D {
                x[i] += delta[i];
            }
        }
        Some(mul(
            embedding,
            &norm(&x, &w[L * (2 * D + 2 * D * D + 2 * KV * D + 3 * 172 * D)..]),
        ))
    }
}
fn greedy(logits: [f32; V]) -> usize {
    (0..V)
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap()
}
fn run(model: &Model, page: usize, lengths: &[usize]) -> Vec<Vec<usize>> {
    let width = 4;
    let cap = *lengths.iter().max().unwrap();
    let mut pool = Pool::new(page, width * cap.div_ceil(page));
    let mut pending: VecDeque<_> = (0..lengths.len()).collect();
    let mut active = Vec::new();
    let mut output = vec![vec![]; lengths.len()];
    let mut first = Vec::new();
    let start = Instant::now();
    while !pending.is_empty() || !active.is_empty() {
        while active.len() < width {
            let Some(i) = pending.pop_front() else { break };
            active.push((i, Sequence::default()));
        }
        active.retain_mut(|(i, s)| {
            let tokens = &mut output[*i];
            let token = greedy(
                model
                    .step(&mut pool, s, *tokens.last().unwrap_or(&1))
                    .unwrap(),
            );
            if tokens.is_empty() {
                first.push(start.elapsed());
            }
            tokens.push(token);
            if tokens.len() == lengths[*i] {
                pool.release(s);
                false
            } else {
                true
            }
        });
    }
    let elapsed = start.elapsed();
    first.sort();
    println!(
        "page={page} tokens/s={:.1} p95_ttft_ms={:.2} peak_assigned_KiB={} reserved_KiB={}",
        lengths.iter().sum::<usize>() as f64 / elapsed.as_secs_f64(),
        first[(first.len() * 95).div_ceil(100) - 1].as_secs_f64() * 1000.,
        pool.peak * size_of::<Slot>() / 1024,
        pool.slots.len() * size_of::<Slot>() / 1024
    );
    output
}
fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 {
        return Err(io::Error::other(
            "usage: paged-inference MODEL.bin bench|TOKENIZER.bin",
        ));
    }
    let model = Model::load(&args[1])?;
    if args[2] == "bench" {
        let lengths = [8, 64, 16, 24, 32, 8, 48, 16].repeat(4);
        run(&model, 8, &[8]);
        for i in 0..5 {
            let (a, b) = if i % 2 == 0 { (64, 8) } else { (8, 64) };
            assert_eq!(run(&model, a, &lengths), run(&model, b, &lengths));
        }
    } else {
        use std::io::Read;
        let mut file = fs::File::open(&args[2])?;
        let mut buf = [0; 4];
        file.read_exact(&mut buf)?;
        let mut vocab = Vec::new();
        for _ in 0..V {
            file.read_exact(&mut buf)?;
            file.read_exact(&mut buf)?;
            let len = u32::from_le_bytes(buf);
            if len > 4096 {
                return Err(io::Error::other("invalid vocabulary"));
            }
            let mut piece = vec![0; len as usize];
            file.read_exact(&mut piece)?;
            vocab.push(String::from_utf8_lossy(&piece).into_owned());
        }
        let mut pool = Pool::new(8, 64);
        let mut seq = Sequence::default();
        let mut id = 1;
        for _ in 0..128 {
            id = greedy(model.step(&mut pool, &mut seq, id).unwrap());
            if id == 1 || id == 2 {
                break;
            }
            print!("{}", vocab[id]);
        }
        println!();
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exhaustion_and_reuse() {
        let mut p = Pool::new(1, 2);
        let (mut a, mut b) = (Sequence::default(), Sequence::default());
        assert_eq!(p.append(&mut a), Some(0));
        assert_eq!(p.append(&mut b), Some(1));
        assert_eq!(p.append(&mut b), None);
        assert_eq!(b.len, 1);
        p.release(&mut a);
        assert_eq!(p.append(&mut b), Some(0));
        assert_eq!(p.index(&b, 0), 1);
    }
    #[test]
    fn fragmented_logits() {
        let model = Model(
            (0..264128)
                .map(|i| ((i * 37 % 101) as f32 - 50.) / 300.)
                .collect(),
        );
        let (mut p, mut c) = (Pool::new(2, 5), Pool::new(8, 1));
        let (mut a, mut b, mut other) = (
            Sequence::default(),
            Sequence::default(),
            Sequence::default(),
        );
        for id in 1..=8 {
            if id == 2 {
                model.step(&mut p, &mut other, 42).unwrap();
            }
            if id == 4 {
                p.release(&mut other);
            }
            let x = model.step(&mut p, &mut a, id).unwrap();
            let y = model.step(&mut c, &mut b, id).unwrap();
            assert!(x.iter().zip(y).all(|(u, v)| (u - v).abs() < 1e-6));
        }
        assert_eq!(a.pages, [0, 2, 1, 3]);
    }
}
