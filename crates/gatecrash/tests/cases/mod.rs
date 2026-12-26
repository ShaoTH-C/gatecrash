#![allow(dead_code)]

use gatecrash::qp::{Dims, Qp};
use gatecrash::types::Real;

pub struct Case {
    pub name: String,
    pub dims: Dims,
    pub unique: bool,
    pub objective: f64,
    pub qp: Qp,
    pub x: Vec<Real>,
    pub u: Vec<Real>,
}

struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        head
    }

    fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }

    fn f32s(&mut self, n: usize) -> Vec<Real> {
        self.take(4 * n).chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as Real).collect()
    }

    /// dense, or indices and values of the nonzeros
    fn array(&mut self, out: &mut [Real]) {
        let head = self.u32();
        let n = head >> 1;
        if head & 1 == 0 {
            out.copy_from_slice(&self.f32s(n));
            return;
        }
        let at: Vec<usize> = (0..n).map(|_| self.u32()).collect();
        out.fill(0.0);
        for (i, v) in at.into_iter().zip(self.f32s(n)) {
            out[i] = v;
        }
    }
}

pub fn read(bytes: &[u8]) -> Vec<Case> {
    let mut b = Bytes(bytes);
    (0..b.u32())
        .map(|_| {
            let len = b.u32();
            let name = String::from_utf8(b.take(len).to_vec()).unwrap();
            let dims = Dims { n: b.u32(), nx: b.u32(), nu: b.u32(), ng: b.u32() };
            let unique = b.u32() == 1;
            let objective = f64::from_le_bytes(b.take(8).try_into().unwrap());
            let mut qp = Qp::new(dims);
            for v in [
                &mut qp.a,
                &mut qp.b,
                &mut qp.c,
                &mut qp.qq,
                &mut qp.ss,
                &mut qp.rr,
                &mut qp.q,
                &mut qp.r,
                &mut qp.x0,
                &mut qp.lbu,
                &mut qp.ubu,
                &mut qp.cg,
                &mut qp.dg,
                &mut qp.lg,
                &mut qp.ug,
                &mut qp.soft1,
                &mut qp.soft2,
            ] {
                b.array(v);
            }
            let (mut x, mut u) = (vec![0.0; (dims.n + 1) * dims.nx], vec![0.0; dims.n * dims.nu]);
            b.array(&mut x);
            b.array(&mut u);
            Case { name, dims, unique, objective, qp, x, u }
        })
        .collect()
}
