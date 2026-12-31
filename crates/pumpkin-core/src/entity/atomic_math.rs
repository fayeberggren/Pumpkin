//! Inline seqlock atomics for hot multi-word entity math values (`pos`, `velocity`, `bounding_box`),
//! plus bit-exact lazy impulse batching for stacked push-only entities.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence},
};

use pumpkin_util::math::{boundingbox::BoundingBox, vector3::Vector3};

/// Run-length encoded impulse batch shared by a cluster of co-located push-only entities.
/// Turns `O(M * N)` velocity updates from `M` blasts hitting `N` stacked entities into `O(M + N)`
/// while preserving bit-exact IEEE-754 repeated-addition semantics.
#[derive(Debug, Default)]
pub(crate) struct PendingImpulseBatch {
    total_steps: AtomicU32,
    sealed: AtomicBool,
    state: Mutex<PendingBatchState>,
}

#[derive(Debug, Default)]
struct PendingBatchState {
    runs: Vec<(Vector3<f64>, u32)>,
    total_steps: u32,
    /// Incremental exact prefix cache `(base_vel_bits, applied_step, result_vel)` for `start_step == 0`.
    cached_base: Option<([u64; 3], u32, Vector3<f64>)>,
}

#[derive(Debug)]
pub(crate) struct PendingImpulseSub {
    pub(crate) batch: Arc<PendingImpulseBatch>,
    pub(crate) start_step: u32,
}

#[inline]
fn apply_steps_range(
    mut v: Vector3<f64>,
    runs: &[(Vector3<f64>, u32)],
    from_step: u32,
    to_step: u32,
) -> Vector3<f64> {
    let mut cursor = 0u32;
    for &(kb, count) in runs {
        let run_end = cursor + count;
        if run_end <= from_step {
            cursor = run_end;
            continue;
        }
        if cursor >= to_step {
            break;
        }
        let lo = from_step.max(cursor);
        let hi = to_step.min(run_end);
        for _ in lo..hi {
            v.x += kb.x;
            v.y += kb.y;
            v.z += kb.z;
        }
        cursor = run_end;
    }
    v
}

impl PendingImpulseBatch {
    #[inline]
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[inline]
    pub(crate) fn total_steps(&self) -> u32 {
        self.total_steps.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn is_sealed(&self) -> bool {
        self.sealed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn seal(&self) {
        self.sealed.store(true, Ordering::Release);
    }

    /// Appends one knockback impulse in O(1), run-length merging identical consecutive impulses.
    #[inline]
    pub(crate) fn push_impulse(&self, kb: Vector3<f64>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let kb_bits = [kb.x.to_bits(), kb.y.to_bits(), kb.z.to_bits()];
        if let Some((last_kb, count)) = state.runs.last_mut()
            && [
                last_kb.x.to_bits(),
                last_kb.y.to_bits(),
                last_kb.z.to_bits(),
            ] == kb_bits
            && *count < u32::MAX
        {
            *count += 1;
        } else {
            state.runs.push((kb, 1));
        }
        state.total_steps = state.total_steps.saturating_add(1);
        let total = state.total_steps;
        self.total_steps.store(total, Ordering::Release);
    }

    /// Replays all impulses in `start_step..total_steps` onto `base_vel`, returning
    /// `Some((updated_vel, new_step))` when at least one step was applied.
    pub(crate) fn apply_pending(
        &self,
        base_vel: Vector3<f64>,
        start_step: u32,
    ) -> Option<(Vector3<f64>, u32)> {
        let cur = self.total_steps.load(Ordering::Acquire);
        if cur <= start_step {
            return None;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let total = state.total_steps;
        if total <= start_step {
            return None;
        }
        if start_step == 0 {
            let base_bits = [
                base_vel.x.to_bits(),
                base_vel.y.to_bits(),
                base_vel.z.to_bits(),
            ];
            if let Some((c_bits, c_step, c_vel)) = state.cached_base
                && c_bits == base_bits
                && c_step <= total
            {
                if c_step == total {
                    return Some((c_vel, total));
                }
                let updated = apply_steps_range(c_vel, &state.runs, c_step, total);
                state.cached_base = Some((base_bits, total, updated));
                return Some((updated, total));
            }
            let updated = apply_steps_range(base_vel, &state.runs, 0, total);
            state.cached_base = Some((base_bits, total, updated));
            return Some((updated, total));
        }
        let updated = apply_steps_range(base_vel, &state.runs, start_step, total);
        Some((updated, total))
    }
}

#[inline]
pub(crate) fn lock_seq(seq: &AtomicU64) -> u64 {
    let mut s = seq.load(Ordering::Relaxed) & !1;
    loop {
        match seq.compare_exchange_weak(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
        {
            Ok(_) => {
                fence(Ordering::Release);
                return s;
            }
            Err(cur) => {
                s = cur & !1;
                std::hint::spin_loop();
            }
        }
    }
}

#[derive(Debug)]
pub struct AtomicVec3 {
    seq: AtomicU64,
    coords: [AtomicU64; 3],
}

impl AtomicVec3 {
    #[must_use]
    pub const fn new(v: Vector3<f64>) -> Self {
        Self {
            seq: AtomicU64::new(0),
            coords: [
                AtomicU64::new(v.x.to_bits()),
                AtomicU64::new(v.y.to_bits()),
                AtomicU64::new(v.z.to_bits()),
            ],
        }
    }

    #[inline]
    #[must_use]
    pub fn load(&self) -> Vector3<f64> {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let x = f64::from_bits(self.coords[0].load(Ordering::Relaxed));
            let y = f64::from_bits(self.coords[1].load(Ordering::Relaxed));
            let z = f64::from_bits(self.coords[2].load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return Vector3::new(x, y, z);
            }
        }
    }

    #[inline]
    pub fn store(&self, v: Vector3<f64>) {
        let s = lock_seq(&self.seq);
        self.coords[0].store(v.x.to_bits(), Ordering::Relaxed);
        self.coords[1].store(v.y.to_bits(), Ordering::Relaxed);
        self.coords[2].store(v.z.to_bits(), Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    pub fn swap(&self, v: Vector3<f64>) -> Vector3<f64> {
        let s = lock_seq(&self.seq);
        let prev = Vector3::new(
            f64::from_bits(self.coords[0].load(Ordering::Relaxed)),
            f64::from_bits(self.coords[1].load(Ordering::Relaxed)),
            f64::from_bits(self.coords[2].load(Ordering::Relaxed)),
        );
        self.coords[0].store(v.x.to_bits(), Ordering::Relaxed);
        self.coords[1].store(v.y.to_bits(), Ordering::Relaxed);
        self.coords[2].store(v.z.to_bits(), Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
        prev
    }

    #[inline]
    pub fn fetch_add(&self, delta: Vector3<f64>) -> Vector3<f64> {
        let s = lock_seq(&self.seq);
        let x = f64::from_bits(self.coords[0].load(Ordering::Relaxed)) + delta.x;
        let y = f64::from_bits(self.coords[1].load(Ordering::Relaxed)) + delta.y;
        let z = f64::from_bits(self.coords[2].load(Ordering::Relaxed)) + delta.z;
        self.coords[0].store(x.to_bits(), Ordering::Relaxed);
        self.coords[1].store(y.to_bits(), Ordering::Relaxed);
        self.coords[2].store(z.to_bits(), Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
        Vector3::new(x, y, z)
    }
}

#[derive(Debug)]
pub struct AtomicBBox {
    seq: AtomicU64,
    coords: [AtomicU64; 6],
}

impl AtomicBBox {
    #[must_use]
    pub const fn new(b: BoundingBox) -> Self {
        Self {
            seq: AtomicU64::new(0),
            coords: [
                AtomicU64::new(b.min.x.to_bits()),
                AtomicU64::new(b.min.y.to_bits()),
                AtomicU64::new(b.min.z.to_bits()),
                AtomicU64::new(b.max.x.to_bits()),
                AtomicU64::new(b.max.y.to_bits()),
                AtomicU64::new(b.max.z.to_bits()),
            ],
        }
    }

    #[inline]
    #[must_use]
    pub fn load(&self) -> BoundingBox {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let c = std::array::from_fn::<_, 6, _>(|i| {
                f64::from_bits(self.coords[i].load(Ordering::Relaxed))
            });
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return BoundingBox::new(
                    Vector3::new(c[0], c[1], c[2]),
                    Vector3::new(c[3], c[4], c[5]),
                );
            }
        }
    }

    #[inline]
    pub fn store(&self, b: BoundingBox) {
        let s = lock_seq(&self.seq);
        let vals = [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z];
        for (slot, val) in self.coords.iter().zip(vals) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }
}
