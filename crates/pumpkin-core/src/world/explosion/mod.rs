use crate::block::blocks::beehive::BeehiveBlock;
use std::cell::Cell;
use std::sync::{Arc, LazyLock};

use pumpkin_data::{
    Block, BlockState, BlockStateId, attributes::Attributes, damage::DamageType,
    entity::EntityType, fluid::Fluid, item_stack::ItemStack, particle::Particle, sound::Sound, tag,
};
use pumpkin_protocol::java::client::play::CAddEntityMotion;
use pumpkin_util::math::{boundingbox::BoundingBox, position::BlockPos, vector3::Vector3};
use pumpkin_util::random::{RandomImpl, xoroshiro128::Xoroshiro};
use pumpkin_util::version::JavaMinecraftVersion;
use pumpkin_world::world::BlockAccessor;
use rand::RngExt;
use rustc_hash::FxHashSet;

use crate::{
    block::{
        ExplodeArgs, ExplosionRemoval, blocks::infested::InfestedBlock, finish_loot, roll_loot,
    },
    entity::{EntityBase, item::ItemEntity, projectile::is_redirectable, tnt::TNTEntity},
    world::loot::LootContextParameters,
};

use super::{BlockFlags, World};

mod block_cache;
mod damage_calculator;
mod level;
mod vectorised;

use block_cache::{
    CachedRayBlock, DEFAULT_RAY_COST, ExplosionChunks, SectionGuardView, WIND_CHARGE_RAY_COST,
    build_immune_tag_ray_cost, fast_floor_i32,
};
use damage_calculator::RayCostStrategy;
pub use damage_calculator::{
    DefaultExplosionDamageCalculator, ExplosionDamageCalculator, SimpleExplosionDamageCalculator,
};
use vectorised::{simd_floor_i32, vectorised};

pub(super) const RAY_STEP_DECAY: f32 = 0.225_000_01;

type StackedKb = (&'static EntityType, [u64; 3], [u64; 6], Vector3<f64>);

thread_local! {
    static EXPLOSION_RNG: Cell<Option<Xoroshiro>> = const { Cell::new(None) };
}

fn shuffle_with_rng<T>(rng: &mut Xoroshiro, slice: &mut [T]) {
    for i in (1..slice.len()).rev() {
        let j = rng.next_bounded_i32((i + 1) as i32) as usize;
        slice.swap(i, j);
    }
}

/// Precomputed 0.3-block step vectors for the 1352 rays on the 16x16x16 cube surface.
static RAY_STEPS: LazyLock<[Vector3<f64>; 1352]> = LazyLock::new(|| {
    let mut steps = [Vector3::new(0.0, 0.0, 0.0); 1352];
    let mut i = 0;
    for x in 0..16 {
        for y in 0..16 {
            for z in 0..16 {
                if x > 0 && x < 15 && y > 0 && y < 15 && z > 0 && z < 15 {
                    continue;
                }
                let dir_x = f64::from(x) / 7.5 - 1.0;
                let dir_y = f64::from(y) / 7.5 - 1.0;
                let dir_z = f64::from(z) / 7.5 - 1.0;
                let length = (dir_x * dir_x + dir_y * dir_y + dir_z * dir_z).sqrt();
                steps[i] = Vector3::new(
                    (dir_x / length) * 0.3,
                    (dir_y / length) * 0.3,
                    (dir_z / length) * 0.3,
                );
                i += 1;
            }
        }
    }
    steps
});

struct RayStepsSoa {
    x: [f64; 1352],
    y: [f64; 1352],
    z: [f64; 1352],
}

static RAY_STEPS_SOA: LazyLock<RayStepsSoa> = LazyLock::new(|| {
    let mut sx = [0.0f64; 1352];
    let mut sy = [0.0f64; 1352];
    let mut sz = [0.0f64; 1352];
    for (i, step) in RAY_STEPS.iter().enumerate() {
        sx[i] = step.x;
        sy[i] = step.y;
        sz[i] = step.z;
    }
    RayStepsSoa {
        x: sx,
        y: sy,
        z: sz,
    }
});

/// Precomputed per-8-ray-group `[min_step, max_step]` direction bounds for exact empty-cone pruning.
static RAY_GROUP_BOUNDS: LazyLock<[([f64; 3], [f64; 3]); 1352 / 8]> = LazyLock::new(|| {
    let soa = &*RAY_STEPS_SOA;
    let mut bounds = [([0.0; 3], [0.0; 3]); 1352 / 8];
    for (group, slot) in bounds.iter_mut().enumerate() {
        let base = group * 8;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for lane in 0..8 {
            let x = soa.x[base + lane];
            let y = soa.y[base + lane];
            let z = soa.z[base + lane];
            lo[0] = lo[0].min(x);
            lo[1] = lo[1].min(y);
            lo[2] = lo[2].min(z);
            hi[0] = hi[0].max(x);
            hi[1] = hi[1].max(y);
            hi[2] = hi[2].max(z);
        }
        *slot = (lo, hi);
    }
    bounds
});

vectorised! {
    /// 8-wide (`169 * 8 = 1352`) flat-grid ray march matching scalar IEEE-754 step math,
    /// with exact 169-cone empty-air pruning via `non_air_rows` / `non_air_y_mask`.
    fn ray_march_flat_8x(
        pos: Vector3<f64>,
        grid: (&[BlockStateId], &[u64], u64, [i32; 3], usize),
        center: (BlockPos, f32),
        added_bits: &mut [u64],
        cost_table: &[f32],
        ray_h: &[f32; 1352],
        positions: &mut Vec<BlockPos>,
    ) {
        let (states, non_air_rows, non_air_y_mask, [ox, oy, oz], side_usize) = grid;
        let (center_pos, center_cost) = center;
        let side_i32 = side_usize as i32;
        let center_idx = (((center_pos.0.y - oy) as usize * side_usize
            + (center_pos.0.z - oz) as usize)
            * side_usize)
            + (center_pos.0.x - ox) as usize;
        let mut center_added = false;

        let soa = &*RAY_STEPS_SOA;
        let group_bounds = &*RAY_GROUP_BOUNDS;
        let center_is_finite = center_cost.is_finite();
        let center_not_nan = !center_cost.is_nan();

        for (group, &(lo, hi)) in group_bounds.iter().enumerate() {
            let base = group * 8;
            // Exact 169-cone empty-air pruning when center is air: if the conservative reach AABB
            // of all 8 rays in this group contains zero non-air voxels, skip all 8 rays.
            if !center_not_nan {
                let mut max_h = 0.0f32;
                for lane in 0..8 {
                    let hl = ray_h[base + lane];
                    if hl > max_h {
                        max_h = hl;
                    }
                }
                if max_h <= RAY_STEP_DECAY {
                    continue;
                }
                let max_steps = (f64::from(max_h) / f64::from(RAY_STEP_DECAY)).ceil() + 1.0;
                let ly0 = (simd_floor_i32::<HW_FLOOR>(pos.y + (lo[1] * max_steps).min(0.0) - 1.0e-4)
                    - oy)
                    .clamp(0, side_i32 - 1) as usize;
                let ly1 = (simd_floor_i32::<HW_FLOOR>(pos.y + (hi[1] * max_steps).max(0.0) + 1.0e-4)
                    - oy)
                    .clamp(0, side_i32 - 1) as usize;
                let y_span = ly1 - ly0 + 1;
                let y_mask = if y_span >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << y_span) - 1) << ly0
                };
                let mut y_bits = non_air_y_mask & y_mask;
                if y_bits == 0 {
                    continue;
                }
                let lx0 = (simd_floor_i32::<HW_FLOOR>(pos.x + (lo[0] * max_steps).min(0.0) - 1.0e-4)
                    - ox)
                    .clamp(0, side_i32 - 1) as usize;
                let lx1 = (simd_floor_i32::<HW_FLOOR>(pos.x + (hi[0] * max_steps).max(0.0) + 1.0e-4)
                    - ox)
                    .clamp(0, side_i32 - 1) as usize;
                let lz0 = (simd_floor_i32::<HW_FLOOR>(pos.z + (lo[2] * max_steps).min(0.0) - 1.0e-4)
                    - oz)
                    .clamp(0, side_i32 - 1) as usize;
                let lz1 = (simd_floor_i32::<HW_FLOOR>(pos.z + (hi[2] * max_steps).max(0.0) + 1.0e-4)
                    - oz)
                    .clamp(0, side_i32 - 1) as usize;
                let x_span = lx1 - lx0 + 1;
                let x_mask = if x_span >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << x_span) - 1) << lx0
                };
                let mut any_non_air = false;
                'cone_scan: while y_bits != 0 {
                    let ly = y_bits.trailing_zeros() as usize;
                    y_bits &= y_bits - 1;
                    let y_off = ly * side_usize;
                    for lz in lz0..=lz1 {
                        if (non_air_rows[y_off + lz] & x_mask) != 0 {
                            any_non_air = true;
                            break 'cone_scan;
                        }
                    }
                }
                if !any_non_air {
                    continue;
                }
            }
            let sx = [
                soa.x[base],
                soa.x[base + 1],
                soa.x[base + 2],
                soa.x[base + 3],
                soa.x[base + 4],
                soa.x[base + 5],
                soa.x[base + 6],
                soa.x[base + 7],
            ];
            let sy = [
                soa.y[base],
                soa.y[base + 1],
                soa.y[base + 2],
                soa.y[base + 3],
                soa.y[base + 4],
                soa.y[base + 5],
                soa.y[base + 6],
                soa.y[base + 7],
            ];
            let sz = [
                soa.z[base],
                soa.z[base + 1],
                soa.z[base + 2],
                soa.z[base + 3],
                soa.z[base + 4],
                soa.z[base + 5],
                soa.z[base + 6],
                soa.z[base + 7],
            ];

            let mut h = [0.0f32; 8];
            let mut active = 0u8;
            for lane in 0..8 {
                let mut hl = ray_h[base + lane];
                if hl <= 0.0 {
                    continue;
                }
                if center_is_finite {
                    hl -= center_cost;
                }
                if center_not_nan && hl > 0.0 && !center_added {
                    center_added = true;
                    added_bits[center_idx >> 6] |= 1u64 << (center_idx & 63);
                    positions.push(center_pos);
                }
                hl -= RAY_STEP_DECAY;
                h[lane] = hl;
                if hl > 0.0 {
                    active |= 1u8 << lane;
                }
            }
            if active == 0 {
                continue;
            }

            let mut px = [0.0f64; 8];
            let mut py = [0.0f64; 8];
            let mut pz = [0.0f64; 8];
            for lane in 0..8 {
                px[lane] = pos.x + sx[lane];
                py[lane] = pos.y + sy[lane];
                pz[lane] = pos.z + sz[lane];
            }
            let mut last_idx = [center_idx; 8];
            let mut last_cost_sub = [if center_is_finite { center_cost } else { 0.0f32 }; 8];

            while active != 0 {
                let mut ix = [0usize; 8];
                let mut iy = [0usize; 8];
                let mut iz = [0usize; 8];
                let mut idx = [0usize; 8];
                let mut changed_mask = 0u8;
                for lane in 0..8 {
                    ix[lane] = (simd_floor_i32::<HW_FLOOR>(px[lane]) - ox) as usize;
                    iy[lane] = (simd_floor_i32::<HW_FLOOR>(py[lane]) - oy) as usize;
                    iz[lane] = (simd_floor_i32::<HW_FLOOR>(pz[lane]) - oz) as usize;
                    let cur = (iy[lane] * side_usize + iz[lane]) * side_usize + ix[lane];
                    idx[lane] = cur;
                    if cur != last_idx[lane] {
                        changed_mask |= 1u8 << lane;
                    }
                }

                // Lanes still in the same voxel reuse their cached step cost without memory loads.
                let same_mask = active & !changed_mask;
                for lane in 0..8 {
                    if (same_mask & (1u8 << lane)) != 0 {
                        h[lane] -= last_cost_sub[lane];
                    }
                }

                let mut bits = active & changed_mask;
                while bits != 0 {
                    let lane = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let cur_idx = idx[lane];
                    last_idx[lane] = cur_idx;
                    let st = states[cur_idx];
                    if st == BlockStateId::AIR {
                        last_cost_sub[lane] = 0.0;
                    } else {
                        let c = cost_table[usize::from(st.as_u16())];
                        if c.is_finite() {
                            last_cost_sub[lane] = c;
                            h[lane] -= c;
                        } else {
                            last_cost_sub[lane] = 0.0;
                        }
                        if !c.is_nan() && h[lane] > 0.0 {
                            let word = cur_idx >> 6;
                            let mask = 1u64 << (cur_idx & 63);
                            if (added_bits[word] & mask) == 0 {
                                added_bits[word] |= mask;
                                positions.push(BlockPos::new(
                                    ox + ix[lane] as i32,
                                    oy + iy[lane] as i32,
                                    oz + iz[lane] as i32,
                                ));
                            }
                        }
                    }
                }

                let mut next_active = 0u8;
                for lane in 0..8 {
                    px[lane] += sx[lane];
                    py[lane] += sy[lane];
                    pz[lane] += sz[lane];
                    h[lane] -= RAY_STEP_DECAY;
                    if h[lane] > 0.0 && (active & (1u8 << lane)) != 0 {
                        next_active |= 1u8 << lane;
                    }
                }
                active = next_active;
            }
        }
    }
}

/// Defines the type of explosion interaction with the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExplosionInteraction {
    None,
    Block,
    Mob,
    Tnt,
    Trigger,
}

/// Defines how an explosion interacts with blocks in the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockInteraction {
    /// Keeps blocks intact (no block damage, no drops).
    Keep,
    /// Destroys blocks and drops 100% of items without decay.
    Destroy,
    /// Destroys blocks and applies loot decay based on explosion radius.
    DestroyWithDecay,
    /// Triggers block effects without destroying them.
    TriggerBlock,
}

#[inline]
const fn bbox_to_bits(bbox: &BoundingBox) -> [u64; 6] {
    [
        bbox.min.x.to_bits(),
        bbox.min.y.to_bits(),
        bbox.min.z.to_bits(),
        bbox.max.x.to_bits(),
        bbox.max.y.to_bits(),
        bbox.max.z.to_bits(),
    ]
}

#[inline]
fn apply_push_only(entity_base: &dyn EntityBase, knockback: Vector3<f64>) {
    let entity = entity_base.get_entity();
    entity.velocity.add(knockback);
    if !entity
        .velocity_dirty
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        entity
            .velocity_dirty
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

fn is_wind_charge(entity_type: &EntityType) -> bool {
    entity_type == &EntityType::WIND_CHARGE || entity_type == &EntityType::BREEZE_WIND_CHARGE
}

pub struct Explosion<'a> {
    power: f32,
    pos: Vector3<f64>,
    block_interaction: BlockInteraction,
    damage_calculator: Option<Arc<dyn ExplosionDamageCalculator>>,
    preserve_rails: bool,
    source: Option<&'a dyn EntityBase>,
    /// The entity credited with the explosion when it isn't the source itself.
    indirect_source: Option<Arc<dyn EntityBase>>,
    source_is_indirect: bool,
    damage_type: Option<DamageType>,
    small_particle: Particle,
    large_particle: Particle,
    sound: Sound,
    from_wind_charge: bool,
}

impl<'a> Explosion<'a> {
    #[must_use]
    pub const fn new(power: f32, pos: Vector3<f64>, block_interaction: BlockInteraction) -> Self {
        Self {
            power,
            pos,
            block_interaction,
            damage_calculator: None,
            preserve_rails: false,
            source: None,
            indirect_source: None,
            source_is_indirect: false,
            damage_type: None,
            small_particle: Particle::Explosion,
            large_particle: Particle::ExplosionEmitter,
            sound: Sound::EntityGenericExplode,
            from_wind_charge: false,
        }
    }

    #[must_use]
    pub fn with_damage_calculator(
        mut self,
        calculator: Arc<dyn ExplosionDamageCalculator>,
    ) -> Self {
        self.damage_calculator = Some(calculator);
        self
    }

    #[must_use]
    pub const fn preserving_rails(mut self) -> Self {
        self.preserve_rails = true;
        self
    }

    /// Sets the entity that exploded and who gets the credit for it:
    /// primed TNT credits whoever lit it, a living entity itself and a projectile its living owner.
    #[must_use]
    pub fn with_source(mut self, source: &'a dyn EntityBase) -> Self {
        self.source = Some(source);
        self.source_is_indirect = source.get_living_entity().is_some();
        self.indirect_source = if self.source_is_indirect {
            None
        } else {
            Self::source_owner(source)
        };
        self
    }

    /// The living owner of primed TNT or a projectile, independent of damage credit.
    pub(crate) fn source_owner(source: &dyn EntityBase) -> Option<Arc<dyn EntityBase>> {
        let world = source.get_entity().world.load();
        let owner = source.cast_any().downcast_ref::<TNTEntity>().map_or_else(
            || {
                source
                    .get_projectile_owner()
                    .and_then(|owner| owner.get(&world))
            },
            |tnt| tnt.owner.get(&world),
        );
        owner.filter(|owner| owner.get_living_entity().is_some())
    }

    /// Credits the explosion to `cause` instead of the source's owner, for sources that pass their own damage source.
    #[must_use]
    pub fn with_indirect_source(mut self, cause: Option<Arc<dyn EntityBase>>) -> Self {
        self.source_is_indirect = false;
        self.indirect_source = cause;
        self
    }

    #[must_use]
    pub const fn with_damage_type(mut self, damage_type: DamageType) -> Self {
        self.damage_type = Some(damage_type);
        self
    }

    #[must_use]
    pub const fn center(&self) -> Vector3<f64> {
        self.pos
    }

    #[must_use]
    pub const fn power(&self) -> f32 {
        self.power
    }

    #[must_use]
    pub const fn source(&self) -> Option<&'a dyn EntityBase> {
        self.source
    }

    #[must_use]
    pub fn indirect_source(&self) -> Option<&dyn EntityBase> {
        if self.source_is_indirect {
            self.source
        } else {
            self.indirect_source.as_deref()
        }
    }

    /// Credited explosions with a source deal `player_explosion` damage, which changes the death message.
    #[must_use]
    pub fn damage_type(&self) -> DamageType {
        self.damage_type.unwrap_or(
            if self.source.is_some() && self.indirect_source().is_some() {
                DamageType::PLAYER_EXPLOSION
            } else {
                DamageType::EXPLOSION
            },
        )
    }

    #[must_use]
    pub const fn with_particles_and_sound(
        mut self,
        small_particle: Particle,
        large_particle: Particle,
        sound: Sound,
    ) -> Self {
        self.small_particle = small_particle;
        self.large_particle = large_particle;
        self.sound = sound;
        self
    }

    #[must_use]
    pub const fn from_wind_charge(mut self) -> Self {
        self.from_wind_charge = true;
        self
    }

    /// Mirrors `ServerExplosion.isSmall`.
    #[must_use]
    pub const fn is_small(&self) -> bool {
        self.power < 2.0 || matches!(self.block_interaction, BlockInteraction::Keep)
    }

    #[must_use]
    pub fn can_trigger_blocks(&self, world: &World) -> bool {
        self.block_interaction == BlockInteraction::TriggerBlock
            && (self.source.is_none_or(|source| {
                source.get_entity().entity_type != &EntityType::BREEZE_WIND_CHARGE
            }) || world.level_info.load().game_rules.mob_griefing)
    }

    #[must_use]
    pub const fn destroys_blocks(&self) -> bool {
        matches!(
            self.block_interaction,
            BlockInteraction::Destroy | BlockInteraction::DestroyWithDecay
        )
    }

    pub(crate) fn should_affect_blocklike_entities(&self, world: &World) -> bool {
        !self
            .source
            .is_some_and(|source| is_wind_charge(source.get_entity().entity_type))
            && (world.level_info.load().game_rules.mob_griefing || self.destroys_blocks())
    }

    #[must_use]
    pub const fn particle(&self) -> Particle {
        if self.is_small() {
            self.small_particle
        } else {
            self.large_particle
        }
    }

    #[must_use]
    pub const fn sound(&self) -> Sound {
        self.sound
    }

    fn protects_rail(
        &self,
        blocks: &(impl BlockAccessor + ?Sized),
        pos: &BlockPos,
        block: &Block,
    ) -> bool {
        self.preserve_rails && (Self::is_rail(block) || Self::is_rail(blocks.get_block(&pos.up())))
    }

    fn is_rail(block: &Block) -> bool {
        block.id == Block::RAIL.id
            || block.id == Block::POWERED_RAIL.id
            || block.id == Block::DETECTOR_RAIL.id
            || block.id == Block::ACTIVATOR_RAIL.id
    }

    /// Vanilla `calculateExplodedPositions`, shuffled like `interactWithBlocks`.
    fn get_blocks_to_destroy(
        &self,
        world: &World,
        blocks: &mut ExplosionChunks<'_>,
    ) -> Vec<BlockPos> {
        let mut rng = EXPLOSION_RNG
            .take()
            .unwrap_or_else(|| Xoroshiro::from_seed(rand::rng().random::<u64>()));
        // TODO: vanilla rolls from `level.random`; same odds, not seed-reproducible.
        let mut positions = self.exploded_positions_vec(world, blocks, || rng.next_f32());
        // TODO: vanilla shuffles with `level.random`, same odds, not seed-reproducible.
        shuffle_with_rng(&mut rng, &mut positions);
        EXPLOSION_RNG.set(Some(rng));
        positions
    }

    /// The ray march of `calculateExplodedPositions`; `ray_roll` gives each ray's random draw.
    /// Kept as a set-returning entry point for parity tests.
    #[cfg(test)]
    fn exploded_positions(
        &self,
        world: &World,
        blocks: &mut ExplosionChunks<'_>,
        ray_roll: impl FnMut() -> f32,
    ) -> FxHashSet<BlockPos> {
        self.exploded_positions_vec(world, blocks, ray_roll)
            .into_iter()
            .collect()
    }

    /// Resolves a static ray-cost table when this explosion's resistance and eligibility rules
    /// depend solely on `BlockStateId` (default explosions, wind charges, and simple calculators).
    fn static_ray_cost_table(&self) -> Option<std::borrow::Cow<'static, [f32]>> {
        if self.preserve_rails {
            return None;
        }
        if let Some(calc) = &self.damage_calculator {
            return match calc.ray_cost_strategy()? {
                RayCostStrategy::Default
                | RayCostStrategy::Simple {
                    explodes_blocks: true,
                    immune_blocks: None,
                } => Some(std::borrow::Cow::Borrowed(&*DEFAULT_RAY_COST)),
                RayCostStrategy::Simple {
                    explodes_blocks: false,
                    ..
                } => Some(std::borrow::Cow::Borrowed(&[])),
                RayCostStrategy::Simple {
                    explodes_blocks: true,
                    immune_blocks: Some(immune_tag),
                } => {
                    if immune_tag.name()
                        == tag::Block::MINECRAFT_BLOCKS_WIND_CHARGE_EXPLOSIONS.name()
                    {
                        Some(std::borrow::Cow::Borrowed(&*WIND_CHARGE_RAY_COST))
                    } else {
                        Some(std::borrow::Cow::Owned(
                            build_immune_tag_ray_cost(immune_tag).into_vec(),
                        ))
                    }
                }
            };
        }
        if self
            .source
            .is_some_and(EntityBase::has_custom_explosion_resistance)
        {
            return None;
        }
        Some(std::borrow::Cow::Borrowed(&*DEFAULT_RAY_COST))
    }

    /// The ray march of `calculateExplodedPositions`, returning unique affected block positions.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches fast static-cost and custom-calculator ray marches from one entry point"
    )]
    fn exploded_positions_vec(
        &self,
        world: &World,
        blocks: &mut ExplosionChunks<'_>,
        mut ray_roll: impl FnMut() -> f32,
    ) -> Vec<BlockPos> {
        if !self.power.is_finite() || self.power <= 0.0 || blocks.is_all_air() {
            return Vec::new();
        }
        let center_pos = BlockPos::new(
            fast_floor_i32(self.pos.x),
            fast_floor_i32(self.pos.y),
            fast_floor_i32(self.pos.z),
        );
        if !world.is_in_build_limit(center_pos) {
            return Vec::new();
        }

        if let Some(cost_table) = self.static_ray_cost_table() {
            if cost_table.is_empty() {
                return Vec::new();
            }
            let center_cost = cost_table[usize::from(blocks.state_id(&center_pos).as_u16())];
            if center_cost.is_finite() && self.power * 1.0f32.mul_add(0.6, 0.7) - center_cost <= 0.0
            {
                return Vec::new();
            }
            if let Some(positions) = self.exploded_positions_flat(
                world,
                blocks,
                center_pos,
                center_cost,
                &cost_table,
                &mut ray_roll,
            ) {
                return positions;
            }
            // High-power blasts outside `BlockCache::MAX_SIDE` march directly over held chunk sections.
            let mut ray_h = [0.0f32; 1352];
            for slot in &mut ray_h {
                *slot = self.power * ray_roll().mul_add(0.6, 0.7);
            }
            let view = SectionGuardView::acquire(blocks);
            return view.exploded_positions(
                self.pos,
                self.power,
                center_pos,
                center_cost,
                &cost_table,
                &RAY_STEPS,
                &ray_h,
            );
        }

        let default_calc = DefaultExplosionDamageCalculator;
        let calc: &dyn ExplosionDamageCalculator = match &self.damage_calculator {
            Some(c) => c.as_ref(),
            None => &default_calc,
        };
        blocks.next_ray_pass();

        // If the strongest possible ray (`rand == 1.0`) dies in the center block, all 1352 rays stop on step 0.
        let (center_cell, _) = blocks.ray_block(&center_pos, |b| {
            self.compute_ray_block(world, b, calc, center_pos)
        });
        if center_cell.cost.is_finite()
            && self.power * 1.0f32.mul_add(0.6, 0.7) - center_cell.cost <= 0.0
        {
            return Vec::new();
        }

        blocks.ensure_snapshot();

        let mut positions = Vec::new();
        // Fallback dedup set for blocks outside `BlockCache::MAX_SIDE`.
        let mut overflow: Option<FxHashSet<BlockPos>> = None;

        for step in RAY_STEPS.iter() {
            let mut pos_x = self.pos.x;
            let mut pos_y = self.pos.y;
            let mut pos_z = self.pos.z;

            let random_val = ray_roll();
            let mut h = self.power * random_val.mul_add(0.6, 0.7);
            let mut last_pos = BlockPos::new(i32::MIN, i32::MIN, i32::MIN);
            let mut last_cell = CachedRayBlock {
                cost: f32::NAN,
                protects_rail: false,
                added: false,
            };
            let mut last_cache_idx: Option<usize> = None;

            while h > 0.0 {
                let block_pos = BlockPos::new(
                    fast_floor_i32(pos_x),
                    fast_floor_i32(pos_y),
                    fast_floor_i32(pos_z),
                );

                if !world.is_in_build_limit(block_pos) {
                    break;
                }

                if block_pos != last_pos {
                    let (cached, cache_idx) = blocks.ray_block(&block_pos, |b| {
                        self.compute_ray_block(world, b, calc, block_pos)
                    });
                    last_pos = block_pos;
                    last_cell = cached;
                    last_cache_idx = cache_idx;
                }

                if !last_cell.cost.is_nan() {
                    if last_cell.cost.is_finite() {
                        h -= last_cell.cost;
                    }

                    if h > 0.0
                        && !last_cell.added
                        && !last_cell.protects_rail
                        && calc.should_block_explode(
                            self,
                            world,
                            &block_pos,
                            blocks.get_block(&block_pos),
                            h,
                        )
                    {
                        if let Some(idx) = last_cache_idx {
                            blocks.mark_ray_block_added(idx);
                            positions.push(block_pos);
                        } else if overflow
                            .get_or_insert_with(FxHashSet::default)
                            .insert(block_pos)
                        {
                            positions.push(block_pos);
                        }
                        last_cell.added = true;
                    }
                }

                pos_x += step.x;
                pos_y += step.y;
                pos_z += step.z;
                h -= RAY_STEP_DECAY;
            }
        }

        positions
    }

    /// Flat-grid ray march using a static cost table and `u64` dedup bitset.
    /// Returns `None` if rays could leave the cached cube or world build limits.
    fn exploded_positions_flat(
        &self,
        world: &World,
        blocks: &mut ExplosionChunks<'_>,
        center_pos: BlockPos,
        center_cost: f32,
        cost_table: &[f32],
        ray_roll: &mut impl FnMut() -> f32,
    ) -> Option<Vec<BlockPos>> {
        let grid = blocks.flat_voxel_grid()?;
        let [ox, oy, oz] = grid.origin;
        let side = grid.side;
        let side_usize = side as usize;
        let max_reach = (f64::from(self.power) * 1.3 / f64::from(RAY_STEP_DECAY) + 2.0) * 0.3;

        let min_x = fast_floor_i32(self.pos.x - max_reach);
        let max_x = fast_floor_i32(self.pos.x + max_reach);
        let min_y = fast_floor_i32(self.pos.y - max_reach);
        let max_y = fast_floor_i32(self.pos.y + max_reach);
        let min_z = fast_floor_i32(self.pos.z - max_reach);
        let max_z = fast_floor_i32(self.pos.z + max_reach);

        if min_y < world.get_bottom_y()
            || max_y > world.get_top_y()
            || min_x < ox
            || max_x >= ox + side
            || min_y < oy
            || max_y >= oy + side
            || min_z < oz
            || max_z >= oz + side
            || !World::is_valid_horizontally(BlockPos::new(min_x, 0, min_z))
            || !World::is_valid_horizontally(BlockPos::new(max_x, 0, max_z))
        {
            return None;
        }

        let states = grid.states;
        let non_air_rows = grid.non_air_rows;
        let non_air_y_mask = grid.non_air_y_mask;
        let added_bits = grid.added_bits;
        let mut ray_h = [0.0f32; 1352];
        for slot in &mut ray_h {
            *slot = self.power * ray_roll().mul_add(0.6, 0.7);
        }
        let mut positions = Vec::with_capacity(128);
        ray_march_flat_8x(
            self.pos,
            (
                states,
                non_air_rows,
                non_air_y_mask,
                [ox, oy, oz],
                side_usize,
            ),
            (center_pos, center_cost),
            added_bits,
            cost_table,
            &ray_h,
            &mut positions,
        );

        Some(positions)
    }

    /// Resolves block state, fluid resistance and rail protection once per block for a ray march.
    fn compute_ray_block(
        &self,
        world: &World,
        blocks: &ExplosionChunks<'_>,
        calc: &dyn ExplosionDamageCalculator,
        block_pos: BlockPos,
    ) -> CachedRayBlock {
        let state_id = blocks.state_id(&block_pos);
        let (block, state) = BlockState::from_id_with_block(state_id);
        let (_fluid, fluid_state) = Fluid::fluid_state_of(state_id);

        if state.is_air() && fluid_state.is_empty {
            return CachedRayBlock {
                cost: f32::NAN,
                protects_rail: false,
                added: false,
            };
        }

        let protects_rail = self.protects_rail(blocks, &block_pos, block);
        let resistance = if protects_rail {
            Some(0.0)
        } else {
            calc.get_block_explosion_resistance(self, world, &block_pos, block, &fluid_state)
        };

        // The exploding entity adjusts resistance
        // unless the explosion brought its own calculator.
        let resistance = match (self.source, &self.damage_calculator) {
            (Some(source), None) => {
                resistance.map(|r| source.get_block_explosion_resistance(block, r))
            }
            _ => resistance,
        };
        let cost = resistance.map_or(f32::NEG_INFINITY, |r| (r + 0.3) * 0.3);
        CachedRayBlock {
            cost,
            protects_rail,
            added: false,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles stacked push-only fast path and stateful entities in one registry-ordered pass"
    )]
    fn damage_entities(&self, world: &Arc<World>, blocks: &mut ExplosionChunks<'_>) {
        if self.power < 1.0e-5 {
            return;
        }

        let radius = self.power as f64 * 2.0;
        let radius_sq_reject = radius * radius * 1.000_000_1;
        let min_x = fast_floor_i32(self.pos.x - radius - 1.0);
        let max_x = fast_floor_i32(self.pos.x + radius + 1.0);
        let min_y = fast_floor_i32(self.pos.y - radius - 1.0);
        let max_y = fast_floor_i32(self.pos.y + radius + 1.0);
        let min_z = fast_floor_i32(self.pos.z - radius - 1.0);
        let max_z = fast_floor_i32(self.pos.z + radius + 1.0);

        let search_box = BoundingBox::new(
            Vector3::new(min_x as f64, min_y as f64, min_z as f64),
            Vector3::new(max_x as f64, max_y as f64, max_z as f64),
        );

        let (entities, players) =
            world.get_all_for_explosion(&search_box, self.pos, radius_sq_reject);
        let entities_empty = match &entities {
            crate::world::entities::ExplosionEntities::Flat(v) => v.is_empty(),
            crate::world::entities::ExplosionEntities::Clustered(c) => c.push_groups.is_empty(),
        };
        if entities_empty && players.is_empty() {
            return;
        }

        let is_default_calc = self.damage_calculator.is_none();
        let default_calc = DefaultExplosionDamageCalculator;
        let calc: &dyn ExplosionDamageCalculator = match &self.damage_calculator {
            Some(c) => c.as_ref(),
            None => &default_calc,
        };

        blocks.sync_with_world();
        blocks.prepare_exposure_cache();

        let mut last_exposure: Option<([u64; 6], f32)> = None;
        let mut last_stacked_kb: Option<StackedKb> = None;
        let mut observed_block_gen = world
            .block_change_gen
            .load(std::sync::atomic::Ordering::Acquire);
        let source_entity_id = self.source.map(|s| s.get_entity().entity_id);
        let check_teams = self.source.is_some()
            && world
                .scoreboard_has_teams
                .load(std::sync::atomic::Ordering::Relaxed);

        // Fast O(groups) path when all non-player entities are static push-only stacks:
        // computes exposure once per cluster and coalesces impulses into a bit-exact batch.
        if is_default_calc
            && let crate::world::entities::ExplosionEntities::Clustered(cluster) = &entities
        {
            let source_live_push_only = self
                .source
                .is_some_and(|s| !s.get_entity().is_removed() && s.is_explosion_push_only());
            let bounds_ok = world.entity_index.bounds_change_gen() == cluster.bounds_gen;
            for group in &cluster.push_groups {
                let dist_sq = group.pos.squared_distance_to_vec(&self.pos);
                if dist_sq > radius_sq_reject {
                    continue;
                }
                let distance = dist_sq.sqrt() / radius;
                if distance > 1.0 {
                    continue;
                }
                let exposure = self.resolve_entity_exposure(
                    &group.bbox,
                    group.bbox_bits,
                    blocks,
                    &mut last_exposure,
                ) as f64;
                let dir_pos = if group.entity_type == &EntityType::TNT {
                    group.pos
                } else {
                    group.eye_pos
                };
                let knockback = (dir_pos - self.pos).normalize() * ((1.0 - distance) * exposure);

                if bounds_ok
                    && !source_live_push_only
                    && group.members.len() >= 8
                    && !group.batch.is_sealed()
                {
                    if group
                        .batch_attached
                        .compare_exchange(
                            false,
                            true,
                            std::sync::atomic::Ordering::AcqRel,
                            std::sync::atomic::Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        for member in &group.members {
                            let entity = member.get_entity();
                            if entity.is_removed() || source_entity_id == Some(entity.entity_id) {
                                continue;
                            }
                            crate::world::entities::entity_islands::check_reached(entity.entity_id);
                            entity.velocity.attach_impulse_batch(group.batch.clone());
                            if !entity
                                .velocity_dirty
                                .load(std::sync::atomic::Ordering::Relaxed)
                            {
                                entity
                                    .velocity_dirty
                                    .store(true, std::sync::atomic::Ordering::Release);
                            }
                        }
                    } else if cfg!(debug_assertions) {
                        for member in &group.members {
                            let entity = member.get_entity();
                            if !entity.is_removed() && source_entity_id != Some(entity.entity_id) {
                                crate::world::entities::entity_islands::check_reached(
                                    entity.entity_id,
                                );
                            }
                        }
                    }
                    group.batch.push_impulse(knockback);
                } else {
                    for member in &group.members {
                        let entity = member.get_entity();
                        if entity.is_removed() || source_entity_id == Some(entity.entity_id) {
                            continue;
                        }
                        crate::world::entities::entity_islands::check_reached(entity.entity_id);
                        apply_push_only(member.as_ref(), knockback);
                    }
                }
            }

            for player in &players {
                let entity_base: &dyn EntityBase = player.as_ref();
                let entity = entity_base.get_entity();
                if entity.is_removed() || source_entity_id == Some(entity.entity_id) {
                    continue;
                }
                let pos = entity.pos.load();
                let dist_sq = pos.squared_distance_to_vec(&self.pos);
                if dist_sq > radius_sq_reject {
                    continue;
                }
                crate::world::entities::entity_islands::check_reached(entity.entity_id);
                if entity_base.ignore_explosion(self, world) || entity_base.is_spectator() {
                    continue;
                }
                let distance = dist_sq.sqrt() / radius;
                if distance > 1.0 {
                    continue;
                }
                let should_damage = calc.should_damage_entity(self, entity_base);
                let knockback_multiplier = calc.get_knockback_multiplier(entity_base) as f64;
                let exposure = if !should_damage && knockback_multiplier == 0.0 {
                    0.0
                } else {
                    let cur_block_gen = world
                        .block_change_gen
                        .load(std::sync::atomic::Ordering::Acquire);
                    if cur_block_gen != observed_block_gen {
                        observed_block_gen = cur_block_gen;
                        if blocks.sync_with_world() {
                            last_exposure = None;
                        }
                        blocks.prepare_exposure_cache();
                    }
                    let bbox = entity.bounding_box.load();
                    self.resolve_entity_exposure(
                        &bbox,
                        bbox_to_bits(&bbox),
                        blocks,
                        &mut last_exposure,
                    ) as f64
                };
                self.apply_stateful_entity(
                    entity_base,
                    pos,
                    distance,
                    exposure,
                    calc,
                    should_damage,
                    knockback_multiplier,
                    check_teams,
                );
            }
            return;
        }

        let flat_fallback: Vec<Arc<dyn EntityBase>>;
        let entity_slice: &[Arc<dyn EntityBase>] = match &entities {
            crate::world::entities::ExplosionEntities::Flat(v) => v.as_slice(),
            crate::world::entities::ExplosionEntities::Clustered(c) => {
                flat_fallback = c
                    .push_groups
                    .iter()
                    .flat_map(|g| g.members.iter().cloned())
                    .collect();
                &flat_fallback
            }
        };

        let player_refs = players.iter().map(|p| p.as_ref() as &dyn EntityBase);
        for entity_base in entity_slice.iter().map(Arc::as_ref).chain(player_refs) {
            let entity = entity_base.get_entity();
            if entity.is_removed() {
                continue;
            }
            if source_entity_id == Some(entity.entity_id) {
                continue;
            }

            // Passive push-only entities reuse knockback when consecutive entries share type, pos, and bbox.
            if is_default_calc
                && entity_base.is_explosion_push_only()
                && !entity.has_vehicle()
                && !entity.has_passengers()
            {
                let pos = entity.pos.load();
                let pos_bits = [pos.x.to_bits(), pos.y.to_bits(), pos.z.to_bits()];
                let cur_block_gen = world
                    .block_change_gen
                    .load(std::sync::atomic::Ordering::Acquire);
                if cur_block_gen == observed_block_gen
                    && let Some((prev_ty, prev_pos, prev_bbox, prev_kb)) = last_stacked_kb
                    && prev_ty == entity.entity_type
                    && prev_pos == pos_bits
                {
                    let bbox = entity.bounding_box.load();
                    if prev_bbox == bbox_to_bits(&bbox) {
                        crate::world::entities::entity_islands::check_reached(entity.entity_id);
                        apply_push_only(entity_base, prev_kb);
                        continue;
                    }
                }

                let dist_sq = pos.squared_distance_to_vec(&self.pos);
                if dist_sq > radius_sq_reject {
                    continue;
                }
                let distance = dist_sq.sqrt() / radius;
                if distance > 1.0 {
                    continue;
                }
                crate::world::entities::entity_islands::check_reached(entity.entity_id);
                if cur_block_gen != observed_block_gen {
                    observed_block_gen = cur_block_gen;
                    if blocks.sync_with_world() {
                        last_exposure = None;
                    }
                    blocks.prepare_exposure_cache();
                }
                let bbox = entity.bounding_box.load();
                let bbox_bits = bbox_to_bits(&bbox);
                let exposure =
                    self.resolve_entity_exposure(&bbox, bbox_bits, blocks, &mut last_exposure)
                        as f64;
                let dir_pos = if entity.entity_type == &EntityType::TNT {
                    pos
                } else {
                    entity.get_eye_pos()
                };
                let knockback = (dir_pos - self.pos).normalize() * ((1.0 - distance) * exposure);
                last_stacked_kb = Some((entity.entity_type, pos_bits, bbox_bits, knockback));
                apply_push_only(entity_base, knockback);
                continue;
            }

            let pos = entity.pos.load();
            let dist_sq = pos.squared_distance_to_vec(&self.pos);
            if dist_sq > radius_sq_reject {
                continue;
            }
            crate::world::entities::entity_islands::check_reached(entity.entity_id);

            if entity_base.ignore_explosion(self, world) || entity_base.is_spectator() {
                continue;
            }

            let distance = dist_sq.sqrt() / radius;
            if distance > 1.0 {
                continue;
            }

            let should_damage = calc.should_damage_entity(self, entity_base);
            let knockback_multiplier = calc.get_knockback_multiplier(entity_base) as f64;
            let exposure = if !should_damage && knockback_multiplier == 0.0 {
                0.0
            } else {
                let cur_block_gen = world
                    .block_change_gen
                    .load(std::sync::atomic::Ordering::Acquire);
                if cur_block_gen != observed_block_gen {
                    observed_block_gen = cur_block_gen;
                    if blocks.sync_with_world() {
                        last_exposure = None;
                    }
                    blocks.prepare_exposure_cache();
                }
                let bbox = entity.bounding_box.load();
                self.resolve_entity_exposure(&bbox, bbox_to_bits(&bbox), blocks, &mut last_exposure)
                    as f64
            };
            self.apply_stateful_entity(
                entity_base,
                pos,
                distance,
                exposure,
                calc,
                should_damage,
                knockback_multiplier,
                check_teams,
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "applies vanilla damage, knockback, and hit hooks with precomputed distance and exposure"
    )]
    fn apply_stateful_entity(
        &self,
        entity_base: &dyn EntityBase,
        pos: Vector3<f64>,
        distance: f64,
        exposure: f64,
        calc: &dyn ExplosionDamageCalculator,
        should_damage: bool,
        knockback_multiplier: f64,
        check_teams: bool,
    ) {
        let entity = entity_base.get_entity();
        // No exposure still deals the formula's flat 1 damage, like vanilla.
        if should_damage
            && (!check_teams
                || self
                    .source
                    .is_none_or(|source| source.do_teams_allow_damage(entity_base)))
            && !entity_base.is_explosion_push_only()
        {
            let damage = calc.get_entity_damage_amount(self, entity_base, exposure as f32);
            entity_base.damage_with_context(
                entity_base,
                damage,
                self.damage_type(),
                None,
                self.source,
                self.indirect_source(),
            );
        }

        let dir_pos = if entity.entity_type == &EntityType::TNT {
            pos
        } else {
            entity.get_eye_pos()
        };
        let direction = (dir_pos - self.pos).normalize();

        // Vanilla's `RangedAttribute` keeps this in 0..=1, Pumpkin's attribute values are unclamped.
        let knockback_resistance = entity_base.get_living_entity().map_or(0.0, |living| {
            living
                .get_attribute_value(&Attributes::EXPLOSION_KNOCKBACK_RESISTANCE)
                .clamp(0.0, 1.0)
        });
        let knockback_power =
            (1.0 - distance) * exposure * knockback_multiplier * (1.0 - knockback_resistance);
        let knockback = direction * knockback_power;
        // Vanilla `isPushedByExplosions`: passengers and creative flyers get no knockback.
        // Wind charges ignore the impulse but still participate in owner redirection.
        let pushed = entity_base.accepts_push_impulses()
            && !is_wind_charge(entity.entity_type)
            && !entity.has_vehicle()
            && !entity_base
                .get_player()
                .is_some_and(|player| player.is_creative() && player.is_flying());
        if pushed {
            let knockback = if entity_base.get_living_entity().is_some() {
                entity.fire_knockback_events(knockback_power, knockback, None)
            } else {
                Some(knockback)
            };
            if let Some(knockback) = knockback
                && entity_base.accepts_push_impulses()
            {
                Self::push(entity_base, knockback);
            }
        }

        self.on_explosion_hit(entity_base);
    }

    fn resolve_entity_exposure(
        &self,
        bbox: &BoundingBox,
        bbox_bits: [u64; 6],
        blocks: &mut ExplosionChunks<'_>,
        last_exposure: &mut Option<([u64; 6], f32)>,
    ) -> f32 {
        if let Some((prev_bits, prev_val)) = *last_exposure
            && prev_bits == bbox_bits
        {
            return prev_val;
        }
        let valid_box =
            bbox.max.x >= bbox.min.x && bbox.max.y >= bbox.min.y && bbox.max.z >= bbox.min.z;
        if valid_box && let Some(exact) = blocks.fast_exposure_oracle(&self.pos, bbox) {
            *last_exposure = Some((bbox_bits, exact));
            return exact;
        }
        let val = blocks.cached_exposure(&self.pos, bbox, bbox_bits, |blocks| {
            blocks.ensure_exposure_oracle();
            if valid_box && let Some(exact) = blocks.fast_exposure_oracle(&self.pos, bbox) {
                return exact;
            }
            blocks.calculate_exposure_flat(&self.pos, bbox)
        });
        *last_exposure = Some((bbox_bits, val));
        val
    }

    /// A player moves what it controls itself, so it gets the impulse to add instead.
    fn push(entity_base: &dyn EntityBase, knockback: Vector3<f64>) {
        let controller = entity_base.get_controlling_passenger();
        let controller = controller.as_deref().unwrap_or(entity_base);
        let entity = entity_base.get_entity();
        if let Some(player) = controller.get_player() {
            if player.client.java_version() >= JavaMinecraftVersion::V_26_4 {
                player.try_send_client_packet(&CAddEntityMotion::new(
                    entity.entity_id.into(),
                    knockback,
                ));
            } else {
                entity.add_velocity(knockback);
            }
        } else {
            // Vanilla `Entity.push(Vec3)` updates velocity and flags `velocity_dirty` so
            // `EntityTracker` sends one coalesced motion packet at end of tick instead of
            // flooding watchers on every overlapping blast.
            entity.velocity.add(knockback);
            entity
                .velocity_dirty
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// A redirectable projectile now belongs to whoever caused the explosion, and a player remembers the
    /// impulse for fall damage.
    fn on_explosion_hit(&self, entity_base: &dyn EntityBase) {
        if is_redirectable(entity_base.get_entity())
            && let Some(owner) = entity_base.get_projectile_owner()
        {
            owner.set_uuid(
                self.indirect_source()
                    .map(|cause| cause.get_entity().entity_uuid),
            );
        } else if let Some(player) = entity_base.get_player() {
            // Vanilla `ServerPlayer.onExplosionHit`: wind-charge explosions skip fall damage.
            player
                .living_entity
                .set_ignore_fall_damage_from_current_impulse(
                    self.from_wind_charge,
                    player.position(),
                );
        }
    }

    #[cfg(test)]
    fn calculate_exposure(
        explosion_pos: &Vector3<f64>,
        entity: &crate::entity::Entity,
        blocks: &(impl BlockAccessor + ?Sized),
    ) -> f32 {
        let bbox = entity.bounding_box.load();
        Self::calculate_exposure_with(explosion_pos, &bbox, |from, to| {
            pumpkin_world::clip::has_collider_hit(blocks, from, to)
        })
    }

    #[cfg(test)]
    fn calculate_exposure_with(
        explosion_pos: &Vector3<f64>,
        bbox: &BoundingBox,
        mut ray_blocked: impl FnMut(Vector3<f64>, Vector3<f64>) -> bool,
    ) -> f32 {
        let step_x = 1.0 / ((bbox.max.x - bbox.min.x) * 2.0 + 1.0);
        let step_y = 1.0 / ((bbox.max.y - bbox.min.y) * 2.0 + 1.0);
        let step_z = 1.0 / ((bbox.max.z - bbox.min.z) * 2.0 + 1.0);

        if step_x < 0.0 || step_y < 0.0 || step_z < 0.0 {
            return 0.0;
        }

        let offset_x = (1.0 - (1.0 / step_x).floor() * step_x) / 2.0;
        let offset_z = (1.0 - (1.0 / step_z).floor() * step_z) / 2.0;

        let mut visible_points = 0;
        let mut total_points = 0;

        let mut k = 0.0;
        while k <= 1.0 {
            let mut l = 0.0;
            while l <= 1.0 {
                let mut m = 0.0;
                while m <= 1.0 {
                    let n = bbox.min.x + (bbox.max.x - bbox.min.x) * k;
                    let o = bbox.min.y + (bbox.max.y - bbox.min.y) * l;
                    let p = bbox.min.z + (bbox.max.z - bbox.min.z) * m;

                    let vec3d = Vector3::new(n + offset_x, o, p + offset_z);

                    if !ray_blocked(vec3d, *explosion_pos) {
                        visible_points += 1;
                    }

                    total_points += 1;
                    m += step_z;
                }
                l += step_y;
            }
            k += step_x;
        }

        if total_points == 0 {
            return 0.0;
        }

        visible_points as f32 / total_points as f32
    }

    /// Vanilla `ServerExplosion.explode`: returns the count of affected positions, also for `Keep`.
    pub fn explode(&self, world: &Arc<World>) -> u32 {
        self.explode_inner(world).unwrap_or(0)
    }

    fn fire_entity_explode_event(
        &self,
        world: &Arc<World>,
        blocks: Vec<BlockPos>,
    ) -> Option<Vec<BlockPos>> {
        let Some(source) = self.source else {
            return Some(blocks);
        };
        let Some(server) = world.server.upgrade() else {
            return Some(blocks);
        };
        if !server
            .plugin_manager
            .has_handlers::<crate::plugin::api::events::entity::entity_explode::EntityExplodeEvent>(
        ) {
            return Some(blocks);
        }
        let yield_rate = if self.power > 0.0 {
            1.0 / self.power
        } else {
            1.0
        };
        let event = server.plugin_manager.fire_blocking(
            &server,
            crate::plugin::api::events::entity::entity_explode::EntityExplodeEvent::new(
                world.clone(),
                source.get_entity().entity_id,
                self.pos,
                yield_rate,
                blocks,
            ),
        );
        (!event.cancelled).then_some(event.affected_blocks)
    }

    fn fire_block_explode_event(
        &self,
        world: &Arc<World>,
        blocks: Vec<BlockPos>,
    ) -> Option<Vec<BlockPos>> {
        let Some(server) = world.server.upgrade() else {
            return Some(blocks);
        };
        if !server
            .plugin_manager
            .has_handlers::<crate::plugin::api::events::block::block_explode::BlockExplodeEvent>()
        {
            return Some(blocks);
        }
        let center_pos = BlockPos::floored(self.pos.x, self.pos.y, self.pos.z);
        let yield_rate = if self.power > 0.0 {
            1.0 / self.power
        } else {
            1.0
        };
        let event = server.plugin_manager.fire_blocking(
            &server,
            crate::plugin::api::events::block::block_explode::BlockExplodeEvent::new(
                world.clone(),
                center_pos,
                yield_rate,
                blocks,
            ),
        );
        (!event.cancelled).then_some(event.affected_blocks)
    }

    fn trigger_blocks(
        &self,
        world: &Arc<World>,
        blocks: &[BlockPos],
        chunks: &mut ExplosionChunks<'_>,
    ) {
        // Sync once on entry in case `damage_entities` mutated blocks (e.g. crystal chain or plugin).
        let mut check_rev = true;
        for pos in blocks {
            // Vanilla `interactWithBlocks` reads the live state; reuse `chunks` while no prior
            // block trigger modified any chunk revision.
            let block = if check_rev {
                check_rev = false;
                if chunks.sync_with_world() {
                    world.get_block(pos)
                } else {
                    chunks.get_block(pos)
                }
            } else {
                chunks.get_block(pos)
            };
            if let Some(pumpkin_block) = world.block_registry.get_pumpkin_block(block.id) {
                pumpkin_block.explode(ExplodeArgs {
                    world,
                    block,
                    position: pos,
                    explosion: self,
                });
                check_rev = true;
            }
        }
    }

    /// Runs the explosion, returning `None` if cancelled by a plugin explosion event.
    pub(crate) fn explode_inner(&self, world: &Arc<World>) -> Option<u32> {
        // Vanilla collects the positions before `hurtEntities`: a crystal set off by the damage
        // must not change which blocks this explosion breaks. `Keep` counts them too, for the packet.
        // Covers the rays (at most 1.74 × power long) and the entity search box (2 × power + 1).
        let mut chunks =
            ExplosionChunks::around(world, self.pos, f64::from(self.power) * 2.0 + 1.0);
        let candidate_blocks = self.get_blocks_to_destroy(world, &mut chunks);
        let blocks = if self.source.is_some() {
            self.fire_entity_explode_event(world, candidate_blocks)?
        } else {
            self.fire_block_explode_event(world, candidate_blocks)?
        };

        world.emit_game_event_with_context(
            pumpkin_data::game_event::GameEvent::Explode.name(),
            self.pos,
            &crate::world::game_event::GameEventContext::new(self.source, None),
        );
        self.damage_entities(world, &mut chunks);

        let count = match self.block_interaction {
            BlockInteraction::Keep => blocks.len() as u32,
            BlockInteraction::TriggerBlock => {
                self.trigger_blocks(world, &blocks, &mut chunks);
                blocks.len() as u32
            }
            BlockInteraction::Destroy | BlockInteraction::DestroyWithDecay => {
                drop(chunks);
                let decay_drops = self.block_interaction == BlockInteraction::DestroyWithDecay;
                let base_params = LootContextParameters {
                    explosion_radius: decay_drops.then_some(self.power),
                    world_time: world.level_info.load().day_time as u64,
                    is_raining: Some(world.is_raining()),
                    is_thundering: Some(world.is_thundering()),
                    // Vanilla `THIS_ENTITY` is the explosion's direct source.
                    this_entity: self.source,
                    ..Default::default()
                };
                let mut drops: Vec<(BlockPos, ItemStack)> = Vec::new();
                let has_players = !world.players.load().is_empty();

                for pos in &blocks {
                    // Vanilla reads the live state: updates from earlier blocks may have broken or replaced this one.
                    let (block, state) = world.get_block_and_state(pos);
                    if state.is_air() {
                        continue;
                    }
                    let pumpkin_block = world.block_registry.get_pumpkin_block(block.id);

                    // TODO vanilla `onExplosionHit`: blocks drop XP (`spawnAfterBreak`) when the indirect source is a player.
                    let drop_items =
                        pumpkin_block.is_none_or(|s| s.should_drop_items_on_explosion());
                    if drop_items
                        && !BeehiveBlock::evacuate_for_drop(world, pos, state.id, self.source, None)
                    {
                        continue;
                    }
                    let items = drop_items.then(|| {
                        let params = LootContextParameters {
                            block_state: Some(state),
                            // Vanilla `ORIGIN` is `Vec3.atCenterOf(pos)`.
                            position: Some(pos.to_centered_f64()),
                            ..base_params.clone()
                        };
                        roll_loot(world, block, &params)
                    });
                    let infested = block.id.host_by_infested().is_some();
                    let args = ExplodeArgs {
                        world,
                        block,
                        position: pos,
                        explosion: self,
                    };
                    let removal = pumpkin_block.map_or(ExplosionRemoval::Default, |behavior| {
                        behavior.remove_on_explosion(&args, state.id)
                    });
                    if matches!(removal, ExplosionRemoval::Skip) {
                        continue;
                    }
                    if infested
                        && world
                            .remove_block_before_loot(pos, state.id, BlockFlags::NOTIFY_ALL)
                            .is_none()
                    {
                        continue;
                    }
                    if let Some(items) = items {
                        for stack in finish_loot(world, block, pos, None, items) {
                            add_or_append_stack(&mut drops, stack, *pos);
                        }
                    }
                    if infested {
                        if drop_items {
                            InfestedBlock::spawn_after_break(world, pos, ItemStack::EMPTY);
                        }
                    } else if matches!(removal, ExplosionRemoval::Default) {
                        world.set_block_state(pos, BlockStateId::AIR, BlockFlags::NOTIFY_ALL);
                    }
                    if has_players {
                        world.close_container_screens_at(pos);
                    }

                    if let Some(pumpkin_block) = pumpkin_block {
                        pumpkin_block.explode(args);
                    }
                }
                for (pos, stack) in drops {
                    world.drop_stack(&pos, stack);
                }
                // TODO: fire
                blocks.len() as u32
            }
        };
        Some(count)
    }
}

/// Vanilla `ServerExplosion.addOrAppendStack`: explosion drops merge into piles of up to 16
/// before they spawn, each pile at the first block that dropped it.
fn add_or_append_stack(
    drops: &mut Vec<(BlockPos, ItemStack)>,
    mut stack: ItemStack,
    pos: BlockPos,
) {
    // Vanilla reads an empty stack as air: it never merges and spawns nothing.
    if stack.is_empty() {
        return;
    }
    for (_, pile) in drops.iter_mut() {
        if ItemEntity::are_mergeable(pile, &stack) {
            ItemEntity::merge(pile, &mut stack, 16);
        }
        if stack.is_empty() {
            return;
        }
    }
    drops.push((pos, stack));
}

#[cfg(test)]
mod tests;
