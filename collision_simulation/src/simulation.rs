use std::collections::HashMap;

use crate::core::Particle;
use crate::core::ParticleCollision;
use crate::core::Rectangle;
use crate::core::StaticCollision;
use crate::vector2::Vector2;
use crate::vector2::dot;

#[derive(Default)]
pub struct SimulationContext {
    pub parameters: HashMap<String, f64>,
    pub trails: HashMap<usize, Vec<Vector2>>,
}

#[derive(Default)]
pub struct Simulation {
    pub window_width: f32,
    pub window_height: f32,
    pub view: Rectangle,
    pub particles: Vec<Particle>,
    pub boundary: Rectangle,
    pub gravity: Vector2,
    pub restitution: f64,
    pub context: SimulationContext,
}

impl Simulation {
    pub fn update(&mut self, dt: f64) {
        // apply gravity and integrate positions
        for s in &mut self.particles {
            s.velocity += self.gravity * dt;
            s.position += s.velocity * dt;
        }

        // detect collisions
        let p_collisions = detect_particle_collissions(&self.particles);
        let s_collisions = detect_static_collissions(&self.particles, &self.boundary);

        // resolve collisions
        resolve_particle_collisions(&mut self.particles, &p_collisions, self.restitution);
        resolve_static_collisions(&mut self.particles, &s_collisions, self.restitution);

        // correct positions
        correct_particle_positions_static(&mut self.particles, s_collisions);
        correct_particle_positions(&mut self.particles, &p_collisions);

        let total_energy = calculate_total_energy(&self.particles, self.gravity, &self.boundary);
        // update info data
        self.context
            .parameters
            .entry("TotalEnergy".to_string())
            .and_modify(|val| *val = total_energy)
            .or_insert(total_energy);
        self.update_trails();
    }

    fn update_trails(&mut self) {
        for (index, trail) in &mut self.context.trails {
            let p = self.particles[*index];
            trail.push(p.position);
            if trail.len() > 500 {
                trail.remove(0);
            }
        }
    }
}

fn add_impulse(
    p1: &mut Particle,
    p2: &mut Particle,
    collision: &ParticleCollision,
    restitution: f64,
) {
    let n = collision.normal;
    let rel = collision.velocity1 - collision.velocity2;
    let vel_along = dot(rel, n);

    // If separating, don't apply impulse
    if vel_along < 0.0 {
        return;
    }

    let mi = p1.mass;
    let mj = p2.mass;
    let mu = (mi * mj) / (mi + mj);

    let impulse_magnitude = -(1.0 + restitution) * vel_along * mu;

    // Apply impulses
    p1.velocity += n * (impulse_magnitude / mi);
    p2.velocity -= n * (impulse_magnitude / mj);
}

fn detect_particle_collissions(particles: &Vec<Particle>) -> Vec<ParticleCollision> {
    let mut collisions = Vec::new();

    for i in 0..particles.len() {
        for j in i + 1..particles.len() {
            let p1 = particles[i];
            let p2 = particles[j];
            let n = p2.position - p1.position;
            let d = n.length();
            if d <= p1.radius + p2.radius {
                collisions.push(ParticleCollision {
                    i,
                    j,
                    normal: n.normalized(),
                    penetration: p1.radius + p2.radius - d,
                    velocity1: p1.velocity,
                    velocity2: p2.velocity,
                });
            }
        }
    }
    return collisions;
}

fn resolve_particle_collisions(
    particles: &mut [Particle],
    collisions: &[ParticleCollision],
    restitution: f64,
) {
    for coll in collisions {
        let (i, j) = (coll.i, coll.j);
        unsafe {
            let p1 = particles.get_unchecked_mut(i) as *mut Particle;
            let p2 = particles.get_unchecked_mut(j) as *mut Particle;
            add_impulse(&mut *p1, &mut *p2, coll, restitution);
        }
    }
}

fn detect_static_collissions(particles: &[Particle], boundary: &Rectangle) -> Vec<StaticCollision> {
    let mut collisions = Vec::new();

    for (index, p) in particles.iter().enumerate() {
        // top
        if p.position.y + p.radius > boundary.max.y {
            collisions.push(StaticCollision {
                index,
                normal: Vector2::new(0.0, -1.0),
                penetration: (p.position.y + p.radius) - boundary.max.y,
                velocity: p.velocity,
            });
        }

        // right
        if p.position.x + p.radius > boundary.max.x {
            collisions.push(StaticCollision {
                index,
                normal: Vector2::new(-1.0, 0.0),
                penetration: (p.position.x + p.radius) - boundary.max.x,
                velocity: p.velocity,
            });
        }

        // bottom
        if p.position.y - p.radius < boundary.min.y {
            let normal = Vector2::new(0.0, 1.0);
            collisions.push(StaticCollision {
                index,
                normal,
                penetration: boundary.min.y - (p.position.y - p.radius),
                velocity: p.velocity,
            });
        }

        // left
        if p.position.x - p.radius < boundary.min.x {
            collisions.push(StaticCollision {
                index,
                normal: Vector2::new(1.0, 0.0),
                penetration: boundary.min.x - (p.position.x - p.radius),
                velocity: p.velocity,
            });
        }
    }
    return collisions;
}

fn resolve_static_collisions(
    particles: &mut [Particle],
    collisions: &[StaticCollision],
    restitution: f64,
) {
    for c in collisions {
        let p = &mut particles[c.index];
        let vel_normal = dot(p.velocity, c.normal);

        // Only reflect if moving into the wall
        if vel_normal < 0.0 {
            p.velocity -= c.normal * vel_normal * (1.0 + restitution);
        }
    }
}

fn correct_particle_positions(particles: &mut [Particle], collisions: &[ParticleCollision]) {
    for coll in collisions {
        let (i, j) = if coll.i < coll.j {
            (coll.i, coll.j)
        } else {
            (coll.j, coll.i)
        };
        let (left, right) = particles.split_at_mut(j);
        let p1 = &mut left[i];
        let p2 = &mut right[0];

        let normal = coll.normal;
        let penetration = coll.penetration;

        if penetration <= 0.0 {
            continue;
        }

        // Separate particles based on their masses
        let total_inv_mass = 1.0 / p1.mass + 1.0 / p2.mass;
        let separation = normal * penetration;

        p1.position -= separation * (1.0 / p1.mass) / total_inv_mass;
        p2.position += separation * (1.0 / p2.mass) / total_inv_mass;
    }
}

fn correct_particle_positions_static(
    particles: &mut [Particle],
    s_collisions: Vec<StaticCollision>,
) {
    for c in &s_collisions {
        let p = &mut particles[c.index];
        p.position += c.normal * c.penetration;
    }
}

fn calculate_total_energy(particles: &[Particle], gravity: Vector2, boundary: &Rectangle) -> f64 {
    let kinetic = particles.iter().map(|p| 0.5 * p.mass * p.velocity.length_squared()).sum::<f64>();
    let potential = particles.iter().map(|p| p.mass * (-gravity.y) * (p.position.y - boundary.min.y)).sum::<f64>();
    kinetic + potential
}
