import { MAX_PARTICLES } from './webgpu.constants';

/**
 * Creates a reproducible initial particle field for the selected simulation mode.
 * Each particle occupies eight floats: xyz position, seed, xyz velocity, and lifetime.
 *
 * @param mode Simulation mode: 0 — nebula, 1 — vortex, 2 — orbit.
 * @returns Particle data ready to upload to the read-write storage buffer.
 */
export function createParticleData(mode: number): Float32Array<ArrayBuffer> {
  const data = new Float32Array(MAX_PARTICLES * 8);
  let seed = 84173;
  const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let index = 0; index < MAX_PARTICLES; index += 1) {
    const offset = index * 8;
    const angle = random() * Math.PI * 2;
    const radius = 1.65 + Math.pow(random(), 0.72) * 5.7;
    const sphereAngle = Math.acos(2 * random() - 1);
    const orbitMode = mode === 2;
    const x = Math.cos(angle) * radius;
    const y = orbitMode
      ? Math.cos(sphereAngle) * radius * 0.7
      : (random() - 0.5) * (0.65 + radius * 0.23);
    const z = Math.sin(angle) * radius;
    const velocity = 0.28 + random() * 0.34;

    data[offset] = x;
    data[offset + 1] = y;
    data[offset + 2] = z;
    data[offset + 3] = random();
    data[offset + 4] = -Math.sin(angle) * velocity;
    data[offset + 5] = (random() - 0.5) * 0.045;
    data[offset + 6] = Math.cos(angle) * velocity;
    data[offset + 7] = random();
  }

  return data;
}
