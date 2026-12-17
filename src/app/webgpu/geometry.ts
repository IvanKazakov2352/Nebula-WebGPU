/** Interleaved vertex data and triangle indices for the central sphere. */
export interface SphereGeometry {
  /** Position, normal, and UV coordinates stored as eight floats per vertex. */
  vertices: Float32Array<ArrayBuffer>;
  /** Indices describing the sphere's triangle list. */
  indices: Uint32Array<ArrayBuffer>;
}

/**
 * Generates a UV sphere with a radius chosen to enclose the simulated core.
 *
 * @param segments Number of longitudinal subdivisions.
 * @param rings Number of latitudinal subdivisions.
 * @returns Interleaved sphere vertices and uint32 triangle indices.
 */
export function createSphere(segments: number, rings: number): SphereGeometry {
  const vertices: number[] = [];
  const indices: number[] = [];
  for (let ring = 0; ring <= rings; ring += 1) {
    const v = ring / rings;
    const phi = v * Math.PI;
    for (let segment = 0; segment <= segments; segment += 1) {
      const u = segment / segments;
      const theta = u * Math.PI * 2;
      const x = Math.sin(phi) * Math.cos(theta);
      const y = Math.cos(phi);
      const z = Math.sin(phi) * Math.sin(theta);
      vertices.push(x * 1.18, y * 1.18, z * 1.18, x, y, z, u, v);
    }
  }
  for (let ring = 0; ring < rings; ring += 1) {
    for (let segment = 0; segment < segments; segment += 1) {
      const a = ring * (segments + 1) + segment;
      const b = a + segments + 1;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  return { vertices: new Float32Array(vertices), indices: new Uint32Array(indices) };
}

/**
 * Creates three tilted orbit rings as a single line-list vertex buffer.
 *
 * @returns Packed xyz vertex positions; every pair forms one line segment.
 */
export function createRings(): Float32Array<ArrayBuffer> {
  const points: number[] = [];
  const segments = 192;
  for (let ring = 0; ring < 3; ring += 1) {
    const radius = 1.72 + ring * 0.46;
    const tilt = [0.92, -0.46, 1.36][ring];
    const rotation = [0.2, 0.85, -0.4][ring];
    for (let segment = 0; segment < segments; segment += 1) {
      for (let endpoint = 0; endpoint < 2; endpoint += 1) {
        const angle = (segment + endpoint) / segments * Math.PI * 2;
        const x = Math.cos(angle) * radius;
        const z = Math.sin(angle) * radius;
        const tiltedY = -z * Math.sin(tilt);
        const tiltedZ = z * Math.cos(tilt);
        points.push(
          x * Math.cos(rotation) + tiltedZ * Math.sin(rotation),
          tiltedY,
          -x * Math.sin(rotation) + tiltedZ * Math.cos(rotation),
        );
      }
    }
  }
  return new Float32Array(points);
}
