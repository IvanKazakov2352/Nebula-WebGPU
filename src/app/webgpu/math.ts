/**
 * Creates a right-handed perspective projection with WebGPU's zero-to-one depth range.
 *
 * @param fov Vertical field of view in radians.
 * @param aspect Viewport width divided by height.
 * @param near Distance to the near clipping plane.
 * @param far Distance to the far clipping plane.
 * @returns A column-major 4×4 projection matrix.
 */
export function perspective(
  fov: number,
  aspect: number,
  near: number,
  far: number,
): Float32Array<ArrayBuffer> {
  const output = new Float32Array(16);
  const f = 1 / Math.tan(fov / 2);
  output[0] = f / aspect;
  output[5] = f;
  output[10] = far / (near - far);
  output[11] = -1;
  output[14] = far * near / (near - far);
  return output;
}

/**
 * Builds a right-handed view matrix looking from an eye position toward a target.
 *
 * @param eye Camera position in world space.
 * @param target Point at which the camera is aimed.
 * @param up Approximate upward direction.
 * @returns A column-major 4×4 view matrix.
 */
export function lookAt(eye: number[], target: number[], up: number[]): Float32Array<ArrayBuffer> {
  const z = normalize([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]]);
  const x = normalize(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

/**
 * Creates a column-major rotation matrix around the world Y axis.
 *
 * @param angle Rotation angle in radians.
 * @returns A column-major 4×4 rotation matrix.
 */
export function rotationY(angle: number): Float32Array<ArrayBuffer> {
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  return new Float32Array([
    cosine, 0, -sine, 0,
    0, 1, 0, 0,
    sine, 0, cosine, 0,
    0, 0, 0, 1,
  ]);
}

/**
 * Multiplies two column-major 4×4 matrices.
 *
 * @param a Left-hand matrix.
 * @param b Right-hand matrix.
 * @returns The matrix product a × b.
 */
export function multiplyMatrices(
  a: Float32Array,
  b: Float32Array,
): Float32Array<ArrayBuffer> {
  const output = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      output[column * 4 + row] =
        a[row] * b[column * 4] +
        a[4 + row] * b[column * 4 + 1] +
        a[8 + row] * b[column * 4 + 2] +
        a[12 + row] * b[column * 4 + 3];
    }
  }
  return output;
}

/**
 * Computes the cross product of two three-dimensional vectors.
 *
 * @param a Left-hand vector.
 * @param b Right-hand vector.
 * @returns A vector perpendicular to both inputs.
 */
export function cross(a: number[], b: number[]): number[] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/**
 * Computes the dot product of two three-dimensional vectors.
 *
 * @param a First vector.
 * @param b Second vector.
 * @returns The scalar dot product.
 */
export function dot(a: number[], b: number[]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/**
 * Normalizes a three-dimensional vector, returning a unit vector for a zero-length input.
 *
 * @param value Vector to normalize.
 * @returns A new normalized vector.
 */
export function normalize(value: number[]): number[] {
  const length = Math.hypot(value[0], value[1], value[2]) || 1;
  return value.map((component) => component / length);
}
