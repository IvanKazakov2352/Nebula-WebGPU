/** WGSL compute pipeline that integrates particle motion in read-write storage memory. */
export const COMPUTE_SHADER = /* wgsl */ `
struct Particle {
  position: vec4f,
  velocity: vec4f,
};

struct Simulation {
  time: f32,
  deltaTime: f32,
  count: u32,
  gravity: f32,
  speed: f32,
  pointer: vec2f,
  mode: f32,
  pulse: f32,
};

@group(0) @binding(0) var<uniform> simulation: Simulation;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= simulation.count) { return; }

  var particle = particles[id.x];
  var position = particle.position.xyz;
  var velocity = particle.velocity.xyz;
  let dt = min(simulation.deltaTime, 0.033) * simulation.speed;
  let distance = max(length(position), 0.35);
  let radial = -position / distance;
  let tangent = normalize(cross(vec3f(0.0, 1.0, 0.0), position) + vec3f(0.0001));

  var acceleration = radial * simulation.gravity * 1.55 / (distance + 0.45);
  acceleration -= radial * max(0.0, 2.8 - distance) * 0.72;
  acceleration += tangent * (0.32 + simulation.mode * 0.16);
  acceleration += vec3f(
    sin(position.z * 1.7 + simulation.time * 0.42),
    sin(position.x * 1.3 - simulation.time * 0.31),
    sin(position.y * 1.5 + simulation.time * 0.24)
  ) * 0.075;

  if (simulation.mode < 0.5) {
    acceleration.y -= position.y * 0.14;
  } else if (simulation.mode < 1.5) {
    acceleration += tangent * 0.85;
    acceleration.y -= position.y * 0.32;
  } else {
    acceleration = radial * simulation.gravity * 2.8 / (distance * distance + 0.3);
    acceleration += tangent * 0.22;
  }

  let pointerWorld = vec3f(simulation.pointer.x * 5.0, simulation.pointer.y * 3.0, 0.0);
  let toPointer = pointerWorld - position;
  acceleration += normalize(toPointer + vec3f(0.001)) * simulation.pulse * 5.0 / (length(toPointer) + 0.5);

  velocity = (velocity + acceleration * dt) * pow(0.988, dt * 60.0);
  position += velocity * dt;

  if (distance < 1.18) {
    velocity += -radial * (1.18 - distance) * 2.0;
  }
  if (distance > 10.0) {
    velocity += radial * (distance - 10.0) * 0.8;
  }

  let seed = particle.position.w;
  var life = particle.velocity.w - dt * (0.012 + seed * 0.01);
  if (life <= 0.0 || distance > 12.0) {
    let randomA = fract(sin(f32(id.x) * 12.9898 + simulation.time * 0.173) * 43758.5453);
    let randomB = fract(sin(f32(id.x) * 4.1414 + simulation.time * 0.117) * 24634.6345);
    let angle = randomA * 6.283185;
    let radius = 4.6 + randomB * 2.8;
    position = vec3f(cos(angle) * radius, (randomA - 0.5) * 1.4, sin(angle) * radius);
    velocity = vec3f(-sin(angle), 0.0, cos(angle)) * (0.38 + randomB * 0.28);
    life = 0.65 + randomA * 0.35;
  }

  particle.position = vec4f(position, seed);
  particle.velocity = vec4f(velocity, life);
  particles[id.x] = particle;
}
`;

/** Shared WGSL declaration for camera, model, and per-frame uniform data. */
const FRAME_STRUCT = /* wgsl */ `
struct Frame {
  viewProjection: mat4x4f,
  model: mat4x4f,
  cameraRight: vec4f,
  cameraUp: vec4f,
  eye: vec4f,
  params: vec4f,
};
@group(0) @binding(0) var<uniform> frame: Frame;
`;

/** Shared WGSL function that maps particle energy and palette index to RGB color. */
const PALETTE_FUNCTION = /* wgsl */ `
fn palette(seed: f32, energy: f32, index: f32) -> vec3f {
  let t = fract(seed * 1.73 + energy * 0.11);
  if (index < 0.5) {
    return mix(vec3f(0.43, 0.24, 1.0), vec3f(0.28, 0.88, 1.0), smoothstep(0.12, 0.92, t));
  } else if (index < 1.5) {
    return mix(vec3f(0.08, 0.65, 0.85), vec3f(0.38, 1.0, 0.67), smoothstep(0.1, 0.9, t));
  }
  return mix(vec3f(1.0, 0.22, 0.12), vec3f(1.0, 0.78, 0.25), smoothstep(0.08, 0.9, t));
}
`;

/** WGSL pipeline that draws particles as instanced, additively blended billboards. */
export const PARTICLE_SHADER = /* wgsl */ `
${FRAME_STRUCT}
struct Particle { position: vec4f, velocity: vec4f };
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
${PALETTE_FUNCTION}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec3f,
  @location(2) seed: f32,
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0)
  );
  let particle = particles[instanceIndex];
  let corner = corners[vertexIndex];
  let size = frame.params.y * (0.016 + particle.position.w * 0.025);
  let world = particle.position.xyz +
    (frame.cameraRight.xyz * corner.x + frame.cameraUp.xyz * corner.y) * size;

  var output: VertexOutput;
  output.position = frame.viewProjection * vec4f(world, 1.0);
  output.uv = corner;
  output.color = palette(particle.position.w, length(particle.velocity.xyz), frame.params.z);
  output.seed = particle.position.w;
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let radius = length(input.uv);
  if (radius > 1.0) { discard; }
  let halo = pow(max(0.0, 1.0 - radius), 2.2);
  let core = exp(-radius * radius * 11.0);
  let alpha = halo * 0.22 + core * 0.42;
  let color = input.color * (0.72 + core * 1.45 + input.seed * 0.25);
  return vec4f(color, alpha);
}
`;

/** WGSL pipeline for the textured central sphere with diffuse and Fresnel lighting. */
export const CORE_SHADER = /* wgsl */ `
${FRAME_STRUCT}
@group(0) @binding(2) var coreTexture: texture_2d<f32>;
@group(0) @binding(3) var coreSampler: sampler;
${PALETTE_FUNCTION}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) worldPosition: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
};

@vertex
fn vertexMain(
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f
) -> VertexOutput {
  var output: VertexOutput;
  let world = frame.model * vec4f(position, 1.0);
  output.position = frame.viewProjection * world;
  output.worldPosition = world.xyz;
  output.normal = normalize((frame.model * vec4f(normal, 0.0)).xyz);
  output.uv = uv;
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let normal = normalize(input.normal);
  let viewDirection = normalize(frame.eye.xyz - input.worldPosition);
  let fresnel = pow(1.0 - max(dot(normal, viewDirection), 0.0), 2.7);
  let diffuse = max(dot(normal, normalize(vec3f(-0.5, 0.8, 0.65))), 0.0);
  let textureColor = textureSample(coreTexture, coreSampler, input.uv * vec2f(2.0, 1.0)).rgb;
  let tint = palette(0.64 + diffuse * 0.2, fresnel, frame.params.z);
  let bands = sin(input.uv.y * 45.0 + sin(input.uv.x * 18.0 + frame.params.x * 0.12) * 2.0) * 0.5 + 0.5;
  var color = vec3f(0.008, 0.009, 0.022);
  color += tint * diffuse * (0.035 + textureColor * 0.1);
  color += tint * fresnel * (0.42 + bands * 0.4);
  color += tint * pow(diffuse, 7.0) * 0.1;
  return vec4f(color, 1.0);
}
`;

/** WGSL pipeline for the three translucent orbit line rings. */
export const RING_SHADER = /* wgsl */ `
${FRAME_STRUCT}
@vertex
fn vertexMain(@location(0) position: vec3f) -> @builtin(position) vec4f {
  return frame.viewProjection * vec4f(position, 1.0);
}
@fragment
fn fragmentMain() -> @location(0) vec4f {
  return vec4f(0.48, 0.39, 1.0, 0.24);
}
`;

/** Fullscreen WGSL pipeline applying bloom, ACES tone mapping, gamma, and vignette. */
export const POST_SHADER = /* wgsl */ `
@group(0) @binding(0) var sceneTexture: texture_2d<f32>;
@group(0) @binding(1) var sceneSampler: sampler;
struct PostParams { bloom: f32, time: f32, resolution: vec2f };
@group(0) @binding(2) var<uniform> post: PostParams;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOutput {
  let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let position = positions[index];
  var output: VertexOutput;
  output.position = vec4f(position, 0.0, 1.0);
  output.uv = position * vec2f(0.5, -0.5) + vec2f(0.5);
  return output;
}

fn brightSample(uv: vec2f) -> vec3f {
  let color = textureSample(sceneTexture, sceneSampler, clamp(uv, vec2f(0.001), vec2f(0.999))).rgb;
  return max(color - vec3f(0.58), vec3f(0.0));
}

fn aces(color: vec3f) -> vec3f {
  return clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  var color = textureSample(sceneTexture, sceneSampler, input.uv).rgb;
  let pixel = vec2f(1.0) / post.resolution;
  var bloom = vec3f(0.0);
  for (var i = 0u; i < 8u; i += 1u) {
    let angle = f32(i) * 0.785398;
    let direction = vec2f(cos(angle), sin(angle)) * pixel;
    bloom += brightSample(input.uv + direction * 3.0) * 0.16;
    bloom += brightSample(input.uv + direction * 8.0) * 0.09;
    bloom += brightSample(input.uv + direction * 17.0) * 0.045;
  }
  color += bloom * post.bloom * 1.35;
  let centered = input.uv - vec2f(0.5);
  let vignette = 1.0 - dot(centered, centered) * 0.72;
  color = aces(color * 0.9) * vignette;
  color = pow(color, vec3f(1.0 / 2.2));
  return vec4f(color, 1.0);
}
`;
