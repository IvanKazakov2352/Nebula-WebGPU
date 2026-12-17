import {
  COMPUTE_SHADER,
  CORE_SHADER,
  PARTICLE_SHADER,
  POST_SHADER,
  RING_SHADER,
} from './shaders';
import { createCoreTexture } from './webgpu/core-texture';
import { readGpuDeviceInfo } from './webgpu/device-info';
import { createRings, createSphere } from './webgpu/geometry';
import { createBuffer } from './webgpu/gpu-buffer';
import { estimateSceneMemoryMb } from './webgpu/gpu-memory';
import { lookAt, multiplyMatrices, perspective, rotationY, cross, normalize } from './webgpu/math';
import { createParticleData } from './webgpu/particles';
import { HDR_FORMAT, MAX_PARTICLES, SAMPLE_COUNT } from './webgpu/webgpu.constants';
import { GpuDeviceInfo, RenderStats, SimulationSettings } from './webgpu/webgpu.types';

/** Coordinates WebGPU resources, simulation passes, camera interaction, and runtime metrics. */
export class NebulaRenderer {
  private device!: GPUDevice;
  private context!: GPUCanvasContext;
  private format!: GPUTextureFormat;
  private settings!: SimulationSettings;
  private particleBuffer!: GPUBuffer;
  private simulationBuffer!: GPUBuffer;
  private frameBuffer!: GPUBuffer;
  private postBuffer!: GPUBuffer;
  private sphereVertexBuffer!: GPUBuffer;
  private sphereIndexBuffer!: GPUBuffer;
  private indirectBuffer!: GPUBuffer;
  private ringVertexBuffer!: GPUBuffer;
  private coreTexture!: GPUTexture;
  private msaaTexture?: GPUTexture;
  private sceneTexture?: GPUTexture;
  private depthTexture?: GPUTexture;
  private sceneBindGroup!: GPUBindGroup;
  private computeBindGroup!: GPUBindGroup;
  private postBindGroup?: GPUBindGroup;
  private computePipeline!: GPUComputePipeline;
  private particlePipeline!: GPURenderPipeline;
  private corePipeline!: GPURenderPipeline;
  private ringPipeline!: GPURenderPipeline;
  private postPipeline!: GPURenderPipeline;
  private sphereBundle!: GPURenderBundle;
  private ringVertexCount = 0;
  private resizeObserver?: ResizeObserver;
  private querySet?: GPUQuerySet;
  private queryResolveBuffer?: GPUBuffer;
  private queryReadBuffer?: GPUBuffer;
  private timestampSupported = false;
  private staticMemoryBytes = 0;
  private pendingQueryRead = false;
  private running = false;
  private frameHandle = 0;
  private lastFrame = 0;
  private lastStats = 0;
  private frames = 0;
  private elapsed = 0;
  private computeGpuMs = 0;
  private renderGpuMs = 0;
  private yaw = 0.58;
  private pitch = 0.27;
  private distance = 10.8;
  private pulse = 0;
  private pointerX = 0;
  private pointerY = 0;
  private readonly simulationData = new Float32Array(10);
  private readonly simulationIntegers = new Uint32Array(this.simulationData.buffer);
  private readonly frameData = new Float32Array(48);
  private readonly postData = new Float32Array(4);

  /**
   * Creates a renderer without acquiring GPU resources; initialization is asynchronous.
   *
   * @param canvas Canvas element configured as the WebGPU swapchain.
   * @param onStats Callback invoked with rendering and memory measurements.
   * @param onError Callback invoked when the logical device is lost.
   */
  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly onStats: (stats: RenderStats) => void,
    private readonly onError: (message: string) => void,
  ) {}

  /**
   * Acquires a WebGPU device, creates all scene resources, and starts the frame loop.
   *
   * @param settings Initial simulation and rendering parameters.
   * @returns Adapter metadata and enabled device capabilities.
   * @throws When WebGPU is unavailable, adapter creation fails, or validation fails.
   */
  async initialize(settings: SimulationSettings): Promise<GpuDeviceInfo> {
    if (!navigator.gpu) {
      throw new Error('Этот браузер пока не поддерживает WebGPU. Откройте демо в актуальном Chrome или Edge.');
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('Не удалось получить GPU-адаптер. Проверьте, включено ли аппаратное ускорение.');
    }

    const requiredFeatures: GPUFeatureName[] = [];
    this.timestampSupported = adapter.features.has('timestamp-query');
    if (this.timestampSupported) {
      requiredFeatures.push('timestamp-query');
    }

    this.device = await adapter.requestDevice({ requiredFeatures, label: 'Nebula GPU device' });
    this.settings = { ...settings };
    this.context = this.canvas.getContext('webgpu') as GPUCanvasContext;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'opaque',
    });

    this.device.onuncapturederror = (event) => console.error('WebGPU:', event.error.message);
    void this.device.lost.then((info) => {
      if (info.reason !== 'destroyed') {
        this.running = false;
        this.onError(`Соединение с GPU потеряно: ${info.message}`);
      }
    });

    this.device.pushErrorScope('validation');
    this.createBuffers();
    const coreTexture = createCoreTexture(this.device);
    this.coreTexture = coreTexture.texture;
    this.staticMemoryBytes += coreTexture.byteLength;
    await this.createPipelines();
    this.resize();
    const validationError = await this.device.popErrorScope();
    if (validationError) {
      throw new Error(validationError.message);
    }

    this.setupTimestampQueries();
    this.emitStats(0);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.canvas);
    this.running = true;
    this.lastFrame = performance.now();
    this.lastStats = this.lastFrame;
    this.frameHandle = requestAnimationFrame(this.frame);

    return readGpuDeviceInfo(adapter, this.device, this.timestampSupported);
  }

  /** Applies a new immutable settings snapshot on the next rendered frame. */
  updateSettings(settings: SimulationSettings): void {
    this.settings = { ...settings };
  }

  /** Rebuilds the deterministic particle field and clears an active pointer impulse. */
  resetParticles(): void {
    if (!this.device) return;
    const data = createParticleData(this.settings.mode);
    this.device.queue.writeBuffer(this.particleBuffer, 0, data);
    this.pulse = 0;
  }

  /**
   * Rotates the camera in response to a pointer drag.
   *
   * @param deltaX Horizontal pointer movement in CSS pixels.
   * @param deltaY Vertical pointer movement in CSS pixels.
   */
  orbit(deltaX: number, deltaY: number): void {
    this.yaw -= deltaX * 0.005;
    this.pitch = Math.max(-1.05, Math.min(1.05, this.pitch + deltaY * 0.005));
  }

  /**
   * Moves the camera closer to or farther from the scene within safe limits.
   *
   * @param delta Mouse-wheel delta; positive values move the camera away.
   */
  zoom(delta: number): void {
    this.distance = Math.max(6.4, Math.min(17, this.distance + delta * 0.008));
  }

  /**
   * Applies a short-lived attraction impulse at a normalized canvas position.
   *
   * @param x Horizontal coordinate in the range -1…1.
   * @param y Vertical coordinate in the range -1…1.
   */
  pulseAt(x: number, y: number): void {
    this.pointerX = x;
    this.pointerY = y;
    this.pulse = 1;
  }

  /** Restores the initial camera yaw, pitch, and distance. */
  resetCamera(): void {
    this.yaw = 0.58;
    this.pitch = 0.27;
    this.distance = 10.8;
  }

  /** Stops animation, disconnects observers, and releases owned GPU resources. */
  destroy(): void {
    this.running = false;
    cancelAnimationFrame(this.frameHandle);
    this.resizeObserver?.disconnect();
    this.msaaTexture?.destroy();
    this.sceneTexture?.destroy();
    this.depthTexture?.destroy();
    this.device?.destroy();
  }

  /** Allocates persistent storage, uniform, geometry, and indirect-draw buffers. */
  private createBuffers(): void {
    const device = this.device;
    this.particleBuffer = device.createBuffer({
      label: 'Particle storage buffer',
      size: MAX_PARTICLES * 8 * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.simulationBuffer = device.createBuffer({
      label: 'Simulation uniforms',
      size: this.simulationData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.frameBuffer = device.createBuffer({
      label: 'Camera and frame uniforms',
      size: this.frameData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.postBuffer = device.createBuffer({
      label: 'Post-processing uniforms',
      size: this.postData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.resetParticles();

    const sphere = createSphere(64, 36);
    this.sphereVertexBuffer = createBuffer(device, sphere.vertices, GPUBufferUsage.VERTEX);
    this.sphereIndexBuffer = createBuffer(device, sphere.indices, GPUBufferUsage.INDEX);
    this.indirectBuffer = createBuffer(
      device,
      new Uint32Array([sphere.indices.length, 1, 0, 0, 0]),
      GPUBufferUsage.INDIRECT,
    );

    const rings = createRings();
    this.ringVertexCount = rings.length / 3;
    this.ringVertexBuffer = createBuffer(device, rings, GPUBufferUsage.VERTEX);
    this.staticMemoryBytes =
      this.particleBuffer.size +
      this.simulationBuffer.size +
      this.frameBuffer.size +
      this.postBuffer.size +
      this.sphereVertexBuffer.size +
      this.sphereIndexBuffer.size +
      this.indirectBuffer.size +
      this.ringVertexBuffer.size;
  }

  /**
   * Compiles compute/render pipelines, creates bind groups, and records the core render bundle.
   *
   * @returns A promise resolved after asynchronous pipeline compilation finishes.
   */
  private async createPipelines(): Promise<void> {
    const device = this.device;
    const sceneLayout = device.createBindGroupLayout({
      label: 'Scene bind group layout',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'read-only-storage' },
        },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout] });
    const sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });

    this.sceneBindGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: this.frameBuffer } },
        { binding: 1, resource: { buffer: this.particleBuffer } },
        { binding: 2, resource: this.coreTexture.createView() },
        { binding: 3, resource: sampler },
      ],
    });

    this.computePipeline = await device.createComputePipelineAsync({
      label: 'Particle simulation compute pipeline',
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ label: 'Compute WGSL', code: COMPUTE_SHADER }),
        entryPoint: 'main',
      },
    });
    this.computeBindGroup = device.createBindGroup({
      layout: this.computePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simulationBuffer } },
        { binding: 1, resource: { buffer: this.particleBuffer } },
      ],
    });

    const particleModule = device.createShaderModule({ label: 'Particles WGSL', code: PARTICLE_SHADER });
    this.particlePipeline = await device.createRenderPipelineAsync({
      label: 'Instanced particle pipeline',
      layout: pipelineLayout,
      vertex: { module: particleModule, entryPoint: 'vertexMain' },
      fragment: {
        module: particleModule,
        entryPoint: 'fragmentMain',
        targets: [{
          format: HDR_FORMAT,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
      multisample: { count: SAMPLE_COUNT },
    });

    const coreModule = device.createShaderModule({ label: 'Core WGSL', code: CORE_SHADER });
    this.corePipeline = await device.createRenderPipelineAsync({
      label: 'Textured core pipeline',
      layout: pipelineLayout,
      vertex: {
        module: coreModule,
        entryPoint: 'vertexMain',
        buffers: [{
          arrayStride: 8 * 4,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 3 * 4, format: 'float32x3' },
            { shaderLocation: 2, offset: 6 * 4, format: 'float32x2' },
          ],
        }],
      },
      fragment: { module: coreModule, entryPoint: 'fragmentMain', targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: SAMPLE_COUNT },
    });

    const ringModule = device.createShaderModule({ label: 'Orbit rings WGSL', code: RING_SHADER });
    this.ringPipeline = await device.createRenderPipelineAsync({
      label: 'Orbit lines pipeline',
      layout: pipelineLayout,
      vertex: {
        module: ringModule,
        entryPoint: 'vertexMain',
        buffers: [{
          arrayStride: 3 * 4,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        }],
      },
      fragment: {
        module: ringModule,
        entryPoint: 'fragmentMain',
        targets: [{
          format: HDR_FORMAT,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
      multisample: { count: SAMPLE_COUNT },
    });

    const postModule = device.createShaderModule({ label: 'Post-processing WGSL', code: POST_SHADER });
    this.postPipeline = await device.createRenderPipelineAsync({
      label: 'HDR post-processing pipeline',
      layout: 'auto',
      vertex: { module: postModule, entryPoint: 'vertexMain' },
      fragment: { module: postModule, entryPoint: 'fragmentMain', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });

    const bundleEncoder = device.createRenderBundleEncoder({
      label: 'Core indirect draw render bundle',
      colorFormats: [HDR_FORMAT],
      depthStencilFormat: 'depth24plus',
      sampleCount: SAMPLE_COUNT,
    });
    bundleEncoder.setPipeline(this.corePipeline);
    bundleEncoder.setBindGroup(0, this.sceneBindGroup);
    bundleEncoder.setVertexBuffer(0, this.sphereVertexBuffer);
    bundleEncoder.setIndexBuffer(this.sphereIndexBuffer, 'uint32');
    bundleEncoder.drawIndexedIndirect(this.indirectBuffer, 0);
    this.sphereBundle = bundleEncoder.finish();
  }

  /** Recreates resolution-dependent HDR/depth targets and the post-processing bind group. */
  private resize(): void {
    if (!this.device || !this.postPipeline) return;
    const bounds = this.canvas.getBoundingClientRect();
    if (bounds.width < 1 || bounds.height < 1) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 1.75);
    const width = Math.max(1, Math.floor(bounds.width * ratio));
    const height = Math.max(1, Math.floor(bounds.height * ratio));
    if (this.canvas.width === width && this.canvas.height === height && this.postBindGroup) return;

    this.canvas.width = width;
    this.canvas.height = height;
    this.msaaTexture?.destroy();
    this.sceneTexture?.destroy();
    this.depthTexture?.destroy();

    this.msaaTexture = this.device.createTexture({
      label: '4x MSAA HDR target',
      size: [width, height],
      sampleCount: SAMPLE_COUNT,
      format: HDR_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.sceneTexture = this.device.createTexture({
      label: 'Resolved HDR scene texture',
      size: [width, height],
      format: HDR_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.depthTexture = this.device.createTexture({
      label: 'Multisampled depth texture',
      size: [width, height],
      sampleCount: SAMPLE_COUNT,
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.postBindGroup = this.device.createBindGroup({
      layout: this.postPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sceneTexture.createView() },
        {
          binding: 1,
          resource: this.device.createSampler({ magFilter: 'linear', minFilter: 'linear' }),
        },
        { binding: 2, resource: { buffer: this.postBuffer } },
      ],
    });
  }

  /** Creates query and readback resources when GPU timestamps are supported. */
  private setupTimestampQueries(): void {
    if (!this.timestampSupported) return;
    this.querySet = this.device.createQuerySet({ type: 'timestamp', count: 4 });
    this.queryResolveBuffer = this.device.createBuffer({
      size: 4 * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.queryReadBuffer = this.device.createBuffer({
      size: 4 * 8,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.staticMemoryBytes += this.queryResolveBuffer.size + this.queryReadBuffer.size;
  }

  /**
   * Records and submits one animation frame, then schedules the next browser frame.
   *
   * @param now High-resolution timestamp supplied by requestAnimationFrame.
   */
  private readonly frame = (now: number): void => {
    if (!this.running) return;
    const realDelta = Math.min((now - this.lastFrame) / 1000, 0.05);
    this.lastFrame = now;
    if (!this.settings.paused) {
      this.elapsed += realDelta * this.settings.speed;
      if (this.settings.autoRotate) this.yaw += realDelta * 0.055;
    }
    this.pulse *= Math.pow(0.035, realDelta);

    this.updateUniforms(realDelta);
    const encoder = this.device.createCommandEncoder({ label: 'Nebula frame encoder' });
    const timestampWritesAvailable = this.timestampSupported && this.querySet;

    if (!this.settings.paused) {
      const computeDescriptor: GPUComputePassDescriptor = { label: 'Particle compute pass' };
      if (timestampWritesAvailable) {
        computeDescriptor.timestampWrites = {
          querySet: this.querySet!,
          beginningOfPassWriteIndex: 0,
          endOfPassWriteIndex: 1,
        };
      }
      const compute = encoder.beginComputePass(computeDescriptor);
      compute.setPipeline(this.computePipeline);
      compute.setBindGroup(0, this.computeBindGroup);
      compute.dispatchWorkgroups(Math.ceil(this.settings.count / 64));
      compute.end();
    }

    if (this.msaaTexture && this.sceneTexture && this.depthTexture) {
      const renderDescriptor: GPURenderPassDescriptor = {
        label: 'HDR multisampled scene pass',
        colorAttachments: [{
          view: this.msaaTexture.createView(),
          resolveTarget: this.sceneTexture.createView(),
          clearValue: { r: 0.0025, g: 0.003, b: 0.009, a: 1 },
          loadOp: 'clear',
          storeOp: 'discard',
        }],
        depthStencilAttachment: {
          view: this.depthTexture.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
        },
      };
      if (timestampWritesAvailable) {
        renderDescriptor.timestampWrites = {
          querySet: this.querySet!,
          beginningOfPassWriteIndex: 2,
          endOfPassWriteIndex: 3,
        };
      }
      const scene = encoder.beginRenderPass(renderDescriptor);
      scene.executeBundles([this.sphereBundle]);
      scene.setBindGroup(0, this.sceneBindGroup);
      scene.setPipeline(this.ringPipeline);
      scene.setVertexBuffer(0, this.ringVertexBuffer);
      scene.draw(this.ringVertexCount);
      scene.setPipeline(this.particlePipeline);
      scene.draw(6, this.settings.count);
      scene.end();
    }

    const swapchain = encoder.beginRenderPass({
      label: 'Post-processing pass',
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    if (this.postBindGroup) {
      swapchain.setPipeline(this.postPipeline);
      swapchain.setBindGroup(0, this.postBindGroup);
      swapchain.draw(3);
    }
    swapchain.end();

    const shouldReadTimestamps = timestampWritesAvailable && !this.pendingQueryRead;
    if (shouldReadTimestamps) {
      encoder.resolveQuerySet(this.querySet!, 0, 4, this.queryResolveBuffer!, 0);
      encoder.copyBufferToBuffer(this.queryResolveBuffer!, 0, this.queryReadBuffer!, 0, 32);
      this.pendingQueryRead = true;
    }
    this.device.queue.submit([encoder.finish()]);
    if (shouldReadTimestamps) void this.readTimestamps();

    this.frames += 1;
    if (now - this.lastStats >= 500) {
      const fps = Math.round(this.frames * 1000 / (now - this.lastStats));
      this.emitStats(fps);
      this.frames = 0;
      this.lastStats = now;
    }
    this.frameHandle = requestAnimationFrame(this.frame);
  };

  /**
   * Publishes a complete metrics snapshot to the Angular component.
   *
   * @param fps Measured frame rate, or zero for the initial snapshot.
   */
  private emitStats(fps: number): void {
    this.onStats({
      fps,
      computeMs: this.timestampSupported ? this.computeGpuMs : null,
      renderMs: this.timestampSupported ? this.renderGpuMs : null,
      bufferMb: MAX_PARTICLES * 32 / 1048576,
      estimatedMemoryMb: estimateSceneMemoryMb(
        this.staticMemoryBytes,
        this.canvas.width,
        this.canvas.height,
      ),
      timestampSupported: this.timestampSupported,
    });
  }

  /**
   * Packs simulation, camera, model, and post-processing data into uniform buffers.
   *
   * @param delta Elapsed time since the previous frame in seconds.
   */
  private updateUniforms(delta: number): void {
    this.simulationData[0] = this.elapsed;
    this.simulationData[1] = this.settings.paused ? 0 : delta;
    this.simulationIntegers[2] = this.settings.count;
    this.simulationData[3] = this.settings.gravity;
    this.simulationData[4] = this.settings.speed;
    this.simulationData[6] = this.pointerX;
    this.simulationData[7] = this.pointerY;
    this.simulationData[8] = this.settings.mode;
    this.simulationData[9] = this.pulse;
    this.device.queue.writeBuffer(this.simulationBuffer, 0, this.simulationData);

    const eye = [
      Math.sin(this.yaw) * Math.cos(this.pitch) * this.distance,
      Math.sin(this.pitch) * this.distance,
      Math.cos(this.yaw) * Math.cos(this.pitch) * this.distance,
    ];
    const view = lookAt(eye, [0, 0, 0], [0, 1, 0]);
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const projection = perspective(Math.PI / 3.4, aspect, 0.1, 80);
    const viewProjection = multiplyMatrices(projection, view);
    const forward = normalize([-eye[0], -eye[1], -eye[2]]);
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = normalize(cross(right, forward));

    this.frameData.set(viewProjection, 0);
    this.frameData.set(rotationY(this.elapsed * 0.11), 16);
    this.frameData.set([...right, 0], 32);
    this.frameData.set([...up, 0], 36);
    this.frameData.set([...eye, 1], 40);
    this.frameData.set([this.elapsed, this.settings.size, this.settings.palette, 0], 44);
    this.device.queue.writeBuffer(this.frameBuffer, 0, this.frameData);

    this.postData.set([
      this.settings.bloom ? 1 : 0,
      this.elapsed,
      this.canvas.width,
      this.canvas.height,
    ]);
    this.device.queue.writeBuffer(this.postBuffer, 0, this.postData);
  }

  /**
   * Maps resolved GPU timestamps asynchronously and converts them to milliseconds.
   * Overlapping readbacks are prevented by pendingQueryRead.
   */
  private async readTimestamps(): Promise<void> {
    const buffer = this.queryReadBuffer;
    if (!buffer) return;
    try {
      await buffer.mapAsync(GPUMapMode.READ);
      const values = new BigUint64Array(buffer.getMappedRange());
      this.computeGpuMs = Number(values[1] - values[0]) / 1_000_000;
      this.renderGpuMs = Number(values[3] - values[2]) / 1_000_000;
    } catch (error) {
      console.warn('GPU timestamp readback:', error);
    } finally {
      if (buffer.mapState === 'mapped') buffer.unmap();
      this.pendingQueryRead = false;
    }
  }
}
