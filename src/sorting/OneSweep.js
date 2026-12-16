/**
 * OneSweep - WebGPU Implementation
 * Based on Thomas Smith's GPUSorting library
 */
import shader16 from '../shaders/onesweep/OneSweep16.wgsl?raw';
import shader32 from '../shaders/onesweep/OneSweep32.wgsl?raw';
import shader64 from '../shaders/onesweep/OneSweep64.wgsl?raw';
import subgroupProbeShader from '../shaders/utils/SubgroupSizeDetect.wgsl?raw';
import { addSubgroupSizeControl } from '../utils.js';

export class OneSweep {
  static SORT_PASSES = 4;
  static BLOCK_DIM = 256;
  static RADIX = 256;
  static RADIX_LOG = 8;
  static KEYS_PER_THREAD = 15;
  static PART_SIZE = OneSweep.BLOCK_DIM * OneSweep.KEYS_PER_THREAD;
  static REDUCE_BLOCK_DIM = 128;
  static REDUCE_KEYS_PER_THREAD = 30;
  static REDUCE_PART_SIZE = OneSweep.REDUCE_BLOCK_DIM * OneSweep.REDUCE_KEYS_PER_THREAD;
  static STATUS_ERROR_COUNT = 3; // Keep in sync with STATUS_ERR_* constants in the shader
  static STATUS_LENGTH = OneSweep.STATUS_ERROR_COUNT;

  constructor(device, maxKeys, { subgroupSizes = [] } = {}) {
    this.device = device;
    this.maxKeys = maxKeys;
    this.pipelines = null;
    this.pipelineVariants = new Map();
    this.buffers = null;
    this.bindGroupLayout = null;
    this.timingSupported = device.features.has('timestamp-query');
    this.subgroupSize = 0;
    this.shaderVariantLabel = '';
    this.subgroupSizes = subgroupSizes;

    // instance defaults (may be overridden in init)
    this.blockDim = OneSweep.BLOCK_DIM;
    this.reduceBlockDim = OneSweep.REDUCE_BLOCK_DIM;
    this.partSize = this.blockDim * OneSweep.KEYS_PER_THREAD;
    this.reducePartSize = this.reduceBlockDim * OneSweep.REDUCE_KEYS_PER_THREAD;
  }

  async init() {
    const detectedSubgroupSize = await this.detectSubgroupSize();
    const autoVariant = this.selectShaderVariant(detectedSubgroupSize);
    this.shaderVariantLabel = autoVariant.label;
    this.blockDim = autoVariant.blockDim;
    this.reduceBlockDim = autoVariant.reduceBlockDim;
    this.partSize = this.blockDim * OneSweep.KEYS_PER_THREAD;
    this.reducePartSize = this.reduceBlockDim * OneSweep.REDUCE_KEYS_PER_THREAD;
    console.info(`OneSweep: using ${autoVariant.label} shader variant for Auto (subgroup size ${detectedSubgroupSize}, blockDim ${this.blockDim}).`);

    // Create bind group layout
    this.bindGroupLayout = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
      ]
    });

    const pipelineLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.bindGroupLayout]
    });

    // Pre-build pipeline variants for Auto and every available forced subgroup size
    this.pipelineVariants.clear();
    this.pipelineVariants.set(0, await this.createPipelineVariant(autoVariant, pipelineLayout, 0));
    for (const subgroupSize of this.subgroupSizes) {
      const variant = this.selectShaderVariant(subgroupSize);
      try {
        this.pipelineVariants.set(
          subgroupSize,
          await this.createPipelineVariant(variant, pipelineLayout, subgroupSize)
        );
      } catch (error) {
        console.warn(`OneSweep: unable to create pipeline for subgroup size ${subgroupSize}`, error);
      }
    }
    this.pipelines = this.pipelineVariants.get(0).pipelines;

    this.createBuffers();

    if (this.timingSupported) {
      this.createTimingResources();
    }
  }

  async createPipelineVariant(variant, pipelineLayout, subgroupSize) {
    const { shaderSource, label } = variant;
    const shaderModule = this.device.createShaderModule({
      label: subgroupSize ? `OneSweep Shader (${label}, subgroup ${subgroupSize})` : `OneSweep Shader (${label})`,
      code: addSubgroupSizeControl(shaderSource, subgroupSize)
    });

    // Check for compilation errors
    const compilationInfo = await shaderModule.getCompilationInfo();
    if (compilationInfo.messages.length > 0) {
      console.error('OneSweep shader compilation messages:', compilationInfo.messages);
      for (const msg of compilationInfo.messages) {
        if (msg.type === 'error') {
          throw new Error(`Shader compilation error: ${msg.message} at line ${msg.lineNum}`);
        }
      }
    }

    const createPipeline = (entryPoint) => this.device.createComputePipelineAsync({
      layout: pipelineLayout,
      compute: { module: shaderModule, entryPoint }
    });

    return {
      pipelines: {
        globalHist: await createPipeline('global_hist'),
        scan: await createPipeline('onesweep_scan'),
        pass: await createPipeline('onesweep_pass')
      },
      shaderVariantLabel: label
    };
  }

  getPipelineVariant(subgroupSize) {
    if (!subgroupSize) {
      return this.pipelineVariants.get(0);
    }
    const variant = this.pipelineVariants.get(subgroupSize);
    if (!variant) {
      throw new Error(`OneSweep: subgroup size ${subgroupSize} is not supported on this device`);
    }
    return variant;
  }

  createBuffers() {
    // Destroy variable-size buffers if present to prevent memory leaks
    this.sortBuffer?.destroy();
    this.altBuffer?.destroy();
    this.payloadBuffer?.destroy();
    this.altPayloadBuffer?.destroy();
    this.passHistBuffer?.destroy();

    const keySize = Math.max(16, this.maxKeys * 4); // Minimum 16 bytes
    const threadBlocks = Math.ceil(this.maxKeys / this.partSize);

    this.sortBuffer = this.device.createBuffer({
      size: keySize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });

    this.altBuffer = this.device.createBuffer({
      size: keySize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });

    this.payloadBuffer = this.device.createBuffer({
      size: keySize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });

    this.altPayloadBuffer = this.device.createBuffer({
      size: keySize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });

    this.bumpBuffer = this.device.createBuffer({
      size: (OneSweep.SORT_PASSES + 1) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });

    this.histBuffer = this.device.createBuffer({
      size: OneSweep.RADIX * OneSweep.SORT_PASSES * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });

    this.passHistBuffer = this.device.createBuffer({
      size: threadBlocks * OneSweep.RADIX * OneSweep.SORT_PASSES * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });

    this.statusBuffer = this.device.createBuffer({
      size: OneSweep.STATUS_LENGTH * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });

    this.infoBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });

    // Upload buffer for info data
    this.infoUploadBuffer = this.device.createBuffer({
      size: 16 * OneSweep.SORT_PASSES,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });
  }

  createTimingResources() {
    this.querySet = this.device.createQuerySet({
      type: 'timestamp',
      count: 2
    });

    this.queryBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC
    });

    this.readBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });
  }

  async sort(data, subgroupSize = 0) {
    const variant = this.getPipelineVariant(subgroupSize);
    const pipelines = variant.pipelines;
    const numKeys = data.length;
    const keys = new Uint32Array(data.map(d => d.key));
    const values = new Uint32Array(data.map(d => d.value));

    // Ensure capacity for larger sorts - reallocate buffers if needed
    if (numKeys > this.maxKeys) {
      this.maxKeys = numKeys;
      this.createBuffers(); // Rebuild passHistBuffer sized for new threadBlocks
    }

    const threadBlocks = Math.ceil(numKeys / this.partSize);

    // Upload data
    this.device.queue.writeBuffer(this.sortBuffer, 0, keys);
    this.device.queue.writeBuffer(this.payloadBuffer, 0, values);

    // Clear buffers
    const zeros = new Uint32Array(OneSweep.RADIX * OneSweep.SORT_PASSES).fill(0);
    this.device.queue.writeBuffer(this.histBuffer, 0, zeros);
    this.device.queue.writeBuffer(this.bumpBuffer, 0, new Uint32Array(OneSweep.SORT_PASSES + 1).fill(0));
    this.device.queue.writeBuffer(
      this.statusBuffer,
      0,
      new Uint32Array(OneSweep.STATUS_LENGTH).fill(0)
    );
    
    // Initialize pass_hist position 0 for each pass with FLAG_INCLUSIVE (value 0)
    const FLAG_INCLUSIVE = 2;
    const passHistInit = new Uint32Array(threadBlocks * OneSweep.RADIX * OneSweep.SORT_PASSES).fill(0);
    for (let pass = 0; pass < OneSweep.SORT_PASSES; pass++) {
      const passOffset = pass * threadBlocks * OneSweep.RADIX;
      for (let bin = 0; bin < OneSweep.RADIX; bin++) {
        passHistInit[passOffset + bin] = FLAG_INCLUSIVE; // (0 << 2) | FLAG_INCLUSIVE = 2
      }
    }
    this.device.queue.writeBuffer(this.passHistBuffer, 0, passHistInit);

    const encoder = this.device.createCommandEncoder();

    // Execute OneSweep passes
    for (let pass = 0; pass < OneSweep.SORT_PASSES; pass++) {
      const shift = pass * OneSweep.RADIX_LOG;
      
      // Update info buffer
      const infoData = new Uint32Array([numKeys, shift, threadBlocks, 0]);
      const infoOffset = pass * 16;
      this.device.queue.writeBuffer(this.infoUploadBuffer, infoOffset, infoData);
      
      encoder.copyBufferToBuffer(
        this.infoUploadBuffer,
        infoOffset,
        this.infoBuffer,
        0,
        16
      );

      // Create bind group
      const bindGroup = this.device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.infoBuffer } },
          { binding: 1, resource: { buffer: this.bumpBuffer } },
          { binding: 2, resource: { buffer: pass % 2 === 0 ? this.sortBuffer : this.altBuffer } },
          { binding: 3, resource: { buffer: pass % 2 === 0 ? this.altBuffer : this.sortBuffer } },
          { binding: 4, resource: { buffer: pass % 2 === 0 ? this.payloadBuffer : this.altPayloadBuffer } },
          { binding: 5, resource: { buffer: pass % 2 === 0 ? this.altPayloadBuffer : this.payloadBuffer } },
          { binding: 6, resource: { buffer: this.histBuffer } },
          { binding: 7, resource: { buffer: this.passHistBuffer } },
          { binding: 8, resource: { buffer: this.statusBuffer } }
        ]
      });

      // Global histogram
      if (pass === 0) {
        const globalHistPassDesc = this.timingSupported ? {
          timestampWrites: {
            querySet: this.querySet,
            beginningOfPassWriteIndex: 0
          }
        } : {};
        const globalHistPass = encoder.beginComputePass(globalHistPassDesc);
        globalHistPass.setPipeline(pipelines.globalHist);
        globalHistPass.setBindGroup(0, bindGroup);
        const globalHistThreadBlocks = Math.ceil(numKeys / this.reducePartSize);
        globalHistPass.dispatchWorkgroups(globalHistThreadBlocks);
        globalHistPass.end();
      }

      // Scan
      const scanPass = encoder.beginComputePass();
      scanPass.setPipeline(pipelines.scan);
      scanPass.setBindGroup(0, bindGroup);
      scanPass.dispatchWorkgroups(1);
      scanPass.end();

      // OneSweep pass
      const sweepPassDesc = this.timingSupported && pass === OneSweep.SORT_PASSES - 1 ? {
        timestampWrites: {
          querySet: this.querySet,
          endOfPassWriteIndex: 1
        }
      } : {};
      const sweepPass = encoder.beginComputePass(sweepPassDesc);
      sweepPass.setPipeline(pipelines.pass);
      sweepPass.setBindGroup(0, bindGroup);
      sweepPass.dispatchWorkgroups(threadBlocks);
      sweepPass.end();
    }

    if (this.timingSupported) {
      encoder.resolveQuerySet(this.querySet, 0, 2, this.queryBuffer, 0);
      encoder.copyBufferToBuffer(this.queryBuffer, 0, this.readBuffer, 0, 16);
    }

    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();

    // Read timing
    let gpuTime = 0;
    if (this.timingSupported) {
      await this.readBuffer.mapAsync(GPUMapMode.READ);
      const times = new BigUint64Array(this.readBuffer.getMappedRange());
      const start = times[0];
      const end = times[1];
      const delta = Number(end - start);
      console.log(`[OneSweep] Raw timestamps: start=${start}, end=${end}, delta=${delta}ns`);
      gpuTime = delta / 1_000_000; // Convert to milliseconds
      this.readBuffer.unmap();
    }

    // Check for errors
    const statusData = await this.downloadBuffer(
      this.statusBuffer,
      OneSweep.STATUS_LENGTH * 4
    );
    const statusArray = new Uint32Array(statusData);

    let errorCode = 0;
    for (let i = 0; i < OneSweep.STATUS_ERROR_COUNT; i++) {
      if (statusArray[i] !== 0) {
        errorCode = statusArray[i];
        break;
      }
    }
    if (errorCode !== 0) {
      const errorNames = ['global_hist', 'onesweep_scan', 'onesweep_pass'];
      const errorStage = errorCode === 0xDEAD0001 ? errorNames[0] :
                         errorCode === 0xDEAD0002 ? errorNames[1] :
                         errorCode === 0xDEAD0004 ? errorNames[2] : 'unknown';
      throw new Error(`OneSweep shader error in ${errorStage}: 0x${errorCode.toString(16)}`);
    }

    // Download results (from the final buffer)
  const finalBuffer = OneSweep.SORT_PASSES % 2 === 0 ? this.sortBuffer : this.altBuffer;
  const finalPayloadBuffer = OneSweep.SORT_PASSES % 2 === 0 ? this.payloadBuffer : this.altPayloadBuffer;
    
    const resultKeys = await this.downloadBuffer(finalBuffer, numKeys * 4);
    const resultValues = await this.downloadBuffer(finalPayloadBuffer, numKeys * 4);

    const keysArray = new Uint32Array(resultKeys);
    const valuesArray = new Uint32Array(resultValues);

    const sorted = [];
    for (let i = 0; i < numKeys; i++) {
      sorted.push({ key: keysArray[i], value: valuesArray[i] });
    }

    return {
      sorted,
      gpuTime,
      subgroupSize: subgroupSize || this.subgroupSize,
      shaderVariant: variant.shaderVariantLabel,
      requestedSubgroupSize: subgroupSize || 0
    };
  }

  selectShaderVariant(size) {
    if (size >= 48) {
      return { shaderSource: shader64, label: 'wave64', blockDim: 256, reduceBlockDim: 128 };
    }
    if (size >= 24) {
      return { shaderSource: shader32, label: 'wave32', blockDim: 256, reduceBlockDim: 128 };
    }
    if (size >= 16) {
      return { shaderSource: shader16, label: 'wave16', blockDim: 256, reduceBlockDim: 128 };
    }
    console.warn(`OneSweep: detected subgroup size ${size}, which is below the supported minimum (16). Forcing the wave16 variant; execution may fail.`);
    return { shaderSource: shader16, label: 'wave16 (forced)', blockDim: 256, reduceBlockDim: 128 };
  }

  async detectSubgroupSize() {
    if (this.subgroupSize > 0) {
      return this.subgroupSize;
    }

    const module = this.device.createShaderModule({
      label: 'OneSweep Subgroup Probe',
      code: subgroupProbeShader
    });

    const pipeline = this.device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' }
    });

    const outputBuffer = this.device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });

    const stagingBuffer = this.device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });

    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: outputBuffer } }]
    });

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, stagingBuffer, 0, 4);
    this.device.queue.submit([encoder.finish()]);

    await this.device.queue.onSubmittedWorkDone();

    try {
      await stagingBuffer.mapAsync(GPUMapMode.READ);
      const detected = new Uint32Array(stagingBuffer.getMappedRange())[0];
      stagingBuffer.unmap();
      this.subgroupSize = detected !== 0 ? detected : 0;
    } finally {
      stagingBuffer.destroy();
      outputBuffer.destroy();
    }

    if (this.subgroupSize === 0) {
      // Default to wave16 when hardware failed to report a subgroup size.
      this.subgroupSize = 16;
    }

    return this.subgroupSize;
  }

  async downloadBuffer(buffer, size) {
    const staging = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });

    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);

    await staging.mapAsync(GPUMapMode.READ);
    const result = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();

    return result;
  }

  destroy() {
    this.sortBuffer?.destroy();
    this.altBuffer?.destroy();
    this.payloadBuffer?.destroy();
    this.altPayloadBuffer?.destroy();
    this.bumpBuffer?.destroy();
    this.histBuffer?.destroy();
    this.passHistBuffer?.destroy();
    this.statusBuffer?.destroy();
    this.infoBuffer?.destroy();
    this.infoUploadBuffer?.destroy();
    this.querySet?.destroy();
    this.queryBuffer?.destroy();
    this.readBuffer?.destroy();
  }
}
