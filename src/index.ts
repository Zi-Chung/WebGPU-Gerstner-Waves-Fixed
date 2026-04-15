import { mat4, glMatrix, quat, vec2 } from "gl-matrix";
import {
  loadImage,
  createOrbitViewMatrix,
  positionFromViewMatrix,
} from "./utils";
import { Controls } from "./controls";
import { Plane } from "./geometries";

import shaderSource from "./shaders/gerstner-waves.wgsl";
import seaColorUrl from "./images/sea-color.webp";
import "./styles/styles.css";

async function main(): Promise<void> {
  const canvas: HTMLCanvasElement = document.querySelector("#gpuCanvas")!;
  const errorEl = document.querySelector("#error") as HTMLElement;

  // Check WebGPU support
  if (!navigator.gpu) {
    canvas.style.display = "none";
    errorEl.style.display = "block";
    return;
  }

  // Setup device
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    canvas.style.display = "none";
    errorEl.style.display = "block";
    return;
  }
  const device = await adapter.requestDevice();
  device.addEventListener("uncapturederror", (event) => {
    console.error("WebGPU uncaptured error:", event.error);
  });

  // Setup swapchain
  const context = canvas.getContext("webgpu");
  if (!context) {
    canvas.style.display = "none";
    errorEl.style.display = "block";
    return;
  }
  const gpuContext = context;
  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();

  let depthTexture: GPUTexture | undefined;

  /** Match backing store to CSS size; only run from rAF to avoid racing the GPU queue. */
  function syncCanvasSize(): void {
    // client* can be 0 before layout (or in odd embed contexts) — fall back so we still configure.
    const cssW = canvas.clientWidth || window.innerWidth || 640;
    const cssH = canvas.clientHeight || window.innerHeight || 480;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const maxDim = device.limits.maxTextureDimension2D;
    const targetWidth = Math.max(
      1,
      Math.min(Math.floor(cssW * dpr), maxDim)
    );
    const targetHeight = Math.max(
      1,
      Math.min(Math.floor(cssH * dpr), maxDim)
    );

    if (
      canvas.width === targetWidth &&
      canvas.height === targetHeight &&
      depthTexture !== undefined
    ) {
      return;
    }

    canvas.width = targetWidth;
    canvas.height = targetHeight;

    gpuContext.configure({
      device,
      format: presentationFormat,
      alphaMode: "opaque",
      // Swapchain texture is a render target; some implementations also expect COPY_DST
      // when certain copy/compositing paths are validated.
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
    });

    depthTexture?.destroy();

    depthTexture = device.createTexture({
      size: {
        width: canvas.width,
        height: canvas.height,
        depthOrArrayLayers: 1,
      },
      dimension: "2d",
      format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  // Create shader module
  const shaderModule = device.createShaderModule({
    code: shaderSource,
  });
  {
    const info = await shaderModule.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error" || m.type === "warning") {
        console.warn(
          `WGSL ${m.type} L${m.lineNum}:${m.linePos} — ${m.message}`
        );
      }
    }
  }

  // Generate geometry data
  const plane = new Plane(12, 12, 100, 100);
  const indexData = new Uint32Array(plane.indices);
  const vertexData = new Float32Array(plane.vertecies);

  // Create vertex/index buffers
  const vertexBuffer = device.createBuffer({
    size: vertexData.byteLength,
    usage: GPUBufferUsage.VERTEX,
    mappedAtCreation: true,
  });
  new Float32Array(vertexBuffer.getMappedRange()).set(vertexData);
  vertexBuffer.unmap();

  const indexBuffer = device.createBuffer({
    size: indexData.byteLength,
    usage: GPUBufferUsage.INDEX,
    mappedAtCreation: true,
  });
  new Uint32Array(indexBuffer.getMappedRange()).set(indexData);
  indexBuffer.unmap();

  const vertexBufferLayout: GPUVertexBufferLayout = {
    arrayStride: plane.stride * Float32Array.BYTES_PER_ELEMENT,
    attributes: [
      {
        format: "float32x3",
        offset: plane.positionOffset * Float32Array.BYTES_PER_ELEMENT,
        shaderLocation: 0,
      },
      {
        format: "float32x3",
        offset: plane.normalOffset * Float32Array.BYTES_PER_ELEMENT,
        shaderLocation: 1,
      },
      {
        format: "float32x2",
        offset: plane.uvOffset * Float32Array.BYTES_PER_ELEMENT,
        shaderLocation: 2,
      },
    ],
  };

  // Model matrix
  const modelMatrix = mat4.create();
  mat4.rotateX(modelMatrix, modelMatrix, glMatrix.toRadian(-90));
  mat4.translate(modelMatrix, modelMatrix, [
    -plane.width / 2, // center plane
    -plane.height / 2,
    0,
  ]);

  // Create uniform buffer (WGSL uniform layout: pad after vec3 camera to 16-byte struct size)
  const uniformBuffer = device.createBuffer({
    size: 160,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  // Create Gerstner Waves parameters buffer (waves + amplitudeSum + trailing padding for WGSL layout)
  const wavesParametersBuffer = device.createBuffer({
    size: 176,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  // Create uniform bindgroup and bindgroup layout
  const uniformBindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: "uniform", minBindingSize: 160 },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: "uniform", minBindingSize: 176 },
      },
    ],
  });
  const uniformBindGroup = device.createBindGroup({
    layout: uniformBindGroupLayout,
    entries: [
      {
        binding: 0,
        resource: {
          buffer: uniformBuffer,
        },
      },
      {
        binding: 1,
        resource: {
          buffer: wavesParametersBuffer,
        },
      },
    ],
  });

  // Load sea color image and copy it to the GPUTexture (fixed RGBA — avoids BGRA swapchain + copy quirks)
  const seaColorTextureFormat: GPUTextureFormat = "rgba8unorm";
  const seaColor = await loadImage(seaColorUrl);
  const seaColorGPUTexture = device.createTexture({
    size: [seaColor.width, seaColor.height],
    format: seaColorTextureFormat,
    // copyExternalImageToTexture: COPY_DST. Dawn may also require RENDER_ATTACHMENT on the destination.
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture(
    { source: seaColor },
    { texture: seaColorGPUTexture },
    [seaColor.width, seaColor.height]
  );

  // Create textures bindgroup and bindgroup layout
  const texturesBindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: { type: "non-filtering" },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "float" },
      },
    ],
  });
  const texturesBindGroup = device.createBindGroup({
    layout: texturesBindGroupLayout,
    entries: [
      {
        binding: 0,
        resource: device.createSampler({
          addressModeU: "clamp-to-edge",
          addressModeV: "clamp-to-edge",
        }),
      },
      {
        binding: 1,
        resource: seaColorGPUTexture.createView(),
      },
    ],
  });

  // Create pipeline layout from bindgroup layouts
  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [uniformBindGroupLayout, texturesBindGroupLayout],
  });

  // Create render pipeline
  const renderPipelineDescriptor: GPURenderPipelineDescriptor = {
    layout: pipelineLayout,
    vertex: {
      module: shaderModule,
      entryPoint: "vertex_main",
      buffers: [vertexBufferLayout],
    },
    fragment: {
      module: shaderModule,
      entryPoint: "fragment_main",
      targets: [{ format: presentationFormat }],
    },
    depthStencil: {
      format: "depth32float",
      depthWriteEnabled: true,
      depthCompare: "less",
    },
  };
  const renderPipeline = device.createRenderPipeline(renderPipelineDescriptor);

  syncCanvasSize();
  // One frame for layout so clientWidth/Height match CSS 100% (avoids perpetual skip-draw).
  await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
  syncCanvasSize();

  const controls = new Controls(canvas, 50, -25);
  controls.register();

  const startTime = Date.now();
  let elapsedTime = 0;

  requestAnimationFrame(function draw(timestamp: number) {
    try {
      syncCanvasSize();
      if (!depthTexture || canvas.width === 0 || canvas.height === 0) {
        requestAnimationFrame(draw);
        return;
      }

    // MVP
    const viewMatrix = createOrbitViewMatrix(
      15,
      quat.fromEuler(quat.create(), controls.y, controls.x, 0)
    );

    // Not very optimal since matrix inversion was used twice.
    // First time for creating orbit view matrix and second to retrieve position.
    const viewPosition = positionFromViewMatrix(viewMatrix);

    const projectionMatrix = mat4.perspectiveZO(
      mat4.create(),
      glMatrix.toRadian(50), // FOV
      canvas.width / canvas.height, // Aspect ratio
      0.1, // Near
      100.0 // Far
    );
    const viewProjectionMatrix = mat4.multiply(
      mat4.create(),
      projectionMatrix,
      viewMatrix
    );

    // Create render pass descriptor
    const renderPassDescriptor: GPURenderPassDescriptor = {
      colorAttachments: [
        {
          view: gpuContext.getCurrentTexture().createView(),
          clearValue: { r: 0.3, g: 0.3, b: 0.3, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    };

    // Update buffers
    device.queue.writeBuffer(
      uniformBuffer,
      0,
      new Float32Array([elapsedTime]).buffer
    );
    device.queue.writeBuffer(
      uniformBuffer,
      16, // 16 bytes offset is used, despite elapsedTime is 4 bytes.
      modelMatrix as Float32Array
    );
    device.queue.writeBuffer(
      uniformBuffer,
      16 + 16 * Float32Array.BYTES_PER_ELEMENT, // 16 bytes (elapsedTime) + 64 bytes (modelMatrix mat4x4<f32>)
      viewProjectionMatrix as Float32Array
    );
    device.queue.writeBuffer(
      uniformBuffer,
      16 + 16 * 2 * Float32Array.BYTES_PER_ELEMENT,
      new Float32Array([
        viewPosition[0],
        viewPosition[1],
        viewPosition[2],
        0,
      ])
    );

    const waves = [
      {
        waveLength: 8, // f32 - 4 bytes
        amplitude: 0.1, // f32 - 4 bytes
        steepness: 1.0, // f32 - 4 bytes, but 8 bytes will be reserved to match 32 bytes stride
        direction: vec2.normalize(vec2.create(), [1.0, 1.3]), // vec2<f32> - 8 bytes but 16 bytes will be reserved
      },
      {
        waveLength: 4,
        amplitude: 0.1,
        steepness: 0.8,
        direction: vec2.normalize(vec2.create(), [-0.7, 0.0]),
      },
      {
        waveLength: 5,
        amplitude: 0.2,
        steepness: 1.0,
        direction: vec2.normalize(vec2.create(), [0.3, 0.2]),
      },
      {
        waveLength: 10,
        amplitude: 0.5,
        steepness: 1.0,
        direction: vec2.normalize(vec2.create(), [4.3, 1.2]),
      },
      {
        waveLength: 3,
        amplitude: 0.1,
        steepness: 1.0,
        direction: vec2.normalize(vec2.create(), [0.5, 0.5]),
      },
    ];

    // Uniform storage requires that array elements be aligned to 16 bytes.
    // 4 bytes waveLength + 4 bytes amplitude + 4+4 bytes steepness + 8+8 bytes direction = 32 Bytes
    const wavesStride = 32;
    const wavesParametersArray = new Float32Array(
      (waves.length * wavesStride) / Float32Array.BYTES_PER_ELEMENT // 24 elements
    );

    for (let i = 0; i < waves.length; i++) {
      wavesParametersArray[0 + i * 8] = waves[i].waveLength; // One element f32 is 4 bytes. 8 elements per stride
      wavesParametersArray[1 + i * 8] = waves[i].amplitude;
      wavesParametersArray[2 + i * 8] = waves[i].steepness;
      wavesParametersArray.set(waves[i].direction, 4 + i * 8); // Skip one element, since vec2<f32> aligment is 8 bytes
    }
    device.queue.writeBuffer(wavesParametersBuffer, 0, wavesParametersArray);

    const amplitudeSum = waves.reduce((acc, wave) => acc + wave.amplitude, 0);
    device.queue.writeBuffer(
      wavesParametersBuffer,
      wavesParametersArray.byteLength,
      new Float32Array([amplitudeSum]).buffer
    );

    const commandEncoder = device!.createCommandEncoder();

    const passEncoder = commandEncoder.beginRenderPass(renderPassDescriptor);
    passEncoder.setPipeline(renderPipeline);
    passEncoder.setVertexBuffer(0, vertexBuffer);
    passEncoder.setIndexBuffer(indexBuffer, "uint32");
    passEncoder.setBindGroup(0, uniformBindGroup);
    passEncoder.setBindGroup(1, texturesBindGroup);
    passEncoder.drawIndexed(indexData.length);
    passEncoder.end();
    device!.queue.submit([commandEncoder.finish()]);

    elapsedTime = (Date.now() - startTime) / 1000;
    } catch (err) {
      console.error("Frame error:", err);
    }

    requestAnimationFrame(draw);
  });
}

window.addEventListener("load", () => {
  main().catch((err) => {
    console.error(err);
    const canvas = document.querySelector("#gpuCanvas") as HTMLCanvasElement;
    const errorEl = document.querySelector("#error") as HTMLElement;
    canvas.style.display = "none";
    errorEl.style.display = "block";
  });
});
