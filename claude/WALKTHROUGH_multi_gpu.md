# WALKTHROUGH: Multi-GPU Programming

> **Example:** [cuda_core/examples/simple_multi_gpu_example.py](../cuda_core/examples/simple_multi_gpu_example.py)
> **Purpose:** Complete trace of running different kernels on multiple GPUs simultaneously

---

## Overview

This walkthrough demonstrates **multi-GPU programming** with cuda_core, showing:
- How to manage multiple GPU devices in a single application
- Compiling device-specific kernels (one per GPU)
- Launching kernels on different GPUs concurrently
- Stream interoperability with CuPy
- Proper context switching between devices

**Key Concepts:**
- Each GPU has its own CUDA context
- Kernels must be compiled for each device's architecture
- Memory is device-local by default
- Streams enable concurrent execution across GPUs

---

## Table of Contents

1. [Full Example Code](#full-example-code)
2. [Multi-GPU Architecture](#multi-gpu-architecture)
3. [Phase 1: GPU 0 Setup](#phase-1-gpu-0-setup)
4. [Phase 2: GPU 1 Setup](#phase-2-gpu-1-setup)
5. [Phase 3: Memory Allocation](#phase-3-memory-allocation)
6. [Phase 4: Stream Interop](#phase-4-stream-interop)
7. [Phase 5: Concurrent Execution](#phase-5-concurrent-execution)
8. [Phase 6: Synchronization](#phase-6-synchronization)
9. [Complete Timeline](#complete-timeline)

---

## Full Example Code

[cuda_core/examples/simple_multi_gpu_example.py](../cuda_core/examples/simple_multi_gpu_example.py)

```python
import cupy as cp
from cuda.core.experimental import Device, LaunchConfig, Program, launch, system

# Check for multi-GPU
if system.num_devices < 2:
    print("this example requires at least 2 GPUs")
    sys.exit(0)

# ═════════════════════════════════════════════════════════════
# GPU 0 SETUP
# ═════════════════════════════════════════════════════════════
dev0 = Device(0)
dev0.set_current()
stream0 = dev0.create_stream()

# Compile vector_add for GPU 0
code_add = """
extern "C"
__global__ void vector_add(const float* A, const float* B,
                           float* C, size_t N) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    for (size_t i=tid; i<N; i+=gridDim.x*blockDim.x) {
        C[i] = A[i] + B[i];
    }
}
"""
prog_add = Program(code_add, code_type="c++",
                   options={"std": "c++17", "arch": f"sm_{dev0.arch}"})
mod_add = prog_add.compile("cubin")
ker_add = mod_add.get_kernel("vector_add")

# ═════════════════════════════════════════════════════════════
# GPU 1 SETUP
# ═════════════════════════════════════════════════════════════
dev1 = Device(1)
dev1.set_current()
stream1 = dev1.create_stream()

# Compile vector_sub for GPU 1
code_sub = """
extern "C"
__global__ void vector_sub(const float* A, const float* B,
                           float* C, size_t N) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    for (size_t i=tid; i<N; i+=gridDim.x*blockDim.x) {
        C[tid] = A[tid] - B[tid];  // Note: uses tid, not i
    }
}
"""
prog_sub = Program(code_sub, code_type="c++",
                   options={"std": "c++17", "arch": f"sm_{dev1.arch}"})
mod_sub = prog_sub.compile("cubin")
ker_sub = mod_sub.get_kernel("vector_sub")

# ═════════════════════════════════════════════════════════════
# STREAM ADAPTOR for CuPy interop
# ═════════════════════════════════════════════════════════════
class StreamAdaptor:
    def __init__(self, obj):
        self.obj = obj

    def __cuda_stream__(self):
        return (0, self.obj.ptr)  # CuPy stream pointer

# ═════════════════════════════════════════════════════════════
# MEMORY ALLOCATION ON GPU 0
# ═════════════════════════════════════════════════════════════
block = 256
grid = (50000 + block - 1) // block
config0 = LaunchConfig(grid=grid, block=block)

dev0.set_current()
a = cp.random.random(50000, dtype=cp.float32)  # On GPU 0
b = cp.random.random(50000, dtype=cp.float32)
c = cp.empty_like(a)
cp_stream0 = dev0.create_stream(StreamAdaptor(cp.cuda.get_current_stream()))

# Establish stream order: cuda_core stream waits for CuPy stream
stream0.wait(cp_stream0)

# Launch on GPU 0
launch(stream0, config0, ker_add, a.data.ptr, b.data.ptr, c.data.ptr,
       cp.uint64(50000))

# ═════════════════════════════════════════════════════════════
# MEMORY ALLOCATION ON GPU 1
# ═════════════════════════════════════════════════════════════
config1 = LaunchConfig(grid=grid, block=block)

dev1.set_current()
x = cp.random.random(50000, dtype=cp.float32)  # On GPU 1
y = cp.random.random(50000, dtype=cp.float32)
z = cp.empty_like(x)
cp_stream1 = dev1.create_stream(StreamAdaptor(cp.cuda.get_current_stream()))

stream1.wait(cp_stream1)

# Launch on GPU 1
launch(stream1, config1, ker_sub, x.data.ptr, y.data.ptr, z.data.ptr,
       cp.uint64(50000))

# ═════════════════════════════════════════════════════════════
# SYNCHRONIZATION AND VERIFICATION
# ═════════════════════════════════════════════════════════════
dev0.set_current()
stream0.sync()
assert cp.allclose(c, a + b)

dev1.set_current()
stream1.sync()
assert cp.allclose(z, x - y)

print("done")
```

---

## Multi-GPU Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      Host (CPU)                             │
│                                                             │
│  Python Process                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Thread with multiple CUDA contexts                  │  │
│  │                                                       │  │
│  │  GPU 0 Context Stack    GPU 1 Context Stack          │  │
│  │  ┌──────────────┐       ┌──────────────┐            │  │
│  │  │ Context (0)  │       │ Context (1)  │            │  │
│  │  └──────────────┘       └──────────────┘            │  │
│  │        ↓                       ↓                     │  │
│  │    Currently Set           Currently Set             │  │
│  │    via                     via                       │  │
│  │    dev0.set_current()      dev1.set_current()        │  │
│  └──────────────────────────────────────────────────────┘  │
└────────────┬─────────────────────────┬────────────────────┘
             │                         │
    PCIe Bus │                         │
             ▼                         ▼
┌────────────────────┐    ┌────────────────────┐
│      GPU 0         │    │      GPU 1         │
│   (Device 0)       │    │   (Device 1)       │
│                    │    │                    │
│  ┌──────────────┐  │    │  ┌──────────────┐ │
│  │ Stream 0     │  │    │  │ Stream 1     │ │
│  └──────────────┘  │    │  └──────────────┘ │
│                    │    │                    │
│  ┌──────────────┐  │    │  ┌──────────────┐ │
│  │ Module       │  │    │  │ Module       │ │
│  │ (vector_add) │  │    │  │ (vector_sub) │ │
│  └──────────────┘  │    │  └──────────────┘ │
│                    │    │                    │
│  ┌──────────────┐  │    │  ┌──────────────┐ │
│  │ Memory       │  │    │  │ Memory       │ │
│  │ a, b, c      │  │    │  │ x, y, z      │ │
│  └──────────────┘  │    │  └──────────────┘ │
└────────────────────┘    └────────────────────┘
   SM 90 (example)          SM 90 (example)
```

### Key Architectural Points

1. **Separate Contexts:** Each GPU has its own CUDA context
2. **Device-Local Memory:** Arrays allocated on GPU 0 cannot be accessed by GPU 1
3. **Independent Streams:** Each GPU has its own stream for async execution
4. **Architecture-Specific Code:** Kernels compiled for each GPU's architecture
5. **Concurrent Execution:** Both GPUs can run kernels simultaneously

---

## Phase 1: GPU 0 Setup

### Check for Multi-GPU

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Query System for Device Count                            │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:17-19
──────────────────────────────────────────────────────────────
if system.num_devices < 2:
    print("this example requires at least 2 GPUs")
    sys.exit(0)

system.num_devices
    ↓
    File: _system.py:42-51
    ──────────────────────────────────────────────────────────

    @property
    def num_devices(self) -> int:
        return handle_return(runtime.cudaGetDeviceCount())
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Runtime API Call                  │
            │ cudaGetDeviceCount()                   │
            │ → count = 2 (example: 2 GPUs)          │
            │ Returns: cudaSuccess                   │
            └────────────────────────────────────────┘

Result: 2 ≥ 2, continue
```

### Initialize Device 0

```
┌─────────────────────────────────────────────────────────────┐
│ 2. Create Device(0) and Set Current                         │
└─────────────────────────────────────────────────────────────┘

dev0 = Device(0)
    ↓
    [See WALKTHROUGH_vector_add.md for detailed Device creation]

    Summary:
    - cuInit(0) - Initialize CUDA (first time only)
    - cuDeviceGetCount(&total) - Query device count
    - Create thread-local Device singletons for all GPUs
    - Return Device(0)

dev0.set_current()
    ↓
    File: _device.pyx:1150-1203
    ──────────────────────────────────────────────────────────

    curr_ctx = _get_primary_context(0)
        ↓
        cuDevicePrimaryCtxRetain(&ctx, 0)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuDevicePrimaryCtxRetain(&ctx, 0)      │
            │ → ctx = 0x7f8a4c000000 (GPU 0 context) │
            │ Creates primary context for GPU 0      │
            │ Returns: CUDA_SUCCESS                  │
            └────────────────────────────────────────┘

    cuCtxSetCurrent(ctx)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuCtxSetCurrent(0x7f8a4c000000)        │
        │ → Sets GPU 0 context as current        │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

    self._has_inited = True

Result: GPU 0 is now the active device

Thread Context Stack:
┌──────────────────┐
│ GPU 0 Context    │ ← Current
│ 0x7f8a4c000000   │
└──────────────────┘
```

### Create Stream for GPU 0

```
┌─────────────────────────────────────────────────────────────┐
│ 3. Create Stream on GPU 0                                   │
└─────────────────────────────────────────────────────────────┘

stream0 = dev0.create_stream()
    ↓
    File: _stream.pyx:141-176
    ──────────────────────────────────────────────────────────

    cuCtxGetStreamPriorityRange(&high, &low)
    cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, 0)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuStreamCreateWithPriority(&s, ...)    │
        │ → s = 0x7f8a4c001000 (stream on GPU 0) │
        │ Created in current context (GPU 0)     │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

Result: stream0 belongs to GPU 0's context
```

### Compile Kernel for GPU 0

```
┌─────────────────────────────────────────────────────────────┐
│ 4. Compile vector_add for GPU 0 Architecture                │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:30-44
──────────────────────────────────────────────────────────────

# Get GPU 0 architecture
dev0.arch
    ↓
    dev0.compute_capability
        ↓
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0)
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0)
            ↓
            Example: major=9, minor=0 (H100)

    return f"{major}{minor}"  # "90"

# Create program with device-specific options
prog_add = Program(code_add, code_type="c++",
                   options={"std": "c++17", "arch": "sm_90"})

# Compile to CUBIN
mod_add = prog_add.compile("cubin")
    ↓
    File: _program.py
    ──────────────────────────────────────────────────────────

    nvrtcCreateProgram(&prog, code_add, "vector_add.cu", ...)

    # Compilation options include:
    options = [
        "--std=c++17",
        "--gpu-architecture=sm_90"  # ← GPU 0 specific!
    ]

    nvrtcCompileProgram(prog, options)
        ↓
        ┌────────────────────────────────────────┐
        │ NVRTC API Call                         │
        │ nvrtcCompileProgram(prog, ...)         │
        │ → Compiles for SM 9.0 (GPU 0)          │
        │ Returns: NVRTC_SUCCESS                 │
        └────────────────────────────────────────┘

    nvrtcGetCUBIN(prog, &cubin)

    # Load module into GPU 0 context
    cuModuleLoadDataEx(&module, cubin, ...)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuModuleLoadDataEx(&module, cubin, ...)│
        │ → module = 0x7f8a4d000000 (GPU 0)      │
        │ Loads into current context (GPU 0)     │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

# Get kernel function
ker_add = mod_add.get_kernel("vector_add")
    ↓
    cuModuleGetFunction(&func, module, "vector_add")
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuModuleGetFunction(&func, ...)        │
        │ → func = 0x7f8a4d001000 (GPU 0)        │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

Result:
- ker_add is a Kernel object for vector_add
- Compiled for GPU 0's architecture (SM 90)
- Loaded into GPU 0's context
- Can ONLY be launched on GPU 0
```

**Critical Point:** The kernel is context-bound!

```
GPU 0 Context (0x7f8a4c000000)
    │
    └─► Module (0x7f8a4d000000)
            │
            └─► Kernel vector_add (0x7f8a4d001000)
                    │
                    └─ Can ONLY execute on GPU 0!
```

---

## Phase 2: GPU 1 Setup

### Switch to GPU 1

```
┌─────────────────────────────────────────────────────────────┐
│ 5. Switch Active Device to GPU 1                            │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:47-48
──────────────────────────────────────────────────────────────

dev1 = Device(1)
    ↓
    Returns existing thread-local singleton for Device(1)
    (created during first Device() call)

dev1.set_current()
    ↓
    File: _device.pyx:1150-1203
    ──────────────────────────────────────────────────────────

    curr_ctx = _get_primary_context(1)
        ↓
        # Check if already have primary context for GPU 1
        try:
            primary_ctxs = _tls.primary_ctxs  # [ctx0, ctx1]

        ctx = primary_ctxs[1]
        if ctx == NULL:
            cuDevicePrimaryCtxRetain(&ctx, 1)
                ↓
                ┌────────────────────────────────────────┐
                │ CUDA Driver API Call                   │
                │ cuDevicePrimaryCtxRetain(&ctx, 1)      │
                │ → ctx = 0x7f8a5c000000 (GPU 1 context) │
                │ Creates primary context for GPU 1      │
                │ Returns: CUDA_SUCCESS                  │
                └────────────────────────────────────────┘

            primary_ctxs[1] = <uintptr_t>(ctx)

        return ctx  # 0x7f8a5c000000

    cuCtxSetCurrent(curr_ctx)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuCtxSetCurrent(0x7f8a5c000000)        │
        │ → Sets GPU 1 context as current        │
        │ Replaces GPU 0 context on stack        │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

Thread Context Stack:
┌──────────────────┐
│ GPU 1 Context    │ ← Now Current
│ 0x7f8a5c000000   │
└──────────────────┘

(GPU 0 context 0x7f8a4c000000 is still available,
 but not currently active)
```

### Create Stream for GPU 1

```
┌─────────────────────────────────────────────────────────────┐
│ 6. Create Stream on GPU 1                                   │
└─────────────────────────────────────────────────────────────┘

stream1 = dev1.create_stream()
    ↓
    cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, 0)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuStreamCreateWithPriority(&s, ...)    │
        │ → s = 0x7f8a5c001000 (stream on GPU 1) │
        │ Created in current context (GPU 1)     │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

Result: stream1 belongs to GPU 1's context
```

### Compile Kernel for GPU 1

```
┌─────────────────────────────────────────────────────────────┐
│ 7. Compile vector_sub for GPU 1 Architecture                │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:52-66
──────────────────────────────────────────────────────────────

# Get GPU 1 architecture (may differ from GPU 0!)
dev1.arch
    ↓
    cuDeviceGetAttribute(..., 1)  # Query device 1
    Example: returns "90" (same as GPU 0 in this case)

prog_sub = Program(code_sub, code_type="c++",
                   options={"std": "c++17", "arch": f"sm_{dev1.arch}"})

mod_sub = prog_sub.compile("cubin")
    ↓
    nvrtcCompileProgram(prog, ["--std=c++17", "--gpu-architecture=sm_90"])
    nvrtcGetCUBIN(prog, &cubin)

    # Load module into GPU 1 context (current context)
    cuModuleLoadDataEx(&module, cubin, ...)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuModuleLoadDataEx(&module, cubin, ...)│
        │ → module = 0x7f8a5d000000 (GPU 1)      │
        │ Loads into current context (GPU 1)     │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

ker_sub = mod_sub.get_kernel("vector_sub")
    ↓
    cuModuleGetFunction(&func, module, "vector_sub")
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuModuleGetFunction(&func, ...)        │
        │ → func = 0x7f8a5d001000 (GPU 1)        │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

Result:
- ker_sub is a Kernel object for vector_sub
- Compiled for GPU 1's architecture
- Loaded into GPU 1's context
- Can ONLY be launched on GPU 1
```

**State After Phase 2:**

```
GPU 0 Context                    GPU 1 Context
┌──────────────────┐            ┌──────────────────┐
│ 0x7f8a4c000000   │            │ 0x7f8a5c000000   │ ← Current
│                  │            │                  │
│ Stream:          │            │ Stream:          │
│  0x7f8a4c001000  │            │  0x7f8a5c001000  │
│                  │            │                  │
│ Module:          │            │ Module:          │
│  0x7f8a4d000000  │            │  0x7f8a5d000000  │
│                  │            │                  │
│ Kernel:          │            │ Kernel:          │
│  vector_add      │            │  vector_sub      │
│  0x7f8a4d001000  │            │  0x7f8a5d001000  │
└──────────────────┘            └──────────────────┘
```

---

## Phase 3: Memory Allocation

### Allocate on GPU 0

```
┌─────────────────────────────────────────────────────────────┐
│ 8. Switch Back to GPU 0 and Allocate Memory                 │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:83-93
──────────────────────────────────────────────────────────────

dev0.set_current()
    ↓
    cuCtxSetCurrent(0x7f8a4c000000)  # GPU 0 context
        ↓
        Thread Context Stack:
        ┌──────────────────┐
        │ GPU 0 Context    │ ← Current again
        │ 0x7f8a4c000000   │
        └──────────────────┘

# CuPy allocates on current device
a = cp.random.random(50000, dtype=cp.float32)
b = cp.random.random(50000, dtype=cp.float32)
c = cp.empty_like(a)
    ↓
    CuPy internally:
    - Uses its own memory pool on GPU 0
    - Allocates via cudaMalloc or cudaMallocAsync
    - Stores device pointers: a.data.ptr, b.data.ptr, c.data.ptr

    Example addresses (on GPU 0):
    a.data.ptr = 0x7f8a6000000
    b.data.ptr = 0x7f8a6100000
    c.data.ptr = 0x7f8a6200000

Result: Three arrays allocated on GPU 0 memory
```

### Allocate on GPU 1

```
┌─────────────────────────────────────────────────────────────┐
│ 9. Switch to GPU 1 and Allocate Memory                      │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:105-109
──────────────────────────────────────────────────────────────

dev1.set_current()
    ↓
    cuCtxSetCurrent(0x7f8a5c000000)  # GPU 1 context

x = cp.random.random(50000, dtype=cp.float32)
y = cp.random.random(50000, dtype=cp.float32)
z = cp.empty_like(x)
    ↓
    CuPy allocates on GPU 1:
    x.data.ptr = 0x7f8a7000000  # GPU 1 memory!
    y.data.ptr = 0x7f8a7100000
    z.data.ptr = 0x7f8a7200000

Result: Three arrays allocated on GPU 1 memory
```

**Memory Layout:**

```
GPU 0 Memory                     GPU 1 Memory
┌──────────────────┐            ┌──────────────────┐
│ a: 0x7f8a6000000 │            │ x: 0x7f8a7000000 │
│    [50000 floats]│            │    [50000 floats]│
│                  │            │                  │
│ b: 0x7f8a6100000 │            │ y: 0x7f8a7100000 │
│    [50000 floats]│            │    [50000 floats]│
│                  │            │                  │
│ c: 0x7f8a6200000 │            │ z: 0x7f8a7200000 │
│    [50000 floats]│            │    [50000 floats]│
└──────────────────┘            └──────────────────┘

CANNOT access each other's memory without P2P!
```

---

## Phase 4: Stream Interop

### CuPy Stream Adaptor

CuPy uses its own stream management. We need to coordinate with cuda_core streams.

```
┌─────────────────────────────────────────────────────────────┐
│ 10. Create Stream Adaptors for CuPy Streams                 │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:72-78
──────────────────────────────────────────────────────────────

class StreamAdaptor:
    def __init__(self, obj):
        self.obj = obj  # CuPy stream object

    def __cuda_stream__(self):
        return (0, self.obj.ptr)  # Protocol: (version, stream_ptr)

Purpose: Wraps CuPy stream to expose __cuda_stream__ protocol
```

### GPU 0 Stream Coordination

```
┌─────────────────────────────────────────────────────────────┐
│ 11. Coordinate GPU 0 Streams                                │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:94-98
──────────────────────────────────────────────────────────────

# Get CuPy's current stream on GPU 0
cp_stream0 = dev0.create_stream(
    StreamAdaptor(cp.cuda.get_current_stream())
)
    ↓
    File: _stream.pyx:141-176
    ──────────────────────────────────────────────────────────

    # obj is StreamAdaptor
    if obj is not None:
        self._handle = _try_to_get_stream_ptr(obj)
            ↓
            obj.__cuda_stream__()
                ↓
                return (0, cupy_stream.ptr)

            # Extract CuPy's stream handle
            return <cydriver.CUstream><uintptr_t>(cupy_stream.ptr)

        self._owner = obj  # Keep reference
        return self

Result: cp_stream0 is a Stream object wrapping CuPy's stream

# Establish stream ordering
stream0.wait(cp_stream0)
    ↓
    File: _stream.pyx:269-304
    ──────────────────────────────────────────────────────────

    # cp_stream0 is a Stream, so use stream-based wait
    stream = <cydriver.CUstream><uintptr_t>(cp_stream0.handle)

    # Create temporary event, record on CuPy stream, wait on cuda_core stream
    with nogil:
        cuEventCreate(&event, CU_EVENT_DISABLE_TIMING)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuEventCreate(&event, ...)             │
            │ → event = 0x7f8a4c002000               │
            │ Returns: CUDA_SUCCESS                  │
            └────────────────────────────────────────┘

        cuEventRecord(event, cupy_stream)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuEventRecord(event, cupy_stream)      │
            │ → Records event on CuPy's stream       │
            │ Returns: CUDA_SUCCESS                  │
            └────────────────────────────────────────┘

        cuStreamWaitEvent(stream0, event, 0)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuStreamWaitEvent(stream0, event, 0)   │
            │ → stream0 waits for CuPy's work        │
            │ Returns: CUDA_SUCCESS                  │
            └────────────────────────────────────────┘

        cuEventDestroy(event)

Result: stream0 will wait for CuPy's memory allocation to complete
```

**Why This Matters:**

```
CuPy Stream (GPU 0)           cuda_core Stream 0
┌──────────────────┐         ┌──────────────────┐
│ Allocate a       │         │                  │
│ Allocate b       │         │                  │
│ Allocate c       │         │                  │
│ Initialize data  │         │                  │
│      ↓           │         │                  │
│  [Record Event]  │────────►│  [Wait Event]    │
└──────────────────┘         │      ↓           │
                              │  Launch kernel   │
                              │  (safe to access │
                              │   a, b, c now!)  │
                              └──────────────────┘
```

### GPU 1 Stream Coordination

Same pattern for GPU 1:

```
cp_stream1 = dev1.create_stream(StreamAdaptor(cp.cuda.get_current_stream()))
stream1.wait(cp_stream1)
```

---

## Phase 5: Concurrent Execution

### Launch on GPU 0

```
┌─────────────────────────────────────────────────────────────┐
│ 12. Launch vector_add Kernel on GPU 0                       │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:101
──────────────────────────────────────────────────────────────

launch(stream0, config0, ker_add,
       a.data.ptr, b.data.ptr, c.data.ptr, cp.uint64(50000))
    ↓
    File: _launcher.pyx:42-99
    ──────────────────────────────────────────────────────────

    # Marshal arguments
    kernel_args = ParamHolder((a.data.ptr, b.data.ptr, c.data.ptr, 50000))

    # Launch
    cuLaunchKernelEx(drv_cfg, ker_add._handle, args_ptr, 0)
        ↓
        ┌────────────────────────────────────────────────────────┐
        │ CUDA Driver API Call                                   │
        │ cuLaunchKernelEx(                                      │
        │   config: {grid=196, block=256, stream=stream0},       │
        │   kernel=0x7f8a4d001000,  ← GPU 0 kernel               │
        │   args=[&a, &b, &c, &N]                                │
        │ )                                                      │
        │ → Kernel executing on GPU 0                            │
        │ Returns: CUDA_SUCCESS                                  │
        └────────────────────────────────────────────────────────┘

Result: vector_add kernel running asynchronously on GPU 0
```

### Launch on GPU 1

```
┌─────────────────────────────────────────────────────────────┐
│ 13. Launch vector_sub Kernel on GPU 1                       │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:115
──────────────────────────────────────────────────────────────

launch(stream1, config1, ker_sub,
       x.data.ptr, y.data.ptr, z.data.ptr, cp.uint64(50000))
    ↓
    cuLaunchKernelEx(drv_cfg, ker_sub._handle, args_ptr, 0)
        ↓
        ┌────────────────────────────────────────────────────────┐
        │ CUDA Driver API Call                                   │
        │ cuLaunchKernelEx(                                      │
        │   config: {grid=196, block=256, stream=stream1},       │
        │   kernel=0x7f8a5d001000,  ← GPU 1 kernel               │
        │   args=[&x, &y, &z, &N]                                │
        │ )                                                      │
        │ → Kernel executing on GPU 1                            │
        │ Returns: CUDA_SUCCESS                                  │
        └────────────────────────────────────────────────────────┘

Result: vector_sub kernel running asynchronously on GPU 1
```

**Critical:** Both kernels are now executing **concurrently** on different GPUs!

```
Timeline:
──────────────────────────────────────────────────────────────
         launch()         launch()
GPU 0:   ──┼───────────────►[vector_add executing...]
           │
GPU 1:   ──┼──────────────────┼─────────►[vector_sub executing...]
           │                  │
         CPU continues without waiting
```

---

## Phase 6: Synchronization

### Synchronize GPU 0

```
┌─────────────────────────────────────────────────────────────┐
│ 14. Wait for GPU 0 Completion                               │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:118-120
──────────────────────────────────────────────────────────────

dev0.set_current()
    ↓
    cuCtxSetCurrent(0x7f8a4c000000)  # Switch back to GPU 0

stream0.sync()
    ↓
    cuStreamSynchronize(stream0)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuStreamSynchronize(0x7f8a4c001000)    │
        │ → Blocks until GPU 0 stream completes  │
        │ → vector_add finished                  │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

assert cp.allclose(c, a + b)
    ↓
    CuPy copies results back to CPU and verifies
    ✓ Verification passes!

Result: GPU 0 computation complete and verified
```

### Synchronize GPU 1

```
┌─────────────────────────────────────────────────────────────┐
│ 15. Wait for GPU 1 Completion                               │
└─────────────────────────────────────────────────────────────┘

File: simple_multi_gpu_example.py:122-123
──────────────────────────────────────────────────────────────

dev1.set_current()
    ↓
    cuCtxSetCurrent(0x7f8a5c000000)  # Switch to GPU 1

stream1.sync()
    ↓
    cuStreamSynchronize(stream1)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuStreamSynchronize(0x7f8a5c001000)    │
        │ → Blocks until GPU 1 stream completes  │
        │ → vector_sub finished                  │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

assert cp.allclose(z, x - y)
    ↓
    ✓ Verification passes!

Result: GPU 1 computation complete and verified
```

---

## Complete Timeline

### Chronological Execution Flow

```
Time →
──────────────────────────────────────────────────────────────

CPU Thread:
│
├─► Device(0), set_current()
├─► Compile ker_add for GPU 0
├─► Device(1), set_current()
├─► Compile ker_sub for GPU 1
├─► set_current(GPU 0)
├─► Allocate a,b,c on GPU 0 (via CuPy)
├─► set_current(GPU 1)
├─► Allocate x,y,z on GPU 1 (via CuPy)
├─► launch(stream0, ker_add, ...)  ─┐
├─► launch(stream1, ker_sub, ...)  ─┼─► Both kernels launch
│                                   │   CPU continues
│                                   │
├─► set_current(GPU 0)              │
├─► stream0.sync()  ◄───────────────┘   Wait for GPU 0
│                       [blocks CPU]
│
├─► verify GPU 0 results
├─► set_current(GPU 1)
├─► stream1.sync()  ◄───────────────┐   Wait for GPU 1
│                       [blocks CPU] │
├─► verify GPU 1 results             │
└─► print("done")                    │
                                     │
GPU 0:                               │
    ├────────┬──────────────────────►│
    compile  launch                  │ vector_add executes
                                     │
GPU 1:                               │
    ├────────┬──────────────────────►┼───────────────────────►
    compile  launch                  │ vector_sub executes
                                    sync
```

### Key Observations

1. **Compilation is sequential** - One GPU at a time due to context switching
2. **Memory allocation is sequential** - Switch between GPUs
3. **Kernel launches are async** - Both happen quickly, then CPU continues
4. **Kernel execution is parallel** - Both GPUs compute simultaneously
5. **Synchronization is sequential** - Wait for each GPU in order

---

## Key Takeaways

### Multi-GPU Best Practices

1. **Context Management:**
   ```python
   dev0.set_current()  # Always set before GPU operations
   # ... work on GPU 0 ...
   dev1.set_current()  # Switch before GPU 1 operations
   # ... work on GPU 1 ...
   ```

2. **Architecture-Specific Compilation:**
   ```python
   # Compile for each GPU's architecture
   prog0 = Program(code, options={"arch": f"sm_{dev0.arch}"})
   prog1 = Program(code, options={"arch": f"sm_{dev1.arch}"})
   ```

3. **Stream Interoperability:**
   ```python
   # Coordinate with external libraries
   stream.wait(external_stream)  # Establish dependencies
   ```

4. **Memory Locality:**
   ```python
   # Data on GPU 0 cannot be accessed by GPU 1
   # Need explicit P2P or copy operations
   ```

### Performance Benefits

**Without Multi-GPU:**
```
GPU 0: [====== compute ======]
GPU 1: [idle                ]
Total Time: T
```

**With Multi-GPU:**
```
GPU 0: [====== compute ======]
GPU 1: [====== compute ======]
Total Time: ~T/2 (if balanced)
```

### Common Pitfalls

1. **Forgetting `set_current()`:**
   ```python
   # WRONG:
   dev0.set_current()
   # ... do work ...
   launch(stream1, ker1, ...)  # ker1 belongs to GPU 1!
   # Error: context mismatch

   # RIGHT:
   dev1.set_current()
   launch(stream1, ker1, ...)
   ```

2. **Cross-GPU Memory Access:**
   ```python
   # WRONG:
   dev0.set_current()
   a = allocate(1024)  # On GPU 0
   dev1.set_current()
   launch(stream1, kernel, a.ptr, ...)  # GPU 1 can't access GPU 0 memory!

   # Need: P2P access or explicit copy
   ```

3. **Stream Coordination:**
   ```python
   # WRONG: Race condition
   allocate_on_cupy_stream()
   launch(cuda_core_stream, ...)  # May read before allocation completes

   # RIGHT:
   cuda_core_stream.wait(cupy_stream)  # Establish dependency
   launch(cuda_core_stream, ...)
   ```

---

## CUDA API Summary

| Phase | Operation | CUDA Driver Call | GPU |
|-------|-----------|------------------|-----|
| Setup | Initialize | `cuInit(0)` | All |
| Setup | Get device count | `cudaGetDeviceCount()` | All |
| Setup | Get GPU 0 context | `cuDevicePrimaryCtxRetain(&ctx, 0)` | 0 |
| Setup | Set GPU 0 active | `cuCtxSetCurrent(ctx0)` | 0 |
| Setup | Create stream 0 | `cuStreamCreateWithPriority(&s0, ...)` | 0 |
| Compile | Compile for GPU 0 | `nvrtcCompileProgram(...)` | 0 |
| Compile | Load module on GPU 0 | `cuModuleLoadDataEx(&mod0, ...)` | 0 |
| Setup | Get GPU 1 context | `cuDevicePrimaryCtxRetain(&ctx, 1)` | 1 |
| Setup | Set GPU 1 active | `cuCtxSetCurrent(ctx1)` | 1 |
| Setup | Create stream 1 | `cuStreamCreateWithPriority(&s1, ...)` | 1 |
| Compile | Compile for GPU 1 | `nvrtcCompileProgram(...)` | 1 |
| Compile | Load module on GPU 1 | `cuModuleLoadDataEx(&mod1, ...)` | 1 |
| Sync | Stream ordering | `cuEventRecord()`, `cuStreamWaitEvent()` | Both |
| Execute | Launch on GPU 0 | `cuLaunchKernelEx(..., s0)` | 0 |
| Execute | Launch on GPU 1 | `cuLaunchKernelEx(..., s1)` | 1 |
| Sync | Wait for GPU 0 | `cuStreamSynchronize(s0)` | 0 |
| Sync | Wait for GPU 1 | `cuStreamSynchronize(s1)` | 1 |

---

**For more details:**
- [ARCHITECTURE_cuda_core.md](./ARCHITECTURE_cuda_core.md) - Architecture overview
- [WALKTHROUGH_vector_add.md](./WALKTHROUGH_vector_add.md) - Single GPU example
- [WALKTHROUGH_memory_ipc.md](./WALKTHROUGH_memory_ipc.md) - Inter-process sharing
