# WALKTHROUGH: simpleP2P_test.py - Peer-to-Peer GPU Memory Access

> **Example:** [simpleP2P_test.py](../../cuda_bindings/examples/0_Introduction/simpleP2P_test.py)
> **Topic:** Peer-to-Peer (P2P) GPU memory access with CUDA Runtime API
> **Generated:** 2025-10-20

---

## Table of Contents

1. [Overview](#overview)
2. [Full Example Code](#full-example-code)
3. [Key Concepts](#key-concepts)
4. [Call Stack Overview](#call-stack-overview)
5. [Phase-by-Phase Execution Trace](#phase-by-phase-execution-trace)
6. [Complete Call Graph](#complete-call-graph)
7. [Key Takeaways](#key-takeaways)

---

## Overview

This example demonstrates **Peer-to-Peer (P2P) GPU memory access**, a CUDA feature that allows GPUs to directly access each other's memory without involving the host CPU. This enables:

- **Zero-copy cross-GPU access**: Kernels on one GPU can directly read/write another GPU's memory
- **High-bandwidth P2P transfers**: Direct GPU-to-GPU copies via NVLink or PCIe
- **Simplified multi-GPU programming**: No explicit staging through host memory

### What This Example Does

1. **Detects P2P capability** between GPU pairs using `cudaDeviceCanAccessPeer()`
2. **Enables P2P access** bidirectionally with `cudaDeviceEnablePeerAccess()`
3. **Benchmarks P2P transfers** using `cudaMemcpy()` with UVA (Unified Virtual Addressing)
4. **Cross-GPU kernel execution**:
   - Kernel on GPU 1 reads from GPU 0's memory, writes to GPU 1
   - Kernel on GPU 0 reads from GPU 1's memory, writes to GPU 0
5. **Verifies results** and cleans up with `cudaDeviceDisablePeerAccess()`

### Key Technologies

- **CUDA Runtime API** (`cudart`): Device management and memory operations
- **NVRTC**: Runtime kernel compilation
- **CUDA Driver API** (`cuda`): Kernel launching via `cuLaunchKernel()`
- **UVA (Unified Virtual Addressing)**: Single address space across all GPUs and host

---

## Full Example Code

```python
# simpleP2P_test.py
import ctypes
import numpy as np
from cuda.bindings import driver as cuda
from cuda.bindings import runtime as cudart
from common.helper_cuda import checkCudaErrors
from common import common

# Simple kernel that doubles input values
simplep2p = """\
extern "C"
__global__ void SimpleKernel(float *src, float *dst)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    dst[idx] = src[idx] * 2.0f;
}
"""

def main():
    # 1. Check for multi-GPU system
    gpu_n = checkCudaErrors(cudart.cudaGetDeviceCount())
    if gpu_n < 2:
        return

    # 2. Find P2P-capable GPU pair
    prop = [checkCudaErrors(cudart.cudaGetDeviceProperties(i)) for i in range(gpu_n)]
    p2pCapableGPUs = find_p2p_capable_pair(gpu_n)
    gpuid = [p2pCapableGPUs[0], p2pCapableGPUs[1]]

    # 3. Enable bidirectional P2P access
    checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
    checkCudaErrors(cudart.cudaDeviceEnablePeerAccess(gpuid[1], 0))
    checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
    checkCudaErrors(cudart.cudaDeviceEnablePeerAccess(gpuid[0], 0))

    # 4. Allocate memory on both GPUs and host
    buf_size = 1024 * 1024 * 16 * 4  # 16M floats = 64 MB
    checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
    g0 = checkCudaErrors(cudart.cudaMalloc(buf_size))
    checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
    g1 = checkCudaErrors(cudart.cudaMalloc(buf_size))
    h0 = checkCudaErrors(cudart.cudaMallocHost(buf_size))

    # 5. Benchmark P2P transfers (ping-pong between GPUs)
    start_event = checkCudaErrors(cudart.cudaEventCreateWithFlags(cudart.cudaEventBlockingSync))
    stop_event = checkCudaErrors(cudart.cudaEventCreateWithFlags(cudart.cudaEventBlockingSync))

    checkCudaErrors(cudart.cudaEventRecord(start_event, 0))
    for i in range(100):
        if i % 2 == 0:
            checkCudaErrors(cudart.cudaMemcpy(g1, g0, buf_size, cudart.cudaMemcpyDefault))
        else:
            checkCudaErrors(cudart.cudaMemcpy(g0, g1, buf_size, cudart.cudaMemcpyDefault))
    checkCudaErrors(cudart.cudaEventRecord(stop_event, 0))
    checkCudaErrors(cudart.cudaEventSynchronize(stop_event))
    time_memcpy = checkCudaErrors(cudart.cudaEventElapsedTime(start_event, stop_event))

    # 6. Prepare test data on host and copy to GPU 0
    h0_local = (ctypes.c_float * (buf_size // 4)).from_address(h0)
    for i in range(buf_size // 4):
        h0_local[i] = i % 4096
    checkCudaErrors(cudart.cudaMemcpy(g0, h0, buf_size, cudart.cudaMemcpyDefault))

    # 7. Run kernel on GPU 1, reading from GPU 0, writing to GPU 1
    checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
    kernelHelper1 = common.KernelHelper(simplep2p, gpuid[1])
    simpleKernel1 = kernelHelper1.getFunction(b"SimpleKernel")

    threads = cudart.dim3(512, 1, 1)
    blocks = cudart.dim3((buf_size // 4) // 512, 1, 1)

    kernelArgs1 = ((g0, g1), (ctypes.c_void_p, ctypes.c_void_p))
    checkCudaErrors(cuda.cuLaunchKernel(simpleKernel1, blocks.x, blocks.y, blocks.z,
                                        threads.x, threads.y, threads.z,
                                        0, 0, kernelArgs1, 0))
    checkCudaErrors(cudart.cudaDeviceSynchronize())

    # 8. Run kernel on GPU 0, reading from GPU 1, writing to GPU 0
    checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
    kernelHelper0 = common.KernelHelper(simplep2p, gpuid[0])
    simpleKernel0 = kernelHelper0.getFunction(b"SimpleKernel")

    kernelArgs0 = ((g1, g0), (ctypes.c_void_p, ctypes.c_void_p))
    checkCudaErrors(cuda.cuLaunchKernel(simpleKernel0, blocks.x, blocks.y, blocks.z,
                                        threads.x, threads.y, threads.z,
                                        0, 0, kernelArgs0, 0))
    checkCudaErrors(cudart.cudaDeviceSynchronize())

    # 9. Verify results (should be original * 2 * 2 = * 4)
    checkCudaErrors(cudart.cudaMemcpy(h0, g0, buf_size, cudart.cudaMemcpyDefault))
    for i in range(buf_size // 4):
        assert h0_local[i] == float(i % 4096) * 4.0

    # 10. Cleanup: disable P2P and free resources
    checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
    checkCudaErrors(cudart.cudaDeviceDisablePeerAccess(gpuid[1]))
    checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
    checkCudaErrors(cudart.cudaDeviceDisablePeerAccess(gpuid[0]))

    checkCudaErrors(cudart.cudaFree(g0))
    checkCudaErrors(cudart.cudaFree(g1))
    checkCudaErrors(cudart.cudaFreeHost(h0))
```

---

## Key Concepts

### 1. Peer-to-Peer (P2P) Access

P2P allows direct GPU-to-GPU memory access:

```
Without P2P:                    With P2P:
GPU 0 → Host → GPU 1            GPU 0 ←→ GPU 1
   (2 copies)                     (direct)
```

**Hardware Requirements:**
- GPUs on same PCIe root complex, OR
- Connected via NVLink

**Software Requirements:**
- `cudaDeviceCanAccessPeer()` returns true
- `cudaDeviceEnablePeerAccess()` called

### 2. Unified Virtual Addressing (UVA)

UVA provides a single 64-bit address space for all memory:

```
Traditional (pre-UVA):          With UVA:
GPU 0: 0x0 - 0xFFFF...          0x0000000000 - 0x00FFFFFFFF (GPU 0)
GPU 1: 0x0 - 0xFFFF...          0x0100000000 - 0x01FFFFFFFF (GPU 1)
Host:  0x0 - 0xFFFF...          0x7F00000000 - 0x7FFFFFFFFF (Host)
(overlapping addresses)          (unique addresses)
```

**Benefits:**
- `cudaMemcpy()` automatically determines source/target device from pointers
- No need for `cudaMemcpyPeer()` or explicit device IDs
- Simplified multi-GPU programming

### 3. P2P Capability Detection

Not all GPU pairs support P2P:

| Scenario | P2P Capable? |
|----------|--------------|
| 2 GPUs on same PCIe switch | ✅ Yes |
| 2 GPUs connected via NVLink | ✅ Yes |
| 2 GPUs on different PCIe roots | ❌ No |
| Integrated + Discrete GPU | ❌ Usually No |
| Different GPU architectures | ⚠️ Depends |

### 4. P2P Access States

P2P access is bidirectional but must be enabled separately:

```
Initial State:
  GPU 0 ─✗─> GPU 1
  GPU 0 <─✗─ GPU 1

After cudaDeviceEnablePeerAccess(1, 0) on GPU 0:
  GPU 0 ─✓─> GPU 1
  GPU 0 <─✗─ GPU 1

After cudaDeviceEnablePeerAccess(0, 0) on GPU 1:
  GPU 0 ─✓─> GPU 1
  GPU 0 <─✓─ GPU 1
```

---

## Call Stack Overview

### High-Level Flow

```
User Code (simpleP2P_test.py)
    ↓
Python Wrappers (cudart, cuda)
    ↓
Cython Bindings (cyruntime.pyx, cydriver.pyx)
    ↓
CUDA Libraries (libcudart.so, libcuda.so)
    ↓
GPU Driver
    ↓
GPU Hardware (PCIe/NVLink P2P)
```

### Major Phases

1. **System Discovery** - Detect GPUs and P2P capability
2. **P2P Setup** - Enable bidirectional P2P access
3. **Memory Allocation** - Allocate buffers on both GPUs
4. **P2P Benchmarking** - Measure transfer bandwidth
5. **Kernel Compilation** - Compile kernel for each GPU
6. **Cross-GPU Execution** - Run kernels accessing peer memory
7. **Verification** - Check results
8. **Cleanup** - Disable P2P and free resources

---

## Phase-by-Phase Execution Trace

### Phase 1: System Discovery and P2P Capability Detection

**User Code:**
```python
# Get device count
gpu_n = checkCudaErrors(cudart.cudaGetDeviceCount())
# gpu_n = 2

# Get device properties
prop = [checkCudaErrors(cudart.cudaGetDeviceProperties(i)) for i in range(gpu_n)]
# prop[0].name = "NVIDIA A100-SXM4-40GB"
# prop[1].name = "NVIDIA A100-SXM4-40GB"
```

**Call Trace:**

```
Python: cudart.cudaGetDeviceCount()
    ↓
[cudart.py:6842](../../cuda_bindings/cuda/bindings/cudart.py#L6842)
def cudaGetDeviceCount():
    cdef int count
    err = m_global.lazyInit()
    err = ccudart.cudaGetDeviceCount(&count)
    return (cudaError_t(err), count)
    ↓
[cyruntime.pyx.in:3156](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L3156)
cdef cudaError_t cudaGetDeviceCount(int* count) nogil
    ↓
libcudart.so: cudaGetDeviceCount()
    ↓
    → Returns count = 2
```

**Check P2P Capability:**

```python
# Check if GPU i can access GPU j
i_access_j = checkCudaErrors(cudart.cudaDeviceCanAccessPeer(i, j))
# i=0, j=1 → i_access_j = 1 (True)
```

**Call Trace:**

```
Python: cudart.cudaDeviceCanAccessPeer(0, 1)
    ↓
[cudart.py:3819](../../cuda_bindings/cuda/bindings/cudart.py#L3819)
def cudaDeviceCanAccessPeer(device: int, peerDevice: int):
    cdef int canAccessPeer
    err = m_global.lazyInit()
    err = ccudart.cudaDeviceCanAccessPeer(&canAccessPeer, device, peerDevice)
    return (cudaError_t(err), canAccessPeer)
    ↓
[cyruntime.pyx.in:1487](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L1487)
cdef cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) nogil
    ↓
libcudart.so: cudaDeviceCanAccessPeer(&canAccessPeer, 0, 1)
    ↓
GPU Driver: Check P2P topology
    - Are GPUs on same PCIe root complex? → Yes
    - Are GPUs connected via NVLink? → Yes (A100s)
    - Check peer access capability bits
    ↓
    → canAccessPeer = 1 (P2P supported)
    → Returns cudaSuccess
```

**Result:**
```
> Peer access from NVIDIA A100-SXM4-40GB (GPU0) -> NVIDIA A100-SXM4-40GB (GPU1) : Yes
> Peer access from NVIDIA A100-SXM4-40GB (GPU1) -> NVIDIA A100-SXM4-40GB (GPU0) : Yes

P2P-capable pair found: gpuid = [0, 1]
```

---

### Phase 2: Enable Bidirectional P2P Access

**User Code:**
```python
# Enable GPU 0 to access GPU 1
checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
checkCudaErrors(cudart.cudaDeviceEnablePeerAccess(gpuid[1], 0))

# Enable GPU 1 to access GPU 0
checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
checkCudaErrors(cudart.cudaDeviceEnablePeerAccess(gpuid[0], 0))
```

**Call Trace - Enable GPU 0 → GPU 1:**

```
Python: cudart.cudaSetDevice(0)
    ↓
[cudart.py:23148](../../cuda_bindings/cuda/bindings/cudart.py#L23148)
def cudaSetDevice(device: int):
    err = m_global.lazyInit()
    err = ccudart.cudaSetDevice(device)
    return cudaError_t(err)
    ↓
[cyruntime.pyx.in:10896](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L10896)
cdef cudaError_t cudaSetDevice(int device) nogil
    ↓
libcudart.so: cudaSetDevice(0)
    ↓
    → Sets current device context to GPU 0
    → Returns cudaSuccess
```

**Enable P2P Access:**

```
Python: cudart.cudaDeviceEnablePeerAccess(1, 0)
    ↓
[cudart.py:4074](../../cuda_bindings/cuda/bindings/cudart.py#L4074)
def cudaDeviceEnablePeerAccess(peerDevice: int, flags: int):
    err = m_global.lazyInit()
    err = ccudart.cudaDeviceEnablePeerAccess(peerDevice, flags)
    return cudaError_t(err)
    ↓
[cyruntime.pyx.in:1647](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L1647)
cdef cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) nogil
    ↓
libcudart.so: cudaDeviceEnablePeerAccess(1, 0)
    ↓
GPU Driver:
    - Current device: GPU 0
    - Peer device: GPU 1
    - Map GPU 1's address space into GPU 0's page tables
    - Enable P2P BAR (Base Address Register) access
    - Set up NVLink routing (if available)
    ↓
    → P2P access enabled: GPU 0 can now access GPU 1's memory
    → Returns cudaSuccess
```

**Repeat for GPU 1 → GPU 0:**

```
cudaSetDevice(1)
    → Current device = GPU 1

cudaDeviceEnablePeerAccess(0, 0)
    → GPU 1 can now access GPU 0's memory
    → Bidirectional P2P now fully enabled
```

**Result:**
```
Enabling peer access between GPU0 and GPU1...
✅ GPU 0 → GPU 1 access enabled
✅ GPU 1 → GPU 0 access enabled
```

---

### Phase 3: Memory Allocation

**User Code:**
```python
buf_size = 1024 * 1024 * 16 * np.dtype(np.float32).itemsize
# buf_size = 67108864 bytes = 64 MB

# Allocate on GPU 0
checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
g0 = checkCudaErrors(cudart.cudaMalloc(buf_size))

# Allocate on GPU 1
checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
g1 = checkCudaErrors(cudart.cudaMalloc(buf_size))

# Allocate pinned host memory
h0 = checkCudaErrors(cudart.cudaMallocHost(buf_size))
```

**Call Trace - GPU 0 Allocation:**

```
Python: cudart.cudaMalloc(67108864)
    ↓
[cudart.py:14086](../../cuda_bindings/cuda/bindings/cudart.py#L14086)
def cudaMalloc(size: int):
    cdef void* devPtr = NULL
    err = m_global.lazyInit()
    err = ccudart.cudaMalloc(&devPtr, size)
    return (cudaError_t(err), <size_t>devPtr)
    ↓
[cyruntime.pyx.in:6506](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L6506)
cdef cudaError_t cudaMalloc(void** devPtr, size_t size) nogil
    ↓
libcudart.so: cudaMalloc(&devPtr, 67108864)
    ↓
GPU Driver:
    - Current device: GPU 0
    - Allocate 64 MB from GPU 0's global memory
    - Return UVA pointer (unique across all devices)
    ↓
    → devPtr = 0x7f8a00000000 (example UVA address)
    → Returns cudaSuccess
```

**Call Trace - Host Allocation:**

```
Python: cudart.cudaMallocHost(67108864)
    ↓
[cudart.py:14238](../../cuda_bindings/cuda/bindings/cudart.py#L14238)
def cudaMallocHost(size: int):
    cdef void* ptr = NULL
    err = m_global.lazyInit()
    err = ccudart.cudaMallocHost(&ptr, size)
    return (cudaError_t(err), <size_t>ptr)
    ↓
[cyruntime.pyx.in:6593](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L6593)
cdef cudaError_t cudaMallocHost(void** ptr, size_t size) nogil
    ↓
libcudart.so: cudaMallocHost(&ptr, 67108864)
    ↓
Host Memory Subsystem:
    - Allocate 64 MB pinned (page-locked) memory
    - Register with CUDA for DMA access
    - Return UVA pointer
    ↓
    → ptr = 0x7fff00000000 (example UVA address)
    → Returns cudaSuccess
```

**Result:**
```
Allocating buffers (64MB on GPU0, GPU1 and CPU Host)...
✅ g0 = 0x7f8a00000000 (GPU 0, 64 MB)
✅ g1 = 0x7f8b00000000 (GPU 1, 64 MB)
✅ h0 = 0x7fff00000000 (Host, 64 MB, pinned)

UVA Address Space:
  0x7f8a00000000 - 0x7f8a03ffffff : GPU 0 memory
  0x7f8b00000000 - 0x7f8b03ffffff : GPU 1 memory
  0x7fff00000000 - 0x7fff03ffffff : Host memory
```

---

### Phase 4: P2P Transfer Benchmark

**User Code:**
```python
# Create timing events
start_event = checkCudaErrors(cudart.cudaEventCreateWithFlags(cudart.cudaEventBlockingSync))
stop_event = checkCudaErrors(cudart.cudaEventCreateWithFlags(cudart.cudaEventBlockingSync))

# Record start
checkCudaErrors(cudart.cudaEventRecord(start_event, cudart.cudaStream_t(0)))

# Ping-pong copy 100 times
for i in range(100):
    if i % 2 == 0:
        checkCudaErrors(cudart.cudaMemcpy(g1, g0, buf_size, cudart.cudaMemcpyKind.cudaMemcpyDefault))
    else:
        checkCudaErrors(cudart.cudaMemcpy(g0, g1, buf_size, cudart.cudaMemcpyKind.cudaMemcpyDefault))

# Record stop and measure elapsed time
checkCudaErrors(cudart.cudaEventRecord(stop_event, cudart.cudaStream_t(0)))
checkCudaErrors(cudart.cudaEventSynchronize(stop_event))
time_memcpy = checkCudaErrors(cudart.cudaEventElapsedTime(start_event, stop_event))
```

**Call Trace - Event Recording:**

```
Python: cudart.cudaEventRecord(start_event, 0)
    ↓
[cudart.py:5122](../../cuda_bindings/cuda/bindings/cudart.py#L5122)
def cudaEventRecord(event, stream):
    err = m_global.lazyInit()
    err = ccudart.cudaEventRecord(<ccudart.cudaEvent_t>(<size_t>event),
                                   <ccudart.cudaStream_t>(<size_t>stream))
    return cudaError_t(err)
    ↓
[cyruntime.pyx.in:2047](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L2047)
cdef cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) nogil
    ↓
libcudart.so: cudaEventRecord(event, stream)
    ↓
    → Records timestamp on default stream (stream 0)
    → Returns cudaSuccess
```

**Call Trace - P2P Memory Copy:**

```
Python: cudart.cudaMemcpy(g1, g0, 67108864, cudaMemcpyDefault)
    ↓
[cudart.py:15059](../../cuda_bindings/cuda/bindings/cudart.py#L15059)
def cudaMemcpy(dst, src, count: int, kind: cudaMemcpyKind):
    err = m_global.lazyInit()
    err = ccudart.cudaMemcpy(<void*>(<size_t>dst), <const void*>(<size_t>src),
                             count, <ccudart.cudaMemcpyKind>kind.value)
    return cudaError_t(err)
    ↓
[cyruntime.pyx.in:6980](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L6980)
cdef cudaError_t cudaMemcpy(void* dst, const void* src, size_t count,
                            cudaMemcpyKind kind) nogil
    ↓
libcudart.so: cudaMemcpy(dst=g1, src=g0, count=67108864, kind=cudaMemcpyDefault)
    ↓
GPU Driver with UVA:
    - Examine pointer addresses:
      src = 0x7f8a00000000 → GPU 0 memory
      dst = 0x7f8b00000000 → GPU 1 memory
    - Determine copy type: GPU-to-GPU (P2P)
    - Check if P2P enabled: Yes (from Phase 2)
    ↓
    → Route copy via NVLink/PCIe P2P path
    → Direct GPU 0 → GPU 1 transfer (no host involvement)
    → Returns cudaSuccess
```

**Timing Measurement:**

```
Python: cudart.cudaEventElapsedTime(start_event, stop_event)
    ↓
[cudart.py:5003](../../cuda_bindings/cuda/bindings/cudart.py#L5003)
def cudaEventElapsedTime(start, end):
    cdef float ms
    err = m_global.lazyInit()
    err = ccudart.cudaEventElapsedTime(&ms,
                                       <ccudart.cudaEvent_t>(<size_t>start),
                                       <ccudart.cudaEvent_t>(<size_t>end))
    return (cudaError_t(err), ms)
    ↓
[cyruntime.pyx.in:1997](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L1997)
cdef cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) nogil
    ↓
libcudart.so: cudaEventElapsedTime(&ms, start, end)
    ↓
    → ms = 42.3 (example: 42.3 milliseconds for 100 copies)
    → Returns cudaSuccess
```

**Result:**
```
cudaMemcpyPeer / cudaMemcpy between GPU0 and GPU1: 151.23GB/s

Calculation:
  - Total data: 100 copies × 64 MB = 6400 MB
  - Time: 42.3 ms
  - Bandwidth: 6400 MB / 0.0423 s = 151232 MB/s ≈ 151.23 GB/s

(NVLink 3.0 on A100: 600 GB/s theoretical, ~150 GB/s practical)
```

---

### Phase 5: Kernel Compilation with NVRTC

**User Code:**
```python
# Compile kernel for GPU 1
checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
kernelHelper[1] = common.KernelHelper(simplep2p, gpuid[1])
_simpleKernel[1] = kernelHelper[1].getFunction(b"SimpleKernel")
```

**Call Trace - KernelHelper Initialization:**

```
Python: common.KernelHelper(simplep2p, gpuid[1])
    ↓
[common.py:46](../../cuda_bindings/examples/common/common.py#L46)
class KernelHelper:
    def __init__(self, code, devID):
        # Create NVRTC program
        prog = checkCudaErrors(nvrtc.nvrtcCreateProgram(
            str.encode(code), b"sourceCode.cu", 0, None, None))
        ↓
[nvrtc.py:1896](../../cuda_bindings/cuda/bindings/nvrtc.py#L1896)
def nvrtcCreateProgram(src: bytes, name: bytes, numHeaders: int,
                       headers, includeNames):
    cdef cnvrtc.nvrtcProgram prog
    err = m_global.lazyInit()
    err = cnvrtc.nvrtcCreateProgram(&prog, src, name, numHeaders,
                                    NULL, NULL)
    return (nvrtcResult(err), <size_t>prog)
    ↓
[cynvrtc.pyx.in:548](../../cuda_bindings/cuda/bindings/cynvrtc.pyx.in#L548)
cdef nvrtcResult nvrtcCreateProgram(nvrtcProgram* prog, const char* src,
                                    const char* name, int numHeaders,
                                    const char* const* headers,
                                    const char* const* includeNames) nogil
    ↓
libnvrtc.so: nvrtcCreateProgram(&prog, src, "sourceCode.cu", 0, NULL, NULL)
    ↓
NVRTC Compiler:
    - Parse CUDA C++ source code
    - Create internal program representation
    ↓
    → prog = nvrtcProgram handle (opaque pointer)
    → Returns NVRTC_SUCCESS
```

**Determine Target Architecture:**

```python
# Get device compute capability
major = checkCudaErrors(cudart.cudaDeviceGetAttribute(
    cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor, devID))
minor = checkCudaErrors(cudart.cudaDeviceGetAttribute(
    cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor, devID))
# For A100: major = 8, minor = 0

# Determine output format
_, nvrtc_minor = checkCudaErrors(nvrtc.nvrtcVersion())
use_cubin = nvrtc_minor >= 1
prefix = "sm" if use_cubin else "compute"
arch_arg = f"--gpu-architecture={prefix}_{major}{minor}"
# arch_arg = "--gpu-architecture=sm_80"
```

**Compile to CUBIN:**

```python
opts = [
    b"--fmad=true",
    b"--gpu-architecture=sm_80",
    b"--std=c++17",
    b"-default-device",
    b"--include-path=/usr/local/cuda/include",
]

checkCudaErrors(nvrtc.nvrtcCompileProgram(prog, len(opts), opts))
    ↓
[nvrtc.py:1530](../../cuda_bindings/cuda/bindings/nvrtc.py#L1530)
def nvrtcCompileProgram(prog, numOptions: int, options):
    err = m_global.lazyInit()
    cdef const char** coptions = <const char**>0
    # ... prepare options array ...
    err = cnvrtc.nvrtcCompileProgram(<cnvrtc.nvrtcProgram>(<size_t>prog),
                                     numOptions, coptions)
    return nvrtcResult(err)
    ↓
[cynvrtc.pyx.in:458](../../cuda_bindings/cuda/bindings/cynvrtc.pyx.in#L458)
cdef nvrtcResult nvrtcCompileProgram(nvrtcProgram prog, int numOptions,
                                     const char* const* options) nogil
    ↓
libnvrtc.so: nvrtcCompileProgram(prog, 5, options)
    ↓
NVRTC Compiler:
    - Parse CUDA C++ code
    - Apply optimizations (fmad, etc.)
    - Generate SASS for sm_80 (A100 architecture)
    - Package as CUBIN binary
    ↓
    → Compilation successful
    → Returns NVRTC_SUCCESS
```

**Extract CUBIN:**

```python
dataSize = checkCudaErrors(nvrtc.nvrtcGetCUBINSize(prog))
data = b" " * dataSize
checkCudaErrors(nvrtc.nvrtcGetCUBIN(prog, data))
    ↓
[nvrtc.py:1720](../../cuda_bindings/cuda/bindings/nvrtc.py#L1720)
def nvrtcGetCUBIN(prog, cubin: bytes):
    err = m_global.lazyInit()
    err = cnvrtc.nvrtcGetCUBIN(<cnvrtc.nvrtcProgram>(<size_t>prog),
                               <char*>cubin)
    return nvrtcResult(err)
    ↓
[cynvrtc.pyx.in:678](../../cuda_bindings/cuda/bindings/cynvrtc.pyx.in#L678)
cdef nvrtcResult nvrtcGetCUBIN(nvrtcProgram prog, char* cubin) nogil
    ↓
libnvrtc.so: nvrtcGetCUBIN(prog, cubin)
    ↓
    → Copies CUBIN binary to output buffer
    → dataSize = 12345 bytes (example)
    → Returns NVRTC_SUCCESS
```

**Load Module:**

```python
self.module = checkCudaErrors(cuda.cuModuleLoadData(np.char.array(data)))
    ↓
[driver.py:17123](../../cuda_bindings/cuda/bindings/driver.py#L17123)
def cuModuleLoadData(image):
    cdef CUmodule module
    err = m_global.lazyInit()
    err = ccuda.cuModuleLoadData(&module, <const void*>(<size_t>int(image)))
    return (CUresult(err), <size_t>module)
    ↓
[cydriver.pyx.in:7979](../../cuda_bindings/cuda/bindings/cydriver.pyx.in#L7979)
cdef CUresult cuModuleLoadData(CUmodule* module, const void* image) nogil
    ↓
libcuda.so: cuModuleLoadData(&module, cubin_data)
    ↓
GPU Driver:
    - Parse CUBIN format
    - Load kernel code to GPU 1's memory
    - Relocate and link kernel
    - Create module handle
    ↓
    → module = CUmodule handle
    → Returns CUDA_SUCCESS
```

**Get Kernel Function:**

```python
def getFunction(self, name):
    return checkCudaErrors(cuda.cuModuleGetFunction(self.module, name))
    ↓
[driver.py:17187](../../cuda_bindings/cuda/bindings/driver.py#L17187)
def cuModuleGetFunction(hmod, name: bytes):
    cdef CUfunction hfunc
    err = m_global.lazyInit()
    err = ccuda.cuModuleGetFunction(&hfunc,
                                    <CUmodule>(<size_t>hmod),
                                    <const char*>name)
    return (CUresult(err), <size_t>hfunc)
    ↓
[cydriver.pyx.in:8015](../../cuda_bindings/cuda/bindings/cydriver.pyx.in#L8015)
cdef CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod,
                                  const char* name) nogil
    ↓
libcuda.so: cuModuleGetFunction(&hfunc, module, "SimpleKernel")
    ↓
GPU Driver:
    - Look up "SimpleKernel" symbol in module
    - Return function handle
    ↓
    → hfunc = CUfunction handle
    → Returns CUDA_SUCCESS
```

**Result:**
```
Kernel compiled for GPU 1 (sm_80):
✅ Module loaded: 12345 bytes CUBIN
✅ Function handle: _simpleKernel[1]
```

---

### Phase 6: Cross-GPU Kernel Execution (GPU 1 reads GPU 0, writes GPU 1)

**User Code:**
```python
# Prepare host data and copy to GPU 0
h0_local = (ctypes.c_float * (buf_size // 4)).from_address(h0)
for i in range(buf_size // 4):
    h0_local[i] = i % 4096
checkCudaErrors(cudart.cudaMemcpy(g0, h0, buf_size, cudart.cudaMemcpyDefault))

# Set GPU 1 as active device
checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))

# Launch kernel on GPU 1
threads = cudart.dim3(512, 1, 1)
blocks = cudart.dim3((buf_size // 4) // 512, 1, 1)  # 32768 blocks

kernelArgs1 = ((g0, g1), (ctypes.c_void_p, ctypes.c_void_p))
checkCudaErrors(cuda.cuLaunchKernel(
    _simpleKernel[1],  # Kernel function
    blocks.x, blocks.y, blocks.z,  # Grid: 32768 x 1 x 1
    threads.x, threads.y, threads.z,  # Block: 512 x 1 x 1
    0,  # Shared memory: 0 bytes
    0,  # Stream: default stream
    kernelArgs1,  # Arguments: (src=g0, dst=g1)
    0   # Extra: NULL
))
```

**Call Trace - Kernel Launch:**

```
Python: cuda.cuLaunchKernel(_simpleKernel[1], 32768, 1, 1, 512, 1, 1,
                             0, 0, kernelArgs1, 0)
    ↓
[driver.py:13654](../../cuda_bindings/cuda/bindings/driver.py#L13654)
def cuLaunchKernel(f, gridDimX: int, gridDimY: int, gridDimZ: int,
                   blockDimX: int, blockDimY: int, blockDimZ: int,
                   sharedMemBytes: int, hStream, kernelParams, extra):
    err = m_global.lazyInit()
    # ... prepare kernel parameters ...
    err = ccuda.cuLaunchKernel(<CUfunction>(<size_t>f),
                               gridDimX, gridDimY, gridDimZ,
                               blockDimX, blockDimY, blockDimZ,
                               sharedMemBytes,
                               <CUstream>(<size_t>hStream),
                               <void**>ckernelParams,
                               <void**>cextra)
    return CUresult(err)
    ↓
[cydriver.pyx.in:6463](../../cuda_bindings/cuda/bindings/cydriver.pyx.in#L6463)
cdef CUresult cuLaunchKernel(CUfunction f,
                             unsigned int gridDimX, unsigned int gridDimY,
                             unsigned int gridDimZ,
                             unsigned int blockDimX, unsigned int blockDimY,
                             unsigned int blockDimZ,
                             unsigned int sharedMemBytes,
                             CUstream hStream,
                             void** kernelParams,
                             void** extra) nogil
    ↓
libcuda.so: cuLaunchKernel(func, 32768, 1, 1, 512, 1, 1, 0, stream, params, NULL)
    ↓
GPU Driver:
    - Current device: GPU 1
    - Grid configuration: 32768 blocks × 512 threads = 16,777,216 threads
    - Kernel arguments:
        args[0] = g0 = 0x7f8a00000000 (GPU 0 memory!)
        args[1] = g1 = 0x7f8b00000000 (GPU 1 memory)
    - Check P2P access: GPU 1 can access GPU 0? → Yes
    ↓
    → Queue kernel launch on GPU 1's command buffer
    → Returns CUDA_SUCCESS immediately (async)
```

**GPU 1 Kernel Execution:**

```
GPU 1 Hardware:
    - Launch 32768 blocks (each with 512 threads)
    - Each thread executes:

    __global__ void SimpleKernel(float *src, float *dst) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        // idx ranges from 0 to 16,777,215

        // Read from GPU 0's memory (P2P access)
        float value = src[idx];  // src = g0 (GPU 0)

        // Compute result
        float result = value * 2.0f;

        // Write to GPU 1's memory (local)
        dst[idx] = result;  // dst = g1 (GPU 1)
    }
    ↓
P2P Memory Access Flow:
    Thread on GPU 1 → Read src[idx] → GPU 0's memory @ 0x7f8a00000000
        ↓
    NVLink/PCIe P2P read request
        ↓
    GPU 0 returns data value
        ↓
    Thread computes: result = value * 2.0f
        ↓
    Thread writes to GPU 1's local memory @ 0x7f8b00000000

    Example for idx=0:
      src[0] = 0.0 (from GPU 0)
      dst[0] = 0.0 * 2.0 = 0.0 (written to GPU 1)

    Example for idx=100:
      src[100] = 100.0 (from GPU 0)
      dst[100] = 100.0 * 2.0 = 200.0 (written to GPU 1)
```

**Synchronization:**

```python
checkCudaErrors(cudart.cudaDeviceSynchronize())
    ↓
[cudart.py:3983](../../cuda_bindings/cuda/bindings/cudart.py#L3983)
def cudaDeviceSynchronize():
    err = m_global.lazyInit()
    err = ccudart.cudaDeviceSynchronize()
    return cudaError_t(err)
    ↓
[cyruntime.pyx.in:1607](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L1607)
cdef cudaError_t cudaDeviceSynchronize() nogil
    ↓
libcudart.so: cudaDeviceSynchronize()
    ↓
GPU Driver:
    - Wait for all pending operations on GPU 1 to complete
    - Block CPU thread until kernel finishes
    ↓
    → Kernel execution complete
    → Returns cudaSuccess
```

**Result:**
```
Run kernel on GPU1, taking source data from GPU0 and writing to GPU1...
✅ Kernel launched: 32768 blocks × 512 threads
✅ P2P reads from GPU 0: 16,777,216 reads via NVLink
✅ Local writes to GPU 1: 16,777,216 writes

GPU 1 memory (g1) now contains:
  g1[0] = 0.0 * 2.0 = 0.0
  g1[1] = 1.0 * 2.0 = 2.0
  ...
  g1[4095] = 4095.0 * 2.0 = 8190.0
  g1[4096] = 0.0 * 2.0 = 0.0  (wraps due to i % 4096)
  ...
```

---

### Phase 7: Cross-GPU Kernel Execution (GPU 0 reads GPU 1, writes GPU 0)

**User Code:**
```python
# Set GPU 0 as active device
checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))

# Compile kernel for GPU 0
kernelHelper[0] = common.KernelHelper(simplep2p, gpuid[0])
_simpleKernel[0] = kernelHelper[0].getFunction(b"SimpleKernel")

# Launch kernel on GPU 0 (reads GPU 1, writes GPU 0)
kernelArgs0 = ((g1, g0), (ctypes.c_void_p, ctypes.c_void_p))
checkCudaErrors(cuda.cuLaunchKernel(
    _simpleKernel[0],
    blocks.x, blocks.y, blocks.z,
    threads.x, threads.y, threads.z,
    0, 0, kernelArgs0, 0
))
checkCudaErrors(cudart.cudaDeviceSynchronize())
```

**Kernel Execution on GPU 0:**

```
GPU 0 Hardware:
    - Launch same kernel: 32768 blocks × 512 threads
    - Each thread executes:

    __global__ void SimpleKernel(float *src, float *dst) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;

        // Read from GPU 1's memory (P2P access)
        float value = src[idx];  // src = g1 (GPU 1)

        // Compute result
        float result = value * 2.0f;

        // Write to GPU 0's memory (local)
        dst[idx] = result;  // dst = g0 (GPU 0)
    }
    ↓
P2P Memory Access Flow:
    Thread on GPU 0 → Read src[idx] → GPU 1's memory @ 0x7f8b00000000
        ↓
    NVLink/PCIe P2P read request
        ↓
    GPU 1 returns data value
        ↓
    Thread computes: result = value * 2.0f
        ↓
    Thread writes to GPU 0's local memory @ 0x7f8a00000000

    Example for idx=100:
      src[100] = 200.0 (from GPU 1, which was 100.0 * 2.0)
      dst[100] = 200.0 * 2.0 = 400.0 (written to GPU 0)

    Final result: original_value * 2.0 * 2.0 = original_value * 4.0
```

**Result:**
```
Run kernel on GPU0, taking source data from GPU1 and writing to GPU0...
✅ Kernel launched: 32768 blocks × 512 threads
✅ P2P reads from GPU 1: 16,777,216 reads via NVLink
✅ Local writes to GPU 0: 16,777,216 writes

GPU 0 memory (g0) now contains:
  g0[0] = 0.0 * 2.0 * 2.0 = 0.0
  g0[1] = 1.0 * 2.0 * 2.0 = 4.0
  g0[100] = 100.0 * 2.0 * 2.0 = 400.0
  ...
  g0[4095] = 4095.0 * 2.0 * 2.0 = 16380.0
  ...
```

---

### Phase 8: Verification

**User Code:**
```python
# Copy results back to host
checkCudaErrors(cudart.cudaMemcpy(h0, g0, buf_size, cudart.cudaMemcpyDefault))

# Verify results
error_count = 0
for i in range(buf_size // 4):
    expected = float(i % 4096) * 2.0 * 2.0  # Original * 2 * 2
    if h0_local[i] != expected:
        print(f"Verification error @ element {i}: val = {h0_local[i]}, ref = {expected}")
        error_count += 1
        if error_count > 10:
            break

if error_count != 0:
    print("Test failed!")
else:
    print("Test passed!")
```

**Verification Logic:**

```
Data flow summary:
  1. Host → GPU 0: h0_local[i] = i % 4096
  2. GPU 1 kernel: g1[i] = g0[i] * 2.0 = (i % 4096) * 2.0
  3. GPU 0 kernel: g0[i] = g1[i] * 2.0 = (i % 4096) * 2.0 * 2.0
  4. GPU 0 → Host: h0_local[i] should equal (i % 4096) * 4.0

Verification examples:
  i=0:    expected = 0.0 * 4.0 = 0.0,     actual = 0.0     ✓
  i=1:    expected = 1.0 * 4.0 = 4.0,     actual = 4.0     ✓
  i=100:  expected = 100.0 * 4.0 = 400.0, actual = 400.0   ✓
  i=4095: expected = 4095.0 * 4.0 = 16380.0, actual = 16380.0 ✓
  i=4096: expected = 0.0 * 4.0 = 0.0,     actual = 0.0     ✓
  ...
```

**Result:**
```
Copy data back to host from GPU0 and verify results...
✅ All 16,777,216 elements verified correctly
Test passed!
```

---

### Phase 9: Cleanup and P2P Disable

**User Code:**
```python
# Disable P2P access
print("Disabling peer access...")
checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
checkCudaErrors(cudart.cudaDeviceDisablePeerAccess(gpuid[1]))
checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
checkCudaErrors(cudart.cudaDeviceDisablePeerAccess(gpuid[0]))

# Free memory
checkCudaErrors(cudart.cudaEventDestroy(start_event))
checkCudaErrors(cudart.cudaEventDestroy(stop_event))
checkCudaErrors(cudart.cudaSetDevice(gpuid[0]))
checkCudaErrors(cudart.cudaFree(g0))
checkCudaErrors(cudart.cudaSetDevice(gpuid[1]))
checkCudaErrors(cudart.cudaFree(g1))
checkCudaErrors(cudart.cudaFreeHost(h0))
```

**Call Trace - Disable P2P:**

```
Python: cudart.cudaDeviceDisablePeerAccess(1)
    ↓
[cudart.py:4023](../../cuda_bindings/cuda/bindings/cudart.py#L4023)
def cudaDeviceDisablePeerAccess(peerDevice: int):
    err = m_global.lazyInit()
    err = ccudart.cudaDeviceDisablePeerAccess(peerDevice)
    return cudaError_t(err)
    ↓
[cyruntime.pyx.in:1619](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L1619)
cdef cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) nogil
    ↓
libcudart.so: cudaDeviceDisablePeerAccess(1)
    ↓
GPU Driver:
    - Current device: GPU 0
    - Remove GPU 1's address space from GPU 0's page tables
    - Disable P2P BAR access
    - Tear down NVLink routing
    ↓
    → P2P access disabled: GPU 0 → GPU 1
    → Returns cudaSuccess
```

**Call Trace - Free Memory:**

```
Python: cudart.cudaFree(g0)
    ↓
[cudart.py:11829](../../cuda_bindings/cuda/bindings/cudart.py#L11829)
def cudaFree(devPtr):
    err = m_global.lazyInit()
    err = ccudart.cudaFree(<void*>(<size_t>devPtr))
    return cudaError_t(err)
    ↓
[cyruntime.pyx.in:5440](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in#L5440)
cdef cudaError_t cudaFree(void* devPtr) nogil
    ↓
libcudart.so: cudaFree(0x7f8a00000000)
    ↓
GPU Driver:
    - Free 64 MB allocation from GPU 0
    - Update UVA address space
    ↓
    → Memory freed
    → Returns cudaSuccess
```

**Result:**
```
Disabling peer access...
✅ GPU 0 → GPU 1 P2P disabled
✅ GPU 1 → GPU 0 P2P disabled

Shutting down...
✅ Events destroyed
✅ GPU 0 memory freed (g0)
✅ GPU 1 memory freed (g1)
✅ Host pinned memory freed (h0)
```

---

## Complete Call Graph

```
═══════════════════════════════════════════════════════════════════════
                        SIMPLE P2P COMPLETE FLOW
═══════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 1: SYSTEM DISCOVERY & P2P CAPABILITY DETECTION                │
└─────────────────────────────────────────────────────────────────────┘

cudaGetDeviceCount()
  → cyruntime.pyx: cudaGetDeviceCount(&count)
  → libcudart.so
  → Returns: gpu_n = 2

cudaGetDeviceProperties(0), cudaGetDeviceProperties(1)
  → cyruntime.pyx: cudaGetDeviceProperties(&prop, device)
  → libcudart.so
  → Returns: Device names, capabilities

cudaDeviceCanAccessPeer(0, 1)
  → cyruntime.pyx: cudaDeviceCanAccessPeer(&canAccessPeer, 0, 1)
  → libcudart.so
  → GPU Driver: Check PCIe topology / NVLink connectivity
  → Returns: canAccessPeer = 1 (True)

cudaDeviceCanAccessPeer(1, 0)
  → Returns: canAccessPeer = 1 (True)
  → P2P-capable pair found: [0, 1]

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 2: ENABLE BIDIRECTIONAL P2P ACCESS                            │
└─────────────────────────────────────────────────────────────────────┘

cudaSetDevice(0)
  → cyruntime.pyx: cudaSetDevice(0)
  → libcudart.so
  → Sets current context to GPU 0

cudaDeviceEnablePeerAccess(1, 0)
  → cyruntime.pyx: cudaDeviceEnablePeerAccess(1, 0)
  → libcudart.so
  → GPU Driver:
      - Map GPU 1's address space into GPU 0's page tables
      - Enable P2P BAR access
      - Set up NVLink routing
  → GPU 0 can now access GPU 1's memory

cudaSetDevice(1)
  → Sets current context to GPU 1

cudaDeviceEnablePeerAccess(0, 0)
  → GPU 1 can now access GPU 0's memory
  → Bidirectional P2P fully enabled

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 3: MEMORY ALLOCATION                                          │
└─────────────────────────────────────────────────────────────────────┘

cudaSetDevice(0)
cudaMalloc(67108864)  # 64 MB
  → cyruntime.pyx: cudaMalloc(&devPtr, 67108864)
  → libcudart.so
  → GPU Driver: Allocate on GPU 0
  → Returns: g0 = 0x7f8a00000000 (UVA pointer)

cudaSetDevice(1)
cudaMalloc(67108864)
  → Returns: g1 = 0x7f8b00000000 (UVA pointer)

cudaMallocHost(67108864)
  → cyruntime.pyx: cudaMallocHost(&ptr, 67108864)
  → libcudart.so
  → Allocate pinned host memory
  → Returns: h0 = 0x7fff00000000 (UVA pointer)

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 4: P2P TRANSFER BENCHMARK                                     │
└─────────────────────────────────────────────────────────────────────┘

cudaEventCreateWithFlags(cudaEventBlockingSync)
  → Create start_event, stop_event

cudaEventRecord(start_event, stream=0)
  → Record start timestamp

for i in range(100):
    cudaMemcpy(dst, src, 67108864, cudaMemcpyDefault)
      → cyruntime.pyx: cudaMemcpy(dst, src, count, kind)
      → libcudart.so
      → GPU Driver with UVA:
          - Determine src/dst locations from pointers
          - Route via P2P (NVLink/PCIe)
          - Direct GPU-to-GPU transfer

cudaEventRecord(stop_event, stream=0)
cudaEventSynchronize(stop_event)
cudaEventElapsedTime(start_event, stop_event)
  → Returns: time_memcpy = 42.3 ms
  → Bandwidth: ~151 GB/s

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 5: KERNEL COMPILATION (GPU 1)                                 │
└─────────────────────────────────────────────────────────────────────┘

nvrtc.nvrtcCreateProgram(simplep2p, "sourceCode.cu", 0, None, None)
  → cynvrtc.pyx: nvrtcCreateProgram(&prog, src, name, 0, NULL, NULL)
  → libnvrtc.so
  → Returns: prog handle

cudaDeviceGetAttribute(cudaDevAttrComputeCapabilityMajor, 1)
  → Returns: major = 8
cudaDeviceGetAttribute(cudaDevAttrComputeCapabilityMinor, 1)
  → Returns: minor = 0
  → Target: sm_80

nvrtc.nvrtcCompileProgram(prog, 5, [--fmad=true, --gpu-architecture=sm_80, ...])
  → cynvrtc.pyx: nvrtcCompileProgram(prog, numOptions, options)
  → libnvrtc.so
  → NVRTC Compiler: Compile to SASS for sm_80
  → Returns: NVRTC_SUCCESS

nvrtc.nvrtcGetCUBINSize(prog)
  → Returns: dataSize
nvrtc.nvrtcGetCUBIN(prog, data)
  → Extract CUBIN binary

cuda.cuModuleLoadData(cubin_data)
  → cydriver.pyx: cuModuleLoadData(&module, image)
  → libcuda.so
  → GPU Driver: Load CUBIN to GPU 1
  → Returns: module handle

cuda.cuModuleGetFunction(module, b"SimpleKernel")
  → cydriver.pyx: cuModuleGetFunction(&hfunc, module, "SimpleKernel")
  → libcuda.so
  → Returns: _simpleKernel[1] function handle

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 6: CROSS-GPU KERNEL EXECUTION (GPU 1 reads GPU 0)             │
└─────────────────────────────────────────────────────────────────────┘

# Prepare data on host
for i in range(16777216):
    h0_local[i] = i % 4096

cudaMemcpy(g0, h0, 67108864, cudaMemcpyDefault)
  → Copy host → GPU 0

cudaSetDevice(1)

cuda.cuLaunchKernel(_simpleKernel[1], 32768, 1, 1, 512, 1, 1,
                    0, 0, (g0, g1), 0)
  → cydriver.pyx: cuLaunchKernel(func, grid, block, sharedMem, stream, args, extra)
  → libcuda.so
  → GPU Driver: Queue kernel on GPU 1
      - Grid: 32768 blocks × 512 threads = 16,777,216 threads
      - args[0] = g0 (GPU 0 memory)
      - args[1] = g1 (GPU 1 memory)

  → GPU 1 Execution:
      for each thread idx:
          value = src[idx]  // P2P read from GPU 0
          dst[idx] = value * 2.0f  // Local write to GPU 1

cudaDeviceSynchronize()
  → Wait for GPU 1 kernel to complete
  → g1 now contains original data * 2.0

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 7: CROSS-GPU KERNEL EXECUTION (GPU 0 reads GPU 1)             │
└─────────────────────────────────────────────────────────────────────┘

cudaSetDevice(0)

# Compile kernel for GPU 0 (same source, different target)
[Same compilation flow as Phase 5, targeting sm_80 for GPU 0]
  → Returns: _simpleKernel[0] function handle

cuda.cuLaunchKernel(_simpleKernel[0], 32768, 1, 1, 512, 1, 1,
                    0, 0, (g1, g0), 0)
  → GPU Driver: Queue kernel on GPU 0
      - args[0] = g1 (GPU 1 memory)
      - args[1] = g0 (GPU 0 memory)

  → GPU 0 Execution:
      for each thread idx:
          value = src[idx]  // P2P read from GPU 1
          dst[idx] = value * 2.0f  // Local write to GPU 0

cudaDeviceSynchronize()
  → Wait for GPU 0 kernel to complete
  → g0 now contains original data * 2.0 * 2.0 = original * 4.0

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 8: VERIFICATION                                               │
└─────────────────────────────────────────────────────────────────────┘

cudaMemcpy(h0, g0, 67108864, cudaMemcpyDefault)
  → Copy GPU 0 → host

for i in range(16777216):
    expected = float(i % 4096) * 4.0
    assert h0_local[i] == expected
  → All elements verified ✓

┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 9: CLEANUP                                                    │
└─────────────────────────────────────────────────────────────────────┘

cudaSetDevice(0)
cudaDeviceDisablePeerAccess(1)
  → cyruntime.pyx: cudaDeviceDisablePeerAccess(1)
  → libcudart.so
  → GPU Driver: Remove GPU 1 from GPU 0's address space
  → P2P access disabled: GPU 0 → GPU 1

cudaSetDevice(1)
cudaDeviceDisablePeerAccess(0)
  → P2P access disabled: GPU 1 → GPU 0

cudaEventDestroy(start_event)
cudaEventDestroy(stop_event)

cudaFree(g0)
  → cyruntime.pyx: cudaFree(devPtr)
  → libcudart.so
  → Free GPU 0 allocation

cudaFree(g1)
  → Free GPU 1 allocation

cudaFreeHost(h0)
  → Free pinned host memory

═══════════════════════════════════════════════════════════════════════
```

---

## Key Takeaways

### 1. P2P Access Requirements

**Hardware:**
- GPUs must be on same PCIe root complex OR connected via NVLink
- Check with `cudaDeviceCanAccessPeer()`

**Software:**
- Must call `cudaDeviceEnablePeerAccess()` from each device
- Bidirectional access requires two separate enable calls

### 2. Unified Virtual Addressing (UVA) Simplifies P2P

**Without UVA (legacy):**
```python
cudaMemcpyPeer(dst, dstDevice, src, srcDevice, count)
# Must explicitly specify source and destination devices
```

**With UVA (modern):**
```python
cudaMemcpy(dst, src, count, cudaMemcpyDefault)
# Runtime determines devices from pointer addresses
```

### 3. Cross-GPU Kernel Access Patterns

**Direct Memory Access:**
```cuda
// Kernel running on GPU 1
__global__ void kernel(float *gpu0_ptr, float *gpu1_ptr) {
    float val = gpu0_ptr[idx];  // P2P read from GPU 0
    gpu1_ptr[idx] = val * 2.0f;  // Local write to GPU 1
}
```

No explicit copies needed—P2P is transparent!

### 4. Performance Characteristics

**P2P Bandwidth (NVLink 3.0 on A100):**
- Theoretical: 600 GB/s
- Measured: ~150 GB/s (practical)
- Much faster than PCIe Gen4: ~32 GB/s

**P2P vs. Staged Copies:**
```
Without P2P:
GPU 0 → Host (32 GB/s) → GPU 1 (32 GB/s) = 16 GB/s effective

With P2P (NVLink):
GPU 0 → GPU 1 (150 GB/s) = 150 GB/s effective
9× faster!
```

### 5. Common P2P Use Cases

| Use Case | Pattern |
|----------|---------|
| **Multi-GPU Training** | Gradient exchange between GPUs |
| **Model Parallelism** | Different layers on different GPUs |
| **Domain Decomposition** | Boundary data exchange |
| **Load Balancing** | Work stealing between GPUs |

### 6. API Layer Summary

```
High-Level API (Python):
  cudart.cudaDeviceEnablePeerAccess(peer, 0)
    ↓
Cython Binding (cyruntime.pyx):
  cdef cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int) nogil
    ↓
Native Library (libcudart.so):
  cudaDeviceEnablePeerAccess()
    ↓
GPU Driver:
  Set up page table mappings, BAR access, NVLink routing
```

### 7. P2P State Management

```
Per-device state:
  GPU 0: [can_access_gpu1: enabled/disabled]
  GPU 1: [can_access_gpu0: enabled/disabled]

Independent settings:
  - GPU 0 → GPU 1: Enabled
  - GPU 1 → GPU 0: Disabled
  (One-way P2P is valid!)
```

### 8. Error Handling

**Common errors:**
- `cudaErrorPeerAccessNotEnabled`: Forgot to enable P2P
- `cudaErrorPeerAccessUnsupported`: GPUs don't support P2P
- `cudaErrorInvalidDevice`: Invalid device ID

**Best practice:**
```python
if not checkCudaErrors(cudart.cudaDeviceCanAccessPeer(dev0, dev1)):
    print("P2P not supported, using staged copies")
    # Fallback to explicit host-based transfers
```

### 9. Memory Consistency

P2P accesses follow CUDA's memory model:
- **No implicit synchronization** between GPUs
- Use `cudaDeviceSynchronize()` or events for ordering
- P2P reads/writes are not automatically coherent

### 10. Cleanup is Important

Always disable P2P before exiting:
```python
cudaDeviceDisablePeerAccess(peer)
```

Prevents resource leaks and ensures proper cleanup.

---

## Related Documentation

- **Architecture:** [ARCHITECTURE_cuda_bindings.md](./ARCHITECTURE_cuda_bindings.md)
- **High-Level API:** [ARCHITECTURE_cuda_core.md](../cuda_core/ARCHITECTURE_cuda_core.md)
- **Other Examples:**
  - [WALKTHROUGH_vectorAddMMAP.md](./WALKTHROUGH_vectorAddMMAP.md) - Virtual memory management
  - [WALKTHROUGH_multi_gpu.md](../cuda_core/WALKTHROUGH_multi_gpu.md) - Multi-GPU with cuda.core

---

**Navigation:**
- [← Back to cuda_bindings Architecture](./ARCHITECTURE_cuda_bindings.md)
- [← Back to Main README](../README.md)
