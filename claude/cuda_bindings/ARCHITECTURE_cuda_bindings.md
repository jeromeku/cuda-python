# ARCHITECTURE: cuda.bindings

> **Last Updated:** 2025-10-20
> **Target Audience:** Developers who want to understand the low-level CUDA Python bindings
> **Purpose:** Comprehensive guide to the cuda_bindings layer architecture

---

## Table of Contents

1. [Overview](#overview)
2. [Bird's Eye View](#birds-eye-view)
3. [Binding Architecture](#binding-architecture)
4. [Core API Modules](#core-api-modules)
5. [Template System](#template-system)
6. [Code Generation](#code-generation)
7. [Memory Management](#memory-management)
8. [Error Handling](#error-handling)
9. [Type System](#type-system)
10. [Build Process](#build-process)

---

## Overview

`cuda.bindings` provides **low-level Python bindings** to CUDA C libraries. These bindings are:

- **Auto-generated** from CUDA headers using templates
- **Direct mappings** to C functions with minimal overhead
- **Version-specific** supporting CUDA 12.x and 13.x
- **Comprehensive** covering 6 major CUDA APIs

**Purpose:**
- Provide Pythonic access to raw CUDA APIs
- Foundation for higher-level abstractions (like `cuda.core`)
- Enable advanced users to use full CUDA capabilities
- Maintain compatibility across CUDA versions

---

## Bird's Eye View

### Layered Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Python Code                          │
│         (Direct binding usage or via cuda.core)              │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│            cuda.bindings (Python/Cython Layer)               │
│                                                              │
│  ┌──────────┬──────────┬──────────┬──────────┬───────────┐ │
│  │  driver  │ runtime  │  nvrtc   │  nvvm    │  cufile   │ │
│  │ (cydrv)  │ (cyrt)   │(cynvrtc) │(cynvvm)  │(cycufile) │ │
│  └──────────┴──────────┴──────────┴──────────┴───────────┘ │
│                                                              │
│  Python wrappers (driver.py, runtime.py, nvrtc.py, ...)     │
│         ↕ calls                                              │
│  Cython bindings (cydriver.pyx, cyruntime.pyx, ...)         │
└──────────────────────────┬──────────────────────────────────┘
                           │ ctypes/FFI
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                Native CUDA C Libraries                       │
│  libcuda.so | libcudart.so | libnvrtc.so | libnvvm.so      │
└─────────────────────────────────────────────────────────────┘
```

### Six Major API Bindings

| Binding | Native Library | Purpose | Functions | File Size |
|---------|---------------|---------|-----------|-----------|
| **driver** | libcuda.so | Low-level device control | 700+ | 2.3 MB |
| **runtime** | libcudart.so | Higher-level API | 400+ | 1.6 MB |
| **nvrtc** | libnvrtc.so | Runtime compilation | 50+ | 37 KB |
| **nvvm** | libnvvm.so | NVVM IR compilation | 30+ | 9 KB |
| **cufile** | libcufile.so | GPUDirect Storage | 40+ | 45 KB |
| **nvjitlink** | libnvjitlink.so | JIT linking | 30+ | 10 KB |

---

## Binding Architecture

### Dual-Layer Design

Each API has **two layers**:

```
User Code
    ↓
┌─────────────────────────────────────┐
│  Python Wrapper (driver.py)         │  ← High-level, Pythonic
│  - Returns Python objects           │
│  - Handles errors as exceptions     │
│  - Type conversion                  │
└─────────────┬───────────────────────┘
              │
              ↓
┌─────────────────────────────────────┐
│  Cython Binding (cydriver.pyx)      │  ← Low-level, fast
│  - Direct C function calls          │
│  - Returns (error_code, result)     │
│  - Minimal overhead                 │
└─────────────┬───────────────────────┘
              │
              ↓
        libcuda.so (C Library)
```

### File Organization

```
cuda_bindings/cuda/bindings/
├── driver.pyx.in           # Python wrapper (template)
├── cydriver.pyx.in         # Cython binding (template)
├── cydriver.pxd.in         # Cython declarations
│
├── runtime.pyx.in          # Python wrapper
├── cyruntime.pyx.in        # Cython binding
├── cyruntime.pxd.in        # Declarations
│
├── nvrtc.pyx.in            # NVRTC wrapper
├── cynvrtc.pyx.in          # NVRTC binding
│
├── _bindings/              # Core Cython implementations
│   ├── cydriver.pyx.in     # Driver binding impl
│   ├── cyruntime.pyx.in    # Runtime binding impl
│   └── cynvrtc.pyx.in      # NVRTC binding impl
│
├── _internal/              # Platform-specific helpers
│   ├── utils.pyx
│   ├── nvvm_linux.pyx
│   ├── nvvm_windows.pyx
│   └── ...
│
└── _lib/                   # Utilities
    ├── param_packer.h      # Kernel parameter marshaling
    └── __init__.py
```

---

## Core API Modules

### 1. Driver API (cuda.bindings.driver)

**Purpose:** Low-level device management and control

**Key Features:**
- Direct GPU control
- Memory management
- Context management
- Kernel launching
- Stream/event operations

**Example Functions:**
```python
from cuda.bindings import driver

# Initialize CUDA
error, = driver.cuInit(0)

# Get device
error, device = driver.cuDeviceGet(0)

# Create context
error, context = driver.cuCtxCreate(0, device)

# Allocate memory
error, dptr = driver.cuMemAlloc(1024)

# Launch kernel
error, = driver.cuLaunchKernel(
    function, gridX, gridY, gridZ,
    blockX, blockY, blockZ,
    sharedMem, stream, args, extra
)
```

**Implementation:** [cydriver.pyx.in](../../cuda_bindings/cuda/bindings/cydriver.pyx.in)

---

### 2. Runtime API (cuda.bindings.runtime)

**Purpose:** Higher-level CUDA operations

**Key Features:**
- Simplified device management
- Implicit context handling
- Device memory operations
- Stream management
- Error handling

**Example Functions:**
```python
from cuda.bindings import runtime

# Get device count
error, count = runtime.cudaGetDeviceCount()

# Set device
error, = runtime.cudaSetDevice(0)

# Allocate memory
error, dptr = runtime.cudaMalloc(1024)

# Copy data
error, = runtime.cudaMemcpy(dst, src, size, kind)

# Synchronize
error, = runtime.cudaDeviceSynchronize()
```

**Implementation:** [cyruntime.pyx.in](../../cuda_bindings/cuda/bindings/cyruntime.pyx.in)

---

### 3. NVRTC API (cuda.bindings.nvrtc)

**Purpose:** Runtime compilation of CUDA C++

**Key Features:**
- Compile CUDA source to PTX/CUBIN
- Template instantiation
- Name lowering/mangling
- Compiler option handling

**Example Functions:**
```python
from cuda.bindings import nvrtc

# Create program
error, prog = nvrtc.nvrtcCreateProgram(
    source_code, "kernel.cu", 0, [], []
)

# Compile
error, = nvrtc.nvrtcCompileProgram(prog, options)

# Get PTX
error, size = nvrtc.nvrtcGetPTXSize(prog)
ptx = bytearray(size)
error, = nvrtc.nvrtcGetPTX(prog, ptx)
```

**Implementation:** [cynvrtc.pyx.in](../../cuda_bindings/cuda/bindings/cynvrtc.pyx.in)

---

### 4. NVVM API (cuda.bindings.nvvm)

**Purpose:** NVVM intermediate representation compilation

**Example Functions:**
```python
from cuda.bindings import nvvm

# Compile IR
error, prog = nvvm.nvvmCreateProgram()
error, = nvvm.nvvmAddModuleToProgram(prog, llvm_ir, size, name)
error, = nvvm.nvvmCompileProgram(prog, options)
error, size = nvvm.nvvmGetCompiledResultSize(prog)
```

**Implementation:** [cynvvm.pyx](../../cuda_bindings/cuda/bindings/cynvvm.pyx)

---

### 5. cuFile API (cuda.bindings.cufile)

**Purpose:** GPUDirect Storage I/O

**Example Functions:**
```python
from cuda.bindings import cufile

# Register buffer
error, handle = cufile.cuFileHandleRegister(fd, flags)

# Read directly to GPU
error, = cufile.cuFileRead(handle, devPtr, size, offset, flags)

# Write from GPU
error, = cufile.cuFileWrite(handle, devPtr, size, offset, flags)
```

**Implementation:** [cycufile.pyx](../../cuda_bindings/cuda/bindings/cycufile.pyx)

---

### 6. nvJitLink API (cuda.bindings.nvjitlink)

**Purpose:** JIT linking of device code

**Example Functions:**
```python
from cuda.bindings import nvjitlink

# Create linker
error, handle = nvjitlink.nvJitLinkCreate(options)

# Add input
error, = nvjitlink.nvJitLinkAddData(handle, input_type, data, size, name)

# Link
error, = nvjitlink.nvJitLinkComplete(handle)
```

**Implementation:** [cynvjitlink.pyx](../../cuda_bindings/cuda/bindings/cynvjitlink.pyx)

---

## Template System

### Why Templates?

CUDA bindings need to support **multiple CUDA versions** (12.x, 13.x) with different:
- Function signatures
- Enum values
- Structure layouts
- Deprecated/new APIs

**Solution:** Template-based code generation

### Template Structure

```python
# File: cydriver.pyx.in
# This is a template that gets processed at build time

<%
# Template logic
cuda_version = get_cuda_version()
%>

% if cuda_version >= (12, 0):
# CUDA 12.0+ specific code
cdef extern from "cuda.h":
    ctypedef enum CUresult:
        CUDA_SUCCESS = 0
        # ... version-specific enums
% endif

# Function wrapping with version checks
% for func_name, signature in driver_functions:
def ${func_name}(${signature.params}):
    """${signature.docs}"""
    % if signature.deprecated_in and cuda_version >= signature.deprecated_in:
    warnings.warn("${func_name} is deprecated", DeprecationWarning)
    % endif
    return _${func_name}_impl(${signature.args})
% endfor
```

### Template Processing

```
Build Time:
    ↓
Read .pyx.in template
    ↓
Determine CUDA version
    ↓
Generate version-specific .pyx
    ↓
Cython compiles to .c
    ↓
GCC compiles to .so
    ↓
Runtime: Import .so module
```

### Generated Files

Template files (`.in` suffix) generate concrete files:

| Template | Generated | Size |
|----------|-----------|------|
| cydriver.pyx.in | cydriver.pyx | Varies by CUDA version |
| driver.pyx.in | driver.pyx | 2.3 MB (CUDA 12) |
| cyruntime.pyx.in | cyruntime.pyx | 95 KB |
| runtime.pyx.in | runtime.pyx | 1.6 MB |

---

## Code Generation

### Cython Declaration Files (.pxd)

Define C interfaces:

```cython
# File: cydriver.pxd.in
cdef extern from "cuda.h":
    # Opaque types
    ctypedef void* CUdevice
    ctypedef void* CUcontext
    ctypedef void* CUstream

    # Enums
    ctypedef enum CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1
        # ... 100+ error codes

    # Functions
    CUresult cuInit(unsigned int Flags) nogil
    CUresult cuDeviceGet(CUdevice* device, int ordinal) nogil
    CUresult cuCtxCreate(CUcontext* pctx, unsigned int flags, CUdevice dev) nogil
    # ... 700+ functions
```

### Cython Implementation Files (.pyx)

Wrap C functions:

```cython
# File: cydriver.pyx.in (simplified)
def cuInit(unsigned int Flags):
    """Initialize the CUDA driver API"""
    cdef CUresult err
    with nogil:
        err = cuInit_impl(Flags)
    return (err,)

def cuDeviceGet(int ordinal):
    """Get a CUDA device handle"""
    cdef CUdevice device
    cdef CUresult err
    with nogil:
        err = cuDeviceGet_impl(&device, ordinal)
    return (err, <uintptr_t>device)
```

### Python Wrapper Files (.py generated from .pyx)

Add error handling:

```python
# File: driver.py (generated from driver.pyx.in)
def cuInit(flags):
    """Initialize CUDA"""
    err, = cydriver.cuInit(flags)
    if err != CUresult.CUDA_SUCCESS:
        raise CUDAError(err)
    return

def cuDeviceGet(ordinal):
    """Get device"""
    err, device = cydriver.cuDeviceGet(ordinal)
    if err != CUresult.CUDA_SUCCESS:
        raise CUDAError(err)
    return CUdevice(device)
```

---

## Memory Management

### Device Memory Allocation

```python
# Allocate
error, dptr = driver.cuMemAlloc(size)
# Returns: (CUresult, CUdeviceptr)

# dptr is an integer representing device address
print(f"Device pointer: 0x{dptr:x}")

# Use with numpy
import ctypes
import numpy as np

h_data = np.array([1, 2, 3], dtype=np.float32)
error, d_data = driver.cuMemAlloc(h_data.nbytes)

# Copy to device
error, = driver.cuMemcpyHtoD(d_data, h_data, h_data.nbytes)

# Copy from device
h_result = np.empty_like(h_data)
error, = driver.cuMemcpyDtoH(h_result, d_data, h_data.nbytes)

# Free
error, = driver.cuMemFree(d_data)
```

### Host Memory

```python
# Allocate pinned host memory
error, hptr = runtime.cudaHostAlloc(size, flags)

# Free
error, = runtime.cudaFreeHost(hptr)
```

### Unified Memory

```python
# Allocate managed memory
error, ptr = driver.cuMemAllocManaged(size, CU_MEM_ATTACH_GLOBAL)

# Accessible from both CPU and GPU
data = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))
data[0] = 1.0  # CPU write
# ... launch kernel that reads/writes data ...
result = data[0]  # CPU read
```

---

## Error Handling

### Two-Tier Error Handling

**Cython Layer (cydriver):**
```python
# Returns (error_code, result) tuple
error, device = cydriver.cuDeviceGet(0)
if error != CUresult.CUDA_SUCCESS:
    # Handle error
```

**Python Layer (driver):**
```python
# Raises exception on error
device = driver.cuDeviceGet(0)
# If error occurs, CUDAError is raised
```

### Error Types

```python
class CUDAError(Exception):
    """Base class for CUDA errors"""
    def __init__(self, error_code):
        self.error_code = error_code
        self.message = get_error_string(error_code)
        super().__init__(self.message)

# Example usage
try:
    driver.cuDeviceGet(999)  # Invalid device
except CUDAError as e:
    print(f"Error {e.error_code}: {e.message}")
    # Error 101: CUDA_ERROR_INVALID_DEVICE
```

### Error Codes

Each API has its own error enum:

**Driver API:**
- `CUresult` - 100+ error codes
- Examples: `CUDA_SUCCESS`, `CUDA_ERROR_INVALID_VALUE`, `CUDA_ERROR_OUT_OF_MEMORY`

**Runtime API:**
- `cudaError_t` - Similar to CUresult
- Examples: `cudaSuccess`, `cudaErrorInvalidValue`

**NVRTC:**
- `nvrtcResult` - Compilation errors
- Examples: `NVRTC_SUCCESS`, `NVRTC_ERROR_COMPILATION`

---

## Type System

### Opaque Handles

CUDA uses opaque pointers for objects:

```python
# C typedef:
# typedef struct CUctx_st* CUcontext;

# Python representation:
class CUcontext:
    def __init__(self, handle: int):
        self._handle = handle

    def __int__(self):
        return self._handle
```

### Type Mapping

| C Type | Python Type | Cython Type |
|--------|-------------|-------------|
| `int` | `int` | `int` |
| `unsigned int` | `int` | `unsigned int` |
| `size_t` | `int` | `size_t` |
| `void*` | `int` (address) | `void*` |
| `CUdeviceptr` | `int` (address) | `CUdeviceptr` |
| `float*` | `ctypes.POINTER` or numpy array | `float*` |
| `CUresult` | `int` (enum value) | `CUresult` |

### Enum Classes

```python
class CUdevice_attribute(IntEnum):
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y = 3
    # ... 100+ attributes

# Usage
error, value = driver.cuDeviceGetAttribute(
    CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    device
)
```

---

## Build Process

### Build Pipeline

```
1. Template Processing
   ├─ Read .pyx.in files
   ├─ Detect CUDA version
   ├─ Generate .pyx files
   └─ Generate .pxd files

2. Cython Compilation
   ├─ Cython: .pyx → .c
   └─ Generate Python wrappers

3. C Compilation
   ├─ GCC/MSVC: .c → .o
   ├─ Link with -lcuda, -lcudart, etc.
   └─ Create .so/.pyd extension module

4. Installation
   ├─ Copy .so to site-packages
   └─ Copy Python wrappers
```

### Build Configuration

**pyproject.toml:**
```toml
[build-system]
requires = ["setuptools", "Cython>=0.29", "cuda-python-cuda-11"]

[project]
name = "cuda-bindings"
version = "12.6.0"
requires-python = ">=3.9"
dependencies = []
```

**setup.py:**
```python
from Cython.Build import cythonize

extensions = [
    Extension(
        "cuda.bindings.cydriver",
        ["cuda/bindings/cydriver.pyx"],
        libraries=["cuda"],
        include_dirs=[cuda_include],
    ),
    # ... other extensions
]

setup(
    ext_modules=cythonize(extensions),
)
```

---

## Performance Considerations

### Minimal Overhead

**Direct C calls with `nogil`:**
```cython
def cuLaunchKernel(...):
    with nogil:  # Release GIL for true parallelism
        err = cuLaunchKernel_impl(...)
    return (err,)
```

**Zero-copy where possible:**
```python
# Pass numpy array directly
import numpy as np
data = np.array([1, 2, 3], dtype=np.float32)

# No copy - passes pointer directly
error, = driver.cuMemcpyHtoD(d_ptr, data, data.nbytes)
```

### Cython Optimizations

**Typed variables:**
```cython
cdef CUresult err      # C type, not Python object
cdef CUdevice device   # Opaque pointer
cdef int ordinal = 0   # C int
```

**Inline functions:**
```cython
cdef inline CUresult _check_error(CUresult err) except *:
    if err != CUDA_SUCCESS:
        raise CUDAError(err)
    return err
```

---

## Key Differences from cuda.core

| Feature | cuda.bindings | cuda.core |
|---------|--------------|-----------|
| **Level** | Low-level, direct C mapping | High-level, Pythonic |
| **Error Handling** | Return codes | Exceptions |
| **Memory** | Manual alloc/free | RAII with Buffer |
| **Context** | Manual management | Automatic via Device |
| **Streams** | Raw handles | Stream objects |
| **API** | ~1000 functions | ~20 classes |
| **Use Case** | Maximum control | Ease of use |

---

## Summary

cuda.bindings provides:

1. **Comprehensive Coverage**: All major CUDA APIs exposed
2. **Version Support**: CUDA 12.x and 13.x via templates
3. **Low Overhead**: Direct Cython bindings with `nogil`
4. **Dual Interface**: Cython (fast) + Python (convenient)
5. **Foundation**: Enables cuda.core and other high-level wrappers

**Architecture Highlights:**
- Template-based code generation for multi-version support
- Two-layer design (Cython + Python) for flexibility
- Direct C function calls with minimal overhead
- Comprehensive type system matching CUDA C
- Platform-specific implementations where needed

---

**For usage examples, see:**
- [WALKTHROUGH_vectorAddDrv.md](./WALKTHROUGH_vectorAddDrv.md) - Low-level kernel launch
- [cuda_bindings examples](../../cuda_bindings/examples/) - Various use cases

**For comparison with high-level API:**
- [../cuda_core/ARCHITECTURE_cuda_core.md](../cuda_core/ARCHITECTURE_cuda_core.md) - High-level architecture
