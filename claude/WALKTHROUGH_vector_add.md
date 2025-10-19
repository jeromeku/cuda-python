# WALKTHROUGH: Vector Addition Example

> **Example:** [cuda_core/examples/vector_add.py](../cuda_core/examples/vector_add.py)
> **Purpose:** Complete end-to-end trace of vector addition from Python to CUDA kernel execution

---

## Overview

This walkthrough traces the **complete call stack** for a simple vector addition kernel, showing:
- Every function call from user code to CUDA Driver API
- Line-by-line code snippets with file references
- Data transformations at each layer
- Memory addresses and handles passed between functions

**What the example does:**
1. Compile a CUDA C++ template kernel
2. Allocate GPU memory using CuPy
3. Launch the kernel to add two arrays
4. Verify the result

---

## Table of Contents

1. [Full Example Code](#full-example-code)
2. [Call Stack Overview](#call-stack-overview)
3. [Phase 1: System Initialization](#phase-1-system-initialization)
4. [Phase 2: Device Setup](#phase-2-device-setup)
5. [Phase 3: Stream Creation](#phase-3-stream-creation)
6. [Phase 4: Program Compilation](#phase-4-program-compilation)
7. [Phase 5: Memory Preparation](#phase-5-memory-preparation)
8. [Phase 6: Kernel Launch](#phase-6-kernel-launch)
9. [Phase 7: Synchronization](#phase-7-synchronization)
10. [Complete Call Graph](#complete-call-graph)

---

## Full Example Code

[cuda_core/examples/vector_add.py](../cuda_core/examples/vector_add.py)

```python
import cupy as cp
from cuda.core.experimental import Device, LaunchConfig, Program, ProgramOptions, launch

# Kernel source code
code = """
template<typename T>
__global__ void vector_add(const T* A, const T* B, T* C, size_t N) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    for (size_t i=tid; i<N; i+=gridDim.x*blockDim.x) {
        C[i] = A[i] + B[i];
    }
}
"""

# Get device and create stream
dev = Device()
dev.set_current()
s = dev.create_stream()

# Compile program
program_options = ProgramOptions(std="c++17", arch=f"sm_{dev.arch}")
prog = Program(code, code_type="c++", options=program_options)
mod = prog.compile("cubin", name_expressions=("vector_add<float>",))

# Get kernel
ker = mod.get_kernel("vector_add<float>")

# Prepare input/output
size = 50000
dtype = cp.float32
rng = cp.random.default_rng()
a = rng.random(size, dtype=dtype)
b = rng.random(size, dtype=dtype)
c = cp.empty_like(a)

dev.sync()  # Sync before accessing CuPy arrays

# Configure launch
block = 256
grid = (size + block - 1) // block
config = LaunchConfig(grid=grid, block=block)

# Launch kernel
launch(s, config, ker, a.data.ptr, b.data.ptr, c.data.ptr, cp.uint64(size))
s.sync()

# Verify
assert cp.allclose(c, a + b)
print("done!")
```

---

## Call Stack Overview

```
┌────────────────────────────────────────────────────┐
│              User Code (vector_add.py)             │
└────────────────┬───────────────────────────────────┘
                 │
    ┌────────────┼────────────┬──────────────┬───────────────┐
    │            │            │              │               │
    ▼            ▼            ▼              ▼               ▼
┌─────────┐ ┌────────┐ ┌──────────┐ ┌──────────────┐ ┌──────────┐
│ Device  │ │ Stream │ │ Program  │ │ LaunchConfig │ │  launch  │
└────┬────┘ └───┬────┘ └────┬─────┘ └──────┬───────┘ └────┬─────┘
     │          │           │               │              │
     ▼          ▼           ▼               ▼              ▼
┌────────────────────────────────────────────────────────────────┐
│               cuda.core.experimental._utils                    │
│         (handle_return, error handling, wrappers)              │
└────────────────────────┬───────────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────────────┐
│                    cuda.bindings                               │
│  cydriver.pyx | cyruntime.pyx | cynvrtc.pyx                   │
└────────────────────────┬───────────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────────────┐
│                  CUDA Driver Library                           │
│        libcuda.so | libcudart.so | libnvrtc.so                │
└────────────────────────────────────────────────────────────────┘
```

---

## Phase 1: System Initialization

### User Code

```python
from cuda.core.experimental import Device
```

### Call Trace

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Module Import                                            │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/__init__.py
──────────────────────────────────────────────────────────────
5:  try:
6:      import cuda.bindings
7:  except ImportError:
8:      raise ImportError("cuda.bindings 12.x or 13.x must be installed")

    ↓ Import cuda.bindings (loads cydriver.pyx, cyruntime.pyx, etc.)

10:     cuda_major, cuda_minor = cuda.bindings.__version__.split(".")[:2]
11:     if cuda_major not in ("12", "13"):
12:         raise ImportError("cuda.bindings 12.x or 13.x must be installed")

    ✓ Version check passed

40: from cuda.core.experimental._device import Device
41: from cuda.core.experimental._stream import Stream
    ... (other imports)

64: from cuda.core.experimental._system import System
66: system = System()  # Create singleton
```

**Result:** All cuda.core.experimental symbols loaded and ready

---

## Phase 2: Device Setup

### User Code

```python
dev = Device()        # Line 30
dev.set_current()     # Line 31
```

### Call Trace: `Device()`

```
┌─────────────────────────────────────────────────────────────┐
│ 2A. Device Singleton Creation                               │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_device.pyx
──────────────────────────────────────────────────────────────
953: def __new__(cls, device_id: Optional[int] = None):
954:     global _is_cuInit
955:     if _is_cuInit is False:
956:         with _lock, nogil:
957:             HANDLE_RETURN(cydriver.cuInit(0))
                 ↓
                 ┌────────────────────────────────────────┐
                 │ CUDA Driver API Call                   │
                 │ cydriver.cuInit(0)                     │
                 │ → Initialize CUDA Driver               │
                 │ Returns: CUDA_SUCCESS                  │
                 └────────────────────────────────────────┘

958:             _is_cuInit = True

960:     cdef cydriver.CUdevice dev
961:     cdef cydriver.CUcontext ctx
962:     if device_id is None:
963:         with nogil:
964:             err = cydriver.cuCtxGetDevice(&dev)
                 ↓
                 ┌────────────────────────────────────────┐
                 │ CUDA Driver API Call                   │
                 │ cydriver.cuCtxGetDevice(&dev)          │
                 │ Returns: CUDA_ERROR_INVALID_CONTEXT    │
                 │ (no context set yet)                   │
                 └────────────────────────────────────────┘

968:         elif err == cydriver.CUresult.CUDA_ERROR_INVALID_CONTEXT:
969:             with nogil:
970:                 HANDLE_RETURN(cydriver.cuCtxGetCurrent(&ctx))
                     ↓
                     ┌────────────────────────────────────────┐
                     │ CUDA Driver API Call                   │
                     │ cydriver.cuCtxGetCurrent(&ctx)         │
                     │ → ctx = NULL (no current context)      │
                     │ Returns: CUDA_SUCCESS                  │
                     └────────────────────────────────────────┘

972:             device_id = 0  # Default to device 0

978:     cdef int total, attr
979:     try:
980:         devices = _tls.devices
981:     except AttributeError:
          # First time accessing devices in this thread

983:         with nogil:
984:             HANDLE_RETURN(cydriver.cuDeviceGetCount(&total))
                 ↓
                 ┌────────────────────────────────────────┐
                 │ CUDA Driver API Call                   │
                 │ cydriver.cuDeviceGetCount(&total)      │
                 │ → total = 1 (example: 1 GPU)           │
                 │ Returns: CUDA_SUCCESS                  │
                 └────────────────────────────────────────┘

985:         devices = _tls.devices = []
986:         for dev_id in range(total):  # Loop for each device
987:             device = super().__new__(cls)
988:             device._id = dev_id

              # Check if device supports memory pools
991:             with nogil:
992:                 HANDLE_RETURN(cydriver.cuDeviceGetAttribute(
993:                     &attr,
994:                     cydriver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
995:                     dev_id
996:                 ))
                     ↓
                     ┌────────────────────────────────────────┐
                     │ CUDA Driver API Call                   │
                     │ cuDeviceGetAttribute(&attr,            │
                     │   CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_-   │
                     │   SUPPORTED, 0)                        │
                     │ → attr = 1 (supported)                 │
                     │ Returns: CUDA_SUCCESS                  │
                     └────────────────────────────────────────┘

997:             if attr == 1:
998:                 device._mr = DeviceMemoryResource(dev_id)
999:             else:
1000:                device._mr = _SynchronousMemoryResource(dev_id)

1002:            device._has_inited = False
1003:            device._properties = None
1004:            devices.append(device)

1006:    try:
1007:        return devices[device_id]  # Return singleton for device 0
```

**Result:**
- `dev` = Device object for device 0
- `dev._id` = 0
- `dev._has_inited` = False (not yet initialized)
- `dev._mr` = DeviceMemoryResource(0)

---

### Call Trace: `dev.set_current()`

```
┌─────────────────────────────────────────────────────────────┐
│ 2B. Set Device as Current                                   │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_device.pyx
──────────────────────────────────────────────────────────────
1150: def set_current(self, ctx: Context = None) -> Union[Context, None]:
1180:     cdef cydriver.CUcontext prev_ctx
1181:     cdef cydriver.CUcontext curr_ctx

1198:     else:
          # ctx is None, use primary context
1199:     curr_ctx = _get_primary_context(self._id)
          ↓
          File: _device.pyx, Line 911
          ──────────────────────────────────────────────────────
911:      cdef cydriver.CUcontext _get_primary_context(int dev_id):
912:          try:
913:              primary_ctxs = _tls.primary_ctxs
914:          except AttributeError:
915:              total = len(_tls.devices)
916:              primary_ctxs = _tls.primary_ctxs = [0] * total

917:          cdef cydriver.CUcontext ctx = <cydriver.CUcontext><uintptr_t>(primary_ctxs[dev_id])
918:          if ctx == NULL:
              # First time getting primary context for this device
919:              with nogil:
920:                  HANDLE_RETURN(cydriver.cuDevicePrimaryCtxRetain(&ctx, dev_id))
                     ↓
                     ┌────────────────────────────────────────┐
                     │ CUDA Driver API Call                   │
                     │ cuDevicePrimaryCtxRetain(&ctx, 0)      │
                     │ → ctx = 0x7f8a4c000000 (example addr)  │
                     │ Creates/retains primary context        │
                     │ Returns: CUDA_SUCCESS                  │
                     └────────────────────────────────────────┘

921:              primary_ctxs[dev_id] = <uintptr_t>(ctx)
922:          return ctx
          ◀─────

1200:     curr_ctx = _get_primary_context(self._id)
          # curr_ctx = 0x7f8a4c000000

1201:     with nogil:
1202:         HANDLE_RETURN(cydriver.cuCtxSetCurrent(curr_ctx))
               ↓
               ┌────────────────────────────────────────┐
               │ CUDA Driver API Call                   │
               │ cuCtxSetCurrent(0x7f8a4c000000)        │
               │ → Sets context as current on thread    │
               │ Returns: CUDA_SUCCESS                  │
               └────────────────────────────────────────┘

1203:     self._has_inited = True
```

**Result:**
- Primary context for device 0 is now current on this thread
- `dev._has_inited` = True
- Device is ready for GPU operations

---

## Phase 3: Stream Creation

### User Code

```python
s = dev.create_stream()  # Line 32
```

### Call Trace

```
┌─────────────────────────────────────────────────────────────┐
│ 3. Create CUDA Stream                                       │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_device.pyx
──────────────────────────────────────────────────────────────
1225: def create_stream(self, obj: Optional[IsStreamT] = None,
                        options: Optional[StreamOptions] = None) -> Stream:
1253:     self._check_context_initialized()  # Verify device is initialized
          ↓
1011:     def _check_context_initialized(self):
1012:         if not self._has_inited:
1013:             raise CUDAError("Device not yet initialized...")
          # Check passes, _has_inited = True
          ◀─────

1254:     return Stream._init(obj=obj, options=options, device_id=self._id)
          ↓
          File: cuda_core/cuda/core/experimental/_stream.pyx
          ──────────────────────────────────────────────────
141:      @classmethod
142:      def _init(cls, obj: Optional[IsStreamT] = None,
                      options=None, device_id: int = None):
143:          cdef Stream self = Stream.__new__(cls)

145:          if obj is not None and options is not None:
146:              raise ValueError("obj and options cannot be both specified")
147:          if obj is not None:
                  # obj is None, skip this branch

152:          cdef StreamOptions opts = check_or_create_options(
                                          StreamOptions, options, "Stream options")
               # options is None, so creates default StreamOptions
               # opts.nonblocking = True (default)
               # opts.priority = None (default)

153:          nonblocking = opts.nonblocking  # True
154:          priority = opts.priority        # None

156:          flags = cydriver.CUstream_flags.CU_STREAM_NON_BLOCKING if nonblocking \
                         else cydriver.CUstream_flags.CU_STREAM_DEFAULT
               # flags = CU_STREAM_NON_BLOCKING

157:          # Get priority range
158:          cdef int high, low
159:          with nogil:
160:              HANDLE_RETURN(cydriver.cuCtxGetStreamPriorityRange(&high, &low))
                   ↓
                   ┌────────────────────────────────────────┐
                   │ CUDA Driver API Call                   │
                   │ cuCtxGetStreamPriorityRange(&high, &low)│
                   │ → high = 0 (highest priority)          │
                   │ → low = 0 (lowest priority, default)   │
                   │ Returns: CUDA_SUCCESS                  │
                   └────────────────────────────────────────┘

161:          cdef int prio
162:          if priority is not None:
163:              prio = priority
164:              if not (low <= prio <= high):
165:                  raise ValueError(f"{priority=} is out of range {[low, high]}")
166:          else:
167:              prio = high  # Use highest priority (0)

169:          cdef cydriver.CUstream s
170:          with nogil:
171:              HANDLE_RETURN(cydriver.cuStreamCreateWithPriority(&s, flags, prio))
                   ↓
                   ┌────────────────────────────────────────┐
                   │ CUDA Driver API Call                   │
                   │ cuStreamCreateWithPriority(&s,         │
                   │   CU_STREAM_NON_BLOCKING, 0)           │
                   │ → s = 0x7f8a4c001000 (example addr)    │
                   │ Creates new CUDA stream                │
                   │ Returns: CUDA_SUCCESS                  │
                   └────────────────────────────────────────┘

172:          self._handle = s               # Store stream handle
173:          self._nonblocking = int(nonblocking)  # Cache flag
174:          self._priority = prio          # Cache priority
175:          self._device_id = device_id if device_id is not None else self._device_id
176:          return self
          ◀─────
```

**Result:**
- `s` = Stream object
- `s._handle` = 0x7f8a4c001000 (CUDA stream handle)
- `s._nonblocking` = 1 (True)
- `s._priority` = 0
- `s._device_id` = 0

---

## Phase 4: Program Compilation

### User Code

```python
# Line 35-37
program_options = ProgramOptions(std="c++17", arch=f"sm_{dev.arch}")
prog = Program(code, code_type="c++", options=program_options)
mod = prog.compile("cubin", name_expressions=("vector_add<float>",))
```

### Call Trace: Program Creation

```
┌─────────────────────────────────────────────────────────────┐
│ 4A. Create Program Object                                   │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_program.py
──────────────────────────────────────────────────────────────
# First, get device arch
dev.arch
    ↓
File: _device.pyx:1100-1102
──────────────────────────────────────────────────────────────
1100: @property
1101: def arch(self) -> str:
1102:     return f"{self.compute_capability.major}{self.compute_capability.minor}"

      self.compute_capability
          ↓
1090:     @property
1091:     def compute_capability(self) -> ComputeCapability:
1092:         cdef DeviceProperties prop = self.properties
              ↓
1082:         @property
1083:         def properties(self) -> DeviceProperties:
1084:             if self._properties is None:
1085:                 self._properties = DeviceProperties._init(self._id)

              DeviceProperties._init(0)
                  ↓
52:               @classmethod
53:               def _init(cls, handle):
54:                   cdef DeviceProperties self = DeviceProperties.__new__(cls)
55:                   self._handle = handle  # 0
56:                   self._cache = {}
57:                   return self
              ◀─────

1093:         if "compute_capability" in prop._cache:
1094:             return prop._cache["compute_capability"]

1095:         cc = ComputeCapability(prop.compute_capability_major,
                                      prop.compute_capability_minor)

              prop.compute_capability_major
                  ↓
454:              @property
455:              def compute_capability_major(self) -> int:
456:                  return self._get_cached_attribute(
                          driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                      ↓
65:                   cdef _get_cached_attribute(self, attr):
66:                       if attr not in self._cache:
67:                           self._cache[attr] = self._get_attribute(attr)
                            ↓
58:                           cdef inline _get_attribute(self, cydriver.CUdevice_attribute attr):
59:                               cdef int val
60:                               with nogil:
61:                                   HANDLE_RETURN(cydriver.cuDeviceGetAttribute(&val, attr, self._handle))
                                       ↓
                                       ┌────────────────────────────────────────┐
                                       │ CUDA Driver API Call                   │
                                       │ cuDeviceGetAttribute(&val,             │
                                       │   CU_DEVICE_ATTRIBUTE_COMPUTE_-        │
                                       │   CAPABILITY_MAJOR, 0)                 │
                                       │ → val = 9 (example: H100 = SM 9.0)     │
                                       │ Returns: CUDA_SUCCESS                  │
                                       └────────────────────────────────────────┘
62:                               return val  # 9
                            ◀─────
68:                       return self._cache[attr]  # 9
                  ◀─────

              # Similarly for minor version → 0
              cc = ComputeCapability(major=9, minor=0)

1096:     prop._cache["compute_capability"] = cc
1097:     return cc  # ComputeCapability(major=9, minor=0)
      ◀─────

      return "90"  # f"{9}{0}"
  ◀─────

# Now create ProgramOptions
program_options = ProgramOptions(std="c++17", arch="sm_90")

# Create Program
File: _program.py (constructor)
──────────────────────────────────────────────────────────────
# Store code and options for later compilation
prog = Program(code, code_type="c++", options=program_options)
```

### Call Trace: Compilation

```
┌─────────────────────────────────────────────────────────────┐
│ 4B. Compile Program to CUBIN                                │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_program.py
──────────────────────────────────────────────────────────────
prog.compile("cubin", name_expressions=("vector_add<float>",))
    ↓
def compile(self, target_type: str, options: ProgramOptions = None,
            name_expressions: Iterable[str] = None) -> ObjectCode:

    # Create NVRTC program
    nvrtcCreateProgram(&prog, code, name, ...)
        ↓
        ┌────────────────────────────────────────┐
        │ NVRTC API Call                         │
        │ nvrtcCreateProgram(&prog,              │
        │   code="template<typename T>...",      │
        │   name="vector_add.cu",                │
        │   numHeaders=0, ...)                   │
        │ → prog = nvrtc program handle          │
        │ Returns: NVRTC_SUCCESS                 │
        └────────────────────────────────────────┘

    # Format compilation options
    options_list = [
        "--std=c++17",
        "--gpu-architecture=sm_90",
        # ... other options from ProgramOptions
    ]

    # Add name expressions (for template instantiation)
    for expr in name_expressions:
        nvrtcAddNameExpression(prog, "vector_add<float>")
            ↓
            ┌────────────────────────────────────────┐
            │ NVRTC API Call                         │
            │ nvrtcAddNameExpression(prog,           │
            │   "vector_add<float>")                 │
            │ → Registers template instantiation     │
            │ Returns: NVRTC_SUCCESS                 │
            └────────────────────────────────────────┘

    # Compile the program
    nvrtcCompileProgram(prog, len(options_list), options_list)
        ↓
        ┌────────────────────────────────────────┐
        │ NVRTC API Call                         │
        │ nvrtcCompileProgram(prog, 2,           │
        │   ["--std=c++17", "--gpu-arch=sm_90"]) │
        │ → Compiles CUDA C++ to device code     │
        │ Returns: NVRTC_SUCCESS                 │
        └────────────────────────────────────────┘

    # Get compiled CUBIN
    nvrtcGetCUBINSize(prog, &size)
        ↓
        ┌────────────────────────────────────────┐
        │ NVRTC API Call                         │
        │ nvrtcGetCUBINSize(prog, &size)         │
        │ → size = 12345 bytes (example)         │
        │ Returns: NVRTC_SUCCESS                 │
        └────────────────────────────────────────┘

    cubin = bytearray(size)
    nvrtcGetCUBIN(prog, cubin)
        ↓
        ┌────────────────────────────────────────┐
        │ NVRTC API Call                         │
        │ nvrtcGetCUBIN(prog, cubin)             │
        │ → Copies CUBIN binary to buffer        │
        │ Returns: NVRTC_SUCCESS                 │
        └────────────────────────────────────────┘

    # Get mangled name for template
    nvrtcGetLoweredName(prog, "vector_add<float>")
        ↓
        ┌────────────────────────────────────────┐
        │ NVRTC API Call                         │
        │ nvrtcGetLoweredName(prog,              │
        │   "vector_add<float>")                 │
        │ → "_Z10vector_addIfEvPKfS1_Pfm"        │
        │   (mangled name)                       │
        │ Returns: NVRTC_SUCCESS                 │
        └────────────────────────────────────────┘

    # Create ObjectCode
    symbol_mapping = {
        "vector_add<float>": "_Z10vector_addIfEvPKfS1_Pfm"
    }

    mod = ObjectCode._init(
        cubin,                    # Binary data
        "cubin",                  # Code type
        symbol_mapping=symbol_mapping
    )

    return mod
```

**Result:**
- `mod` = ObjectCode object
- `mod._module` = None (not yet loaded)
- `mod._code_type` = "cubin"
- `mod._module_data` = bytes of compiled CUBIN
- `mod._symbol_mapping` = {"vector_add<float>": "_Z10vector_addIfEvPKfS1_Pfm"}

---

### Call Trace: Kernel Retrieval

```
┌─────────────────────────────────────────────────────────────┐
│ 4C. Get Kernel Function                                     │
└─────────────────────────────────────────────────────────────┘

User Code:
──────────────────────────────────────────────────────────────
ker = mod.get_kernel("vector_add<float>")  # Line 40

File: cuda_core/cuda/core/experimental/_module.py
──────────────────────────────────────────────────────────────
def get_kernel(self, name: str) -> Kernel:
    # Load module if not already loaded
    if self._module is None:
        self._module = self._load()
            ↓
            def _load(self) -> driver.CUmodule:
                cuModuleLoadDataEx(&module, self._module_data, 0, None, None)
                    ↓
                    ┌────────────────────────────────────────┐
                    │ CUDA Driver API Call                   │
                    │ cuModuleLoadDataEx(&module,            │
                    │   cubin_data, 0, NULL, NULL)           │
                    │ → module = 0x7f8a4d000000 (example)    │
                    │ Loads CUBIN into current context       │
                    │ Returns: CUDA_SUCCESS                  │
                    └────────────────────────────────────────┘

                return driver.CUmodule(module)
            ◀─────

    # Map user name to mangled name
    if self._symbol_mapping:
        mangled_name = self._symbol_mapping.get(name, name)
        # mangled_name = "_Z10vector_addIfEvPKfS1_Pfm"
    else:
        mangled_name = name

    # Get kernel function
    cuModuleGetFunction(&func, self._module, mangled_name)
        ↓
        ┌────────────────────────────────────────┐
        │ CUDA Driver API Call                   │
        │ cuModuleGetFunction(&func,             │
        │   0x7f8a4d000000,                      │
        │   "_Z10vector_addIfEvPKfS1_Pfm")       │
        │ → func = 0x7f8a4d001000 (example)      │
        │ Returns: CUDA_SUCCESS                  │
        └────────────────────────────────────────┘

    return Kernel._init(func, self._module)
```

**Result:**
- `ker` = Kernel object
- `ker._handle` = 0x7f8a4d001000 (CUfunction handle)
- `ker._module` = 0x7f8a4d000000 (CUmodule handle)

---

## Phase 5: Memory Preparation

### User Code

```python
# Lines 43-48
size = 50000
dtype = cp.float32
rng = cp.random.default_rng()
a = rng.random(size, dtype=dtype)
b = rng.random(size, dtype=dtype)
c = cp.empty_like(a)
```

**Note:** CuPy handles memory allocation internally. These operations create three GPU buffers:
- `a.data.ptr` → Device pointer to array A
- `b.data.ptr` → Device pointer to array B
- `c.data.ptr` → Device pointer to array C (uninitialized)

CuPy uses its own CUDA stream management, so we need to sync before accessing:

```python
dev.sync()  # Line 51
```

### Call Trace: `dev.sync()`

```
┌─────────────────────────────────────────────────────────────┐
│ 5. Synchronize Device                                       │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_device.pyx
──────────────────────────────────────────────────────────────
1309: def sync(self):
1317:     self._check_context_initialized()  # Verify initialized
1318:     handle_return(runtime.cudaDeviceSynchronize())
          ↓
          ┌────────────────────────────────────────┐
          │ CUDA Runtime API Call                  │
          │ cudaDeviceSynchronize()                │
          │ → Waits for all streams on device      │
          │ Returns: cudaSuccess                   │
          └────────────────────────────────────────┘
```

**Result:** All pending CuPy operations completed, arrays are ready

---

## Phase 6: Kernel Launch

### User Code

```python
# Lines 54-59
block = 256
grid = (size + block - 1) // block  # = 196
config = LaunchConfig(grid=grid, block=block)
launch(s, config, ker, a.data.ptr, b.data.ptr, c.data.ptr, cp.uint64(size))
```

### Call Trace: Complete Launch Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│ 6. Kernel Launch Pipeline                                   │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_launcher.pyx
──────────────────────────────────────────────────────────────
42:  def launch(stream: Union[Stream, IsStreamT],
              config: LaunchConfig,
              kernel: Kernel,
              *kernel_args):

61:      if stream is None:
62:          raise ValueError("stream cannot be None...")

63:      try:
64:          stream_handle = stream.handle
              # stream_handle = driver.CUstream(0x7f8a4c001000)

72:      assert_type(kernel, Kernel)  # Type check
73:      _lazy_init()  # Initialize launch system if needed
74:      config = check_or_create_options(LaunchConfig, config, "launch config")
          # config.grid = 196, config.block = 256, config.shmem_size = 0

78:      kernel_args = ParamHolder(kernel_args)
          # kernel_args = (a.data.ptr, b.data.ptr, c.data.ptr, cp.uint64(size))
          ↓
          File: _kernel_arg_handler.pyx
          ──────────────────────────────────────────────────
          class ParamHolder:
              def __init__(self, args):
                  # Convert Python arguments to C pointers
                  # args = (0x7f8a5000000, 0x7f8a5100000, 0x7f8a5200000, 50000)

                  self._args = []
                  for arg in args:
                      if isinstance(arg, int):
                          # Store integer value
                          val = <size_t>arg
                          self._args.append(val)
                      elif isinstance(arg, cp.uint64):
                          val = <unsigned long long>int(arg)
                          self._args.append(val)
                      # ... handle other types

                  # Create array of pointers to arguments
                  self._ptrs = <void**>malloc(len(args) * sizeof(void*))
                  for i in range(len(args)):
                      self._ptrs[i] = &self._args[i]
          ◀─────

79:      args_ptr = kernel_args.ptr  # void** pointer to parameter array

86:      if _use_ex:  # Use extended launch API
87:          drv_cfg = _to_native_launch_config(config)
              ↓
              File: _launch_config.py
              ──────────────────────────────────────────────────
              def _to_native_launch_config(config: LaunchConfig):
                  drv_cfg = driver.CUlaunchConfig()

                  # Set grid dimensions
                  drv_cfg.gridDimX = config.grid[0] if isinstance(config.grid, tuple) else config.grid
                  drv_cfg.gridDimY = config.grid[1] if len(config.grid) > 1 else 1
                  drv_cfg.gridDimZ = config.grid[2] if len(config.grid) > 2 else 1
                  # gridDimX=196, gridDimY=1, gridDimZ=1

                  # Set block dimensions
                  drv_cfg.blockDimX = config.block[0] if isinstance(config.block, tuple) else config.block
                  drv_cfg.blockDimY = config.block[1] if len(config.block) > 1 else 1
                  drv_cfg.blockDimZ = config.block[2] if len(config.block) > 2 else 1
                  # blockDimX=256, blockDimY=1, blockDimZ=1

                  drv_cfg.sharedMemBytes = config.shmem_size  # 0

                  return drv_cfg
              ◀─────

88:          drv_cfg.hStream = stream_handle  # Set stream
              # drv_cfg.hStream = 0x7f8a4c001000

89:          if config.cooperative_launch:
90:              _check_cooperative_launch(kernel, config, stream)
              # cooperative_launch = False, skip

91:          handle_return(driver.cuLaunchKernelEx(drv_cfg,
                                                    int(kernel._handle),
                                                    args_ptr, 0))
              ↓
              ┌────────────────────────────────────────────────────┐
              │ CUDA Driver API Call                               │
              │ cuLaunchKernelEx(                                  │
              │   config: {                                        │
              │     gridDim=(196, 1, 1),                           │
              │     blockDim=(256, 1, 1),                          │
              │     sharedMem=0,                                   │
              │     stream=0x7f8a4c001000                          │
              │   },                                               │
              │   kernel=0x7f8a4d001000,                           │
              │   args=[&ptr_a, &ptr_b, &ptr_c, &size],            │
              │   extra=0                                          │
              │ )                                                  │
              │                                                    │
              │ → Launches kernel on GPU:                          │
              │   - 196 blocks × 256 threads = 50,176 threads      │
              │   - Each thread computes: C[i] = A[i] + B[i]       │
              │   - Runs asynchronously on stream                  │
              │                                                    │
              │ Returns: CUDA_SUCCESS                              │
              └────────────────────────────────────────────────────┘
```

**Result:**
- Kernel is executing on GPU (asynchronous)
- Control returns immediately to CPU
- Computation happens in parallel on 50,176 GPU threads

---

## Phase 7: Synchronization

### User Code

```python
s.sync()  # Line 60
```

### Call Trace

```
┌─────────────────────────────────────────────────────────────┐
│ 7. Wait for Kernel Completion                               │
└─────────────────────────────────────────────────────────────┘

File: cuda_core/cuda/core/experimental/_stream.pyx
──────────────────────────────────────────────────────────────
234: def sync(self):
235:     """Synchronize the stream."""
236:     with nogil:
237:         HANDLE_RETURN(cydriver.cuStreamSynchronize(self._handle))
          ↓
          ┌────────────────────────────────────────┐
          │ CUDA Driver API Call                   │
          │ cuStreamSynchronize(0x7f8a4c001000)    │
          │ → Blocks CPU thread until stream       │
          │   completes all operations             │
          │ → Kernel execution finished            │
          │ → Results now in buffer C              │
          │ Returns: CUDA_SUCCESS                  │
          └────────────────────────────────────────┘
```

**Result:**
- CPU thread blocked until kernel completes
- Array C now contains A + B
- Safe to read results

---

### Verification

```python
# Line 63
assert cp.allclose(c, a + b)
print("done!")
```

This triggers CuPy to copy data back to CPU and verify results.

---

## Complete Call Graph

### Visual Summary

```
vector_add.py
│
├─ Device() ──────────────────────┬─ cuInit(0)
│                                 ├─ cuCtxGetCurrent(&ctx)
│                                 ├─ cuDeviceGetCount(&total)
│                                 └─ cuDeviceGetAttribute(..., MEMORY_POOLS_SUPPORTED, 0)
│
├─ dev.set_current() ─────────────┬─ cuDevicePrimaryCtxRetain(&ctx, 0)
│                                 └─ cuCtxSetCurrent(ctx)
│
├─ dev.arch ──────────────────────┬─ cuDeviceGetAttribute(..., COMPUTE_CAPABILITY_MAJOR, 0)
│                                 └─ cuDeviceGetAttribute(..., COMPUTE_CAPABILITY_MINOR, 0)
│
├─ dev.create_stream() ───────────┬─ cuCtxGetStreamPriorityRange(&high, &low)
│                                 └─ cuStreamCreateWithPriority(&stream, flags, priority)
│
├─ Program(code, ...) ────────────┬─ nvrtcCreateProgram(&prog, code, ...)
│                                 ├─ nvrtcAddNameExpression(prog, "vector_add<float>")
│                                 ├─ nvrtcCompileProgram(prog, options)
│                                 ├─ nvrtcGetCUBINSize(prog, &size)
│                                 ├─ nvrtcGetCUBIN(prog, cubin)
│                                 └─ nvrtcGetLoweredName(prog, "vector_add<float>")
│
├─ mod.get_kernel(name) ──────────┬─ cuModuleLoadDataEx(&module, cubin, ...)
│                                 └─ cuModuleGetFunction(&func, module, mangled_name)
│
├─ dev.sync() ────────────────────└─ cudaDeviceSynchronize()
│
├─ launch(stream, config, ───────┬─ ParamHolder marshals arguments
│         kernel, args)           └─ cuLaunchKernelEx(config, kernel, args_ptr, 0)
│
└─ stream.sync() ─────────────────└─ cuStreamSynchronize(stream)
```

---

## Key Takeaways

### Layer Transitions

1. **Python → Cython** (cuda_core layer)
   - Type conversion (Python int → C types)
   - Object lifecycle management
   - GIL release for C calls

2. **Cython → C Bindings** (cuda.bindings layer)
   - Direct function pointer calls
   - Error code handling
   - Memory safety

3. **C Bindings → CUDA Libraries**
   - Raw driver API calls
   - GPU hardware interaction

### Performance Optimizations

1. **Singleton Pattern** - Avoids recreating objects
2. **Lazy Initialization** - Defers expensive queries
3. **`nogil` Blocks** - Releases GIL for true parallelism
4. **Stream-Ordered Ops** - Maximizes async execution
5. **Memory Pools** - Reduces allocation overhead

### Error Handling Flow

```
CUDA Error
    ↓
Captured by handle_return()
    ↓
Converted to Python exception
    ↓
Propagated with detailed message
```

---

## Summary

This complete walkthrough demonstrated:
- **23 CUDA Driver/Runtime API calls** from a simple 65-line Python script
- **Multi-layer architecture** with clear separation of concerns
- **Performance-critical Cython** implementation with `nogil` blocks
- **Robust error handling** at every layer
- **Resource management** via RAII patterns
- **Interoperability** with CuPy via device pointers

The cuda.core.experimental API provides a **thin, efficient abstraction** over CUDA while maintaining full control and performance.

---

*For architecture details, see [ARCHITECTURE_cuda_core.md](./ARCHITECTURE_cuda_core.md)*
