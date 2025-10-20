# ARCHITECTURE: cuda.core.experimental

> **Last Updated:** 2025-10-19
> **Target Audience:** Developers who want to understand the internals of cuda.core.experimental
> **Purpose:** Comprehensive guide to the cuda_core high-level Python CUDA API architecture

---

## Table of Contents

1. [Overview](#overview)
2. [Bird's Eye View](#birds-eye-view)
3. [Core Components](#core-components)
4. [Data Flow Paths](#data-flow-paths)
5. [Key Abstractions](#key-abstractions)
6. [Code Organization](#code-organization)
7. [Threading and Context Management](#threading-and-context-management)
8. [Memory Management](#memory-management)
9. [Kernel Launch Pipeline](#kernel-launch-pipeline)
10. [Synchronization Primitives](#synchronization-primitives)

---

## Overview

`cuda.core.experimental` is a **high-level, Pythonic API** for CUDA programming built on top of the CUDA Driver API. It provides:

- **Clean object-oriented abstractions** for GPU devices, streams, memory, and kernels
- **Automatic resource management** with RAII-style patterns
- **Type-safe interfaces** leveraging Python type hints
- **Seamless interoperability** with other Python GPU libraries via DLPack and `__cuda_stream__` protocol
- **Performance-focused design** using Cython for critical paths

The architecture emphasizes:
- **Zero-copy where possible** - Direct pointer passing without unnecessary copies
- **Stream-ordered operations** - Asynchronous execution model matching CUDA semantics
- **Per-thread context management** - Thread-local device state
- **Minimal overhead** - Thin abstraction layer over CUDA Driver API

---

## Bird's Eye View

### Architectural Layers

```
┌─────────────────────────────────────────────────────────────┐
│                    User Application Code                     │
│              (e.g., vector_add.py, cuda_graphs.py)          │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              cuda.core.experimental (High-Level API)         │
│  ┌────────────┬──────────┬─────────┬─────────┬───────────┐ │
│  │   System   │  Device  │ Stream  │  Event  │  Program  │ │
│  │  _system   │ _device  │ _stream │ _event  │ _program  │ │
│  └────────────┴──────────┴─────────┴─────────┴───────────┘ │
│  ┌──────────────────────┬──────────────────┬──────────────┐ │
│  │  Memory Management   │  Kernel Launch   │    Graphs    │ │
│  │     _memory.pyx      │  _launcher.pyx   │  _graph.py   │ │
│  └──────────────────────┴──────────────────┴──────────────┘ │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│           Utility & Helper Layer (_utils/)                   │
│  • cuda_utils.pyx - Error handling, handle_return()         │
│  • clear_error_support.py - Type checking                   │
│  • driver/runtime wrappers - Normalized API access          │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│            cuda.bindings (Low-Level Bindings)                │
│  • cydriver.pyx - CUDA Driver API bindings                  │
│  • cyruntime.pyx - CUDA Runtime API bindings                │
│  • cynvrtc.pyx - Runtime Compilation bindings               │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                  Native CUDA Libraries                       │
│     libcuda.so / libcudart.so / libnvrtc.so                 │
└─────────────────────────────────────────────────────────────┘
```

### Component Relationships

```
                    ┌──────────┐
                    │  System  │ (Singleton - system info)
                    └────┬─────┘
                         │ queries
                         ▼
                    ┌──────────┐
                    │  Device  │ (Thread-local singleton per device)
                    └────┬─────┘
                         │ creates
        ┌────────────────┼────────────────┬──────────────────┐
        ▼                ▼                ▼                  ▼
   ┌─────────┐      ┌────────┐      ┌─────────┐       ┌─────────┐
   │ Stream  │      │ Buffer │      │  Event  │       │ Context │
   └────┬────┘      └───┬────┘      └────┬────┘       └─────────┘
        │               │                 │
        │               │                 │
        └───────┬───────┴─────────────────┘
                │ used by
                ▼
           ┌──────────┐
           │  Kernel  │
           │  Launch  │
           └──────────┘
```

---

## Core Components

### 1. System ([_system.py:9-65](../cuda_core/cuda/core/experimental/_system.py#L9-L65))

**Purpose:** Global CUDA system information (singleton)

**Key Methods:**
- `driver_version` → `(major, minor)` - [_system.py:27-39](../cuda_core/cuda/core/experimental/_system.py#L27-L39)
- `num_devices` → `int` - [_system.py:42-51](../cuda_core/cuda/core/experimental/_system.py#L42-L51)
- `devices` → `tuple[Device, ...]` - [_system.py:54-64](../cuda_core/cuda/core/experimental/_system.py#L54-L64)

**Implementation:**
```python
class System:
    _instance = None  # Singleton pattern

    @property
    def driver_version(self) -> tuple[int, int]:
        version = handle_return(driver.cuDriverGetVersion())
        return (version // 1000, (version % 1000) // 10)
```

**Usage:**
```python
from cuda.core.experimental import system
print(f"CUDA Driver: {system.driver_version}")
print(f"Found {system.num_devices} GPUs")
```

---

### 2. Device ([_device.pyx:925-1331](../cuda_core/cuda/core/experimental/_device.pyx#L925-L1331))

**Purpose:** Represents a GPU device and provides the main entry point for CUDA operations

**Singleton Behavior:**
- Thread-local singleton per device ID
- Stored in `_tls.devices` list - [_device.pyx:981-1004](../cuda_core/cuda/core/experimental/_device.pyx#L981-L1004)
- Created on first access to any device

**Key Properties:**
- `device_id` - Device ordinal [_device.pyx:1032-1034](../cuda_core/cuda/core/experimental/_device.pyx#L1032-L1034)
- `name` - Device name string [_device.pyx:1069-1079](../cuda_core/cuda/core/experimental/_device.pyx#L1069-L1079)
- `compute_capability` - (major, minor) tuple [_device.pyx:1090-1097](../cuda_core/cuda/core/experimental/_device.pyx#L1090-L1097)
- `properties` - DeviceProperties object [_device.pyx:1082-1087](../cuda_core/cuda/core/experimental/_device.pyx#L1082-L1087)
- `memory_resource` - MemoryResource for allocations [_device.pyx:1118-1125](../cuda_core/cuda/core/experimental/_device.pyx#L1118-L1125)
- `default_stream` - Default stream for device [_device.pyx:1128-1138](../cuda_core/cuda/core/experimental/_device.pyx#L1128-L1138)

**Key Methods:**
- `set_current(ctx=None)` - Initialize device and set context [_device.pyx:1150-1203](../cuda_core/cuda/core/experimental/_device.pyx#L1150-L1203)
- `create_stream(obj=None, options=None)` - Create new stream [_device.pyx:1225-1254](../cuda_core/cuda/core/experimental/_device.pyx#L1225-L1254)
- `create_event(options=None)` - Create new event [_device.pyx:1256-1276](../cuda_core/cuda/core/experimental/_device.pyx#L1256-L1276)
- `allocate(size, stream=None)` - Allocate device memory [_device.pyx:1278-1307](../cuda_core/cuda/core/experimental/_device.pyx#L1278-L1307)
- `sync()` - Synchronize device [_device.pyx:1309-1318](../cuda_core/cuda/core/experimental/_device.pyx#L1309-L1318)

**Initialization Flow:**
```
Device(0)
    ↓
cuInit(0) called once per process [_device.pyx:955-958]
    ↓
Check if device singleton exists [_device.pyx:978-1009]
    ↓
If first time:
    - Query device count via cuDeviceGetCount [_device.pyx:983-984]
    - Create Device objects for all devices [_device.pyx:986-1004]
    - Assign appropriate MemoryResource [_device.pyx:992-1000]
    - Store in thread-local _tls.devices list
    ↓
Return existing singleton [_device.pyx:1006-1009]
```

**Context Management:**
```
dev.set_current()
    ↓
Get or create primary context [_device.pyx:1199-1200]
    ↓
cuDevicePrimaryCtxRetain [_device.pyx:911-922]
    ↓
cuCtxSetCurrent [_device.pyx:1200-1202]
    ↓
Mark device as initialized [_device.pyx:1203]
```

---

### 3. DeviceProperties ([_device.pyx:38-909](../cuda_core/cuda/core/experimental/_device.pyx#L38-L909))

**Purpose:** Lazy-loaded cache of device attributes

**Architecture:**
- Caches attribute values on first access [_device.pyx:65-69](../cuda_core/cuda/core/experimental/_device.pyx#L65-L69)
- Uses `cuDeviceGetAttribute` for queries [_device.pyx:58-63](../cuda_core/cuda/core/experimental/_device.pyx#L58-L63)
- 100+ properties available (compute capability, memory, limits, etc.)

**Example Properties:**
- `max_threads_per_block` [_device.pyx:72-74](../cuda_core/cuda/core/experimental/_device.pyx#L72-L74)
- `multiprocessor_count` [_device.pyx:374-376](../cuda_core/cuda/core/experimental/_device.pyx#L374-L376)
- `compute_capability_major/minor` [_device.pyx:454-461](../cuda_core/cuda/core/experimental/_device.pyx#L454-L461)
- `memory_pools_supported` [_device.pyx:661-663](../cuda_core/cuda/core/experimental/_device.pyx#L661-L663)

**Caching Strategy:**
```python
cdef _get_cached_attribute(self, attr):
    if attr not in self._cache:
        self._cache[attr] = self._get_attribute(attr)  # Query driver once
    return self._cache[attr]
```

---

### 4. Stream ([_stream.pyx:95-388](../cuda_core/cuda/core/experimental/_stream.pyx#L95-L388))

**Purpose:** Represents a CUDA stream - a queue of GPU operations executed in order

**Types of Streams:**
1. **User-created streams** - Created via `Device.create_stream()` [_stream.pyx:141-176](../cuda_core/cuda/core/experimental/_stream.pyx#L141-L176)
2. **Foreign streams** - Wrapped via `__cuda_stream__` protocol [_stream.pyx:144-149](../cuda_core/cuda/core/experimental/_stream.pyx#L144-L149)
3. **Built-in streams:**
   - Legacy default: `CU_STREAM_LEGACY` [_stream.pyx:127-131](../cuda_core/cuda/core/experimental/_stream.pyx#L127-L131)
   - Per-thread default: `CU_STREAM_PER_THREAD` [_stream.pyx:133-138](../cuda_core/cuda/core/experimental/_stream.pyx#L133-L138)

**Key Properties:**
- `handle` - Underlying CUstream [_stream.pyx:201-209](../cuda_core/cuda/core/experimental/_stream.pyx#L201-L209)
- `is_nonblocking` - Lazy-queried flag [_stream.pyx:212-222](../cuda_core/cuda/core/experimental/_stream.pyx#L212-L222)
- `priority` - Stream priority [_stream.pyx:225-232](../cuda_core/cuda/core/experimental/_stream.pyx#L225-L232)
- `device` - Associated Device [_stream.pyx:307-319](../cuda_core/cuda/core/experimental/_stream.pyx#L307-L319)
- `context` - Associated Context [_stream.pyx:339-343](../cuda_core/cuda/core/experimental/_stream.pyx#L339-L343)

**Key Methods:**
- `sync()` - Wait for stream completion [_stream.pyx:234-237](../cuda_core/cuda/core/experimental/_stream.pyx#L234-L237)
- `record(event=None, options=None)` - Record event [_stream.pyx:239-267](../cuda_core/cuda/core/experimental/_stream.pyx#L239-L267)
- `wait(event_or_stream)` - Establish stream ordering [_stream.pyx:269-304](../cuda_core/cuda/core/experimental/_stream.pyx#L269-L304)
- `close()` - Destroy stream [_stream.pyx:181-194](../cuda_core/cuda/core/experimental/_stream.pyx#L181-L194)

**Stream Creation Flow:**
```
Device.create_stream(options=StreamOptions(nonblocking=True, priority=0))
    ↓
Stream._init() [_stream.pyx:141-176]
    ↓
cuCtxGetStreamPriorityRange [_stream.pyx:158-160]
    ↓
cuStreamCreateWithPriority [_stream.pyx:169-171]
    ↓
Return Stream object with handle
```

**Interoperability via `__cuda_stream__` Protocol:**
```python
# Any object implementing __cuda_stream__() can be used as a stream
class ForeignStream:
    def __cuda_stream__(self) -> tuple[int, int]:
        return (0, stream_ptr)  # version, handle

stream = Stream._init(obj=ForeignStream())
```

---

### 5. Event ([_event.pyx](../cuda_core/cuda/core/experimental/_event.pyx))

**Purpose:** Synchronization primitive for stream ordering and timing

**Key Properties:**
- `handle` - Underlying CUevent
- `is_timing_disabled` - Whether timing is enabled
- `is_from_external` - Whether event is externally managed

**Key Methods:**
- `sync()` - Block until event completes
- `is_done` - Check if event has completed (non-blocking)

**Usage Pattern:**
```python
event = dev.create_event()
stream.record(event)  # Record event on stream
stream.wait(event)    # Make stream wait for event
```

---

### 6. Program ([_program.py](../cuda_core/cuda/core/experimental/_program.py))

**Purpose:** Compiles CUDA C/C++ source code to executable modules

**Compilation Targets:**
- `"cubin"` - Device code binary
- `"ptx"` - Parallel Thread Execution intermediate
- `"ltoir"` - Link-Time Optimization IR

**Key Methods:**
- `compile(target, options=None, name_expressions=None)` → `ObjectCode`

**Compilation Flow:**
```
Program(code, code_type="c++", options=ProgramOptions(...))
    ↓
prog.compile("cubin", name_expressions=["kernel_name<T>"])
    ↓
nvrtcCreateProgram [_program.py]
    ↓
nvrtcCompileProgram (with options)
    ↓
nvrtcGetCUBIN / nvrtcGetPTX / nvrtcGetLTOIR
    ↓
Return ObjectCode containing compiled binary
```

**Supported Options:** (see [_program.py:130-200](../cuda_core/cuda/core/experimental/_program.py#L130-L200))
- Architecture target (`arch="sm_90"`)
- Optimization levels
- Debug/lineinfo generation
- Include paths, defines, macros
- Fast math, FTZ, precision settings
- Link-time optimization

---

### 7. ObjectCode & Kernel ([_module.py](../cuda_core/cuda/core/experimental/_module.py))

**Purpose:**
- **ObjectCode:** Represents compiled binary (CUBIN/PTX/LTOIR)
- **Kernel:** Represents a callable GPU function

**ObjectCode Loading:**
```
ObjectCode(code, code_type="cubin")
    ↓
cuModuleLoadData / cuModuleLoadDataEx
    ↓
Module handle stored
```

**Kernel Retrieval:**
```
kernel = module.get_kernel("kernel_name")
    ↓
cuModuleGetFunction
    ↓
Return Kernel object with function handle
```

**Kernel Properties:**
- `occupancy` - Occupancy calculator for launch configuration
- Various attributes (registers, shared memory, etc.)

---

## Data Flow Paths

### Path 1: Device Initialization

```
User Code                           cuda_core                        CUDA Driver API
────────────────────────────────────────────────────────────────────────────────────

dev = Device(0)
                           ──────▶  __new__() [_device.pyx:953]

                                    if not _is_cuInit:
                                        cuInit(0) ────────────▶ cuInit(0)
                                        _is_cuInit = True       Initialize CUDA driver

                                    if _tls.devices not exists:
                                        cuDeviceGetCount() ───▶ cuDeviceGetCount(&total)
                                                                Query # of devices

                                        for dev_id in range(total):
                                            create Device object
                                            assign MemoryResource
                                            store in _tls.devices

                           ◀──────  return _tls.devices[device_id]
                                    (Thread-local singleton)

dev.set_current()
                           ──────▶  set_current() [_device.pyx:1150]

                                    _get_primary_context(dev_id) ──▶ cuDevicePrimaryCtxRetain(&ctx, dev_id)
                                                                       Get/create primary context

                                    cuCtxSetCurrent(ctx) ──────────▶ cuCtxSetCurrent(ctx)
                                                                      Set current context

                                    _has_inited = True
                           ◀──────  return
```

**Files Involved:**
- [_device.pyx:953-1009](../cuda_core/cuda/core/experimental/_device.pyx#L953-L1009) - `Device.__new__()`
- [_device.pyx:1150-1203](../cuda_core/cuda/core/experimental/_device.pyx#L1150-L1203) - `Device.set_current()`
- [_device.pyx:911-922](../cuda_core/cuda/core/experimental/_device.pyx#L911-L922) - `_get_primary_context()`

---

### Path 2: Memory Allocation

```
User Code                           cuda_core                        CUDA Driver API
────────────────────────────────────────────────────────────────────────────────────

buf = dev.allocate(1024, stream)
                           ──────▶  Device.allocate() [_device.pyx:1278]

                                    if stream is None:
                                        stream = default_stream()

                                    return self._mr.allocate(size, stream)

                                    MemoryResource.allocate() [_memory.pyx]
                                        ↓
                                    DeviceMemoryResource._allocate()

                                    cuMemAllocAsync() ────────────▶ cuMemAllocAsync(&ptr, size, stream, pool)
                                                                     Async allocation from pool
                           ◀──────
                                    Buffer._init(ptr, size, mr, stream)
                                    return Buffer object

# Buffer is automatically freed when garbage collected
del buf
                           ──────▶  Buffer.__dealloc__()
                                    Buffer.close()

                                    self._mr._deallocate(ptr, size, stream)

                                    cuMemFreeAsync() ──────────────▶ cuMemFreeAsync(ptr, stream)
                                                                      Async deallocation
                           ◀──────  Buffer freed
```

**Files Involved:**
- [_device.pyx:1278-1307](../cuda_core/cuda/core/experimental/_device.pyx#L1278-L1307) - `Device.allocate()`
- [_memory.pyx:99-234](../cuda_core/cuda/core/experimental/_memory.pyx#L99-L234) - `Buffer` class
- [_memory.pyx:400+](../cuda_core/cuda/core/experimental/_memory.pyx#L400) - `DeviceMemoryResource`

**Memory Resource Types:**
1. **DeviceMemoryResource** - GPU memory with async allocation pools
2. **LegacyPinnedMemoryResource** - Host pinned memory
3. **VirtualMemoryResource** - Virtual memory management
4. **_SynchronousMemoryResource** - Fallback for devices without pool support

---

### Path 3: Kernel Compilation and Launch

**Complete end-to-end flow from source to execution:**

```
User Code                           cuda_core                        CUDA Libraries
────────────────────────────────────────────────────────────────────────────────────

# 1. COMPILATION PHASE

prog = Program(code, "c++",
               options=ProgramOptions(...))
                           ──────▶  Program.__init__() [_program.py]
                                    Store code and options

mod = prog.compile("cubin",
                   name_expressions=["kernel<T>"])
                           ──────▶  Program.compile() [_program.py]

                                    nvrtcCreateProgram() ──────────▶ nvrtcCreateProgram(&prog, code, ...)
                                                                      Create compilation program

                                    Format compiler options
                                    (arch, include paths, defines, etc.)

                                    nvrtcCompileProgram() ─────────▶ nvrtcCompileProgram(prog, options)
                                                                      Compile to device code

                                    if target == "cubin":
                                        nvrtcGetCUBIN() ───────────▶ nvrtcGetCUBIN(prog, &cubin)
                                    elif target == "ptx":
                                        nvrtcGetPTX() ─────────────▶ nvrtcGetPTX(prog, &ptx)
                           ◀──────
                                    ObjectCode._init(binary_data, "cubin")
                                    return ObjectCode

# 2. MODULE LOADING PHASE

kernel = mod.get_kernel("kernel<T>")
                           ──────▶  ObjectCode.get_kernel() [_module.py]

                                    if not _module_handle:
                                        cuModuleLoadData() ────────▶ cuModuleLoadData(&module, cubin_data)
                                                                      Load module into context

                                    cuModuleGetFunction() ─────────▶ cuModuleGetFunction(&func, module, name)
                                                                      Get kernel function handle
                           ◀──────
                                    Kernel._init(func_handle)
                                    return Kernel object

# 3. KERNEL LAUNCH PHASE

config = LaunchConfig(grid=N, block=256)
launch(stream, config, kernel, *args)
                           ──────▶  launch() [_launcher.pyx:42]

                                    ParamHolder(kernel_args) ──────▶ [_kernel_arg_handler.pyx]
                                    Pack arguments into pointer array

                                    if driver supports "Ex" API:
                                        _to_native_launch_config()

                                        cuLaunchKernelEx() ────────▶ cuLaunchKernelEx(&config, kernel, args, 0)
                                                                       Launch with extended config
                                    else:
                                        cuLaunchKernel() ──────────▶ cuLaunchKernel(kernel, gridX, gridY, gridZ,
                                                                                      blockX, blockY, blockZ,
                                                                                      shmem, stream, args, 0)
                                                                       Launch kernel
                           ◀──────
                                    return (kernel running async on stream)

stream.sync()
                           ──────▶  Stream.sync() [_stream.pyx:234]

                                    cuStreamSynchronize() ─────────▶ cuStreamSynchronize(stream)
                                                                      Wait for stream completion
                           ◀──────
                                    return (kernel finished)
```

**Files Involved:**
- [_program.py](../cuda_core/cuda/core/experimental/_program.py) - `Program` class and compilation
- [_module.py](../cuda_core/cuda/core/experimental/_module.py) - `ObjectCode` and `Kernel` classes
- [_launcher.pyx:42-99](../cuda_core/cuda/core/experimental/_launcher.pyx#L42-L99) - `launch()` function
- [_kernel_arg_handler.pyx](../cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx) - Argument marshaling
- [_launch_config.py](../cuda_core/cuda/core/experimental/_launch_config.py) - Launch configuration

**Argument Marshaling Details:**

The `ParamHolder` class handles the complex task of marshaling Python arguments into the format expected by CUDA:

```python
# User passes various Python objects:
launch(stream, config, kernel,
       buffer1.handle,           # CUdeviceptr
       buffer2.handle,           # CUdeviceptr
       np.uint64(size),          # numpy scalar
       3.14)                     # Python float

# ParamHolder creates array of pointers:
# void* params[] = { &ptr1, &ptr2, &size, &val }
```

---

### Path 4: Stream Synchronization and Events

```
User Code                           cuda_core                        CUDA Driver API
────────────────────────────────────────────────────────────────────────────────────

# Create event and record on stream1
event = dev.create_event()
                           ──────▶  Event._init() [_event.pyx]

                                    cuEventCreate() ───────────────▶ cuEventCreate(&event, flags)
                           ◀──────
                                    return Event object

stream1.record(event)
                           ──────▶  Stream.record() [_stream.pyx:239]

                                    cuEventRecord() ───────────────▶ cuEventRecord(event, stream1)
                                                                      Record event on stream1
                           ◀──────
                                    return event

# Make stream2 wait for stream1's work
stream2.wait(event)
                           ──────▶  Stream.wait() [_stream.pyx:269]

                                    cuStreamWaitEvent() ───────────▶ cuStreamWaitEvent(stream2, event, 0)
                                                                      stream2 waits for event
                           ◀──────
                                    return

# Alternative: wait for another stream directly
stream2.wait(stream1)
                           ──────▶  Stream.wait() [_stream.pyx:287-304]

                                    cuEventCreate() ───────────────▶ Create temporary event
                                    cuEventRecord() ───────────────▶ Record on stream1
                                    cuStreamWaitEvent() ───────────▶ stream2 waits for event
                                    cuEventDestroy() ──────────────▶ Destroy temporary event
                           ◀──────
                                    return

# Check if event completed (non-blocking)
if event.is_done:
                           ──────▶  Event.is_done [_event.pyx]

                                    cuEventQuery() ────────────────▶ cuEventQuery(event)
                                                                      Returns CUDA_SUCCESS if done
                           ◀──────                                    or CUDA_ERROR_NOT_READY if not
                                    return bool
```

**Files Involved:**
- [_event.pyx](../cuda_core/cuda/core/experimental/_event.pyx) - Event class
- [_stream.pyx:239-267](../cuda_core/cuda/core/experimental/_stream.pyx#L239-L267) - `Stream.record()`
- [_stream.pyx:269-304](../cuda_core/cuda/core/experimental/_stream.pyx#L269-L304) - `Stream.wait()`

---

## Key Abstractions

### 1. RAII Resource Management

All CUDA resources use RAII (Resource Acquisition Is Initialization) pattern:

```python
class Stream:
    def __dealloc__(self):
        self.close()  # Automatic cleanup

    cpdef close(self):
        if self._handle and not self._builtin:
            cuStreamDestroy(self._handle)
        self._handle = NULL
```

**Benefits:**
- No manual cleanup required
- Exception-safe resource management
- Prevents resource leaks

**Resources with RAII:**
- Stream → `cuStreamDestroy`
- Event → `cuEventDestroy`
- Buffer → `cuMemFreeAsync` or `cuMemFree`
- Module → `cuModuleUnload`
- Context → `cuCtxDestroy` (for non-primary contexts)

---

### 2. Lazy Initialization

Many properties are lazy-initialized to avoid unnecessary driver calls:

```python
@property
def priority(self) -> int:
    if self._priority == INT32_MIN:  # Not yet initialized
        cuStreamGetPriority(self._handle, &prio)
        self._priority = prio
    return self._priority
```

**Lazy-Initialized Properties:**
- Stream priority, flags
- Device attributes (via DeviceProperties cache)
- Stream's device_id and context

---

### 3. Singleton Pattern

**System Singleton:**
```python
class System:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
```

**Device Thread-Local Singleton:**
```python
# Each thread gets its own device singletons
_tls = threading.local()
_tls.devices = [Device(0), Device(1), ...]  # One per physical device

# Always returns the same object for same device_id in same thread
dev1 = Device(0)
dev2 = Device(0)
assert dev1 is dev2  # True!
```

---

### 4. Protocol-Based Interoperability

**`__cuda_stream__` Protocol:**

Enables seamless integration with other libraries (CuPy, PyTorch, etc.):

```python
class IsStreamT(Protocol):
    def __cuda_stream__(self) -> tuple[int, int]:
        """Returns (version, stream_ptr)"""
        ...

# cuda_core can wrap any object implementing this protocol
external_stream = torch.cuda.current_stream()
stream = dev.create_stream(obj=external_stream)
```

**DLPack Protocol:**

Zero-copy data exchange:

```python
# Export buffer to DLPack
capsule = buffer.__dlpack__(stream=stream.handle)

# Other library can import without copying
array = torch.from_dlpack(capsule)
```

---

## Code Organization

### Directory Structure

```
cuda_core/cuda/core/experimental/
├── __init__.py                    # Public API exports
├── _system.py                     # System singleton (65 lines)
├── _device.pyx                    # Device class (1331 lines, Cython)
├── _context.pyx                   # Context management (Cython)
├── _stream.pyx                    # Stream class (421 lines, Cython)
├── _event.pyx                     # Event class (Cython)
├── _memory.pyx                    # Buffer & MemoryResource (1600+ lines, Cython)
├── _memoryview.pyx                # Memory view protocol support (Cython)
├── _launcher.pyx                  # Kernel launch (112 lines, Cython)
├── _kernel_arg_handler.pyx        # Argument marshaling (Cython)
├── _program.py                    # Program compilation (900+ lines)
├── _module.py                     # ObjectCode & Kernel (850+ lines)
├── _linker.py                     # JIT linking (700+ lines)
├── _graph.py                      # CUDA graphs (1100+ lines)
├── _launch_config.py              # Launch configuration (200+ lines)
├── _dlpack.pyx                    # DLPack support (Cython)
└── _utils/
    ├── cuda_utils.pyx             # Error handling, driver/runtime wrappers
    ├── clear_error_support.py     # Type checking helpers
    ├── driver_cu_result_explanations.py   # Error messages
    └── runtime_cuda_error_explanations.py # Error messages
```

### Python vs Cython Files

**Cython (.pyx) - Performance Critical:**
- Device, Stream, Event, Memory classes
- Kernel launch and argument handling
- Direct C API calls with `nogil` blocks
- Type-safe with `cdef` declarations

**Python (.py) - Complex Logic:**
- Program compilation (NVRTC interaction)
- Module loading and linking
- CUDA graphs (complex object management)
- Configuration dataclasses

---

## Threading and Context Management

### Thread-Local State

```python
_tls = threading.local()  # Per-thread storage

# Each thread maintains:
_tls.devices = [...]       # Device singletons
_tls.primary_ctxs = [...]  # Primary context handles
```

**Why Thread-Local?**
- CUDA contexts have thread affinity
- Each thread may use different devices
- Enables safe multi-threaded GPU programming

### Context Stack

CUDA maintains a per-thread context stack:

```
Thread Context Stack
┌─────────────────┐
│  Current Ctx    │ ← cuCtxGetCurrent()
├─────────────────┤
│  Previous Ctx   │
├─────────────────┤
│  ...            │
└─────────────────┘
```

**Operations:**
- `cuCtxPushCurrent(ctx)` - Push context onto stack
- `cuCtxPopCurrent(&ctx)` - Pop context from stack
- `cuCtxSetCurrent(ctx)` - Replace current context

**cuda_core Usage:**
- Primary contexts used by default [_device.pyx:1199-1202](../cuda_core/cuda/core/experimental/_device.pyx#L1199-L1202)
- `Device.set_current(ctx)` can push custom context [_device.pyx:1180-1197](../cuda_core/cuda/core/experimental/_device.pyx#L1180-L1197)

---

## Memory Management

### Memory Resource Hierarchy

```
                MemoryResource (abstract)
                        │
        ┌───────────────┼───────────────┬─────────────────────┐
        ▼               ▼               ▼                     ▼
DeviceMemoryResource  Pinned  VirtualMemoryResource  _SynchronousMemoryResource
    (async pools)     Memory     (VA management)        (fallback)
```

### DeviceMemoryResource

**Purpose:** GPU memory allocation using stream-ordered memory pools

**Key Features:**
- Asynchronous allocation/deallocation
- Stream-ordered operations
- Memory pooling for performance
- IPC (Inter-Process Communication) support

**Allocation:**
```
DeviceMemoryResource.allocate(size, stream)
    ↓
cuMemAllocFromPoolAsync(ptr, size, pool, stream)
    ↓
Return Buffer object
```

**Deallocation:**
```
Buffer.close(stream)
    ↓
cuMemFreeAsync(ptr, stream)
    ↓
Memory returned to pool
```

**IPC Export/Import:**
```
# Process A: Export
descriptor = buffer.get_ipc_descriptor()
    ↓
cuMemPoolExportPointer(&data, ptr)
    ↓
Serialize descriptor

# Process B: Import
buffer = Buffer.from_ipc_descriptor(mr, descriptor, stream)
    ↓
cuMemPoolImportPointer(&ptr, pool, &data)
    ↓
Access same physical memory
```

### Memory Pools

**Pool Creation:**
- Automatic per-device pool creation
- Uses `cuMemPoolCreate` with device handle
- Pool trimming supported

**Benefits:**
- Reduced allocation overhead
- Better memory reuse
- Stream-ordered semantics

---

## Kernel Launch Pipeline

### Complete Launch Flow

```
1. User Code
   ↓
   launch(stream, config, kernel, arg1, arg2, ...)

2. Argument Marshaling [_kernel_arg_handler.pyx]
   ↓
   ParamHolder packs arguments:
   - Converts Python objects to C types
   - Creates array of pointers: void* params[]
   - Handles various types (int, float, CUdeviceptr, etc.)

3. Configuration Setup [_launcher.pyx]
   ↓
   if using Ex API:
       Create CUlaunchConfig:
       - gridDim = (gridX, gridY, gridZ)
       - blockDim = (blockX, blockY, blockZ)
       - sharedMemBytes = shmem_size
       - hStream = stream
       - attrs = additional attributes

4. Driver Call
   ↓
   cuLaunchKernelEx(config, kernel, params, 0)
   or
   cuLaunchKernel(kernel, gridX, gridY, gridZ,
                  blockX, blockY, blockZ, shmem, stream, params, 0)

5. Kernel Execution (GPU)
   ↓
   Kernel runs asynchronously on specified stream
```

### LaunchConfig

**Fields:**
- `grid`: `tuple[int, int, int]` - Grid dimensions
- `block`: `tuple[int, int, int]` - Block dimensions
- `shmem_size`: `int` - Dynamic shared memory size
- `cooperative_launch`: `bool` - Use cooperative groups
- Additional: cluster dimensions, programmatic dependent launch

**Helper Functions:**
- `_to_native_launch_config()` - Convert to `CUlaunchConfig`
- `_reduce_3_tuple()` - Calculate total threads
- Occupancy calculator for optimal configuration

---

## Synchronization Primitives

### Stream Ordering

**Sequential Execution within Stream:**
```python
launch(stream, config1, kernel1, ...)
launch(stream, config2, kernel2, ...)
# kernel2 waits for kernel1 automatically
```

**Cross-Stream Dependencies:**
```python
# Pattern 1: Event-based
event = stream1.record()
stream2.wait(event)

# Pattern 2: Direct stream wait
stream2.wait(stream1)  # Implicitly creates temporary event
```

### Event Types

**Event Flags:**
- `CU_EVENT_DEFAULT` - Normal event with timing
- `CU_EVENT_DISABLE_TIMING` - Faster event, no timing
- `CU_EVENT_BLOCKING_SYNC` - Use blocking sync

**Event Operations:**
- `record(stream)` - Capture point in stream
- `sync()` - CPU waits for event
- `is_done` - Non-blocking check
- `elapsed_time(start, end)` - Measure time between events

---

## Advanced Features

### CUDA Graphs

**Purpose:** Capture and replay GPU work for reduced launch overhead

**Usage:**
```python
# Capture phase
builder = dev.create_graph_builder()
with builder.capture(stream):
    launch(stream, config, kernel, ...)
    # Multiple operations...

graph = builder.build()

# Replay phase (very fast)
graph.launch(stream)
```

**Benefits:**
- Much lower launch overhead
- Better for repeated patterns
- Enables graph-level optimizations

---

## Error Handling

### Error Flow

```
CUDA Driver Call
    ↓
Returns CUresult error code
    ↓
handle_return(result) [cuda_utils.pyx]
    ↓
if result != CUDA_SUCCESS:
    Get error string
    ↓
    raise CUDAError(error_string)
```

**Error Types:**
- `CUDAError` - Base exception for CUDA errors
- Detailed error messages from driver_cu_result_explanations.py
- Stack traces preserved

**Best Practices:**
- All driver calls wrapped with `handle_return()`
- `nogil` blocks used for C calls
- Transaction class for cleanup on errors

---

## Performance Considerations

### Cython Optimizations

**`nogil` Blocks:**
```cython
with nogil:
    HANDLE_RETURN(cydriver.cuStreamSynchronize(self._handle))
```
- Releases Python GIL
- Enables true multi-threading
- Critical for performance

**C-level Types:**
```cython
cdef cydriver.CUstream _handle  # C pointer, not Python object
cdef int _device_id              # C int, not Python int
```

### Memory Optimizations

- **Pool Allocation:** Reduces malloc/free overhead
- **Stream Ordering:** Enables async execution
- **Zero-Copy:** DLPack and protocol-based sharing
- **Lazy Initialization:** Defers expensive queries

---

## Summary

cuda_core provides a **clean, performant, Pythonic API** for CUDA programming through:

1. **Cython-accelerated implementation** for critical paths
2. **RAII resource management** for safety
3. **Thread-local singletons** for correct CUDA semantics
4. **Protocol-based interoperability** with other libraries
5. **Stream-ordered async operations** matching CUDA model

The architecture carefully balances:
- **Performance** (Cython, nogil, zero-copy)
- **Safety** (RAII, type hints, error handling)
- **Usability** (Clean API, good defaults)
- **Interoperability** (Protocols, DLPack)

---

*This document provides the foundation for understanding cuda_core internals. For usage examples, see the companion walkthrough documents.*
