# Cuda Core Walkthroughs

## Table of Contents

- [Trace 1: Build a templated SAXPY kernel, load it, and fetch a Kernel](#trace-1)
- [Trace 2: Launch a kernel with various scalar and pointer argument types](#trace-2)
- [Trace 3: End-to-end from example saxpy.py (with CuPy arrays)](#trace-3)
- [Trace 4: Event timing and stream ordering](#trace-4)
- [Trace 5: Launching with default streams and cross-stream dependency](#trace-5)
- [Trace 6: Occupancy queries (attributes and recommendations)](#trace-6)
- [Trace 7: Memory IPC tests (queues, pipes, registry)](#trace-7)
- [Trace 8: Multi-GPU example (separate contexts, parallel launches)](#trace-8)

This supplement provides detailed, annotated call-path traces from user-facing Python APIs in cuda_core down to CUDA driver/runtime calls and kernels. Each trace includes inline code excerpts and clickable source links.

Legend

- [path:line] links to the referenced source line in this repository
- Arrows depict control/data flow across layers

<a id="trace-1"></a>
## Trace 1: Build a templated SAXPY kernel, load it, and fetch a Kernel

Overview

We compile a templated C++ kernel via NVRTC, request name expressions for two instantiations, retrieve a kernel handle, and prepare for launch. This shows the creation of the NVRTC program, compilation steps, object code handling, and kernel retrieval.

Entry (test fixture)

- Test fixture compiles C++ template with NVRTC and requests two instantiations via name expressions:
  - Creating `Program`: [test_module.py:62](cuda_core/tests/test_module.py#L62)
  - `Program.compile("cubin", name_expressions=(...))`: [test_module.py:66](cuda_core/tests/test_module.py#L66)

Program construction and compile (NVRTC backend)

- `ProgramOptions` encode arch and flags; defaults to current device arch if absent
  - Options normalization: [_program.py:300](cuda_core/cuda/core/experimental/_program.py#L300)
- `Program.compile("cubin")` (NVRTC path):
  - Adds name expressions: [_program.py:603](cuda_core/cuda/core/experimental/_program.py#L603)
  - Compile call (NVRTC): [_program.py:611](cuda_core/cuda/core/experimental/_program.py#L611)
  - Extract code + symbol mapping: [_program.py:617](cuda_core/cuda/core/experimental/_program.py#L617), [_program.py:621](cuda_core/cuda/core/experimental/_program.py#L621)
  - Return `ObjectCode`: [_program.py:635](cuda_core/cuda/core/experimental/_program.py#L635)

ObjectCode and kernel retrieval

- Lazy module/library load happens on first access:
  - Backend selection and loaders: [_module.py:600](cuda_core/cuda/core/experimental/_module.py#L600)
- `ObjectCode.get_kernel("saxpy<float>")` maps unmangled name if needed and fetches a kernel handle:
  - [_module.py:634](cuda_core/cuda/core/experimental/_module.py#L634)
  - For CUDA 12+ “new” loader, uses `cuLibraryGetKernel`; otherwise uses `cuModuleGetFunction`

Bindings (called during the flow)

- NVRTC entry points come from `cuda.bindings.nvrtc` (Python-level bindings)
- Module/library loaders and kernel getters are driver bindings in `cuda.bindings.driver`/`cydriver`:
  - `cuModuleLoadDataEx`: [cydriver.pyx.in:339](cuda_bindings/cuda/bindings/cydriver.pyx.in#L339)
  - `cuLibraryLoadFromFile`: [cydriver.pyx.in:435](cuda_bindings/cuda/bindings/cydriver.pyx.in#L435)

<a id="trace-2"></a>
## Trace 2: Launch a kernel with various scalar and pointer argument types

Overview

We construct a launch configuration, marshal heterogeneous kernel arguments, then select `cuLaunchKernelEx` (or legacy `cuLaunchKernel`). This demonstrates the `__cuda_stream__` protocol and low-level argument packing for performance.

Entry (test)

- The test builds a type-specialized kernel, allocates a destination buffer, then launches:
  - Program build: [test_launcher.py:215](cuda_core/tests/test_launcher.py#L215)
  - Kernel retrieval: [test_launcher.py:218](cuda_core/tests/test_launcher.py#L218)
  - Launch: [test_launcher.py:219](cuda_core/tests/test_launcher.py#L219)

Launch path

- `launch(stream, config, kernel, *args)` validates inputs and chooses launch API:
  - Stream handle extraction or `__cuda_stream__` protocol: [_launcher.pyx:63](cuda_core/cuda/core/experimental/_launcher.pyx#L63)
  - `LaunchConfig` normalization: [_launcher.pyx:74](cuda_core/cuda/core/experimental/_launcher.pyx#L74)
  - Marshal args with `ParamHolder`: [_launcher.pyx:78](cuda_core/cuda/core/experimental/_launcher.pyx#L78)
  - Choose `cuLaunchKernelEx` (11.8+/12.x) else `cuLaunchKernel`: [_launcher.pyx:86](cuda_core/cuda/core/experimental/_launcher.pyx#L86)

Argument marshalling details

- `ParamHolder` supports Python scalars, NumPy scalars, ctypes scalars, complex, half, Buffer handles:
  - Constructor walks `kernel_args` and fills a vector of addresses: [_kernel_arg_handler.pyx:200](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L200)
  - NumPy/ctypes mappings: [_kernel_arg_handler.pyx:236](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L236)
  - Buffer device pointer and address-of handling: [_kernel_arg_handler.pyx:209](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L209)

Bindings (called during the flow)

- `cuLaunchKernelEx`/`cuLaunchKernel`: `cuda_bindings/cuda/bindings/driver.pyx.in` (symbols resolved at import)

<a id="trace-3"></a>
## Trace 3: End-to-end from example saxpy.py (with CuPy arrays)

Overview

This example drives a complete path: device/context selection, stream creation, NVRTC compile, kernel retrieval, launch with CuPy device pointers, and synchronization.

Entry (example)

- Device/stream setup: [saxpy.py:35](cuda_core/examples/saxpy.py#L35) → [saxpy.py:37](cuda_core/examples/saxpy.py#L37)
  - `Device()` singleton ensures `cuInit` once: [_device.pyx:953](cuda_core/cuda/core/experimental/_device.pyx#L953)
  - `Device.set_current()` binds primary context: [_device.pyx:1150](cuda_core/cuda/core/experimental/_device.pyx#L1150)
  - `Device.create_stream()` → `cuStreamCreateWithPriority`: [_stream.pyx:152](cuda_core/cuda/core/experimental/_stream.pyx#L152)
- Program/compile/get kernel:
  - `Program(..., "c++")`: [saxpy.py:41](cuda_core/examples/saxpy.py#L41)
  - `compile("cubin", name_expressions=...)`: [saxpy.py:46](cuda_core/examples/saxpy.py#L46)
  - `get_kernel("saxpy<float>")`: [saxpy.py:53](cuda_core/examples/saxpy.py#L53)
- Prepare args and launch:
  - `LaunchConfig(grid, block)`: [saxpy.py:68](cuda_core/examples/saxpy.py#L68)
  - `launch(s, config, ker, a, x.data.ptr, y.data.ptr, out.data.ptr, size)`: [saxpy.py:72](cuda_core/examples/saxpy.py#L72)
  - `Stream.sync()` waits for completion: [saxpy.py:73](cuda_core/examples/saxpy.py#L73) → [_stream.pyx:234](cuda_core/cuda/core/experimental/_stream.pyx#L234)

Buffer-backed launch (second half of example)

- `Device.allocate(...)` returns `Buffer` backed by the device’s memory resource:
  - [saxpy.py:91](cuda_core/examples/saxpy.py#L91) → [_device.pyx:1278](cuda_core/cuda/core/experimental/_device.pyx#L1278)
  - Memory resource selection at Device creation: [_device.pyx:989](cuda_core/cuda/core/experimental/_device.pyx#L989)
- Passing the `Buffer` directly to `launch` uses its device pointer automatically:
  - [saxpy.py:100](cuda_core/examples/saxpy.py#L100) → arg packing handles `Buffer`: [_kernel_arg_handler.pyx:209](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L209)

<a id="trace-4"></a>
## Trace 4: Event timing and stream ordering

Overview

Events recorded on streams form synchronization points. Subtracting two timed events obtains elapsed GPU time. `Stream.wait` establishes cross-stream dependencies via `cuStreamWaitEvent`.

Entry (test)

- Record two events on a stream and subtract for elapsed timing:
- `e1 = stream.record(...)`, `e2 = stream.record(...)`: [test_event.py:18](cuda_core/tests/test_event.py#L18) → [test_event.py:31](cuda_core/tests/test_event.py#L31), [test_event.py:37](cuda_core/tests/test_event.py#L37)
  - `e2.sync()` and `e2 - e1`: [test_event.py:31](cuda_core/tests/test_event.py#L31) → [test_event.py:36](cuda_core/tests/test_event.py#L36)

Event record/wait/subtract internals

- `Stream.record(event, options)` creates/records CUevent:
  - Event creation and flag mapping: [_event.pyx:88](cuda_core/cuda/core/experimental/_event.pyx#L88) → [_event.pyx:104](cuda_core/cuda/core/experimental/_event.pyx#L104)
  - Record call: `cuEventRecord`: [_stream.pyx:261](cuda_core/cuda/core/experimental/_stream.pyx#L261) → [_stream.pyx:266](cuda_core/cuda/core/experimental/_stream.pyx#L266)
- `Event.sync()` waits via `cuEventSynchronize`: [_event.pyx:179](cuda_core/cuda/core/experimental/_event.pyx#L179)
- `Event.__sub__` uses `cuEventElapsedTime` and translates common error cases to clear messages:
  - [_event.pyx:125](cuda_core/cuda/core/experimental/_event.pyx#L125)

<a id="trace-5"></a>
## Trace 5: Launching with default streams and cross-stream dependency

Overview

Default stream selection is controlled via an environment variable. Cross-stream ordering is achieved by recording an event on one stream and waiting for it on another.

Default streams

- Legacy vs per-thread default stream is selected via env var `CUDA_PYTHON_CUDA_PER_THREAD_DEFAULT_STREAM`:
  - Getter: [_stream.pyx:399](cuda_core/cuda/core/experimental/_stream.pyx#L399)
  - Device-facing convenience: `Device.default_stream`: [_device.pyx:1127](cuda_core/cuda/core/experimental/_device.pyx#L1127)

Cross-stream wait

- `s2.wait(e1)` establishes an ordering dependency using an event recorded on `s1`:
  - [_stream.pyx:269](cuda_core/cuda/core/experimental/_stream.pyx#L269) → [_stream.pyx:287](cuda_core/cuda/core/experimental/_stream.pyx#L287)

<a id="trace-6"></a>
## Trace 6: Occupancy queries (attributes and recommendations)

Overview

The attributes API exposes compiled-kernel metadata (registers, shared memory, etc.), while occupancy helpers query driver heuristics for suggested launch parameters.

Entry (test)

- Get kernel attributes and occupancy suggestions for `saxpy`:
  - Attributes API: [test_module.py:130](cuda_core/tests/test_module.py#L130)
  - Occupancy examples: [test_module.py:274](cuda_core/tests/test_module.py#L274), [test_module.py:292](cuda_core/tests/test_module.py#L292), [test_module.py:313](cuda_core/tests/test_module.py#L313), [test_module.py:335](cuda_core/tests/test_module.py#L335)

Kernel attributes/occupancy internals

- `Kernel.attributes` routes to different driver queries depending on backend:
  - [_module.py:361](cuda_core/cuda/core/experimental/_module.py#L361) → [_module.py:420](cuda_core/cuda/core/experimental/_module.py#L420)
- Occupancy helpers call driver occupancy APIs:
  - `max_active_blocks_per_multiprocessor`: [_module.py:212](cuda_core/cuda/core/experimental/_module.py#L212)
  - `max_potential_block_size`: [_module.py:241](cuda_core/cuda/core/experimental/_module.py#L241)
  - `available_dynamic_shared_memory_per_block`: [_module.py:292](cuda_core/cuda/core/experimental/_module.py#L292)
  - Cluster-related: [_module.py:313](cuda_core/cuda/core/experimental/_module.py#L313), [_module.py:335](cuda_core/cuda/core/experimental/_module.py#L335)

Bindings generation and its effect on call paths

- For performance-critical paths, cuda_core cimports `cydriver` and runs C calls under nogil with inline error translation (`HANDLE_RETURN`). Example sites:
- `cuStreamCreateWithPriority`: [_stream.pyx:169](cuda_core/cuda/core/experimental/_stream.pyx#L169) calling [cydriver.pyx.in:1269](cuda_bindings/cuda/bindings/cydriver.pyx.in#L1269)
  - `cuEventRecord/Synchronize`: [_stream.pyx:265](cuda_core/cuda/core/experimental/_stream.pyx#L265), [_event.pyx:179](cuda_core/cuda/core/experimental/_event.pyx#L179)
  - `cuCtx*` context switches in `get_device_from_ctx`: [_cuda_utils.pyx:197](cuda_core/cuda/core/experimental/_utils/cuda_utils.pyx#L197)
- For richer error messages or where GIL is fine, calls go through Python-level bindings and `handle_return(...)`, e.g. `driver.cuLaunchKernel` or NVRTC functions, which unwrap tuple returns and augment errors with logs.

Diagrams

Kernel launch pipeline (simplified)

  Python (user)
    ↓ build/compile (NVRTC/NVVM)
  Program.compile → ObjectCode → get_kernel
    ↓ prepare config & args
  LaunchConfig + ParamHolder
    ↓ choose driver entrypoint
  cuLaunchKernelEx / cuLaunchKernel
    ↓ enqueue on stream
  Driver schedules kernel on device

Context/Stream/Device resolution

  Device.set_current → cuCtxSetCurrent
  Stream._get_context → cuStreamGetCtx
  Stream._get_device_and_context → get_device_from_ctx (context dance)

Where to explore next

- Multi-GPU/multi-context orchestration in `Device`, `Stream`, `Event` and cluster support in `LaunchConfig`
- Memory IPC facilities in `_memory.pyx` (mapped resources, descriptors), tests under `cuda_core/tests/memory_ipc/`

<a id="trace-7"></a>
## Trace 7: Memory IPC tests (queues, pipes, registry)

Overview

Memory resources can be shared across processes using either pool allocation handles or buffer descriptors. Tests demonstrate Queue/Pipe transports, deep reduction, and the MMR registry.

Overview

- IPC memory pools and buffers are created by `DeviceMemoryResource` and `Buffer`. Sharing uses either:
  - Allocation handles (pool-level) via `get_allocation_handle()`/`from_allocation_handle()`
  - Buffer descriptors via `Buffer.get_ipc_descriptor()`/`Buffer.from_ipc_descriptor()`
  - MR registry (`register`/`from_registry`) + Python pickling hooks for deep transfer

Key primitives

- Export pool handle: [_memory.pyx:854](cuda_core/cuda/core/experimental/_memory.pyx#L854)
- Import pool handle: [_memory.pyx:809](cuda_core/cuda/core/experimental/_memory.pyx#L809)
- Export buffer descriptor: [_memory.pyx:211](cuda_core/cuda/core/experimental/_memory.pyx#L211)
- Import buffer descriptor: [_memory.pyx:221](cuda_core/cuda/core/experimental/_memory.pyx#L221)
- Buffer pickling hook returns `(Buffer.from_ipc_descriptor, (mr, desc))`: [_memory.pyx:131](cuda_core/cuda/core/experimental/_memory.pyx#L131)
- MR deep-reduce hook (for spawning): [_memory.pyx:991](cuda_core/cuda/core/experimental/_memory.pyx#L991)
- Registry store: [_memory.pyx:582](cuda_core/cuda/core/experimental/_memory.pyx#L582)

Test flows

- Single producer/consumer via `multiprocessing.Queue` sending buffers directly:
  - Allocate and fill, send `buffer` on queue: [test_memory_ipc.py:23](cuda_core/tests/memory_ipc/test_memory_ipc.py#L23)
  - Child receives and modifies using helper: [test_memory_ipc.py:37](cuda_core/tests/memory_ipc/test_memory_ipc.py#L37)
  - Under the hood, `buffer.__reduce__` serializes as descriptor + MR for reconstruction: [_memory.pyx:131](cuda_core/cuda/core/experimental/_memory.pyx#L131)

- Multiple processes, same buffers (two children share two buffers):
  - Parent allocates two buffers and sends to both: [test_memory_ipc.py:34](cuda_core/tests/memory_ipc/test_memory_ipc.py#L34) → [test_memory_ipc.py:52](cuda_core/tests/memory_ipc/test_memory_ipc.py#L52)
  - Each child writes a distinct pattern and closes: [test_memory_ipc.py:59](cuda_core/tests/memory_ipc/test_memory_ipc.py#L59) → [test_memory_ipc.py:66](cuda_core/tests/memory_ipc/test_memory_ipc.py#L66)

- Send pool handle on a pipe + buffers both directly and by descriptor:
  - Parent: get handle and send: [test_serialize.py:34](cuda_core/tests/memory_ipc/test_serialize.py#L34) → [test_serialize.py:42](cuda_core/tests/memory_ipc/test_serialize.py#L42)
  - Child: reconstruct MR from handle, then `Buffer.from_ipc_descriptor(...)`: [test_serialize.py:60](cuda_core/tests/memory_ipc/test_serialize.py#L60) → [test_serialize.py:68](cuda_core/tests/memory_ipc/test_serialize.py#L68)

- Send MR first (registers it), then send buffers over `Queue`:
  - Parent: send MR then buffer: [test_serialize.py:90](cuda_core/tests/memory_ipc/test_serialize.py#L90), [test_serialize.py:95](cuda_core/tests/memory_ipc/test_serialize.py#L95)
  - Child: receives MR, then buffer can be used directly (registry hit): [test_serialize.py:111](cuda_core/tests/memory_ipc/test_serialize.py#L111) → [test_serialize.py:118](cuda_core/tests/memory_ipc/test_serialize.py#L118)

- Worker pool variants:
  - Deep-transfer each buffer (simple): map over buffers: [test_workerpool.py:40](cuda_core/tests/memory_ipc/test_workerpool.py#L40) → worker sets current device and fills: [test_workerpool.py:47](cuda_core/tests/memory_ipc/test_workerpool.py#L47) → [test_workerpool.py:50](cuda_core/tests/memory_ipc/test_workerpool.py#L50)
  - IPC descriptors path: pass MR set at init + buffer descriptor indices: [test_workerpool.py:76](cuda_core/tests/memory_ipc/test_workerpool.py#L76) → [test_workerpool.py:86](cuda_core/tests/memory_ipc/test_workerpool.py#L86) → [test_workerpool.py:90](cuda_core/tests/memory_ipc/test_workerpool.py#L90)
  - Registry path: send pickled buffers; child unpickles and uses registry to match MR: [test_workerpool.py:120](cuda_core/tests/memory_ipc/test_workerpool.py#L120) → [test_workerpool.py:127](cuda_core/tests/memory_ipc/test_workerpool.py#L127)

Notes on platform

- IPC-enabled pools are Linux-only (POSIX FD handles). Code paths guard and skip on unsupported platforms.

<a id="trace-8"></a>
## Trace 8: Multi-GPU example (separate contexts, parallel launches)

Overview

Demonstrates independent contexts and streams on two GPUs. Each device compiles and launches a kernel with proper stream ordering relative to foreign (CuPy) streams.

Entry (example)

- Requires 2+ GPUs; otherwise exits: [simple_multi_gpu_example.py:15](cuda_core/examples/simple_multi_gpu_example.py#L15)
- GPU0: set current device + stream, compile `vector_add`: [simple_multi_gpu_example.py:24](cuda_core/examples/simple_multi_gpu_example.py#L24) → [simple_multi_gpu_example.py:38](cuda_core/examples/simple_multi_gpu_example.py#L38)
- GPU1: set current device + stream, compile `vector_sub`: [simple_multi_gpu_example.py:42](cuda_core/examples/simple_multi_gpu_example.py#L42) → [simple_multi_gpu_example.py:62](cuda_core/examples/simple_multi_gpu_example.py#L62)

Streams and foreign stream protocol

- Adaptor class to bridge foreign streams without `__cuda_stream__`: [simple_multi_gpu_example.py:70](cuda_core/examples/simple_multi_gpu_example.py#L70) → [simple_multi_gpu_example.py:78](cuda_core/examples/simple_multi_gpu_example.py#L78)
- Wrap CuPy streams and establish stream order with `Stream.wait(...)`: [simple_multi_gpu_example.py:94](cuda_core/examples/simple_multi_gpu_example.py#L94), [simple_multi_gpu_example.py:116](cuda_core/examples/simple_multi_gpu_example.py#L116)

Launch and validate

- Create `LaunchConfig` and launch on both GPUs: [simple_multi_gpu_example.py:89](cuda_core/examples/simple_multi_gpu_example.py#L89), [simple_multi_gpu_example.py:111](cuda_core/examples/simple_multi_gpu_example.py#L111)
- Sync and validate results on each GPU: [simple_multi_gpu_example.py:122](cuda_core/examples/simple_multi_gpu_example.py#L122) → [simple_multi_gpu_example.py:129](cuda_core/examples/simple_multi_gpu_example.py#L129)
- Code excerpt (annotated):

```
# test_module.py
prog = Program(SAXPY_KERNEL, code_type="c++")        # → ProgramOptions normalized (arch, flags)
mod = prog.compile("cubin",                            # → NVRTC path (adds name expressions)
                   name_expressions=("saxpy<float>", "saxpy<double>"))
ker = mod.get_kernel("saxpy<float>")                  # → CUfunction/CUkernel via loader
```

Call stack (key steps)

- ProgramOptions normalized: [_program.py:300](cuda_core/cuda/core/experimental/_program.py#L300)
- Add name expressions + compile via NVRTC: [_program.py:603](cuda_core/cuda/core/experimental/_program.py#L603), [_program.py:611](cuda_core/cuda/core/experimental/_program.py#L611)
- Build symbol map and `ObjectCode`: [_program.py:621](cuda_core/cuda/core/experimental/_program.py#L621), [_program.py:635](cuda_core/cuda/core/experimental/_program.py#L635)
- Lazy module load + kernel lookup: [_module.py:600](cuda_core/cuda/core/experimental/_module.py#L600), [_module.py:634](cuda_core/cuda/core/experimental/_module.py#L634)
- Code excerpt (annotated):

```
# test_launcher.py
stream = Device().create_stream()
config = LaunchConfig(grid=(1,1,1), block=(1,1,1))
launch(stream, config, ker, arr.ctypes.data, scalar)
#            │        │      │    └─ ctypes scalar → copied to temporary storage
#            │        │      └─ CUfunction/CUkernel
#            │        └─ normalized, converted to CUlaunchConfig
#            └─ may be foreign (via __cuda_stream__), or our Stream
```

Call stack (key steps)

- Validate stream/convert foreign stream: [_launcher.pyx:63](cuda_core/cuda/core/experimental/_launcher.pyx#L63)
- Normalize options: [_launcher.pyx:74](cuda_core/cuda/core/experimental/_launcher.pyx#L74)
- Marshal args (Buffer, numpy/ctypes scalars, complex, half): [_kernel_arg_handler.pyx:200](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L200), [_kernel_arg_handler.pyx:209](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L209), [_kernel_arg_handler.pyx:236](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L236)
- Choose launch entrypoint: [_launcher.pyx:86](cuda_core/cuda/core/experimental/_launcher.pyx#L86)
- Code excerpt (annotated):

```
# saxpy.py (second half)
buf = dev.allocate(size * 8, stream=s)          # → DeviceMemoryResource.allocate (pool-backed)
launch(s, config, ker, a, x.data.ptr, y.data.ptr, buf, size)
#                                   └─ Buffer handled by ParamHolder → device pointer
```
- Code excerpt (annotated):

```
# test_event.py
e1 = stream.record(options=EventOptions(enable_timing=True))  # cuEventCreate + cuEventRecord
# ... do queued work ...
e2 = stream.record(options=EventOptions(enable_timing=True))
e2.sync()                                                    # cuEventSynchronize
elapsed_ms = e2 - e1                                         # cuEventElapsedTime
```
- Code excerpts (annotated):

```
# test_memory_ipc.py (single child)
buffer = mr.allocate(NBYTES)
queue.put(buffer)                       # Buffer.__reduce__ → (mr, descriptor)

# test_serialize.py (pipe + handle)
alloc_handle = mr.get_allocation_handle()
send_handle(parent_conn, alloc_handle.handle, pid)
buffer_desc = buffer.get_ipc_descriptor()
# child: mr = DeviceMemoryResource.from_allocation_handle(device, handle)
#        buf = Buffer.from_ipc_descriptor(mr, buffer_desc)
```
- Code excerpt (annotated):

```
# simple_multi_gpu_example.py
dev0.set_current(); stream0 = dev0.create_stream()
dev1.set_current(); stream1 = dev1.create_stream()
stream0.wait(cp_stream0); stream1.wait(cp_stream1)    # cross-lib stream ordering via events
launch(stream0, config0, ker_add, a.ptr, b.ptr, c.ptr, size)
launch(stream1, config1, ker_sub, x.ptr, y.ptr, z.ptr, size)
```
