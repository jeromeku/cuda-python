# Architecture Overview

This document explains the internal architecture of this repository, with a focus on the cuda_core package. It traces data and control flow from user-facing Python APIs through cython bindings to CUDA driver/runtime APIs and finally into kernel execution. It also highlights how multi-device work and synchronization are orchestrated.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Link Legend](#link-legend)
- [Repository Structure (high level)](#repository-structure-high-level)
- [Runtime Architecture](#runtime-architecture)
- [Data/Call Flow](#data-call-flow)
- [Multi-Device and Context Management](#multi-device-and-context-management)
- [Memory and IPC (high level)](#memory-and-ipc-high-level)
- [Bindings](#bindings)
- [Selected End-to-End Traces](#selected-end-to-end-traces)
- [Stream wait and event timing](#stream-wait-and-event-timing)
- [Notes on Error Handling](#notes-on-error-handling)
- [Appendix: System and Discovery](#appendix-system-and-discovery)
- [Further Reading](#further-reading)

## Link Legend

- Clickable code links follow this format: [filename:line](relative/path#Lline)
- Example: [_device.pyx:953](cuda_core/cuda/core/experimental/_device.pyx#L953)
- Open these docs in VSCode or a Markdown viewer that supports relative file links for the best experience.

## Repository Structure (high level)

- `cuda_core/`: High-level, Python(ic) CUDA interfaces and execution model; includes Cython modules for performance-critical paths.
- `cuda_bindings/`: Cython-based, low-level bindings to CUDA driver/runtime/nvrtc/nvvm/nvjitlink. Generated from .pxd/.pyx templates.
- `cuda_python/`: Meta package docs/build helpers.
- `cuda_pathfinder/`, `cuda_python_test_helpers/`: utilities and helpers used by tests and integrations.

<a id="runtime-architecture"></a>
## Runtime Architecture (Python → CUDA Driver/Runtime)

- User API entry points live under `cuda_core/cuda/core/experimental/`:
  - Device/Context/Stream/Event: `_device.pyx`, `_context.pyx`, `_stream.pyx`, `_event.pyx`
  - Memory and IPC: `_memory.pyx`
  - Program/Linker/ObjectCode/Kernel: `_program.py`, `_linker.py`, `_module.py`
  - Launch: `_launcher.pyx` with `LaunchConfig` in `_launch_config.py`
  - Utilities: `_utils/cuda_utils.pyx`, `_utils/clear_error_support.py`

- These modules call into cythonized CUDA bindings:
  - `from cuda.bindings cimport cydriver` for hot paths (C-level calls, nogil)
  - `from cuda.bindings import driver, runtime, nvrtc, nvvm` for Python-level wrappers
  - The bindings are generated from templates in `cuda_bindings/cuda/bindings/**` (see below)

<a id="data-call-flow"></a>
## Data/Call Flow (typical kernel path)

1) User constructs device and stream
   - Device singleton creation performs `cuInit(0)` once and caches per-thread devices:
     - Device.__new__: [_device.pyx:953](cuda_core/cuda/core/experimental/_device.pyx#L953)
     - Calls `cydriver.cuInit(0)`: [_device.pyx:956](cuda_core/cuda/core/experimental/_device.pyx#L956)
   - Selecting current context uses the primary context or a provided context:
     - `Device.set_current(...)`: [_device.pyx:1150](cuda_core/cuda/core/experimental/_device.pyx#L1150)
     - Primary context retain/set: [_device.pyx:1200](cuda_core/cuda/core/experimental/_device.pyx#L1200)
   - Create stream with priority and flags via driver:
     - `Stream._init(...)` builds options and calls `cuStreamCreateWithPriority`:
       [_stream.pyx:152](cuda_core/cuda/core/experimental/_stream.pyx#L152) → [_stream.pyx:171](cuda_core/cuda/core/experimental/_stream.pyx#L171)
       - Binding function: [cydriver.pyx.in:1269](cuda_bindings/cuda/bindings/cydriver.pyx.in#L1269)

2) Build or load code (PTX/CUBIN/LTO IR)
   - NVRTC compile:
     - `Program(..., code_type="c++")` then `Program.compile("ptx"|"cubin"|"ltoir")`
       - Compile function: [_program.py:569](cuda_core/cuda/core/experimental/_program.py#L569) (NVRTC branch begins at [_program.py:595](cuda_core/cuda/core/experimental/_program.py#L595))
       - NVRTC calls added: [_program.py:603](cuda_core/cuda/core/experimental/_program.py#L603) → [_program.py:627](cuda_core/cuda/core/experimental/_program.py#L627)
   - NVVM compile (optional backend):
     - Deferred import + capability checks: [_program.py:66](cuda_core/cuda/core/experimental/_program.py#L66)
     - NVVM branch: [_program.py:637](cuda_core/cuda/core/experimental/_program.py#L637)
   - Linker (nvJitLink or driver cuLink fallback):
     - Backend selection: [_linker.py:38](cuda_core/cuda/core/experimental/_linker.py#L38) and driver version parse at [_linker.py:44](cuda_core/cuda/core/experimental/_linker.py#L44)
     - Linking to `ObjectCode`: [_linker.py:459](cuda_core/cuda/core/experimental/_linker.py#L459)
   - Load object code and fetch kernels:
     - Lazy module/library load: [_module.py:600](cuda_core/cuda/core/experimental/_module.py#L600)
     - Retrieve kernel handle: [_module.py:634](cuda_core/cuda/core/experimental/_module.py#L634)

3) Launch kernel
   - Configure launch using `LaunchConfig` (grid/block/shmem/cluster/cooperative):
     - Option validation + device capability checks: [_launch_config.py:44](cuda_core/cuda/core/experimental/_launch_config.py#L44) and [_launch_config.py:80](cuda_core/cuda/core/experimental/_launch_config.py#L80)
     - Convert to native CUlaunchConfig: [_launch_config.py:101](cuda_core/cuda/core/experimental/_launch_config.py#L101)
   - Marshal kernel arguments:
     - `ParamHolder` converts Python/NumPy/ctypes/Buffer arguments into a contiguous argv-like array:
       - [_kernel_arg_handler.pyx:200](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L200)
   - Perform launch:
     - `launch(stream, config, kernel, *args)` picks `cuLaunchKernelEx` (>= 11.8) or `cuLaunchKernel`:
       - Ex path: [_launcher.pyx:86](cuda_core/cuda/core/experimental/_launcher.pyx#L86) or legacy path: [_launcher.pyx:94](cuda_core/cuda/core/experimental/_launcher.pyx#L94)
       - Driver entrypoint (legacy): driver bindings in [driver.pyx.in](cuda_bindings/cuda/bindings/driver.pyx.in)

4) Synchronization and progress
   - Stream synchronization: `cuStreamSynchronize` → [_stream.pyx:234](cuda_core/cuda/core/experimental/_stream.pyx#L234)
   - Device synchronization: `cuda_runtime.cudaDeviceSynchronize` → [_device.pyx:1317](cuda_core/cuda/core/experimental/_device.pyx#L1317)
   - Event record/wait/query/timing:
     - Record: `cuEventRecord` [_stream.pyx:265](cuda_core/cuda/core/experimental/_stream.pyx#L265)
     - Wait: `cuStreamWaitEvent` [_stream.pyx:283](cuda_core/cuda/core/experimental/_stream.pyx#L283) and [_stream.pyx:303](cuda_core/cuda/core/experimental/_stream.pyx#L303)
     - Query/sync/elapsed: [_event.pyx:185](cuda_core/cuda/core/experimental/_event.pyx#L185), [_event.pyx:179](cuda_core/cuda/core/experimental/_event.pyx#L179), [_event.pyx:125](cuda_core/cuda/core/experimental/_event.pyx#L125)

## Multi‑Device and Context Management

- Device instances are thread-local singletons; a TLS cache holds discovered devices.
  - Creation and caching: [_device.pyx:978](cuda_core/cuda/core/experimental/_device.pyx#L978)
- Primary context retain and current context management:
  - `_get_primary_context(...)`: [_device.pyx:911](cuda_core/cuda/core/experimental/_device.pyx#L911)
  - `Device.set_current(...)`: [_device.pyx:1150](cuda_core/cuda/core/experimental/_device.pyx#L1150)
- Resolving a stream’s device/context even if the current context changed later:
  - `Stream._get_device_and_context()` uses context switching to query device:
    - [_stream.pyx:326](cuda_core/cuda/core/experimental/_stream.pyx#L326)
    - Context dance implemented in `get_device_from_ctx(...)`: [_cuda_utils.pyx:197](cuda_core/cuda/core/experimental/_utils/cuda_utils.pyx#L197)
- Default streams and implicit sync semantics:
  - Legacy vs per-thread default stream selection via env var:
    - [_stream.pyx:399](cuda_core/cuda/core/experimental/_stream.pyx#L399)

## Memory and IPC (high level)

- Device memory allocation uses memory pool-backed `DeviceMemoryResource` by default, or a synchronous fallback:
  - Selected when building `Device` singletons (checks `CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`):
    - [_device.pyx:989](cuda_core/cuda/core/experimental/_device.pyx#L989)
- Buffer abstraction wraps a device pointer and its MemoryResource:
  - `Buffer._init(...)`: [_memory.pyx:118](cuda_core/cuda/core/experimental/_memory.pyx#L118)
  - Asynchronous deallocation via `_mr._deallocate` on a stream: [_memory.pyx:157](cuda_core/cuda/core/experimental/_memory.pyx#L157)
- IPC-enabled resources use `cuMemPoolExportPointer`/`ImportPointer` with descriptors:
  - Export descriptor: `Buffer.get_ipc_descriptor()`: [_memory.pyx:211](cuda_core/cuda/core/experimental/_memory.pyx#L211)
  - Import descriptor: `Buffer.from_ipc_descriptor(...)`: [_memory.pyx:221](cuda_core/cuda/core/experimental/_memory.pyx#L221)
  - Export pool handle: `DeviceMemoryResource.get_allocation_handle()`: [_memory.pyx:854](cuda_core/cuda/core/experimental/_memory.pyx#L854)
  - Import pool handle: `DeviceMemoryResource.from_allocation_handle(...)`: [_memory.pyx:809](cuda_core/cuda/core/experimental/_memory.pyx#L809)

### IPC Flow (visual)

```
Parent Proc (MR, Buffers)                 Child Proc (MMR)
------------------------------------      ----------------------------
DeviceMemoryResource(ipc_enabled=True)
  ├─ get_allocation_handle()  ─────────►  from_allocation_handle(handle)
  │                                       (mapped MR – cannot allocate)
  │
  ├─ Buffer.allocate(size)                Buffer.from_ipc_descriptor(mmr, desc)
  └─ Buffer.get_ipc_descriptor()  ─────►  (deserializer uses MMR + descriptor)

Alt: Send Buffer directly via Queue/Pipe → Buffer.__reduce__ encodes (MR UUID, desc)
      Child reconstructs Buffer using registered MMR (uuid → MMR registry)
```

Bindings: How cython glue is generated and used

- Generated bindings live under `cuda_bindings/cuda/bindings/` and are templated (`*.pxd.in`, `*.pyx.in`, `*.pxi.in`). During build, templates expand into concrete Cython modules that directly call CUDA C APIs from `libcuda`/`libcudart`/`libnvrtc`/`libnvvm`/`libnvJitLink`.
  - Example driver entry points used above:
    - `cuInit`: [cydriver.pyx.in:21](cuda_bindings/cuda/bindings/cydriver.pyx.in#L21)
    - `cuCtxGetCurrent`: [cydriver.pyx.in:195](cuda_bindings/cuda/bindings/cydriver.pyx.in#L195)
    - `cuStreamCreateWithPriority`: [cydriver.pyx.in:1269](cuda_bindings/cuda/bindings/cydriver.pyx.in#L1269)
    - `cuModuleLoadDataEx` (old loader): [cydriver.pyx.in:339](cuda_bindings/cuda/bindings/cydriver.pyx.in#L339)
    - `cuLibraryLoadFromFile` (new loader): [cydriver.pyx.in:435](cuda_bindings/cuda/bindings/cydriver.pyx.in#L435)
    - `cuLaunchKernel` (legacy): driver API in [driver.pyx.in](cuda_bindings/cuda/bindings/driver.pyx.in)
  - High-performance paths cimport `cydriver` and run nogil with `HANDLE_RETURN` (see [_cuda_utils.pyx:110](cuda_core/cuda/core/experimental/_utils/cuda_utils.pyx#L110)), while other calls use `driver` Python-level APIs with `handle_return(...)` for clear error strings (see [_cuda_utils.pyx:140](cuda_core/cuda/core/experimental/_utils/cuda_utils.pyx#L140)).

## Selected End-to-End Traces (short)

CUDA C++ string → compile → get kernel → launch

- User code (e.g., examples/vector_add.py): build Program → compile → get kernel → launch
  - `Program(code, "c++", options)`: options normalization: [_program.py:300](cuda_core/cuda/core/experimental/_program.py#L300)
  - `compile("cubin")`: NVRTC → optional nvJitLink → `ObjectCode`: [_program.py:569](cuda_core/cuda/core/experimental/_program.py#L569), [_program.py:662](cuda_core/cuda/core/experimental/_program.py#L662), [_program.py:637](cuda_core/cuda/core/experimental/_program.py#L637)
  - `get_kernel("vector_add<float>")`: [_module.py:634](cuda_core/cuda/core/experimental/_module.py#L634)
  - `LaunchConfig(grid, block)`: validation and native conversion: [_launch_config.py:24](cuda_core/cuda/core/experimental/_launch_config.py#L24), [_launch_config.py:101](cuda_core/cuda/core/experimental/_launch_config.py#L101)
  - `launch(stream, cfg, ker, args...)`: arg packing and cuLaunchKernel(Ex): [_kernel_arg_handler.pyx:200](cuda_core/cuda/core/experimental/_kernel_arg_handler.pyx#L200), [_launcher.pyx:86](cuda_core/cuda/core/experimental/_launcher.pyx#L86)

## Stream wait and event timing

- `s1.record()` records an event via `cuEventRecord`: [_stream.pyx:265](cuda_core/cuda/core/experimental/_stream.pyx#L265)
- `s2.wait(e)` waits via `cuStreamWaitEvent`: [_stream.pyx:283](cuda_core/cuda/core/experimental/_stream.pyx#L283)
- `e2 - e1` computes elapsed via `cuEventElapsedTime`: [_event.pyx:125](cuda_core/cuda/core/experimental/_event.pyx#L125)

## Notes on Error Handling

- C-level calls (cimport `cydriver`) use `HANDLE_RETURN(...)` and raise `CUDAError` with augmented explanations (maps common CUresult/cudaError_t): [_cuda_utils.pyx:110](cuda_core/cuda/core/experimental/_utils/cuda_utils.pyx#L110)
- Python-level binding calls return tuples `(err, ...)`; `handle_return(...)` unwraps or raises with log context for NVRTC/NVVM: [_cuda_utils.pyx:140](cuda_core/cuda/core/experimental/_utils/cuda_utils.pyx#L140)

## Appendix: System and Discovery

- `System` provides `driver_version`, `num_devices`, and `devices`:
  - [_system.py:17](cuda_core/cuda/core/experimental/_system.py#L17)

## Further Reading

- Binding templates and generation: `cuda_bindings/cuda/bindings/`
- Program/linker options and backend switching logic: `_program.py`, `_linker.py`
- Occupancy and kernel attributes: `_module.py` (attributes/occupancy use driver queries)
