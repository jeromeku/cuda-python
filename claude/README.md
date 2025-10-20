# CUDA Python Architecture Documentation

> **Generated:** 2025-10-20
> **Purpose:** Comprehensive architecture documentation and annotated walkthroughs for the cuda-python repository

---

## Overview

This directory contains detailed architecture documentation for the CUDA Python project, focusing on helping developers understand the internals of the codebase through:

1. **Architecture documents** - System design and component relationships
2. **Annotated walkthroughs** - Line-by-line traces through real examples
3. **Call graphs** - Visual representations of data flow
4. **Code references** - Clickable links to source files

All documentation follows the philosophy outlined in [Architecture.md](https://matklad.github.io/2021/02/06/ARCHITECTURE.md.html) by providing "literate code" - explanatory prose combined with inline code snippets and source references.

**Documentation is organized into two main sections:**
- **[cuda_core/](./cuda_core/)** - High-level Pythonic API (`cuda.core.experimental`)
- **[cuda_bindings/](./cuda_bindings/)** - Low-level Cython bindings (`cuda.bindings`)

---

## Documentation Index

### Architecture Documents

| Document | Description | Status |
|----------|-------------|--------|
| [cuda_core/ARCHITECTURE_cuda_core.md](./cuda_core/ARCHITECTURE_cuda_core.md) | Complete architecture of `cuda.core.experimental` high-level API | ✅ Complete |
| [cuda_bindings/ARCHITECTURE_cuda_bindings.md](./cuda_bindings/ARCHITECTURE_cuda_bindings.md) | Low-level bindings layer architecture | ✅ Complete |
| ARCHITECTURE_cuda_pathfinder.md | Library discovery and loading system | 🔄 Planned |

### Example Walkthroughs - cuda_core

| Example | Walkthrough | Description | Status |
|---------|-------------|-------------|--------|
| [vector_add.py](../cuda_core/examples/vector_add.py) | [cuda_core/WALKTHROUGH_vector_add.md](./cuda_core/WALKTHROUGH_vector_add.md) | Complete end-to-end kernel launch pipeline | ✅ Complete |
| [simple_multi_gpu_example.py](../cuda_core/examples/simple_multi_gpu_example.py) | [cuda_core/WALKTHROUGH_multi_gpu.md](./cuda_core/WALKTHROUGH_multi_gpu.md) | Multi-GPU programming with concurrent execution | ✅ Complete |
| [cuda_graphs.py](../cuda_core/examples/cuda_graphs.py) | cuda_core/WALKTHROUGH_cuda_graphs.md | CUDA graph capture and replay | 🔄 Planned |
| [memory_ops.py](../cuda_core/examples/memory_ops.py) | cuda_core/WALKTHROUGH_memory_ops.md | Memory allocation and operations | 🔄 Planned |
| [saxpy.py](../cuda_core/examples/saxpy.py) | cuda_core/WALKTHROUGH_saxpy.md | Simple SAXPY operation | 🔄 Planned |
| [jit_lto_fractal.py](../cuda_core/examples/jit_lto_fractal.py) | cuda_core/WALKTHROUGH_jit_lto.md | JIT compilation with LTO | 🔄 Planned |

### Test Walkthroughs - cuda_core

| Test | Walkthrough | Description | Status |
|------|-------------|-------------|--------|
| [memory_ipc/test_memory_ipc.py](../cuda_core/tests/memory_ipc/test_memory_ipc.py) | [cuda_core/WALKTHROUGH_memory_ipc.md](./cuda_core/WALKTHROUGH_memory_ipc.md) | Inter-process GPU memory sharing via IPC | ✅ Complete |

### Example Walkthroughs - cuda_bindings

| Example | Walkthrough | Description | Status |
|---------|-------------|-------------|--------|
| [vectorAddMMAP_test.py](../cuda_bindings/examples/0_Introduction/vectorAddMMAP_test.py) | [cuda_bindings/WALKTHROUGH_vectorAddMMAP.md](./cuda_bindings/WALKTHROUGH_vectorAddMMAP.md) | Virtual memory management with multi-device striping | ✅ Complete |
| [simpleP2P_test.py](../cuda_bindings/examples/0_Introduction/simpleP2P_test.py) | [cuda_bindings/WALKTHROUGH_simpleP2P.md](./cuda_bindings/WALKTHROUGH_simpleP2P.md) | Peer-to-peer GPU memory access | ✅ Complete |
| 0_Introduction/vectorAddDrv_test.py | cuda_bindings/WALKTHROUGH_vectorAddDrv.md | Low-level driver API vector addition | 🔄 Planned |
| 3_CUDA_Features/simpleCudaGraphs_test.py | cuda_bindings/WALKTHROUGH_simpleCudaGraphs_low.md | CUDA graphs with driver API | 🔄 Planned |

---

## How to Use This Documentation

### For New Contributors

Start with the architecture documents to get a high-level understanding:

1. **High-Level API**: Read [cuda_core/ARCHITECTURE_cuda_core.md](./cuda_core/ARCHITECTURE_cuda_core.md) for the Pythonic API design
2. **Low-Level Bindings**: Read [cuda_bindings/ARCHITECTURE_cuda_bindings.md](./cuda_bindings/ARCHITECTURE_cuda_bindings.md) for the Cython bindings layer
3. Pick an example walkthrough:
   - [cuda_core/WALKTHROUGH_vector_add.md](./cuda_core/WALKTHROUGH_vector_add.md) - High-level API
   - [cuda_bindings/WALKTHROUGH_simpleP2P.md](./cuda_bindings/WALKTHROUGH_simpleP2P.md) - Low-level bindings
4. Follow along with the source code open in your editor
5. Use the clickable links to jump to specific code sections

### For Debugging

When debugging an issue:

1. Find the relevant component in the architecture document
2. Look at the "Data Flow Paths" section
3. Follow the call trace for your operation
4. Check the example walkthroughs for similar patterns

### For Adding Features

When adding new functionality:

1. Review the architecture of related components
2. Follow established patterns from existing code
3. See how similar features are implemented in examples
4. Update documentation when adding new abstractions

---

## Documentation Structure

### Architecture Documents

Each architecture document follows this structure:

```
1. Overview
2. Bird's Eye View (diagrams)
3. Core Components (detailed descriptions)
4. Data Flow Paths (traces through the code)
5. Key Abstractions (design patterns)
6. Code Organization (file structure)
7. Advanced Topics (threading, memory, etc.)
```

### Walkthrough Documents

Each walkthrough follows this structure:

```
1. Full Example Code
2. Call Stack Overview
3. Phase-by-Phase Traces:
   - User code snippet
   - Call trace with line numbers
   - CUDA API calls
   - Results/state changes
4. Complete Call Graph
5. Key Takeaways
```

---

## Code Reference Format

All code references use clickable markdown links:

- **File reference:** [_device.pyx](../cuda_core/cuda/core/experimental/_device.pyx)
- **Line number:** [_device.pyx:925](../cuda_core/cuda/core/experimental/_device.pyx#L925)
- **Line range:** [_device.pyx:925-1331](../cuda_core/cuda/core/experimental/_device.pyx#L925-L1331)

These links are clickable in VSCode and GitHub when viewing as markdown.

---

## cuda_core Architecture Summary

### High-Level Overview

```
┌───────────────────────────────────────────────────────────┐
│              User Application Code                        │
└────────────────────┬──────────────────────────────────────┘
                     │
                     ▼
┌───────────────────────────────────────────────────────────┐
│          cuda.core.experimental (High-Level API)          │
│  • System, Device, Stream, Event                          │
│  • Program, Kernel, ObjectCode                            │
│  • Buffer, MemoryResource                                 │
│  • Graph, GraphBuilder                                    │
│                                                           │
│  Implementation: Python + Cython (.pyx files)             │
└────────────────────┬──────────────────────────────────────┘
                     │
                     ▼
┌───────────────────────────────────────────────────────────┐
│          cuda.bindings (Low-Level Bindings)               │
│  • cydriver - CUDA Driver API                             │
│  • cyruntime - CUDA Runtime API                           │
│  • cynvrtc - Runtime Compilation                          │
│                                                           │
│  Implementation: Cython bindings to C APIs                │
└────────────────────┬──────────────────────────────────────┘
                     │
                     ▼
┌───────────────────────────────────────────────────────────┐
│              CUDA Libraries (.so/.dll)                    │
│  libcuda.so | libcudart.so | libnvrtc.so                 │
└───────────────────────────────────────────────────────────┘
```

### Key Components

| Component | File | Purpose |
|-----------|------|---------|
| **System** | [_system.py](../cuda_core/cuda/core/experimental/_system.py) | Global CUDA system info (singleton) |
| **Device** | [_device.pyx](../cuda_core/cuda/core/experimental/_device.pyx) | GPU device representation and entry point |
| **Stream** | [_stream.pyx](../cuda_core/cuda/core/experimental/_stream.pyx) | Asynchronous execution queue |
| **Event** | [_event.pyx](../cuda_core/cuda/core/experimental/_event.pyx) | Synchronization primitive |
| **Buffer** | [_memory.pyx](../cuda_core/cuda/core/experimental/_memory.pyx) | GPU memory allocation |
| **Program** | [_program.py](../cuda_core/cuda/core/experimental/_program.py) | CUDA C/C++ compilation |
| **Kernel** | [_module.py](../cuda_core/cuda/core/experimental/_module.py) | Callable GPU function |

### Data Flow Example

```
User: dev = Device(0); dev.set_current()
    ↓
cuda_core: Device.__new__()
    ↓
cydriver: cuInit(0), cuDevicePrimaryCtxRetain(), cuCtxSetCurrent()
    ↓
libcuda.so: Initialize GPU, create context
```

---

## Contributing to Documentation

When adding new features, please update the documentation:

### Adding New Components

1. Add component description to relevant ARCHITECTURE document
2. Update data flow diagrams
3. Add code organization references
4. Create example walkthrough if applicable

### Updating Existing Components

1. Update architecture document with changes
2. Update affected walkthroughs
3. Check that line number references are still accurate
4. Add migration notes if API changes

### Documentation Standards

- **Use clickable links:** All file references should be markdown links
- **Include line numbers:** Reference specific code locations
- **Show data transformations:** Trace values through the call stack
- **Diagram frequently:** Visual aids help understanding
- **Keep examples simple:** Focus on one concept at a time
- **Test links:** Ensure all references point to valid locations

---

## Quick Reference

### File Locations

```
cuda-python/
├── cuda_core/
│   ├── cuda/core/experimental/
│   │   ├── __init__.py           # Public API exports
│   │   ├── _system.py            # System singleton
│   │   ├── _device.pyx           # Device class (Cython)
│   │   ├── _stream.pyx           # Stream class (Cython)
│   │   ├── _memory.pyx           # Memory management (Cython)
│   │   ├── _program.py           # Compilation
│   │   ├── _module.py            # Kernel loading
│   │   ├── _launcher.pyx         # Kernel launch (Cython)
│   │   └── _utils/               # Utilities
│   ├── examples/                 # High-level examples
│   └── tests/                    # High-level tests
├── cuda_bindings/
│   ├── cuda/bindings/
│   │   ├── cydriver.pyx.in       # Driver API bindings (template)
│   │   ├── cyruntime.pyx.in      # Runtime API bindings (template)
│   │   ├── cynvrtc.pyx.in        # NVRTC bindings (template)
│   │   ├── driver.py             # Driver API wrappers
│   │   ├── runtime.py            # Runtime API wrappers
│   │   └── nvrtc.py              # NVRTC wrappers
│   └── examples/                 # Low-level examples
└── claude/                       # 📚 THIS DOCUMENTATION
    ├── README.md                 # This file (index)
    ├── cuda_core/                # High-level API docs
    │   ├── ARCHITECTURE_cuda_core.md
    │   ├── WALKTHROUGH_vector_add.md
    │   ├── WALKTHROUGH_multi_gpu.md
    │   └── WALKTHROUGH_memory_ipc.md
    └── cuda_bindings/            # Low-level bindings docs
        ├── ARCHITECTURE_cuda_bindings.md
        ├── WALKTHROUGH_vectorAddMMAP.md
        └── WALKTHROUGH_simpleP2P.md
```

### Common Patterns

**Device Initialization:**
```python
dev = Device(0)      # Create/get singleton
dev.set_current()    # Set context
```

**Stream Operations:**
```python
stream = dev.create_stream()
# ... launch work on stream ...
stream.sync()        # Wait for completion
```

**Memory Allocation:**
```python
buf = dev.allocate(1024, stream)  # Async allocation
# ... use buffer ...
buf.close(stream)    # Async deallocation
```

**Kernel Compilation & Launch:**
```python
prog = Program(code, "c++", options=opts)
mod = prog.compile("cubin")
kernel = mod.get_kernel("kernel_name")
launch(stream, config, kernel, *args)
```

---

## Additional Resources

### External Documentation

- [CUDA Driver API Reference](https://docs.nvidia.com/cuda/cuda-driver-api/)
- [CUDA Runtime API Reference](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- [NVRTC Documentation](https://docs.nvidia.com/cuda/nvrtc/)
- [Cython Documentation](https://cython.readthedocs.io/)

### Related Projects

- [CuPy](https://cupy.dev/) - NumPy-compatible array library
- [Numba](https://numba.pydata.org/) - JIT compiler for Python
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [RAPIDS](https://rapids.ai/) - GPU-accelerated data science

### Citation

If you find this documentation helpful for your research or development, please cite the CUDA Python project:

```
NVIDIA CUDA Python
https://github.com/NVIDIA/cuda-python
```

---

## Feedback

Found an error or have suggestions? Please:
1. Open an issue on [GitHub](https://github.com/NVIDIA/cuda-python/issues)
2. Submit a pull request with corrections
3. Reach out to the maintainers

---

**Navigation:**
- [← Back to Repository Root](../README.md)
- **cuda_core Documentation:**
  - [Architecture: cuda_core →](./cuda_core/ARCHITECTURE_cuda_core.md)
  - [Walkthrough: vector_add →](./cuda_core/WALKTHROUGH_vector_add.md)
  - [Walkthrough: multi_gpu →](./cuda_core/WALKTHROUGH_multi_gpu.md)
  - [Walkthrough: memory_ipc →](./cuda_core/WALKTHROUGH_memory_ipc.md)
- **cuda_bindings Documentation:**
  - [Architecture: cuda_bindings →](./cuda_bindings/ARCHITECTURE_cuda_bindings.md)
  - [Walkthrough: vectorAddMMAP →](./cuda_bindings/WALKTHROUGH_vectorAddMMAP.md)
  - [Walkthrough: simpleP2P →](./cuda_bindings/WALKTHROUGH_simpleP2P.md)
