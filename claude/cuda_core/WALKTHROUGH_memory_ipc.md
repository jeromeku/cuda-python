# WALKTHROUGH: Inter-Process Communication (IPC) Memory Sharing

> **Test:** [cuda_core/tests/memory_ipc/test_memory_ipc.py](../cuda_core/tests/memory_ipc/test_memory_ipc.py)
> **Purpose:** Complete trace of GPU memory sharing between processes using CUDA IPC

---

## Overview

This walkthrough demonstrates **Inter-Process Communication (IPC)** for GPU memory, allowing multiple processes to access the same physical GPU memory without copying. This is critical for:
- Multi-process GPU applications
- Distributed computing frameworks
- Data pipeline parallelism
- Shared memory caching

**Key CUDA IPC Features:**
- Memory pool handles can be shared across processes
- Buffer descriptors enable zero-copy sharing
- Stream-ordered operations maintain coherence
- POSIX file descriptors used for sharing on Linux

---

## Table of Contents

1. [IPC Concepts](#ipc-concepts)
2. [Test Case 1: Basic IPC](#test-case-1-basic-ipc)
3. [Test Case 2: Multiple Processes](#test-case-2-multiple-processes)
4. [Test Case 3: Shared Allocation Handle](#test-case-3-shared-allocation-handle)
5. [Complete Call Graphs](#complete-call-graphs)
6. [Memory Flow Diagrams](#memory-flow-diagrams)

---

## IPC Concepts

### What is CUDA IPC?

CUDA Inter-Process Communication allows processes to share GPU memory:

```
Process A                    Process B
┌────────────┐              ┌────────────┐
│ Allocate   │              │            │
│ GPU Memory │              │            │
│  [Buffer]  │              │            │
└─────┬──────┘              └────────────┘
      │
      │ Export IPC Descriptor
      │ (serializable handle)
      │
      ├───────────────────────────────────►
      │                         │
      │                    Import Descriptor
      │                         │
      │                    ┌────▼──────┐
      │                    │  Access   │
      │                    │ Same GPU  │
      │                    │  Memory!  │
      │                    └───────────┘
      │
  Both processes access the SAME physical memory
```

### CUDA API Calls Involved

**Export (Sender):**
1. `cuMemAllocFromPoolAsync()` - Allocate from IPC-enabled pool
2. `cuMemPoolExportPointer()` - Export buffer descriptor
3. Serialize descriptor and send to other process

**Import (Receiver):**
1. Receive serialized descriptor
2. `cuMemPoolImportPointer()` - Import buffer from descriptor
3. Access memory directly (zero-copy)

### Memory Pool Architecture

```
┌─────────────────────────────────────────────────────┐
│          IPC-Enabled Memory Pool                    │
│                                                     │
│  Created with: DeviceMemoryResourceOptions(        │
│    ipc_enabled=True                                 │
│  )                                                  │
│                                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐         │
│  │ Buffer 1 │  │ Buffer 2 │  │ Buffer 3 │         │
│  │  (IPC)   │  │  (IPC)   │  │  (IPC)   │         │
│  └──────────┘  └──────────┘  └──────────┘         │
│       ▲             ▲             ▲                │
│       │             │             │                │
│       └─────────────┴─────────────┘                │
│         All exportable via IPC                     │
└─────────────────────────────────────────────────────┘
```

---

## Test Case 1: Basic IPC

### Test Code

[test_memory_ipc.py:17-48](../cuda_core/tests/memory_ipc/test_memory_ipc.py#L17-L48)

```python
class TestIpcMempool:
    def test_main(self, ipc_device, ipc_memory_resource):
        device = ipc_device
        mr = ipc_memory_resource

        # Start child process
        queue = mp.Queue()
        process = mp.Process(target=self.child_main, args=(device, mr, queue))
        process.start()

        # Allocate and fill memory
        buffer = mr.allocate(NBYTES)  # 64 bytes
        helper = IPCBufferTestHelper(device, buffer)
        helper.fill_buffer(flipped=False)  # Pattern: [0, 1, 2, ..., 63]

        # Export buffer via IPC
        queue.put(buffer)

        # Wait for child
        process.join(timeout=20)

        # Verify child modified buffer
        helper.verify_buffer(flipped=True)  # Pattern: [255, 254, 253, ..., 192]
        buffer.close()

    def child_main(self, device, mr, queue):
        device.set_current()
        buffer = queue.get(timeout=20)
        helper = IPCBufferTestHelper(device, buffer)
        helper.verify_buffer(flipped=False)  # Read original pattern
        helper.fill_buffer(flipped=True)     # Write flipped pattern
        buffer.close()
```

### Complete Call Trace

```
┌─────────────────────────────────────────────────────────────┐
│ PARENT PROCESS: Setup                                       │
└─────────────────────────────────────────────────────────────┘

1. Fixture: ipc_device
   ──────────────────────────────────────────────────────────
   File: conftest.py:75-93

   device = Device()
       ↓
   [See WALKTHROUGH_vector_add.md for Device creation details]

   device.set_current()
       ↓
   cuInit(0)
   cuDevicePrimaryCtxRetain(&ctx, 0)
   cuCtxSetCurrent(ctx)

   # Check IPC support
   device.properties.memory_pools_supported
       ↓
   cuDeviceGetAttribute(&val, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, 0)
       → val = 1 (supported)

   device.properties.handle_type_posix_file_descriptor_supported
       ↓
   cuDeviceGetAttribute(&val,
       CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, 0)
       → val = 1 (supported)

   return device

2. Fixture: ipc_memory_resource
   ──────────────────────────────────────────────────────────
   File: conftest.py:96-102

   options = DeviceMemoryResourceOptions(
       max_size=2097152,  # 2 MB
       ipc_enabled=True   # ← Key: Enable IPC
   )

   mr = DeviceMemoryResource(ipc_device, options=options)
       ↓
       File: _memory.pyx (DeviceMemoryResource class)
       ──────────────────────────────────────────────────────
       Create memory pool configuration:

       pool_props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED
       pool_props.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR  # IPC!
       pool_props.location.type = CU_MEM_LOCATION_TYPE_DEVICE
       pool_props.location.id = device_id  # 0

       cuMemPoolCreate(&pool, &pool_props)
           ↓
           ┌────────────────────────────────────────┐
           │ CUDA Driver API Call                   │
           │ cuMemPoolCreate(&pool, &props)         │
           │ → pool = 0x7f8a5000000 (example addr)  │
           │ Creates IPC-enabled memory pool        │
           │ Returns: CUDA_SUCCESS                  │
           └────────────────────────────────────────┘

       if options.max_size:
           cuMemPoolSetAttribute(pool,
               CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
               max_size)

       self._mempool_handle = pool
       self._is_ipc_enabled = True  # ← Track IPC status

   assert mr.is_ipc_enabled  # True
   return mr

┌─────────────────────────────────────────────────────────────┐
│ PARENT PROCESS: Allocate and Fill Buffer                    │
└─────────────────────────────────────────────────────────────┘

3. Allocate Buffer
   ──────────────────────────────────────────────────────────
   buffer = mr.allocate(NBYTES)  # 64 bytes
       ↓
       File: _memory.pyx (DeviceMemoryResource.allocate)
       ──────────────────────────────────────────────────────

       if stream is None:
           stream = default_stream()

       cuMemAllocFromPoolAsync(&ptr, size, pool, stream)
           ↓
           ┌────────────────────────────────────────┐
           │ CUDA Driver API Call                   │
           │ cuMemAllocFromPoolAsync(&ptr,          │
           │   64, 0x7f8a5000000, stream)           │
           │ → ptr = 0x7f8a6000000 (device memory)  │
           │ Allocates from IPC-enabled pool        │
           │ Returns: CUDA_SUCCESS                  │
           └────────────────────────────────────────┘

       return Buffer._init(ptr, 64, mr, stream)

   Result: buffer.handle = 0x7f8a6000000

4. Fill Buffer with Test Pattern
   ──────────────────────────────────────────────────────────
   helper = IPCBufferTestHelper(device, buffer)
   helper.fill_buffer(flipped=False)
       ↓
       File: utility.py:47-54
       ──────────────────────────────────────────────────────

       # Create unified memory scratch buffer
       self.scratch_buffer = DummyUnifiedMemoryResource(device).allocate(64)
           ↓
           cuMemAllocManaged(&ptr, 64, CU_MEM_ATTACH_GLOBAL)
               ↓
               ┌────────────────────────────────────────┐
               │ CUDA Driver API Call                   │
               │ cuMemAllocManaged(&ptr, 64, ...)       │
               │ → ptr = 0x7f8a7000000 (unified mem)    │
               │ CPU and GPU can both access            │
               │ Returns: CUDA_SUCCESS                  │
               └────────────────────────────────────────┘

       # Fill pattern: [0, 1, 2, ..., 63]
       ptr = ctypes.cast(scratch_buffer.handle, ctypes.POINTER(ctypes.c_byte))
       for i in range(64):
           ptr[i] = ctypes.c_byte(i)  # CPU writes to unified memory

       # Copy to device buffer
       buffer.copy_from(scratch_buffer, stream=stream)
           ↓
           File: _memory.pyx:271-294
           ──────────────────────────────────────────────────

           cuMemcpyAsync(dst_ptr, src_ptr, size, stream)
               ↓
               ┌────────────────────────────────────────┐
               │ CUDA Driver API Call                   │
               │ cuMemcpyAsync(0x7f8a6000000,           │
               │   0x7f8a7000000, 64, stream)           │
               │ Async copy: unified → device           │
               │ Returns: CUDA_SUCCESS                  │
               └────────────────────────────────────────┘

       device.sync()
           ↓
           cudaDeviceSynchronize()

   Result: Device buffer contains [0, 1, 2, ..., 63]

┌─────────────────────────────────────────────────────────────┐
│ PARENT PROCESS: Export Buffer via IPC                       │
└─────────────────────────────────────────────────────────────┘

5. Put Buffer in Queue (triggers IPC export)
   ──────────────────────────────────────────────────────────
   queue.put(buffer)
       ↓
       Python multiprocessing serializes buffer using pickle

       buffer.__reduce__()
           ↓
           File: _memory.pyx:131-133
           ──────────────────────────────────────────────────

           return Buffer.from_ipc_descriptor, (
               self.memory_resource,
               self.get_ipc_descriptor()  # ← Export IPC descriptor
           )

       buffer.get_ipc_descriptor()
           ↓
           File: _memory.pyx:211-219
           ──────────────────────────────────────────────────

           if not self._mr.is_ipc_enabled:
               raise RuntimeError("Memory resource is not IPC-enabled")

           cuMemPoolExportPointer(&data, ptr)
               ↓
               ┌────────────────────────────────────────┐
               │ CUDA Driver API Call                   │
               │ cuMemPoolExportPointer(&data,          │
               │   0x7f8a6000000)                       │
               │ → data = export descriptor structure   │
               │   Contains:                            │
               │   - Pool handle reference              │
               │   - Offset within pool                 │
               │   - Size information                   │
               │ Returns: CUDA_SUCCESS                  │
               └────────────────────────────────────────┘

           # Serialize descriptor to bytes
           data_bytes = bytes(data.reserved)

           return IPCBufferDescriptor._init(data_bytes, 64)

   Result: Queue contains serialized (mr, descriptor) tuple

┌─────────────────────────────────────────────────────────────┐
│ CHILD PROCESS: Import and Access Buffer                     │
└─────────────────────────────────────────────────────────────┘

6. Child Process Starts
   ──────────────────────────────────────────────────────────
   process = mp.Process(target=child_main, args=(device, mr, queue))
   process.start()
       ↓
       Spawns new Python process (via 'spawn' method)
       New process has separate address space
       Device and mr objects are pickled and unpickled

7. Child: Initialize CUDA
   ──────────────────────────────────────────────────────────
   File: test_memory_ipc.py:49-55

   def child_main(self, device, mr, queue):
       device.set_current()
           ↓
           # Child process initializes CUDA independently
           cuInit(0)
           cuDevicePrimaryCtxRetain(&ctx, 0)
           cuCtxSetCurrent(ctx)

           # Child has its own CUDA context on same GPU

8. Child: Receive and Import Buffer
   ──────────────────────────────────────────────────────────
   buffer = queue.get(timeout=20)
       ↓
       Python unpickles buffer using __reduce__ result

       Buffer.from_ipc_descriptor(mr, ipc_buffer_descriptor)
           ↓
           File: _memory.pyx:222-234
           ──────────────────────────────────────────────────

           if not mr.is_ipc_enabled:
               raise RuntimeError("Memory resource is not IPC-enabled")

           # Deserialize descriptor
           memcpy(share_data.reserved, descriptor._reserved, size)

           cuMemPoolImportPointer(&ptr, mr._mempool_handle, &share_data)
               ↓
               ┌────────────────────────────────────────┐
               │ CUDA Driver API Call                   │
               │ cuMemPoolImportPointer(&ptr,           │
               │   child_pool, &share_data)             │
               │ → ptr = 0x7f8a6000000 (SAME ADDRESS!)  │
               │ Maps to same physical GPU memory       │
               │ Returns: CUDA_SUCCESS                  │
               └────────────────────────────────────────┘

           return Buffer._init(ptr, 64, mr, stream)

   Result: Child process buffer points to SAME GPU memory!

   Child Address Space              GPU Physical Memory
   ┌──────────────────┐            ┌──────────────────┐
   │ buffer.handle    │───────────►│  0x7f8a6000000   │
   │ = 0x7f8a6000000  │            │  [0,1,2,...,63]  │
   └──────────────────┘            └──────────────────┘
                                           ▲
   Parent Address Space                   │
   ┌──────────────────┐                   │
   │ buffer.handle    │───────────────────┘
   │ = 0x7f8a6000000  │
   └──────────────────┘

9. Child: Verify Original Pattern
   ──────────────────────────────────────────────────────────
   helper = IPCBufferTestHelper(device, buffer)
   helper.verify_buffer(flipped=False)
       ↓
       File: utility.py:56-65
       ──────────────────────────────────────────────────────

       # Copy from device to unified memory
       scratch_buffer.copy_from(buffer, stream=stream)
           ↓
           cuMemcpyAsync(scratch_ptr, buffer_ptr, 64, stream)

       device.sync()

       # Verify on CPU
       ptr = ctypes.cast(scratch_buffer.handle, ctypes.POINTER(ctypes.c_byte))
       for i in range(64):
           assert ptr[i] == i  # ✓ Pattern matches!

   Result: Child verified parent's data [0, 1, 2, ..., 63]

10. Child: Fill with Flipped Pattern
    ──────────────────────────────────────────────────────────
    helper.fill_buffer(flipped=True)
        ↓
        # Fill scratch: [255, 254, 253, ..., 192]
        ptr = ctypes.cast(scratch_buffer.handle, ctypes.POINTER(ctypes.c_byte))
        for i in range(64):
            ptr[i] = ctypes.c_byte(255 - i)

        # Copy to shared device buffer
        buffer.copy_from(scratch_buffer, stream=stream)
            ↓
            cuMemcpyAsync(buffer_ptr, scratch_ptr, 64, stream)

        device.sync()

    Result: Shared GPU memory now contains [255, 254, 253, ..., 192]

    GPU Physical Memory
    ┌──────────────────────────────────┐
    │  0x7f8a6000000                   │
    │  [255, 254, 253, ..., 192]       │
    │  (modified by child!)            │
    └──────────────────────────────────┘

11. Child: Cleanup and Exit
    ──────────────────────────────────────────────────────────
    buffer.close()
        ↓
        File: _memory.pyx:135-161
        ──────────────────────────────────────────────────────

        # Note: Does NOT free memory!
        # Buffer is still owned by parent process
        # Just releases child's reference

        self._mr._deallocate(ptr, size, stream)
            ↓
            # For IPC buffers, this is typically a no-op
            # or reference count decrement

    # Child process exits with exitcode=0

┌─────────────────────────────────────────────────────────────┐
│ PARENT PROCESS: Verify Modification                         │
└─────────────────────────────────────────────────────────────┘

12. Parent: Wait for Child
    ──────────────────────────────────────────────────────────
    process.join(timeout=20)
    assert process.exitcode == 0  # Child succeeded

13. Parent: Verify Modified Buffer
    ──────────────────────────────────────────────────────────
    helper.verify_buffer(flipped=True)
        ↓
        # Copy from device to unified memory
        scratch_buffer.copy_from(buffer, stream=stream)
            ↓
            cuMemcpyAsync(scratch_ptr, buffer_ptr, 64, stream)
                ↓
                ┌────────────────────────────────────────┐
                │ CUDA Driver API Call                   │
                │ cuMemcpyAsync(scratch, 0x7f8a6000000,  │
                │   64, stream)                          │
                │ Copies: [255, 254, 253, ..., 192]      │
                │ Returns: CUDA_SUCCESS                  │
                └────────────────────────────────────────┘

        device.sync()

        # Verify on CPU
        ptr = ctypes.cast(scratch_buffer.handle, ctypes.POINTER(ctypes.c_byte))
        for i in range(64):
            assert ptr[i] == (255 - i)  # ✓ Child's pattern!

    Result: Parent sees child's modifications!

14. Parent: Cleanup
    ──────────────────────────────────────────────────────────
    buffer.close()
        ↓
        cuMemFreeAsync(0x7f8a6000000, stream)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuMemFreeAsync(0x7f8a6000000, stream)  │
            │ Frees memory back to pool              │
            │ Returns: CUDA_SUCCESS                  │
            └────────────────────────────────────────┘
```

---

## Test Case 2: Multiple Processes

### Concept

This test shares **two buffers** with **two child processes**:
- Child 1 fills buffer1
- Child 2 fills buffer2
- Parent verifies both modifications

### Key Difference from Test 1

```python
# Allocate TWO buffers
buffer1 = mr.allocate(NBYTES)
buffer2 = mr.allocate(NBYTES)

# Share BOTH with BOTH children
q1.put(buffer1)  # Child 1 gets buffer1
q2.put(buffer1)  # Child 2 gets buffer1
q1.put(buffer2)  # Child 1 gets buffer2
q2.put(buffer2)  # Child 2 gets buffer2
```

### Data Flow

```
Parent Process                 Child 1              Child 2
┌────────────┐                ┌────────┐          ┌────────┐
│            │                │        │          │        │
│ Allocate   │                │        │          │        │
│ buffer1    │────────────────► Import │          │        │
│            │                │ buffer1│          │        │
│            │                │        │          │        │
│            │────────────────┼────────┼──────────► Import │
│            │                │        │          │ buffer1│
│            │                │        │          │        │
│ Allocate   │                │        │          │        │
│ buffer2    │────────────────► Import │          │        │
│            │                │ buffer2│          │        │
│            │                │        │          │        │
│            │────────────────┼────────┼──────────► Import │
│            │                │        │          │ buffer2│
│            │                │        │          │        │
│            │                │  Fill  │          │        │
│            │                │ buffer1│          │        │
│            │                │        │          │  Fill  │
│            │                │        │          │ buffer2│
│            │◄────────────────────────┴──────────┴────────┤
│            │     Both processes complete                 │
│            │                                             │
│  Verify    │                                             │
│  buffer1   │  ← modified by Child 1                      │
│  buffer2   │  ← modified by Child 2                      │
└────────────┘
```

### Critical IPC Feature

**Same descriptor can be imported by MULTIPLE processes!**

```python
# buffer1's IPC descriptor is sent to BOTH queues
descriptor1 = buffer1.get_ipc_descriptor()
q1.put(descriptor1)  # Child 1 imports it
q2.put(descriptor1)  # Child 2 imports it (SAME memory)

# Both children can access the same physical memory
# Need synchronization to avoid race conditions!
```

---

## Test Case 3: Shared Allocation Handle

### Concept

Instead of passing the entire `DeviceMemoryResource`, pass just the **allocation handle**, then reconstruct the memory resource in child processes.

### Why This Matters

**Memory Resource Serialization:**
```python
# Option 1: Pass full MemoryResource (automatic in Test 1 & 2)
queue.put(buffer)  # Serializes mr along with buffer

# Option 2: Pass allocation handle explicitly
alloc_handle = mr.get_allocation_handle()
queue.put(alloc_handle)  # Just the handle, not full mr

# Child reconstructs:
mr = DeviceMemoryResource.from_allocation_handle(device, alloc_handle)
```

### Call Trace: Allocation Handle Export/Import

```
┌─────────────────────────────────────────────────────────────┐
│ PARENT: Get Allocation Handle                               │
└─────────────────────────────────────────────────────────────┘

alloc_handle = mr.get_allocation_handle()
    ↓
    File: _memory.pyx (DeviceMemoryResource)
    ──────────────────────────────────────────────────────────

    def get_allocation_handle(self) -> IPCAllocationHandle:
        # Export the memory pool handle for IPC
        cuMemPoolExportToShareableHandle(&handle, self._mempool_handle,
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuMemPoolExportToShareableHandle(      │
            │   &handle, pool,                       │
            │   CU_MEM_HANDLE_TYPE_POSIX_FD, 0)      │
            │ → handle = file descriptor (int)       │
            │ Exports pool as POSIX FD               │
            │ Returns: CUDA_SUCCESS                  │
            └────────────────────────────────────────┘

        return IPCAllocationHandle(handle, device_id)

Result: alloc_handle is a lightweight, serializable handle

┌─────────────────────────────────────────────────────────────┐
│ CHILD: Reconstruct Memory Resource                          │
└─────────────────────────────────────────────────────────────┘

mr = DeviceMemoryResource.from_allocation_handle(device, alloc_handle)
    ↓
    File: _memory.pyx (DeviceMemoryResource)
    ──────────────────────────────────────────────────────────

    @classmethod
    def from_allocation_handle(cls, device, handle):
        device.set_current()

        # Import pool from handle
        cuMemPoolImportFromShareableHandle(&pool, handle.fd,
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuMemPoolImportFromShareableHandle(    │
            │   &pool, fd, CU_MEM_HANDLE_TYPE_-      │
            │   POSIX_FD, 0)                         │
            │ → pool = same pool handle as parent!   │
            │ Returns: CUDA_SUCCESS                  │
            └────────────────────────────────────────┘

        # Create memory resource with imported pool
        mr = cls.__new__(cls)
        mr._mempool_handle = pool
        mr._is_ipc_enabled = True
        return mr

Result: Child has equivalent memory resource pointing to same pool
```

### Complete Flow

```
Parent                           Child 1                    Child 2
──────────────────────────────────────────────────────────────────

1. Get allocation handle
   alloc_handle = mr.get_allocation_handle()

2. Send handle to children
   ├─► q1.put(alloc_handle)  ─►  Receive handle
   └─► q2.put(alloc_handle)  ─────────────────►  Receive handle

3. Allocate buffers
   buffer1 = mr.allocate(64)
   buffer2 = mr.allocate(64)

4. Send buffer descriptors
   ├─► q1.put(buffer1.get_ipc_descriptor())
   │                              Reconstruct mr:
   │                              mr = from_allocation_handle(...)
   │                                  ↓
   │                              Import buffer1:
   │                              buf1 = from_ipc_descriptor(mr, desc)
   │
   └─► q2.put(buffer2.get_ipc_descriptor())
                                            Reconstruct mr:
                                            mr = from_allocation_handle(...)
                                                ↓
                                            Import buffer2:
                                            buf2 = from_ipc_descriptor(mr, desc)

5. Children work on buffers
                                  Fill buffer1 ────────► Fill buffer2

6. Verify results
   verify(buffer1)  ◄── modified
   verify(buffer2)  ◄────────────────────────── modified
```

---

## Complete Call Graphs

### IPC Export Call Graph

```
buffer.get_ipc_descriptor()
    │
    ├─ Check: is_ipc_enabled
    │
    ├─ cuMemPoolExportPointer(&data, ptr)
    │   │
    │   └─► CUDA Driver creates export descriptor:
    │       - Pool handle reference
    │       - Pointer offset in pool
    │       - Access permissions
    │
    ├─ Serialize descriptor to bytes
    │
    └─ Return IPCBufferDescriptor(bytes, size)
```

### IPC Import Call Graph

```
Buffer.from_ipc_descriptor(mr, descriptor)
    │
    ├─ Check: mr.is_ipc_enabled
    │
    ├─ Deserialize descriptor bytes
    │
    ├─ cuMemPoolImportPointer(&ptr, pool, &data)
    │   │
    │   └─► CUDA Driver maps to same physical memory:
    │       - Validates pool access
    │       - Returns device pointer to shared memory
    │       - No data copying!
    │
    └─ Return Buffer(ptr, size, mr, stream)
```

### Memory Pool IPC Setup

```
DeviceMemoryResource(device, options)
    │
    ├─ options.ipc_enabled = True
    │
    ├─ Setup pool properties:
    │   pool_props.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    │
    ├─ cuMemPoolCreate(&pool, &props)
    │   │
    │   └─► CUDA Driver creates IPC-capable pool:
    │       - Uses POSIX file descriptors
    │       - Enables cross-process sharing
    │       - Maintains reference counting
    │
    └─ Store: self._is_ipc_enabled = True
```

---

## Memory Flow Diagrams

### Single Process (Normal)

```
Process A
┌─────────────────────────────────┐
│                                 │
│  ┌──────────────────────────┐  │
│  │  GPU Memory Pool         │  │
│  │                          │  │
│  │  ┌────────┐  ┌────────┐ │  │
│  │  │Buffer 1│  │Buffer 2│ │  │
│  │  └───▲────┘  └───▲────┘ │  │
│  └──────┼───────────┼───────┘  │
│         │           │          │
│    ┌────┴───────────┴─────┐   │
│    │ Only Process A can   │   │
│    │ access these buffers │   │
│    └──────────────────────┘   │
└─────────────────────────────────┘
```

### IPC Sharing (Multi-Process)

```
Process A (Parent)              Process B (Child)
┌─────────────────────┐        ┌─────────────────────┐
│                     │        │                     │
│  ┌───────────┐      │        │      ┌───────────┐ │
│  │ Buffer    │──────┼────────┼──────│ Buffer    │ │
│  │ (handle)  │      │   IPC  │      │ (handle)  │ │
│  └─────┬─────┘      │        │      └─────┬─────┘ │
│        │            │        │            │       │
└────────┼────────────┘        └────────────┼───────┘
         │                                  │
         │    GPU Physical Memory           │
         │    ┌────────────────────┐        │
         └────►  0x7f8a6000000     ◄────────┘
              │  [Shared Data]     │
              └────────────────────┘
                  SAME MEMORY!
```

### Multiple Processes, Multiple Buffers

```
Parent                  Child 1             Child 2
┌──────┐               ┌──────┐            ┌──────┐
│Buffer│───────────────│Buffer│            │      │
│  1   │──────────┐    │  1   │            │      │
└──┬───┘          │    └──┬───┘            │      │
   │              │       │                │      │
   │              └───────┼────────────────│Buffer│
   │                      │                │  1   │
   │                      │                └──┬───┘
   │                      │                   │
   │          ┌───────────┴───────────────────┘
   │          │
   │     GPU Memory
   │     ┌─────────────┐
   └─────► Buffer 1    │ ← All 3 processes access
         └─────────────┘

┌──────┐               ┌──────┐            ┌──────┐
│Buffer│───────────────│Buffer│            │      │
│  2   │──────────┐    │  2   │            │      │
└──┬───┘          │    └──┬───┘            │      │
   │              │       │                │      │
   │              └───────┼────────────────│Buffer│
   │                      │                │  2   │
   │                      │                └──┬───┘
   │                      │                   │
   │          ┌───────────┴───────────────────┘
   │          │
   │     GPU Memory
   │     ┌─────────────┐
   └─────► Buffer 2    │ ← All 3 processes access
         └─────────────┘
```

---

## Key Takeaways

### IPC Benefits

1. **Zero-Copy Sharing:** No data duplication, just pointer sharing
2. **High Performance:** Direct GPU memory access from all processes
3. **Memory Efficiency:** Single allocation shared by many processes
4. **Flexible Patterns:** Supports various multi-process workflows

### CUDA IPC Requirements

1. **IPC-Enabled Pool:** Must create with `ipc_enabled=True`
2. **Same GPU:** All processes must access same physical device
3. **Platform Support:** Requires POSIX file descriptors (Linux/Unix)
4. **Driver Version:** Modern CUDA driver with memory pool support

### API Call Summary

| Operation | CUDA Driver Call | Purpose |
|-----------|------------------|---------|
| Create IPC pool | `cuMemPoolCreate()` | Initialize shareable pool |
| Allocate from pool | `cuMemAllocFromPoolAsync()` | Get memory from IPC pool |
| Export buffer | `cuMemPoolExportPointer()` | Create IPC descriptor |
| Import buffer | `cuMemPoolImportPointer()` | Map to shared memory |
| Export pool handle | `cuMemPoolExportToShareableHandle()` | Share pool itself |
| Import pool handle | `cuMemPoolImportFromShareableHandle()` | Access shared pool |

### Usage Patterns

**Pattern 1: Direct Buffer Sharing**
```python
# Parent
buffer = mr.allocate(size)
queue.put(buffer)  # Auto-serializes with IPC

# Child
buffer = queue.get()  # Auto-deserializes via IPC
```

**Pattern 2: Descriptor Sharing**
```python
# Parent
descriptor = buffer.get_ipc_descriptor()
queue.put(descriptor)

# Child
buffer = Buffer.from_ipc_descriptor(mr, descriptor)
```

**Pattern 3: Pool Handle Sharing**
```python
# Parent
handle = mr.get_allocation_handle()
queue.put(handle)

# Child
mr = DeviceMemoryResource.from_allocation_handle(device, handle)
```

---

## Synchronization Considerations

### Race Conditions

IPC provides **no implicit synchronization**:

```python
# WRONG: Race condition!
# Parent
buffer.copy_from(source)  # Async copy
queue.put(buffer)         # Child might read before copy completes!

# RIGHT: Explicit synchronization
buffer.copy_from(source, stream=stream)
stream.sync()             # Wait for copy
queue.put(buffer)         # Now safe to share
```

### Stream Ordering

Use events for fine-grained sync:

```python
# Parent
buffer.copy_from(source, stream=parent_stream)
event = parent_stream.record()
queue.put((buffer, event))

# Child
buffer, event = queue.get()
child_stream.wait(event)  # Wait for parent's work
# Now safe to use buffer
```

---

**For more details on cuda_core architecture, see [ARCHITECTURE_cuda_core.md](./ARCHITECTURE_cuda_core.md)**
