# WALKTHROUGH: Virtual Memory Management with MMAP

> **Example:** [cuda_bindings/examples/0_Introduction/vectorAddMMAP_test.py](../../cuda_bindings/examples/0_Introduction/vectorAddMMAP_test.py)
> **Purpose:** Complete trace of CUDA Virtual Memory Management for multi-device memory mapping

---

## Overview

This walkthrough demonstrates **CUDA Virtual Memory Management**, one of the most advanced CUDA features. It shows:

- **Virtual address reservation** without physical backing
- **Multi-device memory striping** across GPUs
- **Fine-grained access control** per device
- **Manual memory mapping** with cuMemMap/cuMemUnmap
- **Zero-copy P2P access** without cuMemcpyPeer

**Key CUDA VM Features:**
- Reserve virtual address range (like mmap)
- Allocate physical memory separately
- Map physical to virtual explicitly
- Control which devices can access each mapping
- Enable P2P without explicit peer access calls

**Use Cases:**
- Large allocations striped across multiple GPUs
- Fine-grained memory placement control
- Oversubscription with demand paging
- Custom memory management schemes

---

## Table of Contents

1. [Virtual Memory Concepts](#virtual-memory-concepts)
2. [Complete Example Code](#complete-example-code)
3. [Phase 1: Initialization](#phase-1-initialization)
4. [Phase 2: Find Backing Devices](#phase-2-find-backing-devices)
5. [Phase 3: Multi-Device Allocation](#phase-3-multi-device-allocation)
6. [Phase 4: Kernel Execution](#phase-4-kernel-execution)
7. [Phase 5: Cleanup](#phase-5-cleanup)
8. [Complete Call Graph](#complete-call-graph)
9. [Memory Layout Diagrams](#memory-layout-diagrams)

---

## Virtual Memory Concepts

### Traditional Memory Allocation

```
cudaMalloc() or cuMemAlloc():
    ↓
┌─────────────────────────────────────┐
│  Virtual Address = Physical Address │
│  Allocated on single device         │
│  Fixed size at allocation           │
└─────────────────────────────────────┘
```

### CUDA Virtual Memory Management

```
1. Reserve Virtual Address Range
   cuMemAddressReserve(size, ...)
       ↓
   ┌──────────────────────────────────┐
   │ Virtual Address Range Reserved   │
   │ No physical memory yet!          │
   └──────────────────────────────────┘

2. Create Physical Memory
   cuMemCreate(size, properties, ...)
       ↓
   ┌──────────────────────────────────┐
   │ Physical Memory Handle           │
   │ Allocated on specific device     │
   │ Not yet accessible               │
   └──────────────────────────────────┘

3. Map Physical to Virtual
   cuMemMap(va_ptr, size, handle, ...)
       ↓
   ┌──────────────────────────────────┐
   │ Virtual → Physical mapping       │
   │ Still not accessible!            │
   └──────────────────────────────────┘

4. Set Access Permissions
   cuMemSetAccess(va_ptr, size, descriptors, ...)
       ↓
   ┌──────────────────────────────────┐
   │ Memory now accessible!           │
   │ Per-device read/write control    │
   └──────────────────────────────────┘
```

### Multi-Device Striping

This example stripes memory across multiple GPUs:

```
Virtual Address Space (Contiguous)
┌─────────────────────────────────────────────────────┐
│ 0x7f8a8000000                                       │
│                                                     │
│  Stripe 0  │  Stripe 1  │  Stripe 2  │  Stripe 3  │
│  (GPU 0)   │  (GPU 1)   │  (GPU 0)   │  (GPU 1)   │
│                                                     │
└─────────────────────────────────────────────────────┘
           Physical Memory (Distributed)
           ┌─────────┐         ┌─────────┐
           │  GPU 0  │         │  GPU 1  │
           ├─────────┤         ├─────────┤
           │ Stripe 0│         │ Stripe 1│
           │ Stripe 2│         │ Stripe 3│
           └─────────┘         └─────────┘
```

**Benefits:**
- Single contiguous VA range
- Physical memory distributed
- Load balanced across GPUs
- Automatic locality optimization

---

## Complete Example Code

[cuda_bindings/examples/0_Introduction/vectorAddMMAP_test.py](../../cuda_bindings/examples/0_Introduction/vectorAddMMAP_test.py)

The example performs vector addition using memory striped across multiple GPUs.

**Key Functions:**
- `simpleMallocMultiDeviceMmap()` - Allocate striped memory
- `simpleFreeMultiDeviceMmap()` - Free striped memory
- `getBackingDevices()` - Find P2P-capable devices

---

## Phase 1: Initialization

### Check Platform Support

```python
if platform.system() == "Darwin":
    print("vectorAddMMAP is not supported on Mac OSX")
    return
```

**Reason:** Virtual memory management requires specific driver features not available on all platforms.

### Initialize CUDA

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Initialize CUDA Driver                                   │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:214
──────────────────────────────────────────────────────────────
checkCudaErrors(cuda.cuInit(0))
    ↓
    cuda.bindings.driver.cuInit(0)
        ↓
        cydriver.cuInit(0)
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuInit(0)                              │
            │ → Initializes CUDA subsystem           │
            │ Returns: (CUDA_SUCCESS,)               │
            └────────────────────────────────────────┘

Result: CUDA initialized
```

### Get Device and Check VM Support

```
┌─────────────────────────────────────────────────────────────┐
│ 2. Check Virtual Address Management Support                 │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:216-228
──────────────────────────────────────────────────────────────
cuDevice = findCudaDeviceDRV()
    ↓
    # Helper function finds best device
    # Returns: CUdevice(0) for this example

attributeVal = checkCudaErrors(
    cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
        cuDevice
    )
)
    ↓
    cuda.bindings.driver.cuDeviceGetAttribute(attr, device)
        ↓
        cydriver.cuDeviceGetAttribute(attr, 0)
            ↓
            ┌────────────────────────────────────────────────────┐
            │ CUDA Driver API Call                               │
            │ cuDeviceGetAttribute(&val,                         │
            │   CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_-            │
            │   MANAGEMENT_SUPPORTED, 0)                         │
            │ → val = 1 (supported)                              │
            │ Returns: (CUDA_SUCCESS, 1)                         │
            └────────────────────────────────────────────────────┘

print(f"Device {cuDevice} VIRTUAL ADDRESS MANAGEMENT SUPPORTED = {attributeVal}")
# Output: Device 0 VIRTUAL ADDRESS MANAGEMENT SUPPORTED = 1

if not attributeVal:
    print("Device doesn't support VIRTUAL ADDRESS MANAGEMENT")
    return
```

**Critical:** VM management is required for this example. Modern GPUs (Volta+) support it.

---

## Phase 2: Find Backing Devices

### Collect P2P-Capable Devices

```
┌─────────────────────────────────────────────────────────────┐
│ 3. Find All Devices That Can Back Memory                    │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:234
──────────────────────────────────────────────────────────────
backingDevices = getBackingDevices(cuDevice)
    ↓
    File: vectorAddMMAP_test.py:38-63
    ──────────────────────────────────────────────────────────

    def getBackingDevices(cuDevice):
        # Get total device count
        num_devices = checkCudaErrors(cuda.cuDeviceGetCount())
            ↓
            ┌────────────────────────────────────────┐
            │ CUDA Driver API Call                   │
            │ cuDeviceGetCount(&count)               │
            │ → count = 2 (example: 2 GPUs)          │
            │ Returns: (CUDA_SUCCESS, 2)             │
            └────────────────────────────────────────┘

        backingDevices = [cuDevice]  # Start with mapping device

        for dev in range(num_devices):
            if int(dev) == int(cuDevice):
                continue  # Skip self

            # Check if devices can access each other
            capable = checkCudaErrors(cuda.cuDeviceCanAccessPeer(cuDevice, dev))
                ↓
                ┌────────────────────────────────────────┐
                │ CUDA Driver API Call                   │
                │ cuDeviceCanAccessPeer(&capable, 0, 1)  │
                │ → capable = 1 (can access)             │
                │ Returns: (CUDA_SUCCESS, 1)             │
                └────────────────────────────────────────┘

            if not capable:
                continue  # Skip if no P2P

            # Check VM support on peer device
            attributeVal = checkCudaErrors(
                cuda.cuDeviceGetAttribute(
                    cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
                    cuDevice
                )
            )
                ↓
                ┌────────────────────────────────────────┐
                │ CUDA Driver API Call                   │
                │ cuDeviceGetAttribute(&val,             │
                │   CU_DEVICE_ATTRIBUTE_VA_MGT, 1)       │
                │ → val = 1 (supported)                  │
                │ Returns: (CUDA_SUCCESS, 1)             │
                └────────────────────────────────────────┘

            if attributeVal == 0:
                continue  # Skip if no VM support

            backingDevices.append(cuda.CUdevice(dev))

        return backingDevices

Result: backingDevices = [CUdevice(0), CUdevice(1)]
# GPU 0 and GPU 1 can both back memory
```

**Why This Matters:**
- Memory can be striped across all backing devices
- Each device must support P2P with the mapping device
- Each device must support VM management

---

## Phase 3: Multi-Device Allocation

This is the core of the example - allocating memory striped across multiple devices.

### Allocation Overview

```
simpleMallocMultiDeviceMmap(size, backingDevices, mappingDevices)
    ↓
1. Calculate granularity requirements
2. Reserve virtual address range
3. Create physical memory on each backing device
4. Map each physical chunk to VA range
5. Set access permissions
```

### Step 3A: Calculate Granularity

```
┌─────────────────────────────────────────────────────────────┐
│ 4A. Determine Memory Granularity                            │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:66-99
──────────────────────────────────────────────────────────────
def simpleMallocMultiDeviceMmap(size, residentDevices, mappingDevices, align=0):
    min_granularity = 0

    # Setup properties
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE

    # Get granularity for each resident device
    for device in residentDevices:
        prop.location.id = device

        status, granularity = cuda.cuMemGetAllocationGranularity(
            prop,
            cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
        )
            ↓
            ┌────────────────────────────────────────────────────┐
            │ CUDA Driver API Call                               │
            │ cuMemGetAllocationGranularity(&granularity,        │
            │   &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)         │
            │                                                    │
            │ For GPU 0: granularity = 2 MB (example)            │
            │ For GPU 1: granularity = 2 MB (example)            │
            │ Returns: (CUDA_SUCCESS, 2097152)                   │
            └────────────────────────────────────────────────────┘

        if min_granularity < granularity:
            min_granularity = granularity  # Keep maximum

    # Also check mapping devices
    for device in mappingDevices:
        # ... same process ...

Result: min_granularity = 2097152 (2 MB)
```

**Granularity:** Minimum alignment required for VM operations. All allocations must be multiples of this size.

### Step 3B: Round Up Size and Calculate Stripe Size

```
┌─────────────────────────────────────────────────────────────┐
│ 4B. Calculate Stripe Size                                   │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:101-110
──────────────────────────────────────────────────────────────
# Round up size to (N * num_devices * granularity)
size = round_up(size, len(residentDevices) * min_granularity)
    # Original: 50000 * 4 bytes = 200,000 bytes
    # Devices: 2
    # Granularity: 2 MB = 2,097,152 bytes
    # Round to: 2 * 2,097,152 = 4,194,304 bytes

stripeSize = size / len(residentDevices)
    # 4,194,304 / 2 = 2,097,152 bytes per device

allocationSize = size  # For later free

Result:
- Total size: 4,194,304 bytes (4 MB)
- Stripe size: 2,097,152 bytes (2 MB) per GPU
- 2 stripes total (one per GPU)
```

### Step 3C: Reserve Virtual Address Range

```
┌─────────────────────────────────────────────────────────────┐
│ 4C. Reserve Virtual Address Space                           │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:111-115
──────────────────────────────────────────────────────────────
status, dptr = cuda.cuMemAddressReserve(size, align, cuda.CUdeviceptr(0), 0)
    ↓
    cuda.bindings.driver.cuMemAddressReserve(4194304, 0, 0, 0)
        ↓
        cydriver.cuMemAddressReserve(size, align, addr, flags)
            ↓
            ┌────────────────────────────────────────────────────┐
            │ CUDA Driver API Call                               │
            │ cuMemAddressReserve(&dptr,                         │
            │   size=4194304,                                    │
            │   alignment=0,                                     │
            │   addr=0 (let driver choose),                      │
            │   flags=0)                                         │
            │ → dptr = 0x7f8a8000000 (example VA)                │
            │ Reserves 4 MB virtual address range               │
            │ NO physical memory allocated yet!                 │
            │ Returns: (CUDA_SUCCESS, 0x7f8a8000000)             │
            └────────────────────────────────────────────────────┘

if status != CUDA_SUCCESS:
    simpleFreeMultiDeviceMmap(dptr, size)
    return status, None, None

Result: dptr = 0x7f8a8000000 (reserved VA range)
```

**Key Point:** This only reserves virtual addresses. No physical memory is allocated yet!

### Step 3D: Create and Map Physical Memory

```
┌─────────────────────────────────────────────────────────────┐
│ 4D. Create Physical Memory and Map to VA                    │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:117-147
──────────────────────────────────────────────────────────────
for idx in range(len(residentDevices)):  # idx = 0, 1
    # Set location for this stripe
    prop.location.id = residentDevices[idx]  # GPU 0, then GPU 1

    # Create physical memory on this device
    status, allocationHandle = cuda.cuMemCreate(stripeSize, prop, 0)
        ↓
        cuda.bindings.driver.cuMemCreate(2097152, prop, 0)
            ↓
            cydriver.cuMemCreate(size, &prop, flags)
                ↓
                ┌────────────────────────────────────────────────┐
                │ CUDA Driver API Call                           │
                │ cuMemCreate(&handle, 2097152, &prop, 0)        │
                │                                                │
                │ Iteration 0 (GPU 0):                           │
                │ → handle = 0xaabbccdd00000001                  │
                │ Allocates 2 MB physical memory on GPU 0       │
                │                                                │
                │ Iteration 1 (GPU 1):                           │
                │ → handle = 0xaabbccdd00000002                  │
                │ Allocates 2 MB physical memory on GPU 1       │
                │                                                │
                │ Returns: (CUDA_SUCCESS, handle)                │
                └────────────────────────────────────────────────┘

    if status != CUDA_SUCCESS:
        simpleFreeMultiDeviceMmap(dptr, size)
        return status, None, None

    # Map physical to virtual
    status, = cuda.cuMemMap(
        int(dptr) + (stripeSize * idx),  # VA offset
        stripeSize,                      # 2 MB
        0,                               # offset in physical
        allocationHandle,                # physical handle
        0                                # flags
    )
        ↓
        ┌────────────────────────────────────────────────────────┐
        │ CUDA Driver API Call                                   │
        │ cuMemMap(va_ptr, size, offset, handle, flags)          │
        │                                                        │
        │ Iteration 0 (GPU 0):                                   │
        │   va_ptr = 0x7f8a8000000 + 0 = 0x7f8a8000000          │
        │   Maps GPU 0's 2 MB to first half of VA range         │
        │                                                        │
        │ Iteration 1 (GPU 1):                                   │
        │   va_ptr = 0x7f8a8000000 + 2097152 = 0x7f8a8200000    │
        │   Maps GPU 1's 2 MB to second half of VA range        │
        │                                                        │
        │ Returns: (CUDA_SUCCESS,)                               │
        └────────────────────────────────────────────────────────┘

    # Release handle (memory stays mapped)
    status2, = cuda.cuMemRelease(allocationHandle)
        ↓
        ┌────────────────────────────────────────────────────────┐
        │ CUDA Driver API Call                                   │
        │ cuMemRelease(handle)                                   │
        │ → Releases handle reference                            │
        │ Memory stays mapped until cuMemUnmap                   │
        │ Returns: (CUDA_SUCCESS,)                               │
        └────────────────────────────────────────────────────────┘

    if status != CUDA_SUCCESS:
        simpleFreeMultiDeviceMmap(dptr, size)
        return status, None, None
```

**Memory State After Mapping:**

```
Virtual Address Space:
┌──────────────────────────────────────────────────┐
│ 0x7f8a8000000 - 0x7f8a81fffff (2 MB from GPU 0) │
│ 0x7f8a8200000 - 0x7f8a83fffff (2 MB from GPU 1) │
└──────────────────────────────────────────────────┘
         ↓ mapped to ↓
Physical Memory:
GPU 0: [2 MB allocation]
GPU 1: [2 MB allocation]

Status: Mapped but NOT YET ACCESSIBLE!
```

### Step 3E: Set Access Permissions

```
┌─────────────────────────────────────────────────────────────┐
│ 4E. Grant Access Permissions                                │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:149-165
──────────────────────────────────────────────────────────────
# Create access descriptors
accessDescriptors = [cuda.CUmemAccessDesc()] * len(mappingDevices)

for idx in range(len(mappingDevices)):
    # Specify which device
    accessDescriptors[idx].location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    accessDescriptors[idx].location.id = mappingDevices[idx]  # GPU 0

    # Specify permissions
    accessDescriptors[idx].flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

# Apply access permissions
status, = cuda.cuMemSetAccess(dptr, size, accessDescriptors, len(accessDescriptors))
    ↓
    cuda.bindings.driver.cuMemSetAccess(0x7f8a8000000, 4194304, descriptors, 1)
        ↓
        cydriver.cuMemSetAccess(ptr, size, descriptors, count)
            ↓
            ┌────────────────────────────────────────────────────┐
            │ CUDA Driver API Call                               │
            │ cuMemSetAccess(0x7f8a8000000, 4194304,             │
            │   descriptors, 1)                                  │
            │                                                    │
            │ Grants GPU 0:                                      │
            │   - Read access to entire 4 MB range               │
            │   - Write access to entire 4 MB range              │
            │   - Can access both its own stripe AND GPU 1's!    │
            │                                                    │
            │ This enables P2P access automatically!            │
            │ Returns: (CUDA_SUCCESS,)                           │
            └────────────────────────────────────────────────────┘

if status != CUDA_SUCCESS:
    simpleFreeMultiDeviceMmap(dptr, size)
    return status, None, None

return (status, dptr, allocationSize)
```

**Final Memory State:**

```
Virtual Address: 0x7f8a8000000 (4 MB)
    ↓
┌─────────────┬─────────────┐
│ GPU 0 Stripe│ GPU 1 Stripe│
│   (2 MB)    │   (2 MB)    │
└─────────────┴─────────────┘
    ↑             ↑
    │             │
GPU 0 can access BOTH stripes (P2P enabled)
```

---

## Phase 4: Kernel Execution

### Allocate Arrays

```
┌─────────────────────────────────────────────────────────────┐
│ 5. Allocate Three Striped Arrays                            │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:254-256
──────────────────────────────────────────────────────────────
d_A, allocationSize = checkCudaErrors(
    simpleMallocMultiDeviceMmap(size, backingDevices, mappingDevices)
)
    # Returns: (0x7f8a8000000, 4194304)

d_B, _ = checkCudaErrors(
    simpleMallocMultiDeviceMmap(size, backingDevices, mappingDevices)
)
    # Returns: (0x7f8ac000000, 4194304)

d_C, _ = checkCudaErrors(
    simpleMallocMultiDeviceMmap(size, backingDevices, mappingDevices)
)
    # Returns: (0x7f8b0000000, 4194304)

Result:
- d_A: 4 MB striped across GPU 0 and GPU 1
- d_B: 4 MB striped across GPU 0 and GPU 1
- d_C: 4 MB striped across GPU 0 and GPU 1
```

### Copy Data to Device

```
┌─────────────────────────────────────────────────────────────┐
│ 6. Copy Host Data to Striped Device Memory                  │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:259-260
──────────────────────────────────────────────────────────────
checkCudaErrors(cuda.cuMemcpyHtoD(d_A, h_A, size))
    ↓
    ┌────────────────────────────────────────────────────────┐
    │ CUDA Driver API Call                                   │
    │ cuMemcpyHtoD(0x7f8a8000000, h_A, 200000)               │
    │ → Copies from host to striped memory                   │
    │ Driver automatically handles:                          │
    │   - First 2 MB goes to GPU 0's stripe                  │
    │   - Next 2 MB goes to GPU 1's stripe                   │
    │   - Transparent to application!                        │
    │ Returns: (CUDA_SUCCESS,)                               │
    └────────────────────────────────────────────────────────┘

checkCudaErrors(cuda.cuMemcpyHtoD(d_B, h_B, size))
    # Same for array B
```

### Launch Kernel

```
┌─────────────────────────────────────────────────────────────┐
│ 7. Launch Vector Add Kernel                                 │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:262-283
──────────────────────────────────────────────────────────────
threadsPerBlock = 256
blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock

kernelArgs = ((d_A, d_B, d_C, N), (None, None, None, ctypes.c_int))

checkCudaErrors(
    cuda.cuLaunchKernel(
        _VecAdd_kernel,
        blocksPerGrid, 1, 1,
        threadsPerBlock, 1, 1,
        0,  # shared memory
        0,  # stream
        kernelArgs,
        0
    )
)
    ↓
    ┌────────────────────────────────────────────────────────┐
    │ CUDA Driver API Call                                   │
    │ cuLaunchKernel(_VecAdd_kernel,                         │
    │   grid=(196,1,1), block=(256,1,1),                     │
    │   shmem=0, stream=0, args=[d_A, d_B, d_C, N])          │
    │                                                        │
    │ Kernel accesses striped memory transparently:          │
    │ - Threads access via virtual addresses                 │
    │ - Hardware routes to correct physical memory           │
    │ - GPU 0 accesses both stripes via P2P                  │
    │ - No explicit peer access calls needed!                │
    │                                                        │
    │ Returns: (CUDA_SUCCESS,)                               │
    └────────────────────────────────────────────────────────┘
```

**Key Insight:** The kernel doesn't know memory is striped! It just uses the virtual addresses.

### Copy Results Back

```
┌─────────────────────────────────────────────────────────────┐
│ 8. Copy Results from Striped Memory to Host                 │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:287
──────────────────────────────────────────────────────────────
checkCudaErrors(cuda.cuMemcpyDtoH(h_C, d_C, size))
    ↓
    ┌────────────────────────────────────────────────────────┐
    │ CUDA Driver API Call                                   │
    │ cuMemcpyDtoH(h_C, 0x7f8b0000000, 200000)               │
    │ → Driver gathers data from both stripes:               │
    │   - GPU 0's 2 MB copied first                          │
    │   - GPU 1's 2 MB copied second                         │
    │   - Assembled into contiguous host buffer              │
    │ Returns: (CUDA_SUCCESS,)                               │
    └────────────────────────────────────────────────────────┘
```

---

## Phase 5: Cleanup

### Free Striped Memory

```
┌─────────────────────────────────────────────────────────────┐
│ 9. Free Multi-Device Memory                                 │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:295-297
──────────────────────────────────────────────────────────────
checkCudaErrors(simpleFreeMultiDeviceMmap(d_A, allocationSize))
checkCudaErrors(simpleFreeMultiDeviceMmap(d_B, allocationSize))
checkCudaErrors(simpleFreeMultiDeviceMmap(d_C, allocationSize))
    ↓
    File: vectorAddMMAP_test.py:170-188
    ──────────────────────────────────────────────────────────

    def simpleFreeMultiDeviceMmap(dptr, size):
        # Step 1: Unmap virtual memory
        status = cuda.cuMemUnmap(dptr, size)
            ↓
            ┌────────────────────────────────────────────────┐
            │ CUDA Driver API Call                           │
            │ cuMemUnmap(0x7f8a8000000, 4194304)             │
            │ → Unmaps all physical memory from VA range     │
            │ → Since handles were released, physical memory │
            │   is also freed                                │
            │ Returns: (CUDA_SUCCESS,)                       │
            └────────────────────────────────────────────────┘

        if status[0] != CUDA_SUCCESS:
            return status

        # Step 2: Free virtual address range
        status = cuda.cuMemAddressFree(dptr, size)
            ↓
            ┌────────────────────────────────────────────────┐
            │ CUDA Driver API Call                           │
            │ cuMemAddressFree(0x7f8a8000000, 4194304)       │
            │ → Frees the virtual address range              │
            │ → VA range can be reused                       │
            │ Returns: (CUDA_SUCCESS,)                       │
            └────────────────────────────────────────────────┘

        return status
```

### Destroy Context

```
┌─────────────────────────────────────────────────────────────┐
│ 10. Cleanup Context                                         │
└─────────────────────────────────────────────────────────────┘

File: vectorAddMMAP_test.py:299
──────────────────────────────────────────────────────────────
checkCudaErrors(cuda.cuCtxDestroy(cuContext))
    ↓
    ┌────────────────────────────────────────────────────────┐
    │ CUDA Driver API Call                                   │
    │ cuCtxDestroy(context)                                  │
    │ → Destroys CUDA context                                │
    │ → Cleans up all associated resources                   │
    │ Returns: (CUDA_SUCCESS,)                               │
    └────────────────────────────────────────────────────────┘
```

---

## Complete Call Graph

### Memory Allocation Flow

```
simpleMallocMultiDeviceMmap()
    │
    ├─► cuMemGetAllocationGranularity() × N devices
    │   └─► Determine alignment requirements
    │
    ├─► cuMemAddressReserve()
    │   └─► Reserve VA range (no physical memory)
    │
    ├─► For each stripe:
    │   ├─► cuMemCreate()
    │   │   └─► Allocate physical memory on device
    │   │
    │   ├─► cuMemMap()
    │   │   └─► Map physical to virtual
    │   │
    │   └─► cuMemRelease()
    │       └─► Release handle (memory stays mapped)
    │
    └─► cuMemSetAccess()
        └─► Grant access permissions to mapping devices
```

### Deallocation Flow

```
simpleFreeMultiDeviceMmap()
    │
    ├─► cuMemUnmap()
    │   └─► Unmap and free physical memory
    │
    └─► cuMemAddressFree()
        └─► Free virtual address range
```

---

## Memory Layout Diagrams

### Single-Device (Traditional)

```
cuMemAlloc(4 MB):
┌────────────────────────────────┐
│     4 MB on GPU 0              │
│     All in one place           │
└────────────────────────────────┘
```

### Multi-Device Striped (This Example)

```
simpleMallocMultiDeviceMmap(4 MB, [GPU0, GPU1]):

Virtual Address Space (Contiguous):
0x7f8a8000000 ┌─────────────────────────────────────┐
              │                                     │
              │  Stripe 0: 2 MB                     │ Maps to GPU 0
              │  (0x7f8a8000000 - 0x7f8a81fffff)    │
              │                                     │
0x7f8a8200000 ├─────────────────────────────────────┤
              │                                     │
              │  Stripe 1: 2 MB                     │ Maps to GPU 1
              │  (0x7f8a8200000 - 0x7f8a83fffff)    │
              │                                     │
0x7f8a8400000 └─────────────────────────────────────┘

Physical Memory (Distributed):
GPU 0: [■■■■■■■■ 2 MB ■■■■■■■■]
GPU 1: [■■■■■■■■ 2 MB ■■■■■■■■]

Access Pattern:
- Kernel accesses address 0x7f8a8000000 → Routes to GPU 0
- Kernel accesses address 0x7f8a8200000 → Routes to GPU 1
- All transparent to kernel code!
```

### With 4 Devices

```
simpleMallocMultiDeviceMmap(8 MB, [GPU0, GPU1, GPU2, GPU3]):

Virtual: ┌─────┬─────┬─────┬─────┐
         │ 2MB │ 2MB │ 2MB │ 2MB │
         └──┬──┴──┬──┴──┬──┴──┬──┘
            │     │     │     │
Physical:   ▼     ▼     ▼     ▼
         GPU0  GPU1  GPU2  GPU3
         [2MB] [2MB] [2MB] [2MB]
```

---

## Key Takeaways

### Virtual Memory Management Advantages

1. **Flexible Placement:**
   - Physical memory can be on different devices
   - Virtual address space is contiguous
   - Application sees unified memory

2. **Fine-Grained Control:**
   - Per-device access permissions
   - Can create read-only mappings
   - Can remap without reallocating

3. **P2P Without cuMemcpyPeer:**
   - Access via virtual addresses
   - No explicit peer copies needed
   - Hardware routes automatically

4. **Load Balancing:**
   - Stripe across multiple GPUs
   - Distribute memory pressure
   - Maximize aggregate bandwidth

### CUDA API Summary

| Operation | API Call | Purpose |
|-----------|----------|---------|
| Get granularity | `cuMemGetAllocationGranularity()` | Query alignment requirements |
| Reserve VA | `cuMemAddressReserve()` | Reserve virtual address range |
| Create physical | `cuMemCreate()` | Allocate physical memory |
| Map | `cuMemMap()` | Map physical to virtual |
| Set access | `cuMemSetAccess()` | Grant access permissions |
| Release handle | `cuMemRelease()` | Release allocation handle |
| Unmap | `cuMemUnmap()` | Unmap and free physical |
| Free VA | `cuMemAddressFree()` | Free virtual address range |

### Performance Considerations

**Pros:**
- Aggregate bandwidth across GPUs
- No copy overhead for P2P
- Automatic load distribution

**Cons:**
- Complexity in setup
- Must respect granularity
- Not all platforms support it

### Comparison with Standard Allocation

| Feature | cuMemAlloc | VM Management |
|---------|------------|---------------|
| **Setup** | Simple | Complex |
| **Flexibility** | Limited | High |
| **P2P** | Explicit copies | Transparent |
| **Multi-device** | Manual | Automatic striping |
| **Granularity** | Any size | Must align |
| **Platform** | All | Modern only |

---

**For architecture details, see [ARCHITECTURE_cuda_bindings.md](./ARCHITECTURE_cuda_bindings.md)**
**For simpler examples, see vectorAddDrv_test.py**
**For P2P access, see [WALKTHROUGH_simpleP2P.md](./WALKTHROUGH_simpleP2P.md)**
