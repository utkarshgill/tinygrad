# QCOM MockGPU

| File | Owns |
| --- | --- |
| `qcomdriver.py` | KGSL objects, address ownership, queued submissions and timestamps |
| `qcomgpu.py` | PM4 packets, hardware registers and compute launches |
| `emu.py` | Dispatches, explicit wave/batch geometry, register storage and control flow |
| `instructions.py` | Direct operand reads, arithmetic/conversions and memory effects |
| `ir3.py` | Binary IR3 to named instructions, registers and memory operands |
| `ir3_types.py` | Handwritten instruction, source, operand, and fixed-bit types |
| `ir3_constants.py` | Generated Mesa enums, literal tables, and register constants |
| `ir3_bitsets.py` | Generated shared instruction bitset descriptions |
| `ir3_raw.py` | Generated named instructions and category index |
| `generate.py` | Pinned Mesa XML to those tables; not part of runtime execution |

`Dispatch(shader, workgroup_count, local_size)` has an explicit constructor. `Shader` packages code, register layout, constants,
system-value locations and memory requirements. Constructing a dispatch only stores those inputs; execution prepares its buffers and decoded program.

The production QCOM compute queue, `submit`, and lowering rules are unchanged. Start a QCOM-only process with `HCQ_RUNTIME_DEV=CPU`: the normal CPU host runtime compiles the submission and calls the actual ioctl ABI. The mock replaces `libc.dll.ioctl` with one process-lifetime ctypes callback, handles QCOM descriptors, and forwards other descriptors to the saved native symbol. No instruction graph, request-buffer placement, or Python/CPU executor is patched. CPU is an explicit startup choice because the host runtime is global; this is not a claim that AMD/NV mock doorbells also work with native stores.

The callback and original symbol remain alive for cached/JIT callers. Native callback exceptions are retained by the affected fd and returned as `-1`/`EIO`; ordinary Python timestamp reads/waits raise `QCOMSubmissionError` with the original cause. Failed commands never receive artificial completion. This reports failures on the existing slow synchronization path, not on a signal already satisfied before a later fault, nor while native code is stuck at an earlier host fence. Cleanup ioctls remain available after failure.

The driver queues commands in `_gpu_command`, then the native callback or `_waittimestamp` drains them through:

```text
QCOMDriver._drain -> QCOMGPU.execute -> execute_packet -> _execute_compute
  -> Dispatch.execute -> DispatchedWorkgroup.execute_at / WorkgroupBatch.execute_batch -> IR3Program.execute
    -> execute_instruction -> read operands -> compute -> commit writes
```

`Dispatch` decodes its shader once through `IR3Program.from_binary -> decode_ir3` and pins the driver's mappings throughout execution; owners of borrowed host memory must keep its backing alive. Eligible workgroups execute in bounded NumPy batches with separate local-memory regions and private wave slots. Other programs retain sequential workgroup execution. The workgroup owns its reusable waves and local memory and resets launch state and clears local memory before reuse.

`RegisterLayout.wave_size` always describes hardware. Register allocation takes an explicit lane capacity; it never replaces the shader layout.
`WaveState` represents one hardware wave. `BatchState` represents complete workgroups using an immutable `BatchLayout` with their local dimensions,
capacity and local-memory stride. Both share `ExecutionState` for register storage and instruction control. Their private/local addressing and
independent-wave behavior are defined by their respective types, not fields patched onto a wave after construction.
`DispatchedWorkgroup.create` only builds hardware waves; `WorkgroupBatch.create` builds batch storage. A partial final batch changes the live
group count through `reset_batch`, without changing its capacity, register views or hardware layout.

`IR3Program` fetches instructions, commits the returned PC and stops at completion or a barrier. Every instruction goes through `execute_instruction`, including branches, predication and barriers. `WaveState` owns register storage, predicate masks and reconvergence state; construction and workgroup reuse share its `reset` routine. The executor does not build UOps, compile CPU functions, fuse regions or bind native calls. CPU buffers hold register bytes, but CPU kernels do not execute the shader's arithmetic. The CPU host submission runtime remains separate from instruction execution.

PM4 validation and execution share `PM4Packet` header decoding. KGSL allocation and user mapping share object registration; both free ioctls share object removal and range-cache invalidation. Private memory validates and returns its physical offset in one call. Different packet types, memory layouts and ioctl contracts retain their distinct semantics.

Registers retain packed half/full aliases. Floating-point operations round at source precision before destination conversion; multiply-add rounds the product separately. Moves snapshot all source values before committing destinations. Memory instructions check every active lane and snapshot reads before any write, while repeated instructions commit each repeat in order. Errors leave the PC at the failing instruction and preserve earlier completed effects.

Arithmetic and moves operate on NumPy arrays of active lanes, not per-lane Python calls. These arrays execute decoded IR3 operations;
they do not replace QCOM tensor kernels. Register reads and writes are batched, immutable instruction metadata is cached, and lane lists
are reused until execution masks change. Memory address ownership checks still run for every active access.
Repeat expansion is cached across waves, while register validation and repeated writes remain ordered at execution time.

Run the submission regressions with `python -m pytest test/mockgpu/qcom/test_ioctl.py test/qcom/test_qcomdriver.py -q -n12`.

Run one stock MNIST training step with `PYTHONPATH=. HCQ_RUNTIME_DEV=CPU DEV='MOCK+QCOM:IR3;CPU:CLANG' STEPS=1 python examples/beautiful_mnist.py`.

On 2026-09-11, `STEPS=1 BS=1 VIZ=0 HCQ_RUNTIME_DEV=CPU DEV=MOCK+QCOM:IR3 python -m examples.beautiful_mnist`
completed forward, backward and the optimizer update with exit code 0, loss 1.71 and a reported step time of 3m25s.
This is a batch-size-1 completion check, not a default-batch (512) performance result. Evaluation is not scheduled in the first step.

On 2026-09-12, workgroup batching, prebound operand views and batched memory access reduced a measured BS=1 step to 7.00 seconds.
All 21 saved model/optimizer arrays matched the serial executor bit-for-bit with seed 42, and 1470 tests passed.
A BS=512 step completed in 895.75 seconds before the final small optimizations, versus approximately 8 seconds for a compiled CPU run.
Default-batch performance remains unresolved; the BS=1 result is not evidence of native-kernel throughput.

Profiling the largest default-batch launch exposed an array-to-Python-list-to-array roundtrip in enabled-lane selection,
plus a Python loop over hardware-wave masks. Lane selection now stays in NumPy until the index list is needed, and independent-wave
checks reduce packed lane masks in batches. A paired run of the same 170 workgroups measured 13.29 seconds before and 4.81 seconds after,
with identical output bytes. This is a kernel-batch measurement, not a full-training-step timing.
The subsequent complete BS=512 step took 479.67 seconds (previously 895.75 seconds); all 21 saved state arrays, including loss,
matched the earlier run bit-for-bit. Launch 165 fell from 414.12 to 154.86 seconds. This remains far slower than the compiled CPU reference.

Verify generated tables with `python -m test.mockgpu.qcom.generate --check`.
