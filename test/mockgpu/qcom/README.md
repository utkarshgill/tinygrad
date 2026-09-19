# QCOM MockGPU

| File | Owns |
| --- | --- |
| `qcomdriver.py` | KGSL objects, address ownership, queued submissions and timestamps |
| `qcomgpu.py` | PM4 packets, hardware registers and compute launches |
| `emu.py` | Dispatches, explicit wave/batch geometry, register storage and control flow |
| `instructions.py` | Instruction preparation, wave-specific operand bindings and execution effects |
| `ir3.py` | Binary IR3 to Mesa bitsets, source-named fields and decoded register operands |
| `ir3_types.py` | Encoding-description types used by the generated tables and decoder |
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
    -> cached bound instruction -> read operands -> compute -> commit writes
```

`Dispatch` decodes its shader once through `IR3Program.from_binary -> decode_ir3` and pins the driver's mappings throughout execution; owners of borrowed host memory must keep its backing alive. Eligible workgroups execute in bounded NumPy batches with separate local-memory regions and private wave slots. Other programs retain sequential workgroup execution. The workgroup owns its reusable waves and local memory and resets launch state and clears local memory before reuse.

`RegisterLayout.wave_size` always describes hardware. Register allocation takes an explicit lane capacity; it never replaces the shader layout.
`WaveState` represents one hardware wave. `BatchState` represents complete workgroups using an immutable `BatchLayout` with their local dimensions,
capacity and local-memory stride. Both share `ExecutionState` for register storage. `WaveControl` owns one hardware wave's PC,
predicates and pending joins; a batch keeps one such state per wave, including partial waves at each workgroup boundary.
`DispatchedWorkgroup.create` only builds hardware waves; `WorkgroupBatch.create` builds batch storage. A partial final batch changes the live
group count through `reset_batch`, without changing its capacity, register views or hardware layout.

`IR3Program` prepares each encountered instruction once. Data instructions bind to register storage; control operations receive the wave's
control state explicitly. A batch reads predicate registers once per control instruction and applies the same operation to each selected wave.
`prepare_instruction` returns an `InstructionBinder`; `prepare_control` returns a `ControlOperation`. They have separate program caches.
The standalone `execute_instruction` entry point uses the same preparation and execution functions.

`IR3Program.execute` schedules single waves, separately allocated workgroup waves and array-backed batches through the same loop.
Runnable waves share an array operation only when they have the same PC and register storage. Data handlers receive the instruction address
explicitly; `BatchState` has no PC or execution loop. The executor advances straight-line runs locally and updates the participating waves at
control/join boundaries or faults. Branches and joins operate only on individual waves. The same scheduler coordinates workgroup barriers for
both storage layouts; unrelated workgroups do not wait for each other. There are no synthetic cross-wave joins.

All decoded instructions use `IR3Instruction`: the XML `bitset`, its read-only, copied `fields`, decoded `dsts`/`srcs`, and the original `word`.
The generated description supplies the category and layout. Execution reads `TYPE`, `OFF`, `SIZE`, `ROUND` and other fields directly;
there are no category subclasses or separately stored copies of these fields. `name` is printable spelling, not execution dispatch.
Synthetic execution tests may supply decoded operands/fields without a binary word; they do not test encoding correctness.

`InstructionDescription` says how to decode bits; `IR3Instruction` is the decoded result. A description's `SourceField` names one encoded
field such as `SRC1`. Its `alternatives` are `OperandEncoding` descriptions: different ways that one field can represent a register,
constant or immediate. The decoder selects one matching alternative and produces one `IR3Source`, not a list of alternative values.
These description types are our representation of Mesa's XML, not additional hardware components. XML names and opcode spellings stay unchanged.

Operand roles are interpreted once during decoding. A store's address may occupy the XML field `DST`, but is a read operand in `srcs`.
Loads put their register result in `dsts`. The executor derives access width from `TYPE` when binding, without a memory-operand container.
Repeat expansion retains the original word/fields and advances decoded register operands for each sequential repeat.

Recognized encodings whose operands are not decoded retain their identity, word and available fields with `operands_decoded=False`.
An instruction with correctly decoded empty operands is distinct from one whose operands are not implemented.
Unsupported operations and execution modes fail when reached; invalid or unsupported operand encodings can still fail during decoding.
This does not claim complete XML decoding or execution coverage. Move operand roles/order come from Mesa's encoder maps. Display notation still
identifies the supported move syntax and mnemonic variants, and provides memory-space notation; it is not an execution-semantics specification.

`WaveState` owns register storage, predicate masks and reconvergence state; construction and workgroup reuse share its `reset` routine. The executor does not build UOps, compile CPU functions, fuse regions or bind native calls. CPU buffers hold register bytes, but CPU kernels do not execute the shader's arithmetic. The CPU host submission runtime remains separate from instruction execution.

PM4 validation and execution share `PM4Packet` header decoding. KGSL allocation and user mapping share object registration; both free ioctls share object removal and range-cache invalidation. Private memory validates and returns its physical offset in one call. Different packet types, memory layouts and ioctl contracts retain their distinct semantics.

Registers retain packed half/full aliases. Floating-point operations round at source precision before destination conversion; multiply-add rounds the product separately. Moves snapshot all source values before committing destinations. Memory instructions check every active lane and snapshot reads before any write, while repeated instructions commit each repeat in order. Errors leave the PC at the failing instruction and preserve earlier completed effects.

Arithmetic and moves operate on NumPy arrays of active lanes, not per-lane Python calls. These arrays execute decoded IR3 operations;
they do not replace QCOM tensor kernels. `active_lanes()` returns both lane indices and the corresponding NumPy selector; readers and writers
receive that selector explicitly. The pair is cached until masks or live lane count change, with no hidden selector side effect.
`bind_source` always reads raw bits after width conversion and modifiers; ALU handlers explicitly interpret floating-point values.
Memory address ownership checks still run for every active access.
Repeat expansion and preparation are shared across waves. Each expanded instruction is bound and validated when first reached, so a failure in a later repeat preserves earlier completed writes. Dynamic memory addresses are checked on every execution.

Memory instructions bind their address and value register views once, along with component indices and data types for aligned and unaligned accesses. Execution selects the current lanes and access alignment, checks live addresses, and snapshots reads before writes.
`resolve_memory_addresses` handles GPU address spaces and validates accesses. `index_memory`, `load_memory`, and `store_memory` handle byte
transfers through pinned arrays or direct host access. Both paths share register read/write logic and preserve overlapping-store order.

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
plus a Python loop over hardware-wave masks. That implementation kept lane selection in NumPy and reduced independent-wave
checks over packed lane masks. A paired run of the same 170 workgroups measured 13.29 seconds before and 4.81 seconds after,
with identical output bytes. This is a kernel-batch measurement, not a full-training-step timing.
The subsequent complete BS=512 step took 479.67 seconds (previously 895.75 seconds); all 21 saved state arrays, including loss,
matched the earlier run bit-for-bit. Launch 165 fell from 414.12 to 154.86 seconds. This remains far slower than the compiled CPU reference.

Verify generated tables with `python -m test.mockgpu.qcom.generate --check`.
