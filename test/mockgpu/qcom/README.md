# QCOM MockGPU

| File | Owns |
| --- | --- |
| `qcomdriver.py` | KGSL objects, address ownership, queued submissions and timestamps |
| `qcomgpu.py` | PM4 packets, hardware registers and compute launches |
| `emu.py` | Dispatches, explicit wave/batch geometry, register storage and control flow |
| `instructions.py` | Data-instruction semantics as UOps, cached native runners and memory ownership checks |
| `ir3.py` | Binary IR3 to Mesa bitsets, source-named fields and decoded register operands |
| `ir3_types.py` | Encoding-description types used by the generated tables and decoder |
| `ir3_constants.py` | Generated Mesa enums, literal tables, and register constants |
| `ir3_bitsets.py` | Generated shared instruction bitset descriptions |
| `ir3_raw.py` | Generated named instructions and category index |
| `generate.py` | Pinned Mesa XML to those tables; not part of runtime execution |
| `generate_a6xx.py` / `a6xx_constants.py` | Generate / store the command-register and state-size constants absent from Tinygrad's Mesa bindings |

`Dispatch(program, layout, workgroup_count, local_size)` holds immutable launch inputs, including constants, system-value locations and
memory requirements. `IR3Program` owns reusable decoded instructions and runners; `WorkgroupBatch` owns the execution buffers.

The mock does not replace the production QCOM compute queue, `submit`, or lowering rules at runtime. Start a QCOM-only process with `HCQ_RUNTIME_DEV=PYTHON` (interpreted host submission) or `HCQ_RUNTIME_DEV=CPU` (compiled host submission). Both call the actual ioctl ABI through upstream HCQ's native-call support. The mock replaces `libc.dll.ioctl` with one process-lifetime ctypes callback, handles QCOM descriptors, and forwards other descriptors to the saved native symbol. No instruction graph, request-buffer placement, or Python/CPU executor is patched. The host runtime is a global startup choice; neither choice replaces IR3 emulation or establishes support for AMD/NV mock doorbells.

The module keeps the callback alive and saves the original symbol for non-QCOM descriptors. Opening the mock installs the callback before
HCQ submission programs link. Call graphs name `ioctl`; CPU programs resolve it at link time and Python resolves it at execution time.
Previously linked native calls are not retargeted. Native callback exceptions are retained by the affected fd and returned as `-1`/`EIO`; ordinary Python calls raise `QCOMSubmissionError` with the original cause. `KGSLFileDesc.ioctl` owns the admission policy for both paths: a failed descriptor admits only the two implemented free ioctls; close also remains available. This is the mock's fail-stop policy, not a model of KGSL fault recovery. Failed commands never receive artificial completion. Synchronization reports failures on the existing slow timestamp path, not on a signal already satisfied before a later fault, nor while native code is stuck at an earlier host fence.

`KGSLFileDesc.ioctl` validates the full request before viewing its argument memory through the generated KGSL struct type.
The dispatch table pairs each generated ioctl with its handler; handlers receive that typed, in-place view and perform the operation.

Each `KGSLDrawContext` owns a `drawqueue` FIFO, following Qualcomm's
[`adreno_context.drawqueue`](https://android.googlesource.com/kernel/msm/+/c5f80a76a167e5d81f8f8fa2cf06d24f01e6773f/drivers/gpu/msm/adreno_drawctxt.h).
`_gpu_command` appends to that context's queue; queued submissions do not duplicate the owning context ID.
`KGSLDrawContext.execute` runs in order until empty or blocked, retaining the blocked submission's PM4 word offset. Completed commands advance
the context's retired timestamp; a fault invalidates that context and clears only its queue. `_drain` holds the mapping lock, revisits
contexts while any progress is made, and records errors against their owner fd. It scans contexts in creation order: this functional mock
does not model KGSL's priority scheduling or physical ringbuffer preemption, and does not promise global arrival order across contexts.
`CP_WAIT_REG_MEM` remains a GPU packet wait in `QCOMGPU`, separate from the unsupported KGSL ioctl sync-object lists.
`decode_pm4` starts at that word offset and validates one packet at a time; execution stops decoding at a blocked wait.
There is no whole-buffer packet list or packet-number cursor. A malformed later packet faults when reached, preserving earlier effects;
this is the mock's sequential execution policy, not a model of hardware prefetch or fault timing.

Each queued command-buffer read revalidates its owner's current mapping under the driver lock, including after a packet wait.
Removing that mapping makes resumed work fault before reading its bytes; the mock does not implement deferred frees.
Closing a descriptor cancels its queued work and removes its contexts, mapping registrations and saved errors without unmapping host storage.
Owners of borrowed memory remain responsible for its backing lifetime. An outstanding timestamp wait rechecks its context and stops on closure.
Closed descriptors reject further ioctl/mmap calls; a native callback finishing after close cannot recreate the removed error state.

The native callback or `_waittimestamp` drains queued commands through:

```text
QCOMDriver._drain -> KGSLDrawContext.execute -> QCOMGPU.execute -> execute_packet -> _execute_compute
  -> Dispatch.execute -> IR3Program.execute
    -> execute_control (wave state) or cached data-instruction runner (CPU buffers)
```

`QCOMGPU` obtains a cached program through `IR3Program.from_binary -> decode_ir3` and passes it directly to `Dispatch`.
The driver pins its mappings throughout execution; owners of borrowed host memory must keep its backing alive.
For each batch, dispatch calls `WorkgroupBatch.initialize` to load
launch IDs and reset wave control and local memory, then calls `IR3Program.execute`. The batch does not execute programs.
Sequential workgroups use the same path with capacity one; the last partial batch needs no separate execution branch.

`RegisterLayout.wave_size` always describes hardware. Register allocation takes an explicit lane capacity; it never replaces the shader layout.
`RegisterLayout.location` resolves the storage bank, cell and optional packed-half shift for both host views and compiled instructions.
`r48-r55` use one shared value per hardware wave, not per lane. Their half/full aliases stay in the shared bank even with merged registers disabled,
following Mesa 25.2.7's `ir3.h` (`SHARED_REG_START`, `SHARED_REG_SIZE`, `ir3_reg_file_offset`). `register_view` exposes the bank's actual scope;
scalar register access maps a fiber to its containing wave. Batch indexing restarts hardware waves at each workgroup boundary.
`RegisterLayout.wave_index` defines that mapping for both host register access and compiled instructions; private-memory addressing uses it too.
`mov` to a shared register selects the first enabled fiber in each wave, as in Mesa's `ir3_lower_subgroups.c:OPC_READ_FIRST_MACRO`.
The executor derives that selection from the current active/predication masks only when a shared write needs it. Shared writes by other operations
are explicitly unsupported; they do not silently become per-lane writes. Launch workgroup IDs initialize shared storage once per wave.
The instruction operand array holds those resolved cells and shifts in order, without labels or a second register-packing calculation.
`WorkgroupBatch` allocates registers, local memory and executor scratch directly from a `Dispatch` and a host batch capacity.
It fills its constant bank once from the launch snapshot, then exposes a read-only view. Workgroups within one execution reuse that bank;
separate executions allocate separate banks. There is no separate batch configuration. `WaveControl` owns one hardware wave's PC, predicates and pending joins;
execution keeps one such control record per wave, including partial waves at each workgroup boundary.
A partial final batch changes the live group count through `reset_batch`, without changing its capacity, register views or hardware layout.
The executor reads only `WorkgroupBatch.enabled_bits`, the combined active/predication masks of the currently runnable waves.
Execution storage has no additional active or predication masks. Predicate-register reads remain independent of this executor selection.

Batch capacity is a host execution choice, not a hardware wave size. The hardware inputs come from Mesa's pinned
[`a6xx.xml`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/2ddb67c160f9c6e641b3848603b77a8945bea8da/src/freedreno/registers/adreno/a6xx.xml):
`THREADSIZE` selects wave width, `SHARED_SIZE` sets local-memory size, and `a6xx_sp_xs_pvt_mem_size` describes private-memory addressing
by fiber and wave slot. Each workgroup retains its own local-memory region and barrier scope; each wave retains its own PC and masks.

`IR3Program` prepares each encountered data-instruction repeat once per register layout. Its CPU code and operands are reused across dispatches;
each call receives the current batch through a fixed buffer interface. `emu.execute_control` acts directly on the selected waves,
reading predicate registers once per batch. Only native data instructions need prepared runners; control has no closure factory or cache.
Data runners take only the batch. `IR3Program.execute` runs repeats in order, advances the PC once on success, and annotates data failures
with the opcode and PC without replacing the exception or its cause. On failure the PC stays at that instruction.
Single-instruction tests execute a short `IR3Program`; there is no separate runtime instruction executor.

`IR3Program.execute` owns the entire instruction loop: select runnable waves by PC, execute control or data instructions, update PCs,
and release barriers within each `batch.workgroups` entry. Unrelated workgroups do not wait for each other. Waves at the same PC share
a native data-instruction call through each straight-line run. Single-wave tests use this same loop with a one-workgroup batch.
Data handlers read local memory from the batch. Only waves have PCs.

All decoded instructions use `IR3Instruction`: the XML `bitset`, its read-only, copied `fields`, decoded `dsts`/`srcs`, and the original `word`.
The generated description supplies the category and layout. Execution reads `TYPE`, `OFF`, `SIZE`, `ROUND` and other fields directly;
there are no category subclasses or separately stored copies of these fields. `name` is printable spelling, not execution dispatch.
Synthetic execution tests may supply decoded operands/fields without a binary word; they do not test encoding correctness.

`InstructionDescription` says how to decode bits; `IR3Instruction` is the decoded result. A description's `SourceField` names one encoded
field such as `SRC1`. Its `alternatives` are `OperandEncoding` descriptions: different ways that one field can represent a register,
constant or immediate. The decoder selects one matching alternative and produces one `IR3Source`, not a list of alternative values.
These description types are our representation of Mesa's XML, not additional hardware components. XML names and opcode spellings stay unchanged.
The generator resolves fixed bits and assertions into `mask`/`match` integers and validates them before emitting the tables.
Runtime descriptions are plain records; they do not reconstruct bit patterns during initialization.

Operand roles are interpreted once during decoding. A store's address may occupy the XML field `DST`, but is a read operand in `srcs`.
Loads put their register result in `dsts`. The executor derives access width from `TYPE` during preparation, without a memory-operand container.
Repeated execution keeps the decoded word, fields and operands intact. Preparation applies the repeat index to destinations and repeat-enabled sources.

Recognized encodings whose operands are not decoded retain their identity, word and available fields with `operands_decoded=False`.
An instruction with correctly decoded empty operands is distinct from one whose operands are not implemented.
Unsupported operations and execution modes fail when reached; invalid or unsupported operand encodings can still fail during decoding.
This does not claim complete XML decoding or execution coverage. Move operand roles/order come from Mesa's encoder maps. Display notation still
identifies supported move syntax and mnemonic variants. Branch operands use the XML's `COMPn`, `INVn` and `IMMED` fields directly. Memory spaces and load/store operand
roles are explicit opcode semantics in the decoder, not inferred from display punctuation or stored in generated encoding descriptions.

`add.u` with `EI` performs unsigned halving-add, preserving carry before the shift, as emitted for `nir_op_uhadd` in Mesa's pinned
[`ir3_compiler_nir.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/2ddb67c160f9c6e641b3848603b77a8945bea8da/src/freedreno/ir3/ir3_compiler_nir.c).
Other ALU `EI` uses are rejected. Programmed `WGOFFSETCONSTID`, `LINEARLOCALIDREGID`, and effective `THREADSIZE_SCALAR` modes are rejected at launch
until their execution semantics are implemented; they are not silently ignored.

Like AMD MockGPU, `_Ctx` expresses instruction register reads, arithmetic and writes as UOps. `_compile` uses
`to_program(sink, Device['CPU'].renderer)`, then `get_runtime('CPU', ...)`, with no private renderer or compiler variants.
[A6xx's unfused MAD](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-25.2.7/src/freedreno/ir3/ir3_compiler_nir.c#L728)
rounds the product to the opcode's source precision (`mad.f16` or `mad.f32`), stores its bits in existing per-lane scratch, then reloads before adding.
Volatile accesses preserve that rounding through CPU compilation. This adds a memory write/read, not an allocation, loop, or native call. Other instructions retain ordinary
scratch accesses. CPU:CLANG and CPU:LLVM are validated; other CPU renderers are not yet verified.
Special functions retain Tinygrad's ordinary CPU approximations. Their results are not bit-identical to the former private renderers,
and are not validated as bit-exact A630 special-function results.
`instructions.py` starts with instruction dispatch and the ALU, move and memory semantics, followed by address checks and CPU compilation support.
`_Ctx.compile` retains the compiled function and an instruction operand
snapshot; `_compile` translates the compiler's argument slots to names once, and `_run_native` selects the current batch's pointers by those names.
Native functions receive execution storage only, not a PC or program length; a function can perform one stage within an instruction.
There are no per-instruction/per-batch binding objects. `CPU_BUFFERS` declares buffer slots; unused buffers, including separate halves in
merged mode, are omitted from the compiled call. `CPU_SCALARS` declares counts and strides after those slots. The compiler's `ProgramInfo`
supplies their argument order once. The runner reads current values and uses the standard CPU program call. `WorkgroupBatch.buffers` owns
the named register and scratch buffers; `scratch` exposes typed views of executor temporaries. The batch allocates storage with concrete sizes
and dtypes, independently of the compiler's symbolic parameter declarations. Runners bind buffers by name and read the current scalar values.
Each runner retains its immutable operand snapshot.
Addresses, values and packed masks are executor scratch, not additional GPU memory spaces. Python retains wave scheduling, barriers, faults
and ownership checks. Instructions are not fused into whole shaders.
The `HCQ_RUNTIME_DEV` host submission choice remains independent of this CPU instruction execution.

`decode_pm4` walks packet boundaries and validates payload words; `_decode_pm4_header` owns header fields, parity and register-range checks. Execution receives the decoded type, target and payload in `PM4Packet`. KGSL allocation and user mapping share object registration; both free ioctls share object removal and range-cache invalidation. Private memory validates and returns its physical offset in one call. Different packet types, memory layouts and ioctl contracts retain their distinct semantics.

Registers retain packed half/full aliases. Floating-point operations round at source precision before destination conversion; multiply-add rounds the product separately. Moves snapshot all source values before committing destinations. Memory instructions check every active lane and snapshot reads before any write, while repeated instructions commit each repeat in order. Errors leave the PC at the failing instruction and preserve earlier completed effects.

The executor has no NumPy dependency. CPU buffers hold registers, and typed memoryviews expose the same bytes for inspection and launch setup.
Native functions read a packed enabled-lane mask. `active_lanes()` supplies cached immutable indices for Python-side address validation.
Predicate readers are cached per component and pack all live `p` register values, independently of the enabled mask.
Each batch owns its scratch output; no predicate values are cached. The saved `predt`/`predf` filter and per-wave
execution mask remain separate from that scratch output.
`_Ctx.source` reads raw operand bits after width conversion and modifiers; ALU handlers explicitly interpret floating-point values.
Bit-valued temporaries preserve required half rounding through CPU compilation. Move and memory builders explicitly finish any source
snapshot loop before starting destination writes. `_Ctx.stores` only builds ordered register writes; it does not create or change lane loops.
Prepared repeat steps are shared across waves. Each step resolves and validates its register offsets when first reached, so a failure in a later repeat preserves earlier completed writes. Dynamic memory addresses are checked on every execution.

Memory execution has an explicit checked boundary: a native preparation function snapshots addresses and store values; Python validates every
enabled address; only then does a native function transfer bytes. Loads snapshot memory before register writeback. Byte transfers support
unaligned accesses, and stores retain ascending-lane order for overlapping addresses. Local/private addresses are mapped to host backing;
global/private backing is checked through the driver's owner-bound range validator. A global span is checked once when it fits one allocation;
otherwise each active lane is checked separately. Only the driver caches mapping lookups. `QCOMDriver._drain` holds its lock throughout PM4
and shader execution, preventing free/close from removing mappings during native calls. Standalone dispatch callers retain their own backing
memory; dispatch and instruction execution do not acquire mapping locks or copy the driver's mapping table.

Run the end-to-end regressions with `python -m pytest test/mockgpu/qcom/test_e2e.py -q -n12`.
They use the real QCOM device, compiler, submission, decoder and execution path with both host runtimes; no queue or executor is replaced.
Checks cover changing JIT inputs, interleaved kernels and reductions, FP16 rounding and overflow, and a training step against NumPy results.
These are functional mock regressions, not complete ISA coverage or measurements from physical A630 hardware.

Run one stock MNIST training step with `PYTHONPATH=. HCQ_RUNTIME_DEV=PYTHON DEV='MOCK+QCOM:IR3;CPU:CLANG' STEPS=1 BS=1 python examples/beautiful_mnist.py`.
Use `HCQ_RUNTIME_DEV=CPU` to run the same submission through the compiled host runtime. `BS=1` is a small correctness check; omit it for the example's default batch size.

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

Verify the IR3 tables with `python -m test.mockgpu.qcom.generate --check`, and command constants with
`python -m test.mockgpu.qcom.generate_a6xx --check`. Omit `--check` to regenerate; neither check overwrites stale output.
The command generator reads SHA-256-pinned register XML and headers at the same Mesa commit as the IR3 generator.
It evaluates `INVALID_REG` with a C compiler (`CC`, default `cc`) and obtains A630 instruction alignment from
`tinymesa==25.2.7.2` (Mesa 25.2.7). These two source versions are recorded separately in the generated file.
Only generation needs the compiler probe; the emulator imports plain integers. The five state-block/type associations
remain explicit PM4 semantics in `qcomgpu.py`, including the vec4 constant unit; compiler `const_upload_unit` is a different quantity.
