# QCOM generated-kernel probes

These probes run kernels from the current IR3 compiler through the QCOM runtime and MockGPU.

Run the MockGPU regressions with:

```sh
python -m pytest test/qcom/hw/test_oracle.py -q
```

This command checks generated IR3 images, PM4 state, and literal output values. It is not hardware evidence.

On an A630 host, compare the same shader bytes, input bits, and output bits with:

```sh
USE_HW=1 python -m pytest test/qcom/hw/test_oracle.py -q
```

The comparison rejects a different GPU identifier, shader image, input, local size, or register mode.

## Evidence boundary

Use these evidence levels in this order:

1. Tinygrad runtime code defines the KGSL calls and PM4 packets that MockGPU must accept.
2. Mesa XML defines IR3 and A6xx field encodings.
3. A captured Mesa-generated image establishes what the current compiler emits.
4. A focused semantic test establishes the MockGPU rule.
5. Only `USE_HW=1` establishes matching output on an A630.

Compiler output does not prove hardware behavior. A MockGPU result does not prove hardware behavior.

## Functional model

MockGPU implements the behavior needed to execute generated compute kernels. It does not model timing or cycles.

The model uses these approximations:

- Host and GPU addresses refer to one coherent host mapping.
- PM4 submissions execute synchronously in round-robin context order.
- Cache invalidation has no functional effect on coherent host memory.
- One host counter models the A6xx always-on counter rate.
- A workgroup executes as one or more 64-lane waves, as selected by the QCOM runtime.
- A barrier completes one phase for all waves before the next phase starts.
- A barrier is valid only when every lane reaches it without active predication.

The emulator rejects unsupported packet forms, instruction forms, and divergent barriers.

## Source bedrock

The review used these external source revisions:

- [Tinygrad `a1263fadf3c3149752b8d286ff35464bd445ff08`](https://github.com/tinygrad/tinygrad/commit/a1263fadf3c3149752b8d286ff35464bd445ff08)
- [Mesa `2ddb67c160f9c6e641b3848603b77a8945bea8da`](https://gitlab.freedesktop.org/mesa/mesa/-/commit/2ddb67c160f9c6e641b3848603b77a8945bea8da)
- [Linux `a4ff2be345d0abc943da8dd8da98151843b750dc`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=a4ff2be345d0abc943da8dd8da98151843b750dc)

The primary Mesa files are:

- `src/freedreno/isa/ir3-common.xml`
- `src/freedreno/isa/ir3-cat0.xml` through `ir3-cat6.xml`
- `src/freedreno/registers/adreno/a6xx.xml`

The primary tinygrad files are:

- `tinygrad/runtime/ops_qcom.py`
- `tinygrad/runtime/autogen/kgsl.py`
- `tinygrad/runtime/autogen/mesa.py`

Linux `drivers/gpu/drm/msm/adreno/a6xx_gpu.c` establishes the 19.2 MHz always-on counter rate.

## Known numerical limit

Large-angle trigonometric results are not established against A630 hardware. MockGPU currently reproduces the generated
float32 range-reduction sequence. Do not change this behavior without an A630 result or an authoritative Mesa rule.
