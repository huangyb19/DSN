import triton
import triton.language as tl


@triton.jit
def fused_mspsn_step_kernel(
    x,
    state,
    weight,
    threshold,
    output,
    position,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    tl.store(state + position * N + offsets, tl.load(x + offsets, mask=mask), mask=mask)

    h = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in tl.static_range(0, WIDTH):
        state_position = (position + i + 1) % WIDTH
        state_value = tl.load(
            state + state_position * N + offsets, mask=mask, other=0.
        ).to(tl.float32)
        weight_value = tl.load(weight + i).to(tl.float32)
        h += state_value * weight_value

    threshold_value = tl.load(threshold).to(tl.float32)
    spike = (h >= threshold_value).to(tl.float32)
    tl.store(output + offsets, spike, mask=mask)


def fused_mspsn_step(x, state, weight, threshold, output, position):
    N = x.numel()
    WIDTH = state.shape[0]
    grid = (triton.cdiv(N, 256),)

    fused_mspsn_step_kernel[grid](
        x,
        state,
        weight,
        threshold,
        output,
        position,
        N=N,
        WIDTH=WIDTH,
        BLOCK_SIZE=256
    )

    return output
