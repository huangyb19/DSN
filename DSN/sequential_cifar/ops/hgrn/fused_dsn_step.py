import triton
import triton.language as tl
from triton.language import math


@triton.jit
def fused_dsn_step_kernel(
    x,
    conv_state,
    conv_weight,
    conv_bias,
    u_mem,
    output,
    N: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    channels = offsets % D
    state_offsets = offsets * WIDTH

    conv = tl.load(conv_bias + channels, mask=mask, other=0.).to(tl.float32)

    for i in tl.static_range(0, WIDTH - 1):
        state = tl.load(conv_state + state_offsets + i + 1, mask=mask, other=0.)
        weight = tl.load(conv_weight + channels * WIDTH + i, mask=mask, other=0.)
        tl.store(conv_state + state_offsets + i, state, mask=mask)
        conv += state * weight

    input = tl.load(x + offsets, mask=mask, other=0.).to(tl.float32)
    weight = tl.load(conv_weight + channels * WIDTH + WIDTH - 1, mask=mask, other=0.)
    tl.store(conv_state + state_offsets + WIDTH - 1, input, mask=mask)
    conv += input * weight

    softplus = tl.maximum(-conv, 0.) + tl.log(1. + tl.exp(-tl.abs(conv)))
    alpha = -softplus / 0.25
    decay = tl.exp(alpha)

    old_mem = tl.load(u_mem + offsets, mask=mask, other=0.).to(tl.float32)
    new_mem = decay * old_mem + (1. - decay) * input
    tl.store(u_mem + offsets, new_mem, mask=mask)

    spike = tl.minimum(tl.maximum(new_mem, 0.), 4.)
    spike = math.rint(spike)
    tl.store(output + offsets, spike, mask=mask)


def fused_dsn_step(x, conv_state, conv_weight, conv_bias, u_mem, output):
    N = x.numel()
    D = x.shape[-1]
    WIDTH = conv_state.shape[-1]
    grid = (triton.cdiv(N, 256),)

    fused_dsn_step_kernel[grid](
        x,
        conv_state,
        conv_weight,
        conv_bias,
        u_mem,
        output,
        N=N,
        D=D,
        WIDTH=WIDTH,
        BLOCK_SIZE=256
    )

    return output
