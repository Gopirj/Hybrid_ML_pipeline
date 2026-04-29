#ifndef CONV2D_H
#define CONV2D_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * conv2d_forward - 2D convolution forward pass (no padding, stride=1)
 *
 * @param input     [N, C_in, H, W]
 * @param weight    [C_out, C_in, KH, KW]
 * @param bias      [C_out]  (may be NULL)
 * @param output    [N, C_out, H_out, W_out]  (pre-allocated by caller)
 * @param N         batch size
 * @param C_in      input channels
 * @param H         input height
 * @param W         input width
 * @param C_out     output channels
 * @param KH        kernel height
 * @param KW        kernel width
 * @param stride    convolution stride (>=1)
 * @param padding   zero-padding amount on each side
 */
void conv2d_forward(
    const float *input,
    const float *weight,
    const float *bias,
    float       *output,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding
);

/**
 * conv2d_backward - backward pass for gradients w.r.t. input, weight, bias
 *
 * @param grad_output   [N, C_out, H_out, W_out]
 * @param input         [N, C_in, H, W]
 * @param weight        [C_out, C_in, KH, KW]
 * @param grad_input    [N, C_in, H, W]   (pre-allocated, zeroed)
 * @param grad_weight   [C_out, C_in, KH, KW] (pre-allocated, zeroed)
 * @param grad_bias     [C_out]            (pre-allocated, zeroed; may be NULL)
 */
void conv2d_backward(
    const float *grad_output,
    const float *input,
    const float *weight,
    float       *grad_input,
    float       *grad_weight,
    float       *grad_bias,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding
);

#ifdef __cplusplus
}
#endif

#endif /* CONV2D_H */
