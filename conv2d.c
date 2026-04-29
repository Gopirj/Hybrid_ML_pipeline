/*
 * conv2d.c  –  Custom 2-D convolution forward & backward passes
 *
 * Layout convention (row-major / C order):
 *   input   : [N, C_in,  H,    W   ]
 *   weight  : [C_out, C_in, KH,  KW ]
 *   output  : [N, C_out, H_out, W_out]
 *
 *   H_out = (H + 2*padding - KH) / stride + 1
 *   W_out = (W + 2*padding - KW) / stride + 1
 */

#include "conv2d.h"
#include <string.h>   /* memset */
#include <stdlib.h>

/* ---------------------------------------------------------------------------
 * Helper: index into 4-D array [A,B,C,D] stored row-major
 * --------------------------------------------------------------------------*/
#define IDX4(a,b,c,d, B,C,D)  ( (a)*(B)*(C)*(D) + (b)*(C)*(D) + (c)*(D) + (d) )

/* ---------------------------------------------------------------------------
 * conv2d_forward
 * --------------------------------------------------------------------------*/
void conv2d_forward(
    const float *input,
    const float *weight,
    const float *bias,
    float       *output,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding)
{
    int H_out = (H + 2 * padding - KH) / stride + 1;
    int W_out = (W + 2 * padding - KW) / stride + 1;

    /* Zero-initialise output */
    memset(output, 0, sizeof(float) * N * C_out * H_out * W_out);

    for (int n = 0; n < N; n++) {
        for (int co = 0; co < C_out; co++) {
            /* Add bias first */
            float b = (bias != NULL) ? bias[co] : 0.0f;

            for (int oh = 0; oh < H_out; oh++) {
                for (int ow = 0; ow < W_out; ow++) {
                    float acc = b;

                    for (int ci = 0; ci < C_in; ci++) {
                        for (int kh = 0; kh < KH; kh++) {
                            for (int kw = 0; kw < KW; kw++) {
                                int ih = oh * stride - padding + kh;
                                int iw = ow * stride - padding + kw;

                                if (ih < 0 || ih >= H || iw < 0 || iw >= W)
                                    continue;   /* zero padding */

                                float x = input [ IDX4(n, ci, ih, iw, C_in, H,  W)  ];
                                float w = weight[ IDX4(co, ci, kh, kw, C_in, KH, KW) ];
                                acc += x * w;
                            }
                        }
                    }
                    output[ IDX4(n, co, oh, ow, C_out, H_out, W_out) ] = acc;
                }
            }
        }
    }
}

/* ---------------------------------------------------------------------------
 * conv2d_backward
 * --------------------------------------------------------------------------*/
void conv2d_backward(
    const float *grad_output,
    const float *input,
    const float *weight,
    float       *grad_input,
    float       *grad_weight,
    float       *grad_bias,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding)
{
    int H_out = (H + 2 * padding - KH) / stride + 1;
    int W_out = (W + 2 * padding - KW) / stride + 1;

    /* Caller is responsible for zero-initialising grad_input, grad_weight,
       grad_bias before this call (matches PyTorch convention). */

    for (int n = 0; n < N; n++) {
        for (int co = 0; co < C_out; co++) {
            for (int oh = 0; oh < H_out; oh++) {
                for (int ow = 0; ow < W_out; ow++) {
                    float g = grad_output[ IDX4(n, co, oh, ow, C_out, H_out, W_out) ];

                    /* grad_bias */
                    if (grad_bias != NULL)
                        grad_bias[co] += g;

                    for (int ci = 0; ci < C_in; ci++) {
                        for (int kh = 0; kh < KH; kh++) {
                            for (int kw = 0; kw < KW; kw++) {
                                int ih = oh * stride - padding + kh;
                                int iw = ow * stride - padding + kw;

                                if (ih < 0 || ih >= H || iw < 0 || iw >= W)
                                    continue;

                                /* grad_weight += input * grad_output */
                                grad_weight[ IDX4(co, ci, kh, kw, C_in, KH, KW) ] +=
                                    input[ IDX4(n, ci, ih, iw, C_in, H, W) ] * g;

                                /* grad_input += weight * grad_output */
                                grad_input[ IDX4(n, ci, ih, iw, C_in, H, W) ] +=
                                    weight[ IDX4(co, ci, kh, kw, C_in, KH, KW) ] * g;
                            }
                        }
                    }
                }
            }
        }
    }
}
