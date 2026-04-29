#include "conv2d.h"
#include <stdio.h>
#include <math.h>

int main() {
    float input[16];
    for (int i=0;i<16;i++) input[i]=(float)(i+1);
    float weight[9]; for(int i=0;i<9;i++) weight[i]=1.0f;
    float bias[1] = {0.0f};
    float output[4];

    conv2d_forward(input, weight, bias, output,
                   1, 1, 4, 4,  1, 3, 3,  1, 0);

    /* Correct expected: 54, 63, 90, 99 */
    float expected[4] = {54, 63, 90, 99};
    int ok = 1;
    printf("Conv2D forward (sum filter, no pad, stride=1):\n");
    for(int i=0;i<4;i++){
        int pass = fabsf(output[i]-expected[i])<0.01f;
        printf("  out[%d]=%.1f  expected=%.1f  %s\n",
               i, output[i], expected[i], pass?"✓":"✗");
        if(!pass) ok=0;
    }

    /* Test backward: grad_output = all 1s */
    float grad_out[4]={1,1,1,1};
    float grad_in[16]={0}; float grad_w[9]={0}; float grad_b[1]={0};
    conv2d_backward(grad_out, input, weight,
                    grad_in, grad_w, grad_b,
                    1,1,4,4, 1,3,3, 1,0);
    printf("\nConv2D backward – grad_bias: %.1f  (expected 4.0)  %s\n",
           grad_b[0], fabsf(grad_b[0]-4.0f)<0.01f?"✓":"✗");

    printf("\n%s\n", ok?"ALL PASS ✓":"FAILED ✗");
    return ok?0:1;
}
