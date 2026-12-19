// Auto-generated IIR coefficients, high-pass Butterworth, order 3, fs 20000 Hz, cutoff 300 Hz
#ifndef IIR_WEIGHTS_H
#define IIR_WEIGHTS_H

#include <stdint.h>

#define IIR_SHIFT 28   // coefficient = value / 2^IIR_SHIFT

// [0..3] = b0..b3, [4..6] = a1..a3 (a0 = 1 is omitted)
const int32_t iir_weights[7] = {244283091, -732849274, 732849274, -244283091, -754726062, 708799390, -222303823};

#endif // IIR_WEIGHTS_H
