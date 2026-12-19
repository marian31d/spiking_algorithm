// Per-shank online template matching (Kilosort-compatible), integer-only version of
// firmware/float/flows.c: the same pipeline (CAR -> IIR -> whitening -> gate -> lag search ->
// peel), with integer arrays and integer arithmetic only. The DDP23 core has no FPU, so in the
// float version every float add and multiply was a library call.
//
// One source for all datasets: the dataset is picked by the headers next to this file (or by
// -I <folder>), written by run-files/integer/export_int.py (shank_info.h, Wall.h, Wall_rnorm.h,
// Wrot.h, wPCA.h, iir_weights.h). Each header carries the power-of-two scale of its array.
//
// All memory is static (no malloc). The core (everything above the I/O section at the end) uses
// only <stdint.h>: no files, no printf, no libm, no floating point.
//
// Number formats: "Qn" means the integer holds value * 2^n.
//   input frame      int16   ADC units
//   CAR output       int32   ADC units
//   IIR coefficients int32   Q(IIR_SHIFT) = Q28         (iir_weights.h)
//   IIR output y     int32   Q(Y_FRAC) = Q14, ADC units
//   whitening input  int16   Q(YW_FRAC) = Q2, +-8192 ADC units (largest seen: 3,391)
//   Wrot             int16   Q(WROT_SHIFT)              (Wrot.h)
//   ring buffer      int16   Q(DATA_FRAC) = Q8, whitened units, +-128 (largest seen: 39.75)
//   wPCA             int16   Q(WPCA_SHIFT)              (wPCA.h)
//   pc               int32   Q(PC_FRAC) = Q7
//   Wall             int16   Q(WALL_SHIFT) = Q11, template / ||template||   (Wall.h)
//   score            int32   Q(SCORE_FRAC) = Q18, relu(pc . Wall); Kilosort's cf = (score/2^18)^2
//   amplitude out    int32   Q(AMP_FRAC) = Q16
// ("largest seen": 200 s of mS51, mP79 and mDS2 each; values beyond the range saturate.)
// Since Wall is divided by the template norm, cf = relu(pc . W)^2 / ||W||^2 = (score)^2: the code
// compares scores (same order, threshold Th_learned instead of Th_learned^2), with no division
// and no 64-bit square. The _Static_asserts below check that no 32-bit sum can overflow.
//
// Bare-metal RISC-V target (DDP23 SoC, ddp23_libs.h; frames come from a hex file and spikes go
// to a text file through the testbench file functions, see the I/O section):
//     riscv32-unknown-elf-gcc -O2 -march=rv32im -mabi=ilp32 -c flows.c
// The SDK has no memset/memcpy, so the target build stops GCC from turning the reset and
// copy loops into calls to them (pragma below).
// Linux host (reads the .dat file, writes .npy files to RESULTS_DIR), e.g. to check the target:
//     gcc -O2 -DHOST_IO=1 -DDAT_FILE='"<the .dat>"' -DRESULTS_DIR='"<folder>"' -o flows_int flows.c

#include <stdint.h>

#ifndef HOST_IO
#define HOST_IO 0      // 0: bare-metal target, no stdio; 1: Linux host, .dat input and .npy output
#endif
#if !HOST_IO
#pragma GCC optimize ("no-tree-loop-distribute-patterns")   // keep loops as loops: no memset/memcpy calls
#endif

// Configuration constants (all can be overridden with -D)
#ifndef START_SAMPLE
#define START_SAMPLE 108000000u   // 5400 s * 20 kHz: first sample after the freeze_sec learning window
#endif
#ifndef V_TH
#define V_TH 3.5                  // magnitude trigger on whitened data (whitened units), -DV_TH=3.5 for 3.5;
#endif                            // turned into an integer at compile time (v_th_q)
#ifndef TH_LEARNED
#define TH_LEARNED 8              // Kilosort's Th_learned: a spike needs score > 8 (cf > 64)
#endif

// Include array header files for configuration
// Per-shank headers: every shank was sorted on its own, templates are stacked shank by
// shank and every shank is zero-padded to NCHAN_MAX channels.
#include "shank_info.h"   // N_SHANKS, NCHAN_MAX, NCLU_ALL, NCHAN, NCHAN_BIN, shank_nchan, shank_offset, shank_chanMap
#include "Wall.h"         // [NCLU_ALL][NCHAN_MAX][NPCS], WALL_SHIFT, WALL_L1_MAX
#include "Wall_rnorm.h"   // [NCLU_ALL], RNORM_SHIFT
#include "Wrot.h"         // [N_SHANKS][NCHAN_MAX][NCHAN_MAX], WROT_SHIFT, WROT_ROW_L1_MAX
#include "iir_weights.h"  // [7], IIR_SHIFT
#include "wPCA.h"         // [N_SHANKS][NPCS][NT], WPCA_SHIFT, WPCA_L1_MAX

#define NCLU NCLU_ALL   //Number of clusters over all shanks (shank_info.h)
#define NCH_PAD (N_SHANKS * NCHAN_MAX)   //ring-buffer width: shank s owns columns s*NCHAN_MAX .. s*NCHAN_MAX + NCHAN_MAX-1
//Constants
#define NT 61
#define NPCS 3
#define FS 20000
//Algorithm specific constants
#define LAG 3
#define NT_TRIG 61               // 20 pre-peak + peak + 2  (peak at nt0min=20)
#define ENABLE_PEEL_SUBTRACT 1
#define RB 128       //ring buffer length prev 64
#define RING_MASK (RB - 1)
#define PEAK_OFFSET 20           // nt0min: peak sits 20 samples into the template
#define REFRACTORY_SAMPLES 20
#define WIN_END_OFFSET (NT_TRIG - 1 - PEAK_OFFSET)   // 61-1-20 = 40
#define CC 8    // cyclic cache of score arrays keyed by absolute window-end time; one lag search needs
                // 2*LAG+1 = 7 slots
#define CC_MASK (CC - 1)

// Number formats (see the top of the file)
#define Y_FRAC     14                          // IIR output
#define YW_FRAC    2                           // whitening input
#define DATA_FRAC  8                           // ring buffer (whitened data)
#define PC_FRAC    7                           // PC projections (with Wall in Q11: scores closest to float)
#define SCORE_FRAC (PC_FRAC + WALL_SHIFT)      // scores
#define AMP_FRAC   16                          // output amplitude
#define Y_LIM      (1 << 30)                   // |y| limit in Q14: 65536 ADC units
#define WHITEN_SHIFT (WROT_SHIFT + YW_FRAC - DATA_FRAC)              // Wrot * yw  -> ring
#define PC_SHIFT     (DATA_FRAC + WPCA_SHIFT - PC_FRAC)              // ring * wPCA -> pc
#define SUB_SHIFT    (SCORE_FRAC + WALL_SHIFT + WPCA_SHIFT - DATA_FRAC)   // score * Wall * wPCA -> ring
#define AMP_SHIFT    (SCORE_FRAC + RNORM_SHIFT - AMP_FRAC)           // score * rnorm -> amplitude
#define PC_MAX       ((int32_t)(((int64_t)WPCA_L1_MAX * 32768) >> PC_SHIFT) + 1)   // largest |pc|
#define TH_Q         ((int32_t)TH_LEARNED << SCORE_FRAC)
static const int32_t v_th_q = (int32_t)((V_TH) * (1 << DATA_FRAC));   // folded by the compiler

//DEBUG (host only): traces of the first CF_DUMP_LEN samples
#define CF_DUMP_N START_SAMPLE
#define CF_DUMP_LEN 14000u

// Per-shank header indexing: t = global template (shank_offset[s] + local id),
// s = shank, c/w = channel inside the shank, p = PC, k = time sample
#define WALL(t, c, p)  Wall[(t) * (NCHAN_MAX * NPCS) + (c) * NPCS + (p)]
#define WROT(s, w, c)  Wrot[(s) * (NCHAN_MAX * NCHAN_MAX) + (w) * NCHAN_MAX + (c)]
#define WPCA(s, p, k)  wPCA[(s) * (NPCS * NT) + (p) * NT + (k)]

// the headers must match the layout in shank_info.h
_Static_assert(sizeof(Wall)       / sizeof(Wall[0])       == NCLU_ALL * NCHAN_MAX * NPCS,      "Wall.h does not match shank_info.h");
_Static_assert(sizeof(Wall_rnorm) / sizeof(Wall_rnorm[0]) == NCLU_ALL,                         "Wall_rnorm.h does not match shank_info.h");
_Static_assert(sizeof(Wrot)       / sizeof(Wrot[0])       == N_SHANKS * NCHAN_MAX * NCHAN_MAX, "Wrot.h does not match shank_info.h");
_Static_assert(sizeof(wPCA)       / sizeof(wPCA[0])       == N_SHANKS * NPCS * NT,             "wPCA.h does not match shank_info.h");
_Static_assert(NCLU_ALL <= 65535, "template ids are stored as uint16_t");
_Static_assert((RB & (RB - 1)) == 0 && (CC & (CC - 1)) == 0, "RB and CC must be powers of two");
// no overflow for any input: int16 data times an L1 sum of int16 weights, plus the rounding constant
_Static_assert((int64_t)WROT_ROW_L1_MAX * 32768 + (1 << (WHITEN_SHIFT - 1)) <= INT32_MAX, "whitening sum can overflow");
_Static_assert((int64_t)WPCA_L1_MAX * 32768 + (1 << (PC_SHIFT - 1)) <= INT32_MAX, "projection sum can overflow");
_Static_assert((int64_t)WALL_L1_MAX * PC_MAX <= INT32_MAX, "score sum can overflow: lower PC_FRAC");
_Static_assert(WHITEN_SHIFT >= 1 && PC_SHIFT >= 1 && SUB_SHIFT >= 1 && AMP_SHIFT >= 1, "shifts must be positive");
_Static_assert(Y_FRAC >= YW_FRAC, "Y_FRAC must be at least YW_FRAC");
// IIR in int64: |CAR output| < 2^16, |y| <= 2^30 (Q14) and sum|b|, sum|a| < 2^31 (Q28) keep
// every partial sum below 2^62
_Static_assert(IIR_SHIFT <= 28 && Y_FRAC <= 14, "IIR sum can overflow int64");

// Provided by the I/O section at the end of the file (host: files, target: platform hooks)
static void emit_spike(uint32_t t, uint16_t template_id, int32_t amp_q16);
static void debug_cf_block(uint32_t t, const int32_t *score);
static void debug_data_row(uint32_t t, const int16_t *row);


/* ===================== core: static memory only, runs on the target ===================== */

//those structures should be located in TCM
typedef struct {
    int16_t raw_data[RB][NCH_PAD];   // whitened data, Q8, per-shank layout, padding columns stay 0
    int32_t head;
}SampleBuffer;

static SampleBuffer sample;
static uint32_t num_spikes = 0;

static int32_t last_commit_i[NCLU];  // per-neuron refractory clock

//filter history variables - should be located in TCM for speed (per-shank layout)
static int32_t iir_x1[NCH_PAD];  // x[n-1] CAR output (ADC units)
static int32_t iir_x2[NCH_PAD];  // x[n-2]
static int32_t iir_x3[NCH_PAD];  // x[n-3]
static int32_t iir_y1[NCH_PAD];  // y[n-1], Q14
static int32_t iir_y2[NCH_PAD];  // y[n-2]
static int32_t iir_y3[NCH_PAD];  // y[n-3]

// score cache: one valid-time per shank (scoring a shank reads only its own channels);
// the rows are shared, each shank fills only its own template range
static int32_t cc_time[N_SHANKS][CC];
static int32_t cc_score[CC][NCLU];

// scratch buffers (static so the stack stays small)
static int32_t car_x[NCHAN_MAX];
static int32_t car_tmp[NCHAN_MAX];
static int16_t yw[NCHAN_MAX];
static int32_t pc[NCHAN_MAX][NPCS];
static int32_t score_best[NCLU];
static int8_t lag_best[NCLU];


static inline int16_t sat16(int32_t v) {
    return (v > INT16_MAX) ? INT16_MAX : (v < INT16_MIN) ? INT16_MIN : (int16_t)v;
}

// v / 2^sh, rounded (sh >= 1)
static inline int32_t rshift_round(int32_t v, int sh) {
    return (v + (1 << (sh - 1))) >> sh;
}

// k-th smallest (0-indexed), reorders buf in place
static int32_t kth_smallest(int32_t *buf, int n, int k) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int32_t p = buf[(lo + hi) >> 1];
        int i = lo, j = hi;
        while (i <= j) {
            while (buf[i] < p) i++;
            while (buf[j] > p) j--;
            if (i <= j) { int32_t t = buf[i]; buf[i] = buf[j]; buf[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return buf[k];
}

// Kilosort's order (io.BinaryFiltered.filter): CAR -> high-pass filter -> whitening, per shank.
// Takes one time step (NCHAN channels), advances the ring buffer and writes the whitened step.
static void filter_sample(SampleBuffer *sample, const int16_t *frame) {
    sample->head = (sample->head + 1) & RING_MASK;
    int16_t *row = sample->raw_data[sample->head];

    for (int s = 0; s < N_SHANKS; s++) {
        const int n = shank_nchan[s], base = s * NCHAN_MAX;
        for (int c = 0; c < n; c++) car_x[c] = frame[shank_chanMap[base + c]];   // this shank's channels

        // 1. CAR - median over this shank's channels only (each shank run did its own CAR)
        for (int c = 0; c < n; c++) car_tmp[c] = car_x[c];
        int32_t med = kth_smallest(car_tmp, n, (n - 1) / 2);   // lower median, index (n-1)/2 (torch.median)
        for (int c = 0; c < n; c++) car_x[c] -= med;

        // 2. Filter each sample (causal IIR, as Kilosort's lfilter for hp_filter_mode 'iir3')
        for (int c = 0; c < n; c++) {
            int g = base + c;                             // filter-history slot of this channel
            int32_t x0 = car_x[c];
            int64_t acc = (int64_t)iir_weights[0] * x0
                        + (int64_t)iir_weights[1] * iir_x1[g]
                        + (int64_t)iir_weights[2] * iir_x2[g]
                        + (int64_t)iir_weights[3] * iir_x3[g];      // Q28
            acc *= (int64_t)1 << Y_FRAC;                            // Q42
            acc -= (int64_t)iir_weights[4] * iir_y1[g]
                 + (int64_t)iir_weights[5] * iir_y2[g]
                 + (int64_t)iir_weights[6] * iir_y3[g];             // Q42
            int64_t y = (acc + ((int64_t)1 << (IIR_SHIFT - 1))) >> IIR_SHIFT;   // Q14
            if (y > Y_LIM) y = Y_LIM; else if (y < -Y_LIM) y = -Y_LIM;
            iir_x3[g] = iir_x2[g];
            iir_x2[g] = iir_x1[g];
            iir_x1[g] = x0;
            iir_y3[g] = iir_y2[g];
            iir_y2[g] = iir_y1[g];
            iir_y1[g] = (int32_t)y;
            yw[c] = sat16(rshift_round((int32_t)y, Y_FRAC - YW_FRAC));   // Q2
        }

        // 3. Whitening with this shank's Wrot
        for (int w = 0; w < n; w++) {
            int32_t sum = 0;
            for (int c = 0; c < n; c++)
                sum += (int32_t)WROT(s, w, c) * yw[c];
            row[base + w] = sat16(rshift_round(sum, WHITEN_SHIFT));     // Q8
        }
    }
}

// scores the templates of shank s only, on that shank's channels
static inline void score_at(SampleBuffer *sample, int s, int32_t head_at, int32_t *score_all) {
    const int base = s * NCHAN_MAX, n = shank_nchan[s];
    // 1. Temporal Dot Product - walk backwards from ring_head
    for (int c = 0; c < n; c++)
        for (int p = 0; p < NPCS; p++) {
            int32_t acc = 0;
            for (int k = 0; k < NT_TRIG; k++)
                acc += (int32_t)sample->raw_data[(head_at - (NT_TRIG-1-k)) & RING_MASK][base + c] * WPCA(s, p, k);
            pc[c][p] = rshift_round(acc, PC_SHIFT);                     // Q7
        }
    // 2. Spatial Collapse: score = relu(pc . Wall), Q18
    for (int t = shank_offset[s]; t < shank_offset[s + 1]; t++) {
        int32_t dot = 0;
        for (int c = 0; c < n; c++)
            for (int p = 0; p < NPCS; p++)
                dot += pc[c][p] * WALL(t, c, p);
        score_all[t] = (dot > 0) ? dot : 0;
    }
}

// returns the score array for abs time T; computes only on a miss (per shank)
static inline int32_t *score_for(SampleBuffer *sample, int s, int32_t head_at, int32_t T) {
    int32_t slot = T & CC_MASK;
    if (cc_time[s][slot] != T) {
        score_at(sample, s, head_at, cc_score[slot]);
        cc_time[s][slot] = T;
    }
    return cc_score[slot];
}


// returns 1 and sets *end_center if a magnitude peak is CONFIRMED 3 samples back on shank s
static int confirm_peak_evt(SampleBuffer *sample, int s, int32_t *end_center) {
    int32_t h = sample->head;
    int32_t pk = (h - (WIN_END_OFFSET + 1 + LAG)) & RING_MASK;   // was h-(3+LAG)
    int32_t a = (pk + 1) & RING_MASK;     // after peak
    int32_t b = (pk - 1) & RING_MASK;     // before peak
    const int base = s * NCHAN_MAX;
    for (int c = 0; c < shank_nchan[s]; c++) {
        int32_t vpk = sample->raw_data[pk][base + c]; if (vpk < 0) vpk = -vpk;
        if (vpk <= v_th_q) continue;
        int32_t va = sample->raw_data[a][base + c]; if (va < 0) va = -va;
        int32_t vb = sample->raw_data[b][base + c]; if (vb < 0) vb = -vb;
        if (vpk >= va && vpk >= vb) {
            *end_center = (pk + WIN_END_OFFSET) & RING_MASK;       // window ends 40 past peak
            return 1;
        }
    }
    return 0;
}

//The core of the code - template matching and spike detection, for shank s
static void template_match(SampleBuffer *sample, int s, uint32_t i) {
    const int t_first = shank_offset[s], t_end = shank_offset[s + 1];   // this shank's templates

    int32_t end_center;
    // stage 1: gate
    if (!confirm_peak_evt(sample, s, &end_center)) return;
    int32_t T0 = (i >= (uint32_t)(LAG + 1)) ? (int32_t)(i - (LAG + 1)) : 0; //min end of spike time
    int32_t base_peak = (i >= (uint32_t)(WIN_END_OFFSET + 1 + LAG)) ? (int32_t)(i - (WIN_END_OFFSET + 1 + LAG)) : 0; //min estimated peak time

    // stage 2: lag search — recomputed each peel because data changed after subtraction
    for (int t = 0; t < NCLU; t++) { score_best[t] = -1; }   // other shanks' templates stay -1
    for (int d = -LAG; d <= LAG; d++) {
        int32_t head_at = (end_center + d) & RING_MASK;
        const int32_t *sc = score_for(sample, s, head_at, T0 + (int32_t)d);  // computed once across triggers/peels
        for (int t = t_first; t < t_end; t++)
            if (sc[t] > score_best[t]) { score_best[t] = sc[t]; lag_best[t] = (int8_t)d; }
    }

    //DEBUG: one block of NCLU lines per trigger; templates of other shanks are -1
    if (i >= CF_DUMP_N && i <= CF_DUMP_N + CF_DUMP_LEN) debug_cf_block((uint32_t)base_peak, score_best);

    // best eligible template: above threshold AND not refractory (per-template peak time)
    int best_t = -1; int32_t best_score = 0; int best_lag = 0;
    int32_t best_peak = base_peak;
    for (int t = t_first; t < t_end; t++) {
        if (score_best[t] <= TH_Q) continue;
        int32_t peak_t = base_peak + lag_best[t];
        int32_t local_diff = peak_t - last_commit_i[t];
        if (local_diff < REFRACTORY_SAMPLES) continue;
        if (lag_best[t] == LAG) continue;
        if (score_best[t] > best_score) {
            best_score = score_best[t]; best_lag = lag_best[t];
            best_t = t; best_peak = peak_t;
        }
    }
    if (best_t < 0) return;                       // nothing eligible left at this location

    // amplitude = score / ||W|| (Kilosort's dot / ||W||^2), Q16
    int32_t amp = (int32_t)(((int64_t)best_score * Wall_rnorm[best_t] + ((int64_t)1 << (AMP_SHIFT - 1))) >> AMP_SHIFT);
    emit_spike((uint32_t)best_peak, (uint16_t)best_t, amp);   // spikes leave the core right away
    num_spikes++;
    last_commit_i[best_t] = best_peak;

#if ENABLE_PEEL_SUBTRACT
    // subtract at the SAME ring slots scoring read: head-relative window-end of the
    // WINNING lag, not absolute best_peak. Kilosort's amp * W = score * Wall here, so the
    // template norm drops out. Only this shank's channels change.
    int32_t best_end = (end_center + best_lag) & RING_MASK;
    const int base = s * NCHAN_MAX;
    for (int c = 0; c < shank_nchan[s]; c++)
        for (int ts = 0; ts < NT; ts++) {
            int64_t recon = 0;
            for (int p = 0; p < NPCS; p++)
                recon += (int32_t)WALL(best_t, c, p) * WPCA(s, p, ts);        // Q(WALL_SHIFT + WPCA_SHIFT)
            int32_t sub = (int32_t)((recon * best_score + ((int64_t)1 << (SUB_SHIFT - 1))) >> SUB_SHIFT);   // Q8
            int16_t *v = &sample->raw_data[(best_end - (NT-1-ts)) & RING_MASK][base + c];
            *v = sat16((int32_t)*v - sub);
        }
    for (int k = 0; k < CC; k++) cc_time[s][k] = 0;    // this shank's data changed -> invalidate its score cache
#endif
    // without subtraction: one detection per location
}

// reset all state; returns -1 if a shank channel is not among the NCHAN channels of a frame
int flows_init(void) {
    for (int s = 0; s < N_SHANKS; s++)
        for (int c = 0; c < NCHAN_MAX; c++) {
            int src = shank_chanMap[s * NCHAN_MAX + c];
            if (src >= NCHAN || (c < shank_nchan[s] && src < 0)) return -1;
        }
    sample.head = 0;
    for (int r = 0; r < RB; r++)
        for (int c = 0; c < NCH_PAD; c++) sample.raw_data[r][c] = 0;
    for (int c = 0; c < NCH_PAD; c++)
        iir_x1[c] = iir_x2[c] = iir_x3[c] = iir_y1[c] = iir_y2[c] = iir_y3[c] = 0;
    for (int t = 0; t < NCLU; t++) last_commit_i[t] = 0;
    for (int s = 0; s < N_SHANKS; s++)
        for (int k = 0; k < CC; k++) cc_time[s][k] = 0;
    num_spikes = 0;
    return 0;
}

// process one time step: frame = NCHAN int16 channels, i = samples since START_SAMPLE
void flows_step(const int16_t *frame, uint32_t i) {
    uint32_t abs_i = i + START_SAMPLE;  // true absolute sample index
    filter_sample(&sample, frame);
    if (abs_i >= CF_DUMP_N && abs_i <= CF_DUMP_N + CF_DUMP_LEN)
        debug_data_row(abs_i, sample.raw_data[sample.head]);
    if (i < (NT - 1)) return;
    for (int s = 0; s < N_SHANKS; s++)   // every shank is matched on its own
        template_match(&sample, s, abs_i);
}


/* ===================== I/O ===================== */
#if HOST_IO
/* Linux host: read the .dat file, stream spikes into .npy files, write the debug traces.
   Only this part uses floating point: it converts the outputs to Kilosort's units. */
#include <stdio.h>
#include <string.h>

#if !defined(DAT_FILE) || !defined(RESULTS_DIR)   // dataset specific: given on the command line
#error "host build: pass -DDAT_FILE='\"<the .dat>\"' and -DRESULTS_DIR='\"<output folder>\"'"
#endif
#define TEMPLATES_FILE "spike_clusters.npy"
#ifndef N_SAMPLES
#define N_SAMPLES 0u      // samples to process from START_SAMPLE; 0 = to the end of the file
#endif

static FILE *f_times, *f_templates, *f_amps, *cf_trace, *data_trace;

// .npy header with a fixed-width shape, so it can be rewritten with the final count
static void npy_header(FILE *f, const char *dtype, uint32_t n) {
    char dict[128];
    int len = snprintf(dict, sizeof(dict),
                       "{'descr': '%s', 'fortran_order': False, 'shape': (%10u,), }", dtype, n);
    int pad = 64 - ((10 + len + 1) % 64);
    if (pad == 64) pad = 0;
    uint16_t hlen = (uint16_t)(len + pad + 1);
    fseek(f, 0, SEEK_SET);
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hlen, 2, 1, f);            // little endian on x86 and RISC-V
    fwrite(dict, 1, (size_t)len, f);
    for (int k = 0; k < pad; k++) fputc(' ', f);
    fputc('\n', f);
}

static FILE *npy_open(const char *path, const char *dtype) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Failed to open %s for writing\n", path); return NULL; }
    npy_header(f, dtype, 0);
    return f;
}

static void npy_close(FILE *f, const char *dtype, const char *path) {
    npy_header(f, dtype, num_spikes);
    fclose(f);
    printf("Saved %u spikes to %s\n", num_spikes, path);
}

static void emit_spike(uint32_t t, uint16_t template_id, int32_t amp_q16) {
    // Kilosort types: int64 time, int32 template, float64 amplitude
    int64_t tt = t; int32_t k = template_id; double a = amp_q16 / (double)(1 << AMP_FRAC);
    fwrite(&tt, sizeof(tt), 1, f_times);
    fwrite(&k, sizeof(k), 1, f_templates);
    fwrite(&a, sizeof(a), 1, f_amps);
}

static void debug_cf_block(uint32_t t, const int32_t *score) {   // as cf = score^2, like the float traces
    for (int k = 0; k < NCLU; k++) {
        double v = score[k] / (double)(1 << SCORE_FRAC);
        fprintf(cf_trace, "%u, %f\n", t, score[k] < 0 ? -1.0 : v * v);
    }
}

static void debug_data_row(uint32_t t, const int16_t *row) {   // real channels only, shank by shank
    for (int s = 0; s < N_SHANKS; s++)
        for (int c = 0; c < shank_nchan[s]; c++)
            fprintf(data_trace, "%u, %f\n", t, row[s * NCHAN_MAX + c] / (double)(1 << DATA_FRAC));
}

static int16_t frame_buf[NCHAN_BIN], frame[NCHAN_BIN];

int main(void) {
    if (flows_init() != 0) {
        fprintf(stderr, "shank_chanMap has a channel outside the first %d channels\n", NCHAN);
        return -1;
    }
    printf("Reading data from %s...\n", DAT_FILE);
    FILE *fptr = fopen(DAT_FILE, "rb");
    if (!fptr) { fprintf(stderr, "Error opening binary file\n"); return -1; }

    // Compute total sample count from file size (64-bit offsets: host only)
    fseeko(fptr, 0, SEEK_END);
    uint64_t total_samples = (uint64_t)ftello(fptr) / (NCHAN_BIN * sizeof(int16_t));
    if (total_samples <= START_SAMPLE) { fprintf(stderr, "file is shorter than START_SAMPLE\n"); return -1; }
    uint64_t n_samples = total_samples - START_SAMPLE;
    if (N_SAMPLES > 0 && N_SAMPLES < n_samples) n_samples = N_SAMPLES;
    fseeko(fptr, (off_t)((uint64_t)START_SAMPLE * NCHAN_BIN * sizeof(int16_t)), SEEK_SET);

    f_times     = npy_open(RESULTS_DIR "/spike_times.npy", "<i8");
    f_templates = npy_open(RESULTS_DIR "/" TEMPLATES_FILE, "<i4");
    f_amps      = npy_open(RESULTS_DIR "/amplitudes.npy", "<f8");
    cf_trace    = fopen(RESULTS_DIR "/cf_trace.txt", "w");
    data_trace  = fopen(RESULTS_DIR "/data_trace.txt", "w");
    if (!f_times || !f_templates || !f_amps || !cf_trace || !data_trace) {
        fprintf(stderr, "cannot write to %s\n", RESULTS_DIR); return -1;
    }

    for (uint32_t i = 0; i < (uint32_t)n_samples; i++) {
        size_t got = fread(frame_buf, sizeof(int16_t), NCHAN_BIN, fptr);
        if (got == NCHAN_BIN) memcpy(frame, frame_buf, sizeof(frame));
        else if (i == 0) { printf("Error reading first sample, number of channels is: %zu.\n", got); return 1; }
        // else: incomplete last time step -> repeat the last complete one
        flows_step(frame, i);
        if (i % 100000 == 0) printf("Processed %u samples... out of %u\n", i, (uint32_t)n_samples);
    }
    fclose(fptr);

    printf("Processing complete. Detected %u spikes.\nSaving results in Kilosort format...\n", num_spikes);
    npy_close(f_times,     "<i8", RESULTS_DIR "/spike_times.npy");
    npy_close(f_templates, "<i4", RESULTS_DIR "/" TEMPLATES_FILE);
    npy_close(f_amps,      "<f8", RESULTS_DIR "/amplitudes.npy");
    fclose(cf_trace);
    fclose(data_trace);
    printf("Done!\n");
    return 0;
}

#else
/* Bare-metal target (DDP23 SoC). The testbench file functions of ddp23_libs.h stand in for
   the ADC input and the spike output:
     IN_FILE:  N_SAMPLES frames of NCHAN int16 channels (little endian), one hex byte per line,
               i.e. the .dat from START_SAMPLE on, first NCHAN channels of every frame
     OUT_FILE: one spike per line, "<time> <template> <amplitude * 65536>" (decimal integers) */
#include <ddp23_libs.h>

#ifndef IN_FILE
#define IN_FILE  "app_src_dir/ms51_s108000000_n1000_hex.txt"
#endif
#ifndef OUT_FILE
#define OUT_FILE "app_src_dir/spikes.txt"
#endif
#ifndef N_SAMPLES
#define N_SAMPLES 1000u   // frames in IN_FILE; must not be more: a load that starts at the end of the
                          // file never reports done (bm_check_soc_load_hex_file returns 0 while running)
#endif
#define FRAMES_PER_LOAD 16   // frames per testbench load: 16 x NCHAN x 2 bytes (~4 KB for 126 channels)

static unsigned int f_in, f_out;   // testbench file ids
static int16_t frames[FRAMES_PER_LOAD][NCHAN];

// loads up to max_frames frames into frames[], returns how many were loaded. The testbench writes the
// bytes straight into memory (no per-byte bus traffic, unlike bm_load_hex_file)
static int load_bytes;   // byte count of the last load, as the testbench reported it
static int load_frames(int max_frames) {
    int bytes = max_frames * NCHAN * (int)sizeof(int16_t);
    bm_start_soc_load_hex_file(f_in, bytes, (unsigned char *)frames);
    int got;
    while ((got = bm_check_soc_load_hex_file()) == 0) ;   // 0 while the load is running, then the byte count
    load_bytes = got;
    return got / (NCHAN * (int)sizeof(int16_t));
}

static void emit_spike(uint32_t t, uint16_t template_id, int32_t amp_q16) {
    bm_fprintf(f_out, "%u %u %d\n", (unsigned)t, (unsigned)template_id, (int)amp_q16);
}
static void debug_cf_block(uint32_t t, const int32_t *score) { (void)t; (void)score; }
static void debug_data_row(uint32_t t, const int16_t *row) { (void)t; (void)row; }

int main(void) {
    bm_printf("Processing %u frames from %s (headers: %d shanks, %d channels, %d templates)\n",   // first: shows
              (unsigned)N_SAMPLES, IN_FILE, N_SHANKS, NCHAN, NCLU_ALL);   // main was reached and which headers
    if (flows_init() != 0) {
        bm_printf("shank_chanMap has a channel outside the first %d channels\n", NCHAN);
        sim_error();
        return -1;
    }
    f_in  = bm_fopen_r(IN_FILE);
    f_out = bm_fopen_w(OUT_FILE);
    bm_printf("Files open\n");
    ENABLE_CYCLE_COUNT;
    RESET_CYCLE_COUNT;
    uint32_t i = 0;
    while (i < N_SAMPLES) {
        int want = (N_SAMPLES - i < FRAMES_PER_LOAD) ? (int)(N_SAMPLES - i) : FRAMES_PER_LOAD;
        int n = load_frames(want);
        if (n > 0 && i < 4 * FRAMES_PER_LOAD) {   // load check: first and last 8 bytes of the first 4 loads,
            const unsigned char *b = (const unsigned char *)frames;   // to compare with the hex file
            const unsigned char *e = b + n * NCHAN * (int)sizeof(int16_t) - 8;
            bm_printf("load at frame %u: %d bytes, first %02x %02x %02x %02x %02x %02x %02x %02x, "
                      "last %02x %02x %02x %02x %02x %02x %02x %02x\n", (unsigned)i, load_bytes,
                      b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]);
        }
        for (int k = 0; k < n; k++, i++)
            flows_step(frames[k], i);
        if (n < want) break;                    // file ended early
        if (i % 160 == 0)
            bm_printf("frame %u, cycles %u, spikes %u\n",
                      (unsigned)i, (unsigned)get_cycle_count(), (unsigned)num_spikes);
    }
    bm_fclose(f_in);
    bm_fclose(f_out);
    bm_printf("Done: %u spikes written to %s\n", (unsigned)num_spikes, OUT_FILE);
    return 0;   // sim_finish() runs automatically after main returns
}
#endif
