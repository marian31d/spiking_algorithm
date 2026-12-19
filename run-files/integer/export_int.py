"""
Integer (fixed-point) headers for firmware/int/flows.c, per shank.

Same input and layout as npytoC_conv.export_per_shank (the shank_<N> runs of one Kilosort
folder, shanks stacked, channels zero-padded to NCHAN_MAX, shank_info.h written by the same
function), but every array is an integer array with a power-of-two scale:

  header         array          type     value                                   scale (#define)
  Wall.h         Wall           int16    masked template / ||unmasked template|| WALL_SHIFT
  Wall_rnorm.h   Wall_rnorm     int32    1 / ||unmasked template||               RNORM_SHIFT
  Wrot.h         Wrot           int16    whitening matrix per shank              WROT_SHIFT
  wPCA.h         wPCA           int16    PC basis per shank                      WPCA_SHIFT
  iir_weights.h  iir_weights    int32    b0..b3, a1..a3 of the 3rd-order filter  IIR_SHIFT
  shank_info.h   (as in npytoC_conv: sizes and the shank layout)

Why the templates are divided by their norm: Kilosort's score is cf = relu(B)^2 / ||W||^2 with
B = pc . W. With Wn = W / ||W||, cf = relu(pc . Wn)^2, so the C code compares relu(pc . Wn)
directly (same order, same threshold Th_learned, no division and no 64-bit square), the
amplitude is (pc . Wn) / ||W|| (Wall_rnorm) and the peel subtraction needs only Wn.

Next to each scale the headers carry the largest L1 sum the C code can meet
(WROT_ROW_L1_MAX, WPCA_L1_MAX, WALL_L1_MAX); flows.c checks with _Static_assert that its
32-bit sums cannot overflow for any input.
TH.h is not written: the integer flows.c has no per-template threshold.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run-files/, for npytoC_conv
from npytoC_conv import mask_Wall, to_numpy, write_shank_info_header

INT16_MAX = 2**15 - 1
INT32_MAX = 2**31 - 1
WALL_SHIFT = 11   # Wn in Q11 (|Wn| <= 1): with the PCs in Q7 in flows.c this gave the scores closest
                  # to the float version (Q14 with PCs in Q4: 98.7% of the float spikes, Q11/Q7: 99.6%)
IIR_SHIFT = 28    # IIR coefficients in Q28: |a1| = 2.81 needs 3 integer bits


def quantize(x, shift, dtype):
    """round(x * 2^shift) as dtype, with a range check"""
    q = np.round(np.asarray(x, dtype=np.float64) * 2.0**shift)
    lim = np.iinfo(dtype)
    assert q.min() >= lim.min and q.max() <= lim.max, \
        f"overflow {np.dtype(dtype).name}: [{q.min():.0f}, {q.max():.0f}] at shift {shift}"
    return q.astype(dtype)


def largest_shift(x, l1_axis, x_max=2**15, margin=2**24):
    """Largest shift s with |round(x*2^s)| <= INT16_MAX and every L1 sum along l1_axis
    times x_max (the largest int16 input it multiplies, |-32768|) <= INT32_MAX - margin
    (room for the rounding constant flows.c adds before shifting)."""
    x = np.asarray(x, dtype=np.float64)
    s = 0
    while True:
        q = np.abs(np.round(x * 2.0**(s + 1)))
        if q.max() > INT16_MAX or q.sum(axis=l1_axis).max() * x_max > INT32_MAX - margin:
            return s
        s += 1


def write_c_int_header(array_data, array_name, filename, src, ctype, comment=None, defines=None):
    """Flattens an integer array and writes it as a C header; `defines` (name -> value) are
    written as #define lines above the array."""
    flat = np.asarray(array_data).flatten()
    with open(filename, "w") as f:
        f.write(f"// Header file for {src}\n")
        if comment:
            f.write(f"// {comment}\n")
        f.write(f"#ifndef {array_name.upper()}_H\n")
        f.write(f"#define {array_name.upper()}_H\n\n")
        f.write("#include <stdint.h>\n\n")
        for name, (value, note) in (defines or {}).items():
            f.write(f"#define {name} {value}   // {note}\n")
        if defines:
            f.write("\n")
        f.write(f"const {ctype} {array_name}[{len(flat)}] = {{\n")
        for i, val in enumerate(flat):
            f.write(f"{int(val)}, ")
            if (i + 1) % 10 == 0:
                f.write("\n")
        f.write("\n};\n\n")
        f.write(f"#endif // {array_name.upper()}_H\n")
    print(f"Generated {filename} ({len(flat)} elements as {ctype}), size of: {flat.nbytes} bytes.")
    print(array_name, "max: ", flat.max(), "min: ", flat.min(), "type: ", flat.dtype,
          "dimensions: ", np.asarray(array_data).shape)


def get_iir_weights_int(result_dir):
    """3rd-order Butterworth high-pass (as npytoC_conv.get_iir_weights) in Q{IIR_SHIFT} int32."""
    fs, fc, order = 20000, 300, 3
    b, a = signal.butter(order, fc, btype='highpass', fs=fs)
    w = quantize(np.concatenate([b, a[1:]]), IIR_SHIFT, np.int32)
    print("IIR Weights", "max: ", w.max(), "min: ", w.min(), f"(Q{IIR_SHIFT})")
    path = os.path.join(result_dir, "iir_weights.h")
    with open(path, "w") as f:
        f.write(f"// Auto-generated IIR coefficients, high-pass Butterworth, order {order}, "
                f"fs {fs} Hz, cutoff {fc} Hz\n")
        f.write("#ifndef IIR_WEIGHTS_H\n#define IIR_WEIGHTS_H\n\n#include <stdint.h>\n\n")
        f.write(f"#define IIR_SHIFT {IIR_SHIFT}   // coefficient = value / 2^IIR_SHIFT\n\n")
        f.write("// [0..3] = b0..b3, [4..6] = a1..a3 (a0 = 1 is omitted)\n")
        f.write(f"const int32_t iir_weights[7] = {{{', '.join(str(int(v)) for v in w)}}};\n\n")
        f.write("#endif // IIR_WEIGHTS_H\n")
    print(f"Successfully generated {path} as an array. Size of: {w.nbytes} bytes.")


def export_per_shank_int(flow_dir, out_dir):
    """Integer version of npytoC_conv.export_per_shank (see the module docstring)."""
    flow_dir, out_dir = Path(flow_dir), Path(out_dir)
    shank_dirs = sorted(flow_dir.glob("shank_*"), key=lambda p: int(p.name.split("_")[1]))
    if not shank_dirs:
        raise FileNotFoundError(f"no shank_<N> folders in {flow_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ops_l = [np.load(d / "ops.npy", allow_pickle=True).item() for d in shank_dirs]
    Wall_l = [np.load(d / "Wall.npy") for d in shank_dirs]
    ids = [int(d.name.split("_")[1]) for d in shank_dirs]
    S = len(shank_dirs)
    nchan = np.array([W.shape[1] for W in Wall_l])
    K = np.array([W.shape[0] for W in Wall_l])
    C, NPCS = int(nchan.max()), Wall_l[0].shape[2]
    offset = np.concatenate([[0], np.cumsum(K)])
    nt_pca = to_numpy(ops_l[0]["wPCA"]).shape
    n_chan_bin = {int(o["n_chan_bin"]) for o in ops_l}
    assert len(n_chan_bin) == 1, f"the shank runs read .dat files with different channel counts: {n_chan_bin}"

    Wall_all = np.zeros((offset[-1], C, NPCS), dtype=np.float64)
    norm_all = np.zeros(offset[-1], dtype=np.float64)
    Wrot_all = np.zeros((S, C, C), dtype=np.float64)
    wPCA_all = np.zeros((S,) + nt_pca, dtype=np.float64)
    chanMap = np.full((S, C), -1, dtype=np.int64)

    for s, (d, ops, W) in enumerate(zip(shank_dirs, ops_l, Wall_l)):
        c, a, b = nchan[s], offset[s], offset[s + 1]
        print(f"--- {d.name}: {K[s]} templates, {c} channels")
        Wall_all[a:b, :c] = mask_Wall(W, ops)
        norm_all[a:b] = np.sqrt((W.astype(np.float64) ** 2).sum(axis=(1, 2)))   # unmasked, as Wall_nm
        Wrot = to_numpy(ops["Wrot"])
        assert Wrot.shape == (c, c), f"{d.name}: Wrot {Wrot.shape} vs {c} channels"
        Wrot_all[s, :c, :c] = Wrot
        wPCA_all[s] = to_numpy(ops["wPCA"])
        chanMap[s, :c] = np.asarray(ops["chanMap"])

    th_learned = sorted({float(o.get("Th_learned", 8.0)) for o in ops_l})
    print(f"Th_learned over shanks = {th_learned}  (flows.c compares relu(pc . Wn) against Th_learned)")
    assert norm_all.min() > 0, "a template has zero norm"

    # templates divided by their (unmasked) norm: |Wn| <= 1
    Wn = Wall_all / norm_all[:, None, None]
    Wall_q = quantize(Wn, WALL_SHIFT, np.int16)
    wall_l1 = int(np.abs(Wall_q.astype(np.int64)).sum(axis=(1, 2)).max())

    rnorm_shift = min(30, int(np.floor(np.log2(INT32_MAX * norm_all.min()))))
    rnorm_q = quantize(1.0 / norm_all, rnorm_shift, np.int32)

    wrot_shift = largest_shift(Wrot_all, l1_axis=2)     # sum over the input channels c
    Wrot_q = quantize(Wrot_all, wrot_shift, np.int16)
    wrot_l1 = int(np.abs(Wrot_q.astype(np.int64)).sum(axis=2).max())

    wpca_shift = largest_shift(wPCA_all, l1_axis=2)     # sum over the time samples
    wPCA_q = quantize(wPCA_all, wpca_shift, np.int16)
    wpca_l1 = int(np.abs(wPCA_q.astype(np.int64)).sum(axis=2).max())

    # how much the rounding changes the weights (relative to each array's largest value)
    for name, x, q, sh in (("Wall", Wn, Wall_q, WALL_SHIFT), ("Wrot", Wrot_all, Wrot_q, wrot_shift),
                           ("wPCA", wPCA_all, wPCA_q, wpca_shift)):
        err = np.abs(q / 2.0**sh - x).max() / np.abs(x).max()
        print(f"{name}: shift {sh}, largest rounding error {err:.1e} of the largest value")

    src = str(flow_dir)
    see = "shanks stacked, layout in shank_info.h"
    write_c_int_header(Wall_q, "Wall", out_dir / "Wall.h", src, "int16_t",
                       comment=f"shape (NCLU_ALL, NCHAN_MAX, NPCS) = {Wall_q.shape}, {see}; "
                               f"masked template / norm of the unmasked template",
                       defines={"WALL_SHIFT": (WALL_SHIFT, "value = Wall / 2^WALL_SHIFT"),
                                "WALL_L1_MAX": (wall_l1, "largest sum of |Wall| over one template")})
    write_c_int_header(rnorm_q, "Wall_rnorm", out_dir / "Wall_rnorm.h", src, "int32_t",
                       comment=f"shape (NCLU_ALL,) = {rnorm_q.shape}, {see}; 1 / norm of the unmasked template",
                       defines={"RNORM_SHIFT": (rnorm_shift, "value = Wall_rnorm / 2^RNORM_SHIFT")})
    write_c_int_header(Wrot_q, "Wrot", out_dir / "Wrot.h", src, "int16_t",
                       comment=f"shape (N_SHANKS, NCHAN_MAX, NCHAN_MAX) = {Wrot_q.shape}, {see}",
                       defines={"WROT_SHIFT": (wrot_shift, "value = Wrot / 2^WROT_SHIFT"),
                                "WROT_ROW_L1_MAX": (wrot_l1, "largest sum of |Wrot| over one row")})
    write_c_int_header(wPCA_q, "wPCA", out_dir / "wPCA.h", src, "int16_t",
                       comment=f"shape (N_SHANKS, NPCS, NT) = {wPCA_q.shape}, {see}",
                       defines={"WPCA_SHIFT": (wpca_shift, "value = wPCA / 2^WPCA_SHIFT"),
                                "WPCA_L1_MAX": (wpca_l1, "largest sum of |wPCA| over one PC")})
    write_shank_info_header(out_dir / "shank_info.h", src, ids, nchan, offset, chanMap, n_chan_bin.pop())


def main():
    # --- 1. Set your directory ---
    flow_dir = "/data/results/mS51_res/IIR/updated_clu/time/module/5400"   # the shank_<N> runs
    out_dir = "/data/spiking_algorithm/firmware/int"                       # next to the integer flows.c

    export_per_shank_int(flow_dir, out_dir)
    get_iir_weights_int(out_dir)


if __name__ == "__main__":
    main()
