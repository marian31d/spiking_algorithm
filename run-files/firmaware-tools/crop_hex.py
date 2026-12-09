"""
Crop one batch of samples out of a hex file of the data, for the bare-metal flows.c
(firmware/float/flows.c, HOST_IO=0), and write a summary of the batch.

Hex format, as flows.c reads it with bm_load_hex_file: frames of NCHAN int16 channels
(little endian), frame after frame, each byte as two hex digits on its own line.
A frame is the first NCHAN channels of one .dat sample; NCHAN comes from the dataset's
shank_info.h. The output is always in this format.

Input: every byte as two hex digits followed by a space or a line break (3 characters per
byte, e.g. "9b 02 db ..." or one byte per line); the script jumps straight to the batch, so
the file can be any size. A sample in the input holds all NCHAN_BIN channels (hex of the
whole .dat) or only the first NCHAN, see IN_HEX_ALL_CHANNELS. Other layouts ('#' comments,
several spaces) are read only for files below SLOW_MAX_BYTES, by scanning the whole file.

Set the batch below and run:  python crop_hex.py
Writes next to IN_HEX (or into OUT_DIR):
  <dataset>_s<start>_n<samples>_hex.txt       the batch
  <dataset>_s<start>_n<samples>_summary.txt   start sample, number of samples, date, dataset, ...
                                              and the flows.c flags for this batch
"""
import re
from datetime import datetime
from pathlib import Path

import numpy as np

# ---------------- batch (edit here) ----------------
DATASET = "ms51"            # ms51 | mp79 | mds2
IN_HEX = "/data/mS51/dat/mS51_49/mS51_49.hex"               # path of the hex file of the data
IN_HEX_START = 0            # .dat sample of the first frame in IN_HEX (0 = start of the .dat, 108000000 = 5400 s)
IN_HEX_ALL_CHANNELS = True  # True: IN_HEX has all NCHAN_BIN channels of every sample (hex of the whole .dat);
                            # False: only the first NCHAN (the format flows.c reads)
BATCH_START = 108000000     # .dat sample of the first frame of the batch
N_SAMPLES = 10000            # samples (frames) in the batch
OUT_DIR = "/data/spiking_algorithm/run-files/firmaware-tools"              # None: the folder of IN_HEX
CHECK_DAT = True            # compare the batch with the .dat (confirms IN_HEX_START, IN_HEX_ALL_CHANNELS and DATASET)
# ---------------------------------------------------

FS = 20000
ROOT = Path("/data/spiking_algorithm")
DATASETS = {   # .dat file, folder with the per-shank headers
    "ms51": ("/data/mS51/dat/mS51_49/mS51_49.dat", ROOT / "ms51/pershank"),
    "mp79": ("/data/mP79/dat/mP79_17/mP79_17.dat", ROOT / "mp79/pershank"),
    "mds2": ("/data/mDS2/dat/mDS2_02/mDS2_02.dat", ROOT / "mds2/pershank"),
}
HEX_LINES = np.array([list(f"{b:02x}\n".encode()) for b in range(256)], np.uint8)   # byte -> "xx\n"
SLOW_MAX_BYTES = 10**9      # files in other layouts are scanned whole: only up to this size


def header_define(path, name):
    """Value of '#define <name> <int>' in a C header."""
    m = re.search(rf"^#define {name} (\d+)", Path(path).read_text(), re.M)
    if not m:
        raise ValueError(f"{path} has no {name}: regenerate it with npytoC_conv.py (per_shank=True)")
    return int(m.group(1))


def read_hex(path, first, n):
    """Bytes first .. first+n-1 of a hex text file (fewer if the file ends before),
    and the number of bytes in the whole file."""
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        head = f.read(300)
        head = head[:len(head) - len(head) % 3]
        if size % 3 == 0 and head and re.fullmatch(rb"(?:[0-9a-fA-F]{2}[ \n])+", head):
            # two hex digits + a space or line break: every byte is 3 characters, seek straight to the batch
            f.seek(3 * first)
            text = f.read(3 * n)
            if not text[2::3].translate(None, b" \n"):
                return bytes.fromhex(text.decode("ascii")), size // 3
    if size > SLOW_MAX_BYTES:
        raise ValueError(f"{path} does not have 3 characters per byte (two hex digits + a space or line break); "
                         f"files in other layouts are scanned whole, which is only done below {SLOW_MAX_BYTES} bytes")
    # any other layout: whitespace-separated hex bytes, '#' starts a comment
    out, total = bytearray(), 0
    with open(path) as f:
        for line in f:
            for tok in line.split("#", 1)[0].split():
                if first <= total < first + n:
                    out.append(int(tok, 16))
                total += 1
    return bytes(out), total


def crop_hex(dataset, in_hex, in_hex_start, batch_start, n_samples, out_dir=None, check_dat=True,
             in_hex_all_channels=False):
    if dataset not in DATASETS:
        raise ValueError(f"DATASET must be one of {list(DATASETS)}, got {dataset!r}")
    if in_hex is None:
        raise ValueError("set IN_HEX to the hex file of the data")
    if n_samples <= 0:
        raise ValueError("N_SAMPLES must be positive")
    in_hex = Path(in_hex)
    dat, hdr_dir = DATASETS[dataset]
    nchan = header_define(hdr_dir / "shank_info.h", "NCHAN")
    nchan_bin = header_define(hdr_dir / "shank_info.h", "NCHAN_BIN")
    in_ch = nchan_bin if in_hex_all_channels else nchan
    in_frame = 2 * in_ch                     # bytes per sample in IN_HEX
    frame = 2 * nchan                        # bytes per sample in the output: the first NCHAN channels
    offset = batch_start - in_hex_start      # samples into IN_HEX
    if offset < 0:
        raise ValueError(f"BATCH_START {batch_start} is before IN_HEX_START {in_hex_start}")

    data, total = read_hex(in_hex, offset * in_frame, n_samples * in_frame)
    frames_in_file, rest = divmod(total, in_frame)
    last_in_file = in_hex_start + frames_in_file - 1
    if offset + n_samples > frames_in_file:
        raise ValueError(f"{in_hex} holds .dat samples {in_hex_start} .. {last_in_file} "
                         f"({frames_in_file} samples); the batch needs up to {batch_start + n_samples - 1}")

    out_dir = Path(out_dir) if out_dir else in_hex.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{dataset}_s{batch_start}_n{n_samples}"
    out_hex = out_dir / f"{name}_hex.txt"
    data = np.frombuffer(data, np.uint8).reshape(n_samples, in_frame)[:, :frame]   # keep the first NCHAN channels
    HEX_LINES[data].tofile(out_hex)

    x = np.ascontiguousarray(data).view("<i2")   # (n_samples, nchan)
    if check_dat:
        d = np.memmap(dat, np.int16, "r").reshape(-1, nchan_bin)
        if np.array_equal(d[batch_start:batch_start + n_samples, :nchan], x):
            check = "the batch matches the .dat at the start sample"
        else:
            check = "the batch DOES NOT match the .dat at the start sample (check IN_HEX_START, IN_HEX_ALL_CHANNELS and DATASET)"
    else:
        check = "not checked against the .dat"

    def hms(sample):
        s = sample / FS
        return f"{s:.4f} s ({int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:06.3f})"

    summary = [
        ("date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("dataset", dataset),
        (".dat file", f"{dat} ({nchan_bin} channels per sample)"),
        ("headers", f"{hdr_dir} (shank_info.h: NCHAN {nchan}, NCHAN_BIN {nchan_bin})"),
        ("sample layout", f"output: first {nchan} channels of the .dat, int16 little endian, {frame} bytes; "
                          f"input hex: {in_ch} channels, {in_frame} bytes"),
        ("sampling rate", f"{FS} Hz"),
        ("input hex", str(in_hex)),
        ("input hex samples", f"{frames_in_file}: .dat samples {in_hex_start} .. {last_in_file}"
                              + (f" (+ {rest} bytes of a partial sample at the end)" if rest else "")),
        ("start sample", f"{batch_start} (.dat sample; {offset} into the input hex)"),
        ("start time", hms(batch_start)),
        ("number of samples", f"{n_samples} ({1000 * n_samples / FS:g} ms)"),
        ("end sample", f"{batch_start + n_samples - 1} (last sample of the batch), {hms(batch_start + n_samples - 1)}"),
        ("output hex", f"{out_hex} ({n_samples * frame} bytes, one per line)"),
        ("value range", f"{int(x.min())} .. {int(x.max())} (int16)"),
        ("check", check),
        ("flows.c flags", f"-I {hdr_dir} -DSTART_SAMPLE={batch_start}u -DN_SAMPLES={n_samples}u "
                          f"-DIN_FILE='\"app_src_dir/{out_hex.name}\"'  (spike times come out as .dat samples)"),
    ]
    text = "".join(f"{k + ':':<19} {v}\n" for k, v in summary)
    out_sum = out_dir / f"{name}_summary.txt"
    out_sum.write_text(text)
    print(text + f"summary saved to {out_sum}")
    return out_hex, out_sum


if __name__ == "__main__":
    crop_hex(DATASET, IN_HEX, IN_HEX_START, BATCH_START, N_SAMPLES, OUT_DIR, CHECK_DAT, IN_HEX_ALL_CHANNELS)
