from pathlib import Path
import tifffile

# ---- Settings ----

superdir = Path('C:/Users/ah-pc/Documents/tmp-2p/ER3d-ASAP7/260928/fly1/fly1-002-pv-notiffs')


SRC = superdir.joinpath('fly1-002_Cycle00001_Ch2_000001.ome.tif')
OUT_PREFIX = 'fly1-002'          # new session name used in the output filenames
OUT_DIR = SRC.parent / OUT_PREFIX
N_Z = None                       # planes per cycle.
                                 #   None = infer: use the file's Z axis if it has one,
                                 #   otherwise treat the whole file as ONE cycle (1-plane t-series).
                                 #   Set an integer for a z-stack time series saved as a plain stack.
# ------------------

OUT_DIR.mkdir(exist_ok=True)

with tifffile.TiffFile(SRC) as tif:
    s = tif.series[0]
    print(f'Input: shape={s.shape}, axes={s.axes}, dtype={s.dtype}')

    if 'C' in s.axes:
        raise ValueError(f"File has a channel axis ({s.axes}); this script assumes a single channel.")

    pages = s.pages
    n_images = len(pages)

    n_z = N_Z
    if n_z is None:
        if 'Z' in s.axes:
            n_z = s.shape[s.axes.index('Z')]
        else:
            n_z = n_images           # single-plane t-series: one cycle holds every image

    if n_images % n_z != 0:
        raise ValueError(f"{n_images} images is not divisible by {n_z} planes per cycle.")

    for i, page in enumerate(pages):
        cycle = i // n_z + 1         # volume / cycle number
        plane = i % n_z + 1          # image number within the cycle (last field)

        name = f'{OUT_PREFIX}_Cycle{cycle:05d}_Ch2_{plane:06d}.ome.tif'
        tifffile.imwrite(OUT_DIR / name, page.asarray(), metadata={'axes': 'YX'})

print(f'Wrote {n_images} files ({n_images // n_z} cycle(s) x {n_z} planes) to {OUT_DIR}')