# AFMtools

Python tools for opening, processing and plotting atomic force microscopy (AFM) data from **Bruker** and **Asylum Research** instruments: topography images, PeakForce QNM force maps and force–distance curves.

Everything is plain Python, built on numpy, scipy and matplotlib. It runs on macOS, Linux and Windows and does not need Bruker's Windows-only `nanoscope` module or any vendor software.

## What it can do

| Data | Files | Module |
|---|---|---|
| Bruker images (tapping, contact, PeakForce QNM …): every channel in physical units | `.spm`, `.000`–`.999` | `BrukerFiles` |
| Bruker PeakForce Capture: height image plus the force curve at every pixel | `.pfc` | `BrukerFiles`, `PeakForceTools` |
| PeakForce force-map analysis: adhesion, jump-in and pull-off, work of adhesion, onset of repulsion | output of `PeakforceImport` | `PeakForceTools`, `PeakForceImageTools` |
| Asylum force maps (raw Z sensor and deflection) | `.ARDF` | `load_ardf` |
| Force curve processing: split approach and retract, remove baseline, find optical sensitivity, convert to force vs separation | any Z / deflection arrays | `ForceCurveFuncs` |
| Single-molecule pull-off detection and worm-like chain model | force vs separation curves | `ForceCurveFitting` |
| Image processing: line flattening, Ra, Rq, skewness, kurtosis, plots with scale bars | 2D arrays | `ImageFuncs` |
| Droplet / meniscus force maps from Asylum data | `.ARDF` | `dropletviewer`, `ForceMapHandling` |

## Installation

AFMtools is a folder of modules rather than an installable package. Clone it and add the folder to your Python path:

```bash
git clone https://github.com/igresh/AFMtools.git
```

```python
import sys
sys.path.append('/path/to/AFMtools')
```

Requirements:

```bash
conda create -n afmtools python numpy">=2" scipy matplotlib pandas ipykernel
conda activate afmtools
pip install matplotlib-scalebar
```

numpy 2 or later is needed (`processForceMap` uses `np.trapezoid`). `matplotlib-scalebar` is only used by `ImageFuncs` for the scale bars in its plots.

## Quick start

### Bruker images (`.spm`, `.000`)

```python
import BrukerFiles as bf

f = bf.NanoscopeFile('sample.0_00000.spm')
print(f.channel_names)          # ['Height Sensor', 'Amplitude', 'Phase', 'T-R Correlation']

height = f.channel('Height Sensor')
height.data                     # 2D numpy array, in height.z_unit ('nm')
height.scan_size, height.xy_unit  # (5.0, 5.0), 'µm'
height.metadata                 # dict with ScanSize, ScanPoints, Type, direction, z unit, xy unit
```

To load every channel at once, use `bf.load_spm(path)`. It returns `{channel_index: {'image': array, 'metadata': dict}}`.

### Flatten an image and measure roughness

```python
import ImageFuncs

flat = ImageFuncs.flatten(height.data, order=1)   # remove offset and tilt from each scan line
ImageFuncs.calculate_Rq(flat), ImageFuncs.calculate_Ra(flat)
ImageFuncs.plot_AFM(flat, height.metadata, zunit='nm')  # image with scale bar and roughness values
```

### Bruker PeakForce Capture (`.pfc`)

Open a file directly:

```python
pfc = bf.PeakForceCaptureFile('sample.000.pfc')
pfc.image_channel.data                 # height image (nm)
curves = pfc.force_separation_curves() # shape (n_pixels, 4, 128):
                                       # separation & force for approach, then retract (nm, nN)
pfc.spring_constant, pfc.deflection_sensitivity
```

Or run the full force-map pipeline. It writes numpy and CSV files to `Output/<file name>/`, then draws a summary figure:

```python
from PeakForceTools import PeakforceImport, processForceMap
from PeakForceImageTools import plot_images_summary

PeakforceImport('Input/sample.000.pfc', output_dir='Output')  # image.npy, qnmcurves.npy, values.csv
processForceMap('Output/sample.000')                          # adhesion, jump-in, work of adhesion, ...
plot_images_summary('sample.000', dir='Output', force_curve_pos=(128, 128))
```

### Asylum force maps (`.ARDF`)

```python
import load_ardf, ForceCurveFuncs

[[zsensor, deflection, _], metadict] = load_ardf.ardf2hdf5('map.ARDF')
extends_xy, retracts_xy, extends_force, retracts_force = ForceCurveFuncs.process_zpos_vs_defl(
    zsensor, deflection, metadict)
```

`process_zpos_vs_defl` has options for how the optical sensitivity is found, what to do with failed curves, and how to choose the constant-compliance region. See its docstring for details.

## Examples

- [`Example notebooks/peakforce/`](Example%20notebooks/peakforce): the PeakForce workflow on any OS. `DataImport.ipynb` converts every `<sample>/Raw/*.pfc` file into `<sample>/Processed/` and calculates the force maps. `ImageGenerator.ipynb` makes summary and comparison figures in `Comp/`.
- [`Examples/PeakForceHandling/`](Examples/PeakForceHandling): older Windows versions of those notebooks, plus `Inspector`, which browses force curves pixel by pixel.
- [`Examples/ForceMapHandling.py`](Examples/ForceMapHandling.py): a worked script for detecting droplets and bubbles in an Asylum force map.

## Notes on the Bruker reader

`BrukerFiles` was checked against output from Bruker's own `nanoscope` module. Image channels from 72 tapping-mode `.spm` files agree to within one part in 10⁷. PeakForce Capture force curves from 10 files agree sample for sample, apart from float16 rounding.

- Force curves are only read from **PeakForce Capture** files. Files that hold force curves from other modes (force volume, single force ramps) still open, but only their images are read. `PeakForceCaptureFile` refuses them with an explanation.
- The comparison against Bruker's software used 2 kHz PeakForce data. For other PeakForce frequencies, the conversion of the header's *Sync Distance* into curve samples is inferred from the data rather than from Bruker's code.
- On macOS, files in iCloud Drive that have not been downloaded yet are fetched when opened, which can be slow. `bf.is_cloud_only(path)` tells you in advance.

## Modules

| Module | Contents |
|---|---|
| `BrukerFiles.py` | Bruker NanoScope reader: `NanoscopeFile`, `PeakForceCaptureFile`, `open_spm`, `load_spm` |
| `PeakForceTools.py` | `PeakforceImport` (`.pfc` → numpy files) and `processForceMap` (per-pixel force-curve metrics) |
| `PeakForceImageTools.py` | Plots for the output of `processForceMap` |
| `ForceCurveFuncs.py` | General force-curve processing pipeline (`process_zpos_vs_defl`) and its building blocks |
| `ForceCurveFitting.py` | Single-molecule pull-off detection and the worm-like chain model |
| `ForceCurveVisualisation.py` | Plot all curves in a dataset; QC video of curves with fits overlaid (needs ffmpeg) |
| `ImageFuncs.py` | Flattening, roughness statistics and image plotting |
| `load_ardf.py` | Reader for Asylum `.ARDF` force-map files |
| `dropletviewer.py`, `ForceMapHandling.py` | Droplet and meniscus analysis of Asylum force maps |
| `Utility.py` | Helpers: a debug plotter, and pairing of Asylum Z-sensor / deflection text exports |

## Authors

Isaac Gresham, with contributions from Seamus Lilley (droplet and meniscus force-map analysis).
