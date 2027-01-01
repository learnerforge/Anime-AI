# Prerequisites and known-good versions

The working engine is tested on Windows with the versions in the table below. The minimums keep the
Python and command-line interfaces usable. The known-good versions are the exact stack used for the
309-case test matrix documented in [`DATA.md`](DATA.md).

| Component | Supported minimum | Known-good version | Used by |
|---|---|---|---|
| Python | 3.11 | 3.11.9 | `engine/` scripts and test tools |
| FFmpeg | 6.0 | 9.1 | video assembly and audio/video inspection |
| ONNX Runtime | 1.18 | 1.24.4 with DirectML | ONNX model inference |
| DirectML | Windows 10 1903 | 1.15.2 | GPU execution through ONNX Runtime |
| NumPy | 1.26 | 2.4.6 | image, camera and quality-metric math |
| OpenCV | 4.8 | 5.1.0.95 (`opencv-headless`) | image and video operations |
| Pillow | 10.0 | 13.0.0 | PNG and frame handling |
| Git | 2.30 | current stable | source checkout and reproducible scripts |

The project does not require PyTorch or a cloud API. The model files are downloaded separately into
the working store described in [`DATA.md`](DATA.md). Windows users should make sure `ffmpeg` is on
`PATH` and that the DirectML provider can see the GPU before running the real-model test group.

## Quick checks

```bat
python --version
ffmpeg -version
python engine\tools\testcases.py
```

The last command runs the synthetic gate and does not need model files or a GPU. Add `--real` after
the model store is populated to run the integration cases.
