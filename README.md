# FFD_NAF_U_Net_SR_X2 (2x Super-Resolution)

Export and inference scripts for the PyTorch 2x super-resolution model (FFD_NAF_U_Net_SR_X2), designed to share a single exported ONNX model across ONNX Runtime, OpenVINO (CPU), and MATLAB R2026a.

## Model Specifications

| Item | Value |
| :--- | :--- |
| Model class | `FFD_NAF_U_Net_SR_X2` (`in_channels=3`, `out_channels=3`, `features=64`) |
| Scale factor | `2x` (e.g., `72x72` -> `144x144`) |
| Stem / Tail | `PixelUnshuffle (×2)` (`12×36×36`) / `PixelShuffle (×4)` (`3×144×144`) |
| Bottleneck channels | `128` (`128×18×18` for a `72×72` input) |
| Blocks per stage | `6` (encoder) / `4` (bottleneck) / `6` (decoder) `LargeKernelBlock`s |
| Depthwise kernel size | `k=7` in `LargeKernelBlock` |
| Normalization / Gating | `GroupNorm(num_groups=4)` (`LayerNorm2d`) + `SimpleGate` + Channel Attention |
| Input / Output range | `float32`, `[0.0, 1.0]` (`torch.clamp` exported as ONNX `Clip`) |
| Input / Output names | `input_img` / `output_img` (`NCHW`, dynamic `batch_size`, height, width) |
| ONNX opset | `14` (`do_constant_folding=True`) |
| Exported ONNX | `realSR_df2k_s72k7_naf_unet_2x.onnx` |

## Architecture

### FFD_NAF_U_Net_SR_X2
```mermaid
flowchart TB
    classDef io fill:#f3f4f6,stroke:#4b5563,stroke-width:2px,color:#111827,font-weight:bold;
    classDef resize fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef conv fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef block fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#7c2d12,font-weight:bold;
    classDef bottle fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d,font-weight:bold;
    classDef op fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12,font-weight:bold;
    classDef skip fill:#f8fafc,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:4 3,color:#334155;

    subgraph Row1["Encoder & Bottleneck"]
        direction LR
        In["Input (LQ)<br/>3×72×72"]:::io
        Unshuf["PixelUnshuffle (×2)<br/>12×36×36"]:::resize
        Head["Head (Conv3×3 ×2)<br/>64×36×36"]:::conv
        Enc["Encoder<br/>LargeKernelBlock ×6<br/>64×36×36"]:::block
        Down["Downsample (s=2)<br/>128×18×18"]:::resize
        Bot["Bottleneck<br/>LargeKernelBlock ×4<br/>128×18×18"]:::bottle

        In --> Unshuf --> Head --> Enc --> Down --> Bot
    end

    subgraph Row2["Decoder & Upsampling Tail"]
        direction LR
        FromBot["From Bottleneck<br/>128×18×18"]:::skip
        Up["Upsample + Interp<br/>64×36×36"]:::resize
        SkipEnc["U-Net Skip<br/>from Encoder (64ch)"]:::skip
        Cat(("©<br/>Concat")):::op
        DecConv["Conv 1×1<br/>64×36×36"]:::conv
        Dec["Decoder<br/>LargeKernelBlock ×6<br/>64×36×36"]:::block
        Tail["Tail (Conv3×3 ×2)<br/>48×36×36"]:::conv
        Shuf["PixelShuffle (×4)<br/>3×144×144"]:::resize
        SkipIn["Global Skip<br/>from Input (LQ)"]:::skip
        BaseUp["Bilinear Interp (×2)<br/>3×144×144"]:::resize
        Add(("⊕<br/>Add")):::op
        Out["Output (SR)<br/>3×144×144"]:::io

        FromBot --> Up --> Cat --> DecConv --> Dec --> Tail --> Shuf --> Add --> Out
        SkipEnc -.-> Cat
        SkipIn -.-> BaseUp --> Add
    end

    Row1 --> Row2
```

### LargeKernelBlock Structure
```mermaid
flowchart TB
    classDef io fill:#f3f4f6,stroke:#4b5563,stroke-width:1.5px,color:#111827,font-weight:bold;
    classDef conv fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef norm fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f;
    classDef gate fill:#f3e8ff,stroke:#9333ea,stroke-width:1.5px,color:#581c87;
    classDef op fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12,font-weight:bold;
    classDef skip fill:#f8fafc,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:4 3,color:#334155;

    subgraph Part1["Spatial Mixing & Gating"]
        direction LR
        X["Input x<br/>(C ch)"]:::io
        DW["DWConv k×k<br/>(X2: k=7, X4: k=5)"]:::conv
        LN1["LN"]:::norm
        C1["Conv 3×3<br/>(2C ch)"]:::conv
        LN2["LN"]:::norm
        SG["SimpleGate<br/>(C ch)"]:::gate

        X --> DW --> LN1 --> C1 --> LN2 --> SG
    end

    subgraph Part2["Channel Attention & Residual"]
        direction LR
        FromSG["From SimpleGate<br/>(C ch)"]:::skip
        CA["Channel Attention<br/>(GAP → Conv1×1 → SG → Conv1×1 → Sigmoid)"]:::gate
        C2["Conv 3×3<br/>(C ch)"]:::conv
        LN3["LN"]:::norm
        SkipX["Residual Skip<br/>from Input x (C ch)"]:::skip
        Add(("⊕<br/>Add")):::op
        Y["Output<br/>(C ch)"]:::io

        FromSG --> CA --> C2 --> LN3 --> Add --> Y
        SkipX -.-> Add
    end

    Part1 --> Part2
```

> `LN`: `LayerNorm2d` (implemented internally with `GroupNorm(num_groups=4)`).

## Visual Comparison

Evaluated with `realSR_df2k_s72k7_naf_unet_2x.onnx` on `test/face_13.png` (output size: `390 × 390`, PSNR: `33.93 dB` vs. Bicubic 2x).

| Input (LQ) | Output (U-Net SR 2x, `390 × 390`) |
| :---: | :---: |
| <img src="test/face_13.png" alt="LQ face_13" width="320" /> | <img src="test/face_13_SR2x.png" alt="SR 2x face_13" width="320" /> |

## Directory Structure

```text
2x/
|-- train_2x_real_sr.py                 # Model definition (FFD_NAF_U_Net_SR_X2)
|-- verify_onnx_x2.py                   # PyTorch vs. ONNX Runtime numerical check
|-- compare_x2_padding.py               # Multiple-of-4 vs. multiple-of-16 padding comparison
`-- verify_x2_onnx_openvino.py          # ONNX Runtime vs. OpenVINO CPU verification & timing
```

## Setup

```bat
pip install torch onnx onnxruntime openvino==2026.1.0 opencv-python numpy
```

## Usage

### 1. Export to ONNX

```bat
python export_unet_x2_to_onnx.py
```

### 2. Verify PyTorch vs. ONNX Runtime

```bat
python verify_onnx_x2.py
python compare_x2_padding.py
python verify_x2_onnx_openvino.py
```

### 3. Run OpenVINO CPU Inference

```bat
python test_openvino_fixed_no_patch.py
```

## Notes & Constraints

* **Input size divisibility constraints**: Because the initial `PixelUnshuffle` layer uses `downscale_factor=4`, both the input height and width must be **multiples of 4**. For multi-scale inference, reflect-pad the input to a **multiple of 16** before running inference, then crop the output back to `original_size × 4`.
* **OpenVINO version and device**: Verified with `openvino==2026.1.0` on `"CPU"` (`2026.4.1` can crash during `model.reshape()` on some environments). Because OpenVINO's `"GPU"` plugin targets Intel GPUs, specify `"CPU"` on systems equipped with NVIDIA GPUs.
* **MATLAB R2026a interoperability**: The exported `opset_version=14` ONNX model can be shared directly by loading it with `importONNXFunction` using `'InputDataPermutation', 'none'` and `'OutputDataPermutation', 'none'`.

## Verification & Benchmark

### ONNX Runtime vs. OpenVINO CPU (`2026.1.0`)

| Input Shape | Output Shape | `max_diff` | `mean_diff` | ORT CPU | OpenVINO CPU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `(1, 3, 72, 72)` | `(1, 3, 144, 144)` | `3.457069e-06` | `6.618738e-08` | `28.30 ms` | `19.43 ms` |
| `(1, 3, 80, 80)` | `(1, 3, 160, 160)` | `4.768372e-06` | `6.709888e-08` | `27.85 ms` | `21.98 ms` |
| `(1, 3, 240, 240)` | `(1, 3, 480, 480)` | `1.019239e-05` | `6.269595e-08` | `244.70 ms` | `179.00 ms` |
| `(1, 3, 256, 256)` | `(1, 3, 512, 512)` | `9.357929e-06` | `6.619639e-08` | `285.80 ms` | `227.11 ms` |

## Pretrained ONNX Model

Place `realSR_df2k_s72k7_naf_unet_2x.onnx` inside `2x/` before running verification or inference scripts.

* **Google Drive **: `https://drive.google.com/file/d/1XxBqGiWNe0sSNXdEHAuVcfmMZgWHtv3p/view?usp=sharing`
* **SHA-256**: `b1c189de14bed5d2133d91be3e9733f25593aa3d8280f18899dbec4feb008629`

## License

* **Repository code**: Licensed under the MIT License (see `LICENSE`). Training checkpoints (`.pth`, `.ckpt`) are not distributed in this repository.
* **Published ONNX models (`.onnx`)**: Trained on `DIV2K` and `Flickr2K`. Because `DIV2K` is restricted to **academic research purposes only**, please use the published `.onnx` models for academic research and non-commercial purposes only, in accordance with both datasets' terms.
* **Dataset (`DIV2K`)**: Not included in this repository. Made available for **academic research purposes only**; copyright for all images belongs to their original owners. Users must obtain the dataset separately from the official distribution page and follow its terms.
* **Dataset (`Flickr2K`)**: Not included in this repository. Images were collected via the Flickr API, and copyright belongs to their original owners. Users must obtain the dataset separately from the official distribution page (`LimBee/NTIRE2017`) and comply with its terms.

## References

* Eirikur Agustsson and Radu Timofte, *"NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study,"* CVPR Workshops 2017 (DIV2K).
* Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, and Kyoung Mu Lee, *"Enhanced Deep Residual Networks for Single Image Super-Resolution,"* CVPR Workshops 2017 (Flickr2K).
* Liangyu Chen, Xiaojie Chu, Xiangyu Zhang, and Jian Sun, *"Simple Baselines for Image Restoration,"* ECCV 2022 (NAFNet, conceptual inspiration for `SimpleGate` and channel attention).
* Olaf Ronneberger, Philipp Fischer, and Thomas Brox, *"U-Net: Convolutional Networks for Biomedical Image Segmentation,"* MICCAI 2015 (U-Net).
