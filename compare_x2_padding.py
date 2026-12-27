# Compare multiple-of-4 vs. multiple-of-16 reflect padding for FFD_NAF_U_Net_SR_X2.
import numpy as np
import onnxruntime as ort


def pad_reflect_to_multiple(img_chw, multiple):
    _, h, w = img_chw.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return img_chw.copy(), (h, w)
    padded = np.pad(
        img_chw,
        ((0, 0), (0, pad_h), (0, pad_w)),
        mode="reflect",
    )
    return padded, (h, w)


def calc_psnr(a, b, max_val=1.0):
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10((max_val ** 2) / mse)


def compare_padding(onnx_path="realSR_df2k_s72k7_naf_unet_2x.onnx", test_sizes=None):
    if test_sizes is None:
        test_sizes = [
            (70, 70),
            (72, 72),
            (100, 130),
            (227, 227),
        ]

    scale = 2
    rng = np.random.default_rng(0)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    for h, w in test_sizes:
        # 端のノイズ跳ねを抑えた滑らかな疑似画像 [3, H, W]
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        ch0 = np.broadcast_to(0.5 + 0.3 * np.sin(2.0 * np.pi * xx), (h, w))
        ch1 = np.broadcast_to(0.5 + 0.3 * np.cos(2.0 * np.pi * yy), (h, w))
        ch2 = 0.5 * (xx + yy)
        base = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
        noise = rng.normal(0.0, 0.02, size=base.shape).astype(np.float32)
        img = np.clip(base + noise, 0.0, 1.0)

        in_m4, _ = pad_reflect_to_multiple(img, 4)
        in_m16, _ = pad_reflect_to_multiple(img, 16)

        out_m4 = session.run([output_name], {input_name: in_m4[None, ...]})[0][0]
        out_m16 = session.run([output_name], {input_name: in_m16[None, ...]})[0][0]

        crop_m4 = out_m4[:, : h * scale, : w * scale]
        crop_m16 = out_m16[:, : h * scale, : w * scale]

        diff = np.abs(crop_m4 - crop_m16)
        inner_diff = diff[:, 8:-8, 8:-8]
        psnr_all = calc_psnr(crop_m4, crop_m16)
        psnr_inner = calc_psnr(crop_m4[:, 8:-8, 8:-8], crop_m16[:, 8:-8, 8:-8])

        print(
            f"orig=({h:3d},{w:3d}) | m4={in_m4.shape[1:]} m16={in_m16.shape[1:]} "
            f"| max_all={diff.max():.6e} psnr_all={psnr_all:.2f} dB "
            f"| max_inner={inner_diff.max():.6e} psnr_inner={psnr_inner:.2f} dB"
        )


if __name__ == "__main__":
    compare_padding()
