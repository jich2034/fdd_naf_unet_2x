# Verify numerical consistency and CPU latency between ONNX Runtime and OpenVINO (2x).
import time
import numpy as np
import onnxruntime as ort
import openvino as ov


def verify_onnx_vs_openvino_x2(
    onnx_path="realSR_df2k_s72k7_naf_unet_2x.onnx",
    test_shapes=None,
    atol=1e-4,
):
    if test_shapes is None:
        test_shapes = [
            (1, 3, 72, 72),
            (1, 3, 80, 80),
            (1, 3, 240, 240),
            (1, 3, 256, 256),
        ]

    scale = 2
    rng = np.random.default_rng(0)

    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_in = ort_session.get_inputs()[0].name
    ort_out_name = ort_session.get_outputs()[0].name

    core = ov.Core()
    print(f"OpenVINO version: {ov.__version__}")

    for shape in test_shapes:
        n, c, h, w = shape
        x = rng.random(shape, dtype=np.float32)

        t0 = time.perf_counter()
        ort_out = ort_session.run([ort_out_name], {ort_in: x})[0]
        ort_ms = (time.perf_counter() - t0) * 1000.0

        ov_model = core.read_model(onnx_path)
        ov_model.reshape({0: ov.PartialShape([n, c, h, w])})
        compiled = core.compile_model(
            ov_model,
            "CPU",
            config={
                "INFERENCE_PRECISION_HINT": "f32",
                "PERFORMANCE_HINT": "LATENCY",
            },
        )
        req = compiled.create_infer_request()

        # ウォームアップ 1 回後に計測
        req.infer({0: x})
        t1 = time.perf_counter()
        ov_res = req.infer({0: x})
        ov_ms = (time.perf_counter() - t1) * 1000.0
        ov_out = list(ov_res.values())[0]

        expected_shape = (n, c, h * scale, w * scale)
        assert ov_out.shape == expected_shape, (
            f"形状不一致: got={ov_out.shape}, expected={expected_shape}"
        )

        diff = np.abs(ort_out - ov_out)
        max_diff = float(diff.max())
        mean_diff = float(diff.mean())
        status = "OK" if max_diff <= atol else "CHECK"
        print(
            f"[{status}] {shape} -> {ov_out.shape} "
            f"| max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e} "
            f"| ORT={ort_ms:.2f} ms, OV_CPU={ov_ms:.2f} ms"
        )


if __name__ == "__main__":
    verify_onnx_vs_openvino_x2()
