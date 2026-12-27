# Test full-image OpenVINO CPU inference with multiple-of-16 padding (2x).
import os
import cv2
import numpy as np
import openvino as ov
import time

def test_fixed_full_inference(image_path, onnx_path="mymodel.onnx"):
    if not os.path.exists(onnx_path):
        print(f"❌ ONNXファイルが見つかりません: {onnx_path}")
        return

    # 🌟 モデルの超解像倍率 (x2専用モデルなので2)
    SCALE_FACTOR = 2

    # 1. OpenVINOの初期化
    core = ov.Core()
    model = core.read_model(onnx_path)
    
    # 2. 実画像の読み込み（オリジナル解像度を完全に維持）
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"❌ 画像が見つかりません: {image_path}")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h_orig, w_orig, _ = img_rgb.shape
    
    # 🌟 U-Net型マルチスケールのための「8の倍数」安全丸めガード
    h_pad = (8 - h_orig % 8) % 8
    w_pad = (8 - w_orig % 8) % 8
    if h_pad != 0 or w_pad != 0:
        img_padded = cv2.copyMakeBorder(img_rgb, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
    else:
        img_padded = img_rgb.copy()
    h, w, _ = img_padded.shape

    # 🌟 入力サイズ [1, 3, H, W] でモデル形状を一発固定
    print(f"🔧 OpenVINOモデルの形状を入力サイズ（{w}x{h}）に最適化中...")
    model.reshape({0: ov.PartialShape([1, 3, h, w])})
    
    # GPU高精度（FP32）モードでコンパイル
    #compiled_model = core.compile_model(model, "GPU", config={"INFERENCE_PRECISION_HINT": "f32"})
    compiled_model = core.compile_model(model, "CPU")
    infer_request = compiled_model.create_infer_request()

    # [1, 3, H, W] へのTensor変換
    input_img = img_padded.transpose(2, 0, 1).astype(np.float32) / 255.0
    input_img = np.expand_dims(input_img, axis=0)

    print(f"🖼️ 特化型モデルで画像丸ごと一発推論中... (GPUフルパワーモード)")
    start_time = time.time()
    
    # 一括推論（分割ループなし）
    outputs = infer_request.infer({0: input_img})
    
    end_time = time.time()
    print(f"⚡ 推論完了！ 処理時間: {(end_time - start_time) * 1000:.2f} ms")

    # 3. 後処理とバグガード
    output_tensor = list(outputs.values())[0]
    if len(output_tensor.shape) == 4:
        output_tensor = np.squeeze(output_tensor, axis=0)
        
    # GPUの数値暴れ対策
    if np.isnan(output_tensor).any() or np.isinf(output_tensor).any():
        output_tensor = np.nan_to_num(output_tensor, nan=0.0, posinf=1.0, neginf=0.0)
        
    output_img = output_tensor.transpose(1, 2, 0)

    # 🌟【最重要修正】出力画像は2倍になっているため、切り落とすサイズも正確に2倍にする！
    h_target = h_orig * SCALE_FACTOR
    w_target = w_orig * SCALE_FACTOR
    output_img_trimmed = output_img[0:h_target, 0:w_target, :]
    
    output_img_clipped = np.clip(output_img_trimmed, 0.0, 1.0) * 255.0
    output_img_uint8 = output_img_clipped.astype(np.uint8)
    output_bgr = cv2.cvtColor(output_img_uint8, cv2.COLOR_RGB2BGR)

    # 結果の保存
    output_path = "IMG_0759_Deblur_best.png"
    cv2.imwrite(output_path, output_bgr)
    print(f"🎉 継ぎ目なしの最強2倍超解像HD画像 '{output_path}' を保存しました！")
    print(f"💡 出力解像度: {w_target} x {h_target} (元のサイズ: {w_orig} x {h_orig})")

if __name__ == '__main__':
    # 🌟 テストしたい画像のパスを指定してください
    TEST_IMAGE_PATH = "IMG_0759_Deblur.jpg" 
    
    if os.path.exists(TEST_IMAGE_PATH):
        test_fixed_full_inference(TEST_IMAGE_PATH, onnx_path="naflk_unet_realSR_2x_df2k_best.onnx")
    else:
        print(f"⚠️ {TEST_IMAGE_PATH} を配置するか、実際の画像パスに書き換えてください。")
