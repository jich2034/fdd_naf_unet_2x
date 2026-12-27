# Run CPU super-resolution inference with ONNX Runtime for FFD_NAF_U_Net_SR_X2.
import os
import time
import cv2
import numpy as np
import onnxruntime as ort

def run_onnx_inference(onnx_path, input_image_path, output_image_path):
    """
    🌟 【48x48特化・2倍U-Net専用】ONNXRuntime 超高速推論スクリプト
    外部からの入力は純粋な画像のみ。内部にベイクされた品質30（0.3）と
    7x7大局12連U-Netの知能が一瞬で駆け抜けます。
    """
    if not os.path.exists(onnx_path):
        print(f"❌ ONNXモデルが見つかりません: {onnx_path}")
        return
    if not os.path.exists(input_image_path):
        print(f"❌ 入力画像が見つかりません: {input_image_path}")
        return

    # 1. ⚙️ ONNXRuntime セッションの起動 (GPUがあれば自動適用、なければ最速CPU)
    available_providers = ort.get_available_providers()
    providers = []
    if 'CUDAExecutionProvider' in available_providers:
        providers.append('CUDAExecutionProvider')
    if 'CPUExecutionProvider' in available_providers:
        providers.append('CPUExecutionProvider')
        
    print(f"🤖 ONNX 推論エンジンを起動中... (使用プロバイダ: {providers})")
    session = ort.InferenceSession(onnx_path, providers=providers)
    input_name = session.get_inputs()[0].name
    
    # 2. 🖼️ 画像の読み込みと 16の倍数パディング
    img_bgr = cv2.imread(input_image_path, cv2.IMREAD_COLOR)
    h, w, _ = img_bgr.shape
    
    # モデルのU-Net 2段階縮小を1ミリも狂わせないためのミラーパディングガード
    # Dynamic Axesにより、どんな大きさの大きな画像が来てもONNX内部で自動追従します
    h_pad = (16 - h % 16) % 16
    w_pad = (16 - w % 16) % 16
    if h_pad != 0 or w_pad != 0:
        img_bgr = cv2.copyMakeBorder(img_bgr, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
        print(f"📏 画像サイズをパディング調整しました: {w}x{h} ➔ {img_bgr.shape[1]}x{img_bgr.shape[0]}")

    # BGRからRGBへ変換し、[0.0 〜 1.0] のFloat32テンソル(BCHW)へ正規化
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_input = img_rgb.astype(np.float32) / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))
    img_input = np.expand_dims(img_input, axis=0) # [1, 3, H_pad, W_pad]

    # 3. ⏱️ 運命の超高速推論（ONNXRuntimeのC++領域での一瞬のタイムアタック）
    start_time = time.time()
    
    # 🌟 推論実行！ 
    onnx_outputs = session.run(None, {input_name: img_input})
    
    inference_time = (time.time() - start_time) * 1000.0
    print(f"⚡ ONNX復元推論が完了しました！ 処理時間: {inference_time:.2f} ms")

    # 4. 💾 【修正ポイント】：2倍超解像に厳密に連動したトリミング後処理
    output_tensor = onnx_outputs[0][0] # バッチ次元を解除 [3, H_out, W_out]
    output_img = np.transpose(output_tensor, (1, 2, 0))
    output_img = np.clip(output_img * 255.0, 0, 255).astype(np.uint8)
    
    # 🌟【ここが命の修正！】
    # 内部 Unshuffle と最後の PixelShuffle の計算差引により、出力は元のパディングサイズの「正確に2倍」です。
    # 余分に広がったパディング領域（2 * h_pad, 2 * w_pad）を完璧に削り落とします。
    if h_pad != 0 or w_pad != 0:
        output_img = output_img[0:h * 2, 0:w * 2, :]  # 👈 4倍ではなく「2倍」の位置でジャストカット！
        
    # RGBからBGRに戻してOpenCVで鮮やかに保存
    output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_image_path, output_bgr)
    print(f"✨ 2倍超解像画像を全面保存しました ({w*2}x{h*2}): {output_image_path}")

# =====================================================================
# 🚀 実行エリア
# =====================================================================
if __name__ == "__main__":
    # ※先に export_onnx.py で生成した最新のONNXファイルを指定してください
    ONNX_MODEL = "FFD_NAFUnet_SR_X2_E297_Q30.onnx"
    INPUT_IMG  = "054805.jpg"     # テストしたいJPEGブロックノイズまみれの画像
    OUTPUT_IMG = "clean_upscaled_2x.png"     # 32dB級のキレ味で2倍超解像された美麗画像
    
    run_onnx_inference(ONNX_MODEL, INPUT_IMG, OUTPUT_IMG)