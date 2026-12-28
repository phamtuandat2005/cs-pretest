# Module 06 – Thị giác Máy tính & Mô hình Sinh Thị giác (Computer Vision & Visual Generative AI)

> **Định hướng sư phạm:** Module này kết nối hai mảng trụ cột của thị giác AI: **(1) Thị giác Phân tích** (biểu diễn ảnh, tự cài `Conv2D`, `Pooling`, `ResNet`, `ViT`, `IoU/NMS` của YOLO, `Dice Loss` của U-Net) và **(2) Mô hình Sinh ngoài LLM (*Visual Generative AI*)** gồm **Autoencoder, VAE (ELBO & Reparameterization Trick), GAN** và **Diffusion Model (DDPM)** — giúp bạn hiểu sâu rằng Generative AI không chỉ giới hạn trong mô hình ngôn ngữ!

- **Kiến thức tiên quyết:** [Module 04 – Deep Learning Foundations](../04-deep-learning/README.md) và [Module 05 – PyTorch Engineering](../05-pytorch-engineering/README.md).
- **Thời lượng tự học ước tính:** ~45–50 giờ (~4.5–5 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 05 – PyTorch Engineering](../05-pytorch-engineering/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 07 – NLP & Transformer From Scratch](../07-natural-language-processing/README.md)

---

## Mục lục 5 Bài học trong Module 06

| Bài | Tiêu đề bài học | Trọng tâm Lý thuyết, Toán học & Tự Cài đặt |
|---|---|---|
| **[Bài 01](lessons/01-image-representation-convolution-and-pooling-from-scratch.md)** | Biểu diễn Ảnh, Phép Tích chập (`Conv2D`) & Pooling từ Đầu | Tensor ảnh `NCHW` vs `NHWC`; công thức kích thước ra & **Vùng cảm nhận (*Receptive Field*)**; **tự cài `Conv2D` & `MaxPool2D` bằng NumPy** (phát hiện biên Sobel) |
| **[Bài 02](lessons/02-cnn-architectures-resnet-transfer-learning-and-vit.md)** | Kiến trúc CNN, ResNet, EfficientNet, Transfer Learning & Vision Transformer (ViT) | Phép tích chập tách chiều (*Depthwise Separable Conv*); quy trình **Linear Probe vs Full Fine-Tune**; **Patch Embedding** biến ảnh `(B, 3, 224, 224)` thành chuỗi token `(B, 196, 768)` |
| **[Bài 03](lessons/03-object-detection-yolo-iou-nms-and-segmentation-unet.md)** | Phát hiện Đối tượng (YOLO, IoU, NMS) & Phân vùng Ảnh (U-Net, Dice Loss) | Tự cài **`IoU` & `Non-Maximum Suppression (NMS)`**; thước đo `mAP`; kiến trúc Skip Connection **U-Net** & tự cài **`Dice Loss`** trị mất cân bằng pixel nền |
| **[Bài 04](lessons/04-generative-models-autoencoder-and-vae-from-scratch.md)** | Mô hình Sinh Thị giác (Phần 1): Autoencoder & Variational Autoencoder (VAE) | Vì sao AE thường không sinh ảnh mới tốt; suy dẫn **ELBO**, **Reparameterization Trick** $z = \mu + \sigma \odot \epsilon$ và **Gaussian KL dạng đóng** (chạy thực tế bằng NumPy) |
| **[Bài 05](lessons/05-generative-models-gan-and-diffusion-ddpm-from-scratch.md)** | Mô hình Sinh Thị giác (Phần 2): GAN & Diffusion Models (DDPM) từ Đầu | Trò chơi cực tiểu–cực đại **GAN** & *Mode Collapse*; lịch nhiễu **DDPM** $\bar{\alpha}_t$, công thức thêm nhiễu nhảy cóc $t$ bước & khử nhiễu ngược (tự cài kiểm chứng bằng NumPy) |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 **[Bài tập Thực hành Module 06 (Tính tay Output Shape/IoU/VAE + Starter Code có Automated Tests)](exercises/module-06-exercises.md)**
- ✅ **[Lời giải Chi tiết & Phân tích Phương án Nhiễu](solutions/module-06-solutions.md)**
- 📚 **[Tài liệu Tham khảo Chính thức (Verified HTTP 200)](references.md)**
