# Off-Road Vision AI: Semantic Scene Segmentation 🌲🛣️

[![React](https://img.shields.io/badge/Frontend-React%20%7C%20Vite-61DAFB?logo=react&logoColor=black&style=flat-square)](https://reactjs.org/)
[![PyTorch](https://img.shields.io/badge/AI_Engine-PyTorch%20%7C%20DINOv2-EE4C2C?logo=pytorch&logoColor=white&style=flat-square)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-000000?logo=flask&logoColor=white&style=flat-square)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/Hackathon-2026_Off--Road_Challenge-blue?style=flat-square)](#)

A high-performance, end-to-end AI platform developed for the **2026 Off-Road Segmentation Hackathon**. This project leverages a custom-trained **DINOv2 (ViT-Base)** Vision Transformer backbone to provide real-time, pixel-level terrain analysis for autonomous off-road navigation.

---
## 🌐 Live Demo

🚀 Try the deployed application here:

[![Hugging Face Spaces](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-yellow?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/mangoud/DesertVision-AI-App)

---

## 🚀 Key Features

*   **State-of-the-Art Backbone**: Optimized **DINOv2 ViT-Base** combined with a custom ConvNeXt-inspired segmentation head.
*   **Intuitive Dashboard**: Bespoke, glassmorphic React UI with interactive comparison sliders and live inference visualizations.
*   **10 Terrain Classes**: Specialized segmentation for complex off-road environments (Trees, Rocks, Lush Bushes, etc.).
*   **Intelligent Analysis**: Real-time class distribution breakdown (e.g., "32% Trees, 12% Rocks") for granular situational awareness.
*   **Scalable Architecture**: Modular Flask API serving a PyTorch inference engine with optimized GPU/CPU fallback and mixed-precision (AMP) support.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[User Image] --> B[React Frontend]
    B --> C[Flask API Service]
    subgraph AI Engine
        C --> D[DINOv2 Backbone]
        D --> E[ConvNeXt Segmentation Head]
        E --> F[Softmax Output]
    end
    F --> G[Colorized Mask]
    G --> B
    B --> H[Interactive Comparison UI]
```

---

## 📊 Performance Metrics (V4 Model)

Our latest iteration (**V4**) utilized 60 epochs with Warmup Learning Rate and Class Scaling to achieve robust generalization.

| Metric | Score | Peak Epoch |
| :--- | :--- | :--- |
| **Validation IoU** | **0.5263** | 60 |
| **Validation Dice (F1)** | **0.7223** | 60 |
| **Pixel Accuracy** | **0.8285** | 29 |
| **Validation Loss** | **0.8573** | 59 |

### 📚 Dataset Details
The model was trained on a high-diversity off-road dataset consisting of:
- **2,857** High-resolution color images (Training)
- **317** Validation samples with pixel-perfect ground truth masks.
- **Environmental Variance**: Includes forest trails, desert terrain, and rocky slopes across multiple lighting conditions.

> [!NOTE]
> Training note: The model achieved peak pixel accuracy at Epoch 29, but continued to refine IoU and boundary precision through Epoch 60, indicating excellent class differentiation for rarer objects like **Rocks** and **Ground Clutter**.

---

## 🎨 Terrain Class Mapping

The model is trained to distinguish between the following 10 classes found in typical off-road environments:

| ID | Class Name | Description |
| :-: | :--- | :--- |
| 0 | **Background** | Non-classified areas |
| 1 | **Trees** | High-canopy forestation |
| 2 | **Lush Bushes** | Dense green vegetation |
| 3 | **Dry Grass** | Low-level vegetation (brown/yellow) |
| 4 | **Dry Bushes** | Sparse, woody shrubbery |
| 5 | **Ground Clutter** | Loose debris on trail |
| 6 | **Logs** | Fallen timber/obstacles |
| 7 | **Rocks** | Large boulders and surface obstacles |
| 8 | **Landscape** | Distant terrain/mountains |
| 9 | **Sky** | Upper atmosphere |

---

## 🛠️ Project Structure

```text
├── backend/                       # Flask API & Inference Engine
│   └── app.py                     # AI Service Entry point
├── frontend/                      # React/Vite Dashboard
│   ├── src/                       # UI Source code
│   └── app.jsx                    # Primary Dashboard Logic
├── Offroad_Segmentation_Scripts/  # Model Training & Data Utils
│   ├── train_segmentation.py      # DINOv2 Fine-tuning Script
│   └── train_stats_v4/            # Detailed metric exports
└── Offroad_Segmentation_testImages/# Local test imagery
```

---

## ⚙️ Getting Started

### 1. Prerequisites
- **Python 3.9+** with pip or conda
- **Node.js 18+**
- **CUDA 11.8+** (optional, for GPU acceleration)
- **conda** (recommended for Python environment management)
- **Git** (for version control)

### 2. Environment Setup (Conda)

#### Option A: Automated Setup (Windows)
```batch
cd Offroad_Segmentation_Scripts\ENV_SETUP
setup_env.bat
```

#### Option B: Manual Conda Setup
```bash
# Create conda environment
conda create -n offroad-ai python=3.9 -y
conda activate offroad-ai

# Install PyTorch (with CUDA support)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install remaining dependencies
pip install flask flask-cors pillow numpy pandas matplotlib scikit-learn tqdm

# For model training (optional)
pip install optuna tensorboard
```

### 3. Backend Setup
```bash
cd backend
conda activate offroad-ai
pip install -r requirements.txt  # or install packages above
python app.py
```

The Flask API will run at `http://localhost:5000`

**Key Endpoints:**
- `POST /segment` - Send image for segmentation
- `GET /health` - Service health check

### 4. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

The React dashboard will be available at `http://localhost:5173`

---

## 📖 Detailed Usage

### Running Inference
1. Start the backend: `python backend/app.py`
2. In another terminal, start the frontend: `npm run dev` (from `frontend/`)
3. Open browser to `http://localhost:5173`
4. Upload an off-road image or use the test samples from `Offroad_Segmentation_testImages/`
5. View real-time segmentation with class distribution breakdown

### API Request Example
```bash
curl -X POST http://localhost:5000/segment \
  -F "image=@test_image.jpg"
```

**Response:**
```json
{
  "mask": "base64_encoded_image",
  "class_distribution": {
    "Trees": 32.5,
    "Rocks": 12.1,
    "Dry Grass": 18.3,
    ...
  },
  "inference_time_ms": 145
}
```

---

## 🤖 Model Training (Advanced)

### Prerequisites for Training
- Dataset structured in `Offroad_Segmentation_Training_Dataset/` with `train/` and `val/` splits
- Each split contains `Color_Images/` and `Segmentation/` directories
- GPU with ≥8GB VRAM recommended

### Training the Model
```bash
cd Offroad_Segmentation_Scripts
conda activate offroad-ai
python train_segmentation.py
```

**Configuration Options:**
- `--epochs` (default: 60) - Number of training epochs
- `--batch_size` (default: 8) - Batch size
- `--learning_rate` (default: 1e-4) - Learning rate
- `--use_amp` (default: True) - Mixed precision training
- `--cuda` (default: True) - Use GPU if available

**Training Output:**
- Best model saved to `segmentation_head_v4_best.pth`
- Training logs and metrics in `train_stats_v4/`

### Evaluation
```bash
python train_segmentation.py --eval_only --model_path segmentation_head_v4_best.pth
```

---

## 📊 Model Details

### Architecture
- **Backbone**: DINOv2 ViT-Base (pre-trained, frozen)
- **Segmentation Head**: Custom ConvNeXt-inspired architecture
  - Input: 768-dim feature maps from ViT tokens
  - Output: 10-class semantic segmentation
  - Design: Progressive upsampling with skip connections

### Input/Output Specifications
| Property | Value |
| :--- | :--- |
| Input Resolution | 476 × 266 pixels |
| Input Format | RGB JPEG/PNG |
| Output Classes | 10 (terrain types) |
| Token Grid | 34 × 19 (376 tokens) |
| Inference Time | ~145ms (GPU) / ~800ms (CPU) |

---

## 🔧 Configuration & Optimization

### GPU Acceleration
Ensure CUDA is properly installed:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Mixed-Precision Training (AMP)
Automatically reduces memory usage by 40-50% during training:
```python
# Enabled by default in train_segmentation.py
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    outputs = model(images)
```

### Batch Processing
For processing multiple images efficiently use batch inference:
```bash
python inference_batch.py --image_dir ./test_images --output_dir ./results
```

---

## 🐛 Troubleshooting

### CUDA/GPU Issues
```bash
# Verify CUDA installation
nvidia-smi

# If CUDA not available, fall back to CPU
export CUDA_VISIBLE_DEVICES="" # Linux/Mac
set CUDA_VISIBLE_DEVICES= # Windows
```

### Model Not Found
- Ensure model checkpoint exists in `Offroad_Segmentation_Scripts/`
- Check file permissions: `ls -la segmentation_head_v4_best.pth`
- Verify path in `app.py` matches your model location

### Memory Issues During Training
- Reduce `--batch_size` (default: 8, try 4 or 2)
- Enable mixed precision: `--use_amp True`
- Reduce input resolution in preprocessing

### Frontend Not Connecting
- Verify backend is running: `curl http://localhost:5000/health`
- Check CORS settings in `app.py`
- Clear browser cache: `Ctrl+Shift+Delete`

### Slow Inference
- Use GPU instead of CPU (verify with `nvidia-smi`)
- Reduce input image resolution
- Enable quantization for post-training optimization

---

## 📦 Dependencies

### Backend
```
torch>=2.0.0
torchvision>=0.15.0
flask>=3.0.0
flask-cors>=4.0.0
pillow>=10.0.0
numpy>=1.24.0
```

### Frontend
```
react@^18.3.1
react-dom@^18.3.1
vite@^5.4.2
```

### Optional (Training)
```
pandas>=2.0.0
matplotlib>=3.8.0
scikit-learn>=1.3.0
tensorboard>=2.13.0
optuna>=3.0.0
```

---

## 📈 Performance Tips

1. **Batch Processing**: Process multiple images together for better GPU utilization
2. **Model Quantization**: Convert FP32 to INT8 for 4× speedup (slight accuracy loss)
3. **Multi-GPU Training**: Use `torch.nn.DataParallel` for distributed training
4. **Caching**: Pre-compute DINOv2 features for repeated inference on same image

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- [ ] Add support for video stream processing
- [ ] Implement real-time FPS counter
- [ ] Export ONNX model for edge deployment
- [ ] Add confidence score visualization
- [ ] Expand to 20+ terrain classes

---

## 📄 License

This project is part of the **2026 Off-Road Segmentation Hackathon Challenge**. 

---

## 📞 Support & Citation

**Author:** Bathini Manikanta

**GitHub:** [github.com/FenixDevOps](https://github.com/FenixDevOps/DesertVision-AI-Intelligent-Offroad-Semantic-Scene-Segmentation-System)

**Built with  for the 2026 Hackathon Challenge.**

If you use this project in research, please cite:
```bibtex
@misc{offroad2026,
  title={Off-Road Vision AI: Semantic Scene Segmentation},
  author={Bathini Manikanta},
  year={2026},
  howpublished={\url{https://github.com/FenixDevOps/DesertVision-AI-Intelligent-Offroad-Semantic-Scene-Segmentation-System}}
}
```
