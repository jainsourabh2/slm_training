# Small Language Model (SLM) from Scratch & Google Cloud Deployment

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Google Cloud](https://img.shields.io/badge/Google%20Cloud-Vertex%20AI%20%7C%20Cloud%20Run-4285F4.svg)](https://cloud.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A complete, pedagogical, and production-ready implementation of a **Decoder-Only Transformer Small Language Model (SLM)** built in PyTorch from first principles, trained on custom domain knowledge, and deployable to **Google Cloud Platform (GCP)** using **Vertex AI** and **Google Cloud Run**.

📖 **Read the full non-technical blog post guide:** [building-slm-from-scratch-gcp-guide.md](building-slm-from-scratch-gcp-guide.md)

---

## 🌟 Why Small Language Models (SLMs)?

While trillion-parameter Large Language Models (LLMs) excel at broad reasoning, **Small Language Models (100K to 3B parameters)** are the future of domain-specific, cost-effective enterprise AI:

* ⚡ **Ultra-Low Latency:** Millisecond responses (10ms - 80ms) for real-time applications.
* 🪙 **Cost Efficiency:** Costs pennies or dollars per month to host instead of thousands on commercial LLM APIs.
* 🛡️ **100% Data Privacy:** Zero third-party data leakage; deploy directly into air-gapped VPCs or edge devices.
* 🔋 **Lightweight Footprint:** Can run locally on laptops, smartphones, IoT sensors, or serverless CPUs/GPUs.

```
┌──────────────────────────────────────────────┐     ┌──────────────────────────────────────────────┐
│         Large Language Model (LLM)           │     │          Small Language Model (SLM)          │
│   (e.g., GPT-4, Gemini 1.5 Pro, Claude 3.5)  │     │       (e.g., Gemma-2B, Phi-3, Custom)        │
├──────────────────────────────────────────────┤     ├──────────────────────────────────────────────┤
│ 📚 Parameters: 70 Billion to 1+ Trillion     │     │ 🎯 Parameters: 1 Million to 3 Billion        │
│ 🏢 Hardware: 8x H100 GPU Clusters ($300k+)   │     │ 💻 Hardware: Single T4/L4 GPU or Mobile CPU  │
│ 💰 Inference: High cost per million tokens   │     │ 🪙 Inference: Pennies or completely Free     │
│ ⏱️ Latency: 500ms - 2,000ms                  │     │ ⚡ Latency: 10ms - 80ms (Real-time)          │
│ 🔒 Privacy: Requires sending data to 3P API  │     │ 🛡️ Privacy: 100% on-device or private VPC    │
│ 🌐 Knowledge: Broad general intelligence     │     │ 🔬 Knowledge: Hyper-focused domain expert    │
└──────────────────────────────────────────────┘     └──────────────────────────────────────────────┘
```

---

## 📁 Repository Structure

```text
.
├── building-slm-from-scratch-gcp-guide.md  # Comprehensive non-technical guide & GCP tutorial
├── data/
│   └── sample_data.txt                    # Sample support knowledge base training corpus
├── slm/
│   ├── __init__.py
│   ├── tokenizer.py                       # Custom character/sub-word tokenizer with JSON save/load
│   ├── model.py                           # Multi-Head Causal Self-Attention, FeedForward & Decoder Blocks
│   └── dataset.py                         # PyTorch Dataset for next-token sliding window training
├── cloud/
│   ├── app.py                             # High-performance FastAPI serving application
│   ├── Dockerfile                         # Optimized container image for Cloud Run / Vertex AI
│   ├── cloud_train_vertex.py              # Automated Vertex AI Custom GPU Training launcher
│   └── deploy_cloud_run.sh                # Bash script to build and deploy to Google Cloud Run
├── artifacts/
│   ├── model.pt                           # Pre-trained model weights checkpoint
│   ├── vocab.json                         # Vocabulary token-to-ID mapping
│   └── config.json                        # Transformer architecture hyperparameters
├── train.py                               # Local PyTorch training script with validation & checkpointing
├── inference.py                           # CLI and interactive chat generation console
├── publish_to_medium.py                   # Automated script to publish guides directly to Medium
└── requirements.txt                       # Python dependencies
```

---

## 🚀 Quickstart: Local Setup & Inference

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/jainsourabh2/slm_training.git
cd slm_training

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Instant Inference (Using Pre-Trained Artifacts)

Generate answers from the trained model:

```bash
python inference.py --prompt "Q: What is TechGadget X1?\nA:"
```

Launch the interactive chat console:
```bash
python inference.py
```

### 3. Retrain the SLM on Your Custom Data

Add your own text to `data/sample_data.txt` and launch training:

```bash
python train.py --epochs 60 --lr 0.002 --output_dir artifacts
```

---

## ☁️ Deploying on Google Cloud Platform (GCP)

```
 [Training Data in GCS] ──► [Vertex AI Custom GPU Training] ──► [Model Artifacts in GCS]
                                                                        │
                                                                        ▼
                                                       [Google Cloud Run Serverless API]
```

### 1. Serverless GPU Training with Vertex AI

Launch on-demand training using NVIDIA L4/T4 GPUs on Vertex AI:

```bash
python cloud/cloud_train_vertex.py \
    --project_id "your-gcp-project-id" \
    --staging_bucket "gs://your-gcp-bucket" \
    --region "us-central1" \
    --epochs 100
```

### 2. Deploy to Google Cloud Run (Scale-to-Zero Serverless API)

Containerize and deploy the model with one command:

```bash
chmod +x cloud/deploy_cloud_run.sh
./cloud/deploy_cloud_run.sh
```

### 3. Test Your Live Cloud Run API

```bash
curl -X POST "https://slm-service-<hash>-uc.a.run.app/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "Q: How do I reset my TechGadget X1?\nA:",
       "max_tokens": 100,
       "temperature": 0.7
     }'
```

---

## 📚 Core Architecture Breakdown

* **Tokenizer (`slm/tokenizer.py`)**: Maps text characters and sub-words to numerical token IDs with special handling for `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`.
* **Multi-Head Self-Attention (`slm/model.py`)**: Computes scaled dot-product attention with lower-triangular causal masking to prevent peeking at future tokens.
* **Transformer Decoder Blocks**: Pre-Layer Normalization architecture with residual skip connections and GELU activation.
* **Weight Tying**: Shares weights between the token embedding matrix and the output projection language modeling head to minimize parameter count.

---

## 🤝 Publishing to Medium

You can publish the included blog post directly to Medium using `publish_to_medium.py`:

```bash
export MEDIUM_INTEGRATION_TOKEN="your_medium_token"
python publish_to_medium.py $MEDIUM_INTEGRATION_TOKEN draft building-slm-from-scratch-gcp-guide.md
```

---

## 📄 License

This project is licensed under the MIT License.
