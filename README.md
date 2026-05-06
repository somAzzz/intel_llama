
# Intel Arc A770 + llama.cpp Docker 部署演示 / Intel Arc A770 + llama.cpp Docker Deployment Demo

## 概述 / Overview

本项目演示如何使用 Docker 在 Intel Arc A770 显卡上优雅地部署 llama.cpp 服务器，榨干显卡算力，告别复杂的环境配置。

This project demonstrates how to elegantly deploy a llama.cpp server on an Intel Arc A770 GPU using Docker, maximizing GPU performance while avoiding complex environment setups.

### 核心组件 / Core Components

| 组件 / Component | 说明 / Description |
|------|------|
| `llama.cpp/.devops/intel.Dockerfile` | 多阶段构建 Dockerfile，支持 server 等目标 / Multi-stage Dockerfile |
| `docker-compose.yml` | 服务编排：环境变量、设备映射、启动命令 / Service orchestration |
| `test_llm.py` | Python API 测试示例 / Python API testing example |

### 硬件要求 / Hardware Requirements

- **显卡 / GPU**: Intel Arc A770 (16GB) 或其他支持的 Intel 独立显卡/核显
- **驱动 / Driver**: Intel GPU Compute Runtime (Level Zero)
- **系统 / OS**: Ubuntu 22.04 / 24.04 (Host)

---

## 快速开始 / Quick Start

### 前置条件 / Prerequisites

```bash
# 1. 安装 Docker (如未安装) / Install Docker
curl -fsSL https://get.docker.com | sh
```

```bash
# 2. 添加 Intel 官方 APT 源 (Ubuntu 22.04) / Add Intel official APT repository
# 获取并保存 Intel 签名密钥 / Download and save the Intel graphics key
wget -qO - https://repositories.intel.com/gpu/intel-graphics.key | \
  sudo gpg --dearmor --yes --output /usr/share/keyrings/intel-graphics.gpg
# 将源添加到 APT 列表 / Add the repository to the APT sources list
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu jammy client" | \
  sudo tee /etc/apt/sources.list.d/intel-gpu-jammy.list
```

```bash
# 3. 安装 Intel GPU 计算驱动 / Install Intel GPU compute drivers
# 跑大模型必需 level-zero 运行时！
sudo apt update
sudo apt install -y intel-opencl-icd intel-level-zero-gpu level-zero intel-gpu-tools
```

```bash
# 4. 验证显卡识别 / Verify GPU detection
ls /dev/dri/
# 应看到 card0, renderD128 等设备 / You should see card0, renderD128, etc.
```

> 💡 提示：因为使用了 Docker，你的宿主机无需安装庞大的 oneAPI BaseKit！
> 💡 Tip: Thanks to Docker, you DO NOT need to install the massive oneAPI BaseKit on your host!

### 初始化配置 / Setup

```bash
# 获取项目代码 / Clone this repository
git clone https://github.com/somAzzz/intel_llama.git
```

```bash
cd intel_llama
```

```bash
# 复制环境变量模板并填写配置 / Copy env template and configure
cp .env.example .env
```

```bash
# 编辑 .env，填入你的 HF_TOKEN / Edit .env and insert your HF_TOKEN
nano .env
```

### 构建与运行 / Build and Run

```bash
# 1. 克隆官方 llama.cpp 仓库用于构建镜像 / Clone llama.cpp for building the image
git clone https://github.com/ggerganov/llama.cpp.git
```

```bash
cd llama.cpp
```

```bash
# 2. 构建 SYCL 加速镜像 / Build the SYCL accelerated image
docker build \
  -f .devops/intel.Dockerfile \
  --target server \
  -t llama-cpp-sycl-server:latest \
  .
```

```bash
# 3. 回到本项目的根目录启动服务 / Return to this project's root and start the service
cd ..
docker compose up -d
```

### 验证测试 / Verify

```bash
# 检查容器运行状态 / Check container status
docker ps
```

```bash
# 查看运行日志，确认模型是否成功加载 / Check logs to ensure model is loaded
docker compose logs -f
```

```bash
# 验证容器内 GPU 被正确识别 / Verify GPU is detected inside the container
docker exec llama-server bash -c "source /opt/intel/oneapi/setvars.sh && sycl-ls"
# 应显示 level_zero:0 设备 / Should display 'level_zero:0' device
```

---

## 配置详解 / Configuration

### 环境变量 / Environment Variables (`.env`)

| 变量 / Variable | 默认值 / Default | 说明 / Description |
|------|--------|------|
| `HF_TOKEN` | (必填/Required) | Hugging Face 访问令牌，用于下载模型 / Token for downloading models |
| `HF_CACHE_DIR` | `./hf_cache` | 模型本地缓存路径 / Local path for caching models |

### 修改模型与参数 / Change Model & Parameters

编辑 `docker-compose.yml` 中的 `command` 参数 / Edit `command` in `docker-compose.yml`:

```yaml
command: >
  -c "source /opt/intel/oneapi/setvars.sh --force 2>&1 && exec /app/llama-server \
  --host 0.0.0.0 \
  --port 8080 \
  -hf unsloth/gemma-4-E4B-it-GGUF:Q8_0 \ # ⬅️ 在这里修改模型 / Change model here
  -ngl 999 \                             # ⬅️ GPU 卸载层数 (999=全部) / GPU offload layers
  --flash-attn on\                       # ⬅️ 启用 Flash Attention / Enable Flash Attention
  -c 4096"                               # ⬅️ 上下文窗口大小 / Context window size
```

---

## API 使用 / API Usage

本服务提供兼容 OpenAI 的 REST API。 / The server provides an OpenAI-compatible REST API.

### 调用示例 / Example

**curl:**

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma",
    "messages": [{"role": "user", "content": "你好，请自我介绍！ / Hello, introduce yourself!"}],
    "max_tokens": 100
  }'
```

**Python:**

```python
import requests

response = requests.post(
    "http://localhost:8080/v1/chat/completions",
    json={
        "model": "gemma",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 100
    }
)
print(response.json())
```

---

## 常见问题 / FAQ

### 显卡与权限问题 / GPU & Permission Issues

**Q: `sycl-ls` 显示空设备或无法调用 GPU？ / `sycl-ls` shows no devices?**
1. 检查宿主机驱动：`ls /dev/dri/`
2. **权限问题（最常见）**：确保当前用户在 `docker` 和 `render` 组中：

```bash
sudo usermod -aG docker $USER
sudo usermod -aG render $USER
newgrp docker
```

**Q: 显存不足 (OOM)？ / Out of Memory?**
更换更小量化版本的模型 (例如使用 `Q4_0` 代替 `Q8_0`)。

### 容器相关 / Container Issues

**Q: 模型下载太慢或失败？ / Model download fails?**
确保在 `.env` 中正确配置了 `HF_TOKEN`。如果遇到网络问题，可以先在本地下载好 GGUF 模型文件，然后通过 Docker Volume 直接挂载到容器中运行。

**Q: 如何彻底清理？ / How to cleanup?**

```bash
docker compose down
```

```bash
# 如果想删除下载的模型缓存 / If you want to delete downloaded models:
rm -rf ./hf_cache
```

---

## 架构说明 / Architecture

```text
┌─────────────────────────────────────────────────┐
│              Host Machine                       │
│  ┌───────────┐      ┌──────────────────────┐    │
│  │ Intel Arc │      │   Docker Container   │    │
│  │   A770    │◄────►│   llama-server       │    │
│  │ (GPU)     │ /dev/dri   (SYCL backend)   │    │
│  └───────────┘      └──────────────────────┘    │
│                              │                  │
│                              ▼                  │
│                     ┌──────────────────┐        │
│                     │  REST API :8080  │        │
│                     └──────────────────┘        │
└─────────────────────────────────────────────────┘
```

---

## 许可 / License

- llama.cpp: [MIT License](https://github.com/ggerganov/llama.cpp/blob/master/LICENSE)
- Gemma Model: 参见 [Hugging Face 模型页](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF)

