FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg git git-lfs python3-venv \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /requirements.txt
# The base image's Python is marked externally managed (PEP 668); it is ours to change here.
# The import check fails the build if the install replaced the image's CUDA torch.
RUN python -m pip install --no-cache-dir --break-system-packages -r /requirements.txt \
 && python -c "import torch, spandrel, runpod, requests; print('torch', torch.__version__, 'cuda', torch.version.cuda); assert torch.version.cuda"

# Model weights are baked in so a cold start does not download anything.
ADD https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth /models/
ADD https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth /models/
ADD https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth /models/

# Voice cleanup: DeepFilterNet as a single binary. The grep fails the build if its flags change.
ADD --chmod=755 https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl /usr/local/bin/deep-filter
RUN deep-filter --help > /tmp/df.txt && grep -q -- "--compensate-delay" /tmp/df.txt && grep -q -- "--output-dir" /tmp/df.txt

# Voice restoration: Resemble Enhance pins torch 2.1, so it lives in its own environment.
# The one-second dry run downloads its model into the image.
# torch 2.1 has no Python 3.12 build, so uv gives that environment its own Python 3.10.
RUN python -m pip install --no-cache-dir --break-system-packages uv \
 && uv venv --python 3.10 /opt/enhance \
 && uv pip install --no-cache --python /opt/enhance/bin/python resemble-enhance \
 && mkdir -p /tmp/v/in \
 && ffmpeg -v error -f lavfi -i "sine=frequency=220:sample_rate=44100" -t 1 -ac 1 /tmp/v/in/a.wav \
 && /opt/enhance/bin/resemble-enhance /tmp/v/in /tmp/v/out --device cpu \
 && test -f /tmp/v/out/a.wav && rm -rf /tmp/v

# TensorRT runs the same Real-ESRGAN weights faster. The handler checks its output against PyTorch
# and uses PyTorch when it differs, so this layer can only change speed.
RUN python -m pip install --no-cache-dir --break-system-packages tensorrt-cu13==11.5.0.63 onnx onnxscript \
 && python -c "import torch, tensorrt, onnx; print('tensorrt', tensorrt.__version__, 'torch', torch.__version__); assert torch.version.cuda"

COPY handler.py /handler.py
CMD ["python", "-u", "/handler.py"]
