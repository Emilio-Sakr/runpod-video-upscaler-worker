# Real-ESRGAN video upscaler worker for RunPod Serverless

A queue worker that upscales a video to 1080p (short side 1080) with Real-ESRGAN and keeps
the audio. Optional voice step: noise removal (DeepFilterNet) or speech restoration
(Resemble Enhance).

The image is built by GitHub Actions and published to GHCR as `ghcr.io/<owner>/<repo>`.
It needs a GPU host with CUDA 13.0. The job input is documented at the top of
`worker/handler.py`.

Files are read from and written to a network volume mounted at `/runpod-volume`, or
fetched from `video_url` and sent to a presigned `upload_url`.
