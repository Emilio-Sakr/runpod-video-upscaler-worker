"""RunPod serverless worker: upscale a video to 1080p with Real-ESRGAN, keeping its audio.

Job input (all optional except one of video_path / video_url):
  video_path   path of the source on the network volume, relative to /runpod-volume
  video_url    http(s) URL of the source
  output_path  where to write the result on the volume (default output/<name>_1080p.mp4)
  upload_url   presigned PUT URL for the result, when no volume is attached
  model        auto | x2plus | x4plus | x4fast   (default auto)
  voice        keep | clean | restore   (default keep)
               keep     original audio, untouched
               clean    remove background noise (DeepFilterNet) and even out loudness
               restore  rebuild a thin or muffled speaking voice (Resemble Enhance), then loudness
  target       length of the short side in pixels (default 1080)
  engine       auto | torch   (default auto: TensorRT build of the same model, checked against
               PyTorch on the first use and dropped for PyTorch if it differs or fails)
  crf          x264 quality, lower is better (default 17)
  preset       x264 preset (default fast)
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import requests
import runpod
import torch
import torch.nn.functional as F
from spandrel import ModelLoader

VOLUME = Path(os.environ.get("VOLUME_DIR", "/runpod-volume"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/models"))
MODELS = {
    "x2plus": ("RealESRGAN_x2plus.pth", 2),  # best quality when the source is 540p or more
    "x4plus": ("RealESRGAN_x4plus.pth", 4),  # best quality for smaller sources
    "x4fast": ("realesr-general-x4v3.pth", 4),  # several times faster, a little softer
}
# Audio codecs an MP4 can carry as-is; anything else is re-encoded to AAC.
MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac", "opus"}

VOICE_MODES = ("keep", "clean", "restore")
RESEMBLE = os.environ.get("RESEMBLE_ENHANCE", "/opt/enhance/bin/resemble-enhance")

torch.backends.cudnn.benchmark = True
_loaded = {}
_engines = {}


def load_model(name):
    if name not in _loaded:
        _loaded.clear()
        torch.cuda.empty_cache()
        desc = ModelLoader().load_from_file(str(MODEL_DIR / MODELS[name][0]))
        net = desc.model.eval().to("cuda").half().to(memory_format=torch.channels_last)
        _loaded[name] = net
    return _loaded[name]


class TrtModel:
    """The same network compiled by TensorRT for one fixed input shape."""

    def __init__(self, data, n, h, w, scale):
        import tensorrt as trt
        self.n = n
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError("TensorRT could not read the engine.")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        ins = [x for x in names if self.engine.get_tensor_mode(x) == trt.TensorIOMode.INPUT]
        outs = [x for x in names if x not in ins]
        if len(ins) != 1 or len(outs) != 1:
            raise RuntimeError(f"Unexpected engine tensors: {names}")
        self.inp, self.out = ins[0], outs[0]
        want = (n, 3, h * scale, w * scale)
        if tuple(self.engine.get_tensor_shape(self.out)) != want:
            raise RuntimeError(f"Engine output is {tuple(self.engine.get_tensor_shape(self.out))}, not {want}.")
        for name in (self.inp, self.out):
            if self.engine.get_tensor_dtype(name) != trt.DataType.HALF:
                raise RuntimeError(f"Engine tensor {name} is not half precision.")
        self.y = torch.empty(want, dtype=torch.float16, device="cuda")

    def __call__(self, x):
        x = x.contiguous(memory_format=torch.contiguous_format)
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        self.ctx.set_tensor_address(self.out, self.y.data_ptr())
        stream = torch.cuda.current_stream()
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed.")
        stream.synchronize()
        return self.y


def build_engine(net, n, h, w, dest):
    import tensorrt as trt
    tmp = Path(tempfile.mkdtemp(prefix="engine_"))
    try:
        onnx_file = tmp / "model.onnx"
        x = torch.zeros((n, 3, h, w), dtype=torch.float16, device="cuda")
        args = dict(input_names=["x"], output_names=["y"])
        with torch.no_grad():
            try:
                torch.onnx.export(net, (x,), str(onnx_file), opset_version=17, dynamo=False, **args)
            except TypeError:
                torch.onnx.export(net, (x,), str(onnx_file), **args)
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network()
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_file.read_bytes()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))[-400:])
        data = builder.build_serialized_network(network, builder.create_builder_config())
        if data is None:
            raise RuntimeError("TensorRT could not build the engine.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f".{uuid.uuid4().hex}.part")
        part.write_bytes(bytes(data))
        os.replace(part, dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def pick_net(model_name, n, h, w, scale, engine, info):
    """PyTorch model, or its TensorRT build when that gives the same picture."""
    net = load_model(model_name)
    info["engine"] = "torch"
    if engine == "torch":
        return net
    key = (model_name, n, h, w)
    if key in _engines:
        info["engine"] = "tensorrt"
        return _engines[key]
    path = None
    try:
        import tensorrt as trt
        gpu = "".join(c if c.isalnum() else "-" for c in torch.cuda.get_device_name(0))
        root = VOLUME / ".engines" if VOLUME.is_dir() else Path("/tmp/engines")
        path = root / f"{model_name}_{n}x{h}x{w}_{gpu}_trt{trt.__version__}.engine"
        if not path.is_file():
            t = time.time()
            build_engine(net, n, h, w, path)
            info["engine_build"] = round(time.time() - t, 1)
        model = TrtModel(path.read_bytes(), n, h, w, scale)
        x = torch.rand((n, 3, h, w), device="cuda").half()
        with torch.inference_mode():
            ref = net(x.contiguous(memory_format=torch.channels_last)).float()
            diff = (ref - model(x).float()).abs().mean().item()
        info["engine_diff"] = round(diff, 6)
        if not diff < 0.002:  # half of one 8-bit level, averaged
            raise RuntimeError(f"TensorRT output differs from PyTorch (mean {diff:.5f}).")
        _engines.clear()
        _engines[key] = model
        info["engine"] = "tensorrt"
        return model
    except Exception as e:  # any trouble: the PyTorch model does the job
        info["engine_error"] = f"{type(e).__name__}: {e}"[-400:]
        if path and "engine_diff" not in info and "engine_build" not in info:
            path.unlink(missing_ok=True)  # a cached engine that no longer loads
        torch.cuda.empty_cache()
        return net


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise ValueError(f"Not a readable video: {out.stderr.strip()[-400:]}")
    info = json.loads(out.stdout)
    streams = info.get("streams", [])
    video = next(
        (s for s in streams
         if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise ValueError("The file has no video stream.")
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    return info, video, audio


def rotation_of(video):
    for side in video.get("side_data_list", []):
        if "rotation" in side:
            return int(round(float(side["rotation"])))
    return int(video.get("tags", {}).get("rotate", 0) or 0)


def frame_rate(video):
    for key in ("avg_frame_rate", "r_frame_rate"):
        value = video.get(key) or "0/0"
        num, _, den = value.partition("/")
        num, den = float(num or 0), float(den or 1)
        if num > 0 and den > 0:
            return value, num / den
    raise ValueError("Could not read the video's frame rate.")


def even(x):
    return max(2, int(round(x / 2)) * 2)


def tail(path, n=600):
    try:
        return Path(path).read_text(errors="replace").strip()[-n:]
    except OSError:
        return ""


def upscale_batch(net, buf, n, w, h, scale, out_w, out_h):
    x = torch.frombuffer(buf, dtype=torch.uint8).view(n, h, w, 3).to("cuda")
    x = x.permute(0, 3, 1, 2).half().div_(255).contiguous(memory_format=torch.channels_last)
    pad_h, pad_w = h % 2, w % 2  # the x2 model needs even sizes
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    full = getattr(net, "n", n)  # a TensorRT engine has a fixed batch: fill it with the last frame
    if full > n:
        x = torch.cat([x, x[-1:].expand(full - n, -1, -1, -1)])
    y = net(x)[:n, :, : h * scale, : w * scale].float()
    if y.shape[-2:] != (out_h, out_w):
        y = F.interpolate(y, size=(out_h, out_w), mode="bicubic", antialias=True, align_corners=False)
    y = y.clamp_(0, 1).mul_(255).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return y.cpu().numpy().tobytes()


def process_voice(src, stream, mode, work):
    """Return a WAV of the speech track, cleaned or restored, aligned to the start of the file."""
    in_dir, out_dir = work / "voice_in", work / "voice_out"
    in_dir.mkdir()
    out_dir.mkdir()
    wav = in_dir / "voice.wav"
    # clean keeps the channel layout at 48 kHz; restore works on mono 44.1 kHz.
    fmt = ["-ar", "48000"] if mode == "clean" else ["-ar", "44100", "-ac", "1"]
    cmds = [["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", f"0:{stream['index']}",
             "-af", "aresample=async=1:first_pts=0"] + fmt + [str(wav)]]
    if mode == "clean":
        cmds.append(["deep-filter", "--compensate-delay", "--output-dir", str(out_dir), str(wav)])
    else:
        cmds.append([RESEMBLE, str(in_dir), str(out_dir), "--device", "cuda"])
    for cmd in cmds:
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"Voice step failed ({Path(cmd[0]).name}): {(run.stderr or run.stdout)[-600:]}")
    result = out_dir / "voice.wav"
    if not result.is_file():
        raise RuntimeError("Voice step produced no audio.")
    return result


def resolve_on_volume(rel):
    path = (VOLUME / rel.lstrip("/")).resolve()
    if VOLUME.resolve() not in path.parents:
        raise ValueError(f"Path must be inside the volume: {rel}")
    return path


def download(url, dest):
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def handler(job):
    inp = job.get("input") or {}
    video_path, video_url = inp.get("video_path"), inp.get("video_url")
    if bool(video_path) == bool(video_url):
        raise ValueError("Give exactly one of video_path or video_url.")
    model_choice = inp.get("model", "auto")
    if model_choice != "auto" and model_choice not in MODELS:
        raise ValueError(f"model must be auto or one of {sorted(MODELS)}.")
    voice = inp.get("voice", "keep")
    if voice not in VOICE_MODES:
        raise ValueError(f"voice must be one of {VOICE_MODES}.")
    engine = inp.get("engine", "auto")
    if engine not in ("auto", "torch"):
        raise ValueError("engine must be auto or torch.")
    target = int(inp.get("target", 1080))
    crf = int(inp.get("crf", 17))
    preset = str(inp.get("preset", "fast"))
    upload_url = inp.get("upload_url")
    has_volume = VOLUME.is_dir()
    if not has_volume and not upload_url:
        raise ValueError("No network volume is attached, so upload_url is required for the result.")
    if video_path and not has_volume:
        raise ValueError("video_path needs a network volume attached to the endpoint.")

    started = time.time()
    work = Path(tempfile.mkdtemp(prefix="upscale_"))
    voice_job = None
    try:
        if video_path:
            src = resolve_on_volume(video_path)
            if not src.is_file():
                raise ValueError(f"File not found on the volume: {video_path}")
            stem = src.stem
        else:
            name = Path(urlparse(video_url).path).name or "video.mp4"
            src = work / f"source{Path(name).suffix or '.mp4'}"
            download(video_url, src)
            stem = Path(name).stem

        _, video, audio = probe(src)
        w, h = int(video["width"]), int(video["height"])
        if abs(rotation_of(video)) % 180 == 90:  # ffmpeg applies the rotation when decoding
            w, h = h, w
        fps_str, fps = frame_rate(video)
        short = min(w, h)
        if short >= target:
            raise ValueError(f"The video is already {w}x{h}; nothing to upscale to {target}p.")
        if w >= h:
            out_w, out_h = even(w * target / h), target
        else:
            out_w, out_h = target, even(h * target / w)

        model_name = model_choice
        if model_name == "auto":
            model_name = "x2plus" if target / short <= 2 else "x4plus"
        scale = MODELS[model_name][1]

        # The voice step runs beside the video pass: most of its time is its own start-up.
        timings, pool = {}, ThreadPoolExecutor(1)
        if audio and voice != "keep":
            def voice_task():
                t = time.time()
                wav = process_voice(src, audio[0], voice, work)
                timings["voice"] = round(time.time() - t, 1)
                return wav
            voice_job = pool.submit(voice_task)
        frame_bytes = w * h * 3
        batch = max(1, min(8, int(16e6 / (w * h * scale * scale))))
        t = time.time()
        net = pick_net(model_name, batch, h + h % 2, w + w % 2, scale, engine, timings)
        timings["load"] = round(time.time() - t, 1)

        duration = float(video.get("duration") or 0) or float(
            probe(src)[0].get("format", {}).get("duration") or 0)
        total = int(round(duration * fps)) if duration else 0

        # Decode to constant frame rate so the video stays in step with the audio.
        vf = [f"fps={fps_str}"]
        if video.get("color_space") in (None, "unknown"):
            vf.append(f"scale=in_color_matrix={'bt709' if h >= 720 else 'bt601'}")
        dec_log, enc_log = work / "decode.log", work / "encode.log"
        dec = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(src), "-map", f"0:{video['index']}",
             "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            stdout=subprocess.PIPE, stderr=open(dec_log, "wb"), bufsize=0,
        )

        # The picture is encoded on its own; the audio joins it in a copy-only pass at the end.
        local_video, local_out = work / "video.mp4", work / "result.mp4"
        enc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-y",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-framerate", fps_str,
             "-i", "pipe:0", "-map", "0:v:0",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-color_range", "tv", str(local_video)],
            stdin=subprocess.PIPE, stderr=open(enc_log, "wb"),
        )

        done, last_report, finished, loop_started = 0, 0.0, False, time.time()
        reader = open(dec.stdout.fileno(), "rb", buffering=frame_bytes, closefd=False)
        try:
            with torch.inference_mode():
                while True:
                    buf = reader.read(frame_bytes * batch)
                    n = len(buf) // frame_bytes
                    if n == 0:
                        break
                    buf = bytearray(buf[: n * frame_bytes])
                    try:
                        out = upscale_batch(net, buf, n, w, h, scale, out_w, out_h)
                    except torch.cuda.OutOfMemoryError:
                        if batch == 1:
                            raise RuntimeError("The GPU ran out of memory on a single frame.")
                        torch.cuda.empty_cache()
                        batch, net = 1, load_model(model_name)
                        out = b"".join(
                            upscale_batch(net, buf[i * frame_bytes:(i + 1) * frame_bytes],
                                          1, w, h, scale, out_w, out_h)
                            for i in range(n))
                    try:
                        enc.stdin.write(out)
                    except BrokenPipeError:
                        raise RuntimeError(f"Encoding failed: {tail(enc_log)}")
                    done += n
                    if voice_job and voice_job.done():
                        voice_job.result()  # a failed voice step stops the job now, not at the end
                    if time.time() - last_report > 3:
                        last_report = time.time()
                        runpod.serverless.progress_update(job, {
                            "frames_done": done, "frames_total": total,
                            "frames_per_second": round(done / (time.time() - loop_started), 2),
                        })
            finished = True
        finally:
            if not finished:  # stop both ffmpeg processes instead of waiting on a dead pipe
                dec.kill()
                enc.kill()
            if enc.stdin and not enc.stdin.closed:
                try:
                    enc.stdin.close()
                except BrokenPipeError:
                    pass
            for proc in (dec, enc):
                try:
                    proc.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    proc.kill()

        if dec.returncode != 0:
            raise RuntimeError(f"Decoding failed: {tail(dec_log)}")
        if enc.returncode != 0:
            raise RuntimeError(f"Encoding failed: {tail(enc_log)}")
        if done == 0:
            raise RuntimeError("No frames could be decoded from the video.")
        timings["upscale"] = round(time.time() - loop_started, 1)
        timings["upscale_fps"] = round(done / max(time.time() - loop_started, 1e-6), 2)

        voice_wav = voice_job.result() if voice_job else None
        t = time.time()
        audio_copy = all(a.get("codec_name") in MP4_AUDIO for a in audio)
        audio_args = ["-c:a", "copy"] if audio_copy else ["-c:a", "aac", "-b:a", "256k"]
        audio_in, audio_map = [], "1:a?"
        if voice_wav:
            audio_in, audio_map = ["-i", str(voice_wav)], "2:a:0"
            audio_args = ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000",
                          "-c:a", "aac", "-b:a", "256k"]
        offset = float(video.get("start_time") or 0)
        mux = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y"]
            + (["-itsoffset", f"{offset:.6f}"] if abs(offset) > 0.001 else [])
            + ["-i", str(local_video), "-i", str(src)] + audio_in
            + ["-map", "0:v:0", "-map", audio_map, "-map_metadata", "1", "-c:v", "copy"]
            + audio_args + ["-movflags", "+faststart", str(local_out)],
            capture_output=True, text=True,
        )
        if mux.returncode != 0:
            raise RuntimeError(f"Joining picture and sound failed: {mux.stderr.strip()[-600:]}")
        timings["mux"] = round(time.time() - t, 1)

        _, out_video, out_audio = probe(local_out)
        if len(out_audio) != (1 if voice_wav else len(audio)):
            raise RuntimeError("The audio track did not make it into the result.")
        result = {
            "width": int(out_video["width"]), "height": int(out_video["height"]),
            "source_width": w, "source_height": h, "frames": done, "fps": round(fps, 3),
            "audio_tracks": len(out_audio), "audio": "copied" if audio_copy else "re-encoded to AAC",
            "model": model_name, "size_bytes": local_out.stat().st_size,
            "gpu": torch.cuda.get_device_name(0), "timings": timings,
        }
        if voice_wav:
            result["audio"] = {"clean": "noise removed", "restore": "voice restored"}[voice]
        if not audio:
            result["audio"] = "source has no audio"

        if has_volume:
            rel = inp.get("output_path") or f"output/{stem}_{target}p.mp4"
            dest = resolve_on_volume(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{uuid.uuid4().hex}.part")
            shutil.copyfile(local_out, tmp)
            os.replace(tmp, dest)
            result["output_path"] = str(dest.relative_to(VOLUME.resolve()))
        if upload_url:
            with open(local_out, "rb") as f:
                requests.put(upload_url, data=f, timeout=3600).raise_for_status()
            result["uploaded"] = True
        result["seconds"] = round(time.time() - started, 1)
        return result
    finally:
        if voice_job:  # never remove the work folder under a voice step that is still running
            try:
                voice_job.result()
            except Exception:
                pass
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
