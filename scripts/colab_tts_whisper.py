#!/usr/bin/env python3
"""
colab_tts_whisper.py — Execute remotely on Google Colab via:
  colab upload -s cosyvoice /tmp/tts_job.json /content/tts_job.json
  colab exec -s cosyvoice --timeout 0 -f scripts/colab_tts_whisper.py

Expects /content/tts_job.json:
{
  "language": "zh",
  "edge_voice": "zh-CN-YunxiNeural",
  "ref_text": "平时跟朋友聊天的时候，声音放松自然一点就好，语速别太快也别太慢，听着舒服就行。",
  "instruct": "You are a helpful assistant. 用轻松自然、像朋友日常聊天一样的普通话男声说，语速适中，不要播音腔。<|endofprompt|>",
  "speed": 1.02,
  "sentences": [
    {"text": "第一句台词？", "pause": 0.42},
    {"text": "第二句台词。", "pause": 0.36}
  ]
}

Outputs:
  /content/out/vo_instruct.wav
  /content/out/words.json
"""
import json
import subprocess
import sys
from pathlib import Path

OUT_DIR = Path("/content/out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
JOB_JSON = Path("/content/tts_job.json")


def sh(cmd: str):
    print(f">>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def setup_env():
    if not Path("/content/CosyVoice").exists():
        sh("git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git /content/CosyVoice")
    sys.path.insert(0, "/content/CosyVoice")
    sys.path.insert(0, "/content/CosyVoice/third_party/Matcha-TTS")
    try:
        import whisper, edge_tts, faster_whisper, wget, librosa
        from cosyvoice.cli.cosyvoice import AutoModel
        from matcha.models.components.flow_matching import BASECFM
        print("CosyVoice3 runtime imports OK.", flush=True)
    except Exception as e:
        print(f"Installing dependencies ({e})...", flush=True)
        sh(
            "pip install -q wget unidecode openai-whisper edge-tts faster-whisper modelscope huggingface_hub "
            "conformer diffusers hydra-core HyperPyYAML inflect librosa lightning "
            "matplotlib omegaconf onnxruntime pyarrow pyworld rich soundfile "
            "transformers==4.51.3 wetext x-transformers einx gdown rootutils"
        )
        sh("apt-get -qq update && apt-get -qq install -y sox libsox-dev ffmpeg || true")


def make_reference(ref_wav: Path, voice: str, ref_text: str):
    mp3 = OUT_DIR / "ref_raw.mp3"
    sh(f'edge-tts --voice "{voice}" --text "{ref_text}" --write-media "{mp3}"')
    sh(
        f'ffmpeg -y -i "{mp3}" -ac 1 -ar 16000 '
        f'-af "silenceremove=start_periods=1:start_threshold=-45dB:stop_periods=-1:stop_duration=0.3:stop_threshold=-45dB" '
        f'"{ref_wav}"'
    )


def main():
    job = json.loads(JOB_JSON.read_text(encoding="utf-8"))
    setup_env()

    ref_wav = OUT_DIR / "ref.wav"
    if job.get("ref_wav") and Path(job["ref_wav"]).exists():
        ref_wav = Path(job["ref_wav"])
    else:
        make_reference(ref_wav, job.get("edge_voice", "zh-CN-YunxiNeural"), job["ref_text"])

    from huggingface_hub import snapshot_download
    import librosa
    import numpy as np
    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel
    from faster_whisper import WhisperModel

    model_dir = "/content/pretrained_models/Fun-CosyVoice3-0.5B"
    if not Path(model_dir).exists():
        snapshot_download(repo_id="FunAudioLLM/Fun-CosyVoice3-0.5B-2512", local_dir=model_dir)

    cosyvoice = AutoModel(model_dir=model_dir)
    sr = cosyvoice.sample_rate

    use_cuda = torch.cuda.is_available()
    w_model = WhisperModel("medium" if use_cuda else "small", device="cuda" if use_cuda else "cpu", compute_type="float16" if use_cuda else "int8")
    lang = job.get("language", "zh")
    instruct = job["instruct"]
    speed = float(job.get("speed", 1.02))

    chunks = []
    sent_spans = []
    all_words = []
    cursor = 0.0

    for idx, item in enumerate(job["sentences"]):
        text = item["text"]
        pause_s = float(item.get("pause", 0.36))
        parts = [r["tts_speech"].cpu() for r in cosyvoice.inference_instruct2(text, instruct, str(ref_wav), stream=False, speed=speed)]
        seg = torch.cat(parts, dim=-1)

        # Trim leading/trailing dead silence per sentence
        mag = seg.abs().squeeze(0)
        nz = torch.where(mag > 0.008)[0]
        if len(nz) > 0:
            s0 = max(0, int(nz[0]) - int(sr * 0.04))
            s1 = min(seg.shape[-1], int(nz[-1]) + int(sr * 0.06))
            seg = seg[:, s0:s1]

        dur = seg.shape[-1] / sr
        sent_spans.append({"idx": idx, "text": text, "start": round(cursor, 3), "end": round(cursor + dur, 3)})

        # Per-sentence Whisper alignment (decoded via librosa -> ndarray to avoid Colab PyAV issues & opening-line drops)
        seg_np = seg.squeeze(0).numpy().astype(np.float32)
        seg_16k = librosa.resample(seg_np, orig_sr=sr, target_sr=16000)
        w_segs, _ = w_model.transcribe(seg_16k, language=lang, word_timestamps=True, initial_prompt=text)
        for ws in w_segs:
            if ws.words:
                for w in ws.words:
                    all_words.append({
                        "word": w.word.strip(),
                        "start": round(cursor + float(w.start), 3),
                        "end": round(cursor + float(w.end), 3),
                        "prob": round(float(w.probability), 3),
                        "sent": idx,
                    })

        chunks.append(seg)
        cursor += dur
        if pause_s > 0:
            chunks.append(torch.zeros((seg.shape[0], int(sr * pause_s)), dtype=seg.dtype))
            cursor += pause_s

    full = torch.cat(chunks, dim=-1)
    peak = float(full.abs().max())
    if peak > 1e-6:
        full = full * (10 ** (-1.5 / 20.0) / peak)

    out_wav = OUT_DIR / "vo_instruct.wav"
    torchaudio.save(str(out_wav), full, sr)
    total_dur = round(full.shape[-1] / sr, 3)

    out_json = OUT_DIR / "words.json"
    out_json.write_text(json.dumps({"duration": total_dur, "sentences": sent_spans, "words": all_words}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE: {out_wav} ({total_dur}s), {len(all_words)} words across {len(sent_spans)} sentences", flush=True)


if __name__ == "__main__":
    main()
