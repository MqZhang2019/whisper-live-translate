"""实时语音转写与翻译工具.

捕获系统音频，使用 Whisper 转写为英文，再翻译为中文并实时显示。
翻译后端可选本地 OPUS-MT 模型或 Kimi API。
"""

import logging
import os
import queue
import re
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import soundcard as sc
import torch
import whisper
from soundcard import SoundcardRuntimeWarning
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

warnings.filterwarnings("ignore", category=SoundcardRuntimeWarning)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

_DEVICE: Optional[str] = None


def pick_device() -> str:
    """检测一次并缓存，避免每次转写都查询 CUDA."""
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return _DEVICE


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass
class Config:
    """运行时配置，全部可通过环境变量覆盖."""

    whisper_model: str = field(
        default_factory=lambda: os.getenv("WHISPER_MODEL", "base")
    )
    translation_backend: str = field(
        default_factory=lambda: os.getenv("TRANSLATION_BACKEND", "local")
    )
    kimi_api_key: str = field(default_factory=lambda: os.getenv("KIMI_API_KEY", ""))
    kimi_base_url: str = field(
        default_factory=lambda: os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
    )
    kimi_model: str = field(
        default_factory=lambda: os.getenv("KIMI_MODEL", "moonshot-v1-8k")
    )

    rate: int = field(default_factory=lambda: _env_int("AUDIO_RATE", 16000))
    chunk: int = field(default_factory=lambda: _env_int("AUDIO_CHUNK", 4096))
    silence_threshold: float = field(
        default_factory=lambda: _env_float("SILENCE_THRESHOLD", 0.03)
    )
    silence_chunks: int = field(default_factory=lambda: _env_int("SILENCE_CHUNKS", 3))
    min_audio_length: float = field(
        default_factory=lambda: _env_float("MIN_AUDIO_LENGTH", 0.8)
    )
    max_audio_length: float = field(
        default_factory=lambda: _env_float("MAX_AUDIO_LENGTH", 15.0)
    )
    max_transcript_length: int = field(
        default_factory=lambda: _env_int("MAX_TRANSCRIPT_LENGTH", 500)
    )
    max_silence_wait: float = field(
        default_factory=lambda: _env_float("MAX_SILENCE_WAIT", 5.0)
    )

    model_dir: str = field(
        default_factory=lambda: os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "models"
        )
    )

    def __post_init__(self) -> None:
        valid_whisper = {"tiny", "base", "small", "medium", "large"}
        if self.whisper_model not in valid_whisper:
            raise ValueError(f"WHISPER_MODEL 必须是 {sorted(valid_whisper)} 之一")
        if self.translation_backend not in {"local", "kimi"}:
            raise ValueError("TRANSLATION_BACKEND 只能是 'local' 或 'kimi'")
        if self.translation_backend == "kimi" and not self.kimi_api_key:
            raise ValueError("使用 Kimi 后端时必须设置环境变量 KIMI_API_KEY")
        if self.rate <= 0 or self.chunk <= 0:
            raise ValueError("音频采样率和缓冲区大小必须为正数")
        if not 0 < self.min_audio_length < self.max_audio_length:
            raise ValueError("最短音频长度必须小于最长音频长度且均为正数")


def load_whisper_model(config: Config):
    """Whisper 会自动把模型缓存到 download_root，无需手动 save_pretrained."""
    model_path = os.path.join(config.model_dir, config.whisper_model)
    os.makedirs(model_path, exist_ok=True)
    device = pick_device()
    logger.info("加载 Whisper 模型 [%s]，设备: %s", config.whisper_model, device.upper())
    return whisper.load_model(
        config.whisper_model, download_root=model_path, device=device
    )


def to_mono(data: np.ndarray) -> np.ndarray:
    """soundcard 返回 (frames, channels)，多声道沿 channels 轴取均值."""
    data = np.asarray(data, dtype=np.float32)
    return data.mean(axis=1) if data.ndim > 1 else data


def smart_append_text(current: str, new: str) -> str:
    """拼接文本，去除相邻重复片段（重叠检测限定在末尾256字符内）."""
    new = new.lstrip()
    if not new:
        return current
    if not current:
        return new

    window = current[-256:]
    for i in range(min(len(window), len(new)), 0, -1):
        if window[-i:] == new[:i]:
            return current + new[i:]
    if current[-1] not in " .?!,;:-，。？！；：":
        return current + " " + new
    return current + new


def trim_transcript(text: str, max_length: int) -> str:
    """超长时按标点或空白边界裁剪，避免截断在单词中间."""
    if len(text) <= max_length:
        return text
    clipped = text[-max_length:]
    match = re.search(r"[.!?。？！\s]", clipped)
    return clipped[match.start() + 1:] if match else clipped


class Translator:
    """翻译后端，模型按需加载."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._local_model = None
        self._kimi_client = None

    def translate(self, text: str) -> str:
        if not text or not text.strip():
            return ""
        if self.config.translation_backend == "kimi":
            return self._translate_kimi(text)
        return self._translate_local(text)

    def _translate_kimi(self, text: str) -> str:
        if self._kimi_client is None:
            from openai import OpenAI

            self._kimi_client = OpenAI(
                api_key=self.config.kimi_api_key,
                base_url=self.config.kimi_base_url,
            )
        try:
            completion = self._kimi_client.chat.completions.create(
                model=self.config.kimi_model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是中英翻译官，将英文翻译成中文。只输出译文，不要额外内容。",
                    },
                    {"role": "user", "content": text},
                ],
                temperature=0.3,
            )
            return completion.choices[0].message.content or text
        except Exception as exc:
            logger.error("Kimi 翻译失败: %s", exc)
            return text

    def _load_local(self) -> None:
        model_path = os.path.join(
            self.config.model_dir, "translation_model", "opus-mt-en-zh"
        )
        os.makedirs(model_path, exist_ok=True)
        device = pick_device()
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
            logger.info("本地翻译模型已加载，设备: %s", device.upper())
        except (OSError, ValueError):
            logger.info("本地未缓存翻译模型，从镜像下载...")
            # 国内环境优先走镜像，提升首次下载成功率
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            name = "Helsinki-NLP/opus-mt-en-zh"
            tokenizer = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device)
            try:
                tokenizer.save_pretrained(model_path)
                model.save_pretrained(model_path)
                logger.info("翻译模型已缓存至 %s", model_path)
            except OSError as exc:
                logger.warning("翻译模型缓存失败: %s", exc)
        self._local_model = (tokenizer, model)

    @staticmethod
    def _translate_chunks(
        text: str, tokenizer, model, max_length: int
    ) -> str:
        """分块翻译并拼接，供正常路径和 OOM 回退共用."""
        chunks = [text[i:i + max_length] for i in range(0, len(text), max_length)]
        results = []
        for chunk in chunks:
            inputs = tokenizer(
                chunk, return_tensors="pt", max_length=max_length, truncation=True
            ).to(model.device)
            translated = model.generate(**inputs, max_length=max_length)
            results.append(tokenizer.decode(translated[0], skip_special_tokens=True))
        return "".join(results)

    def _translate_local(self, text: str) -> str:
        if self._local_model is None:
            self._load_local()
        tokenizer, model = self._local_model
        max_length = 512
        try:
            return self._translate_chunks(text, tokenizer, model, max_length)
        except RuntimeError as exc:
            if "CUDA out of memory" not in str(exc):
                logger.error("翻译失败: %s", exc)
                return text
            logger.warning("显存不足，切换到 CPU 重试")
            model.to("cpu")
            return self._translate_chunks(text, tokenizer, model, max_length)


class TranslationWorker:
    """单 worker 串行翻译并打印，保证输出顺序与转写一致."""

    def __init__(self, translator: Translator, on_result: Callable[[str, str], None]):
        self.translator = translator
        self.on_result = on_result
        self._queue: queue.Queue = queue.Queue(maxsize=32)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, text: str) -> None:
        """队列满时丢弃最旧任务，保证实时性."""
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(text)
            except queue.Full:
                pass

    def _run(self) -> None:
        while True:
            text = self._queue.get()
            try:
                translated = self.translator.translate(text)
                self.on_result(text, translated)
            except Exception as exc:
                logger.error("翻译线程异常: %s", exc)
            finally:
                self._queue.task_done()


class TranscriberApp:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.model = load_whisper_model(config)
        self.translator = Translator(config)
        self.worker = TranslationWorker(self.translator, self._print_result)
        self.worker.start()

        self._buffer = np.empty((0,), dtype=np.float32)
        self._transcript = ""
        self._last_translated = ""
        self._buffer_lock = threading.Lock()
        self._running = threading.Event()
        self._loopback = None
        # 单worker串行转写，避免Whisper并发与文本顺序错乱
        self._transcribe_queue: queue.Queue = queue.Queue(maxsize=8)
        self._transcribe_thread = threading.Thread(
            target=self._transcribe_loop, daemon=True
        )

    def _print_result(self, english: str, chinese: str) -> None:
        print("\n" + "=" * 50)
        print(f"English: {english}")
        print("-" * 50)
        print(f"Chinese: {chinese}")
        print("=" * 50 + "\n", flush=True)

    def _transcribe(self, audio: np.ndarray) -> str:
        duration = len(audio) / self.config.rate
        if duration < self.config.min_audio_length:
            return ""
        audio = to_mono(audio)
        remainder = len(audio) % 16000
        if remainder:
            audio = np.pad(audio, (0, 16000 - remainder))
        try:
            result = self.model.transcribe(
                audio, fp16=(pick_device() == "cuda"), verbose=False
            )
            return result["text"].strip()
        except Exception as exc:
            logger.error("转写失败: %s", exc)
            return ""

    def _process_buffer(self, audio: np.ndarray) -> None:
        text = self._transcribe(audio)
        if not text:
            return
        with self._buffer_lock:
            self._transcript = trim_transcript(
                smart_append_text(self._transcript, text),
                self.config.max_transcript_length,
            )
            latest = self._transcript.strip()
        if latest and latest != self._last_translated:
            self._last_translated = latest
            self.worker.submit(latest)

    def _transcribe_loop(self) -> None:
        """串行处理转写任务，保证文本顺序与音频顺序一致."""
        while True:
            audio = self._transcribe_queue.get()
            try:
                self._process_buffer(audio)
            except Exception as exc:
                logger.error("转写线程异常: %s", exc)
            finally:
                self._transcribe_queue.task_done()

    def _detect_speech(self, data: np.ndarray) -> bool:
        return float(np.mean(np.abs(data))) > self.config.silence_threshold

    def _init_audio(self) -> None:
        speakers = sc.all_speakers()
        microphones = sc.all_microphones()
        logger.info("可用扬声器: %s", [s.name for s in speakers])
        logger.info("可用麦克风: %s", [m.name for m in microphones])
        speaker = sc.default_speaker()
        self._loopback = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        logger.info("使用默认扬声器: %s", speaker.name)

    def _submit_audio(self, audio: np.ndarray) -> None:
        """提交音频片段，队列满时丢弃最旧片段."""
        try:
            self._transcribe_queue.put_nowait(audio)
        except queue.Full:
            try:
                self._transcribe_queue.get_nowait()
                self._transcribe_queue.task_done()
            except queue.Empty:
                pass
            try:
                self._transcribe_queue.put_nowait(audio)
            except queue.Full:
                pass

    def _record_loop(self) -> None:
        cfg = self.config
        silence_count = 0
        speech_detected = False
        last_processed = time.time()

        with self._loopback.recorder(samplerate=cfg.rate) as mic:
            while self._running.is_set():
                data = to_mono(mic.record(numframes=cfg.chunk))

                if self._detect_speech(data):
                    speech_detected = True
                    silence_count = 0
                    self._buffer = np.concatenate((self._buffer, data))
                elif speech_detected:
                    silence_count += 1
                    self._buffer = np.concatenate((self._buffer, data))

                duration = len(self._buffer) / cfg.rate
                now = time.time()
                should_process = (
                    (speech_detected and silence_count >= cfg.silence_chunks)
                    or duration > cfg.max_audio_length
                    or (speech_detected and now - last_processed > cfg.max_silence_wait)
                )
                if should_process and duration >= cfg.min_audio_length:
                    self._submit_audio(self._buffer.copy())
                    self._buffer = np.empty((0,), dtype=np.float32)
                    speech_detected = False
                    silence_count = 0
                    last_processed = now

    def run(self) -> None:
        self._init_audio()
        self._running.set()
        self._transcribe_thread.start()
        threading.Thread(target=self._record_loop, daemon=True).start()
        print("实时转写翻译已启动，按 Ctrl+C 停止...", flush=True)
        try:
            while self._running.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._running.clear()
        logger.info("已停止录音，等待队列处理完毕...")
        self._transcribe_queue.join()
        self.worker._queue.join()
        logger.info("已停止")


def main() -> None:
    TranscriberApp(Config()).run()


if __name__ == "__main__":
    main()
