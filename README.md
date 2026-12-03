# 实时语音转写翻译工具

捕获系统音频，用 Whisper 实时转写为英文，再翻译为中文并显示在终端。翻译后端可选本地 OPUS-MT 模型或 Kimi API。

## 功能

- 实时捕获系统音频（扬声器回环），静音检测自动分段
- OpenAI Whisper 语音转写，支持 tiny/base/small/medium/large
- 两种翻译后端：本地 Helsinki-NLP/opus-mt-en-zh、Kimi API
- 单线程串行翻译，输出顺序与转写一致
- GPU 可用时自动加速，显存不足时回退 CPU

## 安装

```bash
pip install -r requirements.txt
```

## 配置

全部通过环境变量设置：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `WHISPER_MODEL` | `base` | 语音识别模型大小 |
| `TRANSLATION_BACKEND` | `local` | 翻译后端：`local` 或 `kimi` |
| `KIMI_API_KEY` | 空 | 使用 Kimi 后端时必填 |
| `KIMI_BASE_URL` | `https://api.moonshot.cn/v1` | Kimi API 地址 |
| `KIMI_MODEL` | `moonshot-v1-8k` | Kimi 模型名 |
| `AUDIO_RATE` | `16000` | 采样率 |
| `AUDIO_CHUNK` | `4096` | 缓冲区帧数 |
| `SILENCE_THRESHOLD` | `0.03` | 静音检测阈值 |
| `SILENCE_CHUNKS` | `3` | 连续静音帧触发处理 |
| `MIN_AUDIO_LENGTH` | `0.8` | 最短有效音频（秒） |
| `MAX_AUDIO_LENGTH` | `15.0` | 最长音频段（秒） |
| `MAX_TRANSCRIPT_LENGTH` | `500` | 累积文本最大长度 |
| `MAX_SILENCE_WAIT` | `5.0` | 最长静音等待（秒） |

示例：

```bash
# 本地翻译（默认）
python main.py

# Kimi API 翻译
TRANSLATION_BACKEND=kimi KIMI_API_KEY=你的密钥 python main.py

# 换更大的语音模型
WHISPER_MODEL=small python main.py
```

## 使用

运行后程序自动加载模型、选择默认音频设备并开始捕获。按 `Ctrl+C` 停止。

输出示例：

```
==================================================
English: This is a test message.
--------------------------------------------------
Chinese: 这是一条测试消息。
==================================================
```

## 注意事项

- 首次运行会下载 Whisper 和翻译模型，模型缓存在 `models/` 目录
- 国内下载 Hugging Face 模型时自动使用 hf-mirror 镜像
- 建议佩戴耳机，避免扬声器声音回环造成重复转写
- 本地翻译首次加载模型较慢，后续使用缓存

## 许可证

Apache-2.0
