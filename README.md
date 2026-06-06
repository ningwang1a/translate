# AI Chinese to English Interpreter

早期 OpenAI 版本：

- 麦克风实时录音
- OpenAI Whisper 中文语音转文字
- OpenAI Responses API 中文翻译英文
- OpenAI TTS 朗读英文译文
- Tkinter GUI 显示原文和译文

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 配置

```powershell
$env:OPENAI_API_KEY="你的 OpenAI API Key"
```

## 运行

```powershell
python ai_interpreter.py
```
