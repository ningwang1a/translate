# AI Chinese to English Interpreter

OpenAI 调试增强版本：

- 麦克风实时录音
- OpenAI Whisper 中文语音转文字
- OpenAI Responses API 中文翻译英文
- OpenAI TTS 朗读英文译文
- GUI 中填写 API Key
- GUI 中选择麦克风
- GUI 显示麦克风电平
- 附带 API Key 测试脚本

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 运行

```powershell
python ai_interpreter.py
```

## 测试 OpenAI API Key

```powershell
python test_api_key.py
```
