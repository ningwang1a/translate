# DeepSeek English to Chinese Interpreter
视频演示地址  https://www.bilibili.com/video/BV1w3EJ6GEeV/?vd_source=b4e19cb41578876b2694f2d5664e38ef
一个 Python 桌面版实时传译示例：

- 麦克风实时录音
- 本地 `faster-whisper` 英文语音转文字
- DeepSeek API 英文翻译中文
- 本地 Windows TTS 朗读中文译文
- Tkinter GUI 显示英文原文、中文译文和麦克风电平

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果当前终端里 `python` 不可用，可以用项目里的虚拟环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 配置 DeepSeek API Key

可以在软件窗口里直接填写，也可以先设置环境变量：

```powershell
$env:DEEPSEEK_API_KEY="你的 DeepSeek API Key"
```

## 运行

```powershell
.\.venv\Scripts\python.exe ai_interpreter.py
```

第一次启动会下载本地 Whisper 模型，之后会从本机缓存加载。

## 可选环境变量

```powershell
$env:LOCAL_WHISPER_MODEL="base"
$env:LOCAL_WHISPER_DEVICE="cpu"
$env:LOCAL_WHISPER_COMPUTE_TYPE="int8"
$env:DEEPSEEK_MODEL="deepseek-v4-flash"
$env:TTS_RATE="175"
$env:SILENCE_THRESHOLD="0.003"
```

如果电脑配置较好，可以把 `LOCAL_WHISPER_MODEL` 改成 `small`，英文识别通常会更准但更慢。建议戴耳机使用，避免朗读出的中文又被麦克风录进去。
