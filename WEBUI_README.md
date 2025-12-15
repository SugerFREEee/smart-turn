# Smart Turn WebUI 使用指南

这个 WebUI 允许您通过浏览器使用本地麦克风测试 smart-turn 模型，即使服务器上没有麦克风设备。

## 系统要求

- Python 3.8+
- 现代浏览器（Chrome、Firefox、Edge 等，需支持 WebRTC）
- VSCode with Remote SSH（用于端口转发）

## 安装步骤

### 1. 安装依赖

在服务器上安装 WebUI 所需的依赖：

```bash
cd /data/workspace/pipecat/smart-turn
pip install -r requirements_webui.txt
```

### 2. 启动 WebUI 服务器

运行以下命令启动服务器：

```bash
python web_server.py
```

默认情况下，服务器将在端口 5000 上运行。您也可以通过环境变量指定端口：

```bash
PORT=8080 python web_server.py
```

### 3. 在 VSCode 中配置端口转发

1. 打开 VSCode
2. 按 `Ctrl+Shift+P`（Mac: `Cmd+Shift+P`）
3. 输入 "Forward a Port"
4. 输入端口号 `5000`（或您自定义的端口）
5. 按回车确认

或者，您可以在 VSCode 的 "PORTS" 面板中手动添加端口转发。

### 4. 访问 WebUI

在本地浏览器中打开：

```
http://localhost:5000
```

首次访问时，浏览器会请求麦克风权限，请点击"允许"。

## 使用方法

1. **连接服务器**：打开页面后，会自动连接到服务器
2. **开始录音**：点击"开始录音"按钮，允许浏览器访问麦克风
3. **说话**：对着麦克风说话，系统会实时检测语音活动（VAD）
4. **查看结果**：当检测到完整的语音片段后，系统会自动分析并显示结果
   - ✓ 语音完整：表示这是一个完整的语句
   - ✗ 语音不完整：表示语句未说完
5. **停止录音**：点击"停止录音"按钮停止

## 技术原理

### 音频流程

1. **浏览器端**：
   - 使用 WebRTC API 获取麦克风音频（16kHz，单声道）
   - 通过 AudioWorklet 将音频切分成 512 样本的块
   - 使用 WebSocket 实时发送音频数据到服务器

2. **服务器端**：
   - 接收音频数据并进行 VAD（语音活动检测）
   - 检测到语音时开始录制，包含前 200ms 预缓冲
   - 检测到 1000ms 静音后结束录制
   - 使用 smart-turn 模型预测语音是否完整
   - 返回预测结果给浏览器

### 关键参数

- `RATE`: 16000 Hz（采样率）
- `CHUNK`: 512 samples（每个音频块的样本数）
- `VAD_THRESHOLD`: 0.5（语音检测阈值）
- `PRE_SPEECH_MS`: 200ms（预缓冲时长）
- `STOP_MS`: 1000ms（静音停止时长）
- `MAX_DURATION_SECONDS`: 8s（最大录制时长）

## 故障排除

### 1. 无法访问麦克风

**问题**：浏览器提示"麦克风访问被拒绝"

**解决方案**：
- 确保您的浏览器有麦克风权限
- 在浏览器设置中检查站点权限
- 尝试使用 HTTPS（某些浏览器要求）

### 2. 连接失败

**问题**：页面显示"与服务器断开连接"

**解决方案**：
- 确保 web_server.py 正在运行
- 检查 VSCode 的端口转发是否配置正确
- 查看服务器终端是否有错误信息

### 3. 模型未找到

**问题**：服务器报错"Downloading Silero VAD ONNX model..."

**解决方案**：
- 这是正常的，首次运行时会自动下载 VAD 模型
- 确保服务器可以访问 GitHub
- 如果下载失败，可以手动下载模型到 `/data/workspace/model/turn/silero_vad.onnx`

### 4. 推理失败

**问题**：服务器报错无法进行推理

**解决方案**：
- 确保 `inference.py` 中的模型已正确加载
- 检查模型文件路径是否正确
- 查看服务器日志了解详细错误信息

## 与原版对比

| 特性 | record_and_predict.py | web_server.py (WebUI) |
|------|----------------------|----------------------|
| 运行环境 | 需要本地麦克风 | 服务器端，无需麦克风 |
| 用户界面 | 命令行 | Web 可视化界面 |
| 实时反馈 | 仅文本输出 | VAD 可视化、实时状态 |
| 麦克风来源 | PyAudio 本地设备 | WebRTC 浏览器麦克风 |
| 端口转发 | 不需要 | 需要 VSCode 端口转发 |

## 高级配置

### 自定义端口

编辑 `web_server.py`，修改 `main()` 函数中的端口：

```python
port = int(os.environ.get('PORT', 5000))  # 改为您想要的端口
```

### 调整 VAD 灵敏度

修改 `web_server.py` 中的参数：

```python
VAD_THRESHOLD = 0.5  # 降低值使检测更灵敏，提高值使检测更严格
```

### 调整录制时长

```python
PRE_SPEECH_MS = 200      # 前缓冲时长
STOP_MS = 1000           # 静音停止时长
MAX_DURATION_SECONDS = 8 # 最大录制时长
```

## 安全提示

- 此 WebUI 允许任何能访问端口的人使用您的服务器资源
- 在生产环境中，建议添加身份验证
- 不要将此服务直接暴露到公网

## 开发和调试

### 启用 Flask 调试模式

服务器默认启用了调试模式。如需关闭：

```python
socketio.run(app, host='0.0.0.0', port=port, debug=False)
```

### 查看音频数据

在浏览器控制台中可以看到 WebSocket 通信日志。

## 许可证

与 smart-turn 项目保持一致。
