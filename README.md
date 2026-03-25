# 汤姆的AGENT

基于本地 **Ollama** 与 **DeepSeek R1** 的 Web 对话助手：支持推理与回答分开展示、在沙箱策略下解析并执行 shell 命令（含安装类与普通命令的用户确认）。

## 事前准备

### 1. 安装 Ollama

从官网下载并安装适用于你系统的 Ollama，安装完成后确保本机可运行 `ollama` 命令：

- 官网：<https://ollama.com/>

安装后一般会在后台常驻服务，默认 API 地址为：`http://127.0.0.1:11434`。

### 2. 拉取模型 deepseek-r1

在终端执行（需已安装 Ollama）：

```bash
ollama pull deepseek-r1
```

拉取完成后可用下列命令确认模型列表中是否包含 `deepseek-r1`：

```bash
ollama list
```

页面顶栏的「模型」输入框默认为 `deepseek-r1`；若你使用带标签的名称（如 `deepseek-r1:latest`），在界面中改成与 `ollama list` 一致即可。

### 3. Python 环境

建议使用 **Python 3.9+**。在项目根目录创建虚拟环境并安装依赖：

```bash
cd /path/to/ollama_test
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 启动服务器

在项目根目录执行（与上面 `cd` 一致）：

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

启动成功后，在浏览器打开：

**http://127.0.0.1:8000**

开发时可加 `--reload` 以便改代码后自动重载：

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

## 说明

- 本服务会向本机 **Ollama** 转发对话；部分命令会在你确认后于**运行服务器的机器上**通过 shell 执行，请勿在不可信环境中暴露到公网。
- 静态资源与 `pic/` 下的背景图由同一 FastAPI 应用提供；若修改端口，请用对应地址访问。
