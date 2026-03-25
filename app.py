"""汤姆的AGENT — Web 聊天、Ollama 推理、命令执行与确认、消息历史。"""

from __future__ import annotations

import asyncio
import re
import subprocess
from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

STATIC_DIR = Path(__file__).resolve().parent / "static"
PIC_DIR = Path(__file__).resolve().parent / "pic"
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_MODEL = "deepseek-r1"

COMMAND_PREFIX = "命令:"
COMMAND_PREFIX_FW = "命令："
ANSWER_PREFIX = "回答:"
ANSWER_PREFIX_FW = "回答："

MAX_CMD_ROUNDS = 20
CMD_TIMEOUT_SEC = 120
MAX_CMD_OUTPUT_BYTES = 200_000
# deepseek-r1 等推理模型单次生成常超过 2～3 分钟，过短会导致浏览器/服务端无响应
OLLAMA_HTTP_TIMEOUT = httpx.Timeout(900.0, connect=60.0)

# 匹配「疑似安装/全局依赖变更」类命令（需用户确认后再执行）
_INSTALL_CMD_PATTERNS = re.compile(
    r"(^|[;&|`\n])\s*("
    r"brew\s+(install|reinstall)\b|"
    r"brew\s+cask\s+install\b|"
    r"pip3?\s+install\b|"
    r"python\d*\s+-m\s+pip\s+install\b|"
    r"apt(-get)?\s+install\b|"
    r"\byum\s+install\b|"
    r"\bdnf\s+install\b|"
    r"conda\s+install\b|"
    r"mamba\s+install\b|"
    r"npm\s+install\b|"
    r"pnpm\s+(install|add)\b|"
    r"yarn\s+add\b|"
    r"cargo\s+install\b|"
    r"gem\s+install\b|"
    r"snap\s+install\b|"
    r"flatpak\s+install\b"
    r")\b",
    re.IGNORECASE | re.MULTILINE,
)

DEFAULT_SYSTEM_PROMPT = """你是助手，用户环境为 macOS / 类 Unix。服务器用程序解析你的回复：**按行识别**「命令:」与「回答:」，请把输出**规范化**，便于分割。

【三种合法模式 — 每次回复只选一种】

■ 模式 1 — 只下命令（最推荐）
   整段回复只有一行，格式严格为（半角冒号）：
   命令:<一条完整可执行的 shell，可含管道与引号，中间勿换行>
   不要在此模式下写推理、解释或第二行。

■ 模式 2 — 只回答用户（不再执行命令）
   第一行必须以半角冒号开头：
   回答:
   从第二行起写给用户看的说明（可多段、多行）。此模式下不要再出现单独一行以「命令:」开头的可执行命令；若仍要执行命令，请改用模式 1 或 3。

■ 模式 3 — 先说明再执行一条命令（适用于推理模型）
   先写推理或说明（任意多行）；**最后一行且仅最后一行**必须是：
   命令:<一条完整 shell>
   说明文字里若要举例命令，请用反引号如 `ls` 或写「例如 ls」，**不要**写「命令:」开头的示例行，以免与最终要执行的那一行混淆。
   服务器以**最后一行**「命令:」为准执行。

【分割与禁忌】
- 一条回复里**最多一条**待执行的「命令:」行（模式 3 只在末尾那一行）。
- **不要**在同一篇里混用「回答:」与「命令:」两种前缀（不要「回答:…」后面又跟「命令:…」）；要执行就用模式 1 或 3，要纯文字就用模式 2。
- 若必须在自然语言里提示用户去跑某条命令，请写「请尝试使用命令：」后接 shell；可与命令**同一行**，也可**换行后单独一行**写完整命令（勿拆成多行命令），服务器会提取该行并请求确认后执行。

【安装类命令】brew install、pip install、npm install、apt install 等会先经用户确认再执行；用户拒绝后勿假设已安装，用「回答:」说明或给替代方案。

【错误处理】看到「命令执行结果」里退出码非零或 stderr 有内容时，根据完整输出决定下一轮用模式 1/3 重试命令，或用模式 2 向用户说明。

收到「命令执行结果」或「用户拒绝执行安装命令」后，再发下一轮规范化回复。

【执行前展示】非安装类命令在真正执行前，系统会向用户单独展示你的推理/说明与拆解出的命令，用户确认后才会执行；请仍按上文格式输出以便解析。"""

app = FastAPI(title="汤姆的AGENT")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    model: str = DEFAULT_MODEL
    ollama_base: Optional[str] = None
    system_prompt: Optional[str] = None
    install_command_action: Optional[Literal["approve", "reject"]] = None
    run_command_action: Optional[Literal["approve", "reject"]] = None
    pending_command: Optional[str] = None


class ChatResponse(BaseModel):
    content: str
    messages: list[ChatMessage]
    ollama_url: str
    model: str
    command_rounds: int
    awaiting_install_confirm: bool = False
    awaiting_run_confirm: bool = False
    pending_command: Optional[str] = None
    reasoning_preview: Optional[str] = None


def _ensure_system(msgs: list[dict[str, Any]], system_text: str) -> list[dict[str, Any]]:
    if msgs and msgs[0].get("role") == "system":
        out = [dict(msgs[0])]
        out[0]["content"] = system_text
        return out + [dict(m) for m in msgs[1:]]
    return [{"role": "system", "content": system_text}] + [dict(m) for m in msgs]


def _parse_command(content: str) -> Optional[str]:
    text = content.lstrip()
    for prefix in (COMMAND_PREFIX, COMMAND_PREFIX_FW):
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return None


# 推理模型常在长段 thinking 最后一行写「命令: …」，不能只看全文开头
_CMD_LINE_IN_TEXT_RE = re.compile(
    r"^\s*命令\s*[:：]\s*(.+)$",
    re.MULTILINE,
)
_CMD_LINE_SINGLE_LINE_RE = re.compile(r"^\s*命令\s*[:：]\s*(.+)$")


def _strip_matching_command_line(text: str, cmd: str) -> str:
    """去掉与将要执行的 cmd 一致的那一行「命令: …」，余下作为展示给用户的推理/说明。"""
    if not text:
        return ""
    cmd_st = cmd.strip()
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _CMD_LINE_SINGLE_LINE_RE.match(lines[i])
        if m and m.group(1).strip() == cmd_st:
            return "\n".join(lines[:i]).rstrip()
    return text.rstrip()


def _reasoning_preview_for_run(stored_assistant: str, cmd: str) -> str:
    body = _strip_matching_command_line(stored_assistant, cmd).strip()
    if not body:
        return "（未解析到单独推理说明；以下为即将执行的命令。）"
    return body


def _parse_command_line_anywhere(text: str) -> Optional[str]:
    """
    优先：全文以「命令:」开头（与系统约定一致）。
    否则：取文本中**最后一行**形如「命令: xxx」的 xxx（多篇推理里通常最后一条才是可执行命令）。
    若多行里夹带说明性「命令:」字样，优先选用能通过 shell 可行性检查的最后一处；否则退回最后一处非空捕获。
    """
    if not text or not str(text).strip():
        return None
    at_start = _parse_command(text)
    if at_start is not None:
        return at_start
    matches = list(_CMD_LINE_IN_TEXT_RE.finditer(text))
    if not matches:
        return None
    for m in reversed(matches):
        cmd = (m.group(1) or "").strip()
        if not cmd:
            continue
        if _looks_plausible_shell_command(cmd):
            return cmd
    last = (matches[-1].group(1) or "").strip()
    return last if last else None


# 「回答:」里夹带「请尝试使用命令：…」时，模型未单独发「命令:」——从中抽出可执行串
_HINT_TRY_CMD = re.compile(r"请尝试使用命令\s*[:：]", re.IGNORECASE | re.MULTILINE)


def _first_shell_line_after_hint(text: str, end_pos: int) -> str:
    """取 hint 匹配结束位置之后的第一个非空行（允许 hint 与命令分行）。"""
    tail = text[end_pos:].lstrip(" \t")
    if not tail:
        return ""
    if tail[0] in "\r\n":
        tail = tail.lstrip("\r\n").lstrip(" \t")
    if not tail:
        return ""
    line = tail.splitlines()[0].strip()
    return line.strip("`'\"“”")


def _extract_try_use_command_robust(text: str) -> Optional[str]:
    """
    匹配「请尝试使用命令：」后同一行或下一行的命令（修复：原正则要求与提示同行且非贪婪易截断）。
    文中多次出现时取**最后一处**能通过校验的命令（与「命令:」行逻辑一致）。
    """
    last: Optional[str] = None
    for m in _HINT_TRY_CMD.finditer(text):
        cmd = _first_shell_line_after_hint(text, m.end())
        if cmd and _looks_plausible_shell_command(cmd):
            last = cmd
    return last


# 其它自然语言引导格式（同行捕获）
_EMBEDDED_CMD_HINT_RES = (
    re.compile(
        r"请尝试使用命令\s*[:：]\s*`([^`\n\r]+)`",
        re.IGNORECASE,
    ),
    re.compile(
        r"请尝试使用命令\s*[:：]\s*([^\n\r。；]+?)(?:\s*$|[。；]|\n)",
        re.IGNORECASE,
    ),
    re.compile(
        r"请使用(?:以下)?命令\s*[:：]\s*`([^`\n\r]+)`",
        re.IGNORECASE,
    ),
    re.compile(
        r"请使用(?:以下)?命令\s*[:：]\s*([^\n\r。；]+?)(?:\s*$|[。；]|\n)",
        re.IGNORECASE,
    ),
    re.compile(
        r"建议(?:你)?(?:尝试)?(?:执行|运行)\s*[:：]\s*`([^`\n\r]+)`",
        re.IGNORECASE,
    ),
    re.compile(
        r"建议(?:你)?(?:尝试)?(?:执行|运行)\s*[:：]\s*([^\n\r。；]+?)(?:\s*$|[。；]|\n)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:可(?:以)?尝试|请(?:再)?试)\s*[:：]\s*`([^`\n\r]+)`",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:可(?:以)?尝试|请(?:再)?试)\s*[:：]\s*([^\n\r。；]+?)(?:\s*$|[。；]|\n)",
        re.IGNORECASE,
    ),
)


def _looks_plausible_shell_command(cmd: str) -> bool:
    s = cmd.strip()
    if not s or len(s) > 8000:
        return False
    parts = s.split()
    if not parts:
        return False
    first = parts[0]
    # 首个 token 像可执行名（含路径、zip/tar 等）
    return bool(re.match(r"^[\w./\\~+-]+$", first))


def _extract_embedded_suggested_command(content: str) -> Optional[str]:
    """从「回答:」正文中提取「请尝试使用命令：…」等建议的一行 shell。"""
    robust = _extract_try_use_command_robust(content)
    if robust:
        return robust
    for rx in _EMBEDDED_CMD_HINT_RES:
        m = rx.search(content)
        if not m:
            continue
        cmd = (m.group(1) or "").strip().strip("`'\"“”")
        if cmd and _looks_plausible_shell_command(cmd):
            return cmd
    return None


def _looks_like_install_command(cmd: str) -> bool:
    c = cmd.strip()
    if not c:
        return False
    return bool(_INSTALL_CMD_PATTERNS.search(c))


def _strip_answer_prefix(text: str) -> str:
    t = text.lstrip()
    for p in (ANSWER_PREFIX, ANSWER_PREFIX_FW):
        if t.startswith(p):
            return t[len(p) :].lstrip()
    return text


def _format_tool_message(code: int, out: str, err: str) -> str:
    failed = code != 0
    status_line = "执行失败（退出码非零），请结合 stderr 排查。" if failed else "执行完成（退出码为零）。"
    return (
        "【命令执行结果】\n"
        f"{status_line}\n"
        f"退出码: {code}\n"
        f"stdout:\n{out}\n"
        f"stderr:\n{err}"
    )


def _run_shell_command(cmd: str) -> tuple[int, str, str]:
    """使用 Popen 在 shell 中执行；启动失败时返回负退出码并把异常写入 stderr。"""
    try:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as e:
        return (-1, "", f"[进程未能启动] {e!s}")
    except Exception as e:
        return (-1, "", f"[启动命令时异常] {type(e).__name__}: {e!s}")

    try:
        out, err = proc.communicate(timeout=CMD_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return (
            -1,
            (out or "") + "\n[已超时终止]",
            (err or "") + "\n[timeout]",
        )

    code = proc.returncode if proc.returncode is not None else -1
    out = out or ""
    err = err or ""
    if len(out) > MAX_CMD_OUTPUT_BYTES:
        out = out[:MAX_CMD_OUTPUT_BYTES] + "\n...[stdout 已截断]"
    if len(err) > MAX_CMD_OUTPUT_BYTES:
        err = err[:MAX_CMD_OUTPUT_BYTES] + "\n...[stderr 已截断]"
    return code, out, err


class OllamaAssistantTurn(NamedTuple):
    """stored 写入对话历史；parse 用于识别「命令:」「回答:」（优先用模型最终 content）。"""

    stored: str
    parse: str


def _ollama_assistant_turn_from_api(data: dict[str, Any]) -> OllamaAssistantTurn:
    """处理 deepseek-r1 等模型的 message.thinking + message.content。"""
    msg = data.get("message")
    if not isinstance(msg, dict):
        raise HTTPException(
            status_code=502,
            detail=f"Ollama 返回缺少 message 对象：{data!r}",
        )
    raw_c = msg.get("content")
    raw_t = msg.get("thinking")
    content_s = (str(raw_c) if raw_c is not None else "").strip()
    thinking_s = (str(raw_t) if raw_t is not None else "").strip()
    if not content_s and not thinking_s:
        raise HTTPException(
            status_code=502,
            detail="Ollama 返回的 content 与 thinking 均为空，请换模型或缩短上下文。",
        )
    # 解析「命令:」时合并两段：R1 常在 thinking 末尾写命令，而 content 可能为空或重复开头
    if thinking_s and content_s:
        stored = f"【推理】\n{thinking_s}\n\n{content_s}"
        parse = f"{thinking_s}\n\n{content_s}"
    elif content_s:
        stored = content_s
        parse = content_s
    else:
        stored = thinking_s
        parse = thinking_s
    return OllamaAssistantTurn(stored=stored, parse=parse)


async def _ollama_chat(
    client: httpx.AsyncClient,
    ollama_url: str,
    model: str,
    messages: list[dict[str, Any]],
) -> OllamaAssistantTurn:
    payload = {"model": model, "messages": messages, "stream": False}
    r = await client.post(ollama_url, json=payload)
    if r.status_code != 200:
        raise HTTPException(
            status_code=r.status_code,
            detail=r.text[:2000] or "Ollama 返回错误",
        )
    data = r.json()
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail=f"Ollama 返回非 JSON 对象：{data!r}")
    return _ollama_assistant_turn_from_api(data)


def _validate_pending_command(
    msgs: list[dict[str, Any]], pending_command: Optional[str]
) -> str:
    if not msgs or msgs[-1].get("role") != "assistant":
        raise HTTPException(
            status_code=400,
            detail="最后一条消息必须是助手提出的「命令:」回复。",
        )
    extracted = _parse_command_line_anywhere(str(msgs[-1].get("content", "")))
    if extracted is None:
        raise HTTPException(
            status_code=400,
            detail="最后一条助手消息中未找到可识别的「命令:」行。",
        )
    pc = (pending_command or "").strip()
    if not pc or pc != extracted.strip():
        raise HTTPException(
            status_code=400,
            detail="pending_command 与助手当前提出的命令不一致，请刷新页面后重试。",
        )
    return pc


@app.post("/api/chat", response_model=ChatResponse)
async def chat_proxy(body: ChatRequest) -> ChatResponse:
    base = (body.ollama_base or DEFAULT_OLLAMA_BASE).rstrip("/")
    ollama_url = f"{base}/api/chat"
    system_text = (body.system_prompt or "").strip() or DEFAULT_SYSTEM_PROMPT

    msgs: list[dict[str, Any]] = _ensure_system(
        [m.model_dump() for m in body.messages],
        system_text,
    )

    command_rounds = 0

    try:
        async with httpx.AsyncClient(timeout=OLLAMA_HTTP_TIMEOUT) as client:
            if body.install_command_action == "approve":
                cmd = _validate_pending_command(msgs, body.pending_command)
                if not _looks_like_install_command(cmd):
                    raise HTTPException(
                        status_code=400,
                        detail="当前命令不属于需确认的安装类命令，请用普通发送流程。",
                    )
                command_rounds += 1
                code, out, err = await asyncio.to_thread(_run_shell_command, cmd)
                msgs.append(
                    {"role": "user", "content": _format_tool_message(code, out, err)}
                )

            elif body.install_command_action == "reject":
                cmd = _validate_pending_command(msgs, body.pending_command)
                msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "【用户拒绝执行安装命令】模型曾提出执行：\n"
                            f"{cmd}\n"
                            "该命令未被执行。请不要假设软件已安装。"
                            "请用「回答:」向用户说明影响、风险或替代方案；"
                            "若仍需其它非安装类操作，再用「命令:」。"
                        ),
                    }
                )

            elif body.run_command_action == "approve":
                cmd = _validate_pending_command(msgs, body.pending_command)
                if _looks_like_install_command(cmd):
                    raise HTTPException(
                        status_code=400,
                        detail="该命令属于安装类，请在「待确认的安装命令」面板中确认。",
                    )
                command_rounds += 1
                code, out, err = await asyncio.to_thread(_run_shell_command, cmd)
                msgs.append(
                    {"role": "user", "content": _format_tool_message(code, out, err)}
                )

            elif body.run_command_action == "reject":
                cmd = _validate_pending_command(msgs, body.pending_command)
                msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "【用户取消执行命令】以下命令未被执行：\n"
                            f"{cmd}\n"
                            "请用「回答:」向用户说明或给出替代方案；如需再执行，请用「命令:」提出新命令。"
                        ),
                    }
                )

            for _ in range(MAX_CMD_ROUNDS):
                try:
                    turn = await _ollama_chat(
                        client, ollama_url, body.model, msgs
                    )
                except httpx.ConnectError as e:
                    raise HTTPException(
                        status_code=502,
                        detail=f"无法连接 Ollama：{base}。请确认 Ollama 已启动。",
                    ) from e
                except httpx.TimeoutException as e:
                    raise HTTPException(
                        status_code=504,
                        detail=(
                            "Ollama 响应超时（推理模型可能需数分钟）。"
                            "已把单次请求上限设为 15 分钟，若仍超时请缩短问题或换更小模型。"
                        ),
                    ) from e

                msgs.append({"role": "assistant", "content": turn.stored})
                cmd = _parse_command_line_anywhere(turn.parse)
                if cmd is None:
                    cmd = _parse_command_line_anywhere(turn.stored)
                if cmd is None:
                    cmd = _extract_embedded_suggested_command(turn.parse)
                if cmd is None:
                    cmd = _extract_embedded_suggested_command(turn.stored)

                if cmd is None:
                    break

                if cmd == "":
                    msgs.append(
                        {
                            "role": "user",
                            "content": (
                                "【系统】「命令:」后未检测到可执行命令。"
                                "请输出「命令:」+ 一条 shell 命令，或输出「回答:」+ 给用户的最终答复。"
                            ),
                        }
                    )
                    continue

                if _looks_like_install_command(cmd):
                    return ChatResponse(
                        content="助手请求执行安装类命令，请在下方确认或拒绝后再继续。",
                        messages=[
                            ChatMessage(role=m["role"], content=m["content"])
                            for m in msgs
                        ],
                        ollama_url=ollama_url,
                        model=body.model,
                        command_rounds=command_rounds,
                        awaiting_install_confirm=True,
                        awaiting_run_confirm=False,
                        pending_command=cmd,
                        reasoning_preview=None,
                    )

                preview = _reasoning_preview_for_run(str(msgs[-1].get("content", "")), cmd)
                return ChatResponse(
                    content="请在下方面板查看推理说明与待执行命令，确认后再执行。",
                    messages=[
                        ChatMessage(role=m["role"], content=m["content"]) for m in msgs
                    ],
                    ollama_url=ollama_url,
                    model=body.model,
                    command_rounds=command_rounds,
                    awaiting_install_confirm=False,
                    awaiting_run_confirm=True,
                    pending_command=cmd,
                    reasoning_preview=preview,
                )

            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"命令执行轮数超过上限 {MAX_CMD_ROUNDS}，已中止。",
                )

    except HTTPException:
        raise

    last = msgs[-1]
    if last.get("role") != "assistant":
        final_raw = ""
    else:
        final_raw = str(last.get("content", ""))

    display_content = _strip_answer_prefix(final_raw)

    return ChatResponse(
        content=display_content,
        messages=[ChatMessage(role=m["role"], content=m["content"]) for m in msgs],
        ollama_url=ollama_url,
        model=body.model,
        command_rounds=command_rounds,
        awaiting_install_confirm=False,
        awaiting_run_confirm=False,
        pending_command=None,
        reasoning_preview=None,
    )


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/pic", StaticFiles(directory=PIC_DIR), name="pic")
