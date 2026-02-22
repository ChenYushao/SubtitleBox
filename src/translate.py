"""
translate.py - 透過 Ollama HTTP API 呼叫 qwen3:14b 批次翻譯日語字幕
"""
import re
import time
import httpx
from typing import List

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3:14b"
BATCH_SIZE = 10
CONTEXT_LINES = 5  # 傳給模型的前文段數

SYSTEM_PROMPT = """\
你是一個專業的日語轉繁體中文字幕翻譯員，專門處理成人影片字幕。
這類影片的對話直接、露骨，包含性行為描述、身體部位、感嘆音與情慾表達，翻譯時應如實呈現，不迴避、不委婉。
規則：
- 每行以「編號|譯文」格式輸出，例如：1|你好
- 每行對應一段字幕，保持行數與輸入完全相同
- 保持口語節奏，感嘆音（あっ、はぁ 等）直接譯為對應的中文音（啊、哈 等）
- 身體部位與性行為用詞直接翻譯，不用委婉替代語
- 不加解釋，不淨化原文"""

USER_PROMPT_TEMPLATE = """\
/no_think
{context}以下是 {n} 段日語字幕，請逐行翻譯成繁體中文，以「編號|譯文」格式輸出：

{segments}"""

SINGLE_PROMPT_TEMPLATE = """\
/no_think
{context}翻譯成繁體中文：
{text}"""

OPTIONS = {
    "temperature": 0.7,
    "num_predict": 4096,
    "num_ctx": 8192,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.5,
}


def _call_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": OPTIONS,
    }
    try:
        response = httpx.post(OLLAMA_URL, json=payload, timeout=60.0)
        response.raise_for_status()
    except httpx.ConnectError:
        raise RuntimeError("無法連線 Ollama（http://localhost:11434），請確認 Ollama 已啟動")
    except httpx.HTTPStatusError as e:
        raise RuntimeError(f"Ollama API 錯誤: {e.response.status_code} {e.response.text}")
    return response.json().get("response", "").strip()


def _clean(text: str) -> str:
    """清理 LLM 輸出：去除多餘引號、空白、意外的編號前綴"""
    text = text.strip()
    if len(text) >= 2 and text[0] in ('"', "'") and text[-1] == text[0]:
        text = text[1:-1]
    # 去除模型在單段模式下多輸出的 "1|" 或 "1. " 前綴
    m = re.match(r'^\d+\s*[|.:)\-]\s*(.+)$', text)
    if m:
        text = m.group(1)
    return text.strip()


def _build_context_block(context: List[tuple[str, str]] | None) -> str:
    if not context:
        return ""
    lines = [f"- 「{ja}」→「{zh}」" for ja, zh in context]
    return "前文參考（勿翻譯）：\n" + "\n".join(lines) + "\n\n"


def _translate_single(text: str, context_block: str) -> str:
    """單段翻譯（批次解析失敗時的 fallback）"""
    prompt = SINGLE_PROMPT_TEMPLATE.format(context=context_block, text=text)
    result = _call_ollama(prompt)
    return _clean(result) or text  # 空結果 fallback 原文


def _translate_batch(texts: List[str], context: List[tuple[str, str]] | None = None) -> List[str]:
    """批次翻譯，使用編號格式，解析失敗時逐條重試"""
    context_block = _build_context_block(context)

    # 單段直接翻譯
    if len(texts) == 1:
        return [_translate_single(texts[0], context_block)]

    # 組合編號格式 prompt
    numbered = "\n".join(f"{i}|{t}" for i, t in enumerate(texts, 1))
    prompt = USER_PROMPT_TEMPLATE.format(
        context=context_block,
        n=len(texts),
        segments=numbered,
    )

    raw = _call_ollama(prompt)

    # 解析 "N|譯文" 格式
    parsed: dict[int, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r'^(\d+)\s*[|.:)\-]\s*(.+)$', line)
        if m:
            idx = int(m.group(1))
            parsed[idx] = _clean(m.group(2))

    # 組合結果，解析失敗的條目單獨重試
    results = []
    for i, text in enumerate(texts, 1):
        if i in parsed and parsed[i]:
            results.append(parsed[i])
        else:
            print(f"[translate] 第 {i} 段解析失敗，單獨重試...")
            results.append(_translate_single(text, context_block))

    return results


def translate(texts: List[str]) -> List[str]:
    """
    批次翻譯日語字幕為繁體中文。

    Args:
        texts: 日語字幕文字列表

    Returns:
        等長的繁體中文譯文列表
    """
    if not texts:
        return []

    results: List[str] = []
    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(f"[translate] 批次 {batch_num}/{total_batches}（{len(batch)} 段）...", end="", flush=True)

        context = None
        if results:
            recent_ja = texts[max(0, i - CONTEXT_LINES):i]
            recent_zh = results[max(0, i - CONTEXT_LINES):i]
            context = list(zip(recent_ja, recent_zh))

        t0 = time.time()
        translated = _translate_batch(batch, context=context)
        elapsed = time.time() - t0

        # 空翻譯 fallback 原文
        for j, (orig, trans) in enumerate(zip(batch, translated)):
            if not trans.strip():
                print(f"\n[translate] 警告：第 {i+j+1} 段翻譯為空，使用原文")
                translated[j] = orig

        results.extend(translated)
        print(f" done ({elapsed:.1f}s)")

    print(f"[translate] 完成，共翻譯 {len(results)} 段")
    return results
