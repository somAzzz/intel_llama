#!/usr/bin/env python3
"""测试本地 llama.cpp server 是否正常运行

参考 Gemma 4 官方最佳实践:
- temperature=1.0, top_p=0.95, top_k=64
- Gemma 4 支持 system prompt
- thinking 模式可通过 <|think|> 开启
"""

import json
import re
import time

import requests

BASE_URL = "http://localhost:8080"

# Gemma 4 推荐采样参数
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


def strip_think_tags(content: str) -> str:
    """移除 Gemma 4 thinking 模式的 <|think|> 标签和内部内容"""
    # 移除 <|think|>...</think|> 块
    content = re.sub(r"<\|think\|>.*?<\|\/think\|>", "", content, flags=re.DOTALL)
    # 清理可能残留的标签
    content = re.sub(r"<\|think\|>|<|\/think\|>", "", content)
    return content.strip()


def clean_response(content: str) -> str:
    """清理响应中的 thinking 块，保留最终回复"""
    return strip_think_tags(content)


def print_speed(elapsed: float, text: str, tokens: int = None):
    """打印生成速度信息"""
    if tokens is None:
        # 粗略估算: 平均每个 token 约 4 个字符
        tokens = len(text) // 4
    if elapsed > 0 and tokens > 0:
        speed = tokens / elapsed
        print(f"  速度: {speed:.1f} tokens/s ({tokens} tokens, {elapsed:.1f}s)")
    else:
        print(f"  耗时: {elapsed:.1f}s")


def test_health():
    """测试服务器健康状态"""
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
        print(f"✓ 健康检查: {resp.status_code}")
        if resp.text:
            print(f"  响应: {resp.text[:200]}")
        return True
    except requests.exceptions.ConnectionError:
        print("✗ 连接失败 - 服务可能未启动")
        return False
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def test_model_info():
    """获取模型信息"""
    try:
        resp = requests.get(f"{BASE_URL}/v1/models", timeout=10)
        print(f"\n✓ 模型列表: {resp.status_code}")
        if resp.ok:
            data = resp.json()
            for model in data.get("data", []):
                print(f"  - {model.get('id')}")
        return resp.ok
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def test_chat_completion():
    """测试聊天功能 - Gemma 4 支持 system prompt"""
    payload = {
        "messages": [
            {"role": "system", "content": "你是一个友好的AI助手。"},
            {"role": "user", "content": "请用一句话介绍自己。"},
        ],
        "max_tokens": 5000,
        **SAMPLING,
    }
    try:
        start = time.time()
        resp = requests.post(
            f"{BASE_URL}/v1/chat/completions", json=payload, timeout=60
        )
        elapsed = time.time() - start
        print(f"\n✓ 聊天测试: {resp.status_code}")
        if resp.ok:
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            cleaned = clean_response(content)
            print(f"  回复: {cleaned[:300]}")
            usage = data.get("usage", {})
            tokens = usage.get("completion_tokens")
            print_speed(elapsed, cleaned, tokens)
        else:
            print(f"  错误: {resp.text[:200]}")
        return resp.ok
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def test_math():
    """测试数学能力"""
    payload = {
        "messages": [{"role": "user", "content": "请计算: 234 * 567 = ?"}],
        "max_tokens": 5000,
        **SAMPLING,
    }
    try:
        start = time.time()
        resp = requests.post(
            f"{BASE_URL}/v1/chat/completions", json=payload, timeout=60
        )
        elapsed = time.time() - start
        print(f"\n✓ 数学测试: {resp.status_code}")
        if resp.ok:
            content = resp.json()["choices"][0]["message"]["content"]
            cleaned = clean_response(content)
            print("  问题: 234 * 567 = ?")
            print(f"  回复: {cleaned[:200]}")
            usage = resp.json().get("usage", {})
            tokens = usage.get("completion_tokens")
            print_speed(elapsed, cleaned, tokens)
        return resp.ok
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def test_code():
    """测试代码生成能力"""
    payload = {
        "messages": [
            {
                "role": "user",
                "content": "用 Python 写一个求斐波那契数列的函数，只写代码不需要解释。",
            }
        ],
        "max_tokens": 5000,
        **SAMPLING,
    }
    try:
        start = time.time()
        resp = requests.post(
            f"{BASE_URL}/v1/chat/completions", json=payload, timeout=180
        )
        elapsed = time.time() - start
        print(f"\n✓ 代码生成测试: {resp.status_code}")
        if resp.ok:
            content = resp.json()["choices"][0]["message"]["content"]
            cleaned = clean_response(content)
            print(f"  回复:\n{cleaned[:500]}")
            usage = resp.json().get("usage", {})
            tokens = usage.get("completion_tokens")
            print_speed(elapsed, cleaned, tokens)
        return resp.ok
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def test_multiturn():
    """测试多轮对话 - Gemma 4 支持 system prompt"""
    messages = [
        {"role": "system", "content": "你是一个记忆助手，请记住用户说的信息。"},
        {"role": "user", "content": "我叫小明，住在上海。"},
        {"role": "assistant", "content": "好的，我记住你叫小明，住在上海了。"},
        {"role": "user", "content": "请问我叫什么名字？"},
    ]
    try:
        start = time.time()
        resp = requests.post(
            f"{BASE_URL}/v1/chat/completions",
            json={"messages": messages, "max_tokens": 5000, **SAMPLING},
            timeout=60,
        )
        elapsed = time.time() - start
        print(f"\n✓ 多轮对话测试: {resp.status_code}")
        if resp.ok:
            content = resp.json()["choices"][0]["message"]["content"]
            cleaned = clean_response(content)
            print(f"  回复: {cleaned[:200]}")
            usage = resp.json().get("usage", {})
            tokens = usage.get("completion_tokens")
            print_speed(elapsed, cleaned, tokens)
        return resp.ok
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def test_reasoning():
    """测试推理能力"""
    payload = {
        "messages": [
            {
                "role": "user",
                "content": "如果所有的猫都是动物，有些动物喜欢睡觉，猫A是动物。请问猫A喜欢睡觉吗？请解释你的推理过程。",
            }
        ],
        "max_tokens": 5000,
        **SAMPLING,
    }
    try:
        start = time.time()
        resp = requests.post(
            f"{BASE_URL}/v1/chat/completions", json=payload, timeout=90
        )
        elapsed = time.time() - start
        print(f"\n✓ 推理测试: {resp.status_code}")
        if resp.ok:
            content = resp.json()["choices"][0]["message"]["content"]
            cleaned = clean_response(content)
            print(f"  回复:\n{cleaned[:]}")
            usage = resp.json().get("usage", {})
            tokens = usage.get("completion_tokens")
            print_speed(elapsed, cleaned, tokens)
        return resp.ok
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def test_streaming():
    """测试流式输出 - 正确解析 SSE 数据"""
    payload = {
        "messages": [{"role": "user", "content": "写一首关于春天的诗，每行一句。"}],
        "max_tokens": 5000,
        "stream": True,
        **SAMPLING,
    }
    try:
        print("\n✓ 流式输出测试:")
        start = time.time()
        response = requests.post(
            f"{BASE_URL}/v1/chat/completions", json=payload, timeout=90, stream=True
        )
        if response.ok:
            full_content = []
            for line in response.iter_lines():
                if line:
                    line_str = line.decode("utf-8")
                    if line_str.startswith("data: "):
                        data_str = line_str[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = (
                                chunk.get("choices", [{}])[0]
                                .get("delta", {})
                                .get("content", "")
                            )
                            if delta:
                                print(delta, end="", flush=True)
                                full_content.append(delta)
                        except json.JSONDecodeError:
                            pass
            elapsed = time.time() - start
            full_text = "".join(full_content)
            print()
            print_speed(elapsed, full_text)
            return True
        else:
            print(f"  错误: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ 错误: {e}")
        return False


def main():
    print("=" * 60)
    print("测试本地 LLM 模型 (llama.cpp server)")
    print("采样参数: temperature=1.0, top_p=0.95, top_k=64")
    print("=" * 60)

    results = []
    results.append(("健康检查", test_health()))
    results.append(("模型信息", test_model_info()))
    results.append(("聊天功能", test_chat_completion()))
    results.append(("数学能力", test_math()))
    results.append(("代码生成", test_code()))
    results.append(("多轮对话", test_multiturn()))
    results.append(("逻辑推理", test_reasoning()))
    results.append(("流式输出", test_streaming()))

    print("\n" + "=" * 60)
    print("结果汇总:")
    for name, ok in results:
        status = "✓ 通过" if ok else "✗ 失败"
        print(f"  {status}: {name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
