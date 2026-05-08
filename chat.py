import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()
model_path = os.environ["MODEL_PATH"]

SYSTEM_PROMPT = (
    "You are a helpful assistant with tool access. "
    "If a tool is needed, respond with JSON only in this shape: "
    '{"name":"tool_name","arguments":{"arg":"value"}}. '
    "If no tool is needed, answer normally."
)


def get_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def get_torch_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def enable_gpu_optimizations() -> None:
    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def get_current_time(city: str = "New York") -> dict[str, str]:
    # Demo tool. A real weather/search tool would call an API here instead.
    return {
        "city": city,
        "current_time": datetime.now().astimezone().isoformat(),
    }


def read_text_file(path: str) -> dict[str, str]:
    file_path = Path(path).expanduser()
    return {
        "path": str(file_path),
        "content": file_path.read_text(encoding="utf-8"),
    }


TOOLS = [
    {
        "name": "get_current_time",
        "description": "Returns the current local time. Accepts a city label for display.",
        "parameters": {
            "city": {
                "description": "The city label associated with the time request.",
                "type": "str",
                "default": "New York",
            }
        },
    },
    {
        "name": "read_text_file",
        "description": "Reads a UTF-8 text file from disk.",
        "parameters": {
            "path": {
                "description": "Absolute or relative path to the text file.",
                "type": "str",
            }
        },
    },
]

TOOL_REGISTRY = {
    "get_current_time": get_current_time,
    "read_text_file": read_text_file,
}


def render_prompt(messages: list[dict[str, str]], tools: list[dict[str, Any]] | None) -> str:
    parts = [f"<|system|>{SYSTEM_PROMPT}"]
    if tools:
        parts.append(f"<|tool|>{json.dumps(tools)}<|/tool|>")
    parts.append("<|end|>")

    for message in messages:
        parts.append(f"<|{message['role']}|>{message['content']}<|end|>")

    parts.append("<|assistant|>")
    return "".join(parts)


def generate_text(prompt: str, max_new_tokens: int = 300, temperature: float = 0.0) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = inputs.to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=0.9,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def extract_tool_call(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    if not isinstance(data, dict):
        return None
    if "name" not in data or "arguments" not in data:
        return None
    if data["name"] not in TOOL_REGISTRY:
        return None
    if not isinstance(data["arguments"], dict):
        return None
    return data


def execute_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    tool_name = tool_call["name"]
    tool_args = tool_call["arguments"]
    tool_result = TOOL_REGISTRY[tool_name](**tool_args)
    return {
        "tool_name": tool_name,
        "arguments": tool_args,
        "result": tool_result,
    }


enable_gpu_optimizations()

device = get_device()
dtype = get_torch_dtype()

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=dtype,
    attn_implementation="sdpa",
    device_map=device if torch.cuda.is_available() else None,
)
model.eval()

messages = [{"role": "user", "content": input("You: ")}]

for _ in range(3):
    prompt = render_prompt(messages, TOOLS)
    print(prompt)
    assistant_text = generate_text(prompt)
    tool_call = extract_tool_call(assistant_text)

    if tool_call is None:
        print(assistant_text)
        break

    tool_payload = execute_tool_call(tool_call)
    messages.append({"role": "assistant", "content": json.dumps(tool_call)})
    messages.append(
        {
            "role": "user",
            "content": (
                "Tool result:\n"
                f"{json.dumps(tool_payload, ensure_ascii=True)}\n"
                "Use this result to answer the original request. "
                "If another tool is required, return another JSON tool call."
            ),
        }
    )
else:
    print("Stopped after 3 tool calls to avoid an infinite loop.")
