# Learning Journey: Building a Python AI Agent from Scratch

This document traces the five learning units that led to building [`agent.py`](../agent.py)—a Python AI agent powered by the OpenRouter API, OpenAI-style tool calling, and local JSON persistent memory—without relying on a third-party agent framework.

> **Evidence Note:** Screenshots in [`images/`](../images/) document Units 3, 4, and 5 directly. Units 1 and 2 capture foundational concepts studied before writing the first OpenRouter script and do not have separate screenshots in `images/`.

---

## Unit 1 — Understanding LLMs

Before writing API code, the first step was understanding what a Large Language Model (LLM) actually takes in, computes, and returns.

### Core Concepts

- **Model:** An LLM is a neural network trained on large amounts of text to predict the next token given prior context. In this project, the model identifier sent to OpenRouter is `nvidia/nemotron-3.5-super-vl:free`.
- **Tokens:** LLMs do not read raw characters or whole words directly; text is split into subword units called **tokens**. Input prompts and generated replies are both measured in tokens, which determines cost, latency, and how much text fits into a single request.
- **Prompts:** A prompt is the structured input given to the model. Instead of a single raw string, chat completion APIs organize prompts as a list of role-tagged messages—for example, `{"role": "user", "content": "..."}`, assistant replies, and tool outputs (`"role": "tool"`).
- **Context Window:** The context window is the maximum total number of tokens (input messages + tool definitions + conversation history + output) the model can attend to in one request. Because HTTP LLM APIs are stateless, **everything the model needs to know for the current step must be sent again inside `messages`**.
- **Inference:** Inference is the forward pass where the hosted model processes the input tokens and generates output tokens. Unlike running a local model on your own GPU, here inference runs remotely on OpenRouter's backend providers and is accessed over HTTPS.

### Why This Matters for the Agent

Understanding that LLM inference is **stateless** explains the entire design of [`agent.py`](../agent.py):
- The model has no built-in memory of previous script runs—so persistent facts must be stored externally (in `memory.json`) and retrieved on demand.
- Inside a multi-step task, the model also forgets its own tool requests unless we append `assistant_message` and each `"role": "tool"` result back into `messages` before the next inference call.

**Connection to Unit 2:** Once you know an LLM is just a stateless text/JSON-in, text/JSON-out inference service running on a remote server, the next question is: *how does Python talk to a remote server?* That requires understanding APIs and HTTP.

---

## Unit 2 — Understanding APIs

To connect Python to a hosted LLM, we need an **Application Programming Interface (API)**—a structured contract that lets one program send data to another program over a network and receive a predictable response.

### Core Concepts

- **HTTP (`GET` vs. `POST`):**
  - `GET` requests typically retrieve an existing resource without sending a large request body.
  - `POST` requests send a payload (such as a model name, message history, and tool schemas) in the request body so the server can process it and return a generated result. Chat completions use `POST` because you are submitting conversation data to generate a new completion.
- **JSON (JavaScript Object Notation):** JSON is the standard lightweight key-value data format used by web APIs. Python dictionaries and lists map cleanly to JSON objects and arrays using `json.dumps()` / `json.loads()` or `requests`'s `json=...` and `.json()` helpers.
- **API Keys & Authentication:** Hosted LLM providers identify callers and enforce rate limits or billing using a secret token sent in an HTTP header:
  ```python
  headers = {
      "Authorization": f"Bearer {api_key}",
      "Content-Type": "application/json"
  }
  ```
  - `Authorization: Bearer <token>` authenticates the request.
  - `Content-Type: application/json` tells the server the body is JSON-formatted.
- **Making HTTP Requests in Python:** Using the `requests` library, Python sends an HTTPS `POST` request with headers, a JSON payload, and a timeout, then checks the HTTP status code (`response.raise_for_status()`) before parsing the JSON response.

### From Theory to Code

In this repository, the exact HTTP pattern looks like this (excerpted from [`examples/basic_openrouter_request.py`](../examples/basic_openrouter_request.py)):

```python
response = requests.post(
    url,
    headers=headers,
    json=data,
    timeout=60
)

# Check response
response.raise_for_status()

# Convert JSON response into Python dictionary
result = response.json()
```

Using `timeout=60` prevents the script from hanging forever if a remote server stalls, and `response.raise_for_status()` ensures HTTP errors (such as `401 Unauthorized` from a bad API key or `429 Too Many Requests`) fail loudly instead of crashing later while indexing missing JSON keys.

**Connection to Unit 3:** With HTTP `POST`, headers, JSON, and `requests` clear, the next step was pointing this exact pattern at a real LLM gateway: **OpenRouter**.

---

## Unit 3 — Experimenting with OpenRouter

### What OpenRouter Does

[OpenRouter](https://openrouter.ai/) provides a unified API endpoint (`https://openrouter.ai/api/v1/chat/completions`) that follows the OpenAI Chat Completions format while routing requests to many different LLM providers and models behind a single API key.

### First Python-to-LLM Experiment

Before building tools or loops, the first working script was a single-turn API test (preserved in [`examples/basic_openrouter_request.py`](../examples/basic_openrouter_request.py), originally tested as `main.py`):

1. **Configure API Key:** Store `OPENROUTER_API_KEY` in a `.env` file and load it with `python-dotenv` (`load_dotenv()` + `os.getenv("OPENROUTER_API_KEY")`) rather than hardcoding secrets into source files.
2. **Select a Model:** Choose `nvidia/nemotron-3.5-super-vl:free`.
3. **Send a Single Prompt:** Send a `messages` array with one `"user"` message and extract `result["choices"][0]["message"]["content"]`.

```python
import os
import requests
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Get API key
api_key = os.getenv("OPENROUTER_API_KEY")
print("API key loaded:", bool(api_key))
print("API key length:", len(api_key) if api_key else 0)

# API endpoint
url = "https://openrouter.ai/api/v1/chat/completions"

# Request headers
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

# Request body
data = {
    "model": "nvidia/nemotron-3.5-super-vl:free",
    "messages": [
        {
            "role": "user",
            "content": "Hello! Say hi."
        }
    ]
}

# Send POST request
response = requests.post(
    url,
    headers=headers,
    json=data,
    timeout=60
)

# Check response
response.raise_for_status()

# Convert JSON response into Python dictionary
result = response.json()
print("MODEL USED:", result["model"])

# Extract AI's response
answer = result["choices"][0]["message"]["content"]

print("\nAI RESPONSE:")
print(answer)
```

### Visual Evidence & Terminal Output

![First successful OpenRouter API request in Python](../images/unit3_01_openrouter_api_test.jpg)

In this screenshot from the initial `main.py` test run:
- `API key loaded: True` and `API key length: 73` confirmed the key was present in memory without printing the secret itself.
- `MODEL USED: nvidia/nemotron-3.5-super-vl:free` confirmed which model OpenRouter routed the request to.
- The model returned a plain conversational reply to the test prompt in `choices[0]["message"]["content"]`. *(Note: the example script in this repo was later sanitized to use `"Hello! Say hi."` and `load_dotenv()`.)*

### Understanding Request & Response Structure

- **Request body:** Requires `"model"` and `"messages"`.
- **Response body:** Returns `"model"` plus a `"choices"` list; `choices[0]["message"]` holds the assistant message object (`"role"`, `"content"`, and—once tools are added—optional `"tool_calls"`).

**Connection to Unit 4:** At this stage, the script was just a **one-shot chatbot**: it could generate text, but it could not perform reliable arithmetic via Python functions or read/write files on disk. Turning it into an **AI agent** required giving the LLM tools and putting the API call inside a loop.

---

## Unit 4 — Understanding AI Agents

### Chatbot vs. AI Agent

| Aspect | Simple LLM Call (`basic_openrouter_request.py`) | AI Agent (`agent.py`) |
| --- | --- | --- |
| **Execution** | Single request → single response → exit | `while True` loop until no more tool calls are requested |
| **Capabilities** | Text generation only | Text generation + executing local Python functions |
| **State** | Stateless single prompt | Accumulates `messages` during the run and persists user data in `memory.json` |

### Key Agent Concepts Implemented

1. **Tool Calling & Function Schemas:**
   The LLM does not execute Python directly. Instead, our code sends a `tools` array describing each Python function's `name`, `description`, and JSON Schema `parameters`, along with `"tool_choice": "auto"`. That lets the model decide *whether* to reply directly or ask our program to run a tool.
2. **The Agent Loop:**
   Because a task might require one tool call, multiple chained tool calls, or none at all, the API call sits inside a `while True` loop.
3. **Function Execution:**
   When `assistant_message.get("tool_calls")` is non-empty, Python looks up the requested `function_name` in `available_functions`, parses `tool_call["function"]["arguments"]` with `json.loads()`, and calls `function(**arguments)`.
4. **Returning Tool Results to the Model:**
   Why does the agent append *both* the assistant's `tool_calls` message and the `"role": "tool"` result back into `messages`?
   - The model needs to see *which* `tool_call_id` each result corresponds to (`"tool_call_id": tool_call["id"]`) and what value Python returned (`"content": json.dumps(tool_result)`).
   - On the next iteration of `while True`, the model sees the tool output in context and can either call *another* tool (chaining) or compose the final natural-language answer.
5. **Memory:**
   Because the conversation resets when the script exits, `read_memory` and `save_memory` expose a local JSON file (`memory.json`) as tools so the model can save and recall user details across separate runs.
6. **Planning & Execution (Within This Implementation):**
   There is no separate planner module; instead, multi-step planning emerges inside the loop itself when the LLM sequences tool calls across turns based on the prompt and intermediate tool outputs.

### Agent Decision & Execution Flow

```mermaid
flowchart TD
    A[User enters prompt] --> B[Initialize messages list]
    B --> C[POST to OpenRouter with messages + tools]
    C --> D{assistant_message has tool_calls?}
    D -- No --> E[Print final AGENT RESPONSE and break]
    D -- Yes --> F[Append assistant_message to messages]
    F --> G[Loop over each tool_call]
    G --> H[Parse JSON arguments & validate tool name]
    H --> I[Execute Python function]
    I --> J[Print tool name & result]
    J --> K[Append role='tool' message with tool_call_id]
    K --> C
```

### Visual Evidence: Chained Tool Execution in Action

![Chained addition and multiplication tool calls in agent.py](../images/unit4_01_chained_tool_calling.jpg)

This screenshot captures an earlier run of `agent.py` (when the input prompt asked `"What should I calculate?"`):
- **Single-tool turn (top):** `78 times 2 is 156.`
- **Chained multi-tool turn (bottom):** User entered `"Add 125 and 375, then multiply the result by 2."`
  1. The model first emitted a tool call for `add_numbers` (`125` and `375`) → Python executed it and printed `Result: 500`.
  2. After receiving `500` in `messages`, the model emitted a second tool call for `multiply_numbers` (`500` and `2`) → Python executed it and printed `Result: 1000`.
  3. With no further `tool_calls`, the loop printed the final answer and exited.

**Connection to Unit 5:** With the loop, tool schemas, and memory pattern clear conceptually, Unit 5 puts every piece together in [`agent.py`](../agent.py).

---

## Unit 5 — Building the Python AI Agent

[`agent.py`](../agent.py) combines all concepts from Units 1–4 into a single 231-line script.

### 1. Project Architecture

```text
python-ai-agent/
├── agent.py                          # Main agent: OpenRouter API, tools, loop, JSON memory
├── examples/
│   └── basic_openrouter_request.py   # Unit 3 single-turn OpenRouter request example
├── docs/
│   └── learning-journey.md           # This five-unit learning record
├── images/                           # Screenshots documenting Units 3–5
├── memory.example.json               # Safe empty schema template for memory.json
├── requirements.txt                  # External dependencies (requests, python-dotenv)
├── .env.example                      # Safe placeholder for OPENROUTER_API_KEY
└── .gitignore                        # Keeps .env, memory.json, venvs, and caches out of Git
```

### 2. Environment Variables & API Security

At the top of [`agent.py`](../agent.py), credentials are loaded from `.env` instead of being written into source code:

```python
import os
import json
import requests
from dotenv import load_dotenv

# LOAD API KEY
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

url = "https://openrouter.ai/api/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}
```

- **Why `.env` + `.gitignore`:** Keeping secrets in `.env` and listing `.env` in [`.gitignore`](../.gitignore) ensures API keys are never committed to GitHub. [`.env.example`](../.env.example) documents the required variable name (`OPENROUTER_API_KEY`) safely.

### 3. Persistent JSON Memory (`read_memory` & `save_memory`)

Earlier experimentation included a standalone `memory_test.py` script (visible in the terminal history of the screenshot below) before integrating memory directly into `agent.py`. In [`agent.py`](../agent.py), persistent memory is backed by `memory.json`:

```python
def read_memory():
    with open("memory.json", "r") as file:
        memory = json.load(file)

    return memory


def save_memory(category, information):
    memory = read_memory()

    if category == "name":
        memory["name"] = information

    elif category == "interests":
        if information not in memory["interests"]:
            memory["interests"].append(information)

    elif category == "facts":
        if information not in memory["facts"]:
            memory["facts"].append(information)

    else:
        return "Invalid memory category"

    with open("memory.json", "w") as file:
        json.dump(memory, file, indent=4)

    return "Memory saved successfully"
```

- **Why this structure works:**
  - `name` stores a single string, while `interests` and `facts` are lists guarded by `if information not in ...` so repeated facts aren't duplicated.
  - Because `memory.json` is stored on disk (outside Python's temporary RAM), information saved in one run remains available in future runs.
  - [`memory.example.json`](../memory.example.json) provides the clean initial structure (`{"name": "", "interests": [], "facts": []}`), while real `memory.json` is excluded in [`.gitignore`](../.gitignore) so personal user data stays private.

### 4. Calculator Tools (`add_numbers` & `multiply_numbers`)

```python
def add_numbers(a, b):
    return a + b


def multiply_numbers(a, b):
    return a * b
```

Delegated arithmetic lets Python compute exact numeric results rather than relying on LLM token prediction.

### 5. Tool Schemas & Function Dispatch Table

[`agent.py`](../agent.py) defines `tools` (JSON descriptions sent to OpenRouter) and `available_functions` (the Python lookup dictionary):

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "add_numbers",
            "description": "Add two numbers together.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },
    # ... multiply_numbers, read_memory, and save_memory schemas ...
]

available_functions = {
    "add_numbers": add_numbers,
    "multiply_numbers": multiply_numbers,
    "read_memory": read_memory,
    "save_memory": save_memory
}
```

Note how `save_memory`'s schema constrains `"category"` with `"enum": ["name", "interests", "facts"]`, guiding the LLM to emit only categories that `save_memory()` accepts.

### 6. Agent Execution Loop & Error Handling

```python
user_prompt = input("\nwhat is UPPPPPP!!\n\n")

messages = [
    {"role": "user", "content": user_prompt}
]

while True:

    data = {
        "model": "nvidia/nemotron-3.5-super-vl:free",
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto"
    }

    response = requests.post(
        url,
        headers=headers,
        json=data,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()
    assistant_message = result["choices"][0]["message"]

    tool_calls = assistant_message.get("tool_calls")

    if not tool_calls:
        print("\nAGENT RESPONSE:")
        print(assistant_message["content"])
        break

    messages.append(assistant_message)

    for tool_call in tool_calls:
        function_name = tool_call["function"]["name"]

        arguments = json.loads(
            tool_call["function"]["arguments"]
        )

        if function_name not in available_functions:
            raise ValueError("Unknown tool requested")

        function = available_functions[function_name]

        tool_result = function(**arguments)

        print(f"\nTool executed: {function_name}")
        print(f"Result: {tool_result}")

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": json.dumps(tool_result)
        })
```

#### Error Handling & Guardrails Present in `agent.py`

- **Network timeout (`timeout=60`):** Bounds waiting time on the OpenRouter HTTP call.
- **HTTP status check (`response.raise_for_status()`):** Raises an error immediately if the OpenRouter API returns an unsuccessful status code.
- **Tool allowlist check (`if function_name not in available_functions`):** Raises `ValueError("Unknown tool requested")` instead of attempting unsafe dynamic execution if the model requests an unknown function.
- **Category validation (`save_memory`):** Returns `"Invalid memory category"` for unsupported category names.
- **Current limitations:** `agent.py` does not wrap `open("memory.json", "r")`, `json.loads()`, or `requests.post()` in `try/except` blocks—so `memory.json` must exist before running `agent.py` (copied from `memory.example.json`), and invalid JSON tool arguments or network failures will raise standard Python exceptions.

### 7. Visual Evidence: Saving & Reading Persistent Memory

#### Saving to `memory.json` across separate runs

![Saving user name and interests into memory.json](../images/unit5_01_persistent_memory_save.jpg)

In this screenshot:
1. Run 1: The user asked the agent to remember their name → the model chose `save_memory`, Python wrote the `"name"` field to `memory.json`, returned `"Memory saved successfully"`, and the agent replied confirming it.
2. Run 2: User typed `"i am interested in ai, remember that"` → the model chose `save_memory` again, Python appended `"AI"` to `"interests"` in `memory.json` (shown open in the top editor pane), and the agent confirmed.

#### Reading back `memory.json` & running calculator tools

![Reading persisted memory and executing add_numbers in agent.py](../images/unit5_02_persistent_memory_read.jpg)

In this screenshot:
1. Run 1: User asked `"what is my name and what are my interests"` → the model called `read_memory`, received the saved JSON memory dictionary (`name`, `interests`, `facts`), and formatted the answer cleanly.
2. Run 2: User asked `"What is 125 + 375?"` → the model called `add_numbers`, received `500`, and returned `125 + 375 = **500**.`.

*(Note: In these earlier screenshots, the CLI prompt was `"What should I do?"`; in the current [`agent.py`](../agent.py#L159), it is `"\nwhat is UPPPPPP!!\n\n"`.)*

### 8. How to Install and Run

1. Create and activate a Python virtual environment, then install dependencies from [`requirements.txt`](../requirements.txt):
   ```bash
   pip install -r requirements.txt
   ```
2. Copy [`.env.example`](../.env.example) to `.env` and add your OpenRouter API key:
   ```env
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   ```
3. Copy [`memory.example.json`](../memory.example.json) to `memory.json` so `read_memory()` and `save_memory()` have a valid JSON file to read and update.
4. Run the agent:
   ```bash
   python agent.py
   ```
