# Python AI Agent (OpenRouter)

A lightweight Python AI agent built from scratch using the **OpenRouter Chat Completions API**, OpenAI-compatible **tool calling**, and **JSON-based persistent memory**—without relying on external agent frameworks.

For the full five-unit walkthrough of how this agent was built from basic LLM and HTTP concepts up to tool calling and memory, see the **[Learning Journey Documentation](docs/learning-journey.md)**.

## What I Learned

Building this project step by step took me through the progression:

`LLM → API → OpenRouter → Tool Calling → Agent Loop → Persistent Memory`

- **LLM:** Understanding how a language model generates responses from prompts and why stateless API calls need full context in `messages`.
- **API:** Communicating with a remote model programmatically using HTTP `POST` requests, headers, and JSON payloads.
- **OpenRouter:** Connecting Python to hosted models (such as `nvidia/nemotron-3.5-super-vl:free`) through a single OpenAI-compatible endpoint.
- **Tool Calling:** Describing Python functions with JSON schemas so the model can request actions instead of guessing answers or writing plain text only.
- **Agent Loop:** Running a `while True` loop that executes requested Python tools, appends the tool results back into `messages`, and continues until the model gives a final answer.
- **Persistent Memory:** Storing and retrieving user details across separate runs using a local `memory.json` file.

## Features

- **Direct OpenRouter Integration:** Connects to `https://openrouter.ai/api/v1/chat/completions` (`nvidia/nemotron-3.5-super-vl:free`) using `requests`.
- **Interactive Tool-Calling Loop:** Runs a `while True` loop in [`agent.py`](agent.py) that supports single or chained tool calls before returning the final answer.
- **Custom Python Calculator Tools:** Exact arithmetic via `add_numbers(a, b)` and `multiply_numbers(a, b)`.
- **Persistent JSON Memory:** Reads and saves user `name`, `interests`, and `facts` across runs via `read_memory()` and `save_memory(category, information)` backed by `memory.json`.
- **Environment-Based Secret Management:** Loads `OPENROUTER_API_KEY` from `.env` via `python-dotenv`.

## Technology Stack

- **Python 3** (`os`, `json`)
- **[requests](https://requests.readthedocs.io/)** — HTTPS `POST` communication with OpenRouter
- **[python-dotenv](https://pypi.org/project/python-dotenv/)** — Loading environment variables from `.env`
- **[OpenRouter API](https://openrouter.ai/)** — LLM inference and tool-call routing (`nvidia/nemotron-3.5-super-vl:free`)
- **JSON** — Local persistent memory storage

## Architecture Overview

[`agent.py`](agent.py) is the main entry point. It defines four tool schemas (`tools`), maps them to Python functions (`available_functions`), accepts a CLI prompt via `input()`, and loops until the model stops requesting tool calls. An earlier single-turn API connectivity experiment is preserved in [`examples/basic_openrouter_request.py`](examples/basic_openrouter_request.py).

```text
User Input (CLI)
      │
      ▼
┌───────────────────────────────────────────┐
│  OpenRouter API (/v1/chat/completions)    │
│  Model: nvidia/nemotron-3.5-super-vl:free │
│  tool_choice: "auto"                      │
└─────────────────┬─────────────────────────┘
                  │
       Does response include tool_calls?
          ├── Yes ──▶ Execute Python function(s)
          │           (add_numbers, multiply_numbers,
          │            read_memory, save_memory)
          │                 │
          │                 ▼
          │           Append tool result ("role": "tool")
          │           to messages and loop back
          │
          └── No  ──▶ Print AGENT RESPONSE & exit
```

### Project Structure

```text
python-ai-agent/
├── agent.py                          # Main tool-calling AI agent loop
├── docs/
│   └── learning-journey.md           # Five-unit learning walkthrough
├── examples/
│   └── basic_openrouter_request.py   # Early single-turn OpenRouter API example
├── images/                           # Screenshots documenting Units 3–5
├── .env.example                      # Environment variable template
├── .gitignore                        # Excludes .env, memory.json, venvs, and caches
├── memory.example.json               # Safe empty template for memory.json
├── requirements.txt                  # Python dependencies
└── README.md                         # Project overview and setup guide
```

## Example Runs (Screenshots)

### Chained Tool Calling (`add_numbers` → `multiply_numbers`)

![Chained addition and multiplication tool execution](images/unit4_01_chained_tool_calling.jpg)

### Persistent Memory (`save_memory` → `memory.json`)

![Saving user details to persistent JSON memory](images/unit5_01_persistent_memory_save.jpg)

*(Additional screenshots and explanations are in [`docs/learning-journey.md`](docs/learning-journey.md).)*

## Available Tools & Memory

| Tool Name | Parameters | Behavior |
| --- | --- | --- |
| `add_numbers` | `a` (number), `b` (number) | Returns `a + b`. |
| `multiply_numbers` | `a` (number), `b` (number) | Returns `a * b`. |
| `read_memory` | None | Reads and returns `memory.json` (`name`, `interests`, `facts`). |
| `save_memory` | `category` (`"name"` \| `"interests"` \| `"facts"`), `information` (string) | Updates `memory.json` (deduplicating `interests` and `facts`) and returns a status message. |

## Installation & Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd my-first-python-ai-agent
```

### 2. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your OpenRouter API key

1. Obtain an API key from [OpenRouter](https://openrouter.ai/).
2. Copy [`.env.example`](.env.example) to `.env`:

   ```powershell
   # Windows PowerShell
   Copy-Item .env.example .env
   ```

   ```bash
   # macOS / Linux
   cp .env.example .env
   ```

3. Set `OPENROUTER_API_KEY` inside `.env`:

   ```env
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   ```

### 5. Initialize `memory.json`

`agent.py` reads and writes `memory.json` directly in the working directory. Copy [`memory.example.json`](memory.example.json) to `memory.json` before running:

```powershell
# Windows PowerShell
Copy-Item memory.example.json memory.json
```

```bash
# macOS / Linux
cp memory.example.json memory.json
```

## Running the Agent

Start the main agent:

```bash
python agent.py
```

Example prompts:
- `"Add 125 and 375, then multiply the result by 2."`
- `"Remember that my name is Alex and I am interested in robotics."`
- `"What is my name and what are my interests?"`

To run the earlier single-turn API test script:

```bash
python examples/basic_openrouter_request.py
```

## Security Notes

- **Never commit `.env` or API keys:** `.env` and `.env.*` (except `.env.example`) are excluded in [`.gitignore`](.gitignore).
- **Never commit personal memory data:** `memory.json` is excluded in [`.gitignore`](.gitignore); only [`memory.example.json`](memory.example.json) is tracked.
- **Tool allowlist:** `agent.py` validates model-requested function names against `available_functions` before execution and raises `ValueError` for unknown tools.

## What's Next

Currently exploring and developing with **Hermes Agent**, building on the concepts learned through this project.
