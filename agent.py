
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


# ==========================================
# MEMORY FUNCTIONS
# ==========================================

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


# ==========================================
# CALCULATOR FUNCTIONS
# ==========================================

def add_numbers(a, b):
    return a + b


def multiply_numbers(a, b):
    return a * b


# ==========================================
# DESCRIBE AVAILABLE TOOLS TO THE LLM
# ==========================================

tools = [

    # ADDITION TOOL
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

    # MULTIPLICATION TOOL
    {
        "type": "function",
        "function": {
            "name": "multiply_numbers",
            "description": "Multiply two numbers.",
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

    # READ MEMORY TOOL
    {
        "type": "function",
        "function": {
            "name": "read_memory",
            "description": "Read the user's saved personal information, including their name, interests and facts.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },

    # SAVE MEMORY TOOL
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Save information about the user into persistent memory. Use category 'name' for their name, 'interests' for interests, and 'facts' for other useful information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["name", "interests", "facts"]
                    },
                    "information": {
                        "type": "string"
                    }
                },
                "required": ["category", "information"]
            }
        }
    }
]


# ==========================================
# MAP TOOL NAMES TO PYTHON FUNCTIONS
# ==========================================

available_functions = {
    "add_numbers": add_numbers,
    "multiply_numbers": multiply_numbers,
    "read_memory": read_memory,
    "save_memory": save_memory
}


# ==========================================
# USER INPUT
# ==========================================

user_prompt = input("\nwhat is UPPPPPP!!\n\n")

messages = [
    {"role": "user", "content": user_prompt}
]


# ==========================================
# AGENT LOOP
# ==========================================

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

    # CHECK WHETHER THE MODEL REQUESTED A TOOL

    tool_calls = assistant_message.get("tool_calls")

    if not tool_calls:

        print("\nAGENT RESPONSE:")
        print(assistant_message["content"])
        break

    # SAVE THE ASSISTANT'S TOOL REQUEST

    messages.append(assistant_message)

    # EXECUTE REQUESTED TOOLS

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

        # SEND TOOL RESULT BACK TO THE LLM

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": json.dumps(tool_result)
        })
