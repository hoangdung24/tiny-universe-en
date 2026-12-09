---
title: "Tiny Agent: Build a Minimal ReAct Agent from Scratch"
description: "Hand-build a minimal ReAct agent in Python: wrap an LLM, define tools, build the system prompt, parse tool calls, and run the loop."
---

Live session for building the agent by hand: no recording is available yet. Search the Datawhale video channel for "【从零手搓大模型实战讲解】Tiny-Agent:动手搭建一个最小Agent系统".

After `ChatGPT` appeared and took the crown from `Bert`, large models became very popular. Many models appeared in China, a period known as the "battle of a hundred models". The ability of large models is beyond doubt. However, on some real-time questions, or on questions in some proprietary domains, large models can fall short. Therefore, we need tools to empower the large model and give it a handle. Then the model aligns with what happens in the real world. This way we get a better usable large model.

Here we build a minimal `Agent` structure by hand based on the `ReAct` approach. In fact, most of the work is calling tools. In the summer we will try to change the `ReAct` structure into an `SOP` structure.

Writing the `Agent` by hand, step by step, helps us understand the structure and operation of an `Agent` better. The following are some small examples from the `ReAct` paper.

> Paper: ***[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)***

<div style="display: flex; justify-content: center;">
    <img src="/images/tinyagent/images/React.webp" alt="ReAct loop: reasoning, action, and observation steps interleaved" style="width: 100%;" width="1477" height="1224">
</div>

## Implementation Details

### Step 1: Build the Large Model

First we need a large model. Here we use `InternLM2` as our Agent model. `InternLM2` is a general conversational large model based on `Decoder-Only`. You can use the `transformers` library to load the `InternLM2` model.

First, create a `BaseModel` class. In this class we can define some basic methods, such as the `chat` method and the `load_model` method. This makes it easy to extend the code with other models later.

```python
class BaseModel:
    def __init__(self, path: str = '') -> None:
        self.path = path

    def chat(self, prompt: str, history: List[dict]):
        pass

    def load_model(self):
        pass
```

Next, create an `InternLM2` class that inherits from the `BaseModel` class. In this class we implement the `chat` method and the `load_model` method. Load and return the model in the same simple way as a normal `InternLM2` model.

```python
class InternLM2Chat(BaseModel):
    def __init__(self, path: str = '') -> None:
        super().__init__(path)
        self.load_model()

    def load_model(self):
        print('================ Loading model ================')
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.path, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
        print('================ Model loaded ================')

    def chat(self, prompt: str, history: List[dict], meta_instruction:str ='') -> str:
        response, history = self.model.chat(self.tokenizer, prompt, history, temperature=0.1, meta_instruction=meta_instruction)
        return response, history
```

### Step 2: Build the Tools

In the `tools.py` file we build some tools, such as `Google Search`. In this file we build a `Tools` class. In this class we need to add description information for each tool and the concrete implementation.

The tool description information lets the model know which tools it can call when we build the `system_prompt`. It also gives the tool description and parameters.

- First add the tool description information in `tools`
- Then add the concrete implementation of the tool in `tools`

> To use the Google search function you must apply for a `token` on the `serper` website: https://serper.dev/dashboard. Then fill in your key in the tools.py file. Each person can apply for one free key, and it has a free quota of 2500 calls. That is enough for experiments.

```python
class Tools:
    def __init__(self) -> None:
        self.toolConfig = self._tools()
    
    def _tools(self):
        tools = [
            {
                'name_for_human': 'Google Search',
                'name_for_model': 'google_search',
                'description_for_model': 'Google Search is a general-purpose search engine used to access the internet, look up encyclopedic knowledge, and follow current news.',
                'parameters': [
                    {
                        'name': 'search_query',
                        'description': 'Search keywords or phrases',
                        'required': True,
                        'schema': {'type': 'string'},
                    }
                ],
            }
        ]
        return tools

    def google_search(self, search_query: str):
        pass
```

### Step 3: Build the Agent

In the `Agent.py` file we build an `Agent` class. This `Agent` follows the `ReAct` paradigm. In this `Agent` class we implement the `text_completion` method. This method is a conversation method. In this method we call the `InternLM2` model, and then follow the logic of a `ReAct` `Agent` to call the tools in `Tools`.

First we build the `system_prompt`. This is the system instruction. In this instruction we can add some system information, such as a `prompt` in `ReAct` form.

```python
def build_system_input(self):
    tool_descs, tool_names = [], []
    for tool in self.tool.toolConfig:
        tool_descs.append(TOOL_DESC.format(**tool))
        tool_names.append(tool['name_for_model'])
    tool_descs = '\n\n'.join(tool_descs)
    tool_names = ','.join(tool_names)
    sys_prompt = REACT_PROMPT.format(tool_descs=tool_descs, tool_names=tool_names)
    return sys_prompt
```

OK, if all goes well, the example output should look like this:
    
```
Answer the following questions as best you can. You have access to the following tools:

google_search: Call this tool to interact with the Google Search API. What is the Google Search API useful for? Google Search is a general-purpose search engine used to access the internet, look up encyclopedic knowledge, and follow current news. Parameters: [{'name': 'search_query', 'description': 'Search keywords or phrases', 'required': True, 'schema': {'type': 'string'}}] Format the arguments as a JSON object.

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [google_search]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can be repeated zero or more times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!
```

This `system_prompt` tells the large model which tools it can call, in what form to output, the tool description, and what parameters each tool accepts.

> For now only a simple `Google Search` tool is implemented. Later we will add more tools for geographic information system analysis. Yes, I am a geographic information system student.

You can view the concrete structure of the Agent in `tinyAgent/Agent.py`. Here is a short description: the structure of the `Agent` is a `ReAct` structure. It provides a `system_prompt` so the large model knows which tools it can call and in what format to output.

For each user question, if a tool call is needed, the model is called twice. The first call parses the user question and selects the tool and parameters. The second call combines the tool result with the user question. This way we get a `ReAct` structure.

The following is a simple implementation of the `Agent` code. You can view the concrete implementation of each function in `tinyAgent/Agent.py`.

```python
class Agent:
    def __init__(self, path: str = '') -> None:
        pass

    def build_system_input(self):
        # Build the system prompt described above
        pass
    
    def parse_latest_plugin_call(self, text):
        # Parse the tool and tool parameters selected in the first model response
        pass
    
    def call_plugin(self, plugin_name, plugin_args):
        # Call the selected tool
        pass

    def text_completion(self, text, history=[]):
        # Combine the two calls
        pass
```

<div style="display: flex; justify-content: center;">
    <img src="/images/tinyagent/images/Agent.webp" alt="Agent execution flow: the model alternates between reasoning and tool calls" style="width: 100%;" width="1175" height="977">
</div>

### Step 4: Run the Agent

In this case we use the `InternLM2-chat-7B` model. If you want the `Agent` to run more stably, you can use its `big cup` version `InternLM2-20b-chat`. This improves the stability of the `Agent`.

```python
from Agent import Agent


agent = Agent('/root/share/model_repos/internlm2-chat-20b')

response, _ = agent.text_completion(text='Hello', history=[])
print(response)

# Thought: Hello, how can I help you?
# Action: google_search
# Action Input: {'search_query': 'Hello'}
# Observation:Many translated example sentences containing "Hello" – English-Chinese dictionary and search engine for English translations.
# Final Answer: Hello, how can I help you? 

response, _ = agent.text_completion(text='In what year was Jay Chou born?', history=_)
print(response)

# Final Answer: Jay Chou was born in 1979. 

response, _ = agent.text_completion(text='Who is Jay Chou?', history=_)
print(response)

# Thought: Based on my search results, Jay Chou is a Taiwanese singer-songwriter, pianist, and lyricist. His first album, "Jay", was released in 2000, and his music reaches the Asia-Pacific region and Western countries.
# Final Answer: Jay Chou is a Taiwanese singer-songwriter, pianist, lyricist, and record producer. He released his first album "Jay" in 2000, and his music reaches the Asia-Pacific region and Western countries. His music style is unique and blends pop, rock, hip-hop, and electronic elements, and is loved by fans around the world. His notable works include "Rice Field", "Blue and White Porcelain", and "Listen to Mom". 

response, _ = agent.text_completion(text='What was his first album?', history=_)
print(response)

# Final Answer: Jay Chou's first album is "Jay". 
```

## Paper Reference

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
