
# Personal Archivist: A Local-First AI Agent

The Personal Archivist is a personal project to explore the basics of agentic AI systems and to determine if they can be run effectively on local hardware. It is a minimalist, from-scratch implementation of an agentic loop, leveraging the [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) model and `openai-harmony` format. The agent is provided tools to safely interact with the local filesystem, allow it to read, write and modify local files.

## Example Output

Here is a conversation with the Archivist agent, showcasing its ability to handle a multi-step task involving reading multiple files, synthesizing their content, and writing a new file.

```
User: Create a new file called `project_status.txt`. In this file, first list the main idea from `welcome.txt` and then list all the ideas from `project_ideas.md`.

🤔 Thought: We need to read welcome.txt and project_ideas.md, then create project_status.txt with the main idea from welcome.txt first, then list all ideas from project_ideas.md. We need to fetch contents of welcome.txt and project_ideas.md. Use function "read_file". Then write file "project_status.txt" using "write_file". Let's proceed.

First, need to read welcome.txt.
🛠️ Calling Tool: read_file with args {"filename":"welcome.txt"}
🤔 Thought: Now read project_ideas.md.
🛠️ Calling Tool: read_file with args {"filename":"project_ideas.md"}
🤔 Thought: We need main idea from welcome.txt. The welcome.txt content: "This is a test file for the Personal Archivist project." Possibly that entire string is the main idea. We'll use that text.

Now format file project_status.txt. We should first list the main idea, then list all ideas from project_ideas.md. It's unclear format: maybe each line? Let's produce file content: first the line from welcome.txt, then a blank line, then list of ideas lines (each starting with "-"). So content:

"This is a test file for the Personal Archivist project."

Then list:

- Build a game-solving agent
- Create a personal file archivist
- Analyze LLM performance on logic puzzles

We need to include maybe line breaks. So final content string. We'll write to file.


🛠️ Calling Tool: write_file with args {"filename":"project_status.txt","contents":"This is a test file for the Personal Archivist project.\n\n- Build a game-solving agent\n- Create a personal file archivist\n- Analyze LLM performance on logic puzzles"}
✅ Agent: The file **project_status.txt** has been created with the requested content. It lists the main idea from *welcome.txt* followed by all ideas from *project_ideas.md*.
```

## Features

-   **Local-First:** Runs entirely on your local machine, using the `openai/gpt-oss-20b` model via Hugging Face `transformers` library. No API keys required.
-   **Framework-Free Agent Loop:** A from-scratch implementation of the core `think -> act -> observe` loop, giving you full control and transparency.
-   **Intelligent Tool Use:** The agent can reason about which tools to use, parse their outputs, and adapt its plan based on the results.
-   **Sandboxed Filesystem Toolkit:** Includes a robust set of tools for file manipulation that are "jailed" within a specific directory for safety.

## Project Structure
```
.
├── 01-virtual-directory.ipynb   # Notebook showing a multi-step example using the virtual filesystem.
└── archivist/
    ├── agent.py                 # The `Agent` class, responsible for executing the core agent loop.
    ├── formatting.py            # The `Messages` class, responsible for formatting and parsing messages.
    ├── model.py                 # Provides for loading and caching the model.
    ├── tools.py                 # The `Tools` class, responsible for extracting JSON Schemas and executing tool calls.
    └── toolkits/                # Subpackage containing various toolkits available to the agent.
        ├── filesystem.py        # Provides a set of tools for safely interacting with the filesystem.
        └── virtual_directory.py # Provides a set of tools for safely interacting with a virtual directory.
``` 


## Getting Started

### Prerequisites

-   A CUDA-enabled GPU with 16+ GB of VRAM and an up to date driver.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Joshua-Chin/personal-archivist.git
    cd personal-archivist
    ```

2.  **Install the package:**
    ```bash
    pip install -e .
    ```

### Usage

You can interact with the agent using a simple script. Create a file `main.py`:

```python
from archivist.agent import Agent
from archivist.model import get_model
from archivist.toolkits.filesystem import SandboxedFilesystem
from archivist.tools import Tools

# Define a safe directory for the agent to work in
# WARNING: The agent will have the ability to read, write, and delete files
# within this directory.
SAFE_DIRECTORY = "./sandbox"

# Construct the model
model = get_model()

# Construct the filesystem toolkit and tools
fs = SandboxedFilesystem(base_directory=SAFE_DIRECTORY)
tools = Tools(fs)

# Initialize and run the agent
agent = Agent(model, tools)
agent.run_prompt('What files are currently in my directory?')

# Example of a more complex task
agent.run_prompt('Create a file named "hello.txt" with the content "Hello from the Archivist agent!"')
```

## Future Directions

Future explorations could include:

-   **Model Context Protocol (MCP):** Transitioning tool use to the [MCP standard](https://modelcontextprotocol.io/docs/getting-started/intro) for more efficient, stateful communication with tools.
-   **Semantic Search:** Integrating a vector database to give the agent the ability to find files by meaning, not just by name.
-   **Human-In-Loop Safety Features:** Implementing explicit user confirmation for high-stakes actions and more granular agent permissions.

## License

This project is licensed under the Apache License, Version 2.0. See the `LICENSE` file for details.