import torch
from archivist.formatting import AssistantTurn, Messages
from archivist.tools import Tools


MAX_NEW_TOKENS = 1024


class Agent:
    """
    AI Agent, capable of thinking and tool use.

    Attributes:
        model: The Hugging Face generative text model.
        tools: The tools available to the agent.
        messages: The current conversation.
        verbose: Whether to output intermediate thoughts and tool calls.
    """

    def __init__(self, model, tools: Tools, verbose=True):
        """
        Initializes the instance.

        Args:
            model: The Hugging Face generative text model.
            tools: The tools available to the agent.
            verbose: Whether to output intermediate thoughts and tool calls.
        """
        self.model = model
        self.tools = tools
        self.messages = Messages(tools=tools.json_schemas)
        self.verbose = verbose

    def run_prompt(self, prompt: str) -> str:
        """
        Run a prompt to completion and returns the assistant's response.

        Args:
            prompt: The user prompt to execute.
        """
        self.messages.add_user_message(prompt)
        while True:
            assistant_turn = self._run_assistant_turn()
            # Case 1: The model wants to call a tool
            if assistant_turn.tool_call:
                tool = assistant_turn.tool_call
                if self.verbose:
                    print(f"🤔 Thought: {assistant_turn.analysis}")
                    print(f"🛠️ Calling Tool: {tool.name} with args {tool.parameters}")
                # Execute the tool
                tool_output = self.tools.run_tool(tool.name, tool.parameters)

                # Add the tool's output to the conversation history
                self.messages.add_tool_message(tool.name, tool_output)
                # Continue the thinking loop to let the agent process the tool output
                continue

            # Case 2: The model provides a final answer
            elif assistant_turn.final:
                if self.verbose:
                    print(f"🤔 Thought: {assistant_turn.analysis}")
                    print(f"✅ Agent: {assistant_turn.final}")
                # The agent's turn is over, break the inner loop to wait for new user input
                return assistant_turn.final

            # Case 3: The model does something unexpected (e.g., no tool, no final answer)
            else:
                return ""

    def _run_assistant_turn(self) -> AssistantTurn:
        """Run a single turn of the assistant."""
        # Render the conversation for the model
        input_tokens = self.messages.render_conversation_for_completion()
        input_tensor = torch.IntTensor([input_tokens]).to(self.model.device)
        attention_mask = torch.ones_like(input_tensor)
        # Generate the model's response
        output_tensor = self.model.generate(
            input_ids=input_tensor,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        # Decode and parse the assistant's turn
        new_tokens = output_tensor[0, input_tensor.shape[1] :]
        assistant_turn = self.messages.parse_and_add_assistant_message(new_tokens)
        return assistant_turn
