import datetime
import json
from typing import Any, Dict, List, Optional
from openai_harmony import (
    Author,
    Conversation,
    DeveloperContent,
    HarmonyEncodingName,
    Message,
    ReasoningEffort,
    Role,
    SystemContent,
    TextContent,
    ToolDescription,
    load_harmony_encoding,
)
import pydantic

ENCODER = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
CHANNEL_ANALYSIS = "analysis"
CHANNEL_COMMENTARY = "commentary"
CHANNEL_FINAL = "final"
RECIPIENT_ASSISTANT = "assistant"


class Messages:
    """
    A Multi turn conversation with support for thinking and tool calling.

    Attributes:
        messages: A list of `openai_harmony.Message`'s
    """

    def __init__(
        self,
        reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM,
        start_date: Optional[str] = None,
        system_prompt: Optional[str] = None,
        tools: List[Dict[str, Any]] = [],
    ):
        """
        Initializes the conversation.

        Args:
            reasoning_effort: The level of reasoning to use.
            start_date: The start date of the conversation. Default to today.
            system_prompt: The system prompt to insert into the conversation.
            tools: The JSON Schemas representing the tools available in the conversation.
        """
        system_message = Message.from_role_and_content(
            Role.SYSTEM,
            SystemContent.new()
            .with_reasoning_effort(reasoning_effort)
            .with_conversation_start_date(
                start_date or datetime.date.today().isoformat()
            ),
        )

        developer_content = DeveloperContent.new()
        if system_prompt is not None:
            developer_content = developer_content.with_instructions(system_prompt)
        if tools:
            tool_descriptions = []
            for tool in tools:
                function = tool["function"]
                tool_description = ToolDescription(
                    name=function["name"],
                    description=function["description"],
                    parameters=function["parameters"],
                )
                tool_descriptions.append(tool_description)
            developer_content = developer_content.with_function_tools(tool_descriptions)

        developer_message = Message.from_role_and_content(
            Role.DEVELOPER,
            developer_content,
        )

        self.messages = [
            system_message,
            developer_message,
        ]

    def add_user_message(self, content: str):
        """
        Append a user message to the conversation.

        Args:
            content: The content of the user's message.
        """
        message = Message.from_role_and_content(Role.USER, content)
        self.messages.append(message)

    def parse_and_add_assistant_message(self, new_tokens: List[int]) -> "AssistantTurn":
        """
        Parse an assistant message and append it to the conversation.

        Args:
            new_tokens: The list of tokens representing the assistant message.
        """
        new_messages = ENCODER.parse_messages_from_completion_tokens(
            new_tokens, Role.ASSISTANT
        )
        self.messages += new_messages
        return _format_assistant_response(new_messages)

    def add_tool_message(self, name: str, output: Any):
        """
        Append a tool message to the conversation.

        Args:
            name: The name of the tool.
            output: The output of the tool.
        """
        message = (
            Message.from_author_and_content(
                Author.new(Role.TOOL, f"function.{name}"), json.dumps(output)
            )
            .with_channel(CHANNEL_COMMENTARY)
            .with_recipient(RECIPIENT_ASSISTANT)
        )
        self.messages.append(message)

    def render_conversation_for_completion(self) -> List[int]:
        """
        Render the conversation into a list of tokens.
        """
        conversation = Conversation.from_messages(self.messages)
        tokens = ENCODER.render_conversation_for_completion(
            conversation, Role.ASSISTANT
        )
        return tokens


class AssistantTurn(pydantic.BaseModel):
    analysis: Optional[str]
    tool_call: Optional["ToolCall"]
    final: Optional[str]


class ToolCall(pydantic.BaseModel):
    name: str
    parameters: str


def _format_assistant_response(messages: List[Message]) -> AssistantTurn:
    """
    Parse a list of assistant messages into an assistant turn.

    Args:
        messages: The assistant's messages.
    """
    analysis = None
    tool_call = None
    final = None

    for message in messages:
        # Case 1: This is the model's reasoning
        if message.channel == CHANNEL_ANALYSIS:
            analysis = _get_text(message)

        # Case 2: This is a tool call
        elif message.channel == CHANNEL_COMMENTARY:
            if message.recipient is not None:
                tool_name = message.recipient
                if tool_name.startswith("functions."):
                    tool_name = tool_name.removeprefix("functions.")
                parameters = _get_text(message)
                tool_call = ToolCall(name=tool_name, parameters=parameters)

        # Case 3: This is the final, user-facing answer
        elif message.channel == "final":
            final = _get_text(message)

    return AssistantTurn(
        analysis=analysis,
        tool_call=tool_call,
        final=final,
    )


def _get_text(message: Message) -> str:
    """
    Return the text contents of a message.
    """
    assert len(message.content) == 1
    assert isinstance(message.content[0], TextContent)
    return message.content[0].text
