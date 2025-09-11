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
import torch

ENCODER = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
CHANNEL_COMMENTARY = "commentary"
RECIPIENT_ASSISTANT = "assistant"


class Messages:

    def __init__(
        self,
        reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM,
        start_date: Optional[str] = None,
        system_prompt: Optional[str] = None,
        tools: List[Dict[str, Any]] = [],
    ):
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
            developer_content.with_function_tools(tool_descriptions)

        developer_message = Message.from_role_and_content(
            Role.DEVELOPER,
            developer_content,
        )

        self.messages = [
            system_message,
            developer_message,
        ]

    def add_user_message(self, content: str):
        message = Message.from_role_and_content(Role.USER, content)
        self.messages.append(message)

    def add_assistant_tokens(self, new_tokens: List[int]) -> Optional[Dict[str, str]]:
        new_messages = ENCODER.parse_messages_from_completion_tokens(
            new_tokens, Role.ASSISTANT
        )
        self.messages += new_messages

        for message in new_messages:
            maybe_tool_call = get_tool_call(message)
            if maybe_tool_call is not None:
                return maybe_tool_call

    def add_tool_message(self, tool_name: str, output: Dict[str, Any]):
        message = (
            Message.from_author_and_content(
                Author.new(Role.TOOL, f"function.{tool_name}"), json.dumps(output)
            )
            .with_channel(CHANNEL_COMMENTARY)
            .with_recipient(RECIPIENT_ASSISTANT)
        )
        self.messages.append(message)

    def render_conversation_for_completion(self) -> List[int]:
        conversation = Conversation.from_messages(self.messages)
        tokens = ENCODER.render_conversation_for_completion(
            conversation, Role.ASSISTANT
        )
        return tokens

    def render_conversation_for_completion_tensor(
        self, device: str = "auto"
    ) -> torch.Tensor:
        tokens = self.render_conversation_for_completion()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.IntTensor([tokens]).to(device)


def get_tool_call(message: Message) -> Optional[Dict[str, str]]:
    if message.recipient is None:
        return
    if len(message.content) != 1:
        return
    if not isinstance(message.content[0], TextContent):
        return
    tool_name = message.recipient
    if tool_name.startswith("functions."):
        tool_name = tool_name.removeprefix("functions.")
    return {"tool_name": tool_name, "parameters": message.content[0].text}
