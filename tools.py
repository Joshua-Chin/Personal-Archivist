from typing import Any, Dict, List
from transformers.utils.chat_template_utils import get_json_schema
from filesystem import VirtualDirectory

def get_tools(fs: VirtualDirectory) -> List[Dict[str, Any]]:
    """Returns the JSON Schema for each tool"""
    tool_names = [attribute for attribute in dir(fs) if not attribute.startswith('_')]
    return [get_json_schema(fs.__getattribute__(tool_name)) for tool_name in tool_names]
    