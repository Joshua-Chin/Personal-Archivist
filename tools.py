import json
from typing import Any, Dict, List
import jsonschema
from transformers.utils.chat_template_utils import get_json_schema


class Tools:

    def __init__(self, tools: Any):
        self._tool_names = {
            tool_name for tool_name in dir(tools) if not tool_name.startswith("_")
        }
        self._tools_by_name = {
            tool_name: tools.__getattribute__(tool_name)
            for tool_name in self._tool_names
        }
        self._json_schemas = {
            tool_name: get_json_schema(tool)
            for tool_name, tool in self._tools_by_name.items()
        }

    def run_tool(self, tool_name: str, parameters: str) -> Dict[str, Any]:
        try:
            if tool_name not in self._tool_names:
                return {
                    "Error": f"ToolNotFoundError: The tool {tool_name} does not exist"
                }
            parameters_json = json.loads(parameters)
            jsonschema.validate(
                parameters_json, self._json_schemas[tool_name]["function"]["parameters"]
            )
            tool = self._tools_by_name[tool_name]
            return tool(**parameters_json)
        except Exception as e:
            return {"Error": f"{type(e)}: {str(e)}"}

    @property
    def json_schemas(self) -> List[Dict[str, Any]]:
        return list(self._json_schemas.values())
