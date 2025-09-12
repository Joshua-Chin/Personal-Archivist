import json
from typing import Any, Dict, List
import jsonschema
from transformers.utils.chat_template_utils import get_json_schema


class Tools:
    """
    A set of tools usuable by an agent.
    """

    def __init__(self, tools: Any):
        """
        Initializes an instance.

        Args:
            tools: An object where each public attribute represents a tool.
        """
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

    def run_tool(self, name: str, parameters: str) -> Any:
        """
        Executes a tool with the given parameters.

        Args:
            name: The name of the tool.
            parameters: A JSON string representing the parameters given to the tool.
        """
        try:
            if name not in self._tool_names:
                return {
                    "Error": f"ToolNotFoundError: The tool {name} does not exist"
                }
            parameters_json = json.loads(parameters)
            jsonschema.validate(
                parameters_json, self._json_schemas[name]["function"]["parameters"]
            )
            tool = self._tools_by_name[name]
            return tool(**parameters_json)
        except Exception as e:
            return {"Error": f"{type(e)}: {str(e)}"}

    @property
    def json_schemas(self) -> List[Dict[str, Any]]:
        """
        Returns a list of JSON Schemas corresponding to each tool.
        """
        return list(self._json_schemas.values())
