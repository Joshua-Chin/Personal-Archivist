import copy
from typing import List, Dict


class VirtualDirectory:
    """
    A simple in-memory virtual directory for testing LLM Agents.
    """

    def __init__(self, files: Dict[str, str]):
        """
        Initializes a virtual directory.

        Args:
            files: The initial files and contents of the directory. 
        """
        self._fs = copy.deepcopy(files)

    def list_contents(self) -> Dict[str, List[str]]:
        """
        List directory contents.
        """
        return {"contents": list(self._fs.keys())}

    def read_file(self, filename: str) -> Dict[str, str]:
        """
        Read the contents of a file.

        Args:
            filename: The name of the file to read.
        """
        try:
            return {"content": self._fs[filename]}
        except KeyError:
            raise FileNotFoundError(f"File '{filename}' does not exist.")

    def write_file(self, filename: str, contents: str) -> Dict[str, str]:
        """
        Write contents to a file.

        Args:
            filename: The name of the file to write to.
            contents: The contents to write.
        """
        self._fs[filename] = contents
        return {"result": "success"}

    def delete_file(self, filename: str) -> Dict[str, str]:
        """
        Delete a file.

        Args:
            filename: The name of the file to delete.
        """
        try:
            del self._fs[filename]
            return {"result": "success"}
        except KeyError:
            raise FileNotFoundError(f"File {filename} does not exist.")
