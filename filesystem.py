import copy
from typing import List, Dict

class VirtualDirectory:
    """
    A simple in-memory virtual directory for testing LLM Agents.
    """

    def __init__(self, files: Dict[str, str]):
        self._fs = copy.deepcopy(files)
        
    def list_contents(self) -> List[str]:
        """
        List directory contents.
        """
        return list(self._fs.keys())
    
    def read_file(self, filename: str) -> str:
        """
        Read the contents of a file.

        Args:
            filename: The name of the file to read.
        """
        try:
            return self._fs[filename]
        except KeyError:
            raise FileNotFoundError(f"File '{filename}' does not exist.")
        
    def write_file(self, filename: str, contents: str):
        """
        Write contents to a file.

        Args:
            filename: The name of the file to write to.
            contents: The contents to write.
        """
        self._fs[filename] = contents

    def delete_file(self, filename: str):
        """
        Delete a file.

        Args:
            filename: The name of the file to delete.
        """
        try:
            del self._fs[filename]
        except KeyError:
            raise FileNotFoundError(f"File {filename} does not exist.")