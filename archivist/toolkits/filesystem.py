from pathlib import Path
from typing import List, Dict


class SandboxedFilesystem:
    """
    A simple sandboxed filesystem for testing LLM Agents.
    """

    def __init__(self, base_path: Path | str):
        self.base_path = Path(base_path).resolve()

    def _get_safe_path(self, user_provided_path: Path | str) -> Path:
        """
        Resolves a user-provided path and ensures it's within the safe directory.
        """
        # Create a path object from the user input
        requested_path = Path(user_provided_path)

        # IMPORTANT: If the path is absolute, it's a jailbreak attempt.
        if requested_path.is_absolute():
            raise PermissionError("Absolute paths are not allowed.")

        # Join the base path with the requested path and resolve it
        # .resolve() will handle things like '..'
        absolute_path = (self.base_path / requested_path).resolve()

        # The core security check: Is the resulting path still inside our safe base path?
        if (
            self.base_path not in absolute_path.parents
            and absolute_path != self.base_path
        ):
            raise PermissionError("Path is outside the allowed directory.")

        return absolute_path

    def list_contents(self, directory: str = ".") -> Dict[str, List[str]]:
        """
        List directory contents.

        Args:
            directory: the directory to list.
        """
        contents = self._get_safe_path(directory).glob("*")

        return {"contents": [str(path) for path in contents]}

    def read_file(self, filepath: str) -> Dict[str, str]:
        """
        Read the contents of a file.

        Args:
            filepath: The path of the file to read.
        """
        content = self._get_safe_path(filepath).read_text()
        return {"content": content}

    def write_file(self, filepath: str, contents: str) -> Dict[str, str]:
        """
        Write contents to a file.

        Args:
            filepath: The name of the file to write to.
            contents: The contents to write.
        """
        self._get_safe_path(filepath).write_text(contents)
        return {"result": "success"}

    def delete_file(self, filepath: str) -> Dict[str, str]:
        """
        Delete a file.

        Args:
            filepath: The name of the file to delete.
        """
        self._get_safe_path(filepath).unlink()
        return {"result": "success"}
