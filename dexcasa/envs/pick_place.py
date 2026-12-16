"""Reset exception shared by the original tabletop tasks."""


class ResetError(RuntimeError):
    """The environment could not produce a clean initial state."""
