"""
Adapter auto-discovery.

Importing this package triggers registration of all bundled adapters
via their ``@ModelRegistry.register(...)`` decorators.
"""

from .mock_adapter import MockSTTAdapter          # noqa: F401
from .nemo_fastconformer import NemoFastConformerAdapter  # noqa: F401
from .gigaam_adapter import GigaAMAdapter          # noqa: F401
