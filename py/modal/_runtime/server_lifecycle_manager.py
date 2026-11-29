# Copyright Modal Labs 2025
from modal_proto import api_pb2

from ..config import logger
from .server_manager import ServerManager, server_forward
from .task_lifecycle_manager import UserException


class ServerLifecycleManager:
    """Signal Server readiness after enter handlers and finish after exit handlers."""

    server_manager: ServerManager | None

    def __init__(self, http_config: api_pb2.HTTPConfig):
        self.http_config: api_pb2.HTTPConfig = http_config
        self.server_manager = None

    def enter(self):
        if self.http_config != api_pb2.HTTPConfig():
            try:
                self.server_manager = server_forward()
            except Exception as e:
                logger.warning(f"[Modal Server] Startup failed: {e}")
                raise UserException()

    def close(self):
        if self.server_manager:
            self.server_manager.close()
