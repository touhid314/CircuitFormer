import logging
import os
import inspect
import pathlib


class Logger:
    def __init__(self, level=logging.INFO, fmt=None):
        # --- Detect caller filename automatically ---
        # Example: if retriever.py calls Logger(), name = "retriever"
        caller_frame = inspect.stack()[1]
        caller_path = pathlib.Path(caller_frame.filename)
        name = caller_path.stem

        self.logger = logging.getLogger(name)
        self.logger.propagate = False  # Prevent double logging

        # --- Set logging level from environment variable if provided ---
        env_level = os.getenv("LOG_LEVEL")
        if env_level:
            level = getattr(logging, env_level.upper(), level)
        self.set_level(level)

        # --- Define logging format ---
        log_format = fmt or f"\t %(asctime)s - %(name)s - %(levelname)s - %(message)s"
        self.set_format(log_format)

    def set_level(self, level):
        self.logger.setLevel(level)

    def set_format(self, fmt):
        # Remove all existing handlers (avoid duplicates)
        if self.logger.hasHandlers():
            self.logger.handlers.clear()

        handler = logging.StreamHandler()
        formatter = logging.Formatter(fmt)
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)

    # --- Wrapper methods ---
    def debug(self, msg, *args, **kwargs):
        self.logger.debug(msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        self.logger.info(msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        self.logger.warning(msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        self.logger.error(msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        self.logger.critical(msg, *args, **kwargs)
