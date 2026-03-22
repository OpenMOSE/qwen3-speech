#!/usr/bin/env python3
"""Convenience entry point: python server.py"""

import os

# MIOpen / cuDNN settings — must be applied before torch is imported
os.environ.setdefault("MIOPEN_FIND_ENFORCE", "3")
os.environ.setdefault("MIOPEN_USER_DB_PATH", os.path.join(os.path.dirname(__file__), "miopen_db"))

import torch  # noqa: E402
torch.backends.cudnn.enabled = False

import logging  # noqa: E402

import uvicorn  # noqa: E402

from qwen_tts.server.config import ServerConfig  # noqa: E402

if __name__ == "__main__":
    config = ServerConfig()
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    uvicorn.run(
        "qwen_tts.server.app:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level,
        workers=1,
    )
