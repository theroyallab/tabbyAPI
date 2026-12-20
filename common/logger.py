"""
Internal logging utility.
"""

import logging
import os

from loguru import logger
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text

_w = os.getenv("TABBY_LOG_CONSOLE_WIDTH")
_default_console_width = int(_w) if _w is not None and _w.isnumeric() else None
RICH_CONSOLE = Console(width=_default_console_width)
LOG_LEVEL = os.getenv("TABBY_LOG_LEVEL", "INFO")


def get_progress_bar():
    return Progress(console=RICH_CONSOLE)


def get_loading_progress_bar():
    """Gets a pre-made progress bar for loading tasks."""

    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=RICH_CONSOLE,
        # Bars disappear once loading is done on a terminal; a plain log keeps
        # the final state as a single line instead
        transient=RICH_CONSOLE.is_terminal,
    )


_LEVEL_STYLES = {
    "TRACE": "dim blue",
    "DEBUG": "cyan",
    "INFO": "green",
    "SUCCESS": "bold green",
    "WARNING": "yellow",
    "ERROR": "red",
    "CRITICAL": "bold white on red",
}

# Width of the "LEVEL:" column, so messages line up across levels
_LEVEL_WIDTH = 9

# Whether console lines carry a time-of-day prefix; set from config at startup
console_timestamps = True


def set_console_timestamps(enabled: bool):
    global console_timestamps
    console_timestamps = bool(enabled)


def render_log_record(
    record: dict, message: str, console: Console, timestamps: bool = True
) -> Text:
    """
    Lay out one log record with the timestamp and level on the left and the
    message wrapped to the console width on the right. Continuation lines are
    indented to the message column, so a long or multi-line message stays
    aligned instead of running back under the timestamp.
    """

    # The file log keeps the full date; the console only needs the time of day
    time = record["time"]
    level = record["level"].name

    out = Text(no_wrap=True)
    if timestamps:
        out.append(f"{time:%H:%M:%S}.{time.microsecond // 1000:03d} ", style="grey37")
    out.append(f"{level}:", style=_LEVEL_STYLES.get(level, "cyan"))
    out.append(" " * (_LEVEL_WIDTH - len(level)))

    indent = out.cell_len
    width = max(console.width - indent, 20)

    # Printing a plain string would run the console's highlighter (numbers,
    # paths, URLs); do the same for the Text we build here when ANSI styling
    # is active. Non-terminal consoles strip all styles anyway.
    body = Text(message.rstrip("\n"))
    if console.is_terminal:
        body = console.highlighter(body)
    lines = body.wrap(console, width)

    for index, line in enumerate(lines):
        if index:
            out.append("\n" + " " * indent)
        line.rstrip()
        out.append_text(line)

    return out


def _console_sink(message):
    """Loguru sink that prints records through the rich console."""

    record = message.record
    text = str(message)
    if not RICH_CONSOLE.is_terminal:
        # Skip Rich layout/ANSI styling when stdout isn't a terminal (e.g.,
        # Docker, systemd, or redirected logs), keeping the same prefix format.
        t = record["time"]
        level = record["level"].name
        prefix = f"{t:%H:%M:%S}.{t.microsecond // 1000:03d} " if console_timestamps else ""
        prefix += f"{level}:" + " " * (_LEVEL_WIDTH - len(level))
        body = text.rstrip("\n")
        if "\n" in body:
            body = body.replace("\n", "\n" + " " * len(prefix))
        RICH_CONSOLE.file.write(f"{prefix}{body}\n")
        RICH_CONSOLE.file.flush()
        return

    RICH_CONSOLE.print(render_log_record(record, text, RICH_CONSOLE, console_timestamps))


# Uvicorn log handler
# Uvicorn log portions inspired from https://github.com/encode/uvicorn/discussions/2027#discussioncomment-6432362
class UvicornLoggingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        logger.opt(exception=record.exc_info).log(record.levelname, self.format(record).rstrip())


# Uvicorn config for logging. Passed into run when creating all loggers in server
UVICORN_LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {
        "uvicorn": {
            "class": f"{UvicornLoggingHandler.__module__}.{UvicornLoggingHandler.__qualname__}",  # noqa
        },
    },
    "root": {"handlers": ["uvicorn"], "propagate": False, "level": LOG_LEVEL},
    # Uvicorn's startup chatter duplicates what TabbyAPI already logs, so only
    # its warnings and errors get through. Access lines are gated separately by
    # the network.access_log option
    "loggers": {
        "uvicorn": {"level": "WARNING"},
        "uvicorn.error": {"level": "WARNING"},
        "uvicorn.access": {"level": LOG_LEVEL},
    },
}


def _diagnose_from_env() -> bool:
    """Whether tracebacks show variable values: off unless LOGURU_DIAGNOSE is set
    to a true value, for local debugging only."""

    value = os.environ.get("LOGURU_DIAGNOSE", "").strip().lower()
    return value in ("1", "true", "yes", "y", "on")


def setup_logger():
    """Bootstrap the logger."""

    logger.remove()

    # Variable values stay out of tracebacks unless LOGURU_DIAGNOSE asks for
    # them. Otherwise an exception logs the request's prompt and images
    # regardless of the logging.log_prompt and logging.log_requests options.
    diagnose = _diagnose_from_env()

    logger.add(
        _console_sink,
        level=LOG_LEVEL,
        format="{message}",
        diagnose=diagnose,
    )
    # Add file logging
    logger.add(
        "logs/{time}.log",
        level=LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        rotation="20 MB",  # Rotate file when it reaches 20MB
        retention="1 week",  # Keep logs for 1 week
        compression="zip",  # Compress rotated log
        diagnose=diagnose,
    )
