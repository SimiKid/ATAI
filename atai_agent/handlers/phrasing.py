"""Choice between the fixed phrasings of a reply."""

import zlib


def choose(options: tuple[str, ...], message: str, key: str) -> str:
    """
    Pick one of ``options`` from the message, the same one every time.

    Varying the phrasing makes the bot sound less repetitive across messages, while
    a given message always gets the same reply, which keeps the tests stable. A
    checksum is used because the built-in ``hash`` changes between runs.
    """
    return options[zlib.crc32(f"{key}:{message}".encode()) % len(options)]
