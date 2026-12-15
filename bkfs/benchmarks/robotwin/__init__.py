"""RoboTwin 2.0 (Aloha-AgileX) closed-loop bimanual benchmark harness for BKFS-VLA."""
import os


def get_authkey() -> bytes:
    """Read the shared key without including its value in logs or command arguments."""
    key = os.environ.get("BKFS_ROBOTWIN_AUTHKEY", "")
    if not key.strip():
        raise RuntimeError("Set BKFS_ROBOTWIN_AUTHKEY to the same random value for the server and client.")
    return key.encode("utf-8")
