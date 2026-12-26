"""Launch torch.distributed.run without a blocking local FQDN lookup.

Some shared Ascend hosts have reverse DNS configured to time out. The elastic
agent still needs the host name for its event metadata, so use the short
hostname instead of resolving it to an FQDN. Rendezvous addresses remain
controlled by the caller's ``--rdzv_endpoint`` and ``MASTER_ADDR`` values.
"""

from __future__ import annotations

import socket
import sys

from torch.distributed.run import main


def _short_getfqdn(name: str = "") -> str:
    return name or "127.0.0.1"


socket.getfqdn = _short_getfqdn

if __name__ == "__main__":
    sys.exit(main())
