#!/usr/bin/env python
from pfs.drp.stella.export import main

# The guard is required because the export uses "spawn" worker processes, which import this module.
if __name__ == "__main__":
    main()
