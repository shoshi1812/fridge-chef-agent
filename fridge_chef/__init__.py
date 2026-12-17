# Use the operating system's certificate store for HTTPS (Windows / Mac).
# Needed on networks with SSL inspection (e.g. content filters), where
# Python's built-in certificate list fails with CERTIFICATE_VERIFY_FAILED.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from .graph import build_graph

__all__ = ["build_graph"]
