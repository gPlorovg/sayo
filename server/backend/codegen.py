"""
Proto codegen for the server module.

Generates Python gRPC stubs from sayo.proto into
server/backend/src/generated/.

Usage:
    python -m server.backend.codegen
"""

import sys
from pathlib import Path

from grpc_tools import protoc


def generate():
    backend_root = Path(__file__).resolve().parent
    proto_path = backend_root / "proto"
    out_path = backend_root / "src" / "generated"

    out_path.mkdir(parents=True, exist_ok=True)

    proto_file = str(proto_path / "sayo.proto")

    print(f"Generating gRPC stubs from {proto_file} → {out_path}")

    command = [
        "grpc_tools.protoc",
        f"-I{proto_path}",
        f"--python_out={out_path}",
        f"--grpc_python_out={out_path}",
        proto_file,
    ]

    if protoc.main(command) != 0:
        print("Error: protoc failed.", file=sys.stderr)
        sys.exit(1)

    # Ensure generated/ is a package
    init_file = out_path / "__init__.py"
    if not init_file.exists():
        init_file.write_text("")

    # Fix protoc's absolute import in grpc stub to relative import.
    # protoc generates: `import sayo_pb2 as sayo__pb2`
    # We need:          `from . import sayo_pb2 as sayo__pb2`
    grpc_stub = out_path / "sayo_pb2_grpc.py"
    if grpc_stub.exists():
        content = grpc_stub.read_text()
        content = content.replace(
            "import sayo_pb2 as sayo__pb2",
            "from . import sayo_pb2 as sayo__pb2",
        )
        grpc_stub.write_text(content)
        print("Patched sayo_pb2_grpc.py imports.")

    print("Done.")


if __name__ == "__main__":
    generate()
