"""Generate the protobuf bindings using the active Python environment."""
from pathlib import Path
from grpc_tools import protoc

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "src" / "parameter_server"
    raise SystemExit(protoc.main([
        "protoc", f"-I{folder}", f"--python_out={folder}", f"--grpc_python_out={folder}",
        *(str(path) for path in sorted(folder.glob("*.proto"))),
    ]))
