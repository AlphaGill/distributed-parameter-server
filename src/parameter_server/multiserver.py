import sys
from pathlib import Path
import subprocess
from server_manager import ServerManager
import grpc
import server_manager_pb2
import server_manager_pb2_grpc
n = 3
multi_server = []


if __name__ == "__main__":
    server_manager = subprocess.Popen([sys.executable, str(Path(__file__).with_name('server_manager.py'))])
    channel = grpc.insecure_channel('localhost:9000')
    grpc.channel_ready_future(channel).result(timeout=5)
    server_stub = server_manager_pb2_grpc.ServerManagerStub(channel)

    response = server_stub.GetOwnershipMap(server_manager_pb2.MapRequest(known_version=0))

    for i in response.entries:
        port = 8000 + i.server_id
        server = subprocess.Popen([sys.executable, str(Path(__file__).with_name('parameter_server.py')), str(port), str(i.start), str(i.end)])
        multi_server.append(server)
        print(f"Started process {i.server_id} with PID {server.pid}")


    try:
        input("Press Enter to stop servers...")
    finally:
        for server in multi_server:
            server.terminate()
            server.wait()

        server_manager.terminate()
        server_manager.wait()

        channel.close()
        print("All servers stopped.")
