import grpc
import server_manager_pb2
import server_manager_pb2_grpc
import threading
from concurrent import futures

# Decides which server owns which keys, and gives a
# version number to each chosen key split
class ServerManager:

    def __init__(self, server_ids, key_space):

        # Key space must contain at least one key
        if key_space <= 0:
            raise ValueError("key_space must be greater than zero")
        self.key_space = key_space
        self.lock = threading.Lock() # Stops a reader seeing a half-updated map state
        self.version = 0
        self.ownership = {}
        self.reassign(server_ids)

    # Split keys into contiguous half-open ranges, one per server
    def assign_ranges(self, server_ids):

        if not server_ids:
            raise ValueError("server_ids must not be empty")
        base, extra = divmod(self.key_space, len(server_ids))
        ownership = {}
        start = 0
        for i, server_id in enumerate(server_ids):
            size = base + (1 if i < extra else 0) # the first 'extra' servers take one spare key
            ownership[server_id] = (start, start + size)
            start += size
        return ownership

    # Recompute the key split for a new list of servers and 
    # increase the version number (so clients holding the old map become stale)
    def reassign(self, server_ids):
        new_ownership = self.assign_ranges(server_ids)
        # Updates map and version simultaneously as a single atomic operation 
        # to prevent clients reading a partially updated map state
        with self.lock:
            self.ownership = new_ownership
            self.version += 1

    # Return the current version number and a copy of
    # the map {server_id: (start, end)}
    def get_map(self):

        with self.lock:
            return self.version, dict(self.ownership)

class ServerManagerServicer(server_manager_pb2_grpc.ServerManagerServicer):
    def __init__(self, manager):
        self.manager = manager

    def GetOwnershipMap(self, request, context):
        version, ownership = self.manager.get_map()

        # Client already has the current map
        if request.known_version == version:
            return server_manager_pb2.OwnershipMap(version = version, stale = False)

        # Client has a stale version, so we send the new map
        entries = []
        for server_id, (start, end) in ownership.items():
            entries.append(server_manager_pb2.OwnershipEntry(server_id=server_id, start=start, end=end))

        return server_manager_pb2.OwnershipMap(version=version, stale=True, entries=entries)

def serve():
    manager = ServerManager([0,1,2], 1000000) # placeholder: 3 servers over keys 0-999 (change later when we introduce elasticity)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))

    server_manager_pb2_grpc.add_ServerManagerServicer_to_server(ServerManagerServicer(manager), server) 
    server.add_insecure_port('[::]:9000') # 8000 is the parameter server's port
    server.start()
    server.wait_for_termination()

if __name__ == "__main__":
    serve()