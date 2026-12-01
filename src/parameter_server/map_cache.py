import grpc
import server_manager_pb2
import threading

# True if an RPC failed because the server does not own all the requested keys
def is_not_owner(error):
    return error.code() == grpc.StatusCode.FAILED_PRECONDITION and error.details() == "NOT_OWNER"

# A client's local copy of the ownership map
class MapCache:

    def __init__(self, manager_stub):
        self.stub = manager_stub
        self.version = 0 # 0 means nothing is cached yet
        self.ownership = {}
        self.lock = threading.Lock() # Workers run on several threads and share one cache

    # Tell manager which version we hold - it replies stale = True with
    # the new map if we are behind. It returns True if the cache is changed and 
    # False otherwise. 
    def refresh(self):
        response = self.stub.GetOwnershipMap(server_manager_pb2.MapRequest(known_version=self.version))
        if not response.stale:
            return False

        new_ownership = {e.server_id: (e.start, e.end) for e in response.entries}
        with self.lock:
            # Ignore a reply if it gives an older version than what another thread
            # has already stored
            if response.version > self.version:
                self.ownership = new_ownership
                self.version = response.version
        return True

    # Return the cached map and fetch it on first use
    def get(self):
        if self.version == 0:
            self.refresh()
        with self.lock:
            return dict(self.ownership)
