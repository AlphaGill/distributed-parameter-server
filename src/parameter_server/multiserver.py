import subprocess
n = 3
multi_server = []
ownership = {}

def split_key_range(n):
    range_size = 1000000 // n
    for i in range( n):
        start = i * range_size
        port = 8001 + i
        if (n - i) == 1:
            end = float('inf')
        else:
            end = (i+1) * range_size

        ownership[(start, end)] = f"localhost:{port}"

split_key_range(n)


if __name__ == "__main__":
    for i in range(n):
        port = 8001 + i
        server = subprocess.Popen(['python3', 'parameter_server.py', str(port) ])
        multi_server.append(server)
        print(f"Started process {i} with PID {server.pid}")

    print(ownership)

    input("Press Q to stop servers...")

    for server in multi_server:
        server.terminate()
        server.wait()