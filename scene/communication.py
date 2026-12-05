import torch
import numpy as np

# for MEI
import threading
import socket
import pickle
import struct
import time
from queue import Queue
import zlib
import ntplib


def get_ntp_time(
    ntp_server: str = "ntp.aliyun.com",
    timeout: float = 3,
    max_retries: int = 5,
    retry_interval: float = 0.01
) -> float:
    ntp_client = ntplib.NTPClient()
    last_exception = None

    # Retry loop (max max_retries times)
    for retry in range(max_retries):
        try:
            # Send NTP request
            response = ntp_client.request(ntp_server, timeout=timeout)
            tx_time = response.tx_time
            return tx_time
        except Exception as e:
            last_exception = e
            print(f"NTP request failed (attempt {retry+1}): unknown exception - {e}")

        # Wait before retry if not the last attempt
        if retry < max_retries - 1:
            time.sleep(retry_interval)

    # All retries failed, raise final exception
    raise RuntimeError(
        f"NTP request failed (retried {max_retries} times), last exception: {last_exception}"
    ) from last_exception


def handshake_with_edge(host, port, max_retries=10, retry_interval=3):
    """Mobile sends handshake request to Edge to confirm connection"""
    import socket
    for retry in range(max_retries):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.settimeout(5.0)  # connection timeout 5 seconds
                s.connect((host, port))
                # Send handshake signal
                s.sendall(b"HANDSHAKE_FROM_Mobile")
                # Wait for Edge's response
                response = s.recv(1024)
                if response == b"HANDSHAKE_ACK_FROM_Edge":
                    print("Mobile: Handshake successful, ready to start training")
                    s.close()
                    return True
                else:
                    print(f"Mobile: Handshake response abnormal, retry {retry+1}")
        except Exception as e:
            print(f"Mobile: Handshake failed ({e}), retry {retry+1}")
        time.sleep(retry_interval)
    print("Mobile: Exceeded maximum retry attempts, handshake failed")
    return False


def handshake_with_mobile(host, port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen(1)
        s.settimeout(120.0)  # timeout if no handshake received within 90 seconds
        print("Edge: Waiting for Mobile's handshake request...")
        try:
            conn, addr = s.accept()
            with conn:
                # Receive Mobile's handshake request
                request = conn.recv(1024)
                if request == b"HANDSHAKE_FROM_Mobile":
                    # Send response
                    conn.sendall(b"HANDSHAKE_ACK_FROM_Edge")
                    print(f"Edge: Handshake successful with {addr}")
                    s.close()
                    return True
                else:
                    print("Edge: Received invalid handshake request")
        except socket.timeout:
            print("Edge: Handshake timeout, no request received from Mobile")
        except Exception as e:
            print(f"Edge: Handshake failed {e}")
    return False


def _serialize_element(element):
    """Recursively serialize a single element (supports lists and nested lists)"""
    if isinstance(element, torch.Tensor):
        # Tensor: convert to CPU numpy array
        return {
            "type": "tensor",
            "value": element.cpu().detach().numpy()
        }
    elif isinstance(element, list):
        # List: recursively serialize each element
        return {
            "type": "list",
            "value": [_serialize_element(e) for e in element]  # recursively process list elements
        }
    elif isinstance(element, bytes):
        # Image bytes (or other bytes type): mark type and keep original bytes
        return {
            "type": "bytes",
            "value": element
        }
    else:
        # Basic types (str, int, bool, etc.)
        return {
            "type": type(element).__name__,
            "value": element
        }


def _deserialize_element(serialized_element):
        """Recursively deserialize a single element (restore lists and internal types)"""
        data_type = serialized_element["type"]
        value = serialized_element["value"]

        if data_type == "tensor":
            # Restore tensor
            return torch.tensor(value, device='cuda')
        elif data_type == "list":
            # Restore list: recursively parse each element
            return [_deserialize_element(e) for e in value]
        elif data_type == "str":
            return str(value)
        elif data_type == "int":
            return int(value)
        elif data_type == "float":
            return float(value)
        elif data_type == "bool":
            return bool(value)
        elif data_type == "bytes":
            return value
        else:
            raise ValueError(f"Received unsupported parameter type {data_type}")


def send_param(my_socket, param_queue, do_zip=False, display_comm_time=False):
    # if not param_queue.empty():
    params = param_queue.get()
    try:
        # Serialize parameters (convert to CPU numpy array)
        serialized = {}
        if display_comm_time:
            serialized["timestamp"] = _serialize_element(get_ntp_time())
        for k, v in params.items():
            serialized[k] = _serialize_element(v)
        serialized = pickle.dumps(serialized)
        if do_zip:
            if display_comm_time:
                start_time = time.perf_counter()
            serialized = zlib.compress(serialized, level=7)
            if display_comm_time:
                end_time = time.perf_counter()
                print(f"Compression time - {(end_time - start_time):.4f} s")
        # Send length + data
        my_socket.sendall(struct.pack('>I', len(serialized)))
        my_socket.sendall(serialized)
    except OSError as e:
        print("Receiver abnormal exit")
        return -1
    except Exception as e:
        print(f"Send failed {e}")
    param_queue.task_done()
    return params
    # return None


def receive_param(my_socket, param_queue, do_zip=False, display_comm_time=False):
    try:
        # Receive data length
        data_len = struct.unpack('>I', my_socket.recv(4))[0]
        # Receive parameter data
        serialized = b""
        while len(serialized) < data_len:
            serialized += my_socket.recv(min(4096, data_len - len(serialized)))
        if do_zip:
            len_zipped_data = len(serialized)
            if display_comm_time:
                start_time = time.perf_counter()
            serialized = zlib.decompress(serialized)
            if display_comm_time:
                end_time = time.perf_counter()
                print(f"Compressed parameter size - {(len_zipped_data / 1024 ** 2):.4f} MB; Decompression time - {(end_time - start_time):.4f} s")
        # Deserialize and update model parameters
        params_raw = pickle.loads(serialized)
        params = {}
        for k, v in params_raw.items():
            params[k] = _deserialize_element(v)
        # Lock to update model (avoid conflict with training thread)
        if display_comm_time:
            timestamp_from_sender = params['timestamp']
            print(f"Received parameter size - {(len(serialized) / 1024 ** 2):.4f} MB; Time - {(get_ntp_time() - timestamp_from_sender):.4f} s")
        param_queue.put(params)
        return params
    except socket.timeout:
        pass # Timeout, continue loop
    except struct.error as e:
        print("Sender abnormal exit")
        return -1
    except Exception as e:
        print(f"Receive failed {e}")
    return None


def is_end_signal(params):
    if params == -1:  # unexpected end
        return True
    if params is not None and params['message_type'] == 'info' and params['info'] == 'end':
        return True
    return False


class ParameterServer():
    def __init__(
        self,
        server_ip, server_port,
        send_queue, receive_queue,
        do_zip=False, display_comm_time=False
    ):
        self.send_queue = send_queue
        self.receive_queue = receive_queue
        self.do_zip = do_zip
        self.display_comm_time = display_comm_time

        self.listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listen_sock.bind((server_ip, server_port))
        self.listen_sock.listen(1)

        self.conn_sock, client_addr = self.listen_sock.accept()

        self.send_thread = threading.Thread(target=self._server_send, daemon=True)
        self.receive_thread = threading.Thread(target=self._server_receive, daemon=True)
        self.running = True
        self.is_stall = False

    def start(self):
        self.send_thread.start()
        self.receive_thread.start()

    def stop(self):
        # self.running = False
        self.send_thread.join()
        self.receive_thread.join()
    
    def stall(self):
        self.is_stall = True
    
    def _server_send(self):
        raise NotImplementedError()
    
    def _server_receive(self):
        raise NotImplementedError()
    

class ParameterClient():
    def __init__(
        self,
        client_ip, client_port,
        server_ip, server_port,
        send_queue, receive_queue,
        do_zip=False, display_comm_time=False
    ):
        self.send_queue = send_queue
        self.receive_queue = receive_queue
        self.do_zip = do_zip
        self.display_comm_time = display_comm_time

        self.client_listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.client_listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.client_listen_sock.bind((client_ip, client_port))
        self.client_listen_sock.listen(1)

        self.conn_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.conn_sock.connect((server_ip, server_port))

        self.send_thread = threading.Thread(target=self._client_send, daemon=True)
        self.receive_thread = threading.Thread(target=self._client_receive, daemon=True)
        self.running = True
        self.is_stall = False

    def start(self):
        self.send_thread.start()
        self.receive_thread.start()

    def stop(self):
        # self.running = False
        self.send_thread.join()
        self.receive_thread.join()
    
    def stall(self):
        self.is_stall = True
    
    def _client_send(self):
        raise NotImplementedError()
    
    def _client_receive(self):
        raise NotImplementedError()


class EOMClient(ParameterClient):
    '''
    mobile client in edge-only mode

    send new-captured frames, receive nothing/Gaussians
    '''
    def __init__(
        self,
        client_ip, client_port,
        server_ip, server_port,
        send_queue, receive_queue,
        do_zip=False, display_comm_time=False,
        receive_gaussians=False
    ): 
        super().__init__(client_ip, client_port, server_ip, server_port, send_queue, receive_queue, do_zip, display_comm_time)
        self.receive_gaussians = receive_gaussians   

    def _client_send(self):
        while self.running:
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = send_param(self.conn_sock, self.send_queue, self.do_zip, self.display_comm_time)
            if is_end_signal(params):
                break
    
    def _client_receive(self):
        while self.running:
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = receive_param(self.conn_sock, self.receive_queue, self.do_zip, self.display_comm_time)
            if self.receive_gaussians and params['message_type'] == 'gaussians':  # only simulate gaussian-based transfer
                receive_gaussians = self.receive_queue.get()
                del receive_gaussians
            if is_end_signal(params):
                break


class EOEServer(ParameterServer):
    '''
    edge server in edge-only mode

    send nothing/Gaussians, receive new-captured frames
    '''
    
    def _server_send(self):
        while self.running:
            # if not self.send_gaussians:
            #     time.sleep(1.0)
            #     continue
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = send_param(self.conn_sock, self.send_queue, self.do_zip, self.display_comm_time)
            if is_end_signal(params):
                break

    def _server_receive(self):
        while self.running:
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = receive_param(self.conn_sock, self.receive_queue, self.do_zip, self.display_comm_time)
            if is_end_signal(params):
                break


class MEMClient(ParameterClient):
    '''
    mobile client in mobile-edge mode

    send new-captured frames, receive raw-viewpoints
    '''

    def _client_send(self):
        while self.running:
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = send_param(self.conn_sock, self.send_queue, self.do_zip, self.display_comm_time)
            if is_end_signal(params):
                break
    
    def _client_receive(self):
        while self.running:
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = receive_param(self.conn_sock, self.receive_queue, self.do_zip, self.display_comm_time)
            if is_end_signal(params):
                break


class MEEServer(ParameterServer):
    '''
    edge server in mobile-edge mode

    send raw-viewpoints, receive new-captured frames
    '''
    
    def _server_send(self):
        while self.running:
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = send_param(self.conn_sock, self.send_queue, self.do_zip, self.display_comm_time)
            if is_end_signal(params):
                break

    def _server_receive(self):
        while self.running:
            if self.is_stall:
                time.sleep(0.1)
                continue
            params = receive_param(self.conn_sock, self.receive_queue, self.do_zip, self.display_comm_time)
            if is_end_signal(params):
                break