import socket
import threading
import pickle
import cv2
import numpy as np

HOST = '0.0.0.0'
PORT = 6002
FILTRO = 'edges'

def aplicar_filtro(img):
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bordes = cv2.Canny(gris, 50, 150)
    return cv2.cvtColor(bordes, cv2.COLOR_GRAY2BGR)

def procesar_paquete(data):
    paquete = pickle.loads(data)
    img_bytes = paquete['img']
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    print(f"[{PORT}] Aplicando filtro: {FILTRO}")
    procesada = aplicar_filtro(img)
    _, buffer = cv2.imencode('.jpg', procesada)
    return buffer.tobytes()

def manejar_cliente(conn, addr):
    try:
        longitud_bytes = conn.recv(8)
        longitud = int.from_bytes(longitud_bytes, 'big')
        data = b""
        while len(data) < longitud:
            packet = conn.recv(4096)
            if not packet:
                break
            data += packet
        result = procesar_paquete(data)
        conn.sendall(result)
        print(f"[{PORT}] Procesado y enviado.")
    except Exception as e:
        print(f"[{PORT}] Error: {e}")
    conn.close()

def iniciar_servidor():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen()
    print(f"🧩 Esclavo 3 en puerto {PORT} con filtro '{FILTRO}'")
    while True:
        conn, addr = server.accept()
        threading.Thread(target=manejar_cliente, args=(conn, addr)).start()

if __name__ == "__main__":
    iniciar_servidor()
